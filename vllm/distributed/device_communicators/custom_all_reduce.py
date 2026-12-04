# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from contextlib import contextmanager, suppress
from typing import cast

import regex as re
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config.execution_policy import communication_policy
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    gpu_p2p_access_check,
    run_p2p_access_test,
)
from vllm.distributed.device_communicators.collective_provider import (
    CollectiveCapabilities,
    NativeCollectiveBindings,
    weak_contiguous,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

try:
    ops.meta_size()
    custom_ar = True
except Exception:
    # For CPUs
    custom_ar = False

logger = init_logger(__name__)

_SM70_TP8_HIERARCHICAL_ELEMENTS = frozenset((4096, 8 * 4096))
_SM70_TP8_HIERARCHICAL_SCRATCH_BYTES = 4 * 8 * 4096 * torch.float16.itemsize
_EXPANDABLE_SEGMENTS_TRUE_PATTERN = re.compile(
    r"((?:^|,)\s*expandable_segments\s*:\s*)True(?=\s*(?:,|$))"
)


def _get_effective_allocator_conf() -> str:
    """Return the allocator config selected by PyTorch on CUDA.

    PyTorch 2.10 prefers the legacy CUDA-specific variable whenever it is
    present, even when its value is empty, and otherwise falls back to the
    unified accelerator variable.
    """
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        return os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    return os.environ.get("PYTORCH_ALLOC_CONF", "")


@contextmanager
def _disable_expandable_segments_for_cuda_ipc(active: bool, purpose: str | None = None):
    """Keep CUDA-IPC graph buffers on cudaMalloc-backed allocations.

    ``cudaIpcGetMemHandle`` cannot export CUDA VMM allocations created when
    ``expandable_segments:True`` is active through either supported allocator
    environment variable. Custom all-reduce exports graph buffers through that
    legacy IPC API, so disable expandable segments for the complete capture
    and registration window while preserving every other allocator option.

    While disabled, PyTorch's caching allocator also skips free blocks of
    existing expandable segments, so every allocation made inside this window
    is cudaMalloc-backed. Allocations made *before* the window are not.
    Yields whether expandable segments were disabled.
    """
    allocator_conf = _get_effective_allocator_conf()
    disabled_conf, replacements = _EXPANDABLE_SEGMENTS_TRUE_PATTERN.subn(
        r"\1False", allocator_conf
    )
    should_disable = active and current_platform.is_cuda() and replacements > 0
    if should_disable:
        if purpose is None:
            logger.info_once(
                "Temporarily disabling expandable_segments during custom "
                "allreduce CUDA graph capture for CUDA IPC compatibility."
            )
        else:
            logger.info_once(
                "Temporarily disabling expandable_segments during %s for CUDA "
                "IPC compatibility.",
                purpose,
            )
        torch.cuda.memory._set_allocator_settings(disabled_conf)
    try:
        yield should_disable
    finally:
        if should_disable:
            torch.cuda.memory._set_allocator_settings(allocator_conf)


# CUDA driver enums (cuda.h): CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE
# and CU_STREAM_CAPTURE_MODE_RELAXED.
_CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE = 10
_CU_STREAM_CAPTURE_MODE_RELAXED = 2


class _LegacyCudaIpcProbe:
    """ctypes binding of ``cuPointerGetAttribute`` for the IPC capability bit.

    Answers whether ``cudaIpcGetMemHandle`` can export the allocation behind a
    device pointer (False for CUDA VMM / expandable-segment memory). The query
    is a host-side metadata lookup; it is still bracketed by a relaxed
    thread capture mode, as PyTorch does for its own calls during capture.
    """

    def __init__(self, library: str = "libcuda.so.1") -> None:
        import ctypes

        self._ctypes = ctypes
        lib = ctypes.CDLL(library)
        self._get_attribute = lib.cuPointerGetAttribute
        self._get_attribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_ulonglong,
        ]
        self._get_attribute.restype = ctypes.c_int
        self._exchange_mode = lib.cuThreadExchangeStreamCaptureMode
        self._exchange_mode.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self._exchange_mode.restype = ctypes.c_int

    def is_capable(self, ptr: int) -> bool | None:
        """True/False from the driver, None when the query itself failed."""
        ctypes = self._ctypes
        # Zero-filled 8 bytes: correct whether the driver writes a 1-byte
        # bool or a 4-byte int for this boolean attribute.
        value = ctypes.c_ulonglong(0)
        mode = ctypes.c_int(_CU_STREAM_CAPTURE_MODE_RELAXED)
        if self._exchange_mode(ctypes.byref(mode)) != 0:
            return None
        try:
            status = self._get_attribute(
                ctypes.byref(value),
                _CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                ptr,
            )
        finally:
            self._exchange_mode(ctypes.byref(mode))
        if status != 0:
            return None
        return value.value != 0


_LEGACY_CUDA_IPC_PROBE: _LegacyCudaIpcProbe | None = None
_LEGACY_CUDA_IPC_PROBE_FAILED = False


def _is_legacy_cuda_ipc_capable(ptr: int) -> bool | None:
    """Whether ``cudaIpcGetMemHandle`` can export ``ptr``; None if unknown."""
    global _LEGACY_CUDA_IPC_PROBE, _LEGACY_CUDA_IPC_PROBE_FAILED
    if _LEGACY_CUDA_IPC_PROBE is None and not _LEGACY_CUDA_IPC_PROBE_FAILED:
        try:
            _LEGACY_CUDA_IPC_PROBE = _LegacyCudaIpcProbe()
        except (OSError, AttributeError) as exc:
            _LEGACY_CUDA_IPC_PROBE_FAILED = True
            logger.warning(
                "Custom allreduce cannot query CUDA IPC capability (%s); "
                "captured inputs are registered without the VMM check.",
                exc,
            )
    if _LEGACY_CUDA_IPC_PROBE is None:
        return None
    return _LEGACY_CUDA_IPC_PROBE.is_capable(ptr)


@contextmanager
def custom_ar_ipc_safe_allocation():
    """Allocate persistent custom all-reduce inputs outside CUDA VMM memory.

    Some layers keep resident output buffers, allocated at load time, that are
    later passed unchanged to a captured custom all-reduce (for example a
    routed MoE output that ``all_reduce_sum2`` adds to the shared-expert
    output). Under ``expandable_segments:True`` those buffers live in CUDA VMM
    memory, which the graph-buffer registration cannot export. Allocations
    made in this context use cudaMalloc segments instead, so capture needs no
    per-call copy. It is a no-op without ``expandable_segments:True``.
    """
    # A capture window already holds the allocator toggle; nesting would
    # restore expandable segments before that window ends.
    active = current_platform.is_cuda() and not torch.cuda.is_current_stream_capturing()
    with _disable_expandable_segments_for_cuda_ipc(
        active, purpose="persistent custom all-reduce input allocation"
    ):
        yield


def _sm70_tp8_hierarchical_peer_ranks(rank: int) -> tuple[int, ...]:
    """Return the four-rank clique and its direct cross-clique peer."""
    if not 0 <= rank < 8:
        raise ValueError(f"SM70 TP8 hierarchical rank must be in [0, 8), got {rank}")
    clique_base = 0 if rank < 4 else 4
    pair_rank = rank + 4 if rank < 4 else rank - 4
    return (*range(clique_base, clique_base + 4), pair_rank)


def _can_p2p(rank: int, world_size: int) -> bool:
    for i in range(world_size):
        if i == rank:
            continue
        if envs.VLLM_SKIP_P2P_CHECK:
            logger.debug("Skipping P2P check and trusting the driver's P2P report.")
            return torch.cuda.can_device_access_peer(rank, i)
        if not gpu_p2p_access_check(rank, i):
            return False
    return True


def _group_p2p_verified(
    group: ProcessGroup, device_index: int, group_device_indices: list[int]
) -> bool:
    """Run the real CUDA IPC write test from this rank's device to every peer
    device of the group and agree on the result within the group.

    Unlike `gpu_p2p_access_check` it needs no world barrier, so ranks of other
    pipeline stages that do not provision these collectives cannot wedge it,
    and it tests the group's own devices rather than its rank numbers.
    """
    peers = [index for index in group_device_indices if index != device_index]
    local_ok = all(run_p2p_access_test([device_index] * len(peers), peers))
    statuses: list[bool | None] = [None] * len(group_device_indices)
    dist.all_gather_object(statuses, local_ok, group=group)
    return all(status is True for status in statuses)


is_weak_contiguous = weak_contiguous


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8]
    # Set for a capture window that disabled expandable segments; captured
    # inputs are then checked for CUDA IPC exportability (_ipc_graph_input).
    _capture_ipc_guard = False
    _ipc_guard_copies = 0
    _ipc_guard_fallbacks = 0

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=8192 * 1024,
        symm_mem_enabled=False,
        long_prefill_fusion_enabled=False,
        verify_p2p=False,
        enable_direct_push=True,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
            verify_p2p: run the real P2P access test on the group's devices
                even when VLLM_SKIP_P2P_CHECK trusts the driver's report.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self._policy = communication_policy()
        self._native = NativeCollectiveBindings(self._policy.native)
        self._IS_CAPTURING = False
        self.disabled = True
        self.long_prefill_output_ptrs: list[int] | None = None
        self.tp2_push_buffer_ptrs: list[int] | None = None
        self.sm70_tp4_push_buffer_ptrs: list[int] | None = None
        self.sm70_tp8_hierarchical_push_buffer_ptrs: list[int] | None = None

        if not custom_ar or not self._native.available:
            # disable because of missing custom allreduce library
            # e.g. in a non-GPU environment
            logger.info(
                "Custom allreduce is disabled because "
                "of missing custom allreduce library"
            )
            return

        self.group = group

        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "CustomAllreduce should be attached to a non-NCCL group."
        )

        if not all(in_the_same_node_as(group, source_rank=0)):
            # No need to initialize custom allreduce for multi-node case.
            logger.warning(
                "Custom allreduce is disabled because this process group"
                " spans across nodes."
            )
            return

        rank = dist.get_rank(group=self.group)
        self.rank = rank
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            logger.warning(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(CustomAllreduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        device_capability = current_platform.get_device_capability()
        if (
            current_platform.is_cuda()
            and symm_mem_enabled
            and not long_prefill_fusion_enabled
            and device_capability is not None
        ):
            device_capability_str = device_capability.as_version_str()
            if device_capability_str in CUSTOM_ALL_REDUCE_MAX_SIZES:
                max_size = min(
                    CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str][world_size],
                    max_size,
                )
        cuda_visible_devices = envs.CUDA_VISIBLE_DEVICES
        if cuda_visible_devices:
            device_ids = [
                current_platform.device_id_to_physical_device_id(index)
                for index in range(len(cuda_visible_devices.split(",")))
            ]
        else:
            device_ids = list(range(current_platform.device_count()))

        physical_device_id = device_ids[device.index]
        tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
        gather_list = [
            torch.tensor([0], dtype=torch.int, device="cpu") for _ in range(world_size)
        ]
        dist.all_gather(gather_list, tensor, group=self.group)
        physical_device_ids = [t.item() for t in gather_list]

        # test nvlink first, this will filter out most of the cases
        # where custom allreduce is not supported
        # this checks hardware and driver support for NVLink
        assert current_platform.is_cuda_alike()
        if os.environ.get("NCCL_P2P_DISABLE", "").strip() == "1":
            logger.warning(
                "Custom allreduce is disabled because NCCL_P2P_DISABLE=1 is set."
            )
            return
        fully_connected = current_platform.is_fully_connected(physical_device_ids)
        tp8_hierarchical = False
        hierarchical_peer_ranks: tuple[int, ...] | None = None
        if not fully_connected and (
            world_size > 2
            or (
                device_capability is not None
                and device_capability.major == 7
                and world_size == 2
            )
        ):
            sm70_tp8_candidate = (
                self._policy.tp8_hierarchical
                and world_size == 8
                and device_capability is not None
                and device_capability.major == 7
                and device_capability.minor == 0
            )
            if not sm70_tp8_candidate:
                logger.warning(
                    "Custom allreduce is disabled because it's not supported on"
                    " PCIe-only GPUs (world_size=%d). To silence this warning, "
                    "specify disable_custom_all_reduce=True explicitly.",
                    world_size,
                )
                return

            hierarchical_peer_ranks = _sm70_tp8_hierarchical_peer_ranks(rank)
            try:
                rank_device_indices = [
                    device_ids.index(physical_id) for physical_id in physical_device_ids
                ]
            except ValueError:
                logger.warning(
                    "SM70 TP8 hierarchical custom allreduce cannot map all rank "
                    "devices into CUDA_VISIBLE_DEVICES."
                )
                return
            local_topology_ok = all(
                peer == rank
                or torch.cuda.can_device_access_peer(
                    device.index, rank_device_indices[peer]
                )
                for peer in hierarchical_peer_ranks
            )
            topology_status: list[bool | None] = [None] * world_size
            dist.all_gather_object(topology_status, local_topology_ok, group=self.group)
            if not all(status is True for status in topology_status):
                logger.warning(
                    "SM70 TP8 hierarchical custom allreduce is disabled because "
                    "a required clique or paired NVLink P2P edge is unavailable."
                )
                return
            tp8_hierarchical = True
        # test P2P capability, this checks software/cudaruntime support
        # this is expensive to compute at the first time
        # then we cache the result
        # On AMD GPU, p2p is always enabled between XGMI connected GPUs
        if tp8_hierarchical or current_platform.is_rocm():
            p2p_ok = True
        else:
            try:
                group_device_indices = [
                    device_ids.index(physical) for physical in physical_device_ids
                ]
            except ValueError:
                group_device_indices = None
            if verify_p2p or (
                group_device_indices is not None
                and group_device_indices != list(range(world_size))
            ):
                if group_device_indices is None:
                    p2p_ok = False
                else:
                    p2p_ok = _group_p2p_verified(
                        self.group,
                        device.index,
                        group_device_indices,
                    )
            else:
                p2p_ok = _can_p2p(rank, world_size)
        if not p2p_ok:
            logger.warning(
                "Custom allreduce is disabled because your platform lacks "
                "GPU P2P capability or P2P test failed. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly."
            )
            return

        self.disabled = False
        self.max_size = max_size
        # Provisioning the long-prefill fusion buffers must not widen ordinary
        # custom-AR dispatch beyond its established 8-MiB policy. The fused
        # predicate below uses the full allocation capacity explicitly.
        self.dispatch_max_size = (
            min(max_size, 8192 * 1024) if long_prefill_fusion_enabled else max_size
        )
        # Buffers memory are owned by this Python class and passed to C++.
        # Metadata composes of two parts: metadata for synchronization and a
        # temporary buffer for storing intermediate 2-stage allreduce results
        # (never used by long-prefill RS+Norm+AG, so cap by dispatch_max_size).
        meta_scratch_size = max(
            self.dispatch_max_size,
            _SM70_TP8_HIERARCHICAL_SCRATCH_BYTES if tp8_hierarchical else 0,
        )
        self.meta_scratch_size = meta_scratch_size
        self.meta_ptrs = self.create_shared_buffer(
            self._native.meta_size() + meta_scratch_size,
            group=group,
            uncached=True,
            peer_ranks=set(hierarchical_peer_ranks)
            if hierarchical_peer_ranks is not None
            else None,
        )
        # This is a pre-registered IPC buffer. In eager mode, input tensors
        # are first copied into this buffer before allreduce is performed
        self.buffer_ptrs = self.create_shared_buffer(
            max_size,
            group=group,
            peer_ranks=set(hierarchical_peer_ranks)
            if hierarchical_peer_ranks is not None
            else None,
        )
        # This is a buffer for storing the tuples of pointers pointing to
        # IPC buffers from all ranks. Each registered tuple has size of
        # 8*world_size bytes where world_size is at most 8. Allocating 8MB
        # is enough for 131072 such tuples. The largest model I've seen only
        # needs less than 10000 of registered tuples.
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.rank = rank
        self.world_size = world_size
        self.fully_connected = fully_connected
        self.tp8_hierarchical = tp8_hierarchical
        self._ptr = self._native.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, self.fully_connected
        )
        self._native.register_buffer(self._ptr, self.buffer_ptrs)
        if long_prefill_fusion_enabled:
            self.long_prefill_output_ptrs = self.create_shared_buffer(
                max_size,
                group=group,
            )
            self._native.register_buffer(self._ptr, self.long_prefill_output_ptrs)
        if (
            enable_direct_push
            and self._policy.tp4_push
            and world_size == 2
            and fully_connected
            and current_platform.is_cuda()
            and device_capability is not None
            and device_capability.major == 7
            and device_capability.minor == 0
        ):
            self.tp2_push_buffer_ptrs = ops.maybe_register_tp2_push_buffer(
                self._native,
                self._ptr,
                self.create_shared_buffer,
                group,
                logger,
            )
        if (
            enable_direct_push
            and self._policy.tp4_push
            and world_size == 4
            and fully_connected
            and current_platform.is_cuda()
            and device_capability is not None
            and device_capability.major == 7
            and device_capability.minor == 0
        ):
            push_buffer_size = self._native.sm70_tp4_push_allreduce_buffer_size()
            self.sm70_tp4_push_buffer_ptrs = self.create_shared_buffer(
                push_buffer_size,
                group=group,
            )
            self._native.register_sm70_tp4_push_allreduce_buffer(
                self._ptr, self.sm70_tp4_push_buffer_ptrs
            )
            mtp5_status = (
                "enabled"
                if self._policy.native.registry_bool(
                    "sm70_tp4_push_allreduce_mtp5", "1"
                )
                else "disabled"
            )
            qwen38_batch_status = (
                "enabled"
                if self._policy.native.registry_bool(
                    "sm70_tp4_push_allreduce_qwen38_batch", "1"
                )
                else "disabled"
            )
            sum2_m1_status = (
                "enabled"
                if self._policy.native.registry_bool(
                    "sm70_tp4_push_allreduce_sum2_m1", "0"
                )
                else "disabled"
            )
            logger.info(
                "SM70 TP4 SGLang-style push all-reduce enabled for the "
                "FP16 verifier messages through 640 KiB, 8-KiB decode, "
                "and 5-KiB Qwen4Exp "
                "payloads; batch payloads are %s, 5-KiB sum2 is %s, "
                "and opt-in 25-KiB MTP4 is %s.",
                qwen38_batch_status,
                sum2_m1_status,
                mtp5_status,
            )
        if tp8_hierarchical and self._policy.tp8_push:
            assert hierarchical_peer_ranks is not None
            push_buffer_size = (
                self._native.sm70_tp8_hierarchical_push_allreduce_buffer_size()
            )
            self.sm70_tp8_hierarchical_push_buffer_ptrs = self.create_shared_buffer(
                push_buffer_size,
                group=group,
                peer_ranks=set(hierarchical_peer_ranks),
            )
            self._native.register_sm70_tp8_hierarchical_push_allreduce_buffer(
                self._ptr, self.sm70_tp8_hierarchical_push_buffer_ptrs
            )
            logger.info(
                "SM70 TP8 hierarchical push all-reduce enabled for exact "
                "FP16 8-KiB and 64-KiB CUDA-Graph payloads."
            )

        self.capabilities = CollectiveCapabilities(
            world_size,
            fully_connected,
            tp8_hierarchical,
            self.dispatch_max_size,
            self.max_size,
            (
                self.sm70_tp4_push_buffer_ptrs is not None
                or self.tp2_push_buffer_ptrs is not None
            ),
            self.long_prefill_output_ptrs is not None,
        )

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        with _disable_expandable_segments_for_cuda_ipc(not self.disabled) as ipc_guard:
            self._IS_CAPTURING = True
            # Inputs allocated before this window can still be VMM memory.
            self._capture_ipc_guard = bool(ipc_guard)
            try:
                yield
            finally:
                self._IS_CAPTURING = False
                if hasattr(torch.ops._C, "sm70_reset_direct_push_mailbox"):
                    torch.ops._C.sm70_reset_direct_push_mailbox()
            # Register only after successful capture. On failure a peer can
            # still be inside CUDA work: a CPU collective here hides the error
            # and prevents the executor from terminating the failed worker.
            if not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        if self._capture_ipc_guard:
            # Logged before the IPC export so the counts survive its failure.
            logger.info(
                "Custom allreduce capture: %d captured input(s) were not "
                "CUDA-IPC exportable (expandable segments) and were copied; "
                "%d used the staging/NCCL fallback.",
                self._ipc_guard_copies,
                self._ipc_guard_fallbacks,
            )
            self._ipc_guard_copies = 0
            self._ipc_guard_fallbacks = 0
        handle, offset = self._native.get_graph_buffer_ipc_meta(self._ptr)
        logger.info("Registering %d cuda graph addresses", len(offset))
        # We cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.
        all_data: list[list[list[int] | None]]
        all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
        all_data[self.rank] = [handle, offset]
        ranks = sorted(dist.get_process_group_ranks(group=self.group))
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )
        # Unpack list of tuples to tuple of lists.
        handles = cast(list[list[int]], [d[0] for d in all_data])
        offsets = cast(list[list[int]], [d[1] for d in all_data])
        self._native.register_graph_buffers(self._ptr, handles, offsets)

    def _ipc_graph_input(self, inp: torch.Tensor) -> torch.Tensor | None:
        """Return a tensor with ``inp``'s values that the graph-buffer
        registration can export through ``cudaIpcGetMemHandle``.

        The native ops record every captured input pointer for
        ``get_graph_buffer_ipc_meta``, which exits the process when one of
        them is CUDA VMM memory, such as a resident buffer allocated under
        ``expandable_segments:True`` before the capture window. Inside the
        window a fresh copy is cudaMalloc-backed; it keeps ``inp``'s strides,
        hence the native ops' flat element order. ``None`` means no exportable
        copy was produced and the caller must use its staging fallback. If the
        driver query is unavailable, ``inp`` is returned unchanged.
        """
        if not (
            self._capture_ipc_guard
            and _is_legacy_cuda_ipc_capable(inp.data_ptr()) is False
        ):
            return inp
        copy = torch.empty_like(inp)
        copy.copy_(inp)
        if _is_legacy_cuda_ipc_capable(copy.data_ptr()) is False:
            self._ipc_guard_fallbacks += 1
            return None
        self._ipc_guard_copies += 1
        return copy

    def should_custom_ar(self, inp: torch.Tensor):
        return not self.disabled and self.capabilities.reduce(inp)

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor = None, registered: bool = False
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        if out is None:
            out = torch.empty_like(inp)
        if registered:
            self._native.all_reduce(self._ptr, inp, out, 0, 0)
        else:
            self._native.all_reduce(
                self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
            )
        return out

    def all_reduce_sum2(
        self,
        inp_a: torch.Tensor,
        inp_b: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(inp_a)
        self._native.all_reduce_sum2(self._ptr, inp_a, inp_b, out)
        return out

    def can_sm70_qwen38_hc_batch(self, branches: torch.Tensor) -> bool:
        from vllm.model_executor.models.collective_contracts import QWEN_HC_BATCH

        return not self.disabled and self.capabilities.model_collective(
            QWEN_HC_BATCH,
            branches,
            self._native,
        )

    def sm70_qwen38_hc_batch(
        self,
        branches,
        packed_down,
        packed_up,
        partials,
        lora,
        local_output,
        output,
        injection,
        round_down_partials: bool = False,
        cooperative: bool = False,
        full_unroll: bool = False,
        fused_chain: bool = False,
    ) -> None:
        from vllm.model_executor.models.collective_contracts import QWEN_HC_BATCH

        self._native.call_optional_tail(
            "sm70_qwen38_hc_batch",
            "cta_split_warps",
            (
                self._ptr,
                branches,
                packed_down,
                packed_up,
                partials,
                lora,
                local_output,
                output,
                injection,
                round_down_partials,
                cooperative,
                full_unroll,
                fused_chain,
                QWEN_HC_BATCH.fused_chain_cta_warps if fused_chain else 0,
            ),
        )

    def can_sm70_qwen38_hc_shard(self, branches: torch.Tensor) -> bool:
        from vllm.model_executor.models.collective_contracts import QWEN_HC_SHARD

        return not self.disabled and self.capabilities.model_collective(
            QWEN_HC_SHARD,
            branches,
            self._native,
        )

    def sm70_qwen38_hc_down_allgather(
        self, local_down: torch.Tensor, gathered_down: torch.Tensor
    ) -> None:
        self._native.sm70_qwen38_hc_down_allgather(self._ptr, local_down, gathered_down)

    def sm70_qwen38_hc_gate_mix(
        self,
        local_gate: torch.Tensor,
        branches: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self._native.sm70_qwen38_hc_gate_mix(self._ptr, local_gate, branches, output)

    def supports_sm70_qwen38_hc_output_allgather(self) -> bool:
        return self._native.has("sm70_qwen38_hc_output_allgather")

    def sm70_qwen38_hc_output_allgather(
        self, local_block: torch.Tensor, output: torch.Tensor
    ) -> None:
        self._native.sm70_qwen38_hc_output_allgather(self._ptr, local_block, output)

    def supports_sm70_qwen38_hc_up_mix_allgather(self) -> bool:
        return self._native.has("sm70_qwen38_hc_up_mix_allgather")

    def sm70_qwen38_hc_up_mix_allgather(
        self,
        lora: torch.Tensor,
        weight: torch.Tensor,
        branches: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self._native.sm70_qwen38_hc_up_mix_allgather(
            self._ptr, lora, weight, branches, output
        )

    def can_all_reduce_gemma_rms_norm(self, inp, residual, weight) -> bool:
        return bool(
            not self.disabled
            and self.world_size in (2, 4)
            and residual.dtype == torch.float32
            and self._native.has("all_reduce_gemma_rms_norm")
            and self.capabilities.gemma_norm(
                inp, residual, weight, world_size=self.world_size, long=False
            )
        )

    def _tp2_push_norm_active(self, inp: torch.Tensor, residual: torch.Tensor) -> bool:
        return bool(
            self.tp2_push_buffer_ptrs is not None
            and self._policy.native.raw("custom_allreduce_algo") is None
            and residual.dtype == torch.float32
            and inp.ndim == 2
            and 1 <= inp.shape[0] <= 64
            and inp.shape[1] == 5120
        )

    def _tp4_push_norm_active(self, inp: torch.Tensor, residual: torch.Tensor) -> bool:
        algo = self._policy.native.raw("custom_allreduce_algo")
        return bool(
            self.sm70_tp4_push_buffer_ptrs is not None
            and algo in (None, "1stage", "oneshot")
            and residual.dtype == torch.float32
            and inp.ndim == 2
            and 1 <= inp.shape[0] <= 64
            and inp.shape[1] == 5120
        )

    def _tp2_push_ar_active(self, inp: torch.Tensor) -> bool:
        nbytes = inp.numel() * inp.element_size()
        return bool(
            self.tp2_push_buffer_ptrs is not None
            and self._policy.native.raw("custom_allreduce_algo") is None
            and inp.dtype == torch.float16
            and 0 < nbytes <= 64 * 5120 * 2
            and nbytes % 16 == 0
        )

    def all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.can_all_reduce_gemma_rms_norm(inp, residual, weight):
            raise RuntimeError("Ordered all-reduce RMSNorm is unavailable")
        normalized_out = torch.empty_like(inp)
        residual_out = torch.empty_like(residual)
        direct_push = self._tp2_push_norm_active(
            inp, residual
        ) or self._tp4_push_norm_active(inp, residual)
        registered = direct_push or (
            self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        )
        if not direct_push and registered:
            safe_inp = self._ipc_graph_input(inp)
            registered = safe_inp is not None
            if safe_inp is not None:
                inp = safe_inp
        self._native.all_reduce_gemma_rms_norm(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            0 if registered else self.buffer_ptrs[self.rank],
            0 if registered else self.max_size,
            epsilon,
        )
        return normalized_out, residual_out

    def sm70_tp2_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.can_sm70_tp2_all_reduce_gemma_rms_norm(inp, residual, weight):
            raise RuntimeError("SM70 TP2 fused all-reduce RMSNorm is unavailable")
        normalized_out = torch.empty_like(inp)
        residual_out = torch.empty_like(residual, dtype=torch.float32)
        direct_push = self._tp2_push_norm_active(inp, residual)
        registered = direct_push or (
            self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        )
        if not direct_push and registered:
            safe_inp = self._ipc_graph_input(inp)
            registered = safe_inp is not None
            if safe_inp is not None:
                inp = safe_inp
        reg_buffer = 0 if registered else self.buffer_ptrs[self.rank]
        reg_buffer_size = 0 if registered else self.max_size
        self._native.sm70_tp2_all_reduce_gemma_rms_norm(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            reg_buffer,
            reg_buffer_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp2_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return not self.disabled and self.capabilities.gemma_norm(
            inp, residual, weight, world_size=2, long=False
        )

    def sm70_tp4_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse the verifier push collective, residual add, and Gemma norm."""
        if not self.can_sm70_tp4_all_reduce_gemma_rms_norm(inp, residual, weight):
            raise RuntimeError("SM70 TP4 fused all-reduce RMSNorm is unavailable")
        normalized_out = torch.empty_like(inp)
        residual_out = torch.empty_like(residual, dtype=torch.float32)
        direct_push = self._tp4_push_norm_active(inp, residual)
        registered = direct_push or (
            self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        )
        if not direct_push and registered:
            safe_inp = self._ipc_graph_input(inp)
            registered = safe_inp is not None
            if safe_inp is not None:
                inp = safe_inp
        reg_buffer = 0 if registered else self.buffer_ptrs[self.rank]
        reg_buffer_size = 0 if registered else self.max_size
        self._native.sm70_tp4_all_reduce_gemma_rms_norm(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            reg_buffer,
            reg_buffer_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp4_all_reduce_gemma_rms_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return (
            not self.disabled
            and self.capabilities.gemma_norm(
                inp, residual, weight, world_size=4, long=False
            )
            and ops.custom_ar_verifier_norm_rows_supported(
                self._native.namespace, inp.shape[0]
            )
        )

    def sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        *,
        normalized_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Benchmark-only long-prefill fused RS + Gemma RMSNorm + AG."""
        if not self.can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
            inp, residual, weight
        ):
            raise RuntimeError("SM70 TP4 long-prefill fused norm is unavailable")
        assert self.long_prefill_output_ptrs is not None
        if normalized_out is None:
            normalized_out = torch.empty_like(inp)
        if residual_out is None:
            residual_out = torch.empty_like(residual, dtype=torch.float32)
        graph_registered = (
            self._IS_CAPTURING and torch.cuda.is_current_stream_capturing()
        )
        if graph_registered:
            # Peers also write the shared output in place, so a copy of it
            # would not work; stage both buffers instead when either one is
            # not exportable.
            safe_inp = self._ipc_graph_input(inp)
            if safe_inp is None:
                graph_registered = False
            elif (
                self._capture_ipc_guard
                and _is_legacy_cuda_ipc_capable(normalized_out.data_ptr()) is False
            ):
                graph_registered = False
                self._ipc_guard_fallbacks += 1
            else:
                inp = safe_inp
        self._native.sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
            self._ptr,
            inp,
            residual,
            weight,
            normalized_out,
            residual_out,
            0 if graph_registered else self.buffer_ptrs[self.rank],
            0 if graph_registered else self.long_prefill_output_ptrs[self.rank],
            self.max_size,
            epsilon,
        )
        return normalized_out, residual_out

    def can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        return (
            not self.disabled
            and self.world_size in (2, 4)
            and self.capabilities.gemma_norm(
                inp, residual, weight, world_size=self.world_size, long=True
            )
        )

    def top1_argmax(
        self,
        input_pair: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        registered: bool = False,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty(
                (input_pair.numel() // 2,), dtype=torch.int64, device=input_pair.device
            )
        if registered:
            self._native.top1_argmax(self._ptr, input_pair, out, 0, 0)
        else:
            self._native.top1_argmax(
                self._ptr,
                input_pair,
                out,
                self.buffer_ptrs[self.rank],
                self.max_size,
            )
        return out

    def tile_runtime_all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 512,
        engine_blocks: int = 0,
        compute_iters: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(inp)
        self._native.tile_runtime_all_reduce(
            self._ptr,
            inp,
            out,
            self.buffer_ptrs[self.rank],
            self.max_size,
            tile_numel,
            engine_blocks,
            compute_iters,
        )
        return out

    def tile_runtime_all_reduce_engine(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 512,
        producer_blocks: int = 0,
        reducer_blocks: int = 0,
        compute_iters: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(inp)
        self._native.tile_runtime_all_reduce_engine(
            self._ptr,
            inp,
            out,
            self.buffer_ptrs[self.rank],
            self.max_size,
            tile_numel,
            producer_blocks,
            reducer_blocks,
            compute_iters,
        )
        return out

    def tile_runtime_wait_reduce(
        self,
        staging: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        tile_numel: int = 128,
        reducer_blocks: int = 0,
    ) -> torch.Tensor:
        if self.disabled:
            raise RuntimeError("custom allreduce is disabled")
        if out is None:
            out = torch.empty_like(staging)
        self._native.tile_runtime_wait_reduce(
            self._ptr,
            staging,
            out,
            tile_numel,
            reducer_blocks,
        )
        return out

    def custom_tile_runtime_all_reduce(
        self, input: torch.Tensor
    ) -> torch.Tensor | None:
        """Graph-compatible TileRT-style TP2 all-reduce experiment.

        This intentionally stays narrower than the normal custom all-reduce
        dispatcher. It is used only by SM70 AWQ MLP down_proj experiments so
        we can compare the tile-runtime substrate against the production AR
        path without changing global dispatch behavior.
        """
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self.world_size != 2:
            return None
        if input.dtype not in (torch.float16, torch.float32):
            return None

        tile_numel = cast(int, self._policy.awq_tile_numel)
        if tile_numel <= 0 or input.numel() != tile_numel:
            return None

        mode = self._policy.awq_tile_mode
        if mode == "inline":
            return self.tile_runtime_all_reduce(
                input,
                tile_numel=tile_numel,
                engine_blocks=cast(int, self._policy.awq_engine_blocks),
            )
        if mode == "engine":
            return self.tile_runtime_all_reduce_engine(
                input,
                tile_numel=tile_numel,
                producer_blocks=cast(int, self._policy.awq_producer_blocks),
                reducer_blocks=cast(int, self._policy.awq_reducer_blocks),
            )

        logger.warning_once(
            "Ignoring invalid VLLM_SM70_AWQ_MLP_DOWN_TILE_AR_MODE=%s; "
            "expected 'inline' or 'engine'.",
            mode,
            scope="global",
        )
        return None

    def awq_mlp_down_tile_gemm_reduce(
        self,
        input: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        group_size: int,
        k_ld: int,
        q_ld: int,
        *,
        tile_numel: int,
        reducer_blocks: int,
        kernel_reducer_blocks: int,
        overlap: bool,
    ) -> torch.Tensor | None:
        if self.disabled:
            return None
        if self.world_size != 2:
            return None
        if input.dtype != torch.float16 or input.dim() != 2 or input.size(0) != 1:
            return None
        out_features = qweight.shape[-1] * 8
        if out_features <= 0:
            return None
        if tile_numel <= 0 or out_features % tile_numel != 0:
            return None
        if out_features // tile_numel > 64:
            return None
        if input.stride(-1) != 1:
            input = input.contiguous()

        from vllm import _sm70_ops as sm70_ops

        staging = torch.empty(
            (input.size(0), out_features), dtype=input.dtype, device=input.device
        )
        if self._IS_CAPTURING and torch.cuda.is_current_stream_capturing():
            out = torch.empty_like(staging)
            sm70_ops.awq_gemm_sm70_out_tile_reduce(
                out,
                staging,
                input,
                qweight,
                scales,
                group_size,
                k_ld,
                q_ld,
                self._ptr,
                tile_numel,
                reducer_blocks,
                kernel_reducer_blocks,
                overlap,
            )
            return out

        sm70_ops.awq_gemm_sm70_out(
            staging,
            input,
            qweight,
            scales,
            group_size,
            k_ld,
            q_ld,
            False,
        )
        return self.all_reduce(staging, registered=False)

    def custom_top1_argmax(self, input_pair: torch.Tensor) -> torch.Tensor | None:
        if self.disabled:
            return None
        if (
            input_pair.dtype != torch.float32
            or not 2 <= input_pair.numel() <= 256
            or input_pair.numel() % 2 != 0
        ):
            return None
        if not is_weak_contiguous(input_pair):
            return None
        if self.world_size != 2 and not self.fully_connected:
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                safe_pair = self._ipc_graph_input(input_pair)
                if safe_pair is None:
                    return self.top1_argmax(input_pair, registered=False)
                return self.top1_argmax(safe_pair, registered=True)
            # Graph warmup still consumes the sampled token. Returning an
            # uninitialized placeholder here can change the dummy decode
            # sequence or even produce an invalid token id, so use the exact
            # all-gather fallback until the real CUDA graph capture starts.
            return None
        return self.top1_argmax(input_pair, registered=False)

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                if self._tp2_push_ar_active(input):
                    return self.all_reduce(input, registered=True)
                safe_input = self._ipc_graph_input(input)
                if safe_input is None:
                    # The pre-registered staging buffer is cudaMalloc-backed,
                    # so its graph registration is exportable.
                    return self.all_reduce(input, registered=False)
                return self.all_reduce(safe_input, registered=True)
            # Graph warmup can still feed persistent model state (KV, SSM, or
            # CUDA graph metadata buffers). Returning an uninitialized tensor
            # here can poison the state captured immediately afterwards. Keep
            # the same out-of-place allocation pattern, but compute the real
            # reduction through the eager registered-buffer path.
            return self.all_reduce(input, registered=False)
        else:
            # Note: outside of cuda graph context, custom allreduce incurs a
            # cost of cudaMemcpy, which should be small (<=1% of overall
            # latency) compared to the performance gain of using custom kernels
            return self.all_reduce(input, registered=False)

    def custom_all_reduce_sum2(
        self, input_a: torch.Tensor, input_b: torch.Tensor
    ) -> torch.Tensor | None:
        if self.disabled or not self.should_custom_ar(input_a):
            return None
        if (
            self.tp8_hierarchical
            and self.sm70_tp8_hierarchical_push_buffer_ptrs is None
        ):
            # Non-fully-connected TP8 without push buffers has no sum2 kernel;
            # fall back to all_reduce(input_a + input_b) (#1569).
            return None
        if input_a.shape != input_b.shape or input_a.dtype != input_b.dtype:
            return None
        if not is_weak_contiguous(input_b):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                if self._tp2_push_ar_active(input_a):
                    return self.all_reduce_sum2(input_a, input_b)
                safe_a = self._ipc_graph_input(input_a)
                safe_b = None if safe_a is None else self._ipc_graph_input(input_b)
                if safe_a is None or safe_b is None:
                    # The caller falls back to all_reduce(input_a + input_b).
                    return None
                return self.all_reduce_sum2(safe_a, safe_b)
            return self.all_reduce(input_a + input_b, registered=False)
        return None

    def close(self):
        if not self.disabled and self._ptr:
            if ops is not None:
                self._native.dispose(self._ptr)
            self._ptr = 0
            self.free_shared_buffer(self.meta_ptrs, rank=self.rank)
            self.free_shared_buffer(self.buffer_ptrs, rank=self.rank)
            if self.long_prefill_output_ptrs is not None:
                self.free_shared_buffer(
                    self.long_prefill_output_ptrs,
                    rank=self.rank,
                )
                self.long_prefill_output_ptrs = None
            if self.tp2_push_buffer_ptrs is not None:
                self.free_shared_buffer(self.tp2_push_buffer_ptrs, rank=self.rank)
                self.tp2_push_buffer_ptrs = None
            if self.sm70_tp4_push_buffer_ptrs is not None:
                self.free_shared_buffer(self.sm70_tp4_push_buffer_ptrs, rank=self.rank)
                self.sm70_tp4_push_buffer_ptrs = None
            if self.sm70_tp8_hierarchical_push_buffer_ptrs is not None:
                self.free_shared_buffer(
                    self.sm70_tp8_hierarchical_push_buffer_ptrs,
                    rank=self.rank,
                )
                self.sm70_tp8_hierarchical_push_buffer_ptrs = None

    def __del__(self):
        self.close()

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int,
        group: ProcessGroup | None = None,
        uncached: bool | None = False,
        peer_ranks: set[int] | None = None,
    ) -> list[int]:
        pointer, handle = ops.allocate_shared_buffer_and_handle(size_in_bytes)

        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: list[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer)  # type: ignore
            elif peer_ranks is not None and i not in peer_ranks:
                pointers.append(0)
            else:
                assert h is not None
                pointers.append(ops.open_mem_handle(h))
        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: list[int],
        group: ProcessGroup | None = None,
        rank: int | None = None,
    ) -> None:
        if rank is None:
            rank = dist.get_rank(group=group)
        if ops is not None:
            close_peer = getattr(torch.ops._C, "sm70_ring_close_mem_handle", None)
            if close_peer is not None:
                for i, ptr in enumerate(pointers):
                    if i != rank and ptr:
                        with suppress(Exception):
                            close_peer(ptr)
            if 0 <= rank < len(pointers) and pointers[rank]:
                ops.free_shared_buffer(pointers[rank])
