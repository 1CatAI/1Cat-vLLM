# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import os
from typing import TYPE_CHECKING, cast

import torch
from torch.distributed import ProcessGroup

if TYPE_CHECKING:
    from .custom_all_reduce import CustomAllreduce

import vllm.envs as envs
from vllm.config.execution_policy import communication_policy
from vllm.config.sm70_runtime import capture_runtime_trace
from vllm.distributed.device_communicators.all_reduce_utils import (
    NCCL_SYMM_MEM_ALL_REDUCE_CONFIG,
    should_nccl_symm_mem_allreduce,
)
from vllm.distributed.device_communicators.pynccl import register_nccl_symmetric_ops
from vllm.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

from ..utils import StatelessProcessGroup
from .base_device_communicator import _PYNCCL_ALLGATHER, DeviceCommunicatorBase
from .collective_provider import CollectiveTrace

logger = init_logger(__name__)

_AR_ALLGATHER = envs.VLLM_V41_AR_ALLGATHER == "1"
_LONG_PREFILL_FUSED_NORM_BUFFER_BYTES = 8192 * 5120 * 2
_PYNCCL_GATHER_DTYPES = {
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def _all_gather_existing_pynccl(input_, communicator, world_size, dim):
    if not -input_.ndim <= dim < input_.ndim:
        raise IndexError(f"Invalid all-gather dimension {dim} for {input_.ndim}D input")
    dim %= input_.ndim
    shape = input_.shape
    input_ = input_.contiguous()
    output = input_.new_empty((world_size, *shape))
    communicator.all_gather(output, input_)
    return output.movedim(0, dim).reshape(
        shape[:dim] + (world_size * shape[dim],) + shape[dim + 1 :]
    )


# The all_reduce custom op is registered as out-of-place, so compiled graphs
# may read its input again after the call; an in-place reduction hands those
# readers the summed tensor. Only callers that opt in (see envs.py) use it.
_INPLACE_AR_MIN = int(envs.VLLM_INPLACE_AR_MIN)
# VLLM_INKLING2_SM70_PREFILL_NCCL_AR_BYTES: all-reduces of at least this many bytes
# (prefill chunks) go to NCCL instead of the custom 2-stage kernel; 0 keeps the
# custom path.
_PF_NCCL_AR_BYTES = int(os.environ.get("VLLM_INKLING2_SM70_PREFILL_NCCL_AR_BYTES", "0"))


class CudaCommunicator(DeviceCommunicatorBase):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
    ):
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
        )
        native_collective_device = current_platform.is_device_capability(
            70, device_id=None if self.device is None else self.device.index
        )
        self._policy = communication_policy()
        trace_enabled = capture_runtime_trace().tp_allreduce
        if "tp" not in unique_name:
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_top1_custom_ar = False
            use_sm70_awq_mlp_down_tile_ar = False
            use_sm70_awq_mlp_down_tile_overlap = False
            use_long_prefill_fused_norm = False
            long_prefill_buffer_bytes = 8192 * 1024
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
        else:
            from vllm.config import get_current_vllm_config_or_none
            from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

            init_cfg = get_current_vllm_config_or_none()
            use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
            use_top1_custom_ar = (
                bool(self._policy.top1_custom_ar) and native_collective_device
            )
            use_sm70_awq_mlp_down_tile_ar = bool(self._policy.awq_tile_ar)
            use_sm70_awq_mlp_down_tile_overlap = bool(self._policy.awq_tile_overlap)
            model_cfg = getattr(init_cfg, "model_config", None)
            spec_cfg = getattr(init_cfg, "speculative_config", None)
            par_cfg = getattr(init_cfg, "parallel_config", None)
            auto_long_prefill_norm = bool(
                native_collective_device
                and use_custom_allreduce
                and self.world_size in (2, 4)
                and self._policy.sources.get("long_prefill_norm", "default")
                == "default"
                and model_cfg is not None
                and getattr(model_cfg, "dtype", None) == torch.float16
                and model_cfg.get_hidden_size() == 5120
                and par_cfg is not None
                and getattr(par_cfg, "pipeline_parallel_size", 1) == 1
                and (spec_cfg is None or getattr(spec_cfg, "method", None) == "mtp")
            )
            use_long_prefill_fused_norm = (
                (bool(self._policy.long_prefill_norm) or auto_long_prefill_norm)
                and self.world_size in (2, 4)
                and native_collective_device
            )
            if use_long_prefill_fused_norm:
                if bool(self._policy.long_prefill_norm):
                    long_prefill_buffer_bytes = _LONG_PREFILL_FUSED_NORM_BUFFER_BYTES
                else:
                    # Deterministic 768-row tiling executes arbitrary prefill
                    # token counts inside the baseline 8-MiB IPC staging window
                    # without inflating per-GPU collective buffers to 80+80 MiB.
                    long_prefill_buffer_bytes = 8192 * 1024
            else:
                long_prefill_buffer_bytes = 8192 * 1024
            use_torch_symm_mem = bool(self._policy.symm_mem)
            use_flashinfer_allreduce = bool(self._policy.flashinfer)

        self.use_custom_allreduce = use_custom_allreduce
        self.use_top1_custom_ar = use_top1_custom_ar
        self.use_sm70_awq_mlp_down_tile_ar = use_sm70_awq_mlp_down_tile_ar
        self.use_sm70_awq_mlp_down_tile_overlap = use_sm70_awq_mlp_down_tile_overlap
        self.use_sm70_tp4_long_prefill_fused_norm = use_long_prefill_fused_norm
        self.use_torch_symm_mem = use_torch_symm_mem
        self.use_flashinfer_allreduce = use_flashinfer_allreduce
        self._collective_trace = CollectiveTrace(
            bool(trace_enabled),
            unique_name,
            use_custom_allreduce,
            use_torch_symm_mem,
            use_flashinfer_allreduce,
        )
        if trace_enabled:
            from vllm.runtime_resources import current_runtime_resources

            resources = current_runtime_resources()
            if resources is not None:
                resources.setdefault("collective_traces", []).append(
                    self._collective_trace
                )

        # lazy import to avoid documentation build error
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.flashinfer_all_reduce import (
            FlashInferAllReduce,
        )
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.device_communicators.quick_all_reduce import (
            QuickAllReduce,
        )
        from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

        self.pynccl_comm: PyNcclCommunicator | None = None
        if self.world_size > 1:
            self.pynccl_comm = PyNcclCommunicator(
                group=self.cpu_group if tcp_store_group is None else tcp_store_group,
                device=self.device,
            )
            if is_symmetric_memory_enabled():
                register_nccl_symmetric_ops(self.pynccl_comm)

        self.ca_comm: CustomAllreduce | None = None
        self.qr_comm: QuickAllReduce | None = None
        self.symm_mem_comm: SymmMemCommunicator | None = None
        self.fi_ar_comm: FlashInferAllReduce | None = None
        self._peer_gemma_norm = None

        if use_torch_symm_mem and current_platform.is_cuda():
            self.symm_mem_comm = SymmMemCommunicator(
                group=self.cpu_group,
                device=self.device,
            )

        if self.use_flashinfer_allreduce and self.world_size > 1:
            self.fi_ar_comm = FlashInferAllReduce(
                group=self.cpu_group,
                device=self.device,
            )

        if (
            use_custom_allreduce
            or use_top1_custom_ar
            or use_sm70_awq_mlp_down_tile_ar
            or use_sm70_awq_mlp_down_tile_overlap
            or use_long_prefill_fused_norm
        ) and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            # `use_top1_custom_ar` deliberately only provisions the IPC/signaling
            # resources used by the greedy top1 token reducer. It must not make
            # the normal hidden-state all-reduce dispatch choose CUSTOM when
            # `disable_custom_all_reduce=True`.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                symm_mem_enabled=(
                    self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                ),
                max_size=(
                    long_prefill_buffer_bytes
                    if use_long_prefill_fused_norm
                    else 8192 * 1024
                ),
                long_prefill_fusion_enabled=use_long_prefill_fused_norm,
                # Provisioned for the compact collectives although the user
                # disabled custom all-reduce: do not trust the driver's P2P
                # report alone. Some hosts report peer access whose direct
                # peer stores never land, which would wedge these kernels.
                verify_p2p=not use_custom_allreduce,
                # Do not publish the SM70 TP2/TP4 direct-push mailbox when
                # hidden-state custom all-reduce is disabled; otherwise QPN2
                # producers push to the mailbox while RowParallelLinear falls
                # back to NCCL and never clears pushed_active (#1683).
                enable_direct_push=use_custom_allreduce,
            )

            if current_platform.is_rocm():
                # Initialize a custom quick all-reduce implementation for AMD.
                # Quick reduce is designed as a complement to custom allreduce.
                # Based on quickreduce (https://github.com/mk1-project/quickreduce).
                # If it's a rocm, 'use_custom_allreduce==True' means it must
                # currently be an MI300 series.
                self.qr_comm = QuickAllReduce(group=self.cpu_group, device=self.device)

            if (
                use_top1_custom_ar
                and not use_custom_allreduce
                and self.ca_comm is not None
                and not self.ca_comm.disabled
            ):
                logger.info_once(
                    "SM70 custom top1 argmax resources enabled for group '%s' "
                    "while hidden-state custom all-reduce dispatch remains "
                    "disabled.",
                    self.unique_name or "<unnamed>",
                    scope="global",
                )

            if (
                use_long_prefill_fused_norm
                and self.ca_comm is not None
                and not self.ca_comm.disabled
            ):
                from vllm._custom_ops import try_create_peer_gemma_norm_runtime

                self._peer_gemma_norm = try_create_peer_gemma_norm_runtime(
                    self.cpu_group,
                    self.device,
                    self.rank_in_group,
                    self.world_size,
                    self.ca_comm,
                )

        from .sm70_ring import Sm70RingCommunicator

        self.ring_comm = Sm70RingCommunicator(
            self.cpu_group, self.device, self.unique_name, use_custom_allreduce
        )
        from .sm70_hc_ll import Sm70HcLLCommunicator

        self.hc_ll_comm = Sm70HcLLCommunicator(
            self.cpu_group, self.device, self.unique_name
        )
        self._pynccl_strided_gather = native_collective_device
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        if config is not None:
            admitted = bool(
                self._pynccl_strided_gather
                and _PYNCCL_ALLGATHER
                and self.pynccl_comm is not None
                and not self.pynccl_comm.disabled
            )
            config.kernel_config.collective_kernel_selections[
                "all_gather:" + self.unique_name
            ] = {
                "enabled": admitted,
                "reason": None if admitted else "device_or_existing_pynccl_unavailable",
                "operator": "pynccl_all_gather",
                "scope": "collective_capability",
                "runtime_guards": (
                    "CUDA tensor on communicator device; NCCL-supported dtype"
                ),
                "dtypes": sorted(str(t) for t in _PYNCCL_GATHER_DTYPES),
                "graph_safe": True,
            }
        self.host_reduce_comm = None
        if "tp" in self.unique_name and self.world_size in (2, 4):
            from .host_reduce import HostReduceCommunicator

            self.host_reduce_comm = HostReduceCommunicator(
                self.cpu_group, self.device, self.unique_name
            )
        if self.world_size > 1:
            self._log_all_reduce_backend_selection()

        if self.use_all2all:
            if self.all2all_backend in ("naive", "allgather_reducescatter"):
                from .all2all import AgRsAll2AllManager

                self.all2all_manager = AgRsAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_high_throughput":
                from .all2all import DeepEPHTAll2AllManager

                self.all2all_manager = DeepEPHTAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_low_latency":
                from .all2all import DeepEPLLAll2AllManager

                self.all2all_manager = DeepEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend in (
                "mori_high_throughput",
                "mori_low_latency",
            ):
                from .all2all import MoriAll2AllManager

                self.all2all_manager = MoriAll2AllManager(
                    self.cpu_group, self.all2all_backend
                )
            elif self.all2all_backend == "nixl_ep":
                from .all2all import NixlEPAll2AllManager

                self.all2all_manager = NixlEPAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif (
                self.all2all_backend == "flashinfer_all2allv"
                or self.all2all_backend == "flashinfer_nvlink_two_sided"
            ):
                if self.all2all_backend == "flashinfer_all2allv":
                    logger.warning_once(
                        "'flashinfer_all2allv' is deprecated and has been renamed to"
                        "'flashinfer_nvlink_two_sided'. It will be removed in a future"
                        "release."
                    )
                from .all2all import FlashInferNVLinkTwoSidedManager

                self.all2all_manager = FlashInferNVLinkTwoSidedManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "flashinfer_nvlink_one_sided":
                from .all2all import FlashInferNVLinkOneSidedManager

                self.all2all_manager = FlashInferNVLinkOneSidedManager(self.cpu_group)
            else:
                raise ValueError(f"Unknown all2all backend: {self.all2all_backend}")

            logger.info_once(
                "Using %s all2all manager.",
                self.all2all_manager.__class__.__name__,
                scope="global",
            )

    def _log_all_reduce_backend_selection(self) -> None:
        """Log the all-reduce backends that are active for this group.

        The dispatch chain in ``all_reduce`` tries backends in this order and
        falls through to the next one if the current backend rejects the
        input (size/dtype gates) or is disabled. The list of "enabled"
        backends below is the subset of potential backends that may be
        chosen at dispatch time for this group; the actual per-call choice
        depends on the input tensor.
        """
        all_potential_ar_backends = [
            "NCCL_SYMM_MEM",
            "SM70_RING",
            "HOST_REDUCE",
            "QUICK_REDUCE",
            "FLASHINFER",
            "CUSTOM",
            "SYMM_MEM",
            "PYNCCL",
        ]
        enabled_ar_backends: list[str] = []
        # Mirror the static preconditions of `should_nccl_symm_mem_allreduce`:
        # VLLM_BATCH_INVARIANT off, NCCL symm mem enabled, world_size meets
        # min_world_size, and world_size either has a tuned entry in
        # `custom_ar_preferred_ranges` or is greater than
        # `always_use_above_world_size`. World sizes that fail the latter (e.g.
        # 5/6/7 with the default config) never dispatch NCCL symm mem
        # regardless of input. The per-tensor-size check inside the function
        # stays as a runtime decision.
        nccl_symm_ws_ok = self.world_size >= NCCL_SYMM_MEM_ALL_REDUCE_CONFIG[
            "min_world_size"
        ] and (
            self.world_size
            in NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"]
            or self.world_size
            > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]
        )
        if self.ring_comm.status["enabled"]:
            enabled_ar_backends.append("SM70_RING")
        if (
            self.host_reduce_comm is not None
            and self.host_reduce_comm.status["enabled"]
        ):
            enabled_ar_backends.append("HOST_REDUCE")
        if (
            self.pynccl_comm is not None
            and not self.pynccl_comm.disabled
            and is_symmetric_memory_enabled()
            and not envs.VLLM_BATCH_INVARIANT
            and nccl_symm_ws_ok
        ):
            enabled_ar_backends.append("NCCL_SYMM_MEM")
        if self.qr_comm is not None and not self.qr_comm.disabled:
            enabled_ar_backends.append("QUICK_REDUCE")
        if self.fi_ar_comm is not None and not self.fi_ar_comm.disabled:
            enabled_ar_backends.append("FLASHINFER")
        if (
            self.use_custom_allreduce
            and self.ca_comm is not None
            and not self.ca_comm.disabled
        ):
            enabled_ar_backends.append("CUSTOM")
        if self.symm_mem_comm is not None and not self.symm_mem_comm.disabled:
            enabled_ar_backends.append("SYMM_MEM")
        if self.pynccl_comm is not None and not self.pynccl_comm.disabled:
            enabled_ar_backends.append("PYNCCL")

        logger.info_once(
            "Using %s all-reduce backends (in dispatch order) for group "
            "'%s' out of potential backends: %s.",
            "[" + ", ".join(f"'{b}'" for b in enabled_ar_backends) + "]",
            self.unique_name or "<unnamed>",
            "[" + ", ".join(f"'{b}'" for b in all_potential_ar_backends) + "]",
            scope="global",
        )

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # VLLM_V41_AR_ALLGATHER=1 (default off): small all-gathers as one
        # custom all-reduce of a zero-padded stack (exact: x + 0 == x). On a
        # node-local TP group the push all-reduce costs tens of microseconds
        # where NCCL's LL ring all-gather of a few hundred KiB costs hundreds.
        ca = self.ca_comm
        if (
            _AR_ALLGATHER
            and ca is not None
            and not ca.disabled
            and input_.is_cuda
            and input_.is_contiguous()
            and input_.dtype in (torch.float16, torch.float32, torch.bfloat16)
        ):
            stacked = torch.zeros(
                (self.world_size,) + tuple(input_.shape),
                dtype=input_.dtype,
                device=input_.device,
            )
            stacked[self.rank_in_group].copy_(input_)
            if ca.should_custom_ar(stacked):
                reduced = ca.custom_all_reduce(stacked)
                if reduced is not None:
                    if dim < 0:
                        dim += input_.dim()
                    size = input_.size()
                    return reduced.movedim(0, dim).reshape(
                        size[:dim] + (self.world_size * size[dim],) + size[dim + 1 :]
                    )
        communicator = self.pynccl_comm
        if (
            _PYNCCL_ALLGATHER
            and self._pynccl_strided_gather
            and communicator is not None
            and not communicator.disabled
            and input_.is_cuda
            and input_.device == communicator.device
            and input_.dtype in _PYNCCL_GATHER_DTYPES
            and -input_.ndim <= dim < input_.ndim
        ):
            # Reuse the communicator already initialized for all-reduce. A
            # second lazy ProcessGroupNCCL communicator can exhaust small GPUs.
            return _all_gather_existing_pynccl(
                input_, communicator, self.world_size, dim
            )
        return super().all_gather(input_, dim)

    def all_reduce(self, input_):
        ring_out = self.ring_comm.all_reduce(input_)
        if ring_out is not None:
            self._collective_trace.record("sm70_ring", input_)
            return ring_out
        if self.host_reduce_comm is not None:
            host_out = self.host_reduce_comm.all_reduce(input_)
            if host_out is not None:
                self._collective_trace.record("host_reduce", input_)
                return host_out
        # since currently we perform copy input -> symm_input -> out-of-place AR
        # return symm_output, we don't need to check if input is symmetric
        if self.pynccl_comm is not None and should_nccl_symm_mem_allreduce(
            self.pynccl_comm.world_size, input_
        ):
            out = torch.ops.vllm.all_reduce_symmetric_with_copy(input_)
            if out is not None:
                self._collective_trace.record("nccl_symmetric", input_)
                return out
        # always try quick reduce first, then flashinfer, then custom allreduce,
        # and then pynccl. (quick reduce just for ROCM MI3*)
        qr_comm = self.qr_comm
        if (
            qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce(input_)
        ):
            out = qr_comm.quick_all_reduce(input_)
            assert out is not None
            self._collective_trace.record("quick_reduce", input_)
            return out
        fi_ar_comm = self.fi_ar_comm
        if (
            fi_ar_comm is not None
            and not fi_ar_comm.disabled
            and fi_ar_comm.should_use_fi_ar(input_)
        ):
            out = fi_ar_comm.all_reduce(input_)
            assert out is not None
            self._collective_trace.record("flashinfer", input_)
            return out
        ca_comm = self.ca_comm
        if (
            self.use_custom_allreduce
            and ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(input_)
            and not (0 < _PF_NCCL_AR_BYTES <= input_.numel() * input_.element_size())
        ):
            out = ca_comm.custom_all_reduce(input_)
            assert out is not None
            self._collective_trace.record("custom", input_)
            return out
        symm_mem_comm = self.symm_mem_comm
        if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
            out = symm_mem_comm.all_reduce(input_)
            assert out is not None
            self._collective_trace.record("torch_symm_mem", input_)
            return out
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
            self._collective_trace.record("torch_distributed", input_)
            return out
        assert pynccl_comm is not None
        # Long prefill chunks: reduce large temporaries in place instead of
        # allocating another chunk-sized output (callers use only the result).
        inplace = (
            _INPLACE_AR_MIN > 0
            and input_.numel() >= _INPLACE_AR_MIN
            and input_.is_contiguous()
            and not torch.cuda.is_current_stream_capturing()
        )
        out = pynccl_comm.all_reduce(input_, input_ if inplace else None)
        if out is None:
            # fall back to the default all-reduce using PyTorch.
            # this usually happens during testing.
            # when we run the model, allreduce only happens for the TP
            # group, where we always have either custom allreduce or pynccl.
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
            self._collective_trace.record("torch_distributed_fallback", input_)
        else:
            self._collective_trace.record("pynccl", input_)
        return out

    def all_reduce_sum2(self, input_a, input_b):
        ca_comm = self.ca_comm
        if (
            self.use_custom_allreduce
            and ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(input_a)
            and input_a.shape == input_b.shape
            and input_a.dtype == input_b.dtype
        ):
            out = ca_comm.custom_all_reduce_sum2(input_a, input_b)
            if out is not None:
                self._collective_trace.record("custom_sum2", input_a)
                return out
        if self.host_reduce_comm is not None:
            host_out = self.host_reduce_comm.all_reduce_sum2(input_a, input_b)
            if host_out is not None:
                self._collective_trace.record("host_reduce_sum2", input_a)
                return host_out
        return self.all_reduce(input_a + input_b)

    def all_reduce_gemma_rms_norm(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        allow_shard_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ca_comm = self.ca_comm
        if (
            self.use_custom_allreduce
            and ca_comm is not None
            and ca_comm.can_all_reduce_gemma_rms_norm(input_, residual, weight)
        ):
            return ca_comm.all_reduce_gemma_rms_norm(input_, residual, weight, epsilon)
        if (
            self.use_custom_allreduce
            and ca_comm is not None
            and ca_comm.sm70_tp4_push_buffer_ptrs is not None
            and ca_comm.can_sm70_tp4_all_reduce_gemma_rms_norm(input_, residual, weight)
        ):
            return ca_comm.sm70_tp4_all_reduce_gemma_rms_norm(
                input_, residual, weight, epsilon
            )
        if (
            allow_shard_residual
            and self.use_custom_allreduce
            and ca_comm is not None
            and input_.ndim == 2
            and input_.shape[0] >= 128
            and ca_comm.long_prefill_output_ptrs is not None
        ):
            peer_norm = getattr(self, "_peer_gemma_norm", None)
            if peer_norm is not None and peer_norm.can_use(input_, residual, weight):
                return peer_norm.push_rs_gemma_norm_ag(
                    input_,
                    residual,
                    weight,
                    epsilon,
                    lambda i, r, w, e: self.all_reduce_gemma_rms_norm(
                        i, r, w, e, allow_shard_residual=False
                    ),
                )
            if ca_comm.can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
                input_, residual, weight
            ):
                return ca_comm.sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
                    input_, residual, weight, epsilon
                )
            tiled = self._try_tiled_long_prefill_gemma_rms_norm(
                ca_comm, input_, residual, weight, epsilon
            )
            if tiled is not None:
                return tiled
        return self._fallback_gemma_rms_norm(
            input_, residual, weight, epsilon, force_fp32_residual=False
        )

    def _fallback_gemma_rms_norm(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        *,
        force_fp32_residual: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.layernorm import (
            _sm70_dflash2_gemma_fused_add_rms_norm,
        )

        res = (
            residual.float()
            if (force_fp32_residual and residual.dtype != torch.float32)
            else residual
        )
        return _sm70_dflash2_gemma_fused_add_rms_norm(
            self.all_reduce(input_), res, weight, epsilon
        )

    def _try_tiled_long_prefill_gemma_rms_norm(
        self,
        ca_comm: "CustomAllreduce",
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            ca_comm.disabled
            or self.world_size not in (2, 4)
            or (ca_comm._IS_CAPTURING and torch.cuda.is_current_stream_capturing())
            or not input_.is_cuda
            or input_.dtype != torch.float16
            or input_.ndim != 2
            or input_.shape[1] != 5120
            or residual.shape != input_.shape
            or residual.dtype != torch.float32
            or weight.ndim != 1
            or weight.numel() != 5120
            or weight.dtype not in (torch.float16, torch.float32)
            or not input_.is_contiguous()
            or not residual.is_contiguous()
            or not weight.is_contiguous()
            or not (input_.device == residual.device == weight.device)
        ):
            return None

        row_bytes = 5120 * 2
        max_rows = min(4096 * self.world_size, int(ca_comm.max_size) // row_bytes)
        chunk_rows = (
            (max_rows // 256) * 256
            if max_rows >= 256
            else (max_rows // self.world_size) * self.world_size
        )
        if chunk_rows < self.world_size:
            return None

        total_rows = int(input_.shape[0])
        aligned_rows = (total_rows // self.world_size) * self.world_size
        probe_end = min(aligned_rows, chunk_rows)
        if probe_end <= 0 or not (
            ca_comm.can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
                input_[:probe_end], residual[:probe_end], weight
            )
        ):
            return None

        normalized_out = torch.empty_like(input_)
        residual_out = torch.empty_like(residual, dtype=torch.float32)
        for start in range(0, aligned_rows, chunk_rows):
            end = min(start + chunk_rows, aligned_rows)
            ca_comm.sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
                input_[start:end],
                residual[start:end],
                weight,
                epsilon,
                normalized_out=normalized_out[start:end],
                residual_out=residual_out[start:end],
            )
        if aligned_rows < total_rows:
            norm_tail, res_tail = self.all_reduce_gemma_rms_norm(
                input_[aligned_rows:],
                residual[aligned_rows:],
                weight,
                epsilon,
                allow_shard_residual=False,
            )
            normalized_out[aligned_rows:].copy_(norm_tail)
            residual_out[aligned_rows:].copy_(res_tail)
        return normalized_out, residual_out

    def sm70_tp2_all_reduce_gemma_rms_norm(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ca_comm = self.ca_comm
        if (
            not self.use_custom_allreduce
            or ca_comm is None
            or ca_comm.disabled
            or not ca_comm.can_sm70_tp2_all_reduce_gemma_rms_norm(
                input_, residual, weight
            )
        ):
            return self._fallback_gemma_rms_norm(
                input_, residual, weight, epsilon, force_fp32_residual=True
            )
        return ca_comm.sm70_tp2_all_reduce_gemma_rms_norm(
            input_, residual, weight, epsilon
        )

    # Historical graph entry remains an alias of the shared ordered boundary.
    sm70_tp4_all_reduce_gemma_rms_norm = all_reduce_gemma_rms_norm

    def sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
        self,
        input_: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        peer_norm = getattr(self, "_peer_gemma_norm", None)
        if peer_norm is not None and peer_norm.can_use(input_, residual, weight):
            self._collective_trace.record("sm70_tp4_fused_rs_norm_ag", input_)
            return peer_norm.push_rs_gemma_norm_ag(
                input_,
                residual,
                weight,
                epsilon,
                lambda i, r, w, e: self.all_reduce_gemma_rms_norm(
                    i, r, w, e, allow_shard_residual=False
                ),
            )
        ca_comm = self.ca_comm
        if (
            not self.use_sm70_tp4_long_prefill_fused_norm
            or ca_comm is None
            or ca_comm.disabled
            or not ca_comm.can_sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
                input_, residual, weight
            )
        ):
            raise RuntimeError(
                "SM70 TP4 long-prefill fused collective-norm route was "
                "compiled for an unsupported runtime shape or communicator."
            )
        self._collective_trace.record("sm70_tp4_fused_rs_norm_ag", input_)
        return ca_comm.sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
            input_, residual, weight, epsilon
        )

    def sm70_awq_mlp_down_tile_all_reduce(self, input_):
        if not self.use_sm70_awq_mlp_down_tile_ar:
            return None
        ca_comm = self.ca_comm
        if ca_comm is None or ca_comm.disabled:
            return None
        out = ca_comm.custom_tile_runtime_all_reduce(input_)
        if out is not None:
            self._collective_trace.record("sm70_awq_mlp_down_tile_ar", input_)
        return out

    def sm70_awq_mlp_down_tile_gemm_reduce(
        self,
        input_,
        qweight,
        scales,
        group_size: int,
        k_ld: int,
        q_ld: int,
    ):
        if not self.use_sm70_awq_mlp_down_tile_overlap:
            return None
        ca_comm = self.ca_comm
        if ca_comm is None or ca_comm.disabled:
            return None
        out = ca_comm.awq_mlp_down_tile_gemm_reduce(
            input_,
            qweight,
            scales,
            group_size,
            k_ld,
            q_ld,
            tile_numel=cast(int, self._policy.awq_overlap_tile_numel),
            reducer_blocks=(cast(int, self._policy.awq_overlap_reducer_blocks)),
            kernel_reducer_blocks=(
                cast(int, self._policy.awq_overlap_kernel_reducer_blocks)
            ),
            overlap=bool(self._policy.awq_overlap_side_stream),
        )
        if out is not None:
            self._collective_trace.record("sm70_awq_mlp_down_tile_overlap", input_)
        return out

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        if sizes is not None:
            assert len(sizes) == world_size, f"{len(sizes)} == {world_size}"
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        if sizes is not None and sizes.count(sizes[0]) != len(sizes):
            pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)
        else:
            pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.send(tensor, dst)
        else:
            torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        if self.world_size == 1:
            return tensor

        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.broadcast(tensor, src)
            return tensor
        else:
            raise ValueError("No PyNCCL communicator found")

    def destroy(self):
        peer_norm = getattr(self, "_peer_gemma_norm", None)
        if peer_norm is not None:
            peer_norm.close()
            self._peer_gemma_norm = None
        hc_ll_comm = getattr(self, "hc_ll_comm", None)
        if hc_ll_comm is not None:
            hc_ll_comm.close()
        ring_comm = getattr(self, "ring_comm", None)
        if ring_comm is not None:
            ring_comm.close()
        host_reduce_comm = getattr(self, "host_reduce_comm", None)
        if host_reduce_comm is not None:
            host_reduce_comm.close()
        if self.pynccl_comm is not None:
            self.pynccl_comm.destroy()
            self.pynccl_comm = None
        if self.ca_comm is not None:
            self.ca_comm = None
        if self.fi_ar_comm is not None:
            self.fi_ar_comm.destroy()
            self.fi_ar_comm = None
        if self.all2all_manager is not None:
            self.all2all_manager.destroy()
            self.all2all_manager = None  # type: ignore[assignment]

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None and not pynccl_comm.disabled

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        def _all_gather_single(input_: torch.Tensor, sizes: list[int] | None = None):
            input_size = input_.size()
            if sizes is not None:
                assert len(sizes) == world_size
                assert input_.shape[dim] == sizes[self.rank_in_group], (
                    f"{input_.shape[dim]} != {sizes[self.rank_in_group]}"
                )
                output_size = (sum(sizes),) + input_size[1:]
            else:
                output_size = (input_size[0] * world_size,) + input_size[1:]
            # Allocate output tensor.
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            if sizes is not None:
                pynccl_comm.all_gatherv(output_tensor, input_, sizes=sizes)
            else:
                pynccl_comm.all_gather(output_tensor, input_)
            return output_tensor

        if isinstance(input_, torch.Tensor):
            return _all_gather_single(input_, sizes)

        output_list = []
        pynccl_comm.group_start()
        for inp in input_:
            output_list.append(_all_gather_single(inp, sizes=sizes))
        pynccl_comm.group_end()

        return output_list

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """

        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch_router_logits(
            hidden_states,
            router_logits,
            is_sequence_parallel,
            extra_tensors,
        )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )

    def batch_isend_irecv(self, p2p_ops: list):
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.batch_isend_irecv(p2p_ops)
        else:
            raise ValueError("No PyNCCL communicator found")
