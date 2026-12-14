# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dedicated CPU-offload process for PLE embedding layers.

This module implements a standalone process that:
1. Loads only the :class:`PleOffloadLayer` weights into CPU memory.
2. Accepts per-step computation requests from GPU worker processes.
3. Runs ``forward_impl()`` on CPU, copies results to every TP worker's GPU
   output buffer for the requesting DP rank, and signals the corresponding
   IPC semaphore.

The TP workers within one DP rank receive identical inputs, so the CPU result
is computed once per DP rank and fanned out to all of its TP ranks.

Class structure mirrors the GPU worker pattern in multiproc_executor.py:

  PleOffloadWorkerHandle -- handle held by the spawning GPU worker
  PleOffloadWorker       -- process lifecycle and READY handshake
  PleOffloadRunner       -- owns weights and serves inference requests
"""

import contextlib
import ctypes
import multiprocessing.process
import os
import signal
import tempfile
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from typing import Any, cast

import msgspec
import psutil
import torch
import torch.distributed as dist
import zmq
from cuda.bindings import driver as cuda_driver

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.ple.host_result import (
    publish_host_flag,
    wait_host_resets,
)
from vllm.model_executor.layers.ple_offload_layer import (
    CpuGpuSemaphore,
    PleOffloadLayer,
    mark_as_offload_worker,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.gguf_loader import GGUFModelLoader
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.model_executor.model_loader.weight_utils import initialize_dummy_weights
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.system_utils import decorate_logs, get_mp_context
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.ple_offload.draft_prefetch import DraftRowPrefetcher
from vllm.v1.ple_offload.fast_lane import FastLaneOwner
from vllm.v1.ple_offload.protocol import (
    _PLE_OFFLOAD_REQUEST_DECODER,
    PleOffloadRegistration,
    PleOffloadRequest,
)

logger = init_logger(__name__)


def _configure_ple_numa_locality(vllm_config: VllmConfig) -> int | None:
    """Use GPU-local CPUs without imposing a single-node memory hard limit.

    PLE tables can occupy tens of GiB. Inheriting ``numactl --membind`` from
    the spawning GPU worker can therefore swap a large part of the table even
    when another local NUMA node has ample RAM. Use local-first allocation,
    which retains NUMA locality but permits normal fallback under pressure,
    and bind future CPU lookup threads to the first visible GPU's node.
    """
    if not envs.VLLM_PLE_OFFLOAD_AUTO_NUMA or not hasattr(os, "sched_setaffinity"):
        return None

    try:
        from vllm.platforms import current_platform
        from vllm.utils.cpu_resource_utils import get_allowed_cpu_list

        parallel_config = vllm_config.parallel_config
        numa_nodes = parallel_config.numa_bind_nodes
        if numa_nodes is None:
            numa_nodes = current_platform.get_all_device_numa_nodes()
        if not numa_nodes:
            logger.warning(
                "PLE automatic NUMA placement skipped: GPU topology is unavailable."
            )
            return None

        target_node = int(numa_nodes[0])
        allowed_cpus = set(os.sched_getaffinity(0))
        local_cpus = {
            cpu.id
            for cpu in get_allowed_cpu_list()
            if cpu.numa_node == target_node and cpu.id in allowed_cpus
        }
        if not local_cpus:
            logger.warning(
                "PLE automatic NUMA placement skipped: no allowed CPU belongs "
                "to GPU-local NUMA node %d.",
                target_node,
            )
            return None

    except Exception as error:
        # Placement is an optimization. Keep the existing functional path on
        # platforms or containers that cannot expose/change NUMA affinity.
        logger.warning("PLE automatic NUMA placement failed: %s", error)
        return None

    # A PLE child spawned from a NUMA-bound GPU worker inherits its strict
    # MPOL_BIND policy. Relax only this child to local-first allocation so a
    # table larger than one node can spill into other host RAM, not swap. Keep
    # this best-effort step independent from CPU affinity: containers often
    # permit sched_setaffinity while denying set_mempolicy.
    memory_policy = "inherited"
    try:
        from vllm.utils.numa_utils import get_libnuma

        libnuma = get_libnuma()
        if libnuma is not None and libnuma.numa_available() >= 0:
            libnuma.numa_set_localalloc()
            # numa_set_localalloc() has a void C signature and some libnuma
            # builds only print when set_mempolicy is denied. Read the policy
            # back before claiming that the strict inherited bind was relaxed.
            policy_mode = ctypes.c_int(-1)
            status = libnuma.get_mempolicy(
                ctypes.byref(policy_mode),
                None,
                ctypes.c_ulong(0),
                None,
                ctypes.c_ulong(0),
            )
            if status != 0 or policy_mode.value != 4:  # MPOL_LOCAL
                raise OSError(
                    "numa_set_localalloc did not install MPOL_LOCAL "
                    f"(status={status}, mode={policy_mode.value})"
                )
            memory_policy = "local-first with host-RAM fallback"
    except Exception as error:
        logger.warning(
            "PLE could not relax its inherited NUMA memory policy: %s", error
        )

    try:
        os.sched_setaffinity(0, local_cpus)
    except Exception as error:
        logger.warning("PLE automatic CPU affinity failed: %s", error)
        return None

    logger.info(
        "PLE CPU lookup affinity: GPU-local NUMA node %d, CPUs %s; "
        "memory policy is %s.",
        target_node,
        ",".join(str(cpu) for cpu in sorted(local_cpus)),
        memory_policy,
    )
    return target_node


def _iter_unique_module_storage_views(
    modules: Iterable[torch.nn.Module],
) -> Iterable[torch.Tensor]:
    """Yield one byte view spanning each unique materialized CPU storage."""
    seen: set[tuple[str, int, int]] = set()
    for module in modules:
        tensors = (*module.parameters(), *module.buffers())
        for tensor in tensors:
            if tensor.device.type == "meta":
                continue
            storage = tensor.untyped_storage()
            storage_bytes = storage.nbytes()
            key = (str(tensor.device), storage.data_ptr(), storage_bytes)
            if key in seen:
                continue
            seen.add(key)
            yield torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage,
                0,
                (storage_bytes,),
                (1,),
            )


def _estimate_module_storage_bytes(modules: Iterable[torch.nn.Module]) -> int:
    """Return unique materialized parameter and buffer storage bytes."""
    return sum(view.numel() for view in _iter_unique_module_storage_views(modules))


def _prefault_module_storage(modules: Iterable[torch.nn.Module]) -> int:
    """Bring offloaded table pages back to RAM when host capacity permits."""
    if not envs.VLLM_PLE_OFFLOAD_PREFAULT:
        return 0

    active_modules = []
    for module in modules:
        if isinstance(module, PleOffloadLayer) and not module.needs_weight_prefault():
            logger.info(
                "Skipping PLE RAM prefault for %s: registered ranks own all rows.",
                type(module).__name__,
            )
        else:
            active_modules.append(module)
    storage_views = list(_iter_unique_module_storage_views(active_modules))
    required_bytes = sum(view.numel() for view in storage_views)
    if required_bytes == 0:
        return 0

    process = psutil.Process(os.getpid())
    process_info = process.memory_full_info()
    resident_bytes = process_info.rss
    swap_bytes_before = int(getattr(process_info, "swap", 0))

    def _effective_host_mem() -> tuple[int, int]:
        """Return (effective_total, effective_available) bytes honoring cgroups."""
        try:
            from vllm.sm70_profiles.hardware import read_host_memory

            snap = read_host_memory()
            if snap.effective_total_bytes > 0:
                return snap.effective_total_bytes, snap.effective_available_bytes
        except Exception:  # noqa: BLE001
            pass
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)

    eff_total, eff_avail = _effective_host_mem()
    headroom_bytes = max(4 * GiB_bytes, eff_total // 10)
    missing_bytes = min(
        required_bytes,
        max(required_bytes - resident_bytes, swap_bytes_before, 0),
    )
    if missing_bytes + headroom_bytes > eff_avail:
        logger.warning(
            "Skipping PLE RAM prefault: %.2f GiB may be non-resident, but "
            "only %.2f GiB host RAM is available with %.2f GiB reserved "
            "as runtime headroom.",
            missing_bytes / GiB_bytes,
            eff_avail / GiB_bytes,
            headroom_bytes / GiB_bytes,
        )
        return 0

    page_bytes = int(os.sysconf("SC_PAGE_SIZE"))
    # Small steps: this runs beside the serving loop, so return the GIL often
    # and abort early if host/cgroup headroom tightens mid-prefault.
    chunk_bytes = 16 * 1024 * 1024
    check_interval_bytes = 128 * 1024 * 1024
    checksum = 0
    touched_bytes = 0
    since_check = 0
    aborted_early = False
    started = time.perf_counter()
    for view in storage_views:
        for start in range(0, view.numel(), chunk_bytes):
            end = min(start + chunk_bytes, view.numel())
            page_heads = view[start:end:page_bytes]
            checksum ^= int(page_heads.sum(dtype=torch.int64).item())
            step_bytes = end - start
            touched_bytes += step_bytes
            since_check += step_bytes
            if since_check >= check_interval_bytes:
                since_check = 0
                _, cur_avail = _effective_host_mem()
                if cur_avail < headroom_bytes:
                    aborted_early = True
                    logger.warning(
                        "Stopping PLE RAM prefault early after %.2f / %.2f GiB: "
                        "available host/cgroup RAM dropped to %.2f GiB "
                        "(reserved headroom %.2f GiB).",
                        touched_bytes / GiB_bytes,
                        required_bytes / GiB_bytes,
                        cur_avail / GiB_bytes,
                        headroom_bytes / GiB_bytes,
                    )
                    break
        if aborted_early:
            break
    elapsed = time.perf_counter() - started
    full_info = process.memory_full_info()
    swap_bytes = int(getattr(full_info, "swap", 0))
    logger.info(
        "PLE RAM prefault touched %.2f GiB in %.2f s "
        "(process RSS %.2f GiB, swap %.2f -> %.2f GiB).",
        touched_bytes / GiB_bytes,
        elapsed,
        full_info.rss / GiB_bytes,
        swap_bytes_before / GiB_bytes,
        swap_bytes / GiB_bytes,
    )
    del checksum
    return touched_bytes


def _log_ple_host_memory_capacity(layers: Iterable[PleOffloadLayer]) -> int:
    """Report whether PLE weights can remain resident without swap pressure."""
    required_bytes = _estimate_module_storage_bytes(layers)
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    # Leave enough memory for the API process, model workers, page tables, and
    # transient request buffers. This is a warning threshold, not an artificial
    # model or checkpoint admission gate.
    headroom_bytes = max(4 * GiB_bytes, memory.total // 10)
    logger.info(
        "PLE host-memory requirement: %.2f GiB weights/buffers, %.2f GiB "
        "currently available of %.2f GiB total (%.2f GiB swap in use).",
        required_bytes / GiB_bytes,
        memory.available / GiB_bytes,
        memory.total / GiB_bytes,
        swap.used / GiB_bytes,
    )
    if required_bytes + headroom_bytes > memory.available:
        logger.warning(
            "PLE CPU offload may page its %.2f GiB table: only %.2f GiB host "
            "RAM is currently available and %.2f GiB is reserved as runtime "
            "headroom. Paging causes severe, input-dependent prefill and "
            "decode latency. Free host memory, add RAM, or disable PLE CPU "
            "offload when the table fits on the accelerators.",
            required_bytes / GiB_bytes,
            memory.available / GiB_bytes,
            headroom_bytes / GiB_bytes,
        )
    return required_bytes


@dataclass
class PleOffloadOutputTarget:
    """GPU output destination and semaphore for one TP worker."""

    tp_rank: int
    gpu_output_buffer: torch.Tensor | None  # CUDA IPC for legacy transport
    sem: CpuGpuSemaphore  # semaphore paired with gpu_output_buffer
    copy_stream: torch.cuda.Stream | None
    cpu_output_buffer: torch.Tensor | None = None


@dataclass
class PleOffloadInputBuffers:
    """Shared-memory input buffers registered for one DP rank."""

    input_ids_buf: torch.Tensor  # int32 (max_num_tokens,)
    query_start_loc_buf: torch.Tensor  # int32 (max_num_reqs + 1,)
    ngram_context_buf: torch.Tensor | None  # int32 (max_num_reqs, ngram_context_len)
    request_done_buf: torch.Tensor | None = None  # int64 (1,), last finished seq


# prctl(2) option naming the one process allowed to ptrace this one.
# The offload worker pulls file descriptors out of the GPU workers while
# it unpickles their registrations (the CUDA IPC ref-counter transfer in
# some torch builds resolves the sender's fd with pidfd_getfd).
# pidfd_getfd needs PTRACE_MODE_ATTACH_REALCREDS on the fd owner, and
# under Yama ptrace_scope=1 (the default on Ubuntu and Debian) a non-root
# process may only ptrace its own descendants: the offload worker is a
# child of one GPU worker and unrelated to the rest, so every pull is
# denied and startup dies with "pidfd_getfd: Operation not permitted"
# (issue #1815). PR_SET_PTRACER lets each GPU worker name the offload
# worker as its allowed tracer, which is the permission pidfd_getfd
# checks.
_PR_SET_PTRACER = 0x59616D61

_ptracer_designated: set[int] = set()


def _designate_ptracer(pid: int) -> bool:
    """Allow ``pid`` to ptrace this process (best effort, Linux only).

    Returns True when the designation is in place. Never raises: when it
    cannot be made, registration proceeds as before and a denied fd pull
    surfaces the descriptive error from accept_registrations instead.
    """
    if pid <= 0:
        return False
    if pid == os.getpid() or pid in _ptracer_designated:
        return True
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PTRACER, ctypes.c_ulong(pid)) != 0:
            return False
    except (AttributeError, OSError):
        return False
    _ptracer_designated.add(pid)
    return True


def _offload_pid_path(ipc_addr: str) -> str | None:
    """Sidecar file where the spawning worker publishes the offload pid."""
    if not ipc_addr.startswith("ipc://"):
        return None
    return ipc_addr[len("ipc://"):] + ".pid"


def _publish_offload_pid(ipc_addr: str, pid: int) -> None:
    """Record the offload worker pid next to its IPC socket (best effort)."""
    path = _offload_pid_path(ipc_addr)
    if path is None:
        return
    with contextlib.suppress(OSError):
        with open(path, "w") as pid_file:
            pid_file.write(f"{pid}\n")


def designate_offload_ptracer(ipc_addr: str) -> None:
    """Designate the offload worker as this process's allowed tracer.

    Called by every GPU worker before it sends its registration, so the
    offload worker may pull this worker's file descriptors regardless of
    the Yama ptrace_scope. The spawning worker designates directly in
    make_process; the sidecar pid file is how the other local workers
    learn the pid. Best effort and idempotent.
    """
    path = _offload_pid_path(ipc_addr)
    if path is None:
        return
    deadline = time.monotonic() + 30.0
    while True:
        pid = -1
        try:
            with open(path) as pid_file:
                pid = int(pid_file.read().strip())
        except (OSError, ValueError):
            pass
        if pid > 0:
            _designate_ptracer(pid)
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.1)


def _looks_like_fd_pull_denial(error: BaseException) -> bool:
    """True for a pidfd_getfd permission failure anywhere in the chain."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, PermissionError) or "pidfd" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


@dataclass
class PleOffloadWorkerHandle:
    """Resources owned by the GPU worker that spawned the offload process."""

    proc: Any
    death_writer: Connection | None
    ready_pipe_reader: Connection | None
    row_readers: dict[str, Any] = field(default_factory=dict)
    # Background thread running proc.start(), and any error it raised.
    starter: threading.Thread | None = None
    start_error: BaseException | None = None
    # Sidecar file publishing the offload worker pid (removed on close).
    pid_path: str | None = None

    def join_starter(self) -> None:
        """Wait for the background start; re-raise its error once."""
        if self.starter is not None:
            self.starter.join()
            self.starter = None
        if self.start_error is not None:
            error, self.start_error = self.start_error, None
            raise RuntimeError("PLE offload worker failed to start") from error

    def close(self) -> None:
        """Release all process resources. Safe to call more than once."""
        with contextlib.suppress(RuntimeError):
            self.join_starter()
        if self.ready_pipe_reader is not None:
            self.ready_pipe_reader.close()
            self.ready_pipe_reader = None
        if self.death_writer is not None:
            self.death_writer.close()
            self.death_writer = None
        if self.pid_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(self.pid_path)
            self.pid_path = None
        # First allow the child to exit after observing the closed death pipe.
        if self.proc.is_alive():
            self.proc.join(timeout=5)
        # Fall back to SIGTERM if graceful shutdown times out.
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=5)
        # Use SIGKILL as the final fallback for a stuck child.
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(timeout=5)


def _init_offload_distributed() -> None:
    """Initialize the single-rank Gloo world required by TP-aware layers."""
    if dist.is_initialized():
        return

    # VocabParallelEmbedding reads the TP process group during construction.
    # The offload process owns the full embedding table, so it uses an isolated
    # TP1/PP1 Gloo world and never joins the GPU workers' NCCL groups.
    store_dir = tempfile.mkdtemp(prefix="vllm_ple_offload_")
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{store_dir}/store",
        local_rank=0,
        backend="gloo",
    )
    # initialize_model_parallel reads the active VllmConfig in the current
    # vLLM version. Explicitly configure DP1/TP1/PP1 to match the isolated
    # world, regardless of any DP environment variables inherited from the GPU
    # worker. ParallelConfig takes those variables at construction and
    # VllmConfig.__post_init__ derives the participating devices from them, so
    # the parallel config is reduced to DP1 before the VllmConfig is built: a DP
    # rank that sees only its own GPU would otherwise look up the device at its
    # inherited local DP rank. The real DP/TP configuration is used later for
    # model construction, registration, and request routing.
    offload_parallel_config = ParallelConfig()
    offload_parallel_config.data_parallel_size = 1
    offload_parallel_config.data_parallel_size_local = 1
    offload_parallel_config.data_parallel_rank = 0
    offload_parallel_config.data_parallel_rank_local = 0
    offload_parallel_config.data_parallel_index = 0
    offload_parallel_config.tensor_parallel_size = 1
    offload_parallel_config.pipeline_parallel_size = 1
    offload_parallel_config.prefill_context_parallel_size = 1
    offload_parallel_config.decode_context_parallel_size = 1
    offload_parallel_config.world_size = 1
    offload_parallel_config.nnodes = 1
    offload_parallel_config.node_rank = 0
    offload_config = VllmConfig(parallel_config=offload_parallel_config)
    with set_current_vllm_config(offload_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            backend="gloo",
        )
    logger.info(
        "Distributed environment initialized (backend=gloo, rank=0, world_size=1)."
    )


class PleOffloadWorker:
    """Manage process creation, READY handshake, and the child entry point."""

    READY_STR = "READY"

    @staticmethod
    def make_process(
        vllm_config: VllmConfig,
        num_workers: int,
        ipc_addr: str,
    ) -> PleOffloadWorkerHandle:
        """Spawn one CPU offload process for all local DP and TP workers."""
        context = get_mp_context()
        ready_reader, ready_writer = context.Pipe(duplex=False)
        death_reader, death_writer = context.Pipe(duplex=False)
        proc = context.Process(
            target=PleOffloadWorker.proc_main,
            kwargs={
                "vllm_config": vllm_config,
                "num_workers": num_workers,
                "ipc_addr": ipc_addr,
                "ready_pipe": (ready_reader, ready_writer),
                "death_pipe": death_reader,
            },
            name="PleOffloadWorker",
            daemon=True,
        )

        handle = PleOffloadWorkerHandle(
            proc=proc,
            death_writer=death_writer,
            ready_pipe_reader=ready_reader,
        )
        handle.pid_path = _offload_pid_path(ipc_addr)

        def start() -> None:
            # Python normally forbids a daemon WorkerProc from spawning
            # children. vLLM owns this process through death_pipe and explicit
            # shutdown, so temporarily clear the daemon flag while the child
            # is created.
            parent = multiprocessing.process._current_process  # type: ignore[attr-defined]
            saved_daemon = parent._config.get("daemon")
            parent._config["daemon"] = False
            try:
                proc.start()
            except BaseException as error:  # surfaced by wait_for_ready
                handle.start_error = error
            else:
                # The offload worker pulls this worker's file descriptors
                # while unpickling its registration. Under Yama
                # ptrace_scope=1 a non-root offload worker may not do that
                # unless this worker designates it as its tracer (issue
                # #1815). Designate here, and publish the pid so the other
                # local workers can designate it before they register.
                if proc.pid is not None:
                    _designate_ptracer(proc.pid)
                    _publish_offload_pid(ipc_addr, proc.pid)
            finally:
                parent._config["daemon"] = saved_daemon
                ready_writer.close()

        # Under spawn, start() blocks until the child has unpickled the config,
        # which first imports vLLM (~15-20 s). Start it in the background so
        # the spawning rank loads its weights meanwhile.
        handle.starter = threading.Thread(
            target=start, name="ple-offload-start", daemon=True
        )
        handle.starter.start()
        return handle

    @staticmethod
    def wait_for_ready(handle: PleOffloadWorkerHandle) -> None:
        """Wait until weights and all GPU registrations are ready to serve."""
        handle.join_starter()
        reader = handle.ready_pipe_reader
        if reader is None:
            return
        if not reader.poll(envs.VLLM_PLE_OFFLOAD_READY_TIMEOUT):
            raise TimeoutError(
                "PLE offload worker did not become ready within "
                f"{envs.VLLM_PLE_OFFLOAD_READY_TIMEOUT}s."
            )
        try:
            message = reader.recv()
        except EOFError as error:
            raise RuntimeError("PLE offload worker exited during startup") from error
        finally:
            reader.close()
            handle.ready_pipe_reader = None
        if message.get("status") != PleOffloadWorker.READY_STR:
            raise RuntimeError(
                "PLE offload worker failed during startup: "
                f"{message.get('error', 'unknown error')}"
            )
        layer_names = message["layer_names"]
        handle.row_readers = message.get("row_readers", {})
        logger.info(
            "Worker ready - %d PleOffloadLayer(s): %s",
            len(layer_names),
            layer_names,
        )

    @staticmethod
    def proc_main(
        vllm_config: VllmConfig,
        num_workers: int,
        ipc_addr: str,
        ready_pipe: tuple[Connection, Connection],
        death_pipe: Connection,
    ) -> None:
        """Load PLE weights, accept registrations, and run the request loop."""
        decorate_logs("PleOffloadWorker")
        _configure_ple_numa_locality(vllm_config)
        with contextlib.suppress(Exception):
            get_aff = getattr(os, "sched_getaffinity", None)
            avail_cpus = len(get_aff(0)) if callable(get_aff) else (os.cpu_count() or 4)
            ple_threads = max(1, min(4, avail_cpus))
            if torch.get_num_threads() < ple_threads:
                torch.set_num_threads(ple_threads)
        ready_reader, ready_writer = ready_pipe
        ready_reader.close()
        shutdown_event = threading.Event()

        def monitor_parent() -> None:
            try:
                death_pipe.recv()
            except EOFError:
                logger.info("Parent exited, shutting down.")
                shutdown_event.set()

        def handle_signal(_signum: int, _frame: object) -> None:
            shutdown_event.set()

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        threading.Thread(
            target=monitor_parent,
            daemon=True,
            name="PleOffloadDeathMonitor",
        ).start()

        zmq_context: zmq.Context | None = None
        pull_socket: zmq.Socket | None = None
        try:
            # The flag lets PleOffloadLayer subclasses execute their complete
            # constructors instead of becoming empty GPU-worker placeholders.
            mark_as_offload_worker()

            # Initialize Gloo before installing the real VllmConfig. This keeps
            # the CPU process in an isolated rank-zero, world-size-one group.
            vllm_config.parallel_config.communication.pp_layer_partition = None
            _init_offload_distributed()

            # Model components read the active VllmConfig while the meta model
            # is constructed, so keep the context around runner initialization.
            with set_current_vllm_config(vllm_config):
                runner = PleOffloadRunner(vllm_config)

            zmq_context = zmq.Context()
            pull_socket = zmq_context.socket(zmq.PULL)
            pull_socket.bind(ipc_addr)
            logger.info(
                "Bound IPC address %s; waiting for %d GPU worker registration(s).",
                ipc_addr,
                num_workers,
            )

            # READY means that the process can immediately serve requests. Wait
            # for every DP/TP worker to register before notifying the parent.
            runner.accept_registrations(pull_socket, num_workers)
            # Prefault only warms pages of the disk-backed table: rows are
            # served from the same mapping meanwhile. Touching ~26 GiB took
            # ~2 min, all of it on the startup critical path.
            threading.Thread(
                target=_prefault_module_storage,
                args=(list(runner._layers.values()),),
                name="ple-prefault",
                daemon=True,
            ).start()
            ready_writer.send(
                {
                    "status": PleOffloadWorker.READY_STR,
                    "layer_names": sorted(runner.layer_names),
                    "row_readers": vllm_config.kernel_config.ple_disk_row_readers,
                }
            )
            ready_writer.close()
            ready_writer = None  # type: ignore[assignment]

            runner.busy_loop(pull_socket, shutdown_event)
        except Exception as error:
            logger.exception("Unexpected failure in PLE offload worker.")
            if ready_writer is not None:
                with contextlib.suppress(Exception):
                    ready_writer.send({"status": "FAILURE", "error": repr(error)})
            raise
        finally:
            if pull_socket is not None:
                pull_socket.close(linger=0)
            if zmq_context is not None:
                zmq_context.term()
            if ready_writer is not None:
                ready_writer.close()
            death_pipe.close()


class PleOffloadRunner:
    """Own all discovered PLE tables and serve every local DP rank."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self._clamp_input_ids = (
            getattr(vllm_config, "speculative_config", None) is not None
        )
        # name -> PleOffloadLayer (CPU)
        self._layers: dict[str, PleOffloadLayer] = {}
        # dp_rank -> layer_name -> one destination per TP rank
        self._worker_targets: dict[int, dict[str, list[PleOffloadOutputTarget]]] = {}
        # Each (dp_rank, layer_name) pair owns a separate pinned scratch buffer.
        # Sharing one buffer is unsafe because an asynchronous H2D copy may still
        # be reading it when another layer or DP rank starts writing.
        self._pinned_bufs: dict[int, dict[str, torch.Tensor]] = {}
        # Shared-memory inputs are registered once per DP rank by TP rank zero.
        self._input_bufs: dict[int, PleOffloadInputBuffers] = {}
        self._load_weights()

    @property
    def layer_names(self) -> list[str]:
        """Return PleOffloadLayer names in model traversal order."""
        return list(self._layers)

    def _load_weights(self) -> None:
        """Load only :class:`PleOffloadLayer` subtrees into CPU memory.

        Strategy:
        1. Build the entire model on ``meta`` so non-offloaded parameters use no
           physical memory. PleOffloadLayer constructors explicitly target CPU.
        2. Discover all PleOffloadLayer modules from the complete model.
        3. Stream the checkpoint through a prefix filter so only matching PLE
           tensors are materialized and passed to ``model.load_weights``.
        4. Run post-load processing only on the CPU-owned PLE subtrees.
        """
        model_config = self.vllm_config.model_config
        load_config = self.vllm_config.load_config
        if load_config.safetensors_load_strategy == "direct":
            # This process needs only the PLE tensors, and the disk tier serves
            # them from the mapped checkpoint (file-backed shards). O_DIRECT
            # would copy the tables into anonymous memory and read every other
            # tensor of the checkpoint only to drop it; the lazy mapping reads
            # just the PLE pages.
            load_config = replace(load_config, safetensors_load_strategy="lazy")

        # Step 1: build complete structure, while only PLE subtrees allocate CPU
        # memory. All transformer, MoE, and vision parameters remain on meta.
        logger.info("Initializing model structure for PLE weight discovery ...")
        model_dtype = cast(torch.dtype, model_config.dtype)
        with set_default_torch_dtype(model_dtype), torch.device("meta"):
            model = initialize_model(
                vllm_config=self.vllm_config,
                model_config=model_config,
            )

        # Step 2: preserve named_modules DFS order so CPU execution follows the
        # same layer order as the GPU model forward.
        offload_layers = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, PleOffloadLayer)
        }
        if not offload_layers:
            raise RuntimeError(
                "VLLM_PLE_CPU_OFFLOAD is enabled, but no PleOffloadLayer "
                "was found in the initialized model"
            )
        logger.info(
            "Found %d PleOffloadLayer(s): %s",
            len(offload_layers),
            sorted(offload_layers),
        )
        _log_ple_host_memory_capacity(offload_layers.values())
        offload_prefixes = tuple(f"{name}." for name in offload_layers)

        # Step 3: filter checkpoint tensors before model.load_weights(). The
        # conditional-generation checkpoint uses HF names such as
        # ``model.language_model.*`` while named_modules exposes mapped vLLM
        # names such as ``language_model.model.*``. Apply the model mapper only
        # for matching, then yield the original pair so load_weights performs
        # its normal single mapping pass.
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        matched_checkpoint_tensors = 0

        def is_offload_weight(weight_name: str) -> bool:
            mapped_name: str | None = weight_name
            if mapper is not None:
                mapped_names = mapper.apply_list([weight_name])
                mapped_name = mapped_names[0] if mapped_names else None
            return mapped_name is not None and mapped_name.startswith(offload_prefixes)

        def offload_only_iter(
            weights: Iterable[tuple[str, torch.Tensor]],
        ) -> Iterable[tuple[str, torch.Tensor]]:
            nonlocal matched_checkpoint_tensors
            for weight_name, tensor in weights:
                if is_offload_weight(weight_name):
                    matched_checkpoint_tensors += 1
                    yield weight_name, tensor

        loader = get_model_loader(load_config)
        if isinstance(loader, DummyModelLoader):
            logger.info(
                "Initializing dummy weights for %d PleOffloadLayer(s) ...",
                len(offload_layers),
            )
            for layer in offload_layers.values():
                initialize_dummy_weights(layer, model_config)
        elif isinstance(loader, (DefaultModelLoader, GGUFModelLoader)):
            # Skip the rest before it is touched: handing out even a mapped
            # tensor reads it with readahead, which made this process read the
            # whole checkpoint through the page cache (2026-09-29, Flash-Next).
            all_weights = loader.get_all_weights(
                model_config,
                model,
                skip_weight=lambda name: not is_offload_weight(name),
            )
            loaded_params = model.load_weights(offload_only_iter(all_weights))
            if matched_checkpoint_tensors == 0:
                raise RuntimeError(
                    "PLE offload checkpoint filter matched no weights for "
                    f"layers: {sorted(offload_layers)}"
                )

            expected_offload_params = {
                f"{layer_name}.{param_name}"
                for layer_name, layer in offload_layers.items()
                for param_name, _ in layer.named_parameters()
            }
            loaded_offload_entries = {
                name for name in loaded_params if name.startswith(offload_prefixes)
            }
            loaded_expected_params = expected_offload_params.intersection(loaded_params)
            missing_offload_params = sorted(
                expected_offload_params.difference(loaded_expected_params)
            )
            if missing_offload_params:
                raise RuntimeError(
                    "PLE offload checkpoint did not load all materialized "
                    f"parameters: {missing_offload_params}"
                )
            logger.info(
                "PLE offload matched %d checkpoint tensor(s), loaded %d "
                "offload entries, and verified %d/%d materialized "
                "parameter(s) for layers: %s",
                matched_checkpoint_tensors,
                len(loaded_offload_entries),
                len(loaded_expected_params),
                len(expected_offload_params),
                sorted(offload_layers),
            )
        else:
            raise NotImplementedError(
                "PLE offload requires the default, GGUF or dummy model loader, got "
                f"{type(loader).__name__}"
            )

        # Step 4: post-load processing is restricted to CPU-owned PLE modules;
        # the remainder of the model is still on meta and must not be visited.
        for layer in offload_layers.values():
            process_weights_after_loading(layer, model_config, torch.device("cpu"))

        self._layers.update(offload_layers)
        del model
        logger.info("PLE weight loading complete.")

    def accept_registrations(
        self,
        pull_socket: zmq.Socket,
        num_workers: int,
    ) -> None:
        """Receive every local DP/TP worker's IPC and shared-memory buffers."""
        logger.info("Waiting for %d GPU worker registration(s) ...", num_workers)
        registrations: list[PleOffloadRegistration] = []
        for index in range(num_workers):
            try:
                item = ForkingPickler.loads(pull_socket.recv())
            except Exception as error:
                if _looks_like_fd_pull_denial(error):
                    raise RuntimeError(
                        "PLE offload worker could not pull a file "
                        "descriptor from a GPU worker: pidfd_getfd was "
                        "denied. This happens when the engine runs as a "
                        "non-root user under Yama ptrace_scope >= 1 "
                        "(check /proc/sys/kernel/yama/ptrace_scope): the "
                        "offload worker is not a descendant of the GPU "
                        "workers, so it may not ptrace them. GPU workers "
                        "designate the offload worker as their tracer at "
                        "startup; if this persists, grant the service "
                        "CAP_SYS_PTRACE (for example systemd "
                        "AmbientCapabilities=CAP_SYS_PTRACE) or lower "
                        "ptrace_scope."
                    ) from error
                raise
            if not isinstance(item, PleOffloadRegistration):
                raise RuntimeError(
                    "Expected PleOffloadRegistration during setup, got "
                    f"{type(item).__name__} ({index + 1}/{num_workers})"
                )
            registrations.append(item)
            logger.info(
                "GPU worker %d registered (dp_rank=%d, tp_rank=%d, layers=%s).",
                item.worker_id,
                item.dp_rank,
                item.tp_rank,
                sorted(item.gpu_output_buffers),
            )

        dp_size = self.vllm_config.parallel_config.data_parallel_size
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        if num_workers != dp_size * tp_size:
            raise RuntimeError(
                f"Expected {dp_size * tp_size} registrations for DP={dp_size}, "
                f"TP={tp_size}, got {num_workers}"
            )

        registrations_by_dp: dict[int, list[PleOffloadRegistration]] = {}
        for registration in registrations:
            registrations_by_dp.setdefault(registration.dp_rank, []).append(
                registration
            )
        if set(registrations_by_dp) != set(range(dp_size)):
            raise RuntimeError(
                f"Expected DP ranks {set(range(dp_size))}, "
                f"got {set(registrations_by_dp)}"
            )
        for dp_rank, dp_registrations in registrations_by_dp.items():
            tp_ranks = {registration.tp_rank for registration in dp_registrations}
            if tp_ranks != set(range(tp_size)):
                raise RuntimeError(
                    f"DP rank {dp_rank} expected TP ranks {set(range(tp_size))}, "
                    f"got {tp_ranks}"
                )

        self._bind_result_layouts(registrations)
        for registration in registrations:
            cpu_buffers = registration.cpu_output_buffers or {}
            if set(cpu_buffers) & set(registration.gpu_output_buffers):
                raise RuntimeError("PLE layer registered both result transports")
            registered_names = set(cpu_buffers) | set(registration.gpu_output_buffers)
            if registered_names != set(self.layer_names):
                raise RuntimeError(
                    "Registered PLE layers do not match CPU layers: "
                    f"registered={sorted(registered_names)}, "
                    f"cpu={sorted(self.layer_names)}"
                )
            targets_for_dp = self._worker_targets.setdefault(registration.dp_rank, {})
            for layer_name, gpu_buffer in registration.gpu_output_buffers.items():
                target = PleOffloadOutputTarget(
                    tp_rank=registration.tp_rank,
                    gpu_output_buffer=gpu_buffer,
                    sem=CpuGpuSemaphore.from_ipc_tensor(
                        registration.sem_flag_tensors[layer_name]
                    ),
                    copy_stream=torch.cuda.Stream(device=gpu_buffer.device),
                )
                targets_for_dp.setdefault(layer_name, []).append(target)
            for layer_name, cpu_buffer in cpu_buffers.items():
                flag = registration.sem_flag_tensors[layer_name]
                if (
                    cpu_buffer.device.type != "cpu"
                    or cpu_buffer.ndim != 2
                    or not cpu_buffer.is_contiguous()
                    or not cpu_buffer.is_shared()
                    or cpu_buffer.shape[0]
                    < self.vllm_config.scheduler_config.max_num_batched_tokens
                    or cpu_buffer.shape[1]
                    != self._layers[layer_name].get_offload_output_dim(
                        int(self.vllm_config.model_config.hf_text_config.ple_embed_dim)
                    )
                    or cpu_buffer.dtype
                    != self._layers[layer_name].get_offload_output_dtype(
                        self.vllm_config.model_config.dtype
                    )
                    or flag.device.type != "cpu"
                    or flag.dtype != torch.int32
                    or not flag.is_contiguous()
                    or not flag.is_shared()
                    or flag.numel() < 1
                ):
                    raise RuntimeError("Invalid mapped PLE result or flag storage")
                target = PleOffloadOutputTarget(
                    tp_rank=registration.tp_rank,
                    gpu_output_buffer=None,
                    sem=CpuGpuSemaphore.from_ipc_tensor(flag),
                    copy_stream=None,
                    cpu_output_buffer=cpu_buffer,
                )
                targets_for_dp.setdefault(layer_name, []).append(target)
            # All TP ranks in one DP group receive the same input, so buffers
            # registered by TP rank zero are sufficient for that DP rank.
            if registration.tp_rank == 0:
                self._input_bufs[registration.dp_rank] = PleOffloadInputBuffers(
                    input_ids_buf=registration.input_ids_buf,
                    query_start_loc_buf=registration.query_start_loc_buf,
                    ngram_context_buf=registration.ngram_context_buf,
                    request_done_buf=registration.request_done_buf,
                )

        if set(self._input_bufs) != set(range(dp_size)):
            raise RuntimeError(
                "TP rank zero did not register PLE input buffers for every DP "
                f"rank: expected={set(range(dp_size))}, got={set(self._input_bufs)}"
            )
        self._bind_remote_placements(registrations, dp_size, tp_size)

        config = self.vllm_config.model_config.hf_text_config
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        embedding_dim = int(config.ple_embed_dim)
        for dp_rank, layer_targets in self._worker_targets.items():
            self._pinned_bufs[dp_rank] = {}
            for layer_name, targets in layer_targets.items():
                if len(targets) != tp_size:
                    raise RuntimeError(
                        f"PLE layer {layer_name} for DP rank {dp_rank} received "
                        f"{len(targets)} targets, expected {tp_size}"
                    )
                targets.sort(key=lambda target: target.tp_rank)
                if all(t.cpu_output_buffer is not None for t in targets):
                    for t in targets:
                        assert t.cpu_output_buffer is not None
                        t.cpu_output_buffer.zero_()
                    self._pinned_bufs[dp_rank][layer_name] = targets[
                        0
                    ].cpu_output_buffer
                    continue
                self._pinned_bufs[dp_rank][layer_name] = torch.empty(
                    max_tokens,
                    self._layers[layer_name].get_offload_output_dim(embedding_dim),
                    dtype=self._layers[layer_name].get_offload_output_dtype(
                        self.vllm_config.model_config.dtype
                    ),
                    pin_memory=True,
                )
        logger.info(
            "Registrations complete (dp_size=%d, tp_size=%d, layers=%s).",
            dp_size,
            tp_size,
            sorted(self.layer_names),
        )
        self._start_fast_lane(registrations)
        if self._fast_lane is None:
            self._start_draft_prefetch(registrations)

    def _fast_lane_reason(self, registrations: list[PleOffloadRegistration]):
        """Return why the native lane cannot serve, or None when it can."""
        lanes = [r for r in registrations if r.fast_lane_request is not None]
        if len(lanes) != 1 or lanes[0].fast_lane_geometry is None:
            return "no_mapped_request_slot"
        if set(self._worker_targets) != {0} or len(self._layers) != 1:
            return "requires_one_dp_rank_and_one_ple_layer"
        layer = next(iter(self._layers.values()))
        if self._fast_lane_fp8_shards(layer) is None:
            reader = getattr(
                getattr(layer, "ngram_embedding", None), "_cpu_reader", None
            )
            if reader is None or reader.source_type != 20:
                return "requires_cpu_owned_iq4nl_rows"
            if getattr(layer, "_packed_result_layout", None) is None:
                return "requires_packed_results"
        if getattr(layer, "_cascade", False):
            # Packed rows split across device/host tiers merge in Python.
            return "tiered_cascade_uses_the_python_owner"
        if (layer.ngram_size, layer.heads_per_ngram, layer.ngram_heads) != (3, 8, 16):
            return "requires_trigram_16_head_hashing"
        targets = next(iter(self._worker_targets[0].values()))
        if any(t.cpu_output_buffer is None for t in targets):
            return "requires_mapped_result_transport"
        return None

    @staticmethod
    def _fast_lane_fp8_shards(layer) -> tuple[list[int], int, int, int] | None:
        """(shard pointers, rows per shard, row bytes, rows) of a whole-table
        FP8 disk layer whose results are raw rows in n-gram id order."""
        pointers = list(getattr(layer, "_disk_shard_pointers", None) or [])
        if (
            not pointers
            or getattr(layer, "_cascade", False)
            or getattr(layer, "_packed_result_layout", None) is not None
        ):
            return None
        return (
            pointers,
            int(layer._disk_shard_size),
            int(layer.head_dim),
            int(layer.ngram_embedding.org_vocab_size),
        )

    @staticmethod
    def _native_draft_ring(registrations: list[PleOffloadRegistration]):
        """Draft ring arguments for the native lane's page prefetch."""
        rings = [r for r in registrations if r.draft_ring is not None]
        if len(rings) != 1 or rings[0].draft_ring_geometry is None:
            return None, 0, 0
        max_reqs, num_spec = rings[0].draft_ring_geometry
        return rings[0].draft_ring, max_reqs, num_spec

    def _start_fast_lane(self, registrations: list[PleOffloadRegistration]) -> None:
        """Serve requests from a native thread when every condition holds."""
        self._fast_lane = None
        if not self.vllm_config.kernel_config.ple_fast_lane:
            return
        reason = self._fast_lane_reason(registrations)
        if reason is not None:
            logger.info("PLE fast lane not used: %s", reason)
            return
        registration = next(r for r in registrations if r.fast_lane_request is not None)
        request = registration.fast_lane_request
        assert registration.fast_lane_geometry is not None
        max_reqs, max_tokens = registration.fast_lane_geometry
        layer = next(iter(self._layers.values()))
        targets = sorted(
            next(iter(self._worker_targets[0].values())), key=lambda t: t.tp_rank
        )
        fp8 = self._fast_lane_fp8_shards(layer)
        if fp8 is not None:
            shard_ptrs, shard_rows, row_bytes, num_rows = fp8
            table_ptr = shard_ptrs[0]
        else:
            reader = layer.ngram_embedding._cpu_reader
            shard_ptrs, shard_rows = [], 0
            table_ptr = reader.data.ctypes.data
            row_bytes, num_rows = reader.data.shape[1], reader.logical_rows
        handle = torch.ops._C.ple_fast_lane_start(
            request,
            max_reqs,
            max_tokens,
            table_ptr,
            row_bytes,
            num_rows,
            layer.layer_multipliers.tolist(),
            layer.ngram_heads_vocab_sizes.tolist(),
            layer.ngram_heads_offsets.tolist(),
            int(layer.eos_token_id),
            [t.cpu_output_buffer.data_ptr() for t in targets],  # type: ignore[union-attr]
            [t.sem.flag_tensor.data_ptr() for t in targets],
            int(self.vllm_config.kernel_config.ple_row_cache_mib) << 20,
            50_000,
            self._clamp_input_ids,
            *self._native_draft_ring(registrations),
            shard_ptrs,
            shard_rows,
            fp8 is None,
        )
        self._fast_lane = FastLaneOwner(request, handle)
        logger.info(
            "PLE fast lane serving %d TP result buffer(s) natively (%s rows).",
            len(targets),
            "IQ4_NL" if fp8 is None else f"FP8 x{len(shard_ptrs)} shards",
        )

    def _start_draft_prefetch(self, registrations: list[PleOffloadRegistration]):
        """Read drafted tokens' table pages ahead of their verify request."""
        rings = [r for r in registrations if r.draft_ring is not None]
        if len(rings) != 1 or rings[0].draft_ring_geometry is None:
            return
        tables = []
        for layer in self._layers.values():
            row_ids = getattr(layer, "draft_prefetch_row_ids", None)
            reader = getattr(
                getattr(layer, "ngram_embedding", None), "_cpu_reader", None
            )
            if row_ids is None or reader is None:
                continue
            data = reader.data
            tables.append((row_ids, data.ctypes.data, data.shape[1], data.shape[0]))
        if not tables:
            return
        max_reqs, num_spec = rings[0].draft_ring_geometry
        self._draft_prefetcher = DraftRowPrefetcher(
            rings[0].draft_ring, max_reqs, num_spec, tables
        )
        self._draft_prefetcher.start()
        logger.info(
            "PLE draft-token page prefetch enabled for %d table(s).", len(tables)
        )

    def _bind_result_layouts(self, registrations: list[PleOffloadRegistration]) -> None:
        """Negotiate post-load GPU geometry before validating result buffers."""
        layouts = registrations[0].result_layouts
        if any(item.result_layouts != layouts for item in registrations[1:]):
            raise ValueError("PLE result layouts differ between DP/TP consumers")
        if set(layouts) - set(self._layers):
            raise ValueError("PLE result layout names an unknown CPU layer")
        if not layouts:
            return
        policy = self.vllm_config.kernel_config
        if not policy.ple_packed_gguf_results:
            raise ValueError("Packed PLE results are disabled in the CPU configuration")
        for name, layout in layouts.items():
            self._layers[name].bind_offload_result_layout(layout)
        if layouts:
            logger.info("Bound packed PLE result layouts: %s", layouts)

    def _bind_remote_placements(
        self,
        registrations: list[PleOffloadRegistration],
        dp_size: int,
        tp_size: int,
    ) -> None:
        """Hand each tiered layer the row geometry of every tensor-parallel rank."""
        by_layer: dict[str, dict[int, dict[int, Any]]] = {}
        for registration in registrations:
            for layer_name, placement in registration.remote_placements.items():
                by_layer.setdefault(layer_name, {}).setdefault(
                    registration.dp_rank, {}
                )[registration.tp_rank] = placement
        for layer_name, by_dp in by_layer.items():
            layer = self._layers.get(layer_name)
            if layer is None:
                raise RuntimeError(
                    f"PLE remote placement for unknown layer {layer_name}"
                )
            expected = {dp_rank: set(range(tp_size)) for dp_rank in range(dp_size)}
            received = {dp_rank: set(ranks) for dp_rank, ranks in by_dp.items()}
            if received != expected:
                raise RuntimeError(
                    f"PLE layer {layer_name}: every rank must register its remote "
                    f"placement, expected {expected}, got {received}"
                )
            # The tensor-parallel geometry is the same in every data-parallel
            # replica, so one placement list per layer serves all of them.
            placements = [by_dp[0][tp_rank] for tp_rank in range(tp_size)]
            for dp_rank in range(1, dp_size):
                replica = [by_dp[dp_rank][tp_rank] for tp_rank in range(tp_size)]
                if replica != placements:
                    raise RuntimeError(
                        f"PLE layer {layer_name}: remote placements differ "
                        "between data-parallel ranks"
                    )
            layer.bind_remote_placements(placements)
            logger.info(
                "PLE layer %s: remote placements of %d tensor-parallel rank(s): %s",
                layer_name,
                tp_size,
                placements,
            )

    @torch.inference_mode()
    def busy_loop(
        self,
        pull_socket: zmq.Socket,
        shutdown_event: threading.Event,
    ) -> None:
        """Decode and batch available requests by DP rank until shutdown."""
        logger.info("Busy-loop started.")
        poller = zmq.Poller()
        poller.register(pull_socket, zmq.POLLIN)
        while not shutdown_event.is_set():
            if pull_socket not in dict(poller.poll(timeout=100)):
                continue

            requests = []
            try:
                requests.append(_PLE_OFFLOAD_REQUEST_DECODER.decode(pull_socket.recv()))
                while True:
                    requests.append(
                        _PLE_OFFLOAD_REQUEST_DECODER.decode(
                            pull_socket.recv(zmq.NOBLOCK)
                        )
                    )
            except zmq.Again:
                pass
            except msgspec.DecodeError as error:
                raise RuntimeError("Unexpected PLE offload request") from error

            self._handle_requests(requests)

    def _handle_requests(self, requests: list[PleOffloadRequest]) -> None:
        """Run requests layer-first so each DP rank can resume promptly."""
        requests_by_dp: dict[int, PleOffloadRequest] = {}
        for request in requests:
            if request.dp_rank not in self._worker_targets:
                logger.warning(
                    "No PLE output targets for dp_rank=%d; skipping request.",
                    request.dp_rank,
                )
                continue
            if request.dp_rank in requests_by_dp:
                logger.warning(
                    "Duplicate PLE request for dp_rank=%d; skipping duplicate.",
                    request.dp_rank,
                )
                continue
            requests_by_dp[request.dp_rank] = request

        # Speculative placeholders are not vocabulary IDs. Normalize each DP
        # input once before all PLE layers consume the shared buffer.
        if self._clamp_input_ids:
            for dp_rank, request in requests_by_dp.items():
                self._input_bufs[dp_rank].input_ids_buf[
                    : request.num_tokens
                ].clamp_min_(0)

        for layer_name, layer in self._layers.items():
            for dp_rank, request in requests_by_dp.items():
                targets = self._worker_targets[dp_rank][layer_name]

                # The CPU must not overwrite a GPU output buffer until its
                # previous result has been consumed. The GPU runner resets the
                # flag after the complete model forward.
                for target in targets:
                    if target.copy_stream is not None:
                        target.copy_stream.synchronize()
                        target.sem.wait_reset(target.copy_stream)
                host_flags = [
                    t.sem.flag_tensor
                    for t in targets
                    if t.cpu_output_buffer is not None
                ]
                if host_flags:
                    wait_host_resets(host_flags)

                input_bufs = self._input_bufs[dp_rank]
                ngram_context = (
                    input_bufs.ngram_context_buf[: request.num_reqs]
                    if input_bufs.ngram_context_buf is not None
                    else None
                )
                result = layer.forward_impl(
                    input_bufs.input_ids_buf[: request.num_tokens],
                    input_bufs.input_ids_buf[: request.num_tokens],
                    input_bufs.query_start_loc_buf[: request.num_reqs + 1],
                    ngram_context,
                    output_buffer=self._pinned_bufs[dp_rank][layer_name],
                )

                # The result is identical on every TP rank in this DP group.
                # Each copy stream signals only after its DMA completes.
                slices = tuple(slice(0, size) for size in result.shape)
                direct_copy = (
                    any(t.copy_stream is not None for t in targets)
                    and result.device.type == "cpu"
                    and result.is_pinned()
                    and result.is_contiguous()
                )
                result_bytes = result.numel() * result.element_size()
                for target in targets:
                    if target.cpu_output_buffer is not None:
                        destination = target.cpu_output_buffer[slices]
                        if destination.data_ptr() != result.data_ptr():
                            destination.copy_(result)
                        publish_host_flag(target.sem.flag_tensor)
                        continue
                    assert target.gpu_output_buffer is not None
                    assert target.copy_stream is not None
                    destination = target.gpu_output_buffer[slices]
                    if (
                        direct_copy
                        and destination.is_cuda
                        and destination.is_contiguous()
                        and destination.dtype == result.dtype
                        and destination.numel() == result.numel()
                    ):
                        # The pinned source and IPC destination need no Torch
                        # dtype/stride handling. Enqueue directly on the same
                        # stream used by the per-rank completion semaphore.
                        status = cuda_driver.cuMemcpyHtoDAsync(
                            cuda_driver.CUdeviceptr(destination.data_ptr()),
                            result.data_ptr(),
                            result_bytes,
                            cuda_driver.CUstream(target.copy_stream.cuda_stream),
                        )
                        if status[0].value != 0:
                            raise RuntimeError(f"PLE H2D copy failed: {status[0]}")
                        target.sem.signal(target.copy_stream)
                    else:
                        with torch.cuda.stream(target.copy_stream):
                            destination.copy_(result, non_blocking=True)
                            target.sem.signal(target.copy_stream)

        # Every layer has read this request's inputs; the connector may now
        # stage the next request into the shared input buffers.
        for dp_rank, request in requests_by_dp.items():
            done = self._input_bufs[dp_rank].request_done_buf
            if done is not None and request.seq > 0:
                done[0] = request.seq
