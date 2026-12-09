# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A GPU worker class."""

import ctypes
import gc
import glob
import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from copy import deepcopy
from datetime import timedelta
from types import NoneType
from typing import TYPE_CHECKING, Any

import numpy as np
import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.config.execution_policy import graph_policy, ple_policy
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
    set_custom_all_reduce,
)
from vllm.distributed.device_communicators.cuda_wrapper import (
    CUDA_LIMIT_STACK_SIZE,
    CudaRTLibrary,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
)
from vllm.distributed.eplb.eplb_utils import override_envs_for_eplb
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.parallel_state import (
    Handle,
    get_pp_group,
    get_tp_group,
)
from vllm.distributed.weight_transfer import (
    WeightTransferEngine,
    WeightTransferEngineFactory,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.ple_offload_layer import ple_offload_enabled
from vllm.model_executor.warmup.kernel_warmup import kernel_warmup
from vllm.platforms import current_platform
from vllm.profiler.wrapper import CudaProfilerWrapper, TorchProfilerWrapper
from vllm.runtime_resources import runtime_resources_for
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.tracing import instrument
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot, format_gib, memory_profiling
from vllm.utils.torch_utils import (
    set_high_precision_cuda_matmul_defaults,
    set_random_seed,
)
from vllm.v1 import v41_trace
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.utils import compute_iteration_details, report_usage_stats
from vllm.v1.worker.utils import (
    configure_attention_workspace,
    is_residual_scattered_for_sp,
)
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase
from vllm.v1.worker.workspace import init_workspace_manager

from ...model_executor.model_loader import TensorizerLoader
from .gpu.warmup import warmup_kernels
from .utils import request_memory

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner


_PP_RANK0 = envs.VLLM_V41_PP_RANK0 == "1"
# Prefill PP receives posted on a side stream into fresh tensors (overlap the
# previous forward). Requires VLLM_V41_PP_RANK0. Default off.
_PP_RECV_EARLY = _PP_RANK0 and envs.VLLM_V41_PP_RECV_EARLY == "1"
# VLLM_V41_PP_RECV_SIDE=1 (default off, needs VLLM_V41_PP_RANK0): decode
# steps (<= 256 tokens) also receive on the side stream (as RECV_EARLY does
# for prefill), so the transfer is not queued behind this stage's previous
# step on the GPU and the upstream stage's send completes as soon as the
# receive is posted.
_PP_RECV_SIDE = _PP_RANK0 and envs.VLLM_V41_PP_RECV_SIDE == "1"
# Overlap a stage's PP send with its next forward (wait two steps later, the
# send reads a copy). Requires VLLM_V41_PP_RANK0. Default off.
_PP_SEND_DEFER = _PP_RANK0 and envs.VLLM_V41_PP_SEND_DEFER == "1"
_PP_PF_FP16 = _PP_RANK0 and envs.VLLM_V41_PP_PF_FP16 == "1"
# VLLM_V41_INLINE_DRAFTS=1 (default off): the last PP stage returns its drafts
# with the sampled output (engine/core.py uses them instead of an RPC). Exact
# for one request under synchronous scheduling; #1371 is the general form.
_INLINE_DRAFTS = envs.VLLM_V41_INLINE_DRAFTS == "1"
# VLLM_V41_DELAY_FILE=path (diagnostic, default off): lines "host STAGE US"
# (busy wait), "sleep STAGE US" or "gpu STAGE CYCLES" in that file add a
# host busy-wait / a GPU spin before each forward of that PP stage, to find
# which resource paces the pipeline (the GPU spin runs right before the
# forward, after its inputs arrived).
# Re-read when the file changes, so delays switch without a restart.
_DELAY_FILE = envs.VLLM_V41_DELAY_FILE
_DELAY = {"mtime": None, "host": 0, "sleep": 0, "gpu": 0}


def _injected_delay(stage: int) -> None:
    assert _DELAY_FILE is not None
    try:
        mtime = os.stat(_DELAY_FILE).st_mtime_ns
    except OSError:
        mtime = 0
    if mtime != _DELAY["mtime"]:
        _DELAY.update(mtime=mtime, host=0, sleep=0, gpu=0)
        if mtime:
            with open(_DELAY_FILE) as f:
                for line in f:
                    kind, st, val = (line.split() + ["", "", ""])[:3]
                    if kind in _DELAY and st.isdigit() and int(st) == stage:
                        _DELAY[kind] = int(val)
    if _DELAY["host"]:
        end = time.perf_counter() + _DELAY["host"] * 1e-6
        while time.perf_counter() < end:
            pass
    if _DELAY["sleep"]:
        # Same wait, but the GIL is free for this process's other threads.
        time.sleep(_DELAY["sleep"] * 1e-6)


# VLLM_V41_MEMSNAP_DIR=dir (diagnostic, default off): TP rank 0 of every PP
# stage records the CUDA allocation history after startup, logs each step
# that raises the allocated peak by 256 MiB, and dumps a snapshot to
# dir/stage<k>.pickle on an out-of-memory error or when dir/dump appears.
_MEMSNAP_DIR = envs.VLLM_V41_MEMSNAP_DIR
_MEMSNAP = {"on": False, "peak": 0, "dumped": False}


def _memsnap_dump(stage: int) -> None:
    assert _MEMSNAP_DIR is not None
    if _MEMSNAP["on"] and not _MEMSNAP["dumped"]:
        _MEMSNAP["dumped"] = True
        path = os.path.join(_MEMSNAP_DIR, f"stage{stage}.pickle")
        torch.cuda.memory._dump_snapshot(path)
        logger.warning("V41 memsnap: dumped %s", path)


def _memsnap_step(stage: int, tokens: int, reqs: int) -> None:
    assert _MEMSNAP_DIR is not None
    if not _MEMSNAP["on"]:
        if get_tp_group().rank_in_group != 0:
            return
        if envs.VLLM_V41_MEMSNAP_HISTORY == "1":
            # Stack capture per allocation slows the host; 0 = peaks only.
            torch.cuda.memory._record_memory_history(max_entries=200000)
        torch.accelerator.reset_peak_memory_stats()
        _MEMSNAP["on"] = True
    peak = torch.accelerator.max_memory_allocated()
    if peak > _MEMSNAP["peak"] + (256 << 20):
        _MEMSNAP["peak"] = peak
        logger.warning(
            "V41 memsnap: stage %d peak %.2f GiB (reserved %.2f) at %d tokens, "
            "%d requests",
            stage,
            peak / 2**30,
            torch.accelerator.memory_reserved() / 2**30,
            tokens,
            reqs,
        )
    if os.path.exists(os.path.join(_MEMSNAP_DIR, "dump")):
        _memsnap_dump(stage)


# VLLM_V41_STEP_TIMING=1 (default off): per-step GPU time from "inputs
# ready" (stage start, or PP receive done) to the end of execute_model, and
# the host time of execute_model, logged as medians every 50 steps.
_STEP_TIMING = envs.VLLM_V41_STEP_TIMING == "1"
_TIMING: dict = {"ready": None, "rows": []}


def _timing_mark_ready() -> None:
    if _STEP_TIMING:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        _TIMING["ready"] = event


class AsyncIntermediateTensors(IntermediateTensors):
    """IntermediateTensors with lazy comm synchronization"""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        comm_handles: list[Handle] | None = None,
        comm_postprocess: list[Callable[[], None]] | None = None,
    ) -> None:
        super().__init__(tensors)
        self._comm_handles = comm_handles
        self._comm_postprocess = comm_postprocess
        self._comm_waited = False

    def wait_for_comm(self) -> None:
        if self._comm_waited:
            return
        if self._comm_handles:
            for handle in self._comm_handles:
                handle.wait()
        if self._comm_postprocess:
            for fn in self._comm_postprocess:
                fn()
        self._comm_waited = True
        _timing_mark_ready()
        if v41_trace.ENABLED:
            v41_trace.mark("pp_ready", sync=True)

    def __getattribute__(self, name: str):
        # ensure `.tensors` is ready before use
        if name == "tensors" and not object.__getattribute__(self, "_comm_waited"):
            object.__getattribute__(self, "wait_for_comm")()
        return object.__getattribute__(self, name)


def _sm70_parse_rank_numa_spec(spec: str, rank: int) -> int | None:
    """Map *rank* to a NUMA node through a ``"lo-hi:node;..."`` spec."""
    for part in spec.split(";"):
        if not part:
            continue
        rng, sep, node = part.partition(":")
        if not sep:
            raise ValueError(f"malformed rank NUMA segment: {part!r}")
        lo, dash, hi = rng.partition("-")
        if not dash:
            hi = lo
        if int(lo) <= rank <= int(hi):
            return int(node)
    return None


def _sm70_node_cpus(node: int) -> set[int]:
    """CPU ids listed for NUMA *node* in sysfs."""
    cpus: set[int] = set()
    with open(f"/sys/devices/system/node/node{node}/cpulist") as cpulist:
        for seg in cpulist.read().split(","):
            seg = seg.strip()
            if not seg:
                continue
            if "-" in seg:
                start, _, end = seg.partition("-")
                cpus.update(range(int(start), int(end) + 1))
            else:
                cpus.add(int(seg))
    return cpus


def _sm70_set_mempolicy(node: int) -> int | None:
    """Request MPOL_PREFERRED for *node*; return the raw syscall result.

    Uses the x86_64 set_mempolicy syscall number directly because glibc does
    not export the ``set_mempolicy`` symbol. Returns None on other
    architectures, where CPU affinity still applies.
    """
    if os.uname().machine != "x86_64":
        return None
    nodemask = ctypes.c_ulong(1 << node)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    # syscall 238 is set_mempolicy(MPOL_PREFERRED, nodemask, maxnode).
    return int(libc.syscall(238, 1, ctypes.byref(nodemask), 64))


class Worker(WorkerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

        # configure float32 matmul precision according to vLLM env.
        precision = envs.VLLM_FLOAT32_MATMUL_PRECISION
        torch.set_float32_matmul_precision(precision)
        # Do this before loading weights or compiling/capturing any model
        # graphs. Reduced-precision FP16/BF16 reductions are opt-in only;
        # production defaults must not trade numerical precision for speed.
        set_high_precision_cuda_matmul_defaults()

        from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor

        self.elastic_ep_executor = ElasticEPScalingExecutor(self)

        # Buffers saved before sleep
        self._sleep_saved_buffers: dict[str, torch.Tensor] = {}

        # Weight transfer engine is created in `load_model` once the model
        # is available, since the engine needs a reference to the model.
        self.weight_transfer_engine: WeightTransferEngine | None = None
        self._weight_update_active = False
        self._is_checkpoint_format = True

        # Torch/CUDA profiler. Enabled and configured through profiler_config.
        # Profiler wrapper is created lazily in profile() when start is called,
        # so we have all the information needed for proper trace naming.
        self.profiler: Any | None = None
        self.profiler_config = vllm_config.profiler_config

        # Only validate profiler config is valid, don't instantiate yet
        if self.profiler_config.profiler not in ("torch", "cuda", None):
            raise ValueError(f"Unknown profiler type: {self.profiler_config.profiler}")

        self.use_v2_model_runner = vllm_config.use_v2_model_runner
        self._ple_offload_worker_handle: Any | None = None
        self._ple_offload_spawn_config: VllmConfig | None = None
        if ple_policy(self.vllm_config).hybrid and not (
            graph_policy(self.vllm_config).dual_compile
            and ple_offload_enabled(self.vllm_config)
            and ple_policy(self.vllm_config).disk
        ):
            raise ValueError(
                "VLLM_SM70_QWEN38_HYBRID_PLE requires dual compilation plus "
                "PLE CPU and disk offload"
            )
        if ple_policy(self.vllm_config).disk and not ple_offload_enabled(
            self.vllm_config
        ):
            raise ValueError("VLLM_PLE_DISK_OFFLOAD requires VLLM_PLE_CPU_OFFLOAD=1")
        self._ple_offload_enabled = self._has_ple_layers()
        if ple_offload_enabled(self.vllm_config):
            if self._ple_offload_enabled:
                self._validate_ple_offload_config()
            elif self.rank == 0 and self.parallel_config.data_parallel_rank == 0:
                text_config = self.model_config.hf_text_config
                logger.warning(
                    "VLLM_PLE_CPU_OFFLOAD is enabled, but the model has no "
                    "PLE layers (ple_layer_ids=%s); skipping PLE offload "
                    "process creation.",
                    getattr(text_config, "ple_layer_ids", None),
                )
        # pending non-blocking PP send work from the previous iteration
        self._pp_send_work: list[Handle] = []
        self._pp_send_tensors: dict[str, torch.Tensor] | None = None
        # whether that send may still run while the next step computes
        self._pp_send_overlaps_next_step = False
        self._pp_send_old: list[Handle] = []
        self._pp_recv_stream = None
        # VLLM_V41_PP_RECV_SIDE: persistent receive slots (the caching
        # allocator could hand the side stream memory that queued main-stream
        # kernels still read) and one main-stream event per receiving step.
        self._pp_side_slots: list[dict[str, torch.Tensor]] = []
        self._pp_side_step = 0
        self._pp_side_events: list[torch.cuda.Event | None] = [None] * 4

    def _has_ple_layers(self) -> bool:
        if not ple_offload_enabled(getattr(self, "vllm_config", None)):
            return False
        return bool(getattr(self.model_config.hf_text_config, "ple_layer_ids", None))

    def _validate_ple_offload_config(self) -> None:
        parallel_config = self.parallel_config
        unsupported = []
        if not current_platform.is_cuda():
            unsupported.append(f"device={current_platform.device_type}")
        if parallel_config.nnodes != 1:
            unsupported.append(f"nnodes={parallel_config.nnodes}")
        if parallel_config.data_parallel_backend != "mp":
            unsupported.append(f"DP backend={parallel_config.data_parallel_backend}")
        if (
            parallel_config.data_parallel_size_local
            != parallel_config.data_parallel_size
        ):
            unsupported.append(
                "non-local DP "
                f"({parallel_config.data_parallel_size_local}/"
                f"{parallel_config.data_parallel_size} local ranks)"
            )
        # Pipeline parallelism is fine: the PLE table sits on the first
        # stage only (check_ple_layers_on_first_pp_rank refuses a layout that
        # puts PLE layers anywhere else), and ranks without a PleOffloadLayer
        # do not create a connector.
        if parallel_config.prefill_context_parallel_size != 1:
            unsupported.append(f"PCP={parallel_config.prefill_context_parallel_size}")
        # DCP shards attention KV, not the hidden/input tokens replicated over
        # TP. PLE still computes once per DP rank and fans out to the same TP
        # output buffers. Attention kernels validate their own DCP layouts.
        if parallel_config.use_ubatching:
            unsupported.append("ubatching/DBO")
        if self.vllm_config.weight_transfer_config is not None:
            unsupported.append("weight transfer")

        if unsupported:
            raise ValueError(
                "VLLM_PLE_CPU_OFFLOAD does not support the requested "
                "configuration. Unsupported settings: " + ", ".join(unsupported)
            )

    def spawn_ple_offload(self) -> None:
        if (
            not self._ple_offload_enabled
            or self.rank != 0
            or self.parallel_config.data_parallel_rank != 0
        ):
            return

        from vllm.v1.ple_offload.worker import PleOffloadWorker

        ipc_addr = self.parallel_config._ple_offload_ipc_path
        if not ipc_addr:
            raise RuntimeError("PLE offload IPC address was not initialized")
        dp_size = self.parallel_config.data_parallel_size
        tp_size = self.parallel_config.tensor_parallel_size
        num_workers = dp_size * tp_size
        logger.info(
            "PleOffload: spawning worker "
            "(rank=%d, local_rank=%d, dp_size=%d, tp_size=%d, "
            "num_workers=%d, ipc_addr=%s).",
            self.rank,
            self.local_rank,
            dp_size,
            tp_size,
            num_workers,
            ipc_addr,
        )
        spawn_config = self._ple_offload_spawn_config or self.vllm_config
        self._ple_offload_spawn_config = None
        self._ple_offload_worker_handle = PleOffloadWorker.make_process(
            spawn_config,
            num_workers,
            ipc_addr,
        )

    def prepare_ple_offload_spawn(self) -> None:
        """Freeze the small pre-load config used by delayed hybrid spawn."""
        if (
            not self._ple_offload_enabled
            or self.rank != 0
            or self.parallel_config.data_parallel_rank != 0
        ):
            return
        # Model loading attaches local weight-loader closures to parameters.
        # Those closures make the live config graph unpicklable under spawn.
        # The offload process historically received the pre-load config, so
        # retain that exact contract while delaying only process creation.
        self._ple_offload_spawn_config = deepcopy(self.vllm_config)

    def wait_ple_offload_ready(self) -> None:
        if self._ple_offload_worker_handle is None:
            return

        from vllm.v1.ple_offload.worker import PleOffloadWorker

        PleOffloadWorker.wait_for_ready(self._ple_offload_worker_handle)

    def sleep(self, level: int = 1) -> None:
        from vllm.device_allocator.cumem import CuMemAllocator

        free_bytes_before_sleep = torch.cuda.mem_get_info()[0]

        # Save the buffers before level 2 sleep
        if level == 2:
            model = self.model_runner.model
            self._sleep_saved_buffers = {
                name: buffer.cpu().clone() for name, buffer in model.named_buffers()
            }

        allocator = CuMemAllocator.get_instance()
        allocator.sleep(offload_tags=("weights",) if level == 1 else tuple())
        free_bytes_after_sleep, total = torch.cuda.mem_get_info()
        freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
        used_bytes = total - free_bytes_after_sleep
        assert freed_bytes >= 0, "Memory usage increased after sleeping."
        logger.info(
            "Sleep mode freed %s GiB memory, %s GiB memory is still in use.",
            format_gib(freed_bytes),
            format_gib(used_bytes),
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        from vllm.device_allocator.cumem import CuMemAllocator

        allocator = CuMemAllocator.get_instance()
        allocator.wake_up(tags)

        # Restore the buffers after level 2 sleep
        if len(self._sleep_saved_buffers):
            model = self.model_runner.model
            for name, buffer in model.named_buffers():
                if name in self._sleep_saved_buffers:
                    buffer.data.copy_(self._sleep_saved_buffers[name].data)
            self._sleep_saved_buffers = {}

        if tags is None or "kv_cache" in tags:
            self.model_runner.post_kv_cache_wake_up()

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        if not self.vllm_config.model_config.enable_cumem_allocator:
            return nullcontext()

        from vllm.device_allocator.cumem import CuMemAllocator

        allocator = CuMemAllocator.get_instance()
        if tag == "weights":
            assert allocator.get_current_usage() == 0, (
                "CuMem allocator can only be used for one instance per process."
            )
        return allocator.use_memory_pool(tag=tag)

    @contextmanager
    def _scoped_allocator_max_split(self, max_split_size_mb: int):
        """Temporarily set max_split_size_mb to reduce allocator fragmentation at the
        cost of more cudaMalloc calls (negligible in practice). Restores the original
        value on exit."""
        if not current_platform.is_cuda():
            yield
            return

        set_allocator_settings = getattr(
            torch._C, "_accelerator_setAllocatorSettings", None
        )
        if set_allocator_settings is None:
            yield
            return

        # Runtime allocator settings reset omitted options such as rounding and
        # garbage collection. Preserve the complete config, including the newer
        # alias; PyTorch gives the legacy variable precedence even when empty.
        conf = os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", "")
        )
        scoped_conf, count = re.subn(
            r"(^|,)\s*max_split_size_mb\s*:\s*\d+",
            lambda match: f"{match.group(1)}max_split_size_mb:{max_split_size_mb}",
            conf,
        )
        if not count:
            scoped_conf = f"{conf}," if conf else ""
            scoped_conf += f"max_split_size_mb:{max_split_size_mb}"
        set_allocator_settings(scoped_conf)
        try:
            yield
        finally:
            set_allocator_settings(conf)

    def _sm70_bind_rank_numa(self) -> None:
        """Bind this rank's CPUs and memory policy to its NUMA node.

        ``VLLM_SM70_RANK_NUMA_BIND`` maps rank ranges to nodes, e.g.
        ``"0-3:0;4-7:1"`` binds ranks 0-3 to node 0 and ranks 4-7 to node 1.
        Requires a guest that exposes at least two NUMA nodes; any failure
        is logged and never fatal.
        """
        spec = envs.VLLM_SM70_RANK_NUMA_BIND
        if not spec:
            return
        try:
            if len(glob.glob("/sys/devices/system/node/node*/cpulist")) < 2:
                logger.warning("SM70 rank NUMA bind: guest has <2 NUMA nodes, skipping")
                return
            rank = self.local_rank
            node = _sm70_parse_rank_numa_spec(spec, rank)
            if node is None:
                return
            cpus = _sm70_node_cpus(node)
            if cpus:
                os.sched_setaffinity(0, cpus)
            rc = _sm70_set_mempolicy(node)
            logger.info(
                "SM70 rank NUMA bind: rank=%d -> node=%d cpus=%s set_mempolicy rc=%s",
                rank,
                node,
                sorted(cpus)[:6],
                rc,
            )
        except Exception as e:
            logger.warning("SM70 rank NUMA bind failed (non-fatal): %s", e)

    @instrument(span_name="Init device")
    def init_device(self):
        self._sm70_bind_rank_numa()
        if self.device_config.device_type == "cuda":
            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            parallel_config = self.parallel_config
            if (
                parallel_config.distributed_executor_backend
                not in ("ray", "external_launcher")
                and parallel_config.data_parallel_backend != "ray"
                and parallel_config.nnodes_within_dp == 1
            ):
                # Use local DP rank if available, otherwise use global DP rank.
                dp_local_rank = self.parallel_config.data_parallel_rank_local
                if dp_local_rank is None:
                    dp_local_rank = self.parallel_config.data_parallel_index

                tp_pp_world_size = (
                    self.parallel_config.pipeline_parallel_size
                    * self.parallel_config.tensor_parallel_size
                )

                # DP_LOCAL_RANK * TP_PP_WORLD_SIZE + TP_LOCAL_RANK
                self.local_rank += dp_local_rank * tp_pp_world_size
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of bounds. "
                )
                visible_device_count = (
                    torch.accelerator.device_count() if torch.cuda.is_available() else 0
                )
                assert self.parallel_config.local_world_size <= visible_device_count, (
                    f"local_world_size ({self.parallel_config.local_world_size}) must "
                    f"be less than or equal to the number of visible devices "
                    f"({visible_device_count})."
                )

            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.accelerator.set_device_index(self.device)

            if current_platform.is_device_capability(70):
                if current_platform.is_cuda():
                    from vllm.triton_utils import set_worker_triton_cache_dir

                    set_worker_triton_cache_dir(envs.VLLM_CACHE_ROOT)

                # Set a conservative anti-fragmentation allocator default on SM70
                # (16/32 GB V100) when the user did not configure one explicitly.
                if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF") and not os.environ.get(
                    "PYTORCH_ALLOC_CONF"
                ):
                    set_allocator_settings = getattr(
                        torch._C, "_accelerator_setAllocatorSettings", None
                    )
                    if set_allocator_settings is not None:
                        default_conf = (
                            "max_split_size_mb:128,garbage_collection_threshold:0.8"
                        )
                        os.environ["PYTORCH_ALLOC_CONF"] = default_conf
                        with suppress(Exception):
                            set_allocator_settings(default_conf)

            current_platform.check_if_supports_dtype(self.model_config.dtype)

            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )

            if self.use_v2_model_runner:
                logger.info_once("Using V2 Model Runner")

            # Set random seed.
            set_random_seed(self.model_config.seed)

            # Now take memory snapshot after NCCL is initialized
            gc.collect()
            torch.accelerator.empty_cache()

            # take current memory snapshot
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            self.requested_memory = request_memory(init_snapshot, self.cache_config)
            # Reuse the worker's one-time capacity/admission snapshot. Optional
            # attention workspace policies must not probe free memory per call.
            resources = runtime_resources_for(self.vllm_config)
            resources["gpu_memory_budget_bytes"] = int(self.requested_memory)
            text_cfg = getattr(self.model_config, "hf_text_config", None)
            hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
            inter = int(getattr(text_cfg, "intermediate_size", 0) or 0)
            tp = int(getattr(self.parallel_config, "tensor_parallel_size", 1) or 1)
            prefill_ceiling = (
                hidden * ((2 * inter + tp - 1) // tp)
                if (hidden > 0 and inter > 0 and tp > 0)
                else 0
            )
            resources["sm70_prefill_ceiling_elements"] = prefill_ceiling
            tie_word_embeddings = bool(
                getattr(text_cfg, "tie_word_embeddings", True)
                if text_cfg is not None
                else True
            )
            resources["tie_word_embeddings"] = tie_word_embeddings
            from vllm.runtime_resources import set_device_runtime_limits

            set_device_runtime_limits(
                self.device.index or 0,
                gpu_memory_budget_bytes=int(self.requested_memory),
                prefill_ceiling_elements=prefill_ceiling,
                tie_word_embeddings=tie_word_embeddings,
            )
            logger.debug("worker init memory snapshot: %r", self.init_snapshot)
            logger.debug(
                "worker requested memory: %sGiB", format_gib(self.requested_memory)
            )
        else:
            raise RuntimeError(f"Not support device type: {self.device_config.device}")

        # Initialize workspace manager
        num_ubatches = 2 if self.vllm_config.parallel_config.enable_dbo else 1
        init_workspace_manager(self.device, num_ubatches)

        # Construct the model runner. Scope max_split_size_mb=20 on SM70 so
        # small persistent runner buffers do not pin large allocator segments.
        runner_allocator = (
            self._scoped_allocator_max_split(20)
            if current_platform.is_cuda() and current_platform.is_device_capability(70)
            else nullcontext()
        )
        with runner_allocator:
            if self.use_v2_model_runner:
                from vllm.v1.worker.gpu.model_runner import (
                    GPUModelRunner as GPUModelRunnerV2,
                )

                # HACK(woosuk): This is a temporary fix to avoid type errors.
                self.model_runner: GPUModelRunner = GPUModelRunnerV2(  # type: ignore
                    self.vllm_config, self.device
                )
            else:
                from vllm.v1.worker.gpu_model_runner import (
                    GPUModelRunner as GPUModelRunnerV1,
                )

                self.model_runner = GPUModelRunnerV1(self.vllm_config, self.device)

        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)

    # FIXME(youkaichao & ywang96): Use TorchDispatchMode instead of memory pool
    # to hijack tensor allocation.
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
            # 20 MiB is the minimum PyTorch allows for max_split_size_mb.
            (
                self._scoped_allocator_max_split(max_split_size_mb=20)
                if envs.VLLM_WEIGHT_LOAD_MAX_SPLIT_SCOPE
                else nullcontext()
            ),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)

        if self._ple_offload_enabled:
            self.model_runner._setup_ple_offload(
                self.parallel_config._ple_offload_ipc_path
            )

        if self.vllm_config.weight_transfer_config is not None:
            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config.parallel_config,
                self.model_runner.get_model(),
            )

    def update_config(self, overrides: dict[str, Any]) -> None:
        self.model_runner.update_config(overrides)

    def reload_weights(self, *args, **kwargs) -> None:
        if self._ple_offload_enabled:
            raise NotImplementedError(
                "Weight reload is not supported with PLE CPU offload"
            )
        self.model_runner.reload_weights(*args, **kwargs)

    def _prefill_graph_reserve(self, activation_peak: int) -> int:
        """Graph pool bytes to keep out of the KV budget without the estimator.

        Graph pools are allocated at capture, after the KV cache. Decode-width
        pools are small, but capturing prefill sizes (piecewise) needs about a
        prefill forward's activations; reserve them first so the KV cache only
        takes what is left. An explicit VLLM_V2_CUDAGRAPH_MEM_MIB wins.
        """
        compilation = self.vllm_config.compilation_config
        if compilation.cudagraph_mode == CUDAGraphMode.NONE:
            return 0
        if "VLLM_V2_CUDAGRAPH_MEM_MIB" in os.environ:
            from vllm.v1.worker.gpu.cudagraph_utils import (
                get_explicit_cudagraph_memory_reserve,
            )

            return get_explicit_cudagraph_memory_reserve(compilation.cudagraph_mode)
        spec = self.vllm_config.speculative_config
        decode_width = self.vllm_config.scheduler_config.max_num_seqs * (
            1 + (spec.num_speculative_tokens if spec is not None else 0)
        )
        # Always reserve a non-zero baseline for decode/draft/sampler graph
        # pools when graphs are enabled so KV allocation does not leave zero
        # headroom (e.g. V1 decode-only graphs or small scaled_peak ratios).
        min_graph_floor = (384 if spec is not None else 256) << 20
        max_capture = max(compilation.cudagraph_capture_sizes or [0])
        if (
            not compilation.cudagraph_mode.has_piecewise_cudagraphs()
            or max_capture <= decode_width
        ):
            logger.info(
                "Reserving %.2f GiB baseline for decode CUDA graph pools "
                "(mode=%s, max_capture=%d, decode_width=%d) before sizing KV cache.",
                min_graph_floor / 2**30,
                compilation.cudagraph_mode,
                max_capture,
                decode_width,
            )
            return min_graph_floor
        max_batched = max(
            1, int(self.vllm_config.scheduler_config.max_num_batched_tokens)
        )
        if max_capture < max_batched:
            scaled_peak = max(
                min_graph_floor,
                int(activation_peak * min(1.0, (1.0 * max_capture) / max_batched)),
            )
            logger.info(
                "Reserving %.2f GiB (scaled from %.2f GiB activation peak for "
                "max_capture=%d / max_batched=%d, floor=%.2f GiB) for CUDA "
                "graph pools before sizing the KV cache.",
                scaled_peak / 2**30,
                activation_peak / 2**30,
                max_capture,
                max_batched,
                min_graph_floor / 2**30,
            )
            return max(0, scaled_peak)
        logger.info(
            "Reserving %.2f GiB (profiled activation peak) for prefill-size "
            "CUDA graph pools before sizing the KV cache.",
            max(min_graph_floor, activation_peak) / 2**30,
        )
        return max(min_graph_floor, activation_peak)

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        """Profiles the peak memory usage of the model to determine how much
        memory can be used for KV cache without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculates the free memory that can be used for KV cache in
        bytes.

        Tip:
            You may limit the usage of GPU memory
            by adjusting the `gpu_memory_utilization` parameter.
        """
        from vllm.v1.core.kv_cache_utils import get_kv_cache_groups

        # Resolve hybrid physical pages before optional workspaces are profiled.
        # This shared worker path covers both model runner generations.
        configure_attention_workspace(
            self.vllm_config,
            get_kv_cache_groups(self.vllm_config, self.get_kv_cache_spec()),
        )
        # Compilation and lazy workspaces have very different lifetimes. Avoid
        # pinning large split segments behind small persistent allocations on
        # SM70, then restore the serving allocator before measuring its peak.
        warmup_allocator = (
            self._scoped_allocator_max_split(20)
            if current_platform.is_cuda() and current_platform.is_device_capability(70)
            else nullcontext()
        )
        # A cold compile (empty Triton or Inductor cache) autotunes, and some
        # candidate configurations spill registers heavily. Launching one grows
        # the driver's per-thread stack limit, and the local memory reserved
        # for it (stack size times every thread the device can hold) stays
        # allocated after the tuning. On a Quadro RTX 8000 the limit went from
        # 1 KiB to 10 KiB, 0.63 GiB that a warm boot does not hold, so the KV
        # budget depended on the compile cache and GLM-5.3's longest context
        # no longer fit after a cache rebuild. Restore the limit before the
        # measured forward: kernels serving needs grow it again there and are
        # counted.
        cudart = CudaRTLibrary() if current_platform.is_cuda() else None
        stack_limit = cudart.cudaDeviceGetLimit(CUDA_LIMIT_STACK_SIZE) if cudart else 0
        # Flush cached loading temporaries before the warmup forward so they do
        # not inflate idle_reserved or fragment the warmup peak.
        if current_platform.is_cuda():
            torch.accelerator.empty_cache()
        try:
            with warmup_allocator:
                self.model_runner.profile_run()
        except torch.AcceleratorError:
            stats = {}
            with suppress(Exception):
                stats = torch.accelerator.memory_stats(self.device)
            free: int | None = None
            total: int | None = None
            with suppress(Exception):
                free, total = current_platform.mem_get_info(self.device)
            logger.error(
                "GPU memory profiling failed: allocated=%s reserved=%s "
                "inactive_split=%s driver_free=%s driver_total=%s bytes",
                stats.get("allocated_bytes.all.current"),
                stats.get("reserved_bytes.all.current"),
                stats.get("inactive_split_bytes.all.current"),
                free,
                total,
            )
            raise
        if cudart is not None:
            grown_stack_limit = cudart.cudaDeviceGetLimit(CUDA_LIMIT_STACK_SIZE)
            if grown_stack_limit > stack_limit:
                torch.accelerator.synchronize()
                cudart.cudaDeviceSetLimit(CUDA_LIMIT_STACK_SIZE, stack_limit)
                logger.info(
                    "The warm-up grew the device stack limit from %d to %d "
                    "bytes; restored it before measuring the KV budget.",
                    stack_limit,
                    grown_stack_limit,
                )

        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            msg = (
                f"Initial free memory {format_gib(self.init_snapshot.free_memory)} "
                f"GiB, reserved {format_gib(kv_cache_memory_bytes)} GiB memory for "
                "KV Cache as specified by kv_cache_memory_bytes config and "
                "skipped memory profiling. This does not respect the "
                "gpu_memory_utilization config. Only use kv_cache_memory_bytes "
                "config when you want manual control of KV cache memory "
                "size. If OOM'ed, check the difference of initial free "
                "memory between the current run and the previous run "
                "where kv_cache_memory_bytes is suggested and update it "
                "correspondingly."
            )
            logger.info(msg)
            return kv_cache_memory_bytes

        # The first forward triggers torch.compile, and a cold compile (cache
        # miss) is not steady-state serving: on a 27B NVFP4 model on a 48 GB
        # card it added 1.85 GiB of torch peak (inductor autotuning, AOT
        # export) and 0.64 GiB of non-torch memory on top of the forward
        # itself, so the KV budget came out at 3.5 instead of 6.0 GiB and
        # depended on the state of the compile cache. Warm the compiled
        # graphs up first and measure the second forward. Memory the warm-up
        # keeps allocated still counts: non-torch is measured against the
        # init snapshot, and torch memory the warm-up left behind beyond the
        # weights is added below as warmup_torch_residual.
        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        with memory_profiling(
            self.init_snapshot,
            weights_memory=int(self.model_runner.model_memory_usage),
        ) as profile_result:
            snapshot_path = os.environ.get("PROFILE_MEMSNAP_PATH")
            if snapshot_path and self.rank == 0:
                # Diagnostics: allocation history of the profiling forward.
                torch.cuda.memory._record_memory_history(max_entries=400000)
            self.model_runner.profile_run()
            if snapshot_path and self.rank == 0:
                torch.cuda.memory._dump_snapshot(snapshot_path)
                torch.cuda.memory._record_memory_history(enabled=None)

            profile_torch_peak = max(
                torch.accelerator.memory_stats(self.device).get(
                    "allocated_bytes.all.peak", 0
                ),
                getattr(self.model_runner, "profile_torch_peak", 0),
            )
            language_peak_increase = getattr(
                self.model_runner, "language_profile_peak_increase", None
            )
            if language_peak_increase is None:
                language_peak_increase = (
                    profile_torch_peak - profile_result.before_profile.torch_peak
                )

            # Profile CUDA graph memory if graphs will be captured and the
            # estimator is enabled. 0.0.3-style SM70 runs disable this startup
            # profiling but still perform the real capture in warmup.
            cudagraph_memory_estimate = 0
            if (
                graph_policy(self.vllm_config).estimate_graph_memory
                and current_platform.is_cuda()
                and self.vllm_config.compilation_config.cudagraph_mode
                != CUDAGraphMode.NONE
            ):
                cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()
                if self.use_v2_model_runner and current_platform.is_device_capability(
                    70
                ):
                    # Use size-aware graph reservation instead of double-counting
                    # 100% of the 8K-token prefill activation peak (#1499).
                    cudagraph_memory_estimate = self._prefill_graph_reserve(
                        language_peak_increase
                    )
                    logger.info(
                        "SM70 graph memory reserve before KV allocation: %.2f GiB",
                        cudagraph_memory_estimate / 2**30,
                    )

        # Use the pre-cudagraph torch peak to avoid double-counting.
        profile_result.torch_peak_increase = (
            profile_torch_peak - profile_result.before_profile.torch_peak
        )
        warmup_torch_residual = max(
            0,
            profile_result.before_profile.torch_allocated_memory
            - self.init_snapshot.torch_allocated_memory
            - profile_result.weights_memory,
        )
        profile_result.non_kv_cache_memory = (
            profile_result.non_torch_increase
            + profile_result.torch_peak_increase
            + profile_result.weights_memory
            + warmup_torch_residual
        )

        # On ROCm, cudagraph_memory_estimate is always 0 so this is a no-op.
        # On CUDA, respect the opt-in flag as originally designed.
        cudagraph_memory_estimate_applied = (
            cudagraph_memory_estimate
            if graph_policy(self.vllm_config).estimate_graph_memory
            else self._prefill_graph_reserve(language_peak_increase)
        )

        self.non_torch_memory = profile_result.non_torch_increase
        self.peak_activation_memory = profile_result.torch_peak_increase
        self.warmup_torch_memory = warmup_torch_residual
        self.cudagraph_memory_estimate = cudagraph_memory_estimate

        free_gpu_memory = profile_result.after_profile.free_memory
        # NOTE(woosuk): Here we assume that the other processes using the same
        # GPU did not change their memory usage during the profiling.
        assert self.init_snapshot.free_memory >= free_gpu_memory, (
            "Error in memory profiling. "
            f"Initial free memory {format_gib(self.init_snapshot.free_memory)} GiB, "
            f"current free memory {format_gib(free_gpu_memory)} GiB. "
            "This happens when other processes sharing the same container "
            "release GPU memory while vLLM is profiling during initialization. "
            "To fix this, ensure consistent GPU memory allocation or "
            "isolate vLLM in its own container."
        )
        self.available_kv_cache_memory_bytes = (
            self.requested_memory
            - profile_result.non_kv_cache_memory
            - cudagraph_memory_estimate_applied
        )

        unrequested_memory = self.init_snapshot.free_memory - self.requested_memory
        logger.debug(
            "Initial free memory: %s GiB; Requested memory: %f (util), %s GiB",
            format_gib(self.init_snapshot.free_memory),
            self.cache_config.gpu_memory_utilization,
            format_gib(self.requested_memory),
        )
        logger.debug(
            "Free memory after profiling: %s GiB (total), %s GiB (within requested)",
            format_gib(free_gpu_memory),
            format_gib(free_gpu_memory - unrequested_memory),
        )
        logger.debug(profile_result)
        logger.info_once(
            "Available KV cache memory: %s GiB",
            format_gib(self.available_kv_cache_memory_bytes),
        )
        logger.info(
            "GPU startup budget bytes: requested=%d weights=%d activation_peak=%d "
            "warmup_live=%d idle_reserved=%d non_torch=%d graph=%d kv=%d",
            self.requested_memory,
            profile_result.weights_memory,
            profile_result.torch_peak_increase,
            warmup_torch_residual,
            max(
                0,
                profile_result.before_profile.torch_memory
                - profile_result.before_profile.torch_allocated_memory,
            ),
            profile_result.non_torch_increase,
            cudagraph_memory_estimate_applied,
            self.available_kv_cache_memory_bytes,
        )

        if cudagraph_memory_estimate > 0:
            total_mem = self.init_snapshot.total_memory
            current_util = self.cache_config.gpu_memory_utilization
            cg_util_delta = cudagraph_memory_estimate / total_mem
            if graph_policy(self.vllm_config).estimate_graph_memory:
                equiv_util = round(current_util - cg_util_delta, 4)
                suggested_util = min(
                    round(current_util + cg_util_delta, 4),
                    1.0,
                )
                logger.info(
                    "CUDA graph memory profiling is enabled (default since "
                    "v0.21.0). The current --gpu-memory-utilization=%.4f is "
                    "equivalent to --gpu-memory-utilization=%.4f without "
                    "CUDA graph memory profiling. To maintain the same "
                    "effective KV cache size as before, increase "
                    "--gpu-memory-utilization to %.4f. To disable, set "
                    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0.",
                    current_util,
                    equiv_util,
                    suggested_util,
                )
            else:
                suggested_util = min(
                    round(current_util + cg_util_delta, 4),
                    1.0,
                )
                logger.warning(
                    "CUDA graph memory profiling is disabled "
                    "(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0). "
                    "Without it, CUDA graph memory is not accounted for "
                    "during KV cache allocation, which may require lowering "
                    "--gpu-memory-utilization to avoid OOM. Consider "
                    "re-enabling it (the default as of v0.21.0) and increasing "
                    "--gpu-memory-utilization from %.4f to %.4f.",
                    current_util,
                    suggested_util,
                )

        return int(self.available_kv_cache_memory_bytes)

    def get_kv_connector_handshake_metadata(self) -> dict | None:
        """Get KV connector metadata from this worker if available."""

        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()
        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None

        tp_rank = get_tp_group().rank_in_group
        return {tp_rank: metadata}

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return self.model_runner.get_kv_cache_spec()

    def update_max_model_len(self, max_model_len: int) -> None:
        """Update max_model_len after auto-fit to GPU memory.
        This is called when max_model_len=-1 is used and the engine
        automatically determines the maximum context length that fits
        in GPU memory. Workers need to update their cached max_model_len
        to match the engine's decision.
        """
        self.model_config.max_model_len = max_model_len
        if self.model_runner is not None:
            self.model_runner.update_max_model_len(max_model_len)
        logger.debug("Updated max_model_len to %d", max_model_len)

    @instrument(span_name="Allocate KV cache")
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate GPU KV cache with the specified kv_cache_config."""

        # Rebind the admitted geometry before KV allocation and graph capture.
        configure_attention_workspace(self.vllm_config, kv_cache_config.kv_cache_groups)

        # Update local config with adjusted num blocks after profiling,
        # so that it's available to the warmup stage.
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

        # Init kv cache connector here, because it requires
        # `kv_cache_config`.
        # NOTE(Kuntai): This need to be done before `initialize_kv_cache`,
        # because `initialize_kv_cache` will inject kv cache groups not
        # related to kv cache connector (e.g. kv cache sharing layers).
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)

        with self._maybe_get_memory_pool_context(tag="kv_cache"):
            self.model_runner.initialize_kv_cache(kv_cache_config)

        if self.model_config.enable_return_routed_experts:
            self.model_runner.init_routed_experts_capturer()

        # Build KV-zero metadata outside the CuMem pool so the bookkeeping
        # GPU tensors (seg_addrs, block-id buffers) use the standard PyTorch
        # allocator and are not discarded during sleep/wake cycles.
        if kv_cache_config.needs_kv_cache_zeroing and hasattr(
            self.model_runner, "_init_kv_zero_meta"
        ):
            self.model_runner._init_kv_zero_meta()

    def measure_extensible_kv_cache_extra_blocks(self) -> int:
        """Measure post-warmup VRAM headroom reclaimable via CUDA VMM."""
        if (
            self.model_runner is None
            or not hasattr(self.model_runner, "max_extensible_kv_cache_extra_blocks")
            or getattr(self.model_runner, "_vmm_kv_state", None) is None
            or not hasattr(self, "init_snapshot")
            or not hasattr(self, "requested_memory")
        ):
            return 0
        torch.accelerator.synchronize()
        gc.collect()
        torch.accelerator.empty_cache()
        free_after_warmup = int(torch.cuda.mem_get_info(self.device)[0])
        actual_used = max(0, int(self.init_snapshot.free_memory) - free_after_warmup)
        # Two independent upper bounds:
        # 1. Stay within the user's gpu_memory_utilization cap while keeping
        #    transient activation headroom inside that budget.
        # 2. Keep the profiled transient activation peak + 256 MiB margin
        #    physically free on the GPU (free_after_warmup - safety_reserve).
        safety_reserve = int(getattr(self, "peak_activation_memory", 0)) + (256 << 20)
        budget_remaining = int(self.requested_memory) - actual_used - safety_reserve
        reclaimable = max(0, min(budget_remaining, free_after_warmup - safety_reserve))
        extra_blocks = self.model_runner.max_extensible_kv_cache_extra_blocks(
            reclaimable
        )
        logger.info(
            "VMM KV post-warmup probe: free=%.2f GiB, actual_used=%.2f GiB, "
            "requested=%.2f GiB, reserve=%.2f GiB, reclaimable=%.2f GiB -> +%d blocks",
            free_after_warmup / (1 << 30),
            actual_used / (1 << 30),
            self.requested_memory / (1 << 30),
            safety_reserve / (1 << 30),
            reclaimable / (1 << 30),
            extra_blocks,
        )
        return extra_blocks

    def expand_extensible_kv_cache(self, extra_blocks: int) -> bool:
        if self.model_runner is None or not hasattr(
            self.model_runner, "expand_extensible_kv_cache"
        ):
            return False
        ok = bool(self.model_runner.expand_extensible_kv_cache(extra_blocks))
        if ok:
            self.cache_config.num_gpu_blocks = (
                self.model_runner.kv_cache_config.num_blocks
            )
        return ok

    def rollback_extensible_kv_cache(self) -> None:
        if self.model_runner is not None and hasattr(
            self.model_runner, "rollback_extensible_kv_cache"
        ):
            self.model_runner.rollback_extensible_kv_cache()
            self.cache_config.num_gpu_blocks = (
                self.model_runner.kv_cache_config.num_blocks
            )

    @instrument(span_name="Warmup (GPU)")
    def compile_or_warm_up_model(self) -> CompilationTimes:
        if self.vllm_config.kernel_config.topology_all_reduce.enabled and not getattr(
            self, "_topology_all_reduce_installed", False
        ):
            from vllm.distributed.device_communicators.topology_all_reduce import (
                startup,
            )

            self._topology_all_reduce_routes = startup.install(self)
            self._topology_all_reduce_installed = True

        warmup_sizes: list[int] = []

        if self.vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
            # warm up sizes that are not in cudagraph capture sizes,
            # but users still want to compile for better performance,
            # e.g. for the max-num-batched token size in chunked prefill.
            compile_sizes = self.vllm_config.compilation_config.compile_sizes
            warmup_sizes = compile_sizes.copy() if compile_sizes is not None else []  # type: ignore[assignment]
            cg_capture_sizes: list[int] = []

            if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                cg_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
                cg_capture_sizes = [] if cg_sizes is None else cg_sizes
                warmup_sizes = [x for x in warmup_sizes if x not in cg_capture_sizes]

            compile_ranges = self.vllm_config.compilation_config.get_compile_ranges()
            # For each compile_range, if none of the batch sizes
            # in warmup_sizes or cudagraph_capture_sizes are in the range,
            # add the end of the range to ensure compilation/warmup.
            all_sizes = set(cg_capture_sizes)
            all_sizes.update([x for x in warmup_sizes if isinstance(x, int)])
            for compile_range in compile_ranges:
                if not any(x in compile_range for x in all_sizes):
                    warmup_sizes.append(compile_range.end)

        # We skip EPLB here since we don't want to record dummy metrics
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(size, skip_eplb=True, remove_lora=False)
        self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)

        # Warmup and tune the kernels used during model execution before
        # cuda graph capture.
        kernel_warmup(self)
        if hasattr(self.model_runner, "_warmup_sm70_aux_kernels"):
            self.model_runner._warmup_sm70_aux_kernels()

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            cuda_graph_memory_bytes = self.model_runner.capture_model()
        self.cudagraph_memory_bytes = cuda_graph_memory_bytes

        # Compare actual vs estimated CUDA graph memory (if we did profiling)
        if (
            hasattr(self, "cudagraph_memory_estimate")
            and self.cudagraph_memory_estimate > 0
        ):
            GiB = lambda b: round(b / GiB_bytes, 2)
            diff = abs(cuda_graph_memory_bytes - self.cudagraph_memory_estimate)
            logger.info(
                "CUDA graph pool memory: %s GiB (actual), %s GiB (estimated), "
                "difference: %s GiB (%.1f%%).",
                GiB(cuda_graph_memory_bytes),
                GiB(self.cudagraph_memory_estimate),
                GiB(diff),
                100 * diff / max(cuda_graph_memory_bytes, 1),
            )

        if self.cache_config.kv_cache_memory_bytes is None and hasattr(
            self, "peak_activation_memory"
        ):
            # Suggests optimal kv cache memory size if we rely on
            # memory_profiling to guess the kv cache memory size which
            # provides peak_activation_memory and a few other memory
            # consumption. `memory_profiling` does not consider
            # CUDAGraph memory size and may not utilize all gpu memory.
            # Users may want fine-grained control to specify kv cache
            # memory size.

            # empirically observed that the memory profiling may
            # slightly underestimate the memory consumption.
            # So leave a small buffer (=150MiB) to avoid OOM.
            redundancy_buffer_memory = 150 * (1 << 20)

            non_kv_cache_memory = (
                self.model_runner.model_memory_usage
                + self.warmup_torch_memory
                + self.peak_activation_memory
                + self.non_torch_memory
                + cuda_graph_memory_bytes
            )
            kv_cache_memory_bytes_to_gpu_limit = (
                self.init_snapshot.free_memory
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )
            kv_cache_memory_bytes_to_requested_limit = (
                int(self.requested_memory)
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )

            msg = (
                f"Free memory on device "
                f"({format_gib(self.init_snapshot.free_memory)}/"
                f"{format_gib(self.init_snapshot.total_memory)} GiB) on startup. "
                f"Desired GPU memory utilization is "
                f"({self.cache_config.gpu_memory_utilization}, "
                f"{format_gib(self.requested_memory)} GiB). "
                f"Actual usage is {format_gib(self.model_runner.model_memory_usage)} "
                f"GiB for weight, {format_gib(self.peak_activation_memory)} GiB "
                f"for peak activation, {format_gib(self.warmup_torch_memory)} GiB "
                f"for persistent warmup allocations, "
                f"{format_gib(self.non_torch_memory)} GiB "
                f"for non-torch memory, and {format_gib(cuda_graph_memory_bytes)} "
                f"GiB for CUDAGraph memory. Replace gpu_memory_utilization "
                f"config with `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_requested_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_requested_limit)} GiB) to fit "
                f"into requested memory, or `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_gpu_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_gpu_limit)} GiB) to fully "
                f"utilize gpu memory. Current kv cache memory in use is "
                f"{format_gib(self.available_kv_cache_memory_bytes)} GiB."
            )

            logger.debug(msg)

        if self.use_v2_model_runner:
            # V2: Run full execute_model + sample_tokens to JIT compile triton kernels.
            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
        elif get_pp_group().is_last_rank:
            # V1: Warm up sampler and preallocate memory buffer for logits and other
            # sampling related tensors of max possible shape to avoid memory
            # fragmentation issue.
            # NOTE: This is called after `capture_model` on purpose to prevent
            # memory buffers from being cleared by `torch.accelerator.empty_cache`.
            max_num_reqs = min(
                self.scheduler_config.max_num_seqs,
                self.scheduler_config.max_num_batched_tokens,
            )

            # We skip EPLB here since we don't want to record dummy metrics
            hidden_states, last_hidden_states = self.model_runner._dummy_run(
                num_tokens=max_num_reqs,
                skip_eplb=True,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            if self.model_runner.is_pooling_model:
                self.model_runner._dummy_pooler_run(hidden_states)
            else:
                self.model_runner._dummy_sampler_run(hidden_states=last_hidden_states)

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

        self._warmup_multimodal_triton_kernels()

        # All warmup is done — start monitoring for unexpected JIT
        # compilations that would cause latency spikes during inference.
        from vllm.triton_utils.jit_monitor import (
            activate as activate_triton_jit_monitor,
        )

        activate_triton_jit_monitor()

        self._trim_qsa_warmup_cache()
        # Return unused allocator pages left by warmup_kernels and multimodal
        # Triton warmup for all CUDA models before serving starts.
        if current_platform.is_cuda():
            torch.accelerator.empty_cache()
        self._release_compile_artifact_records()

        return CompilationTimes(
            language_model=self._language_model_compilation_time(),
            encoder=self.compilation_config.encoder_compilation_time,
        )

    def _language_model_compilation_time(self) -> float:
        """Main compile time plus the specialized decode models' own time.

        The SM70 decode-graph models compile with a copied compilation config,
        so their time is not in the main config's counter.
        """
        total = self.compilation_config.compilation_time
        if self.use_v2_model_runner:
            models = [self.model_runner.model]
            speculator = self.model_runner.speculator  # type: ignore[attr-defined]
            if speculator is not None:
                models.append(speculator.model)
            for model in models:
                get_specialized_time = getattr(
                    model, "get_specialized_compilation_time", None
                )
                if get_specialized_time is not None:
                    total += get_specialized_time()
        return total

    def _warmup_multimodal_triton_kernels(self) -> None:
        """Pre-compile multimodal encoder Triton kernels before JIT monitoring."""
        if (
            not self.model_config.is_multimodal_model
            or self.device is None
            or self.device.type != "cuda"
        ):
            return
        try:
            from vllm.model_executor.layers.rotary_embedding.common import (
                ApplyRotaryEmb,
            )
        except Exception:
            return
        model = getattr(self.model_runner, "model", None)
        if model is None or not hasattr(model, "modules"):
            return
        seen_specs: set[tuple[torch.dtype, int, int, bool, bool]] = set()
        for module in model.modules():
            rotary = getattr(module, "apply_rotary_emb", None)
            if not isinstance(rotary, ApplyRotaryEmb):
                continue
            nheads = int(getattr(module, "num_attention_heads_per_partition", 0) or 4)
            headdim = int(getattr(module, "hidden_size_per_attention_head", 0) or 64)
            if headdim <= 0 or headdim % 2 != 0:
                continue
            spec = (
                self.model_config.dtype,
                nheads,
                headdim,
                bool(rotary.is_neox_style),
                bool(rotary.enable_fp32_compute),
            )
            if spec in seen_specs:
                continue
            seen_specs.add(spec)
            try:
                dummy_x = torch.zeros(
                    (2, 4, nheads, headdim),
                    dtype=self.model_config.dtype,
                    device=self.device,
                )
                dummy_cos = torch.ones(
                    (4, headdim // 2),
                    dtype=self.model_config.dtype,
                    device=self.device,
                )
                dummy_sin = torch.zeros_like(dummy_cos)
                rotary(dummy_x, dummy_cos, dummy_sin)
                del dummy_x, dummy_cos, dummy_sin
            except Exception:
                logger.debug(
                    "Skipping multimodal rotary Triton warmup for spec=%s",
                    spec,
                    exc_info=True,
                )

    @staticmethod
    def _release_compile_artifact_records() -> int:
        """Drop torch's in-memory copies of loaded compile artifacts.

        Torch records every loaded FX-graph artifact (pickled bytes) for
        ``torch.compiler.save_cache_artifacts``; vLLM keeps its own compile
        cache and never calls it, so after warmup the records only hold host
        memory (~140 MiB per worker on Flash-Next).
        """
        try:
            from torch.compiler._cache import CacheArtifactManager
        except ImportError:
            return 0
        released = sum(
            len(getattr(artifact, "content", b"") or b"")
            for artifact in CacheArtifactManager._seen_artifacts
        )
        CacheArtifactManager.clear()
        if released:
            logger.info(
                "Released %.1f MiB of recorded compile artifacts.", released / 2**20
            )
        return released

    def _trim_qsa_warmup_cache(self) -> bool:
        """Release unused warmup pages after all active buffers are prepared."""
        policy = self.vllm_config.kernel_config
        if not (
            policy.qsa_host_kv_trim_warmup_cache
            or policy.qsa_host_kv_allocator_headroom_mib
        ):
            return False
        if not any(
            getattr(module, "host_kv", None) is not None
            for module in self.compilation_config.static_forward_context.values()
        ):
            return False
        if policy.qsa_host_kv_trim_warmup_cache:
            torch.accelerator.empty_cache()
            logger.info(
                "Returned unused host-QSA warmup allocator pages; "
                "active buffers and captured private pools remain owned."
            )
        if policy.qsa_host_kv_allocator_headroom_mib:
            limit = current_platform.limit_allocator_headroom(
                policy.qsa_host_kv_allocator_headroom_mib * 1024**2, self.device
            )
            logger.info(
                "Host-QSA Torch allocator limit=%d bytes; requested "
                "headroom=%d MiB beyond measured non-Torch use.",
                limit,
                policy.qsa_host_kv_allocator_headroom_mib,
            )
        return True

    def reset_mm_cache(self) -> None:
        self.model_runner.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def get_sm70_acceleration_report(self) -> dict:
        """Read local selector decisions without rerunning capability probes."""
        from vllm.sm70_profiles.acceleration import (
            loaded_cuda_model_storage,
            loaded_gguf_layers,
            loaded_linear_kernels,
            loaded_native_workspace,
            loaded_qsa_cache_storage,
            loaded_sm70_preparations,
        )

        selections = self.vllm_config.kernel_config.linear_kernel_selections
        transports = self.vllm_config.kernel_config.ple_result_transports
        row_readers = (
            self._ple_offload_worker_handle.row_readers
            if self._ple_offload_worker_handle is not None
            else {}
        )
        manager = getattr(self.model_runner, "cudagraph_manager", None)
        mode = (
            self.compilation_config.cudagraph_mode
            if manager is None
            else manager.cudagraph_mode
        )
        snapshot = MemorySnapshot(device=self.device)
        cache = self.model_runner.kv_cache_config
        report = {
            "rank": self.rank,
            "scope": "loaded_layer_selection",
            "compilation_mode": self.compilation_config.mode.name,
            "cudagraph_mode": mode.name,
            "decode_cudagraph_mode": mode.decode_mode().name,
            "mixed_cudagraph_mode": mode.mixed_mode().name,
            "linear_kernel_selections": selections,
            "collective_kernel_selections": (
                self.vllm_config.kernel_config.collective_kernel_selections
            ),
            "ple_result_transports": transports,
            "ple_disk_row_readers": row_readers,
            "ple_pinned_decoders": self.vllm_config.kernel_config.ple_pinned_decoders,
            "ple_packed_result_decoders": (
                self.vllm_config.kernel_config.ple_packed_result_decoders
            ),
            "ple_pinned_tables": [
                {
                    "layer": name,
                    "packed_bytes": module.ple_host_storage.numel(),
                    "rows": module._host_rows,
                    "source_type": module._source_type,
                }
                for name, module in self.model_runner.model.named_modules()
                if hasattr(module, "_pinned_codebook")
            ],
            "prepared_linear_kernels": loaded_linear_kernels(self.model_runner.model),
            "prepared_gguf_layers": loaded_gguf_layers(self.model_runner.model),
            "registered_model_storage": loaded_cuda_model_storage(
                {
                    "target": self.model_runner.model,
                    "draft": getattr(
                        getattr(self.model_runner, "speculator", None)
                        or getattr(self.model_runner, "drafter", None),
                        "model",
                        None,
                    ),
                }
            ),
            "memory_accounting": {
                "torch_allocated_bytes": torch.accelerator.memory_allocated(
                    self.device
                ),
                "torch_reserved_bytes": snapshot.torch_memory,
                "driver_used_bytes": snapshot.cuda_memory,
                "driver_non_torch_bytes": snapshot.non_torch_memory,
                "model_load_delta_bytes": self.model_runner.model_memory_usage,
                "device_cache_pool_bytes": sum(
                    t.size for t in cache.kv_cache_tensors if not t.host_backed
                ),
                "host_cache_pool_bytes": sum(
                    t.size for t in cache.kv_cache_tensors if t.host_backed
                ),
                "recurrent_state_pool_bytes": sum(
                    t.size for t in cache.kv_cache_tensors if t.physical_num_blocks
                ),
                "graph_capture_delta_bytes": getattr(
                    self, "cudagraph_memory_bytes", None
                ),
                "turbomind_workspace": loaded_native_workspace(self.vllm_config),
                "qsa": loaded_qsa_cache_storage(
                    self.compilation_config.static_forward_context
                ),
                "scope": "post_warmup; graph_delta_may_overlap_registered_workspaces",
            },
            "model_input_preparation": {
                "scope": "model_state_capability",
                "full_graph_phase": (
                    "before_attention_metadata"
                    if getattr(
                        getattr(self.model_runner, "model_state", None),
                        "supports_early_input_preparation",
                        False,
                    )
                    else "after_attention_metadata"
                ),
                "fallback_reason": (
                    None
                    if getattr(
                        getattr(self.model_runner, "model_state", None),
                        "supports_early_input_preparation",
                        False,
                    )
                    else "model_state_has_not_declared_independent_inputs"
                ),
                "stream_order": "current_cuda_stream",
            },
            "sm70_preparations": loaded_sm70_preparations(self.model_runner.model),
        }
        if manager is not None:
            report["captured_full_decode_tokens"] = sorted(
                {
                    desc.num_tokens
                    for desc in manager.graphs
                    if desc.cg_mode.name == "FULL"
                    and desc.uniform_token_count in (None, manager.decode_query_len)
                }
            )
        return report

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    def get_compilation_match_table(self) -> dict[str, int]:
        from vllm.compilation.passes.vllm_inductor_pass import get_match_table

        return get_match_table()

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """Get encoder timing stats from model runner."""
        return self.model_runner.get_encoder_timing_stats()

    def annotate_profile(self, scheduler_output):
        # add trace annotation so that we can easily distinguish
        # context/generation request numbers in each iteration.
        # A context request is a request that has not yet generated any tokens
        if not self.profiler:
            return nullcontext()

        self.profiler.step()

        iteration_details = compute_iteration_details(scheduler_output)

        annotation = "".join(
            [
                "execute_context_",
                str(iteration_details.num_ctx_requests),
                "(",
                str(iteration_details.num_ctx_tokens),
                ")_generation_",
                str(iteration_details.num_generation_requests),
                "(",
                str(iteration_details.num_generation_tokens),
                ")",
            ]
        )
        return self.profiler.annotate_context_manager(annotation)

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if _INLINE_DRAFTS and get_pp_group().is_last_rank:
            v41_trace.mark("s_enter")
            output = self.model_runner.sample_tokens(grammar_output)
            if isinstance(output, ModelRunnerOutput):
                # The drafts of this step ride with its output, so the engine
                # needs no take_draft_token_ids round trip through every worker.
                setattr(  # noqa: B010 (a V4.1-only attribute of this output)
                    output, "v41_drafts", self.model_runner.take_draft_token_ids()
                )
            v41_trace.mark("s_exit", sync=True)
            v41_trace.gmark("tail_end")
            return output
        if v41_trace.ENABLED:
            v41_trace.mark("s_enter")
            output = self.model_runner.sample_tokens(grammar_output)
            v41_trace.mark("s_exit", sync=True)
            v41_trace.gmark("tail_end")
            return output
        if not _STEP_TIMING:
            return self.model_runner.sample_tokens(grammar_output)
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        host = time.perf_counter()
        output = self.model_runner.sample_tokens(grammar_output)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        rows = _TIMING.setdefault("sample", [])
        rows.append((start.elapsed_time(end), (time.perf_counter() - host) * 1e3))
        if len(rows) >= 50 and get_tp_group().rank_in_group == 0:
            gpu = sorted(r[0] for r in rows)[len(rows) // 2]
            cpu = sorted(r[1] for r in rows)[len(rows) // 2]
            logger.info(
                "V41 step timing sample_tokens: GPU %.2f ms, host %.2f ms "
                "(median of %d)",
                gpu,
                cpu,
                len(rows),
            )
            rows.clear()
        return output

    def _use_sm70_static_pp_hidden_transfer(self, num_tokens: int) -> bool:
        """Whether this step has the exact metadata-free PP tensor contract."""
        if (
            not self.vllm_config.parallel_config.communication.value(
                "pp_static_hidden_transfer"
            )
            or num_tokens != 1
        ):
            return False
        cached = getattr(self, "_sm70_static_pp_hidden_contract", None)
        if cached is not None:
            return bool(cached)

        config = self.vllm_config
        parallel_config = config.parallel_config
        compilation_config = config.compilation_config
        model_config = config.model_config
        enabled = not (
            parallel_config.pipeline_parallel_size != 2
            or parallel_config.tensor_parallel_size != 4
            or parallel_config.enable_dbo
            or parallel_config.ubatch_size > 1
            or config.scheduler_config.max_num_seqs != 1
            or getattr(config, "speculative_config", None) is not None
            or compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            or compilation_config.pass_config.enable_sp
            or model_config.dtype != torch.float16
        )

        schema_matches = False
        if enabled:
            try:
                schema = self.model_runner.model.make_empty_intermediate_tensors(
                    batch_size=1,
                    dtype=model_config.dtype,
                    device=torch.device("meta"),
                ).tensors
                hidden_states = schema.get("hidden_states")
                schema_matches = bool(
                    tuple(schema) == ("hidden_states",)
                    and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.shape == (1, 4, 4096)
                    and hidden_states.dtype == torch.float16
                    and hidden_states.is_contiguous()
                )
            except (AttributeError, RuntimeError, TypeError):
                # This is an optional fast path; unsupported model-provided
                # schema construction retains the metadata protocol.
                schema_matches = False
        enabled = bool(
            enabled
            and schema_matches
            and current_platform.is_cuda()
            and current_platform.is_device_capability((7, 0))
        )
        self._sm70_static_pp_hidden_contract = enabled
        return enabled

    def _record_step_timing(self, host_start: float) -> None:
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        end.synchronize()
        gpu = _TIMING["ready"].elapsed_time(end)
        _TIMING["ready"] = None
        rows = _TIMING["rows"]
        rows.append((gpu, (time.perf_counter() - host_start) * 1e3))
        if len(rows) >= 50 and get_tp_group().rank_in_group == 0:
            gpu_ms = sorted(r[0] for r in rows)[len(rows) // 2]
            host_ms = sorted(r[1] for r in rows)[len(rows) // 2]
            logger.info(
                "V41 step timing PP%d: GPU ready->end %.2f ms, host "
                "execute_model %.2f ms (median of %d decode steps)",
                get_pp_group().rank_in_group,
                gpu_ms,
                host_ms,
                len(rows),
            )
            rows.clear()

    def _rank0_pp_recv(self, num_tokens: int):
        """VLLM_V41_PP_RANK0=1 (default off): metadata-free PP receive.

        The previous stage's TP rank 0 sends the replicated tensors straight
        into this stage's persistent graph-input buffers (both sides know the
        schema: the model's intermediate tensors, cut to the scheduled
        tokens). The other TP ranks zero theirs, and one TP all-reduce per
        tensor (a sum with zeros, exact) gives every rank the same bytes at
        the same time. One copy crosses the network; no CPU metadata blocks
        the host before the forward.
        """
        if not _PP_RANK0:
            return None
        buffers = self.model_runner.intermediate_tensors
        if buffers is None:
            # The sender has no fallback: both sides must use this protocol.
            raise RuntimeError("VLLM_V41_PP_RANK0 needs persistent PP input buffers")
        tp = get_tp_group()
        views = {key: value[:num_tokens] for key, value in buffers.tensors.items()}
        max_cg = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
        use_pf_fp16 = (
            _PP_PF_FP16
            and num_tokens > max(256, max_cg)
            and "hidden" in views
            and views["hidden"].dtype == torch.float32
            and views["hidden"].dim() == 3
            and views["hidden"].shape[2] == 5120
        )
        fp32_hidden_dst = views["hidden"] if use_pf_fp16 else None
        if fp32_hidden_dst is not None:
            h_shape = fp32_hidden_dst.shape
            h_dev = fp32_hidden_dst.device
            wire_views: dict[str, torch.Tensor] = {}
            for key, value in views.items():
                if key == "hidden":
                    wire_views["hidden_q16"] = torch.empty(
                        h_shape, dtype=torch.float16, device=h_dev
                    )
                    wire_views["hidden_sc"] = torch.empty(
                        (h_shape[0], h_shape[1], 1), dtype=torch.float32, device=h_dev
                    )
                else:
                    wire_views[key] = value
            views = wire_views
        early_side: torch.cuda.Stream | None = None
        if _PP_RECV_SIDE and num_tokens <= 256:
            # Slot j is reused 4 receiving steps later. The side stream first
            # waits for the main stream to pass the start of the step two
            # receives back, which is after the last reader of slot j (the
            # TP exchange of the step four receives back) was enqueued.
            slots = 4
            if not self._pp_side_slots:
                self._pp_side_slots = [
                    {
                        key: torch.empty_like(value[:256])
                        for key, value in buffers.tensors.items()
                    }
                    for _ in range(slots)
                ]
            step = self._pp_side_step
            self._pp_side_step += 1
            event = torch.cuda.Event()
            event.record()
            self._pp_side_events[step % slots] = event
            slot = self._pp_side_slots[step % slots]
            views = {key: slot[key][:num_tokens] for key in views}
            if tp.rank_in_group == 0:
                side = self._pp_recv_stream
                if side is None:
                    side = self._pp_recv_stream = torch.cuda.Stream()
                guard = self._pp_side_events[(step - 2) % slots]
                if step >= 2 and guard is not None:
                    side.wait_event(guard)
                with torch.cuda.stream(side):
                    handles = get_pp_group().irecv_tensor_dict_static(views)
            else:
                handles = []
                for value in views.values():
                    value.zero_()
        elif _PP_RECV_EARLY and num_tokens > max(8, max_cg):
            # Prefill (> max_cudagraph_capture_size): receive into fresh tensors
            # allocated on an idle side stream so 40G IB transfers overlap the
            # previous step's forward without touching CUDA graph buffers.
            if tp.rank_in_group == 0:
                side = self._pp_recv_stream
                if side is None:
                    side = self._pp_recv_stream = torch.cuda.Stream()
                early_side = side
                with torch.cuda.stream(side):
                    views = {
                        key: torch.empty_like(value) for key, value in views.items()
                    }
                    for v in views.values():
                        v.record_stream(side)
                    handles = get_pp_group().irecv_tensor_dict_static(views)
            else:
                views = {key: torch.zeros_like(value) for key, value in views.items()}
                handles = []
        elif tp.rank_in_group == 0:
            handles = get_pp_group().irecv_tensor_dict_static(views)
        else:
            handles = []
            for value in views.values():
                value.zero_()
        tensor_dict = dict(views)

        def _broadcast() -> None:
            if early_side is not None:
                cur = torch.cuda.current_stream()
                cur.wait_stream(early_side)
                for v in views.values():
                    v.record_stream(cur)
            for key, value in views.items():
                if tp.world_size == 1:
                    continue
                if value.is_floating_point() and (
                    value.numel() * value.element_size() <= (4 << 20)
                ):
                    tensor_dict[key] = tp.all_reduce(value)
                elif (
                    key == "v41_topk"
                    and value.dtype == torch.int32
                    and value.numel() * 4 <= (4 << 20)
                ):
                    vf = (
                        value.to(torch.float32)
                        if tp.rank_in_group == 0
                        else torch.zeros(
                            value.shape, dtype=torch.float32, device=value.device
                        )
                    )
                    value.copy_(tp.all_reduce(vf).to(torch.int32))
                else:
                    tp.broadcast(value, src=0)
            if use_pf_fp16 and fp32_hidden_dst is not None:
                from vllm.models.deepseek_v41.native import load_v41sk

                load_v41sk()
                hq = tensor_dict.pop("hidden_q16")
                hs = tensor_dict.pop("hidden_sc")
                torch.ops.v41sk.pp_unpack_hidden_fp16(hq, hs, fp32_hidden_dst)
                tensor_dict["hidden"] = fp32_hidden_dst

        if use_pf_fp16 and fp32_hidden_dst is not None:
            tensor_dict["hidden"] = fp32_hidden_dst
        return tensor_dict, handles, [_broadcast]

    @staticmethod
    def _is_static_pp_hidden_tensor_dict(
        tensor_dict: dict[str, torch.Tensor], num_tokens: int
    ) -> bool:
        if tuple(tensor_dict) != ("hidden_states",):
            return False
        hidden_states = tensor_dict["hidden_states"]
        return bool(
            hidden_states.shape == (num_tokens, 4, 4096)
            and hidden_states.dtype == torch.float16
            and hidden_states.is_cuda
            and hidden_states.is_contiguous()
        )

    def _static_pp_hidden_recv_buffers(
        self, num_tokens: int
    ) -> dict[str, torch.Tensor] | None:
        if not self._use_sm70_static_pp_hidden_transfer(num_tokens):
            return None
        buffers = self.model_runner.intermediate_tensors
        if buffers is None or tuple(buffers.tensors) != ("hidden_states",):
            raise RuntimeError(
                "static PP hidden transfer requires one persistent "
                "hidden_states input buffer"
            )
        hidden_states = buffers.tensors["hidden_states"][:num_tokens]
        tensor_dict = {"hidden_states": hidden_states}
        if not self._is_static_pp_hidden_tensor_dict(tensor_dict, num_tokens):
            raise RuntimeError(
                "static PP hidden transfer input buffer violates its fixed schema"
            )
        return tensor_dict

    @torch.inference_mode()
    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        # A pending PP send whose tensors the next forward may overwrite (CUDA
        # graph outputs) must finish before it. Eager sends own a copy because
        # providers can return reusable workspace even outside CUDA graphs.
        # That copy stays live until communication completes, allowing the next
        # forward to overlap the send without overwriting its input.
        if _PP_SEND_DEFER:
            # Sends read private copies: wait for the one two steps back, so
            # the previous step's send overlaps this step's forward.
            for handle in self._pp_send_old:
                handle.wait()
            self._pp_send_old = self._pp_send_work
            self._pp_send_work = []
        elif not self._pp_send_overlaps_next_step:
            self._wait_pp_sends()

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and _DELAY_FILE:
            _injected_delay(get_pp_group().rank_in_group)
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        all_gather_tensors = {}
        compilation_config = self.vllm_config.compilation_config
        parallel_config = self.vllm_config.parallel_config

        if (
            parallel_config.pipeline_parallel_size > 1
            and compilation_config.pass_config.enable_sp
            and forward_pass
        ):
            # currently only supported by V1 GPUModelRunner
            assert not self.use_v2_model_runner
            num_scheduled_tokens_np = np.array(
                list(scheduler_output.num_scheduled_tokens.values()),
                dtype=np.int32,
            )
            # TODO(lucas): This is pretty gross; ideally we should only ever call
            # `_determine_batch_execution_and_padding` once (will get called again
            # in `execute_model`) but this requires a larger refactor of PP.
            _, batch_desc, _, _, _ = (
                self.model_runner._determine_batch_execution_and_padding(
                    num_tokens=num_scheduled_tokens,
                    num_reqs=len(num_scheduled_tokens_np),
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    max_num_scheduled_tokens=num_scheduled_tokens_np.max(),
                    use_cascade_attn=False,  # TODO(lucas): Handle cascade attention
                    force_uniform_decode=(
                        self.model_runner._compute_force_uniform_decode(
                            scheduler_output
                        )
                    ),
                )
            )
            all_gather_tensors = {
                "residual": not is_residual_scattered_for_sp(
                    self.vllm_config, batch_desc.num_tokens
                )
            }

        if forward_pass and not get_pp_group().is_first_rank:
            comm_postprocess: list[Callable[[], None]]
            tensor_dict = self._static_pp_hidden_recv_buffers(num_scheduled_tokens)
            rank0 = self._rank0_pp_recv(num_scheduled_tokens)
            if rank0 is not None:
                tensor_dict, comm_handles, comm_postprocess = rank0
            elif tensor_dict is not None:
                comm_handles = get_pp_group().irecv_tensor_dict_static(tensor_dict)
                comm_postprocess = []
                logger.info_once(
                    "Default SM70 metadata-free PP hidden transfer enabled."
                )
            else:
                tensor_dict, comm_handles, comm_postprocess = (
                    get_pp_group().irecv_tensor_dict(
                        all_gather_group=get_tp_group(),
                        all_gather_tensors=all_gather_tensors,
                    )
                )
            assert tensor_dict is not None
            intermediate_tensors = AsyncIntermediateTensors(
                tensor_dict,
                comm_handles=comm_handles,
                comm_postprocess=comm_postprocess,
            )

        if _STEP_TIMING:
            host_start = time.perf_counter()
            if get_pp_group().is_first_rank:
                _timing_mark_ready()
        if v41_trace.ENABLED:
            v41_trace.mark("launch", n=num_scheduled_tokens)
        with self.annotate_profile(scheduler_output):
            if _MEMSNAP_DIR and forward_pass:
                _memsnap_step(
                    get_pp_group().rank_in_group,
                    num_scheduled_tokens,
                    len(scheduler_output.num_scheduled_tokens),
                )
            try:
                output = self.model_runner.execute_model(
                    scheduler_output, intermediate_tensors
                )
            except torch.OutOfMemoryError:
                if _MEMSNAP_DIR:
                    _memsnap_dump(get_pp_group().rank_in_group)
                raise
            if num_scheduled_tokens >= 2048:
                current_platform.reclaim_driver_headroom_if_low(self.device)
            if _STEP_TIMING and num_scheduled_tokens <= 8 and _TIMING["ready"]:
                self._record_step_timing(host_start)
            if v41_trace.ENABLED:
                v41_trace.mark("fwd_done", sync=True, n=num_scheduled_tokens)
                v41_trace.gmark("fwd_end", n=num_scheduled_tokens)
            if (
                self.use_v2_model_runner
                and self.model_runner.is_pooling_model
                and output is None
            ):
                output = self.model_runner.pool()  # type: ignore
            if isinstance(
                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType
            ):
                return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert (
            parallel_config.distributed_executor_backend != "external_launcher"
            and not get_pp_group().is_last_rank
        )

        self._wait_pp_sends()
        static_transfer = self._use_sm70_static_pp_hidden_transfer(num_scheduled_tokens)
        # VLLM_V41_PP_RANK0 sends manage their own copies (PP_SEND_DEFER).
        self._pp_send_overlaps_next_step = not _PP_RANK0 and self._pp_send_overlaps(
            num_scheduled_tokens, static_transfer
        )
        # The exact SM70 B1 path sends the replicated tensor directly into
        # the next stage's persistent graph-input buffer without CPU metadata.
        if _PP_RANK0:
            # Replicated across TP: only TP rank 0 sends, without metadata.
            if get_tp_group().rank_in_group == 0:
                max_cg = (
                    self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
                )
                use_pf_fp16 = (
                    _PP_PF_FP16
                    and num_scheduled_tokens > max(256, max_cg)
                    and "hidden" in output.tensors
                    and output.tensors["hidden"].dtype == torch.float32
                    and output.tensors["hidden"].dim() == 3
                    and output.tensors["hidden"].shape[2] == 5120
                )
                send_dict: dict[str, torch.Tensor] = {}
                if use_pf_fp16:
                    from vllm.models.deepseek_v41.native import load_v41sk

                    load_v41sk()
                for key, value in output.tensors.items():
                    v = value[:num_scheduled_tokens]
                    if use_pf_fp16 and key == "hidden":
                        h16 = torch.empty(v.shape, dtype=torch.float16, device=v.device)
                        hsc = torch.empty(
                            (v.shape[0], v.shape[1], 1),
                            dtype=torch.float32,
                            device=v.device,
                        )
                        torch.ops.v41sk.pp_pack_hidden_fp16(v.contiguous(), h16, hsc)
                        send_dict["hidden_q16"] = h16
                        send_dict["hidden_sc"] = hsc
                    else:
                        send_dict[key] = v.clone() if _PP_SEND_DEFER else v
                self._pp_send_work = get_pp_group().isend_tensor_dict_static(send_dict)
            else:
                self._pp_send_work = []
            if v41_trace.ENABLED:
                v41_trace.mark("sent")
        elif static_transfer:
            if not self._is_static_pp_hidden_tensor_dict(
                output.tensors, num_scheduled_tokens
            ):
                raise RuntimeError(
                    "static PP hidden transfer output violates its fixed schema"
                )
            self._pp_send_work = get_pp_group().isend_tensor_dict_static(output.tensors)
            logger.info_once("Default SM70 metadata-free PP hidden transfer enabled.")
        else:
            send_tensors = output.tensors
            if self._pp_send_overlaps_next_step:
                self._pp_send_tensors = {
                    name: tensor.clone() for name, tensor in send_tensors.items()
                }
                send_tensors = self._pp_send_tensors
            self._pp_send_work = get_pp_group().isend_tensor_dict(
                send_tensors,
                all_gather_group=get_tp_group(),
                all_gather_tensors=all_gather_tensors,
            )

        return None

    def _pp_send_overlaps(self, num_tokens: int, static_transfer: bool) -> bool:
        """Whether this step can send an owned copy across the next forward.

        Graph-sized and static transfers keep the existing synchronization.
        Eager outputs are not assumed to own fresh storage.
        """
        compilation_config = self.vllm_config.compilation_config
        largest_graph = compilation_config.max_cudagraph_capture_size or 0
        return not static_transfer and num_tokens > largest_graph

    def _wait_pp_sends(self) -> None:
        for handle in self._pp_send_work:
            handle.wait()
        self._pp_send_work = []
        self._pp_send_tensors = None

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def profile(self, is_start: bool = True, profile_prefix: str | None = None):
        # Check if profiling is enabled
        if self.profiler_config is None or self.profiler_config.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if is_start:
            # Generate the trace name by combining prefix with comprehensive rank suffix
            from vllm.distributed.utils import get_worker_rank_suffix

            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)

            # Build the full trace name
            if profile_prefix:
                trace_name = f"{profile_prefix}_{rank_suffix}"
            else:
                trace_name = rank_suffix

            # Create the profiler wrapper only on the first start call
            if self.profiler is None:
                profiler_type = self.profiler_config.profiler
                if profiler_type == "torch":
                    self.profiler = TorchProfilerWrapper(
                        self.profiler_config,
                        worker_name=trace_name,
                        local_rank=self.local_rank,
                        activities=["CPU", "CUDA"],
                    )
                    logger.debug(
                        "Starting torch profiler with trace name: %s", trace_name
                    )
                elif profiler_type == "cuda":
                    self.profiler = CudaProfilerWrapper(self.profiler_config)
                    logger.debug("Starting CUDA profiler")
                else:
                    # Config validation should prevent this code being reached
                    raise ValueError(
                        f"Invalid profiler value of {self.profiler_config.profiler}"
                    )

            # If profiler already initialized, restart profiling but keep
            # the original trace name from the first initialization.
            self.profiler.start()
        else:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            self.profiler.stop()

    def execute_dummy_batch(self) -> None:
        num_tokens = getattr(self.model_runner, "uniform_decode_query_len", 1)
        self.model_runner._dummy_run(num_tokens, uniform_decode=True)

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)

    def check_health(self) -> None:
        # worker will always be healthy as long as it's running.
        return

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        from vllm.model_executor.model_loader import ShardedStateLoader

        ShardedStateLoader.save_model(
            self.model_runner.model,
            path,
            pattern=pattern,
            max_size=max_size,
        )

    def save_tensorized_model(self, tensorizer_config: "TensorizerConfig") -> None:
        TensorizerLoader.save_model(
            self.get_model(),
            tensorizer_config=tensorizer_config,
            model_config=self.model_config,
        )

    def _check_weight_transfer_engine(self) -> None:
        if self.weight_transfer_engine is None:
            raise RuntimeError(
                "Weight transfer not configured. "
                "Please set weight_transfer_config to enable weight transfer."
            )

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        """
        Initialize weight transfer mechanism.
        For NCCL backend, this creates a process group with the trainer.

        Args:
            init_info: Dictionary containing backend-specific initialization info
        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None
        # Parse dict into backend-specific typed dataclass
        typed_init_info = self.weight_transfer_engine.parse_init_info(init_info)
        self.weight_transfer_engine.init_transfer_engine(typed_init_info)

    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        """
        Start a new weight update.

        Prepares the model for receiving weights. For checkpoint format,
        this initializes state for layerwise processing. For kernel format, this is
        a no-op but must still be called for consistency.

        Args:
            is_checkpoint_format: Whether incoming weights are in checkpoint
                format (need layerwise processing) or kernel format (direct
                copy). Stored as state for finish_weight_update.
        """
        self._check_weight_transfer_engine()

        if self._weight_update_active:
            raise RuntimeError(
                "start_weight_update called while a weight update is "
                "already active. Call finish_weight_update first."
            )

        if is_checkpoint_format:
            from vllm.model_executor.model_loader.reload import (
                initialize_layerwise_reload,
            )

            model = self.model_runner.model
            with torch.device(self.device):
                initialize_layerwise_reload(model)

        # Store state so update_weights/finish_weight_update can check
        self._is_checkpoint_format = is_checkpoint_format
        self._weight_update_active = True

    def update_weights(self, update_info: dict) -> None:
        """
        Receive weights from the trainer (one or more chunks).

        start_weight_update must be called before update_weights and
        finish_weight_update must be called after.

        Args:
            update_info: Dictionary containing backend-specific update info
        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before update_weights."
            )

        # Parse dict into backend-specific typed dataclass
        typed_update_info = self.weight_transfer_engine.parse_update_info(update_info)

        model = self.model_runner.model

        with torch.device(self.device):
            if self._is_checkpoint_format:
                self.weight_transfer_engine.receive_weights(
                    typed_update_info,
                    load_weights=model.load_weights,
                )
            else:
                # Weights are already in kernel format, copy directly
                def load_weights_direct(
                    weights: list[tuple[str, torch.Tensor]],
                ) -> None:
                    for name, weight in weights:
                        param = model.get_parameter(name)
                        param.copy_(weight)

                self.weight_transfer_engine.receive_weights(
                    typed_update_info,
                    load_weights=load_weights_direct,
                )

        # NCCL broadcast/packed path are asynchronous.
        # Sync here so the next step uses the new weights.
        torch.accelerator.synchronize()

    def finish_weight_update(self) -> None:
        """
        Finish the current weight update.

        For checkpoint format, this runs layerwise postprocessing.
        Uses the is_checkpoint_format state stored by start_weight_update.
        """
        self._check_weight_transfer_engine()

        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before finish_weight_update."
            )

        is_checkpoint_format = self._is_checkpoint_format

        if is_checkpoint_format:
            from vllm.model_executor.model_loader.reload import (
                finalize_layerwise_reload,
            )

            model = self.model_runner.model
            with torch.device(self.device):
                finalize_layerwise_reload(model, self.model_config)

        # Reset state
        self._weight_update_active = False
        self._is_checkpoint_format = True

    def shutdown(self) -> None:
        from vllm.v1.worker.gpu.shutdown import log_loaded_attention_route_summaries

        log_loaded_attention_route_summaries(self.vllm_config)
        # has_kv_transfer_group can be None during interpreter shutdown.
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()
        if self.profiler is not None:
            self.profiler.shutdown()

        if weight_transfer_engine := getattr(self, "weight_transfer_engine", None):
            weight_transfer_engine.shutdown()

        if self._ple_offload_worker_handle is not None:
            self._ple_offload_worker_handle.close()
            self._ple_offload_worker_handle = None

        # Release GPU resources held by the model runner so that memory
        # can be reclaimed when running in-process
        if model_runner := getattr(self, "model_runner", None):
            model_runner.shutdown()

        from vllm.runtime_resources import release_runtime_resources

        release_runtime_resources(self.vllm_config)

    def elastic_ep_execute(self, execute_method: str, *args, **kwargs):
        return self.elastic_ep_executor.execute(execute_method, *args, **kwargs)


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str | None = None,
    local_rank: int = -1,
    backend: str = "nccl",
) -> None:
    """Initialize the distributed environment."""
    parallel_config = vllm_config.parallel_config
    from vllm.model_executor.layers.batch_invariant import init_batch_invariance

    init_batch_invariance()
    override_envs_for_eplb(parallel_config)
    set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)

    init_method = distributed_init_method or "env://"

    timeout = None
    if parallel_config.distributed_timeout_seconds is not None:
        timeout = timedelta(seconds=parallel_config.distributed_timeout_seconds)

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            parallel_config.world_size,
            rank,
            init_method,
            local_rank,
            backend,
            timeout,
        )

        ensure_model_parallel_initialized(
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
            parallel_config.prefill_context_parallel_size,
            parallel_config.decode_context_parallel_size,
        )

    # Init ec connector here before KV caches init
    # NOTE: We do not init KV caches for Encoder-only instance in EPD disagg mode
    ensure_ec_transfer_initialized(vllm_config)
