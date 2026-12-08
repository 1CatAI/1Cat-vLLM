# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for PLE layers that support cross-process CPU offload.

Synchronization between the offload process and the GPU main stream is
handled by :class:`CpuGpuSemaphore`. Capable devices use CUDA
``cuStreamWaitValue32`` / ``cuStreamWriteValue32``. Volta (SM70) reports
``CAN_USE_64_BIT_STREAM_MEM_OPS=0`` and those driver calls return
``CUDA_ERROR_NOT_SUPPORTED``, so the semaphore falls back to a stream
``fill_`` plus a graph-capturable spin wait.

CUDA IPC decode-step timeline
----------------------------
Offload process (CPU)                  GPU main stream (forward)
-----------------------------          ------------------------------
forward_impl() on CPU                  ... other GPU ops ...
pinned -> GPU async H2D (copy_stream)   WaitValue32(flag==1)  <- in Graph
WriteValue32(flag=1, copy_stream)       return _gpu_output_buffer[:n]
                                       ... model consumes output ...
                                       WriteValue32(flag=0)  <- after forward
Mapped transport instead writes a small shared CPU result, publishes a host
release flag, and performs H2D on the consumer stream after WaitValue32. It
never maps the complete embedding table.
"""

import ctypes
import functools
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics
from vllm.config.execution_policy import ple_policy
from vllm.logger import init_logger
from vllm.utils.import_utils import LazyLoader
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

if TYPE_CHECKING:
    from cuda.bindings import driver as cuda_driver
else:
    cuda_driver = LazyLoader("cuda_driver", globals(), "cuda.bindings.driver")

# Module-level flag set to True inside the offload subprocess.
# Because the offload process and GPU worker processes are separate OS
# processes (spawned via multiprocessing), each has its own memory space.
# A plain module-level bool is sufficient -- no thread-local storage needed.
_offload_worker_flag = False


def ple_offload_enabled(config=None) -> bool:
    """Use the engine's resolved cascade, retaining legacy explicit offload."""
    if ple_policy(config).cpu:
        return True
    if config is None:
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
    kernel = getattr(config, "kernel_config", None)
    return bool(getattr(kernel, "ple_disk_cascade_active", False))


def is_offload_process() -> bool:
    """Return True inside the dedicated PLE CPU-offload subprocess."""
    return _offload_worker_flag


def mark_as_offload_worker() -> None:
    """Mark the current process as the dedicated PLE offload worker."""
    global _offload_worker_flag
    _offload_worker_flag = True


def _cuda_check(result: Any, operation: str) -> Any:
    """Check the ``(CUresult, ...)`` tuple returned by cuda-python calls."""
    error = result[0] if isinstance(result, tuple) else result
    if error.value != 0:
        raise RuntimeError(f"{operation} failed: {error}")
    return result


_STREAM_MEM_OPS_CACHE: dict[int | None, bool] = {}
_SPIN_WAIT_FUNCTION = None
_PLE_SPIN_WAIT_PTX = b"""
.version 6.0
.target sm_70
.address_size 64

.visible .entry vllm_ple_spin_wait_eq(
    .param .u64 flag,
    .param .u32 expected
)
{
    .reg .pred %p;
    .reg .u32 %r, %e;
    .reg .u64 %rd;

    ld.param.u64 %rd, [flag];
    ld.param.u32 %e, [expected];
L0:
    ld.global.cg.u32 %r, [%rd];
    setp.ne.u32 %p, %r, %e;
    @%p bra L0;
    ret;
}
"""


def stream_mem_ops_supported(device: torch.device | None = None) -> bool:
    """Return whether ``cuStreamWait/WriteValue32`` is usable on ``device``.

    Missing CUDA, failed queries, and CPU tensors keep the historical driver
    path so mocked unit tests still exercise stream memory operations.
    """
    if device is None or device.type != "cuda":
        return True
    index = device.index
    cached = _STREAM_MEM_OPS_CACHE.get(index)
    if cached is not None:
        return cached
    supported = True
    try:
        if index is None:
            index = torch.cuda.current_device()
        attrs = cuda_driver.CUdevice_attribute
        mem_ops = attrs.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
        status, value = cuda_driver.cuDeviceGetAttribute(
            mem_ops,
            cuda_driver.CUdevice(index),
        )
        if getattr(status, "value", 1) == 0:
            supported = bool(value)
    except Exception:
        supported = True
    _STREAM_MEM_OPS_CACHE[index] = supported
    if not supported:
        logger.warning_once(
            "CUDA stream memory operations are unavailable on this GPU; "
            "PLE offload will signal with fill_ and a spin wait instead of "
            "cuStreamWriteValue32/cuStreamWaitValue32."
        )
    return supported


def _spin_wait_function():
    """Load the SM70 spin-wait kernel once for graph-capturable fallbacks."""
    global _SPIN_WAIT_FUNCTION
    if _SPIN_WAIT_FUNCTION is not None:
        return _SPIN_WAIT_FUNCTION
    result = cuda_driver.cuModuleLoadData(_PLE_SPIN_WAIT_PTX)
    module = result[1] if isinstance(result, tuple) else result
    _cuda_check(result, "cuModuleLoadData(PLE spin wait)")
    result = cuda_driver.cuModuleGetFunction(module, b"vllm_ple_spin_wait_eq")
    function = result[1] if isinstance(result, tuple) else result
    _cuda_check(result, "cuModuleGetFunction(PLE spin wait)")
    _SPIN_WAIT_FUNCTION = function
    return function


def _launch_spin_wait(
    flag_tensor: torch.Tensor, expected: int, stream: torch.cuda.Stream
) -> None:
    flag = ctypes.c_uint64(flag_tensor.data_ptr())
    value = ctypes.c_uint32(int(expected))
    params = (ctypes.c_void_p * 2)(
        ctypes.cast(ctypes.addressof(flag), ctypes.c_void_p),
        ctypes.cast(ctypes.addressof(value), ctypes.c_void_p),
    )
    _cuda_check(
        cuda_driver.cuLaunchKernel(
            _spin_wait_function(),
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            cuda_driver.CUstream(stream.cuda_stream),
            ctypes.cast(params, ctypes.c_void_p),
            0,
        ),
        "cuLaunchKernel(PLE spin wait)",
    )


def _host_poll_flag(
    flag_tensor: torch.Tensor,
    expected: int,
    stream: torch.cuda.Stream,
    timeout_s: float = 30.0,
) -> None:
    host = torch.empty(1, dtype=torch.int32, pin_memory=bool(flag_tensor.is_cuda))
    deadline = time.monotonic() + timeout_s
    while True:
        host.copy_(flag_tensor, non_blocking=True)
        if flag_tensor.is_cuda:
            stream.synchronize()
        if int(host.view(-1)[0].item()) == expected:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"PLE semaphore timed out waiting for flag=={expected}")


def _write_flag(
    flag_tensor: torch.Tensor, value: int, stream: torch.cuda.Stream, operation: str
) -> None:
    if stream_mem_ops_supported(flag_tensor.device):
        _cuda_check(
            cuda_driver.cuStreamWriteValue32(
                cuda_driver.CUstream(stream.cuda_stream),
                cuda_driver.CUdeviceptr(flag_tensor.data_ptr()),
                int(value),
                0,
            ),
            operation,
        )
        return
    if flag_tensor.is_cuda:
        with torch.cuda.stream(stream):
            flag_tensor.fill_(int(value))
        return
    flag_tensor.fill_(int(value))


def _wait_flag(
    flag_tensor: torch.Tensor, expected: int, stream: torch.cuda.Stream, operation: str
) -> None:
    if stream_mem_ops_supported(flag_tensor.device):
        _cuda_check(
            cuda_driver.cuStreamWaitValue32(
                cuda_driver.CUstream(stream.cuda_stream),
                cuda_driver.CUdeviceptr(flag_tensor.data_ptr()),
                int(expected),
                cuda_driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ.value,
            ),
            operation,
        )
        return
    if not flag_tensor.is_cuda:
        _host_poll_flag(flag_tensor, expected, stream)
        return
    capturing = bool(torch.cuda.is_current_stream_capturing())
    if capturing:
        _launch_spin_wait(flag_tensor, expected, stream)
        return
    try:
        _launch_spin_wait(flag_tensor, expected, stream)
    except Exception:
        _host_poll_flag(flag_tensor, expected, stream)


class CpuGpuSemaphore:
    """Cross-process semaphore backed by a mapped or device int32 flag.

    CUDA transport shares a GPU flag through CUDA IPC. Mapped transport shares
    a registered CPU flag and keeps its CUDA alias in the consumer process.
    CPU release publication and GPU stream-memory waits order result writes;
    the consumer resets only after the model has finished reading the result.
    """

    RESET_VALUE = 0
    DONE_VALUE = 1

    def __init__(self, device: torch.device, host_region=None) -> None:
        self._host_region = host_region
        self._flag_tensor = (
            host_region.cuda_flag
            if host_region is not None
            else torch.zeros(1, dtype=torch.int32, device=device)
        )

    @classmethod
    def from_ipc_tensor(cls, flag_tensor: torch.Tensor) -> "CpuGpuSemaphore":
        """Construct a semaphore from a CUDA tensor received through IPC."""
        semaphore = cls.__new__(cls)
        semaphore._flag_tensor = flag_tensor
        semaphore._host_region = None
        return semaphore

    @property
    def flag_tensor(self) -> torch.Tensor:
        """Return the CUDA tensor used to share the semaphore through IPC."""
        return self._flag_tensor

    @property
    def shared_flag_tensor(self) -> torch.Tensor:
        """Serialize actual CPU storage for a mapped flag, never a CUDA alias."""
        if self._host_region is not None:
            return self._host_region.flag
        return self._flag_tensor

    def reset(self, stream: torch.cuda.Stream | None = None) -> None:
        """Enqueue a reset of the shared flag on ``stream``."""
        if stream is None:
            stream = torch.cuda.current_stream()
        _write_flag(
            self._flag_tensor, self.RESET_VALUE, stream, "CpuGpuSemaphore.reset"
        )

    def signal(self, stream: torch.cuda.Stream | None = None) -> None:
        """Enqueue a completion signal on ``stream``."""
        if stream is None:
            stream = torch.cuda.current_stream()
        _write_flag(
            self._flag_tensor, self.DONE_VALUE, stream, "CpuGpuSemaphore.signal"
        )

    def wait_reset(self, stream: torch.cuda.Stream | None = None) -> None:
        """Enqueue a wait until the shared flag is reset on ``stream``."""
        if stream is None:
            stream = torch.cuda.current_stream()
        _wait_flag(
            self._flag_tensor,
            self.RESET_VALUE,
            stream,
            "CpuGpuSemaphore.wait_reset",
        )


class _EarlyResultRelease:
    """Mapped semaphores armed by one connector for one eager forward."""

    def __init__(self, flags: Iterable[int]) -> None:
        self.flags = set(flags)
        self.released: set[int] = set()


# The custom op only receives tensors. Address lookup keeps each connector's
# release state separate when workers/engines share a process or host thread.
_early_result_releases: dict[int, _EarlyResultRelease] = {}


def begin_early_result_release(
    active: bool, flags: Iterable[int] = ()
) -> _EarlyResultRelease | None:
    """Arm or disarm the mapped early release for the next forward."""
    if not active:
        return None
    state = _EarlyResultRelease(flags)
    if any(flag in _early_result_releases for flag in state.flags):
        raise RuntimeError("PLE result already armed for an unfinished forward")
    for flag in state.flags:
        _early_result_releases[flag] = state
    return state


def finish_early_result_release(state: _EarlyResultRelease | None) -> set[int]:
    """Disarm and return the flag addresses that the forward already reset."""
    if state is None:
        return set()
    released = set(state.released)
    for flag in state.flags:
        if _early_result_releases.get(flag) is state:
            del _early_result_releases[flag]
    state.flags.clear()
    state.released.clear()
    return released


# ---------------------------------------------------------------------------
# Custom op: vllm::ple_offload_wait
# ---------------------------------------------------------------------------
# Wraps cuStreamWaitValue32 as a torch custom op so that
# torch.compile(fullgraph=True) treats the CUDA Driver call as an opaque node.
# The hidden_states argument creates a dynamo data-dependency edge that prevents
# the wait from being reordered before preceding GPU work.
# ---------------------------------------------------------------------------


def _ple_offload_wait_impl(
    sem_flag_tensor: torch.Tensor,
    gpu_output_buffer: torch.Tensor,
    hidden_states: torch.Tensor,
    cpu_output_buffer: torch.Tensor | None = None,
    num_tokens: int = 0,
) -> None:
    """Wait for the CPU result; release a mapped result only when armed."""
    stream = torch.cuda.current_stream()
    _wait_flag(
        sem_flag_tensor,
        CpuGpuSemaphore.DONE_VALUE,
        stream,
        "cuStreamWaitValue32(done)",
    )
    if cpu_output_buffer is not None:
        cuda_stream = cuda_driver.CUstream(stream.cuda_stream)
        if (
            not 0
            <= num_tokens
            <= min(cpu_output_buffer.shape[0], gpu_output_buffer.shape[0])
        ):
            raise ValueError("PLE copy exceeds result buffer capacity")
        row_bytes = gpu_output_buffer.shape[1] * gpu_output_buffer.element_size()
        from vllm import _prefill_custom_ops as prefill_ops

        copy_start, copy_rows = prefill_ops.ple_prefill_slice_range(
            hidden_states, num_tokens
        )
        if copy_rows > 0:
            byte_off = copy_start * row_bytes
            _cuda_check(
                cuda_driver.cuMemcpyHtoDAsync(
                    cuda_driver.CUdeviceptr(gpu_output_buffer.data_ptr() + byte_off),
                    cpu_output_buffer.data_ptr() + byte_off,
                    copy_rows * row_bytes,
                    cuda_stream,
                ),
                "cuMemcpyHtoDAsync(PLE consumer result)",
            )
        release_state = _early_result_releases.get(sem_flag_tensor.data_ptr())
        if release_state is not None and not torch.cuda.is_current_stream_capturing():
            # The consumer copy above is the only read of the mapped result.
            # Releasing it in stream order lets the worker gather the next
            # chunk while this forward still runs.
            _write_flag(
                sem_flag_tensor,
                CpuGpuSemaphore.RESET_VALUE,
                stream,
                "cuStreamWriteValue32(early release)",
            )
            release_state.released.add(sem_flag_tensor.data_ptr())


def _ple_offload_wait_fake(
    sem_flag_tensor: torch.Tensor,
    gpu_output_buffer: torch.Tensor,
    hidden_states: torch.Tensor,
    cpu_output_buffer: torch.Tensor | None = None,
    num_tokens: int = 0,
) -> None:
    """Represent the side-effect-only wait during dynamo tracing."""
    pass


direct_register_custom_op(
    op_name="ple_offload_wait",
    op_func=_ple_offload_wait_impl,
    mutates_args=["gpu_output_buffer"],
    fake_impl=_ple_offload_wait_fake,
)


class PleOffloadLayer(nn.Module, ABC):
    """Base class for embedding-like PLE layers that can run on CPU.

    Subclasses implement :meth:`forward_impl`, which contains the regular
    on-device computation. In a GPU worker with PLE offload enabled, subclass
    constructors are skipped so their large weights are never allocated. The
    CPU process constructs a complete copy and owns those weights instead.
    """

    _is_cpu_offloaded = False
    # Whether the forward gathers this instance's own rows and merges the
    # worker's rows into them. Decided once by the guarded constructor while the
    # engine config is current; the forward runs outside it, where
    # offload_keeps_local_tables() can no longer tell.
    _keeps_local_tables = False
    _gpu_output_buffer: torch.Tensor
    _sem: CpuGpuSemaphore

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Skip subclass initialization in cross-process GPU-worker mode."""
        super().__init_subclass__(**kwargs)
        original_init_obj = cls.__dict__.get("__init__")
        if original_init_obj is None or not callable(original_init_obj):
            return
        original_init = cast(Callable[..., None], original_init_obj)

        @functools.wraps(original_init)
        def guarded_init(
            self: "PleOffloadLayer", *args: object, **kwargs: object
        ) -> None:
            keeps_local_tables = self.offload_keeps_local_tables()
            if (
                ple_offload_enabled()
                and not ple_policy().hybrid
                and not keeps_local_tables
                and not is_offload_process()
            ):
                nn.Module.__init__(self)
                return
            original_init(self, *args, **kwargs)
            self._keeps_local_tables = keeps_local_tables

        cls.__init__ = guarded_init  # type: ignore[method-assign, assignment]

    @classmethod
    def offload_keeps_local_tables(cls) -> bool:
        """Whether GPU workers keep their own table next to the offload worker.

        Under the default contract the GPU-side layer is a placeholder that
        only waits for the worker's result. A tiered layer keeps its resident
        rows and merges the worker's rows into its own gather, so its
        constructor and its weight loading run in the GPU workers as well.
        """
        return False

    @classmethod
    def get_target_device(cls) -> torch.device:
        """Return CPU for the offload process and the active GPU otherwise."""
        keeps_gpu_tables = ple_policy().hybrid or cls.offload_keeps_local_tables()
        if ple_offload_enabled() and not (
            keeps_gpu_tables and not is_offload_process()
        ):
            return torch.device("cpu")
        return torch.device("cuda", torch.accelerator.current_device_index())

    @abstractmethod
    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        """Execute the actual embedding computation on the owning device."""
        raise NotImplementedError

    def get_offload_output_dtype(self, default_dtype: torch.dtype) -> torch.dtype:
        """Return the dtype used by cross-process output buffers."""
        return default_dtype

    def get_offload_output_dim(self, default_dim: int) -> int:
        """Return the transport width, which may differ from decoded width."""
        return default_dim

    def offload_result_layout(self) -> dict[str, Any] | None:
        """Describe an encoded result to the separately spawned CPU owner."""
        return None

    def bind_offload_result_layout(self, layout: dict[str, Any] | None) -> None:
        """Validate the consumers' result geometry against loaded CPU rows."""
        if layout is not None:
            raise ValueError("This PLE layer does not support encoded result layouts")

    def setup_cross_process_offload(
        self,
        gpu_output_buffer: torch.Tensor,
        semaphore: CpuGpuSemaphore,
    ) -> None:
        """Configure the GPU-worker placeholder with its IPC resources."""
        self._is_cpu_offloaded = True
        self._gpu_output_buffer = gpu_output_buffer
        self._sem = semaphore

    def remote_placement(self) -> object | None:
        """Describe the rows the offload worker serves for this GPU layer.

        Sent once with the registration and handed to the worker-side layer
        through :meth:`bind_remote_placements`. ``None`` keeps the default
        contract in which the worker owns the complete table.
        """
        return None

    def bind_remote_placements(self, placements: list[object]) -> None:
        """Receive one :meth:`remote_placement` per tensor-parallel rank."""
        raise NotImplementedError(
            f"{type(self).__name__} does not serve tiered PLE placements"
        )

    def needs_weight_prefault(self) -> bool:
        """Whether this worker serves any table rows after registration."""
        return True

    def wait_offloaded_output(
        self, hidden_states: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Wait for the worker's result and return its first ``num_tokens`` rows."""
        cpu_output = getattr(self, "_cpu_output_buffer", None)
        if cpu_output is None:
            torch.ops.vllm.ple_offload_wait(
                self._sem.flag_tensor, self._gpu_output_buffer, hidden_states
            )
        else:
            torch.ops.vllm.ple_offload_wait(
                self._sem.flag_tensor,
                self._gpu_output_buffer,
                hidden_states,
                cpu_output,
                num_tokens,
            )
        return self._gpu_output_buffer[:num_tokens]

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        """Wait for an offloaded result or delegate to ``forward_impl``."""
        if self._is_cpu_offloaded:
            pinned = getattr(self, "_pinned_decode", False)
            if (ple_policy().hybrid or pinned) and use_sm70_decode_graph_semantics():
                return self.forward_impl(hidden_states, input_ids, *args, **kwargs)
            if pinned:
                return self.wait_offloaded_output(hidden_states, input_ids.shape[0])
            if self._keeps_local_tables:
                # The layer gathers its resident rows itself and merges the
                # worker's rows through wait_offloaded_output.
                return self.forward_impl(hidden_states, input_ids, *args, **kwargs)
            return self.wait_offloaded_output(hidden_states, input_ids.shape[0])
        return self.forward_impl(hidden_states, input_ids, *args, **kwargs)

    def release_offloaded_output(
        self,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Mark the cross-process output buffer reusable on ``stream``."""
        if self._is_cpu_offloaded:
            self._sem.reset(stream)
