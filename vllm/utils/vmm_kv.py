# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA Driver Virtual Memory Management (VMM) extensible buffers for KV cache.

Inspired by upstream vLLM Extensible KV Cache (#56492), tailored for SM70/CUDA:
- Uses direct CUDA Driver VMM APIs (``cuMemAddressReserve``, ``cuMemCreate``,
  ``cuMemMap``, ``cuMemSetAccess``, ``cuMemUnmap``, ``cuMemRelease``,
  ``cuMemAddressFree``) via ``ctypes`` (zero C++ build dependency, 100%
  compatible with ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``).
- Exposes mapped ranges to PyTorch as native CUDA ``torch.int8`` tensors via
  DLPack (``torch.from_dlpack``) so ``tensor.data_ptr()`` is ALWAYS ``base_va``
  and never moves across ``extend()`` calls — zero CUDA graph recapture!
- Supports atomic per-buffer and multi-buffer rollback on OOM.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import threading
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# CUDA Driver API constants (cuda.h)
_CUDA_SUCCESS = 0
_CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

# DLPack v0.8 constants (dlpack.h)
_KDL_CUDA = 2
_KDL_INT = 0


class _CUmemLocation(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location", _CUmemLocation),
        ("flags", ctypes.c_int),
    ]


class _DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int),
        ("device_id", ctypes.c_int32),
    ]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FUNC = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))

_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FUNC),
]

_PY_CAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PY_CAPSULE_NEW.restype = ctypes.py_object
_PY_CAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

# Pin live DLManagedTensor structs + their owner VmmExtensibleBuffer until
# PyTorch releases the corresponding Storage.
_LIVE_LOCK = threading.Lock()
_LIVE_DLTENSORS: dict[int, tuple[Any, ...]] = {}


def _dl_deleter_cb(ptr: Any) -> None:
    if not ptr:
        return
    addr = ctypes.addressof(ptr.contents)
    if _LIVE_DLTENSORS is not None:
        with _LIVE_LOCK:
            _LIVE_DLTENSORS.pop(addr, None)


_DL_DELETER = _DELETER_FUNC(_dl_deleter_cb)


def align_up(size: int, alignment: int) -> int:
    if alignment <= 1:
        return size
    return ((size + alignment - 1) // alignment) * alignment


class _VmmCudaDriver:
    """Thin ctypes binding to CUDA Driver VMM entry points."""

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        self._load_error: str | None = None
        self._granularity_cache: dict[int, int] = {}
        self._supported_cache: dict[int, bool] = {}

    def _ensure_loaded(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        try:
            lib = ctypes.CDLL("libcuda.so.1")
            # Bind signatures explicitly for 64-bit pointer/handle safety.
            lib.cuDeviceGetAttribute.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.cuDeviceGetAttribute.restype = ctypes.c_int

            lib.cuMemGetAllocationGranularity.argtypes = [
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(_CUmemAllocationProp),
                ctypes.c_int,
            ]
            lib.cuMemGetAllocationGranularity.restype = ctypes.c_int

            lib.cuMemAddressReserve.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            lib.cuMemAddressReserve.restype = ctypes.c_int

            lib.cuMemAddressFree.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
            lib.cuMemAddressFree.restype = ctypes.c_int

            lib.cuMemCreate.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.POINTER(_CUmemAllocationProp),
                ctypes.c_uint64,
            ]
            lib.cuMemCreate.restype = ctypes.c_int

            lib.cuMemRelease.argtypes = [ctypes.c_uint64]
            lib.cuMemRelease.restype = ctypes.c_int

            lib.cuMemMap.argtypes = [
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            lib.cuMemMap.restype = ctypes.c_int

            lib.cuMemUnmap.argtypes = [ctypes.c_uint64, ctypes.c_size_t]
            lib.cuMemUnmap.restype = ctypes.c_int

            lib.cuMemSetAccess.argtypes = [
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.POINTER(_CUmemAccessDesc),
                ctypes.c_size_t,
            ]
            lib.cuMemSetAccess.restype = ctypes.c_int

            self._lib = lib
            return lib
        except Exception as exc:
            self._load_error = f"CUDA Driver VMM unavailable: {exc}"
            raise RuntimeError(self._load_error) from exc

    @staticmethod
    def _check(err: int, op: str) -> None:
        if err != _CUDA_SUCCESS:
            raise RuntimeError(f"CUDA Driver {op} failed with CUresult={err}")

    def is_available(self, device_id: int) -> bool:
        if device_id in self._supported_cache:
            return self._supported_cache[device_id]
        try:
            # Ensure CUDA runtime/context is initialized on this device first.
            if not torch.cuda.is_available():
                self._supported_cache[device_id] = False
                return False
            torch.cuda.init()
            lib = self._ensure_loaded()
            supported = ctypes.c_int(0)
            err = lib.cuDeviceGetAttribute(
                ctypes.byref(supported),
                _CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                int(device_id),
            )
            ok = err == _CUDA_SUCCESS and supported.value == 1
            if ok:
                # Verify granularity query succeeds too.
                ok = self.get_granularity(device_id) > 0
            self._supported_cache[device_id] = ok
            return ok
        except Exception:
            self._supported_cache[device_id] = False
            return False

    def _make_prop(self, device_id: int) -> _CUmemAllocationProp:
        prop = _CUmemAllocationProp()
        prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = 0
        prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = int(device_id)
        return prop

    def get_granularity(self, device_id: int) -> int:
        if device_id in self._granularity_cache:
            return self._granularity_cache[device_id]
        lib = self._ensure_loaded()
        prop = self._make_prop(device_id)
        gran = ctypes.c_size_t(0)
        err = lib.cuMemGetAllocationGranularity(
            ctypes.byref(gran), ctypes.byref(prop), _CU_MEM_ALLOC_GRANULARITY_MINIMUM
        )
        self._check(err, "cuMemGetAllocationGranularity")
        self._granularity_cache[device_id] = int(gran.value)
        return int(gran.value)

    def reserve(self, size: int, alignment: int) -> int:
        lib = self._ensure_loaded()
        ptr = ctypes.c_uint64(0)
        err = lib.cuMemAddressReserve(ctypes.byref(ptr), size, alignment, 0, 0)
        self._check(err, "cuMemAddressReserve")
        return int(ptr.value)

    def free_address(self, ptr: int, size: int) -> None:
        lib = self._ensure_loaded()
        err = lib.cuMemAddressFree(ptr, size)
        self._check(err, "cuMemAddressFree")

    def create_physical(self, device_id: int, size: int) -> int:
        lib = self._ensure_loaded()
        prop = self._make_prop(device_id)
        handle = ctypes.c_uint64(0)
        err = lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0)
        self._check(err, "cuMemCreate")
        return int(handle.value)

    def release_physical(self, handle: int) -> None:
        lib = self._ensure_loaded()
        err = lib.cuMemRelease(handle)
        self._check(err, "cuMemRelease")

    def map(self, ptr: int, size: int, handle: int) -> None:
        lib = self._ensure_loaded()
        err = lib.cuMemMap(ptr, size, 0, handle, 0)
        self._check(err, "cuMemMap")

    def unmap(self, ptr: int, size: int) -> None:
        lib = self._ensure_loaded()
        err = lib.cuMemUnmap(ptr, size)
        self._check(err, "cuMemUnmap")

    def set_access(self, device_id: int, ptr: int, size: int) -> None:
        lib = self._ensure_loaded()
        desc = _CUmemAccessDesc()
        desc.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = int(device_id)
        desc.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        err = lib.cuMemSetAccess(ptr, size, ctypes.byref(desc), 1)
        self._check(err, "cuMemSetAccess")


_DRIVER = _VmmCudaDriver()


def is_vmm_available(device: torch.device | int) -> bool:
    device_id = device.index if isinstance(device, torch.device) else int(device)
    if device_id is None:
        device_id = torch.accelerator.current_device_index()
    return _DRIVER.is_available(device_id)


def get_vmm_granularity(device: torch.device | int) -> int:
    device_id = device.index if isinstance(device, torch.device) else int(device)
    if device_id is None:
        device_id = torch.accelerator.current_device_index()
    return _DRIVER.get_granularity(device_id)


class _DLPackAdapter:
    """Minimal __dlpack__ / __dlpack_device__ carrier for torch.from_dlpack."""

    def __init__(self, capsule: Any, device_id: int) -> None:
        self._capsule = capsule
        self._device_id = device_id

    def __dlpack__(self, stream: Any = None) -> Any:
        return self._capsule

    def __dlpack_device__(self) -> tuple[int, int]:
        return (_KDL_CUDA, self._device_id)


class VmmExtensibleBuffer:
    """Single virtual address range backed incrementally by CUDA VMM pages.

    Invariant: ``base_va`` NEVER changes across ``extend()`` calls, so every
    ``torch.Tensor`` returned by ``as_tensor()`` or ``extend()`` has the exact
    same ``data_ptr() == base_va``. Any CUDA graph captured over the initial
    blocks remains valid for all newly mapped blocks without recapture.
    """

    def __init__(
        self,
        device: torch.device,
        initial_bytes: int,
        reserve_bytes: int,
    ) -> None:
        assert device.type == "cuda", "VmmExtensibleBuffer requires a CUDA device"
        self.device = device
        self.device_id = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        self.granularity = _DRIVER.get_granularity(self.device_id)
        if initial_bytes <= 0:
            raise ValueError(f"initial_bytes must be > 0, got {initial_bytes}")
        self.reserve_bytes = align_up(
            max(reserve_bytes, initial_bytes), self.granularity
        )
        self.base_va: int = _DRIVER.reserve(self.reserve_bytes, self.granularity)
        self.mapped_bytes: int = 0
        self.logical_bytes: int = 0
        # List of (va_offset, chunk_bytes, handle) in mapping order.
        self._chunks: list[tuple[int, int, int]] = []
        self._closed = False

        try:
            self._map_up_to(initial_bytes)
            self.logical_bytes = initial_bytes
            tensor = self.as_tensor()
            tensor.zero_()
        except Exception:
            self.close()
            raise

    def _map_up_to(self, target_logical_bytes: int) -> int:
        target_mapped = align_up(target_logical_bytes, self.granularity)
        if target_mapped > self.reserve_bytes:
            raise RuntimeError(
                f"VMM extend ({target_mapped} bytes) exceeds reserved VA "
                f"({self.reserve_bytes} bytes)."
            )
        if target_mapped <= self.mapped_bytes:
            return 0
        delta = target_mapped - self.mapped_bytes
        va_offset = self.mapped_bytes
        handle = _DRIVER.create_physical(self.device_id, delta)
        mapped = False
        try:
            _DRIVER.map(self.base_va + va_offset, delta, handle)
            mapped = True
            _DRIVER.set_access(self.device_id, self.base_va + va_offset, delta)
        except Exception:
            if mapped:
                with contextlib.suppress(Exception):
                    _DRIVER.unmap(self.base_va + va_offset, delta)
            with contextlib.suppress(Exception):
                _DRIVER.release_physical(handle)
            raise
        self._chunks.append((va_offset, delta, handle))
        self.mapped_bytes = target_mapped
        return delta

    def extra_physical_bytes_for(self, new_logical_bytes: int) -> int:
        target_mapped = align_up(new_logical_bytes, self.granularity)
        return max(0, target_mapped - self.mapped_bytes)

    def can_fit(self, new_logical_bytes: int) -> bool:
        return align_up(new_logical_bytes, self.granularity) <= self.reserve_bytes

    def as_tensor(self, logical_bytes: int | None = None) -> torch.Tensor:
        """Create a 1D ``torch.int8`` CUDA tensor view over ``[0, nbytes)``."""
        if self._closed:
            raise RuntimeError("VmmExtensibleBuffer is closed")
        nbytes = self.logical_bytes if logical_bytes is None else logical_bytes
        if nbytes < 0 or nbytes > self.mapped_bytes:
            raise ValueError(
                f"Requested view {nbytes} bytes exceeds mapped "
                f"{self.mapped_bytes} bytes"
            )
        shape_arr = (ctypes.c_int64 * 1)(nbytes)
        stride_arr = (ctypes.c_int64 * 1)(1)
        managed = _DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self.base_va)
        managed.dl_tensor.device = _DLDevice(_KDL_CUDA, self.device_id)
        managed.dl_tensor.ndim = 1
        managed.dl_tensor.dtype = _DLDataType(_KDL_INT, 8, 1)
        managed.dl_tensor.shape = shape_arr
        managed.dl_tensor.strides = stride_arr
        managed.dl_tensor.byte_offset = 0
        managed.manager_ctx = None
        managed.deleter = _DL_DELETER

        addr = ctypes.addressof(managed)
        with _LIVE_LOCK:
            _LIVE_DLTENSORS[addr] = (managed, shape_arr, stride_arr, self)

        capsule = _PY_CAPSULE_NEW(ctypes.c_void_p(addr), b"dltensor", None)
        try:
            return torch.from_dlpack(_DLPackAdapter(capsule, self.device_id))
        except Exception:
            with _LIVE_LOCK:
                _LIVE_DLTENSORS.pop(addr, None)
            raise

    def snapshot(self) -> tuple[int, int, int]:
        """Return ``(logical_bytes, mapped_bytes, num_chunks)`` for rollback."""
        return (self.logical_bytes, self.mapped_bytes, len(self._chunks))

    def extend(self, new_logical_bytes: int) -> torch.Tensor:
        """Grow the mapped region in place (same ``base_va``) and zero the tail."""
        if self._closed:
            raise RuntimeError("Cannot extend closed VmmExtensibleBuffer")
        if new_logical_bytes < self.logical_bytes:
            raise ValueError(
                f"Cannot shrink VmmExtensibleBuffer from {self.logical_bytes} "
                f"to {new_logical_bytes}"
            )
        old_logical = self.logical_bytes
        self._map_up_to(new_logical_bytes)
        self.logical_bytes = new_logical_bytes
        tensor = self.as_tensor()
        if new_logical_bytes > old_logical:
            tensor[old_logical:new_logical_bytes].zero_()
        return tensor

    def rollback_to(self, snap: tuple[int, int, int]) -> None:
        """Unmap and release any chunks added after ``snap``."""
        old_logical, old_mapped, old_num_chunks = snap
        if self._closed:
            return
        if len(self._chunks) > old_num_chunks:
            # Synchronize before unmapping so any queued async .zero_() kernel
            # on the newly mapped tail finishes cleanly without faulting.
            torch.accelerator.synchronize(self.device)
        while len(self._chunks) > old_num_chunks:
            va_offset, chunk_bytes, handle = self._chunks.pop()
            try:
                _DRIVER.unmap(self.base_va + va_offset, chunk_bytes)
            finally:
                _DRIVER.release_physical(handle)
        self.mapped_bytes = old_mapped
        self.logical_bytes = old_logical

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._chunks:
            with contextlib.suppress(Exception):
                torch.accelerator.synchronize(self.device)
        while self._chunks:
            va_offset, chunk_bytes, handle = self._chunks.pop()
            with contextlib.suppress(Exception):
                _DRIVER.unmap(self.base_va + va_offset, chunk_bytes)
            with contextlib.suppress(Exception):
                _DRIVER.release_physical(handle)
        if self.base_va:
            with contextlib.suppress(Exception):
                _DRIVER.free_address(self.base_va, self.reserve_bytes)
            self.base_va = 0
        self.mapped_bytes = 0
        self.logical_bytes = 0

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
