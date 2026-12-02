# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Volta (sm_70) 80-SM multi-page batched GKV1-128L lossless KV offload codec.

Integrates GPU-resident pivot-delta + 128-lane 12-bit static rANS compression
and GF(2) IEEE 802.3 CRC32 verification directly into vLLM's V1 CPU/GPU KV
offloading path (`vllm.v1.kv_offload.cpu`).

Opt-in activation (disabled by default for 100% backward compatibility):
  1. Specify ``spec_name="Sm70Gkv1CPUOffloadingSpec"`` in
     ``kv_connector_extra_config``, OR
  2. Set ``VLLM_SM70_KV_OFFLOAD_GKV1=1`` (or
     ``kv_connector_extra_config={"sm70_gkv1_compress": True}``) with the
     standard ``CPUOffloadingSpec``.

Empirical sm_70 batch gate:
  Batches with fewer than ``MIN_GPU_BATCH_PAGES`` (default ``128``, overridable
  via ``VLLM_SM70_KV_OFFLOAD_GKV1_MIN_PAGES``) automatically bypass compression
  and transfer raw uncompressed pinned blocks via ``ops.swap_blocks_batch`` so
  small transfers incur zero codec overhead.
"""

from __future__ import annotations

import ctypes
import os
import struct
import zlib
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.gpu_worker import (
    CpuGpuOffloadingHandlers,
    compute_sub_block_ptrs,
    partition_kv_caches,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.worker.worker import (
    OffloadingHandler,
    TransferResult,
    TransferSpec,
)

logger = init_logger(__name__)

# ABI version exported by csrc/sm70_gkv1_kv_codec.cu
GKV1_ABI_VERSION = 20261205

# rANS static frequency-table constants (must match csrc/sm70_gkv1_kv_codec.cu)
RANS_SCALE_BITS = 12
RANS_SCALE = 1 << RANS_SCALE_BITS  # 4096
RANS_L = 1 << 16  # 65536
DEFAULT_NUM_PIVOTS = 64
DEFAULT_NUM_LANES = 128

# Empirical sm_70 crossover where 80-SM batched GKV1-128L consistently beats
# raw PCIe Gen3 x16 DMA (plus delivers ~2.0-2.5x host RAM compression).
MIN_GPU_BATCH_PAGES = 128
DEFAULT_MAX_BATCH_PAGES = 256
DEFAULT_MAX_WORKSPACE_MB = 192

_PINNED_BUCKET_BYTES = 256 * 1024  # 256 KiB host pinned slab bucket granularity
_MAX_POOLED_SLABS_PER_BUCKET = 8


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid integer for %s=%r; using default %d", name, raw, default
        )
        return default
    return max(minimum, val)


def is_sm70_gkv1_env_enabled(extra_config: dict[str, Any] | None = None) -> bool:
    if _parse_bool_env("VLLM_SM70_KV_OFFLOAD_GKV1", False):
        return True
    if extra_config and bool(extra_config.get("sm70_gkv1_compress", False)):
        return True
    return False


def is_sm70_device(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return (major, minor) == (7, 0)


# ---------------------------------------------------------------------------
# Canonical pure-Python GKV1 reference codec (100% wire-compatible with CUDA)
# ---------------------------------------------------------------------------


def ieee_crc32(data: bytes | bytearray | memoryview) -> int:
    """IEEE 802.3 CRC32 (matches GF(2) parallel GPU CRC32 bit-for-bit)."""
    return zlib.crc32(data) & 0xFFFFFFFF


def pivot_delta_encode_u16(
    raw_u16: np.ndarray,
    num_pivots: int = DEFAULT_NUM_PIVOTS,
) -> tuple[np.ndarray, bytes]:
    """Modular uint16 pivot-delta + hi/lo byte-plane split."""
    arr = np.ascontiguousarray(raw_u16, dtype=np.uint16).ravel()
    n = int(arr.size)
    if n == 0:
        return np.zeros(num_pivots, dtype=np.uint16), b""
    p = max(1, min(int(num_pivots), 64))
    pivots = np.zeros(p, dtype=np.uint16)
    copy_n = min(n, p)
    pivots[:copy_n] = arr[:copy_n]
    idx = np.arange(n, dtype=np.int64) % p
    diff = (arr.astype(np.int32) - pivots[idx].astype(np.int32)) & 0xFFFF
    hi = ((diff >> 8) & 0xFF).astype(np.uint8)
    lo = (diff & 0xFF).astype(np.uint8)
    return pivots, hi.tobytes() + lo.tobytes()


def pivot_delta_decode_u16(
    pivots: np.ndarray,
    planes: bytes | bytearray | memoryview,
) -> np.ndarray:
    """Exact inverse of ``pivot_delta_encode_u16``."""
    raw = np.frombuffer(planes, dtype=np.uint8)
    if raw.size % 2 != 0:
        raise ValueError(f"GKV1 planes length must be even, got {raw.size}")
    n = raw.size // 2
    if n == 0:
        return np.empty(0, dtype=np.uint16)
    piv = np.ascontiguousarray(pivots, dtype=np.uint16).ravel()
    p = int(piv.size)
    if p < 1 or p > 64:
        raise ValueError(f"Invalid pivot count: {p}")
    hi = raw[:n].astype(np.uint16)
    lo = raw[n:].astype(np.uint16)
    diff = ((hi << 8) | lo).astype(np.int32)
    idx = np.arange(n, dtype=np.int64) % p
    out = (diff + piv[idx].astype(np.int32)) & 0xFFFF
    return out.astype(np.uint16)


def _normalize_rans_freqs(data: np.ndarray) -> np.ndarray:
    """Normalize 256-bin histogram to exact 12-bit sum == 4096."""
    n = int(data.size)
    freqs = np.zeros(256, dtype=np.uint16)
    if n == 0:
        freqs[0] = RANS_SCALE
        return freqs
    hist = np.bincount(data, minlength=256).astype(np.int64)
    present = hist > 0
    scaled = (hist * RANS_SCALE) // n
    freqs[present] = np.maximum(1, scaled[present]).astype(np.uint16)
    assigned = int(freqs.sum())
    max_sym = int(np.argmax(hist))
    if assigned < RANS_SCALE:
        freqs[max_sym] = np.uint16(int(freqs[max_sym]) + (RANS_SCALE - assigned))
    elif assigned > RANS_SCALE:
        excess = assigned - RANS_SCALE
        if int(freqs[max_sym]) > excess:
            freqs[max_sym] = np.uint16(int(freqs[max_sym]) - excess)
            excess = 0
        for s in range(256):
            if excess <= 0:
                break
            if int(freqs[s]) > 1:
                take = min(int(freqs[s]) - 1, excess)
                freqs[s] = np.uint16(int(freqs[s]) - take)
                excess -= take
    return freqs


def rans_interleaved_encode(
    planes: bytes | bytearray | memoryview,
    num_lanes: int = DEFAULT_NUM_LANES,
) -> bytes:
    """Canonical GKV1 interleaved 12-bit static rANS encoder (pure Python)."""
    if num_lanes < 1 or num_lanes > 128:
        raise ValueError(f"num_lanes must be in [1, 128], got {num_lanes}")
    data = np.frombuffer(planes, dtype=np.uint8)
    n = int(data.size)
    freqs = _normalize_rans_freqs(data)
    starts = np.zeros(256, dtype=np.uint16)
    cur = 0
    for s in range(256):
        starts[s] = cur
        cur += int(freqs[s])

    freq_list = [int(v) for v in freqs]
    start_list = [int(v) for v in starts]
    lane_states: list[int] = []
    lane_words: list[list[int]] = []

    for lane in range(num_lanes):
        slice_syms = data[lane::num_lanes]
        x = RANS_L
        words: list[int] = []
        for sym in slice_syms[::-1]:
            si = int(sym)
            f = freq_list[si]
            st = start_list[si]
            while (x >> 20) >= f:
                words.append(x & 0xFFFF)
                x >>= 16
            q, r = divmod(x, f)
            x = (q << RANS_SCALE_BITS) + r + st
        lane_states.append(x)
        lane_words.append(words)

    out = bytearray()
    out += struct.pack("<IH", n, num_lanes)
    out += freqs.astype("<u2").tobytes()
    out += struct.pack(f"<{num_lanes}I", *lane_states)
    out += struct.pack(f"<{num_lanes}I", *(len(w) for w in lane_words))
    for w in lane_words:
        if w:
            out += np.asarray(w, dtype="<u2").tobytes()
    return bytes(out)


def rans_interleaved_decode(pkt: bytes | bytearray | memoryview) -> bytes:
    """Canonical GKV1 interleaved 12-bit static rANS decoder (pure Python)."""
    mv = memoryview(pkt)
    if len(mv) < 6:
        raise ValueError("Truncated GKV1 packet header")
    raw_len, num_lanes = struct.unpack_from("<IH", mv, 0)
    header_bytes = 6 + 512 + 8 * num_lanes
    if num_lanes < 1 or num_lanes > 128 or len(mv) < header_bytes:
        raise ValueError(
            f"Invalid GKV1 packet header (len={len(mv)}, lanes={num_lanes})"
        )
    freqs = np.frombuffer(mv[6:518], dtype="<u2")
    if int(freqs.sum()) != RANS_SCALE:
        raise ValueError(f"Invalid GKV1 frequency sum: {int(freqs.sum())}")

    starts = np.zeros(256, dtype=np.uint16)
    slot2sym = np.empty(RANS_SCALE, dtype=np.uint8)
    cur = 0
    for s in range(256):
        f = int(freqs[s])
        starts[s] = cur
        if f > 0:
            slot2sym[cur : cur + f] = s
            cur += f

    lane_states = struct.unpack_from(f"<{num_lanes}I", mv, 518)
    lane_wcounts = struct.unpack_from(f"<{num_lanes}I", mv, 518 + 4 * num_lanes)
    total_words = sum(lane_wcounts)
    if header_bytes + 2 * total_words > len(mv):
        raise ValueError("Truncated GKV1 rANS word payload")

    all_words = np.frombuffer(
        mv[header_bytes : header_bytes + 2 * total_words], dtype="<u2"
    )
    freq_list = [int(v) for v in freqs]
    start_list = [int(v) for v in starts]
    slot_list = slot2sym.tolist()

    out = bytearray(raw_len)
    woff = 0
    for lane in range(num_lanes):
        wcnt = lane_wcounts[lane]
        words = all_words[woff : woff + wcnt]
        woff += wcnt
        slice_len = (
            (raw_len - lane + num_lanes - 1) // num_lanes if lane < raw_len else 0
        )
        x = lane_states[lane]
        wpos = wcnt - 1
        pos = lane
        for _ in range(slice_len):
            slot = x & (RANS_SCALE - 1)
            sym = slot_list[slot]
            out[pos] = sym
            pos += num_lanes
            x = freq_list[sym] * (x >> RANS_SCALE_BITS) + (slot - start_list[sym])
            while x < RANS_L and wpos >= 0:
                x = (x << 16) | int(words[wpos])
                wpos -= 1
    return bytes(out)


# ---------------------------------------------------------------------------
# Native ctypes binding to csrc/sm70_gkv1_kv_codec.cu
# ---------------------------------------------------------------------------


class Sm70Gkv1NativeCodec:
    """Thin ctypes wrapper over ``vllm_sm70_gkv1_*`` symbols."""

    def __init__(self, lib: ctypes.CDLL, source_path: str):
        self._lib = lib
        self.source_path = source_path

        self._lib.vllm_sm70_gkv1_get_abi_version.argtypes = []
        self._lib.vllm_sm70_gkv1_get_abi_version.restype = ctypes.c_int32
        abi = int(self._lib.vllm_sm70_gkv1_get_abi_version())
        if abi != GKV1_ABI_VERSION:
            raise RuntimeError(
                f"sm70 GKV1 ABI mismatch: got {abi}, expected {GKV1_ABI_VERSION}"
            )

        self._lib.vllm_sm70_gkv1_batch_ws_create_ex.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.vllm_sm70_gkv1_batch_ws_create_ex.restype = ctypes.c_int32

        self._lib.vllm_sm70_gkv1_batch_ws_destroy.argtypes = [ctypes.c_void_p]
        self._lib.vllm_sm70_gkv1_batch_ws_destroy.restype = ctypes.c_int32

        self._lib.vllm_sm70_gkv1_batch_encode_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint64,
        ]
        self._lib.vllm_sm70_gkv1_batch_encode_ptrs.restype = ctypes.c_int32

        self._lib.vllm_sm70_gkv1_batch_decode_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint64,
        ]
        self._lib.vllm_sm70_gkv1_batch_decode_ptrs.restype = ctypes.c_int32

    def create_workspace(
        self,
        max_pages: int,
        max_raw_bytes_per_page: int,
        num_lanes: int = DEFAULT_NUM_LANES,
        decode_only: bool = False,
    ) -> ctypes.c_void_p:
        ws = ctypes.c_void_p()
        rc = int(
            self._lib.vllm_sm70_gkv1_batch_ws_create_ex(
                int(max_pages),
                int(max_raw_bytes_per_page),
                int(num_lanes),
                1 if decode_only else 0,
                ctypes.byref(ws),
            )
        )
        if rc != 0 or not ws.value:
            raise RuntimeError(
                f"vllm_sm70_gkv1_batch_ws_create_ex failed (rc={rc}, "
                f"max_pages={max_pages}, page_bytes={max_raw_bytes_per_page}, "
                f"decode_only={decode_only})"
            )
        return ws

    def destroy_workspace(self, ws: ctypes.c_void_p | None) -> None:
        if ws is not None and ws.value:
            self._lib.vllm_sm70_gkv1_batch_ws_destroy(ws)

    def batch_encode_ptrs(
        self,
        ws: ctypes.c_void_p,
        d_gpu_page_ptrs: torch.Tensor,
        num_pages: int,
        page_bytes: int,
        num_pivots: int,
        d_pivots_out: torch.Tensor,
        d_packed_out: torch.Tensor,
        packed_capacity: int,
        d_pkt_offs_out: torch.Tensor,
        d_pkt_lens_out: torch.Tensor,
        d_crcs_out: torch.Tensor,
        stream_handle: int,
    ) -> int:
        total_b = ctypes.c_int32(0)
        rc = int(
            self._lib.vllm_sm70_gkv1_batch_encode_ptrs(
                ws,
                ctypes.c_void_p(d_gpu_page_ptrs.data_ptr()),
                int(num_pages),
                int(page_bytes),
                int(num_pivots),
                ctypes.c_void_p(d_pivots_out.data_ptr()),
                ctypes.c_void_p(d_packed_out.data_ptr()),
                int(packed_capacity),
                ctypes.c_void_p(d_pkt_offs_out.data_ptr()),
                ctypes.c_void_p(d_pkt_lens_out.data_ptr()),
                ctypes.c_void_p(d_crcs_out.data_ptr()),
                ctypes.byref(total_b),
                int(stream_handle),
            )
        )
        if rc != 0:
            raise RuntimeError(f"vllm_sm70_gkv1_batch_encode_ptrs failed (rc={rc})")
        return int(total_b.value)

    def batch_decode_ptrs(
        self,
        ws: ctypes.c_void_p,
        d_packed_in: torch.Tensor,
        d_pkt_offs_in: torch.Tensor,
        d_pkt_lens_in: torch.Tensor,
        d_pivots_in: torch.Tensor,
        d_expected_crcs_in: torch.Tensor,
        d_gpu_page_ptrs: torch.Tensor,
        num_pages: int,
        page_bytes: int,
        num_pivots: int,
        d_crc_errors_out: torch.Tensor,
        stream_handle: int,
        sync_read_errors: bool = False,
    ) -> int:
        errs = ctypes.c_int32(0)
        errs_ptr = ctypes.byref(errs) if sync_read_errors else None
        rc = int(
            self._lib.vllm_sm70_gkv1_batch_decode_ptrs(
                ws,
                ctypes.c_void_p(d_packed_in.data_ptr()),
                ctypes.c_void_p(d_pkt_offs_in.data_ptr()),
                ctypes.c_void_p(d_pkt_lens_in.data_ptr()),
                ctypes.c_void_p(d_pivots_in.data_ptr()),
                ctypes.c_void_p(d_expected_crcs_in.data_ptr()),
                ctypes.c_void_p(d_gpu_page_ptrs.data_ptr()),
                int(num_pages),
                int(page_bytes),
                int(num_pivots),
                ctypes.c_void_p(d_crc_errors_out.data_ptr()),
                errs_ptr,
                int(stream_handle),
            )
        )
        if rc != 0:
            raise RuntimeError(f"vllm_sm70_gkv1_batch_decode_ptrs failed (rc={rc})")
        return int(errs.value) if sync_read_errors else 0


_NATIVE_CODEC_CACHE: dict[str, Sm70Gkv1NativeCodec | None] = {}


def load_sm70_gkv1_native_codec() -> Sm70Gkv1NativeCodec | None:
    """Locate and bind the compiled sm_70 GKV1 codec symbols.

    Search order:
      1. Explicit shared library via ``VLLM_SM70_KV_OFFLOAD_GKV1_LIB``.
      2. Compiled ``vllm._C`` extension module (when built with CUDA arch 7.0).
    Returns ``None`` cleanly when native symbols are unavailable.
    """
    override_path = os.environ.get("VLLM_SM70_KV_OFFLOAD_GKV1_LIB", "").strip()
    cache_key = override_path or "__vllm_C__"
    if cache_key in _NATIVE_CODEC_CACHE:
        return _NATIVE_CODEC_CACHE[cache_key]

    candidates: list[str] = []
    if override_path:
        candidates.append(override_path)
    else:
        try:
            import vllm._C as vllm_c_ext

            ext_file = getattr(vllm_c_ext, "__file__", None)
            if ext_file:
                candidates.append(ext_file)
        except Exception:
            pass

    for path in candidates:
        if not path or not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            if not hasattr(lib, "vllm_sm70_gkv1_get_abi_version"):
                continue
            codec = Sm70Gkv1NativeCodec(lib, path)
            _NATIVE_CODEC_CACHE[cache_key] = codec
            return codec
        except Exception as exc:
            logger.warning(
                "Failed to load sm70 GKV1 native codec from %s: %s", path, exc
            )

    _NATIVE_CODEC_CACHE[cache_key] = None
    return None


# ---------------------------------------------------------------------------
# Contiguous metadata view helper (1 single DMA for offs+lens+crcs+pivots)
# ---------------------------------------------------------------------------


def _meta_buffer_bytes(num_pages: int, num_pivots: int) -> int:
    # offs(4B) + lens(4B) + crcs(4B) + pivots(2B * num_pivots), 4B-aligned
    piv_bytes = ((2 * num_pages * num_pivots + 3) // 4) * 4
    return 12 * num_pages + piv_bytes


def _slice_meta_views(
    meta_u8: torch.Tensor,
    num_pages: int,
    num_pivots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(offs_i32, lens_i32, crcs_i32, pivots_i16)`` views into ``meta_u8``."""
    b0 = 4 * num_pages
    b1 = 8 * num_pages
    b2 = 12 * num_pages
    b3 = b2 + 2 * num_pages * num_pivots
    offs = meta_u8[0:b0].view(torch.int32)
    lens = meta_u8[b0:b1].view(torch.int32)
    crcs = meta_u8[b1:b2].view(torch.int32)
    pivots = meta_u8[b2:b3].view(torch.int16).view(num_pages, num_pivots)
    return offs, lens, crcs, pivots


# ---------------------------------------------------------------------------
# Compressed + raw host block store with pinned slab pooling
# ---------------------------------------------------------------------------


@dataclass
class CompressedSlab:
    slab_id: int
    backing_packed: torch.Tensor  # 1D pinned uint8 backing buffer
    packed: torch.Tensor  # slice backing_packed[:total_packed_bytes]
    backing_meta: torch.Tensor  # 1D pinned uint8 backing buffer for metadata
    meta: torch.Tensor  # slice backing_meta[:meta_bytes]
    offs: torch.Tensor  # int32 (num_pages,) view into meta
    lens: torch.Tensor  # int32 (num_pages,) view into meta
    crcs: torch.Tensor  # int32 (num_pages,) view into meta
    pivots: torch.Tensor  # int16 (num_pages, num_pivots) view into meta
    packed_np: np.ndarray
    offs_np: np.ndarray
    lens_np: np.ndarray
    crcs_np: np.ndarray
    pivots_np: np.ndarray
    num_pages: int
    page_bytes: int
    num_pivots: int
    live_count: int
    ready_event: torch.Event | None = None


@dataclass
class RawSlab:
    slab_id: int
    backing_raw: torch.Tensor  # 1D pinned int8 backing buffer
    data: torch.Tensor  # 2D int8 view (num_pages, page_bytes)
    page_bytes: int
    live_count: int
    ready_event: torch.Event | None = None


@dataclass
class _SlotEntry:
    compressed: bool
    slab: CompressedSlab | RawSlab
    index_in_slab: int
    page_bytes: int
    stored_bytes: int


class Sm70Gkv1CpuBlockStore:
    """Host-side compressed + raw KV page store shared by GPU->CPU and CPU->GPU.

    Keys are ``(tensor_idx, cpu_sub_block_idx)`` where
    ``cpu_sub_block_idx = cpu_block_id * block_size_factor + sub_idx``, matching
    the exact sub-block addressing of ``SingleDirectionOffloadingHandler``.
    """

    def __init__(self, pin_memory: bool | None = None):
        self.pin_memory = (
            is_pin_memory_available() if pin_memory is None else bool(pin_memory)
        )
        self._next_slab_id = 1
        self._slots: dict[tuple[int, int], _SlotEntry] = {}
        self._pinned_u8_pool: dict[int, list[torch.Tensor]] = defaultdict(list)

        # Honest live and cumulative accounting
        self.live_raw_bytes: int = 0
        self.live_stored_bytes: int = 0
        self.live_compressed_pages: int = 0
        self.live_raw_pages: int = 0
        self.compressed_transfers: int = 0
        self.bypass_transfers: int = 0
        self.contiguous_fastpath_restores: int = 0
        self.scattered_restores: int = 0

    @property
    def compression_ratio(self) -> float:
        if self.live_stored_bytes <= 0:
            return 1.0
        return float(self.live_raw_bytes) / float(self.live_stored_bytes)

    def alloc_pinned_u8(self, nbytes: int) -> torch.Tensor:
        if nbytes <= 0:
            return torch.empty(0, dtype=torch.uint8, pin_memory=self.pin_memory)
        bucket = (
            (nbytes + _PINNED_BUCKET_BYTES - 1) // _PINNED_BUCKET_BYTES
        ) * _PINNED_BUCKET_BYTES
        pool = self._pinned_u8_pool.get(bucket)
        if pool:
            return pool.pop()
        return torch.empty(bucket, dtype=torch.uint8, pin_memory=self.pin_memory)

    def release_pinned_u8(self, buf: torch.Tensor | None) -> None:
        if buf is None or buf.numel() == 0:
            return
        bucket = int(buf.numel())
        pool = self._pinned_u8_pool[bucket]
        if len(pool) < _MAX_POOLED_SLABS_PER_BUCKET:
            pool.append(buf)

    def _evict_slot(self, key: tuple[int, int]) -> None:
        old = self._slots.pop(key, None)
        if old is None:
            return
        self.live_raw_bytes -= old.page_bytes
        self.live_stored_bytes -= old.stored_bytes
        if old.compressed:
            self.live_compressed_pages -= 1
            slab = old.slab
            assert isinstance(slab, CompressedSlab)
            slab.live_count -= 1
            if slab.live_count <= 0:
                self.release_pinned_u8(slab.backing_packed)
                self.release_pinned_u8(slab.backing_meta)
                slab.backing_packed = torch.empty(0, dtype=torch.uint8)
                slab.backing_meta = torch.empty(0, dtype=torch.uint8)
        else:
            self.live_raw_pages -= 1
            rslab = old.slab
            assert isinstance(rslab, RawSlab)
            rslab.live_count -= 1
            if rslab.live_count <= 0:
                self.release_pinned_u8(rslab.backing_raw.view(torch.uint8))
                rslab.backing_raw = torch.empty(0, dtype=torch.int8)

    def register_compressed_slab(
        self,
        slot_keys: list[tuple[int, int]],
        backing_packed: torch.Tensor,
        total_packed_bytes: int,
        backing_meta: torch.Tensor,
        meta_bytes: int,
        page_bytes: int,
        num_pivots: int,
        exact_lens: np.ndarray | None = None,
        ready_event: torch.Event | None = None,
    ) -> CompressedSlab:
        num_pages = len(slot_keys)
        packed = backing_packed[:total_packed_bytes]
        meta = backing_meta[:meta_bytes]
        offs, lens, crcs, pivots = _slice_meta_views(meta, num_pages, num_pivots)

        slab = CompressedSlab(
            slab_id=self._next_slab_id,
            backing_packed=backing_packed,
            packed=packed,
            backing_meta=backing_meta,
            meta=meta,
            offs=offs,
            lens=lens,
            crcs=crcs,
            pivots=pivots,
            packed_np=packed.numpy(),
            offs_np=offs.numpy(),
            lens_np=lens.numpy(),
            crcs_np=crcs.numpy(),
            pivots_np=pivots.numpy(),
            num_pages=num_pages,
            page_bytes=page_bytes,
            num_pivots=num_pivots,
            live_count=num_pages,
            ready_event=ready_event,
        )
        self._next_slab_id += 1

        meta_per_page = 12 + 2 * num_pivots
        avg_pkt = total_packed_bytes // max(1, num_pages)
        for i, key in enumerate(slot_keys):
            self._evict_slot(key)
            pkt_len = int(exact_lens[i]) if exact_lens is not None else avg_pkt
            stored = pkt_len + meta_per_page
            self._slots[key] = _SlotEntry(
                compressed=True,
                slab=slab,
                index_in_slab=i,
                page_bytes=page_bytes,
                stored_bytes=stored,
            )
            self.live_raw_bytes += page_bytes
            self.live_stored_bytes += stored
            self.live_compressed_pages += 1
        return slab

    def register_raw_slab(
        self,
        slot_keys: list[tuple[int, int]],
        backing_u8: torch.Tensor,
        page_bytes: int,
        ready_event: torch.Event | None = None,
    ) -> RawSlab:
        num_pages = len(slot_keys)
        total_bytes = num_pages * page_bytes
        raw_i8 = backing_u8[:total_bytes].view(torch.int8).view(num_pages, page_bytes)
        slab = RawSlab(
            slab_id=self._next_slab_id,
            backing_raw=backing_u8.view(torch.int8),
            data=raw_i8,
            page_bytes=page_bytes,
            live_count=num_pages,
            ready_event=ready_event,
        )
        self._next_slab_id += 1

        for i, key in enumerate(slot_keys):
            self._evict_slot(key)
            self._slots[key] = _SlotEntry(
                compressed=False,
                slab=slab,
                index_in_slab=i,
                page_bytes=page_bytes,
                stored_bytes=page_bytes,
            )
            self.live_raw_bytes += page_bytes
            self.live_stored_bytes += page_bytes
            self.live_raw_pages += 1
        return slab

    def get(self, key: tuple[int, int]) -> _SlotEntry | None:
        return self._slots.get(key)

    def clear(self) -> None:
        self._slots.clear()
        self._pinned_u8_pool.clear()
        self.live_raw_bytes = 0
        self.live_stored_bytes = 0
        self.live_compressed_pages = 0
        self.live_raw_pages = 0


# ---------------------------------------------------------------------------
# GPU workspace + async transfer state
# ---------------------------------------------------------------------------


class _GpuCodecWorkspace:
    """Lazily allocated per-direction GPU scratchpad for batched GKV1 codec."""

    def __init__(
        self,
        codec: Sm70Gkv1NativeCodec,
        device: torch.device,
        decode_only: bool,
        configured_max_pages: int,
        num_lanes: int,
        max_workspace_bytes: int,
    ):
        self.codec = codec
        self.device = device
        self.decode_only = decode_only
        self.configured_max_pages = max(1, int(configured_max_pages))
        self.num_lanes = max(1, min(128, int(num_lanes)))
        self.max_workspace_bytes = max(16 * 1024 * 1024, int(max_workspace_bytes))

        self.ws_handle: ctypes.c_void_p | None = None
        self.max_pages: int = 0
        self.max_page_bytes: int = 0
        self.packed_capacity: int = 0

        self.d_ptrs: torch.Tensor | None = None
        self.d_meta: torch.Tensor | None = None
        self.d_packed: torch.Tensor | None = None
        self.d_crc_errs: torch.Tensor | None = None

    def _compute_wave_cap(self, page_bytes: int) -> int:
        # Conservative per-page scratch VRAM footprint including d_packed
        if self.decode_only:
            per_page = int(page_bytes * 2.4) + 8192
        else:
            per_page = int(page_bytes * 5.6) + 16384
        cap_by_mem = max(1, self.max_workspace_bytes // max(1, per_page))
        # Ensure packed_capacity stays comfortably below INT32_MAX
        cap_by_i32 = max(1, (1 << 30) // max(1, page_bytes * 2 + 4096))
        return max(1, min(self.configured_max_pages, cap_by_mem, cap_by_i32))

    def ensure(self, required_pages: int, page_bytes: int) -> int:
        """Ensure workspace handles ``page_bytes`` and return max wave size."""
        wave_cap = self._compute_wave_cap(page_bytes)
        target_pages = min(max(required_pages, 1), wave_cap)
        if (
            self.ws_handle is not None
            and page_bytes <= self.max_page_bytes
            and target_pages <= self.max_pages
        ):
            return self.max_pages

        new_page_bytes = max(page_bytes, self.max_page_bytes)
        new_cap = self._compute_wave_cap(new_page_bytes)
        new_max_pages = max(min(new_cap, max(required_pages, self.max_pages)), 1)

        self.destroy()
        with torch.cuda.device(self.device):
            self.ws_handle = self.codec.create_workspace(
                max_pages=new_max_pages,
                max_raw_bytes_per_page=new_page_bytes,
                num_lanes=self.num_lanes,
                decode_only=self.decode_only,
            )
            self.max_pages = new_max_pages
            self.max_page_bytes = new_page_bytes
            # Worst-case GKV1 packet size is <= 1.5*page_bytes + 2054 < 2*page_bytes + 4096
            self.packed_capacity = new_max_pages * (new_page_bytes * 2 + 4096)
            self.d_ptrs = torch.empty(
                new_max_pages, dtype=torch.int64, device=self.device
            )
            self.d_meta = torch.empty(
                _meta_buffer_bytes(new_max_pages, DEFAULT_NUM_PIVOTS),
                dtype=torch.uint8,
                device=self.device,
            )
            self.d_packed = torch.empty(
                self.packed_capacity, dtype=torch.uint8, device=self.device
            )
            self.d_crc_errs = torch.zeros(
                64, dtype=torch.int32, device=self.device
            )
        return self.max_pages

    def destroy(self) -> None:
        if self.ws_handle is not None:
            self.codec.destroy_workspace(self.ws_handle)
            self.ws_handle = None
        self.d_ptrs = None
        self.d_meta = None
        self.d_packed = None
        self.d_crc_errs = None
        self.max_pages = 0
        self.max_page_bytes = 0
        self.packed_capacity = 0


@dataclass
class _Gkv1Transfer:
    job_id: int
    stream: torch.cuda.Stream
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int
    h_crc_errs: torch.Tensor | None = None
    num_crc_waves: int = 0
    release_pinned_bufs: list[torch.Tensor] = field(default_factory=list)
    keepalive_refs: list[Any] = field(default_factory=list)


def _swap_blocks_batch_safe(
    src_ptrs: np.ndarray,
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
    is_src_access_order_any: bool,
) -> None:
    batch_src = torch.from_numpy(src_ptrs)
    batch_dst = torch.from_numpy(dst_ptrs)
    batch_sizes = torch.from_numpy(sizes)
    ops.swap_blocks_batch(
        batch_src,
        batch_dst,
        batch_sizes,
        is_src_access_order_any=is_src_access_order_any,
    )


# ---------------------------------------------------------------------------
# Single-direction GKV1 OffloadingHandler
# ---------------------------------------------------------------------------


class Sm70Gkv1OffloadingHandler(OffloadingHandler):
    """Volta sm_70 GKV1-128L compressed KV offloading handler.

    Drop-in replacement for ``SingleDirectionOffloadingHandler`` with:
      - Zero intermediate GPU gather/scatter (pointer-array kernel).
      - Empirical ``min_gpu_batch_pages`` (default 128) raw bypass gate.
      - Contiguous single-slab zero-CPU-copy fast-path restore + packed
        pinned staging for scattered/mixed restores.
      - Asynchronous hardware IEEE 802.3 CRC32 verification on every decode.
      - Identical CUDA stream-ordering invariants (``wait_stream(current)``
        and ``wait_event(prev_end)``) to upstream ``SingleDirectionOffloadingHandler``.
    """

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        block_store: Sm70Gkv1CpuBlockStore,
        block_size_factor: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        codec: Sm70Gkv1NativeCodec | None = None,
        min_gpu_batch_pages: int | None = None,
        max_batch_pages: int | None = None,
        num_lanes: int | None = None,
        max_workspace_mb: int | None = None,
    ):
        assert len(gpu_tensors) > 0
        for gpu_tensor in gpu_tensors:
            assert gpu_tensor.dtype == torch.int8
            assert gpu_tensor.ndim == 2
            assert gpu_tensor.is_cuda

        self.gpu_tensors = gpu_tensors
        self.block_store = block_store
        self.block_size_factor = int(block_size_factor)
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs
        self.gpu_to_cpu = bool(gpu_to_cpu)
        self.transfer_type = ("GPU", "CPU") if self.gpu_to_cpu else ("CPU", "GPU")

        self.src_block_size_factor = 1 if self.gpu_to_cpu else self.block_size_factor
        self.dst_block_size_factor = self.block_size_factor if self.gpu_to_cpu else 1

        self.min_gpu_batch_pages = (
            _parse_int_env(
                "VLLM_SM70_KV_OFFLOAD_GKV1_MIN_PAGES", MIN_GPU_BATCH_PAGES, minimum=1
            )
            if min_gpu_batch_pages is None
            else max(1, int(min_gpu_batch_pages))
        )
        configured_max_pages = (
            _parse_int_env(
                "VLLM_SM70_KV_OFFLOAD_GKV1_MAX_BATCH_PAGES",
                DEFAULT_MAX_BATCH_PAGES,
                minimum=1,
            )
            if max_batch_pages is None
            else max(1, int(max_batch_pages))
        )
        lanes = (
            _parse_int_env(
                "VLLM_SM70_KV_OFFLOAD_GKV1_NUM_LANES", DEFAULT_NUM_LANES, minimum=1
            )
            if num_lanes is None
            else max(1, min(128, int(num_lanes)))
        )
        ws_mb = (
            _parse_int_env(
                "VLLM_SM70_KV_OFFLOAD_GKV1_MAX_WS_MB",
                DEFAULT_MAX_WORKSPACE_MB,
                minimum=16,
            )
            if max_workspace_mb is None
            else max(16, int(max_workspace_mb))
        )

        self._device = gpu_tensors[0].device
        self._codec = load_sm70_gkv1_native_codec() if codec is None else codec
        self._ws = (
            _GpuCodecWorkspace(
                codec=self._codec,
                device=self._device,
                decode_only=not self.gpu_to_cpu,
                configured_max_pages=configured_max_pages,
                num_lanes=lanes,
                max_workspace_bytes=ws_mb * 1024 * 1024,
            )
            if self._codec is not None
            else None
        )

        self._transfer_events: dict[int, torch.Event] = {}
        self._transfers: deque[_Gkv1Transfer] = deque()
        self._stream_pool: list[torch.cuda.Stream] = []
        self._event_pool: list[torch.Event] = []
        self._crc_host_pool: list[torch.Tensor] = []

    def _expand_transfer_ops(
        self,
        src_spec: BlockIDsLoadStoreSpec,
        dst_spec: BlockIDsLoadStoreSpec,
    ) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray, int]:
        """Compute flat GPU byte pointers, CPU ``(tensor_idx, sub_slot)`` keys,
        per-op page sizes, and total logical bytes."""
        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        block_indices = gpu_spec.block_indices
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        num_copy_ops = sum(
            group_size * len(refs)
            for group_size, refs in zip(group_sizes, self.kv_cache_groups_data_refs)
        )
        gpu_ptrs = np.empty(num_copy_ops, dtype=np.int64)
        page_sizes = np.empty(num_copy_ops, dtype=np.int64)
        slot_keys: list[tuple[int, int]] = []

        src_offset = 0
        dst_offset = 0
        op_idx = 0
        num_transfer_bytes = 0
        sub_offsets = np.arange(self.block_size_factor, dtype=np.int64)

        for group_size, block_idx, group_data_refs in zip(
            group_sizes, block_indices, self.kv_cache_groups_data_refs
        ):
            if group_size == 0:
                continue

            src_skip = block_idx % self.src_block_size_factor
            dst_skip = block_idx % self.dst_block_size_factor
            src_blocks_count = cdiv(
                group_size + src_skip, self.src_block_size_factor
            )
            dst_blocks_count = cdiv(
                group_size + dst_skip, self.dst_block_size_factor
            )
            src_end = src_offset + src_blocks_count
            dst_end = dst_offset + dst_blocks_count
            assert src_end <= len(src_blocks)
            assert dst_end <= len(dst_blocks)

            group_src = src_blocks[src_offset:src_end]
            group_dst = dst_blocks[dst_offset:dst_end]

            group_gpu = group_src if self.gpu_to_cpu else group_dst
            group_cpu = group_dst if self.gpu_to_cpu else group_src
            cpu_skip = dst_skip if self.gpu_to_cpu else src_skip

            if self.block_size_factor == 1:
                cpu_sub_ids = group_cpu[:group_size].astype(np.int64, copy=False)
            else:
                expanded = (
                    group_cpu.astype(np.int64)[:, np.newaxis] * self.block_size_factor
                    + sub_offsets[np.newaxis, :]
                ).ravel()
                cpu_sub_ids = expanded[cpu_skip : cpu_skip + group_size]
            cpu_sub_list = cpu_sub_ids.tolist()

            for data_ref in group_data_refs:
                t_idx = data_ref.tensor_idx
                end_idx = op_idx + group_size
                compute_sub_block_ptrs(
                    group_gpu,
                    1,
                    gpu_ptrs[op_idx:end_idx],
                    self.gpu_tensors[t_idx],
                    skip_count=0,
                )
                page_sizes[op_idx:end_idx] = data_ref.page_size_bytes
                slot_keys.extend((t_idx, sub_id) for sub_id in cpu_sub_list)
                num_transfer_bytes += group_size * data_ref.page_size_bytes
                op_idx = end_idx

            src_offset = src_end
            dst_offset = dst_end

        assert src_offset == len(src_blocks)
        assert dst_offset == len(dst_blocks)
        assert op_idx == num_copy_ops
        assert len(slot_keys) == num_copy_ops
        return gpu_ptrs, slot_keys, page_sizes, num_transfer_bytes

    def _transfer_gpu_to_cpu(
        self,
        stream: torch.cuda.Stream,
        end_event: torch.Event,
        gpu_ptrs: np.ndarray,
        slot_keys: list[tuple[int, int]],
        page_sizes: np.ndarray,
        release_pinned: list[torch.Tensor],
        keepalive: list[Any],
    ) -> None:
        num_ops = len(slot_keys)
        if num_ops == 0:
            return

        # Group ops by uniform page_bytes (usually 1 group for standard KV caches).
        by_size: dict[int, list[int]] = defaultdict(list)
        for idx, sz in enumerate(page_sizes.tolist()):
            by_size[sz].append(idx)

        for page_bytes, indices in by_size.items():
            n_group = len(indices)
            grp_ptrs = (
                gpu_ptrs if n_group == num_ops else gpu_ptrs[np.asarray(indices)]
            )
            grp_keys = (
                slot_keys if n_group == num_ops else [slot_keys[i] for i in indices]
            )

            can_compress = (
                self._codec is not None
                and self._ws is not None
                and n_group >= self.min_gpu_batch_pages
                and page_bytes >= 2
                and (page_bytes & 1) == 0
                and bool(np.all((grp_ptrs & 1) == 0))
            )

            if not can_compress:
                # Raw uncompressed bypass via ops.swap_blocks_batch
                raw_bytes = n_group * page_bytes
                backing_u8 = self.block_store.alloc_pinned_u8(raw_bytes)
                raw_slab = self.block_store.register_raw_slab(
                    grp_keys, backing_u8, page_bytes, ready_event=end_event
                )
                base_ptr = raw_slab.data.data_ptr()
                dst_ptrs = base_ptr + np.arange(n_group, dtype=np.int64) * page_bytes
                sizes_arr = np.full(n_group, page_bytes, dtype=np.int64)
                _swap_blocks_batch_safe(
                    grp_ptrs, dst_ptrs, sizes_arr, is_src_access_order_any=False
                )
                keepalive.append(raw_slab)
                self.block_store.bypass_transfers += 1
                continue

            assert self._codec is not None and self._ws is not None
            num_pivots = min(DEFAULT_NUM_PIVOTS, page_bytes >> 1)
            wave_cap = self._ws.ensure(n_group, page_bytes)
            assert (
                self._ws.ws_handle is not None
                and self._ws.d_ptrs is not None
                and self._ws.d_meta is not None
                and self._ws.d_packed is not None
            )

            for start in range(0, n_group, wave_cap):
                end = min(start + wave_cap, n_group)
                w = end - start
                w_ptrs = np.ascontiguousarray(grp_ptrs[start:end], dtype=np.int64)
                w_keys = grp_keys[start:end]

                # Copy GPU pointer table to device
                h_ptrs_buf = self.block_store.alloc_pinned_u8(w * 8)
                h_ptrs = h_ptrs_buf[: w * 8].view(torch.int64)
                h_ptrs.numpy()[:] = w_ptrs
                self._ws.d_ptrs[:w].copy_(h_ptrs, non_blocking=True)
                release_pinned.append(h_ptrs_buf)

                meta_bytes = _meta_buffer_bytes(w, num_pivots)
                d_meta_slice = self._ws.d_meta[:meta_bytes]
                d_offs, d_lens, d_crcs, d_pivots = _slice_meta_views(
                    d_meta_slice, w, num_pivots
                )

                total_packed = self._codec.batch_encode_ptrs(
                    ws=self._ws.ws_handle,
                    d_gpu_page_ptrs=self._ws.d_ptrs,
                    num_pages=w,
                    page_bytes=page_bytes,
                    num_pivots=num_pivots,
                    d_pivots_out=d_pivots,
                    d_packed_out=self._ws.d_packed,
                    packed_capacity=self._ws.packed_capacity,
                    d_pkt_offs_out=d_offs,
                    d_pkt_lens_out=d_lens,
                    d_crcs_out=d_crcs,
                    stream_handle=stream.cuda_stream,
                )

                # Allocate pooled pinned slabs of exact compressed size
                backing_packed = self.block_store.alloc_pinned_u8(total_packed)
                backing_meta = self.block_store.alloc_pinned_u8(meta_bytes)
                backing_meta[:meta_bytes].copy_(d_meta_slice, non_blocking=True)
                if total_packed > 0:
                    backing_packed[:total_packed].copy_(
                        self._ws.d_packed[:total_packed], non_blocking=True
                    )

                slab = self.block_store.register_compressed_slab(
                    slot_keys=w_keys,
                    backing_packed=backing_packed,
                    total_packed_bytes=total_packed,
                    backing_meta=backing_meta,
                    meta_bytes=meta_bytes,
                    page_bytes=page_bytes,
                    num_pivots=num_pivots,
                    ready_event=end_event,
                )
                keepalive.append(slab)
                self.block_store.compressed_transfers += 1

    def _transfer_cpu_to_gpu(
        self,
        stream: torch.cuda.Stream,
        gpu_ptrs: np.ndarray,
        slot_keys: list[tuple[int, int]],
        page_sizes: np.ndarray,
        release_pinned: list[torch.Tensor],
        keepalive: list[Any],
    ) -> tuple[torch.Tensor | None, int]:
        num_ops = len(slot_keys)
        if num_ops == 0:
            return None, 0

        raw_src_ptrs: list[int] = []
        raw_dst_ptrs: list[int] = []
        raw_sizes: list[int] = []
        comp_groups: dict[tuple[int, int], list[tuple[int, _SlotEntry]]] = defaultdict(
            list
        )

        for idx, key in enumerate(slot_keys):
            entry = self.block_store.get(key)
            if entry is None:
                raise KeyError(
                    f"CPU offload slot {key} not found in Sm70Gkv1CpuBlockStore"
                )
            if not entry.compressed:
                rslab = entry.slab
                assert isinstance(rslab, RawSlab)
                src_ptr = (
                    rslab.data.data_ptr() + entry.index_in_slab * rslab.page_bytes
                )
                raw_src_ptrs.append(src_ptr)
                raw_dst_ptrs.append(int(gpu_ptrs[idx]))
                raw_sizes.append(int(page_sizes[idx]))
                keepalive.append(rslab)
            else:
                cslab = entry.slab
                assert isinstance(cslab, CompressedSlab)
                comp_groups[(cslab.page_bytes, cslab.num_pivots)].append((idx, entry))

        # 1. Restore any raw bypass pages via upstream ops.swap_blocks_batch
        if raw_src_ptrs:
            for ref in keepalive:
                if isinstance(ref, RawSlab) and ref.ready_event is not None:
                    if not ref.ready_event.query():
                        stream.wait_event(ref.ready_event)
                    else:
                        ref.ready_event = None
            _swap_blocks_batch_safe(
                np.asarray(raw_src_ptrs, dtype=np.int64),
                np.asarray(raw_dst_ptrs, dtype=np.int64),
                np.asarray(raw_sizes, dtype=np.int64),
                is_src_access_order_any=True,
            )

        if not comp_groups:
            return None, 0

        if self._codec is None or self._ws is None:
            raise RuntimeError(
                "Compressed GKV1 slots require the native sm70 GKV1 codec library"
            )

        # Ensure workspace is sized for the largest group BEFORE computing waves
        # so multi-group transfers never destroy/reallocate mid-loop.
        max_group_pages = max(len(items) for items in comp_groups.values())
        max_group_page_bytes = max(pb for (pb, _np) in comp_groups)
        wave_cap = self._ws.ensure(max_group_pages, max_group_page_bytes)
        total_waves = sum(
            cdiv(len(items), wave_cap) for items in comp_groups.values()
        )
        wave_err_idx = 0

        assert self._ws.d_crc_errs is not None
        if self._ws.d_crc_errs.numel() < total_waves:
            self._ws.d_crc_errs = torch.zeros(
                total_waves, dtype=torch.int32, device=self._device
            )

        for (page_bytes, num_pivots), items in comp_groups.items():
            n_group = len(items)
            assert (
                self._ws.ws_handle is not None
                and self._ws.d_ptrs is not None
                and self._ws.d_meta is not None
                and self._ws.d_packed is not None
                and self._ws.d_crc_errs is not None
            )

            for start in range(0, n_group, wave_cap):
                wave_items = items[start : start + wave_cap]
                w = len(wave_items)

                w_gpu_ptrs = np.empty(w, dtype=np.int64)
                first_slab = wave_items[0][1].slab
                assert isinstance(first_slab, CompressedSlab)
                first_idx = wave_items[0][1].index_in_slab
                same_slab = True
                is_contiguous_slab = True

                for j, (op_idx, entry) in enumerate(wave_items):
                    w_gpu_ptrs[j] = gpu_ptrs[op_idx]
                    if entry.slab is not first_slab:
                        same_slab = False
                        is_contiguous_slab = False
                    elif entry.index_in_slab != (first_idx + j):
                        is_contiguous_slab = False

                h_ptrs_buf = self.block_store.alloc_pinned_u8(w * 8)
                h_ptrs = h_ptrs_buf[: w * 8].view(torch.int64)
                h_ptrs.numpy()[:] = w_gpu_ptrs
                self._ws.d_ptrs[:w].copy_(h_ptrs, non_blocking=True)
                release_pinned.append(h_ptrs_buf)

                meta_bytes = _meta_buffer_bytes(w, num_pivots)
                d_meta_slice = self._ws.d_meta[:meta_bytes]
                d_offs, d_lens, d_crcs, d_pivots = _slice_meta_views(
                    d_meta_slice, w, num_pivots
                )

                if is_contiguous_slab:
                    # Fast Path 1: Zero-CPU-copy contiguous single-slab restore
                    keepalive.append(first_slab)
                    if first_idx == 0 and w == first_slab.num_pages:
                        if first_slab.ready_event is not None:
                            if not first_slab.ready_event.query():
                                stream.wait_event(first_slab.ready_event)
                            else:
                                first_slab.ready_event = None
                        total_packed = int(first_slab.packed.numel())
                        d_meta_slice.copy_(first_slab.meta, non_blocking=True)
                        if total_packed > 0:
                            self._ws.d_packed[:total_packed].copy_(
                                first_slab.packed, non_blocking=True
                            )
                    else:
                        if first_slab.ready_event is not None:
                            if not first_slab.ready_event.query():
                                first_slab.ready_event.synchronize()
                            first_slab.ready_event = None
                        end_idx = first_idx + w
                        byte_start = int(first_slab.offs_np[first_idx])
                        byte_end = int(
                            first_slab.offs_np[end_idx - 1]
                            + first_slab.lens_np[end_idx - 1]
                        )
                        total_packed = byte_end - byte_start
                        h_meta_buf = self.block_store.alloc_pinned_u8(meta_bytes)
                        h_offs, h_lens, h_crcs, h_pivots = _slice_meta_views(
                            h_meta_buf[:meta_bytes], w, num_pivots
                        )
                        h_offs.numpy()[:] = (
                            first_slab.offs_np[first_idx:end_idx] - byte_start
                        )
                        h_lens.numpy()[:] = first_slab.lens_np[first_idx:end_idx]
                        h_crcs.numpy()[:] = first_slab.crcs_np[first_idx:end_idx]
                        h_pivots.numpy()[:] = first_slab.pivots_np[first_idx:end_idx]
                        d_meta_slice.copy_(
                            h_meta_buf[:meta_bytes], non_blocking=True
                        )
                        release_pinned.append(h_meta_buf)
                        if total_packed > 0:
                            self._ws.d_packed[:total_packed].copy_(
                                first_slab.packed[byte_start:byte_end],
                                non_blocking=True,
                            )
                    self.block_store.contiguous_fastpath_restores += 1
                elif same_slab and (
                    int(first_slab.packed.numel()) <= self._ws.packed_capacity
                ):
                    # Fast Path 2: Permuted / arbitrary-order single-slab restore.
                    # The GPU decode kernel indexes d_packed_in + d_pkt_offs[page]
                    # directly, so when requested pages cover >= 65% of the slab we
                    # avoid CPU payload repacking completely (vectorized NumPy meta
                    # gather + 1 single async H2D DMA of first_slab.packed).
                    keepalive.append(first_slab)
                    if first_slab.ready_event is not None:
                        if not first_slab.ready_event.query():
                            first_slab.ready_event.synchronize()
                        first_slab.ready_event = None

                    idx_arr = np.fromiter(
                        (entry.index_in_slab for _op_idx, entry in wave_items),
                        dtype=np.int64,
                        count=w,
                    )
                    sel_lens = first_slab.lens_np[idx_arr]
                    sel_bytes = int(sel_lens.sum())
                    slab_bytes = int(first_slab.packed.numel())

                    h_meta_buf = self.block_store.alloc_pinned_u8(meta_bytes)
                    h_offs, h_lens, h_crcs, h_pivots = _slice_meta_views(
                        h_meta_buf[:meta_bytes], w, num_pivots
                    )
                    h_lens.numpy()[:] = sel_lens
                    h_crcs.numpy()[:] = first_slab.crcs_np[idx_arr]
                    h_pivots.numpy()[:] = first_slab.pivots_np[idx_arr]

                    if sel_bytes * 100 >= slab_bytes * 65:
                        h_offs.numpy()[:] = first_slab.offs_np[idx_arr]
                        total_packed = slab_bytes
                        d_meta_slice.copy_(
                            h_meta_buf[:meta_bytes], non_blocking=True
                        )
                        if total_packed > 0:
                            self._ws.d_packed[:total_packed].copy_(
                                first_slab.packed, non_blocking=True
                            )
                        release_pinned.append(h_meta_buf)
                    else:
                        sel_offs = first_slab.offs_np[idx_arr]
                        h_offs_np = h_offs.numpy()
                        h_offs_np[0] = 0
                        if w > 1:
                            np.cumsum(sel_lens[:-1], out=h_offs_np[1:])
                        total_packed = sel_bytes
                        h_packed_buf = self.block_store.alloc_pinned_u8(total_packed)
                        dst_mv = memoryview(h_packed_buf[:total_packed].numpy())
                        src_mv = memoryview(first_slab.packed_np)
                        dst_off = 0
                        for off_s, len_s in zip(
                            sel_offs.tolist(), sel_lens.tolist()
                        ):
                            if len_s > 0:
                                dst_mv[dst_off : dst_off + len_s] = src_mv[
                                    off_s : off_s + len_s
                                ]
                                dst_off += len_s
                        d_meta_slice.copy_(
                            h_meta_buf[:meta_bytes], non_blocking=True
                        )
                        if total_packed > 0:
                            self._ws.d_packed[:total_packed].copy_(
                                h_packed_buf[:total_packed], non_blocking=True
                            )
                        release_pinned.append(h_meta_buf)
                        release_pinned.append(h_packed_buf)
                    self.block_store.scattered_restores += 1
                else:
                    # Path 3: Multi-slab scattered restore (vectorized NumPy + memoryview)
                    h_meta_buf = self.block_store.alloc_pinned_u8(meta_bytes)
                    h_offs, h_lens, h_crcs, h_pivots = _slice_meta_views(
                        h_meta_buf[:meta_bytes], w, num_pivots
                    )
                    h_offs_np = h_offs.numpy()
                    h_lens_np = h_lens.numpy()
                    h_crcs_np = h_crcs.numpy()
                    h_pivots_np = h_pivots.numpy()

                    seen_slabs: set[int] = set()
                    src_slices: list[tuple[np.ndarray, int, int]] = []
                    total_packed = 0
                    for j, (_op_idx, entry) in enumerate(wave_items):
                        cslab = entry.slab
                        assert isinstance(cslab, CompressedSlab)
                        if cslab.slab_id not in seen_slabs:
                            seen_slabs.add(cslab.slab_id)
                            keepalive.append(cslab)
                            if cslab.ready_event is not None:
                                if not cslab.ready_event.query():
                                    cslab.ready_event.synchronize()
                                cslab.ready_event = None
                        si = entry.index_in_slab
                        off_s = int(cslab.offs_np[si])
                        len_s = int(cslab.lens_np[si])
                        h_offs_np[j] = total_packed
                        h_lens_np[j] = len_s
                        h_crcs_np[j] = cslab.crcs_np[si]
                        h_pivots_np[j] = cslab.pivots_np[si]
                        src_slices.append((cslab.packed_np, off_s, len_s))
                        total_packed += len_s

                    h_packed_buf = self.block_store.alloc_pinned_u8(total_packed)
                    dst_mv = memoryview(h_packed_buf[:total_packed].numpy())
                    dst_off = 0
                    for src_np, off_s, len_s in src_slices:
                        if len_s > 0:
                            dst_mv[dst_off : dst_off + len_s] = memoryview(src_np)[
                                off_s : off_s + len_s
                            ]
                            dst_off += len_s

                    d_meta_slice.copy_(h_meta_buf[:meta_bytes], non_blocking=True)
                    if total_packed > 0:
                        self._ws.d_packed[:total_packed].copy_(
                            h_packed_buf[:total_packed], non_blocking=True
                        )
                    release_pinned.append(h_meta_buf)
                    release_pinned.append(h_packed_buf)
                    self.block_store.scattered_restores += 1

                if total_packed > self._ws.packed_capacity:
                    raise RuntimeError(
                        f"Packed wave size {total_packed} exceeds GPU workspace "
                        f"capacity {self._ws.packed_capacity}"
                    )

                self._codec.batch_decode_ptrs(
                    ws=self._ws.ws_handle,
                    d_packed_in=self._ws.d_packed,
                    d_pkt_offs_in=d_offs,
                    d_pkt_lens_in=d_lens,
                    d_pivots_in=d_pivots,
                    d_expected_crcs_in=d_crcs,
                    d_gpu_page_ptrs=self._ws.d_ptrs,
                    num_pages=w,
                    page_bytes=page_bytes,
                    num_pivots=num_pivots,
                    d_crc_errors_out=self._ws.d_crc_errs[wave_err_idx:],
                    stream_handle=stream.cuda_stream,
                    sync_read_errors=False,
                )
                wave_err_idx += 1

        # Async D2H readback of per-wave CRC error counters (checked in get_finished)
        if self._crc_host_pool and self._crc_host_pool[-1].numel() >= wave_err_idx:
            h_crc_errs = self._crc_host_pool.pop()
        else:
            h_crc_errs = torch.empty(
                max(wave_err_idx, 16),
                dtype=torch.int32,
                pin_memory=self.block_store.pin_memory,
            )
        h_crc_errs[:wave_err_idx].copy_(
            self._ws.d_crc_errs[:wave_err_idx], non_blocking=True
        )
        return h_crc_errs, wave_err_idx

    def transfer_async(self, job_id: int, transfer_spec: TransferSpec) -> bool:
        src_spec, dst_spec = transfer_spec
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        gpu_ptrs, slot_keys, page_sizes, num_transfer_bytes = (
            self._expand_transfer_ops(src_spec, dst_spec)
        )

        stream = self._stream_pool.pop() if self._stream_pool else torch.cuda.Stream()
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        # Match upstream SingleDirectionOffloadingHandler stream-ordering contract:
        # both D2H and H2D must wait for prior compute-stream ops (including KV
        # block writes or zeroing of freshly allocated destination blocks) and
        # for the previous transfer submitted to this handler.
        stream.wait_stream(torch.cuda.current_stream())
        if self._transfers:
            stream.wait_event(self._transfers[-1].end_event)

        release_pinned: list[torch.Tensor] = []
        keepalive: list[Any] = []
        h_crc_errs: torch.Tensor | None = None
        num_crc_waves = 0

        with torch.cuda.stream(stream):
            start_event.record(stream)
            if self.gpu_to_cpu:
                self._transfer_gpu_to_cpu(
                    stream=stream,
                    end_event=end_event,
                    gpu_ptrs=gpu_ptrs,
                    slot_keys=slot_keys,
                    page_sizes=page_sizes,
                    release_pinned=release_pinned,
                    keepalive=keepalive,
                )
            else:
                h_crc_errs, num_crc_waves = self._transfer_cpu_to_gpu(
                    stream=stream,
                    gpu_ptrs=gpu_ptrs,
                    slot_keys=slot_keys,
                    page_sizes=page_sizes,
                    release_pinned=release_pinned,
                    keepalive=keepalive,
                )
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            _Gkv1Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                h_crc_errs=h_crc_errs,
                num_crc_waves=num_crc_waves,
                release_pinned_bufs=release_pinned,
                keepalive_refs=keepalive,
            )
        )
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            transfer_time = (
                transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            )
            success = True
            if transfer.h_crc_errs is not None and transfer.num_crc_waves > 0:
                crc_errs = int(
                    transfer.h_crc_errs[: transfer.num_crc_waves].sum().item()
                )
                if crc_errs != 0:
                    logger.error(
                        "sm70 GKV1 CRC32 verification failed on job %d (%d page errors)",
                        transfer.job_id,
                        crc_errs,
                    )
                    success = False
                self._crc_host_pool.append(transfer.h_crc_errs)

            for buf in transfer.release_pinned_bufs:
                self.block_store.release_pinned_u8(buf)
            transfer.release_pinned_bufs.clear()
            for ref in transfer.keepalive_refs:
                if isinstance(ref, (CompressedSlab, RawSlab)) and (
                    ref.ready_event is transfer.end_event
                ):
                    ref.ready_event = None
            transfer.keepalive_refs.clear()

            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=success,
                    transfer_size=transfer.num_bytes,
                    transfer_time=transfer_time,
                    transfer_type=self.transfer_type,
                )
            )
            self._stream_pool.append(transfer.stream)
            self._event_pool.append(transfer.end_event)
            self._event_pool.append(transfer.start_event)
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def shutdown(self) -> None:
        while self._transfers:
            transfer = self._transfers.popleft()
            transfer.end_event.synchronize()
            for buf in transfer.release_pinned_bufs:
                self.block_store.release_pinned_u8(buf)
            transfer.release_pinned_bufs.clear()
            for ref in transfer.keepalive_refs:
                if isinstance(ref, (CompressedSlab, RawSlab)) and (
                    ref.ready_event is transfer.end_event
                ):
                    ref.ready_event = None
            transfer.keepalive_refs.clear()
        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._crc_host_pool.clear()
        if self._ws is not None:
            self._ws.destroy()
            self._ws = None
        if self.gpu_to_cpu:
            self.block_store.clear()
        self.gpu_tensors.clear()


# ---------------------------------------------------------------------------
# Drop-in handler pair + OffloadingSpec integration
# ---------------------------------------------------------------------------


class Sm70Gkv1CpuGpuOffloadingHandlers:
    """Drop-in replacement for ``CpuGpuOffloadingHandlers`` backed by GKV1."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        block_size_factor: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        group_page_sizes: dict[int, int] | None = None,
        group_mmap_regions: dict[int, SharedOffloadRegion] | None = None,
        group_num_blocks: dict[int, int] | None = None,
        codec: Sm70Gkv1NativeCodec | None = None,
        min_gpu_batch_pages: int | None = None,
        max_batch_pages: int | None = None,
        num_lanes: int | None = None,
        max_workspace_mb: int | None = None,
    ):
        if mmap_region is not None or group_mmap_regions is not None:
            raise ValueError(
                "Sm70Gkv1CpuGpuOffloadingHandlers does not support shared mmap regions"
            )
        if group_page_sizes is not None:
            kv_caches = partition_kv_caches(
                kv_caches, group_page_sizes, block_size_factor
            )

        gpu_tensors: list[torch.Tensor] = []
        for kv_cache_tensor in kv_caches.tensors:
            gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
            gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view(
                (-1, gpu_page_size_bytes)
            )
            gpu_tensors.append(gpu_tensor)

        resolved_codec = load_sm70_gkv1_native_codec() if codec is None else codec
        self.num_cpu_blocks = num_cpu_blocks
        self.block_store = Sm70Gkv1CpuBlockStore()

        self.gpu_to_cpu_handler = Sm70Gkv1OffloadingHandler(
            gpu_tensors=list(gpu_tensors),
            block_store=self.block_store,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_caches.group_data_refs,
            gpu_to_cpu=True,
            codec=resolved_codec,
            min_gpu_batch_pages=min_gpu_batch_pages,
            max_batch_pages=max_batch_pages,
            num_lanes=num_lanes,
            max_workspace_mb=max_workspace_mb,
        )
        self.cpu_to_gpu_handler = Sm70Gkv1OffloadingHandler(
            gpu_tensors=list(gpu_tensors),
            block_store=self.block_store,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_caches.group_data_refs,
            gpu_to_cpu=False,
            codec=resolved_codec,
            min_gpu_batch_pages=min_gpu_batch_pages,
            max_batch_pages=max_batch_pages,
            num_lanes=num_lanes,
            max_workspace_mb=max_workspace_mb,
        )


def maybe_create_sm70_gkv1_handlers(
    kv_caches: CanonicalKVCaches,
    block_size_factor: int,
    num_cpu_blocks: int,
    group_page_sizes: dict[int, int] | None = None,
    group_num_blocks: dict[int, int] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> CpuGpuOffloadingHandlers | Sm70Gkv1CpuGpuOffloadingHandlers:
    """Create GKV1 handlers on sm_70 when native codec is available, else fallback."""
    force = _parse_bool_env("VLLM_SM70_KV_OFFLOAD_GKV1_FORCE", False)
    device = kv_caches.tensors[0].tensor.device if kv_caches.tensors else None
    if not force and not is_sm70_device(device):
        logger.info(
            "sm70 GKV1 KV offload requested on non-sm_70 GPU; falling back to "
            "uncompressed CpuGpuOffloadingHandlers."
        )
        return CpuGpuOffloadingHandlers(
            kv_caches=kv_caches,
            block_size_factor=block_size_factor,
            num_cpu_blocks=num_cpu_blocks,
            group_page_sizes=group_page_sizes,
            group_num_blocks=group_num_blocks,
        )

    codec = load_sm70_gkv1_native_codec()
    if codec is None:
        logger.warning(
            "sm70 GKV1 KV offload requested, but native vllm_sm70_gkv1 symbols "
            "were not found; falling back to uncompressed CpuGpuOffloadingHandlers."
        )
        return CpuGpuOffloadingHandlers(
            kv_caches=kv_caches,
            block_size_factor=block_size_factor,
            num_cpu_blocks=num_cpu_blocks,
            group_page_sizes=group_page_sizes,
            group_num_blocks=group_num_blocks,
        )

    cfg = extra_config or {}
    min_pages = (
        int(cfg["sm70_gkv1_min_pages"])
        if "sm70_gkv1_min_pages" in cfg
        else None
    )
    max_pages = (
        int(cfg["sm70_gkv1_max_batch_pages"])
        if "sm70_gkv1_max_batch_pages" in cfg
        else None
    )
    num_lanes = (
        int(cfg["sm70_gkv1_num_lanes"])
        if "sm70_gkv1_num_lanes" in cfg
        else None
    )
    logger.info(
        "Enabling Volta sm_70 GKV1-128L compressed KV offload (lib=%s, "
        "min_gpu_batch_pages=%s).",
        codec.source_path,
        min_pages if min_pages is not None else MIN_GPU_BATCH_PAGES,
    )
    return Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=block_size_factor,
        num_cpu_blocks=num_cpu_blocks,
        group_page_sizes=group_page_sizes,
        group_num_blocks=group_num_blocks,
        codec=codec,
        min_gpu_batch_pages=min_pages,
        max_batch_pages=max_pages,
        num_lanes=num_lanes,
    )


class Sm70Gkv1CPUOffloadingSpec(CPUOffloadingSpec):
    """Opt-in CPU offloading spec using Volta sm_70 GKV1-128L KV compression."""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig):
        super().__init__(vllm_config, kv_cache_config)

    def create_handlers(
        self, kv_caches: CanonicalKVCaches
    ) -> CpuGpuOffloadingHandlers | Sm70Gkv1CpuGpuOffloadingHandlers:  # type: ignore[override]
        return maybe_create_sm70_gkv1_handlers(
            kv_caches=kv_caches,
            block_size_factor=self.block_size_factor,
            num_cpu_blocks=self.num_blocks,
            group_page_sizes=(
                self.cpu_group_page_sizes if self.partition_by_group else None
            ),
            group_num_blocks=(
                self.cpu_group_num_blocks if self.partition_by_group else None
            ),
            extra_config=self.extra_config,
        )
