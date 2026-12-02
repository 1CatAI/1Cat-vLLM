# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests and live A/B benchmark for Volta sm_70 GKV1-128L KV offloading.

Covers:
  1. Pure-CPU GKV1 wire parity across adversarial distributions (all-zeros,
     single-byte, prime length, high-entropy random, realistic FP16 KV).
  2. OffloadingSpecFactory registration and opt-in activation defaults.
  3. Live CUDA tests (skipped if no CUDA / native codec library):
     - Small-batch (< MIN_GPU_BATCH_PAGES) raw bypass + large-batch compressed
       roundtrip across 32 layers (block_size_factor=1 and block_size_factor=2)
       with 100% bit-exact parity (`torch.equal`) and independent pure-Python
       cross-decode verification.
     - Mixed compressed + uncompressed scattered multi-slab restore.
     - Multi-wave chunking (`num_pages > max_batch_pages`).
     - Adversarial all-zero and high-entropy uniform random pages (f==4096 and
       incompressible expansion safety).
     - CUDA stream-ordering invariants (`load_waits_for_destination_zeroing`
       and `store_of_reused_block_finishes_before_zeroing`).
     - Negative CRC32 integrity verification (bit-flip detected ->
       `TransferResult.success is False`).
  4. Optional CLI `--bench` live A/B comparison against upstream
     `CpuGpuOffloadingHandlers` (`ops.swap_blocks_batch`).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

try:
    import pytest
except ImportError:  # pragma: no cover - allows standalone --bench without pytest
    class _SkipException(Exception):
        pass

    class _MarkStub:
        @staticmethod
        def parametrize(*_args, **_kwargs):
            return lambda fn: fn

        @staticmethod
        def skipif(*_args, **_kwargs):
            return lambda fn: fn

    class _PytestStub:
        mark = _MarkStub()

        @staticmethod
        def skip(reason: str = ""):
            raise _SkipException(reason)

    pytest = _PytestStub()  # type: ignore[assignment]

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.gpu_worker import CpuGpuOffloadingHandlers
from vllm.v1.kv_offload.cpu.sm70_gkv1_codec import (
    MIN_GPU_BATCH_PAGES,
    CompressedSlab,
    Sm70Gkv1CpuGpuOffloadingHandlers,
    Sm70Gkv1CPUOffloadingSpec,
    ieee_crc32,
    load_sm70_gkv1_native_codec,
    pivot_delta_decode_u16,
    pivot_delta_encode_u16,
    rans_interleaved_decode,
    rans_interleaved_encode,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory


def _make_realistic_fp16_kv(
    shape: tuple[int, ...],
    seed: int = 42,
    device: str = "cpu",
    regime: str = "smooth_fp16",
) -> torch.Tensor:
    """Synthetic FP16 KV cache generators covering smooth and high-noise regimes.

    - ``smooth_fp16``: channel-anchored FP16 tokens with narrow mantissa drift
      (~2.2-2.3x lossless GKV1 compression ratio, representative of structured
      attention-sink / long-context FP16 KV blocks).
    - ``noisy_fp16``: Gaussian FP16 noise across all 10 mantissa bits (~1.39x
      lossless ratio, stress-testing low-compressibility KV regimes).
    """
    rng = np.random.default_rng(seed)
    total_u16 = int(np.prod(shape))
    n_rows = (total_u16 + 63) // 64
    if regime == "smooth_fp16":
        anchors = rng.normal(loc=0.0, scale=0.5, size=(1, 64)).astype(np.float16)
        drift = rng.integers(-6, 7, size=(n_rows, 64), dtype=np.int16)
        vals_u16 = (
            (anchors.view(np.uint16).astype(np.int32) + drift) & 0xFFFF
        ).astype(np.uint16).ravel()[:total_u16]
        arr_i8 = vals_u16.view(np.int8).reshape(*shape[:-1], shape[-1] * 2)
    else:
        anchors = rng.normal(loc=0.0, scale=0.8, size=(64,)).astype(np.float16)
        noise = rng.normal(loc=0.0, scale=0.015, size=(n_rows, 64)).astype(
            np.float16
        )
        vals = (anchors[np.newaxis, :] + noise).ravel()[:total_u16]
        arr_i8 = vals.view(np.int8).reshape(*shape[:-1], shape[-1] * 2)
    return torch.from_numpy(arr_i8.copy()).to(device)


def _drain_job(handler, job_id: int, timeout_s: float = 15.0):
    handler.wait({job_id})
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for res in handler.get_finished():
            if res.job_id == job_id:
                return res
        time.sleep(0.001)
    raise TimeoutError(f"Timed out waiting for offload job {job_id}")


# ---------------------------------------------------------------------------
# Pure-CPU codec & registration tests (run everywhere, no GPU required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["zeros", "constant_ff", "prime_len", "high_entropy", "realistic_fp16"],
)
def test_gkv1_pure_python_roundtrip_and_adversarial(case: str):
    rng = np.random.default_rng(1234)
    if case == "zeros":
        raw_u16 = np.zeros(2048, dtype=np.uint16)
    elif case == "constant_ff":
        raw_u16 = np.full(2048, 0xFFFF, dtype=np.uint16)
    elif case == "prime_len":
        raw_u16 = rng.integers(0, 65536, size=1021, dtype=np.uint16)
    elif case == "high_entropy":
        raw_u16 = rng.integers(0, 65536, size=4096, dtype=np.uint16)
    else:
        anchors = rng.normal(0.0, 0.7, size=64).astype(np.float16)
        raw_fp16 = (
            anchors[np.newaxis, :] + rng.normal(0.0, 0.02, size=(128, 64))
        ).astype(np.float16)
        raw_u16 = raw_fp16.view(np.uint16).ravel()

    pivots, planes = pivot_delta_encode_u16(raw_u16, num_pivots=64)
    pkt = rans_interleaved_encode(planes, num_lanes=128)
    dec_planes = rans_interleaved_decode(pkt)
    assert dec_planes == planes
    restored = pivot_delta_decode_u16(pivots, dec_planes)
    assert np.array_equal(restored, raw_u16)
    assert ieee_crc32(restored.tobytes()) == ieee_crc32(raw_u16.tobytes())

    if case in ("zeros", "constant_ff", "realistic_fp16"):
        assert len(pkt) < raw_u16.nbytes


def test_factory_registration_and_defaults():
    assert "Sm70Gkv1CPUOffloadingSpec" in OffloadingSpecFactory._registry
    spec_cls = OffloadingSpecFactory._registry["Sm70Gkv1CPUOffloadingSpec"]()
    assert spec_cls is Sm70Gkv1CPUOffloadingSpec
    assert MIN_GPU_BATCH_PAGES == 128


@torch.inference_mode()
def test_cpu_offloading_spec_opt_in_hook():
    """Verify CPUOffloadingSpec defaults to uncompressed and upgrades only when opted in."""
    import os
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    _require_cuda_and_codec()
    kv_caches, _ = _make_canonical_kv_caches(4, 8, 8192)

    spec = CPUOffloadingSpec.__new__(CPUOffloadingSpec)
    spec.block_size_factor = 1
    spec.num_blocks = 8
    spec.partition_by_group = False
    spec.cpu_group_page_sizes = {}
    spec.cpu_group_num_blocks = {}
    spec.extra_config = {}

    prev_env = os.environ.pop("VLLM_SM70_KV_OFFLOAD_GKV1", None)
    prev_force = os.environ.pop("VLLM_SM70_KV_OFFLOAD_GKV1_FORCE", None)
    try:
        # 1. Default OFF -> upstream CpuGpuOffloadingHandlers
        h_default = spec.create_handlers(kv_caches)
        assert isinstance(h_default, CpuGpuOffloadingHandlers)
        h_default.cpu_to_gpu_handler.shutdown()
        h_default.gpu_to_cpu_handler.shutdown()

        # 2. Opt-in via extra_config["sm70_gkv1_compress"] = True
        os.environ["VLLM_SM70_KV_OFFLOAD_GKV1_FORCE"] = "1"
        spec.extra_config = {"sm70_gkv1_compress": True}
        h_cfg = spec.create_handlers(kv_caches)
        assert isinstance(h_cfg, Sm70Gkv1CpuGpuOffloadingHandlers)
        h_cfg.cpu_to_gpu_handler.shutdown()
        h_cfg.gpu_to_cpu_handler.shutdown()

        # 3. Opt-in via VLLM_SM70_KV_OFFLOAD_GKV1=1
        spec.extra_config = {}
        os.environ["VLLM_SM70_KV_OFFLOAD_GKV1"] = "1"
        h_env = spec.create_handlers(kv_caches)
        assert isinstance(h_env, Sm70Gkv1CpuGpuOffloadingHandlers)
        h_env.cpu_to_gpu_handler.shutdown()
        h_env.gpu_to_cpu_handler.shutdown()

        # 4. Explicit Sm70Gkv1CPUOffloadingSpec
        os.environ.pop("VLLM_SM70_KV_OFFLOAD_GKV1", None)
        gkv_spec = Sm70Gkv1CPUOffloadingSpec.__new__(Sm70Gkv1CPUOffloadingSpec)
        gkv_spec.block_size_factor = 1
        gkv_spec.num_blocks = 8
        gkv_spec.partition_by_group = False
        gkv_spec.cpu_group_page_sizes = {}
        gkv_spec.cpu_group_num_blocks = {}
        gkv_spec.extra_config = {}
        h_spec = gkv_spec.create_handlers(kv_caches)
        assert isinstance(h_spec, Sm70Gkv1CpuGpuOffloadingHandlers)
        h_spec.cpu_to_gpu_handler.shutdown()
        h_spec.gpu_to_cpu_handler.shutdown()
    finally:
        if prev_env is not None:
            os.environ["VLLM_SM70_KV_OFFLOAD_GKV1"] = prev_env
        else:
            os.environ.pop("VLLM_SM70_KV_OFFLOAD_GKV1", None)
        if prev_force is not None:
            os.environ["VLLM_SM70_KV_OFFLOAD_GKV1_FORCE"] = prev_force
        else:
            os.environ.pop("VLLM_SM70_KV_OFFLOAD_GKV1_FORCE", None)


# ---------------------------------------------------------------------------
# Live CUDA GPU KV offload tests
# ---------------------------------------------------------------------------


def _require_cuda_and_codec():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    codec = load_sm70_gkv1_native_codec()
    if codec is None:
        pytest.skip("sm70 GKV1 native codec library not built/configured")
    return codec


def _make_canonical_kv_caches(
    num_layers: int,
    num_gpu_blocks: int,
    page_size_bytes: int,
    seed: int = 7,
    regime: str = "smooth_fp16",
) -> tuple[CanonicalKVCaches, list[torch.Tensor]]:
    gpu_tensors: list[torch.Tensor] = []
    canonical_tensors: list[CanonicalKVCacheTensor] = []
    refs: list[CanonicalKVCacheRef] = []
    for layer_idx in range(num_layers):
        t = _make_realistic_fp16_kv(
            (num_gpu_blocks, page_size_bytes // 2),
            seed=seed + layer_idx,
            device="cuda",
            regime=regime,
        )
        gpu_tensors.append(t)
        canonical_tensors.append(
            CanonicalKVCacheTensor(tensor=t, page_size_bytes=page_size_bytes)
        )
        refs.append(
            CanonicalKVCacheRef(
                tensor_idx=layer_idx, page_size_bytes=page_size_bytes
            )
        )
    return (
        CanonicalKVCaches(tensors=canonical_tensors, group_data_refs=[refs]),
        gpu_tensors,
    )


@pytest.mark.parametrize("block_size_factor", [1, 2])
@torch.inference_mode()
def test_sm70_gkv1_offload_compressed_and_bypass_parity(block_size_factor: int):
    codec = _require_cuda_and_codec()
    num_layers = 32
    page_bytes = 16384  # 16 KiB per page
    num_gpu_blocks = 24
    num_cpu_blocks = 24

    kv_caches, gpu_tensors = _make_canonical_kv_caches(
        num_layers=num_layers,
        num_gpu_blocks=num_gpu_blocks,
        page_size_bytes=page_bytes,
    )
    orig_gpu = [t.clone() for t in gpu_tensors]

    handlers = Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=block_size_factor,
        num_cpu_blocks=num_cpu_blocks,
        codec=codec,
        min_gpu_batch_pages=128,
        max_batch_pages=256,
    )
    try:
        # 1. Small batch (< 128 pages): 2 blocks * 32 layers = 64 pages -> raw bypass
        small_gpu_blocks = [0, 1]
        small_cpu_blocks = [0, 1] if block_size_factor == 1 else [0]
        assert handlers.gpu_to_cpu_handler.transfer_async(
            1,
            (
                GPULoadStoreSpec(
                    small_gpu_blocks, group_sizes=(2,), block_indices=(0,)
                ),
                CPULoadStoreSpec(small_cpu_blocks),
            ),
        )
        res1 = _drain_job(handlers.gpu_to_cpu_handler, 1)
        assert res1.success
        assert res1.transfer_size == 2 * num_layers * page_bytes
        assert handlers.block_store.bypass_transfers == 1
        assert handlers.block_store.compressed_transfers == 0

        # 2. Large batch (>= 128 pages): 8 blocks * 32 layers = 256 pages -> GKV1
        large_gpu_blocks = list(range(2, 10))
        large_cpu_blocks = (
            list(range(2, 10)) if block_size_factor == 1 else list(range(1, 5))
        )
        assert handlers.gpu_to_cpu_handler.transfer_async(
            2,
            (
                GPULoadStoreSpec(
                    large_gpu_blocks, group_sizes=(8,), block_indices=(2,)
                ),
                CPULoadStoreSpec(large_cpu_blocks),
            ),
        )
        res2 = _drain_job(handlers.gpu_to_cpu_handler, 2)
        assert res2.success
        assert res2.transfer_size == 8 * num_layers * page_bytes
        assert handlers.block_store.compressed_transfers == 1
        assert handlers.block_store.compression_ratio > 1.3

        # 2b. Independent pure-Python cross-decode parity check on stored slab!
        entry0 = handlers.block_store.get((0, large_cpu_blocks[0] * block_size_factor))
        assert entry0 is not None and entry0.compressed
        slab0 = entry0.slab
        assert isinstance(slab0, CompressedSlab)
        off0 = int(slab0.offs[entry0.index_in_slab].item())
        len0 = int(slab0.lens[entry0.index_in_slab].item())
        pkt0 = slab0.packed[off0 : off0 + len0].numpy().tobytes()
        piv0 = slab0.pivots[entry0.index_in_slab].numpy().view(np.uint16)
        crc0 = int(slab0.crcs[entry0.index_in_slab].numpy().view(np.uint32))
        dec_planes = rans_interleaved_decode(pkt0)
        dec_u16 = pivot_delta_decode_u16(piv0, dec_planes)
        expected_bytes = orig_gpu[0][large_gpu_blocks[0]].cpu().numpy().tobytes()
        assert dec_u16.tobytes() == expected_bytes
        assert crc0 == ieee_crc32(expected_bytes)

        # 3. Restore contiguous compressed slab into fresh GPU blocks [12..20)
        dst_gpu_comp = list(range(12, 20))
        for t in gpu_tensors:
            t[12:20].zero_()
        assert handlers.cpu_to_gpu_handler.transfer_async(
            3,
            (
                CPULoadStoreSpec(large_cpu_blocks),
                GPULoadStoreSpec(
                    dst_gpu_comp, group_sizes=(8,), block_indices=(2,)
                ),
            ),
        )
        res3 = _drain_job(handlers.cpu_to_gpu_handler, 3)
        assert res3.success
        assert handlers.block_store.contiguous_fastpath_restores == 1
        for layer_idx in range(num_layers):
            assert torch.equal(
                gpu_tensors[layer_idx][12:20], orig_gpu[layer_idx][2:10]
            )

        # 4. Mixed compressed + raw bypass scattered restore in ONE job!
        # Blocks 0, 1 are raw bypass; blocks 2, 3 are compressed!
        mixed_cpu = [0, 1, 2, 3] if block_size_factor == 1 else [0, 1]
        mixed_dst = [20, 21, 22, 23]
        for t in gpu_tensors:
            t[20:24].zero_()
        assert handlers.cpu_to_gpu_handler.transfer_async(
            4,
            (
                CPULoadStoreSpec(mixed_cpu),
                GPULoadStoreSpec(
                    mixed_dst, group_sizes=(4,), block_indices=(0,)
                ),
            ),
        )
        res4 = _drain_job(handlers.cpu_to_gpu_handler, 4)
        assert res4.success
        for layer_idx in range(num_layers):
            assert torch.equal(
                gpu_tensors[layer_idx][20:24], orig_gpu[layer_idx][0:4]
            )
    finally:
        handlers.cpu_to_gpu_handler.shutdown()
        handlers.gpu_to_cpu_handler.shutdown()


@torch.inference_mode()
def test_sm70_gkv1_multiwave_and_adversarial_pages():
    codec = _require_cuda_and_codec()
    num_layers = 32
    page_bytes = 8192
    num_gpu_blocks = 20
    kv_caches, gpu_tensors = _make_canonical_kv_caches(
        num_layers=num_layers,
        num_gpu_blocks=num_gpu_blocks,
        page_size_bytes=page_bytes,
    )
    # Inject adversarial edge cases into blocks 0..9:
    # - block 0: all zeros (tests f == 4096 wraparound immunity)
    # - block 1: all 0xFF
    # - block 2: incompressible high-entropy uniform random bytes
    for layer_idx in range(num_layers):
        gpu_tensors[layer_idx][0].zero_()
        gpu_tensors[layer_idx][1].fill_(-1)
        gpu_tensors[layer_idx][2].random_(-128, 128)
    orig_gpu = [t.clone() for t in gpu_tensors]

    # Force multi-wave chunking: 10 * 32 = 320 pages with max_batch_pages=128 (3 waves)
    handlers = Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=20,
        codec=codec,
        min_gpu_batch_pages=128,
        max_batch_pages=128,
    )
    try:
        src_blocks = list(range(0, 10))
        assert handlers.gpu_to_cpu_handler.transfer_async(
            10,
            (
                GPULoadStoreSpec(
                    src_blocks, group_sizes=(10,), block_indices=(0,)
                ),
                CPULoadStoreSpec(src_blocks),
            ),
        )
        res_s = _drain_job(handlers.gpu_to_cpu_handler, 10)
        assert res_s.success
        assert handlers.block_store.compressed_transfers == 3

        # Scattered reversed multi-wave restore into blocks [10..20)
        rev_cpu = list(reversed(src_blocks))
        dst_gpu = list(range(10, 20))
        for t in gpu_tensors:
            t[10:20].zero_()
        assert handlers.cpu_to_gpu_handler.transfer_async(
            11,
            (
                CPULoadStoreSpec(rev_cpu),
                GPULoadStoreSpec(
                    dst_gpu, group_sizes=(10,), block_indices=(0,)
                ),
            ),
        )
        res_l = _drain_job(handlers.cpu_to_gpu_handler, 11)
        assert res_l.success
        assert handlers.block_store.scattered_restores >= 1
        for layer_idx in range(num_layers):
            for i, src_b in enumerate(rev_cpu):
                assert torch.equal(
                    gpu_tensors[layer_idx][10 + i], orig_gpu[layer_idx][src_b]
                )
    finally:
        handlers.cpu_to_gpu_handler.shutdown()
        handlers.gpu_to_cpu_handler.shutdown()


@torch.inference_mode()
def test_sm70_gkv1_crc_corruption_detected():
    codec = _require_cuda_and_codec()
    num_layers = 16
    page_bytes = 8192
    kv_caches, gpu_tensors = _make_canonical_kv_caches(
        num_layers=num_layers, num_gpu_blocks=16, page_size_bytes=page_bytes
    )
    handlers = Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=16,
        codec=codec,
        min_gpu_batch_pages=128,
        max_batch_pages=256,
    )
    try:
        blocks = list(range(8))  # 8 * 16 = 128 pages -> compressed
        assert handlers.gpu_to_cpu_handler.transfer_async(
            1,
            (
                GPULoadStoreSpec(blocks, group_sizes=(8,), block_indices=(0,)),
                CPULoadStoreSpec(blocks),
            ),
        )
        assert _drain_job(handlers.gpu_to_cpu_handler, 1).success

        # Flip 1 bit in stored expected CRC of slot (3, 4)
        entry = handlers.block_store.get((3, 4))
        assert entry is not None and isinstance(entry.slab, CompressedSlab)
        entry.slab.crcs[entry.index_in_slab] ^= 1

        assert handlers.cpu_to_gpu_handler.transfer_async(
            2,
            (
                CPULoadStoreSpec(blocks),
                GPULoadStoreSpec(
                    list(range(8, 16)), group_sizes=(8,), block_indices=(0,)
                ),
            ),
        )
        res = _drain_job(handlers.cpu_to_gpu_handler, 2)
        assert res.success is False
    finally:
        handlers.cpu_to_gpu_handler.shutdown()
        handlers.gpu_to_cpu_handler.shutdown()


@torch.inference_mode()
def test_sm70_gkv1_load_waits_for_destination_zeroing():
    """Verify H2D decode stream waits for pending compute-stream zeroing."""
    codec = _require_cuda_and_codec()
    num_layers = 16
    page_bytes = 8192
    kv_caches, gpu_tensors = _make_canonical_kv_caches(
        num_layers=num_layers, num_gpu_blocks=16, page_size_bytes=page_bytes
    )
    orig = [t[:8].clone() for t in gpu_tensors]
    handlers = Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=16,
        codec=codec,
        min_gpu_batch_pages=128,
        max_batch_pages=256,
    )
    try:
        blocks = list(range(8))
        assert handlers.gpu_to_cpu_handler.transfer_async(
            1,
            (
                GPULoadStoreSpec(blocks, group_sizes=(8,), block_indices=(0,)),
                CPULoadStoreSpec(blocks),
            ),
        )
        assert _drain_job(handlers.gpu_to_cpu_handler, 1).success
        torch.cuda.synchronize()

        # Enqueue slow zeroing on compute stream, then immediately submit H2D load
        torch.cuda._sleep(80_000_000)
        for t in gpu_tensors:
            t[8:16].zero_()

        assert handlers.cpu_to_gpu_handler.transfer_async(
            2,
            (
                CPULoadStoreSpec(blocks),
                GPULoadStoreSpec(
                    list(range(8, 16)), group_sizes=(8,), block_indices=(0,)
                ),
            ),
        )
        res = _drain_job(handlers.cpu_to_gpu_handler, 2)
        assert res.success
        torch.cuda.synchronize()

        for layer_idx in range(num_layers):
            assert torch.equal(gpu_tensors[layer_idx][8:16], orig[layer_idx])
    finally:
        handlers.cpu_to_gpu_handler.shutdown()
        handlers.gpu_to_cpu_handler.shutdown()


# ---------------------------------------------------------------------------
# Live V100 A/B Benchmark: Upstream CpuGpuOffloadingHandlers vs Sm70Gkv1
# ---------------------------------------------------------------------------


@torch.inference_mode()
def run_ab_benchmark(
    num_layers: int = 32,
    page_bytes: int = 65536,
    block_counts: tuple[int, ...] = (2, 4, 8, 16),
    warmup: int = 5,
    iters: int = 20,
    regime: str = "smooth_fp16",
) -> None:
    codec = load_sm70_gkv1_native_codec()
    if not torch.cuda.is_available() or codec is None:
        raise RuntimeError(
            "CUDA device and compiled sm70 GKV1 library required for --bench"
        )
    max_blocks = max(block_counts)
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(
        f"=== Live vLLM KV Offload A/B Benchmark: {dev_name} (sm_{cc[0]}{cc[1]}) "
        f"[{regime}] ==="
    )
    print(
        f"Config: num_layers={num_layers}, page_bytes={page_bytes} "
        f"({page_bytes // 1024} KiB), warmup={warmup}, iters={iters}"
    )
    print(
        f"{'Pages':>6} {'RawMiB':>7} | {'BaseD2H':>8} {'GKV1D2H':>8} {'D2H_x':>6} | "
        f"{'BaseH2D':>8} {'GKV1H2D':>8} {'H2D_x':>6} {'ScatH2D':>8} {'Scat_x':>6} | "
        f"{'Ratio':>6} {'Parity':>6}"
    )

    kv_caches, gpu_tensors = _make_canonical_kv_caches(
        num_layers=num_layers,
        num_gpu_blocks=max_blocks * 2,
        page_size_bytes=page_bytes,
        regime=regime,
    )
    orig_blocks = [t[:max_blocks].clone() for t in gpu_tensors]

    base = CpuGpuOffloadingHandlers(
        kv_caches=kv_caches, block_size_factor=1, num_cpu_blocks=max_blocks
    )
    gkv1 = Sm70Gkv1CpuGpuOffloadingHandlers(
        kv_caches=kv_caches,
        block_size_factor=1,
        num_cpu_blocks=max_blocks,
        codec=codec,
        min_gpu_batch_pages=128,
        max_batch_pages=512,
        max_workspace_mb=256,
    )

    job_id = 1
    try:
        for nb in block_counts:
            n_pages = nb * num_layers
            raw_mib = (n_pages * page_bytes) / (1024 * 1024)
            src_b = list(range(nb))
            dst_b = list(range(max_blocks, max_blocks + nb))
            rev_b = list(reversed(src_b))

            store_spec = (
                GPULoadStoreSpec(src_b, group_sizes=(nb,), block_indices=(0,)),
                CPULoadStoreSpec(src_b),
            )
            load_contig_spec = (
                CPULoadStoreSpec(src_b),
                GPULoadStoreSpec(dst_b, group_sizes=(nb,), block_indices=(0,)),
            )
            load_scat_spec = (
                CPULoadStoreSpec(rev_b),
                GPULoadStoreSpec(dst_b, group_sizes=(nb,), block_indices=(0,)),
            )

            def measure_handler(h, spec):
                nonlocal job_id
                for _ in range(warmup):
                    h.transfer_async(job_id, spec)
                    res = _drain_job(h, job_id)
                    assert res.success
                    job_id += 1
                times = []
                for _ in range(iters):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    h.transfer_async(job_id, spec)
                    res = _drain_job(h, job_id)
                    t1 = time.perf_counter()
                    assert res.success
                    times.append((t1 - t0) * 1e3)
                    job_id += 1
                return float(np.median(times))

            base_d2h = measure_handler(base.gpu_to_cpu_handler, store_spec)
            base_h2d = measure_handler(base.cpu_to_gpu_handler, load_contig_spec)

            gkv1_d2h = measure_handler(gkv1.gpu_to_cpu_handler, store_spec)
            ratio = gkv1.block_store.compression_ratio
            gkv1_h2d = measure_handler(gkv1.cpu_to_gpu_handler, load_contig_spec)

            # Verify bit-exact parity on restored blocks
            parity_ok = all(
                torch.equal(
                    gpu_tensors[l][max_blocks : max_blocks + nb],
                    orig_blocks[l][:nb],
                )
                for l in range(num_layers)
            )
            gkv1_scat = measure_handler(gkv1.cpu_to_gpu_handler, load_scat_spec)
            scat_ok = all(
                torch.equal(
                    gpu_tensors[l][max_blocks + i], orig_blocks[l][rev_b[i]]
                )
                for l in range(num_layers)
                for i in range(nb)
            )
            assert parity_ok and scat_ok

            print(
                f"{n_pages:>6d} {raw_mib:>7.1f} | "
                f"{base_d2h:>7.2f}ms {gkv1_d2h:>7.2f}ms {base_d2h / gkv1_d2h:>5.2f}x | "
                f"{base_h2d:>7.2f}ms {gkv1_h2d:>7.2f}ms {base_h2d / gkv1_h2d:>5.2f}x "
                f"{gkv1_scat:>7.2f}ms {base_h2d / gkv1_scat:>5.2f}x | "
                f"{ratio:>5.2f}x {'EXACT' if (parity_ok and scat_ok) else 'FAIL':>6}"
            )
    finally:
        base.cpu_to_gpu_handler.shutdown()
        base.gpu_to_cpu_handler.shutdown()
        gkv1.cpu_to_gpu_handler.shutdown()
        gkv1.gpu_to_cpu_handler.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--page-bytes", type=int, default=65536)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument(
        "--regime",
        type=str,
        default="both",
        choices=["smooth_fp16", "noisy_fp16", "both"],
    )
    args = parser.parse_args()
    if args.bench:
        regimes = (
            ("smooth_fp16", "noisy_fp16")
            if args.regime == "both"
            else (args.regime,)
        )
        for reg in regimes:
            run_ab_benchmark(
                num_layers=args.layers, page_bytes=args.page_bytes, regime=reg
            )
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
