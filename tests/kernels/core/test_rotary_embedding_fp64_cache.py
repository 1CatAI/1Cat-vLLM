# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for chunked float64 RoPE cos_sin_cache precomputation."""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import (
    LinearScalingRotaryEmbedding,
    Llama3RotaryEmbedding,
    RotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.mrope_interleaved import (
    MRotaryEmbeddingInterleaved,
)


def _fp64_reference_row(
    pos: int, rotary_dim: int, base: float, dtype: torch.dtype, via_fp32: bool = True
) -> torch.Tensor:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    )
    freqs = float(pos) * inv_freq
    row = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    if via_fp32:
        row = row.to(torch.float32)
    return row.to(dtype)


def test_compute_inv_freq_preserves_fp32_default_and_custom_law() -> None:
    """Subclasses keep float32 _compute_inv_freq(base) and custom frequency laws."""
    with set_current_vllm_config(VllmConfig()):
        rope = RotaryEmbedding(
            head_size=128,
            rotary_dim=64,
            max_position_embeddings=4096,
            base=10_000.0,
            is_neox_style=True,
            dtype=torch.float16,
        )
        lin = LinearScalingRotaryEmbedding(
            head_size=128,
            rotary_dim=64,
            max_position_embeddings=4096,
            base=10_000.0,
            is_neox_style=True,
            scaling_factors=[1.0, 2.0],
            dtype=torch.float16,
        )
        l3 = Llama3RotaryEmbedding(
            head_size=128,
            rotary_dim=64,
            max_position_embeddings=4096,
            base=500_000.0,
            is_neox_style=True,
            dtype=torch.float16,
            scaling_factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            orig_max_position=8192,
        )

    assert rope._compute_inv_freq(10_000.0).dtype == torch.float32
    assert lin.cos_sin_cache.dtype == torch.float16
    assert l3.cos_sin_cache.dtype == torch.float16

    # Verify Llama3's custom frequency law is preserved through chunked FP64 trig
    pos = 3000
    l3_inv = l3._compute_inv_freq(500_000.0).to(torch.float64)
    l3_freqs = float(pos) * l3_inv
    l3_ref = torch.cat((l3_freqs.cos(), l3_freqs.sin()), dim=-1).to(torch.float32)
    assert torch.equal(l3.cos_sin_cache[pos], l3_ref.to(torch.float16))


def test_chunk_boundary_and_short_tail_chunk() -> None:
    """Exercise chunk boundary (65536) and a short final chunk with small rotary_dim."""
    max_pos = 65536 + 137
    rotary_dim = 16
    base = 10_000_000.0
    with set_current_vllm_config(VllmConfig()):
        rope = RotaryEmbedding(
            head_size=32,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_pos,
            base=base,
            is_neox_style=True,
            dtype=torch.float16,
        )

    assert rope.cos_sin_cache.shape == (max_pos, rotary_dim)
    for pos in (0, 65535, 65536, max_pos - 1):
        ref = _fp64_reference_row(pos, rotary_dim, base, torch.float16, via_fp32=True)
        assert torch.equal(rope.cos_sin_cache[pos], ref)


def test_meta_device_init_smoke() -> None:
    """Verify chunked cache construction works under torch.device('meta')."""
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        rope = RotaryEmbedding(
            head_size=64,
            rotary_dim=32,
            max_position_embeddings=70000,
            base=10_000.0,
            is_neox_style=True,
            dtype=torch.float16,
        )
    assert rope.cos_sin_cache.device.type == "meta"
    assert rope.cos_sin_cache.dtype == torch.float16
    assert rope.cos_sin_cache.shape == (70000, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_default_device_init_precision() -> None:
    """Verify chunked cache construction under torch.device('cuda')."""
    max_pos = 70000
    rotary_dim = 32
    base = 10_000_000.0
    pos = max_pos - 1
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        rope = RotaryEmbedding(
            head_size=64,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_pos,
            base=base,
            is_neox_style=True,
            dtype=torch.float16,
        )
    assert rope.cos_sin_cache.device.type == "cuda"
    ref = _fp64_reference_row(pos, rotary_dim, base, torch.float16, via_fp32=True)
    assert torch.equal(rope.cos_sin_cache[pos].cpu(), ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rotary_embedding_cos_sin_cache_fp64_precision_at_1m(
    dtype: torch.dtype,
) -> None:
    max_pos = 1_048_576
    rotary_dim = 64
    base = 10_000_000.0
    pos = max_pos - 1

    with set_current_vllm_config(VllmConfig()):
        rope = RotaryEmbedding(
            head_size=256,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_pos,
            base=base,
            is_neox_style=True,
            dtype=dtype,
        )

    assert rope.cos_sin_cache.dtype == dtype
    assert rope.cos_sin_cache.shape == (max_pos, rotary_dim)

    ref_staged = _fp64_reference_row(pos, rotary_dim, base, dtype, via_fp32=True)
    assert torch.equal(rope.cos_sin_cache[pos], ref_staged)

    ref_direct = _fp64_reference_row(pos, rotary_dim, base, dtype, via_fp32=False)
    tol = 1e-3 if dtype == torch.float16 else 1e-6
    assert (rope.cos_sin_cache[pos] - ref_direct).abs().max().item() <= tol


def test_mrope_interleaved_cos_sin_cache_fp64_precision_at_1m() -> None:
    max_pos = 1_048_576
    rotary_dim = 64
    base = 10_000_000.0
    pos = max_pos - 1

    with set_current_vllm_config(VllmConfig()):
        mrope = MRotaryEmbeddingInterleaved(
            head_size=256,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_pos,
            base=base,
            is_neox_style=True,
            dtype=torch.float16,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        )

    assert mrope.cos_sin_cache.dtype == torch.float16
    assert mrope._compute_inv_freq(base).dtype == torch.float32
    ref_staged = _fp64_reference_row(
        pos, rotary_dim, base, torch.float16, via_fp32=True
    )
    assert torch.equal(mrope.cos_sin_cache[pos], ref_staged)
