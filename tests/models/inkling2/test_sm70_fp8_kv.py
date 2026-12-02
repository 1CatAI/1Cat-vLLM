# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Inkling2 SM70 mixed FP8 E4M3FN KV cache (Variant B)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.models.inkling2.sm70.attention import (
    Inkling2AttentionBackend,
    _kv_cache_spec,
)
from vllm.models.inkling2.sm70.conv_state import InklingSconvBackend
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


def _fake_vllm_config(cache_dtype: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float16),
        cache_config=SimpleNamespace(block_size=32, cache_dtype=cache_dtype),
    )


def test_mixed_fp8_kv_cache_spec_contract() -> None:
    """Variant B: FullAttention uses fp8_e4m3fn while SWA stays fp16."""
    assert "fp8" in Inkling2AttentionBackend.supported_kv_cache_dtypes
    assert "fp8_e4m3" in Inkling2AttentionBackend.supported_kv_cache_dtypes
    assert "fp8" in InklingSconvBackend.supported_kv_cache_dtypes
    assert "fp8_e4m3" in InklingSconvBackend.supported_kv_cache_dtypes

    for dt in ("auto", "float16"):
        cfg = _fake_vllm_config(dt)
        full = _kv_cache_spec(cfg, num_kv_heads=2, head_dim=128, sliding_window=None)
        swa = _kv_cache_spec(cfg, num_kv_heads=2, head_dim=128, sliding_window=1024)
        assert isinstance(full, FullAttentionSpec) and full.dtype == torch.float16
        assert isinstance(swa, SlidingWindowSpec) and swa.dtype == torch.float16

    for dt in ("fp8", "fp8_e4m3"):
        cfg = _fake_vllm_config(dt)
        full = _kv_cache_spec(cfg, num_kv_heads=2, head_dim=128, sliding_window=None)
        swa = _kv_cache_spec(cfg, num_kv_heads=2, head_dim=128, sliding_window=1024)
        assert isinstance(full, FullAttentionSpec)
        assert full.dtype == torch.float8_e4m3fn
        assert isinstance(swa, SlidingWindowSpec)
        assert swa.dtype == torch.float16


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_triton_e4m3fn_encoder_all_256_and_extremes() -> None:
    """Verify Triton software E4M3FN encoder matches PyTorch bit-for-bit."""
    from vllm.models.inkling2.sm70.ops.fp8_kv import f32_to_e4m3fn_u8
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _encode_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, f32_to_e4m3fn_u8(x), mask=mask)

    device = "cuda:0"
    # All 254 finite E4M3FN values + overflow/underflow/NaN edge cases
    all_u8 = torch.arange(256, dtype=torch.uint8, device=device)
    finite_mask = (all_u8 & 0x7F) != 0x7F
    finite_f32 = all_u8[finite_mask].view(torch.float8_e4m3fn).to(torch.float32)

    extras = torch.tensor(
        [
            0.0,
            -0.0,
            1e-6,
            -1e-6,
            448.0,
            -448.0,
            1000.0,
            -1000.0,
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
        device=device,
    )
    vals = torch.cat([finite_f32, extras])
    out = torch.empty(vals.numel(), dtype=torch.uint8, device=device)
    _encode_kernel[(triton.cdiv(vals.numel(), 256),)](
        vals, out, vals.numel(), BLOCK=256
    )
    expected = vals.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(out, expected)

    # NaN encoding preserves NaN bit pattern (0x7f / 0xff)
    nans = torch.tensor(
        [float("nan"), -float("nan")], dtype=torch.float32, device=device
    )
    out_nan = torch.empty(2, dtype=torch.uint8, device=device)
    _encode_kernel[(1,)](nans, out_nan, 2, BLOCK=16)
    assert bool(((out_nan & 0x7F) == 0x7F).all().item())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_prefill_and_decode_fp8_kv_exact_parity() -> None:
    """Verify FP8 prefill and A1 decode kernels match FP8-deq bit-for-bit."""
    from vllm.models.inkling2.sm70.ops import decode_attention as da1
    from vllm.models.inkling2.sm70.ops import prefill_attention as pa

    torch.manual_seed(0)
    device = "cuda:0"
    num_blocks, page, h_kv, hd = 8, 64, 2, 128
    h_q = 3 * h_kv
    seqlen = 259  # crosses 4 bs=64 pages + partial tail

    kv_fp16 = (
        torch.randn(num_blocks, page, h_kv, 2 * hd, dtype=torch.float16, device=device)
        * 0.5
    )
    kv_fp8 = kv_fp16.to(torch.float8_e4m3fn)
    kv_deq = kv_fp8.to(torch.float16)

    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens = torch.tensor([seqlen], dtype=torch.int32, device=device)
    rel_proj = torch.randn(16, 1024, dtype=torch.float16, device=device) * 0.1

    # 1. Prefill attention parity
    t_pre = 67
    q = torch.randn(t_pre, h_q, hd, dtype=torch.float16, device=device) * 0.5
    r = torch.randn(t_pre, h_q, 16, dtype=torch.float16, device=device) * 0.5
    gate = torch.randn(t_pre, h_q * hd, dtype=torch.float16, device=device)
    sinks = torch.randn(t_pre, h_q, dtype=torch.float16, device=device) * 0.1
    cu_q = torch.tensor([0, t_pre], dtype=torch.int32, device=device)
    out_fp8 = torch.empty(t_pre, h_q * hd, dtype=torch.float16, device=device)
    out_deq = torch.empty_like(out_fp8)

    pa.prefill_attention(
        q,
        r,
        rel_proj,
        kv_fp8,
        gate,
        sinks,
        out_fp8,
        block_table=bt,
        seq_lens=seq_lens,
        cu_seqlens_q=cu_q,
        max_query_len=t_pre,
        num_actual_tokens=t_pre,
        softmax_scale=hd**-0.5,
        window=0,
    )
    pa.prefill_attention(
        q,
        r,
        rel_proj,
        kv_deq,
        gate,
        sinks,
        out_deq,
        block_table=bt,
        seq_lens=seq_lens,
        cu_seqlens_q=cu_q,
        max_query_len=t_pre,
        num_actual_tokens=t_pre,
        softmax_scale=hd**-0.5,
        window=0,
    )
    torch.accelerator.synchronize()
    assert (out_fp8 - out_deq).abs().max().item() == 0.0

    # 2. Decode attention (A1 packed LDG.E.128 + late unpack) parity for TQ=1, 2, 4
    q_scale = torch.ones(h_q, hd, dtype=torch.float16, device=device)
    r_scale = torch.ones(h_q, 16, dtype=torch.float16, device=device)
    for tq in (1, 2, 4):
        for has_tau in (False, True):
            qd = q[:tq].contiguous()
            rd = r[:tq].contiguous()
            gd = gate[:tq].contiguous()
            sd = sinks[:tq].contiguous()
            tau = (
                torch.ones(tq, dtype=torch.float32, device=device) if has_tau else None
            )
            cu_qd = torch.tensor([0, tq], dtype=torch.int32, device=device)
            o_fp8 = torch.empty(tq, h_q * hd, dtype=torch.float16, device=device)
            o_deq = torch.empty_like(o_fp8)
            da1.decode_attention(
                qd,
                rd,
                q_scale,
                r_scale,
                tau,
                rel_proj,
                kv_fp8,
                gd,
                sd,
                o_fp8,
                block_table=bt,
                seq_lens=seq_lens,
                cu_seqlens_q=cu_qd,
                max_query_len=tq,
                num_actual_tokens=tq,
                softmax_scale=hd**-0.5,
                window=0,
                num_splits=8,
                qk_clip=10.0,
                rel_clip=10.0,
            )
            da1.decode_attention(
                qd,
                rd,
                q_scale,
                r_scale,
                tau,
                rel_proj,
                kv_deq,
                gd,
                sd,
                o_deq,
                block_table=bt,
                seq_lens=seq_lens,
                cu_seqlens_q=cu_qd,
                max_query_len=tq,
                num_actual_tokens=tq,
                softmax_scale=hd**-0.5,
                window=0,
                num_splits=8,
                qk_clip=10.0,
                rel_clip=10.0,
            )
            torch.accelerator.synchronize()
            assert (o_fp8 - o_deq).abs().max().item() == 0.0
