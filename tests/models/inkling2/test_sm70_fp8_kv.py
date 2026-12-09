# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Inkling2 SM70 mixed FP8 E4M3FN KV cache (Variant B)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.models.inkling2.sm70.attention import (
    Inkling2AttentionBackend,
    _kv_cache_spec,
)
from vllm.models.inkling2.sm70.conv_state import InklingSconvBackend
from vllm.models.inkling2.sm70.ops import decode_attention2 as da2
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


def _fake_vllm_config(cache_dtype: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float16),
        cache_config=SimpleNamespace(block_size=32, cache_dtype=cache_dtype),
    )


def test_mixed_fp8_kv_cache_spec_and_v2_fallback_guard() -> None:
    """Variant B: FullAttention uses fp8_e4m3fn while SWA stays fp16,
    and decode_attention2.usable() rejects fp8_e4m3fn so ATTN_V2=1 routes to v1."""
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
        draft_full = _kv_cache_spec(
            cfg, num_kv_heads=2, head_dim=128, sliding_window=None, force_fp16=True
        )
        swa = _kv_cache_spec(cfg, num_kv_heads=2, head_dim=128, sliding_window=1024)
        assert isinstance(full, FullAttentionSpec)
        assert full.dtype == torch.float8_e4m3fn
        assert isinstance(draft_full, FullAttentionSpec)
        assert draft_full.dtype == torch.float16
        assert isinstance(swa, SlidingWindowSpec)
        assert swa.dtype == torch.float16

    # Verify decode_attention2.usable() rejects fp8_e4m3fn KV cache so an
    # ATTN_V2=1 env override can never send byte-packed KV to an FP16-only v2 path.
    dummy_h = torch.empty((1, 256), dtype=torch.float16)
    dummy_w = torch.empty((256, 4), dtype=torch.float16)
    dummy_i = torch.zeros((1,), dtype=torch.int64)
    kv_fp8 = torch.empty((2, 64, 2, 256), dtype=torch.float8_e4m3fn)
    conv_fp16 = torch.empty((2, 2, 4, 256), dtype=torch.float16)
    assert not da2.usable(
        dummy_h.view(1, 2, 128),
        dummy_h,
        dummy_h,
        dummy_w,
        dummy_w,
        None,
        None,
        kv_fp8,
        conv_fp16,
        dummy_i,
        dummy_i,
        dummy_i,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_triton_writer_all_256_midpoints_and_cuda_reader_all_256() -> None:
    """Verify Triton E4M3FN writer (all 254 finite + midpoints + subnormal/normal
    boundary + overflow + NaN) and CUDA reader on all 256 byte patterns (0x00..0xff)."""
    from vllm.models.inkling2.sm70.ops import decode_attention as da1
    from vllm.models.inkling2.sm70.ops.fp8_kv import f32_to_e4m3fn_u8
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _encode_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + idx, f32_to_e4m3fn_u8(x), mask=mask)

    device = "cuda:0"
    all_u8 = torch.arange(256, dtype=torch.uint8, device=device)
    finite_mask = (all_u8 & 0x7F) != 0x7F
    finite_f32 = all_u8[finite_mask].view(torch.float8_e4m3fn).to(torch.float32)

    # Rounding midpoints (round-to-nearest-even), subnormal/normal boundary,
    # and overflow clamping.
    step_sub = 2.0**-9  # 0.001953125
    extras = torch.tensor(
        [
            0.0,
            -0.0,
            0.5 * step_sub,  # tie -> even (0)
            1.5 * step_sub,  # tie -> even (2)
            2.5 * step_sub,  # tie -> even (2)
            7.5 * step_sub,  # tie at subnormal/normal boundary -> 0x08 (2^-6)
            7.5 * step_sub - 1e-6,
            7.5 * step_sub + 1e-6,
            1.0 + 0.0625,  # tie between 1.0 (even) and 1.125 -> 1.0
            1.125 + 0.0625,  # tie between 1.125 (odd) and 1.25 -> 1.25
            -(1.0 + 0.0625),
            -(1.125 + 0.0625),
            448.0,
            -448.0,
            464.0,
            -464.0,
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

    nans = torch.tensor(
        [float("nan"), -float("nan")], dtype=torch.float32, device=device
    )
    out_nan = torch.empty(2, dtype=torch.uint8, device=device)
    _encode_kernel[(1,)](nans, out_nan, 2, BLOCK=16)
    assert bool(((out_nan & 0x7F) == 0x7F).all().item())

    # Direct CUDA reader verification for ALL 256 byte values (0x00..0xff):
    # Pack 256 bytes into V of 2 tokens (128 dims each) and read with Q=0,
    # uniform softmax weights -> check NaN propagation for 0x7f / 0xff and
    # exact parity for all 254 finite codes.
    num_blocks, page, h_kv, hd = 1, 64, 1, 128
    h_q = 3
    kv_u8 = torch.zeros(
        (num_blocks, page, h_kv, 2 * hd), dtype=torch.uint8, device=device
    )
    # Token 0 V holds bytes 0..127 (with 127 = 0x7f replaced by 0 for finite test)
    # Token 1 V holds bytes 128..255 (with 255 = 0xff replaced by 0x80 for finite test)
    v_fin0 = torch.arange(0, 128, dtype=torch.uint8, device=device)
    v_fin0[127] = 0
    v_fin1 = torch.arange(128, 256, dtype=torch.uint8, device=device)
    v_fin1[127] = 0x80
    kv_u8[0, 0, 0, hd:] = v_fin0
    kv_u8[0, 1, 0, hd:] = v_fin1
    kv_fp8 = kv_u8.view(torch.float8_e4m3fn)
    kv_deq = kv_fp8.to(torch.float16)

    bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    seq_lens = torch.tensor([2], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    qd = torch.zeros((1, h_q, hd), dtype=torch.float16, device=device)
    rd = torch.zeros((1, h_q, 16), dtype=torch.float16, device=device)
    qs = torch.ones((h_q, hd), dtype=torch.float16, device=device)
    rs = torch.ones((h_q, 16), dtype=torch.float16, device=device)
    rel_proj = torch.zeros((16, 128), dtype=torch.float16, device=device)
    gd = torch.zeros((1, h_q * hd), dtype=torch.float16, device=device)
    sd = torch.full((1, h_q), -10.0, dtype=torch.float16, device=device)

    o_fp8 = torch.empty((1, h_q * hd), dtype=torch.float16, device=device)
    o_deq = torch.empty_like(o_fp8)
    da1.decode_attention(
        qd,
        rd,
        qs,
        rs,
        None,
        rel_proj,
        kv_fp8,
        gd,
        sd,
        o_fp8,
        block_table=bt,
        seq_lens=seq_lens,
        cu_seqlens_q=cu_q,
        max_query_len=1,
        num_actual_tokens=1,
        softmax_scale=hd**-0.5,
        window=0,
        num_splits=1,
        qk_clip=10.0,
        rel_clip=10.0,
    )
    da1.decode_attention(
        qd,
        rd,
        qs,
        rs,
        None,
        rel_proj,
        kv_deq,
        gd,
        sd,
        o_deq,
        block_table=bt,
        seq_lens=seq_lens,
        cu_seqlens_q=cu_q,
        max_query_len=1,
        num_actual_tokens=1,
        softmax_scale=hd**-0.5,
        window=0,
        num_splits=1,
        qk_clip=10.0,
        rel_clip=10.0,
    )
    torch.accelerator.synchronize()
    assert (o_fp8 - o_deq).abs().max().item() == 0.0

    # Now place 0x7f (+NaN) at dim 0 and 0xff (-NaN) at dim 1 of token 0 V:
    # verify CUDA reader propagates NaN (NOT +-480.0).
    kv_u8[0, 0, 0, hd + 0] = 0x7F
    kv_u8[0, 0, 0, hd + 1] = 0xFF
    da1.decode_attention(
        qd,
        rd,
        qs,
        rs,
        None,
        rel_proj,
        kv_u8.view(torch.float8_e4m3fn),
        gd,
        sd,
        o_fp8,
        block_table=bt,
        seq_lens=torch.tensor([1], dtype=torch.int32, device=device),
        cu_seqlens_q=cu_q,
        max_query_len=1,
        num_actual_tokens=1,
        softmax_scale=hd**-0.5,
        window=0,
        num_splits=1,
        qk_clip=10.0,
        rel_clip=10.0,
    )
    torch.accelerator.synchronize()
    assert math.isnan(o_fp8[0, 0].item())
    assert math.isnan(o_fp8[0, 1].item())
    assert not math.isnan(o_fp8[0, 2].item())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_production_kv_conv_prologue_non_monotonic_pages_and_sentinels() -> None:
    """Exercise production kv_conv_prologue -> prefill_attention & decode_attention
    using non-monotonic physical page IDs, sentinel slots, and 63/64 + 127/128
    page crossings."""
    from vllm.models.inkling2.sm70.ops import decode_attention as da1
    from vllm.models.inkling2.sm70.ops import prefill_attention as pa

    torch.manual_seed(42)
    device = "cuda:0"
    num_blocks, page, h_kv, hd = 8, 64, 2, 128
    h_q = 3 * h_kv
    seqlen = 195  # crosses 63/64, 127/128, and 191/192 boundaries

    # Scrambled non-monotonic physical page IDs; pages 3 and 6 are untouched sentinels.
    phys_pages = [5, 2, 7, 0]
    sentinel_pages = [1, 3, 4, 6]
    sentinel_byte = 0x5A

    kv_fp8_u8 = torch.full(
        (num_blocks, page, h_kv, 2 * hd),
        sentinel_byte,
        dtype=torch.uint8,
        device=device,
    )
    kv_fp8 = kv_fp8_u8.view(torch.float8_e4m3fn)
    kv_fp16 = torch.zeros(
        (num_blocks, page, h_kv, 2 * hd), dtype=torch.float16, device=device
    )

    # Build slot mapping using the non-monotonic physical page table
    slot_list = [phys_pages[i // page] * page + (i % page) for i in range(seqlen)]
    kv_slots = torch.tensor(slot_list, dtype=torch.int64, device=device)

    # Conv-state cache (FP16, block_size=4)
    c_blocks, c_bs = 64, 4
    conv_cache_a = torch.zeros(
        (c_blocks, h_kv, c_bs, 2 * hd), dtype=torch.float16, device=device
    )
    conv_cache_b = torch.zeros_like(conv_cache_a)
    c_bt = torch.arange(c_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    c_slots = torch.arange(seqlen, dtype=torch.int64, device=device)
    positions = torch.arange(seqlen, dtype=torch.int64, device=device)
    seq_idx = torch.zeros(seqlen, dtype=torch.int32, device=device)
    qstart = torch.zeros(seqlen, dtype=torch.int32, device=device)

    k_in = torch.randn(seqlen, h_kv * hd, dtype=torch.float16, device=device) * 0.5
    v_in = torch.randn(seqlen, h_kv * hd, dtype=torch.float16, device=device) * 0.5
    kw = torch.randn(4, h_kv * hd, dtype=torch.float16, device=device) * 0.1
    vw = torch.randn(4, h_kv * hd, dtype=torch.float16, device=device) * 0.1
    k_dyn = torch.randn(seqlen, h_kv * 4, dtype=torch.float16, device=device) * 0.05
    v_dyn = torch.randn(seqlen, h_kv * 4, dtype=torch.float16, device=device) * 0.05

    # Run production kv_conv_prologue into FP8 KV and FP16 KV
    da1.kv_conv_prologue(
        k_in,
        v_in,
        kw,
        vw,
        k_dyn,
        v_dyn,
        conv_cache_a,
        positions,
        c_bt,
        seq_idx,
        c_slots,
        qstart,
        kv_fp8[..., :hd],
        kv_fp8[..., hd:],
        kv_slots,
        clip_threshold=10.0,
        norm_eps=1e-6,
    )
    da1.kv_conv_prologue(
        k_in,
        v_in,
        kw,
        vw,
        k_dyn,
        v_dyn,
        conv_cache_b,
        positions,
        c_bt,
        seq_idx,
        c_slots,
        qstart,
        kv_fp16[..., :hd],
        kv_fp16[..., hd:],
        kv_slots,
        clip_threshold=10.0,
        norm_eps=1e-6,
    )
    torch.accelerator.synchronize()

    # 1. Verify untouched sentinel pages and tail slots in page 0 are intact
    for sp in sentinel_pages:
        assert bool((kv_fp8_u8[sp] == sentinel_byte).all().item())
    assert bool(
        (kv_fp8_u8[phys_pages[-1], seqlen % page :] == sentinel_byte).all().item()
    )

    # 2. Verify written FP8 bytes match FP16 reference quantized to E4M3FN
    kv_deq = torch.zeros_like(kv_fp16)
    for i, s in enumerate(slot_list):
        blk, off = s // page, s % page
        kv_deq[blk, off] = kv_fp8[blk, off].to(torch.float16)
        ref_u8 = kv_fp16[blk, off].to(torch.float8_e4m3fn).view(torch.uint8)
        # Allow <= 1 ULP for FP32->E4M3FN vs FP32->FP16->E4M3FN double rounding.
        diff = (kv_fp8_u8[blk, off].to(torch.int16) - ref_u8.to(torch.int16)).abs()
        assert int(diff.max().item()) <= 1

    # 3. Read back through prefill_attention and decode_attention (TQ=1, 2, 4)
    bt = torch.tensor([phys_pages], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seqlen], dtype=torch.int32, device=device)
    rel_proj = torch.randn(16, 1024, dtype=torch.float16, device=device) * 0.1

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


def test_fp8_decode_split_policy_and_override() -> None:
    """FP8 global decode defaults to 108/432, FP16 keeps 64/256, and explicit
    INK_ATTN_GLOBAL_SPLITS / INK_ATTN_GLOBAL_CTAS overrides always apply."""
    import os
    import subprocess
    import sys

    from vllm.models.inkling2.sm70.ops.decode_attention import plan_decode_splits

    # Default process (no env overrides): FP16 untouched, FP8 uses 108/432.
    assert plan_decode_splits(False, 1, 4, 1, is_fp8_kv=False) == 64
    assert plan_decode_splits(False, 2, 4, 1, is_fp8_kv=False) == 32
    assert plan_decode_splits(False, 4, 4, 1, is_fp8_kv=False) == 16
    assert plan_decode_splits(False, 1, 4, 1, is_fp8_kv=True) == 108
    assert plan_decode_splits(False, 2, 4, 1, is_fp8_kv=True) == 54
    assert plan_decode_splits(False, 4, 4, 1, is_fp8_kv=True) == 27
    # Local sliding-window layers stay unaffected.
    assert plan_decode_splits(True, 1, 4, 1, is_fp8_kv=True) == plan_decode_splits(
        True, 1, 4, 1, is_fp8_kv=False
    )

    # Explicit env override must fall back cleanly to 64/256 for FP8 too.
    env = os.environ.copy()
    env["INK_ATTN_GLOBAL_SPLITS"] = "64"
    env["INK_ATTN_GLOBAL_CTAS"] = "256"
    code = (
        "from vllm.models.inkling2.sm70.ops.decode_attention import plan_decode_splits;"
        "assert plan_decode_splits(False, 1, 4, 1, is_fp8_kv=True) == 64;"
        "assert plan_decode_splits(False, 4, 4, 1, is_fp8_kv=True) == 16;"
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_fp8_verify_partial_rejection_rollback_and_next_commit() -> None:
    """Exercise multi-token DSpark verify (max_query_len=8, ntg=2) over production
    FP8 KV writes, simulate partial rejection + KV slot rollback/overwrite, and
    verify exact 0.0 parity on the next committed decode step."""
    from vllm.models.inkling2.sm70.ops import decode_attention as da1

    torch.manual_seed(77)
    device = "cuda:0"
    bs = 64
    h_kv = 2
    h_q = 6
    hd = 128
    d_rel = 16
    ext = 1024
    base_len = 61  # crosses 63/64 page boundary during the 8-token verify step
    verify_len = 8  # 1 anchor + 7 draft tokens -> ntg=2 (2x TQ=4)
    accepted = 3  # force partial rejection of the last 5 draft tokens

    phys_pages = [3, 1]
    kv_fp8 = torch.zeros((5, bs, h_kv, 2 * hd), dtype=torch.float8_e4m3fn, device=device)
    conv_cache = torch.zeros((40, 4, h_kv, 2 * hd), dtype=torch.float16, device=device)
    k_w = torch.randn(h_kv * hd, 4, dtype=torch.float16, device=device) * 0.2
    v_w = torch.randn(h_kv * hd, 4, dtype=torch.float16, device=device) * 0.2
    conv_bt = torch.arange(40, dtype=torch.int32, device=device).view(1, 40)
    kv_bt = torch.tensor([phys_pages], dtype=torch.int32, device=device)

    def _slot_map(start: int, length: int) -> torch.Tensor:
        return torch.tensor(
            [phys_pages[pos // bs] * bs + (pos % bs) for pos in range(start, start + length)],
            dtype=torch.int64,
            device=device,
        )

    def _write_tokens(start: int, length: int) -> None:
        k_in = torch.randn(length, h_kv * hd, dtype=torch.float16, device=device)
        v_in = torch.randn(length, h_kv * hd, dtype=torch.float16, device=device)
        pos = torch.arange(start, start + length, dtype=torch.int64, device=device)
        da1.kv_conv_prologue(
            k_in,
            v_in,
            k_w,
            v_w,
            None,
            None,
            conv_cache,
            pos,
            conv_bt,
            torch.zeros(length, dtype=torch.int32, device=device),
            pos.clone(),
            torch.tensor([0], dtype=torch.int32, device=device),
            kv_fp8[..., :hd],
            kv_fp8[..., hd:],
            _slot_map(start, length),
            clip_threshold=10.0,
            norm_eps=1e-6,
        )

    q_scale = torch.ones(h_q, hd, dtype=torch.float16, device=device)
    r_scale = torch.ones(h_q, d_rel, dtype=torch.float16, device=device)
    rel_proj = torch.randn(d_rel, ext, dtype=torch.float16, device=device) * 0.1

    def _check_decode(nq: int, seq_len: int) -> None:
        kv_deq = kv_fp8.to(torch.float16)
        q = torch.randn(nq, h_q, hd, dtype=torch.float16, device=device)
        r = torch.randn(nq, h_q, d_rel, dtype=torch.float16, device=device)
        g = torch.randn(nq, h_q * hd, dtype=torch.float16, device=device)
        s = torch.randn(nq, h_q, dtype=torch.float16, device=device)
        tau = torch.ones(nq, dtype=torch.float32, device=device)
        cu_q = torch.tensor([0, nq], dtype=torch.int32, device=device)
        sl = torch.tensor([seq_len], dtype=torch.int32, device=device)
        o_fp8 = torch.empty(nq, h_q * hd, dtype=torch.float16, device=device)
        o_deq = torch.empty_like(o_fp8)
        for cache, out in ((kv_fp8, o_fp8), (kv_deq, o_deq)):
            da1.decode_attention(
                q,
                r,
                q_scale,
                r_scale,
                tau,
                rel_proj,
                cache,
                g,
                s,
                out,
                block_table=kv_bt,
                seq_lens=sl,
                cu_seqlens_q=cu_q,
                max_query_len=nq,
                num_actual_tokens=nq,
                softmax_scale=hd**-0.5,
                window=0,
                num_splits=8,
                qk_clip=10.0,
                rel_clip=10.0,
            )
        torch.accelerator.synchronize()
        assert (o_fp8 - o_deq).abs().max().item() == 0.0

    # 1. Prefill base prefix, then write & verify 8 speculative tokens (crossing 63/64).
    _write_tokens(0, base_len)
    _write_tokens(base_len, verify_len)
    _check_decode(verify_len, base_len + verify_len)

    # 2. Partial rejection: keep `accepted` tokens, roll back and overwrite rejected slots
    #    with a new 4-token verify batch, then run the next committed decode step.
    rollback_pos = base_len + accepted
    _write_tokens(rollback_pos, 4)
    _check_decode(4, rollback_pos + 4)
    _write_tokens(rollback_pos + 4, 1)
    _check_decode(1, rollback_pos + 5)
