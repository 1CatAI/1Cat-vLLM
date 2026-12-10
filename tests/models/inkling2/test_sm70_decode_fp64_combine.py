# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Behavioral SM70 GPU tests for Inkling2 FP64 split-KV decode combine."""

import pytest
import torch

from vllm.models.inkling2.sm70.ops import decode_attention
from vllm.platforms import current_platform

_cap = current_platform.get_device_capability() if current_platform.is_cuda() else None
requires_sm70 = pytest.mark.skipif(
    _cap is None or (_cap.major, _cap.minor) != (7, 0),
    reason="Inkling2 SM70 FP64 split-KV combine test requires a Volta (SM70) GPU",
)


def _fp64_attention_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    """Exact FP64 host/device reference for zero-rel-bias full decode attention."""
    tq, hq, hd = q.shape
    hkv = kv.shape[2]
    g = hq // hkv
    kv_flat = kv.reshape(-1, hkv, 2, hd)[:seq_len]
    k = kv_flat[:, :, 0, :].to(torch.float64)  # [L, Hkv, HD]
    v = kv_flat[:, :, 1, :].to(torch.float64)  # [L, Hkv, HD]
    qf = q.to(torch.float64)  # [TQ, Hq, HD]
    scale = hd**-0.5

    out = torch.empty((tq, hq, hd), dtype=torch.float64, device=q.device)
    for h in range(hq):
        kh = k[:, h // g, :]  # [L, HD]
        vh = v[:, h // g, :]  # [L, HD]
        scores = (qf[:, h, :] @ kh.T) * scale  # [TQ, L]
        if tq > 1:
            q_pos = torch.arange(seq_len - tq, seq_len, device=q.device)[:, None]
            k_pos = torch.arange(seq_len, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        m = scores.max(dim=-1, keepdim=True).values
        exps = torch.exp(scores - m)
        den = exps.sum(dim=-1, keepdim=True)
        o = (exps @ vh) / den
        lse = m + torch.log(den)
        y = o * torch.sigmoid(gate[:, h, :].to(torch.float64))
        y = y * torch.sigmoid(lse - sinks[:, h : h + 1].to(torch.float64))
        out[:, h, :] = y
    return out.to(torch.float16)


@requires_sm70
@pytest.mark.parametrize("tq", [1, 2, 4])
def test_sm70_fp64_splitkv_combine_multi_split_accuracy(tq: int) -> None:
    """Verify SM70 decode with S=64 and S=108 splits matches FP64 reference
    across query widths TQ=1, 2, 4 with uneven attention weights."""
    device = torch.device("cuda:0")
    torch.manual_seed(1234 + tq)

    hkv, hq, hd, ps, rel_e = 4, 12, 128, 32, 64
    seq_len = 8192
    num_blocks = seq_len // ps

    q = torch.randn((tq, hq, hd), dtype=torch.float16, device=device) * 0.5
    r = torch.zeros_like(q)
    q_scale = torch.ones((hq, hd), dtype=torch.float16, device=device)
    r_scale = torch.zeros((hq, hd), dtype=torch.float16, device=device)
    rel_proj = torch.zeros((hq, rel_e), dtype=torch.float16, device=device)
    kv = torch.randn((num_blocks, ps, hkv, 2, hd), dtype=torch.float16, device=device)
    # Inject uneven spike keys so a few splits dominate while dozens contribute tails
    kv[3, 5, :, 0, :] *= 4.0
    kv[197, 11, :, 0, :] *= 4.0
    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, tq], dtype=torch.int32, device=device)
    gate = torch.randn((tq, hq, hd), dtype=torch.float16, device=device)
    sinks = torch.zeros((tq, hq), dtype=torch.float16, device=device)

    ref = _fp64_attention_reference(q, kv, gate, sinks, seq_len)
    mod = decode_attention._ext()

    outs = {}
    for splits in (64, 108):
        out = torch.empty((tq, hq, hd), dtype=torch.float16, device=device)
        o_part = torch.empty((splits, tq, hq, hd), dtype=torch.float32, device=device)
        lse_part = torch.empty((splits, tq, hq), dtype=torch.float32, device=device)
        counters = torch.zeros((1, hkv, 1), dtype=torch.int32, device=device)
        mod.decode_attention_cuda(
            q,
            r,
            q_scale,
            r_scale,
            None,
            rel_proj,
            kv,
            bt,
            seq_lens,
            cu_q,
            gate,
            sinks,
            out,
            o_part,
            lse_part,
            counters,
            1,
            tq,
            splits,
            0,
            hd**-0.5,
            1e6,
            1e6,
            1e-6,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        max_err = (out.float() - ref.float()).abs().max().item()
        assert max_err < 2e-3, f"TQ={tq} S={splits}: max_err={max_err}"
        outs[splits] = out

    split_diff = (outs[64].float() - outs[108].float()).abs().max().item()
    assert split_diff < 1e-3, f"TQ={tq}: S=64 vs S=108 diff={split_diff}"


@requires_sm70
def test_sm70_fp64_splitkv_combine_signed_cancellation_regression() -> None:
    """Discriminating regression test: goes RED on FP32 combine, GREEN on FP64 combine.

    Uses uniform attention (k=0 -> equal split weights) across S=64 full splits
    (256 blocks = 8192 tokens, 4 tiles per split) with large cancelling values
    (+32768 in split 0, -32768 in split 63) and small same-sign residuals (+0.001)
    across splits 1..62. In FP32, o_part[0] (= +32768.0, 0.5 ULP = 0.00195 > 0.001)
    annihilates all 62 middle splits to 0.0 (max_err=4.84e-4), whereas FP64
    accumulation preserves the exact residual (max_err=0.0).
    """
    device = torch.device("cuda:0")
    hkv, hq, hd, ps, rel_e = 4, 12, 128, 32, 64
    splits = 64
    num_blocks = (
        splits * 4
    )  # 256 blocks = 8192 tokens -> 64 full splits (4 tiles/split)
    seq_len = num_blocks * ps

    q = torch.zeros((1, hq, hd), dtype=torch.float16, device=device)
    r = torch.zeros_like(q)
    q_scale = torch.ones((hq, hd), dtype=torch.float16, device=device)
    r_scale = torch.zeros((hq, hd), dtype=torch.float16, device=device)
    rel_proj = torch.zeros((hq, rel_e), dtype=torch.float16, device=device)

    kv = torch.zeros((num_blocks, ps, hkv, 2, hd), dtype=torch.float16, device=device)
    kv[0:4, :, :, 1, :] = 32768.0
    kv[4 : num_blocks - 4, :, :, 1, :] = 0.001
    kv[num_blocks - 4 : num_blocks, :, :, 1, :] = -32768.0

    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    gate = torch.zeros((1, hq, hd), dtype=torch.float16, device=device)
    sinks = torch.full((1, hq), -20.0, dtype=torch.float16, device=device)

    ref = _fp64_attention_reference(q, kv, gate, sinks, seq_len)
    mod = decode_attention._ext()

    out = torch.empty((1, hq, hd), dtype=torch.float16, device=device)
    o_part = torch.empty((splits, 1, hq, hd), dtype=torch.float32, device=device)
    lse_part = torch.empty((splits, 1, hq), dtype=torch.float32, device=device)
    counters = torch.zeros((1, hkv, 1), dtype=torch.int32, device=device)
    mod.decode_attention_cuda(
        q,
        r,
        q_scale,
        r_scale,
        None,
        rel_proj,
        kv,
        bt,
        seq_lens,
        cu_q,
        gate,
        sinks,
        out,
        o_part,
        lse_part,
        counters,
        1,
        1,
        splits,
        0,
        hd**-0.5,
        1e6,
        1e6,
        1e-6,
    )
    torch.cuda.synchronize()

    # Exact FP64 ref ~ 0.5 * 0.00096875 = 0.000484375; FP32 combine loses it to 0.0!
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err < 1e-5, f"Signed cancellation lost residual: max_err={max_err}"
