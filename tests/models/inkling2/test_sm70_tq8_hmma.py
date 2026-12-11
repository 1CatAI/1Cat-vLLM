# SPDX-License-Identifier: Apache-2.0
"""Self-contained SM70 GPU regression suite for Inkling-2 TQ=8 HMMA (#1817):
- Malformed scale tensor boundary rejection
- FP8 & FP16 numerical parity vs stock decode_attention across nq in {3, 5, 8}
- Successive varying-shape replays with poisoned output/partial scratch
"""

from __future__ import annotations

import math
import os

import pytest
import torch

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required"
)


def _make_inputs(
    nq: int,
    seqlen: int,
    hkv: int,
    fp8: bool,
    seed: int,
    device: str = "cuda:0",
):
    torch.manual_seed(seed)
    hq, d, d_rel, bs = 3 * hkv, 128, 16, 16
    num_pages = (seqlen + bs - 1) // bs + 2
    q = (
        torch.randn((nq, hq, d), dtype=torch.float16, device=device) * 0.25
    ).contiguous()
    r = (
        torch.randn((nq, hq, d_rel), dtype=torch.float16, device=device) * 0.25
    ).contiguous()
    q_scale = torch.ones((hq, d), dtype=torch.float16, device=device)
    r_scale = torch.ones((hq, d_rel), dtype=torch.float16, device=device)
    rel_proj = (
        torch.randn((d_rel, d_rel), dtype=torch.float16, device=device) * 0.1
    ).contiguous()
    kv_fp16 = (
        torch.randn((num_pages, bs, hkv, 2 * d), dtype=torch.float16, device=device)
        * 0.3
    ).clamp(-2, 2)
    kv = kv_fp16.to(torch.float8_e4m3fn) if fp8 else kv_fp16.contiguous()
    bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    sl = torch.tensor([seqlen], dtype=torch.int32, device=device)
    cu = torch.tensor([0, nq], dtype=torch.int32, device=device)
    gate = torch.zeros((nq, hq * d), dtype=torch.float16, device=device)
    sinks = torch.zeros((hq, 1), dtype=torch.float32, device=device)
    return q, r, q_scale, r_scale, rel_proj, kv, bt, sl, cu, gate, sinks


def test_tq8_hmma_rejects_malformed_q_scale_shape():
    from vllm.models.inkling2.sm70.ops.tq8_hmma import get_tq8_hmma_ext

    ext = get_tq8_hmma_ext()
    device = "cuda:0"
    hq, hkv, d, d_rel, nq = 12, 4, 128, 16, 5
    q = torch.randn((nq, hq, d), dtype=torch.float16, device=device)
    r = torch.randn((nq, hq, d_rel), dtype=torch.float16, device=device)
    bad_qs = torch.ones((nq, hq), dtype=torch.float16, device=device)
    rs = torch.ones((hq, d_rel), dtype=torch.float16, device=device)
    rel_proj = torch.zeros((d_rel, d_rel), dtype=torch.float16, device=device)
    kv = torch.zeros((4, 16, hkv, 2 * d), dtype=torch.uint8, device=device)
    bt = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    sl = torch.tensor([32], dtype=torch.int32, device=device)
    cu = torch.tensor([0, nq], dtype=torch.int32, device=device)
    gate = torch.zeros((nq, hq * d), dtype=torch.float16, device=device)
    sinks = torch.zeros((hq,), dtype=torch.float16, device=device)
    out = torch.empty((nq, hq * d), dtype=torch.float16, device=device)
    op = torch.empty((4, nq, hq, d), dtype=torch.float32, device=device)
    lp = torch.empty((4, nq, hq), dtype=torch.float32, device=device)
    cnt = torch.zeros((1, hkv), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="q_scale must be contiguous CUDA fp16"):
        ext.tq8_hmma_cuda(
            q,
            r,
            bad_qs,
            rs,
            None,
            rel_proj,
            kv,
            bt,
            sl,
            cu,
            gate,
            sinks,
            out,
            op,
            lp,
            cnt,
            1,
            4,
            0,
            1.0 / math.sqrt(d),
            1e6,
            1e6,
            1e-6,
        )


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("nq", [3, 5, 8])
def test_tq8_hmma_numerical_parity_vs_decode_attention(fp8: bool, nq: int, monkeypatch):
    import vllm.models.inkling2.sm70.ops.decode_attention as dec_mod

    q, r, qs, rs, rp, kv, bt, sl, cu, gate, sinks = _make_inputs(
        nq=nq, seqlen=4096, hkv=4, fp8=fp8, seed=100 + nq + (10 if fp8 else 0)
    )
    out_hmma = torch.full(
        (nq, q.shape[1] * 128), float("nan"), dtype=torch.float16, device="cuda:0"
    )
    out_ref = torch.empty_like(out_hmma)
    kwargs = dict(
        block_table=bt,
        seq_lens=sl,
        cu_seqlens_q=cu,
        max_query_len=nq,
        num_actual_tokens=nq,
        softmax_scale=1.0 / math.sqrt(128),
        window=0,
        num_splits=32,
        qk_clip=1e6,
        rel_clip=1e6,
        eps=1e-6,
    )
    monkeypatch.setattr(dec_mod, "_USE_TQ8_HMMA", True)
    dec_mod.decode_attention(
        q, r, qs, rs, None, rp, kv, gate, sinks, out_hmma, **kwargs
    )
    monkeypatch.setattr(dec_mod, "_USE_TQ8_HMMA", False)
    dec_mod.decode_attention(q, r, qs, rs, None, rp, kv, gate, sinks, out_ref, **kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out_hmma).all()
    assert (out_hmma - out_ref).abs().max().item() < 5e-3


def test_tq8_hmma_successive_replays_no_scratch_leak(monkeypatch):
    import vllm.models.inkling2.sm70.ops.decode_attention as dec_mod

    for nq, seqlen in [(8, 4096), (3, 1024), (7, 2048), (5, 4096)]:
        q, r, qs, rs, rp, kv, bt, sl, cu, gate, sinks = _make_inputs(
            nq=nq, seqlen=seqlen, hkv=2, fp8=True, seed=500 + nq
        )
        out_hmma = torch.full(
            (nq, q.shape[1] * 128), float("nan"), dtype=torch.float16, device="cuda:0"
        )
        out_ref = torch.empty_like(out_hmma)
        kwargs = dict(
            block_table=bt,
            seq_lens=sl,
            cu_seqlens_q=cu,
            max_query_len=nq,
            num_actual_tokens=nq,
            softmax_scale=1.0 / math.sqrt(128),
            window=0,
            num_splits=16,
            qk_clip=1e6,
            rel_clip=1e6,
            eps=1e-6,
        )
        monkeypatch.setattr(dec_mod, "_USE_TQ8_HMMA", True)
        dec_mod.decode_attention(
            q, r, qs, rs, None, rp, kv, gate, sinks, out_hmma, **kwargs
        )
        monkeypatch.setattr(dec_mod, "_USE_TQ8_HMMA", False)
        dec_mod.decode_attention(
            q, r, qs, rs, None, rp, kv, gate, sinks, out_ref, **kwargs
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_hmma).all()
        assert (out_hmma - out_ref).abs().max().item() < 5e-3
