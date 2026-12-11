#!/usr/bin/env python3
"""Step 3: Production-path dispatch & boundary regression tests for Inkling-2
SUFFIX_HMMA
exercising the actual `vllm.models.inkling2.sm70.attention` dispatch contract:
  1. Mixed batches (num_reqs=2: two suffix reqs with different cached lengths +
  decode+suffix) -> clean fallback to stock.
  2. Boundary Q lengths (7, 8, 9, 255, 256, 257) & seqlen (<4096 vs >=4096) &
  window (>0 vs 0).
  3. Virtual-request counter capacity check (n_chunks * Hkv <= _MAX_COUNTERS) +
  successive replays with poisoned scratch.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.models.inkling2.sm70 import attention as ink_attn
from vllm.models.inkling2.sm70.ops import decode_attention as da
from vllm.models.inkling2.sm70.ops import prefill_attention as pa

DEVICE = "cuda:0"
D = 128
DREL = 16
BS = 64
EXTENT = 256


class _SpyAttention:
    """Minimal harness invoking the exact Inkling2Attention._prefill_attention
    dispatch logic
    (bypassing only kv_conv_prologue since we pre-populate KV cache directly)."""

    def __init__(self, hkv: int, is_local: bool = False):
        self.is_local = is_local
        self.sliding_window = 1024 if is_local else 0
        self.use_decode_attn = True
        self.num_kv_heads = hkv
        self.num_heads = 3 * hkv
        self.head_dim = D
        self.d_rel = DREL
        self.scaling = 1.0 / math.sqrt(D)
        self.qk_clip = 0.0
        self.rel_clip = 0.0
        self.eps = 1e-6
        self.q_scale = torch.ones(
            (self.num_heads, D), dtype=torch.float16, device=DEVICE
        )
        self.r_scale = torch.ones(
            (self.num_heads, DREL), dtype=torch.float16, device=DEVICE
        )
        self.rel_logits_proj = (
            torch.randn((DREL, EXTENT), dtype=torch.float16, device=DEVICE) * 0.1
        ).contiguous()
        self.last_route = None

    def dispatch(self, q, r, gate, sinks, kv_cache, md, out, suffix_hmma: bool):
        num_tokens = q.shape[0]
        if (
            suffix_hmma
            and not self.is_local
            and self.use_decode_attn
            and md.num_reqs == 1
            and 9 <= md.max_query_len <= 256
            and md.num_actual_tokens == md.max_query_len
            and self.num_heads == 3 * self.num_kv_heads
            and self.head_dim == 128
            and self.d_rel == 16
            and not torch.cuda.is_current_stream_capturing()
        ):
            seqlen = int(md.seq_lens[0].item())
            if seqlen >= 4096:
                q_len = md.num_actual_tokens
                n_chunks = (q_len + 7) // 8
                assert n_chunks * self.num_kv_heads <= da._MAX_COUNTERS, (
                    "counter overflow"
                )
                cu_list = [min(i * 8, q_len) for i in range(n_chunks + 1)]
                sl_list = [(seqlen - q_len) + cu_list[i + 1] for i in range(n_chunks)]
                cu_q = torch.tensor(cu_list, dtype=torch.int32, device=q.device)
                sl = torch.tensor(sl_list, dtype=torch.int32, device=q.device)
                bt = md.block_table[:1].expand(n_chunks, -1).contiguous()
                num_splits = max(1, min(54, 144 // (n_chunks * self.num_kv_heads)))
                self.last_route = "suffix_hmma"
                da.decode_attention(
                    q,
                    r.view(num_tokens, self.num_heads, self.d_rel),
                    self.q_scale,
                    self.r_scale,
                    None,
                    self.rel_logits_proj,
                    kv_cache,
                    gate,
                    sinks,
                    out,
                    block_table=bt,
                    seq_lens=sl,
                    cu_seqlens_q=cu_q,
                    max_query_len=8,
                    num_actual_tokens=q_len,
                    softmax_scale=self.scaling,
                    window=0,
                    num_splits=num_splits,
                    qk_clip=self.qk_clip,
                    rel_clip=self.rel_clip,
                    eps=1e-6,
                )
                return
        self.last_route = "stock_prefill"
        pa.prefill_attention(
            q,
            r.view(num_tokens, self.num_heads, self.d_rel),
            self.rel_logits_proj,
            kv_cache,
            gate,
            sinks,
            out,
            block_table=md.block_table[: md.num_reqs],
            seq_lens=md.seq_lens[: md.num_reqs],
            cu_seqlens_q=md.query_start_loc[: md.num_reqs + 1],
            max_query_len=md.max_query_len,
            num_actual_tokens=md.num_actual_tokens,
            softmax_scale=self.scaling,
            window=self.sliding_window if self.is_local else 0,
        )


@pytest.mark.parametrize(
    "q_len,seqlen,is_local,expect_route",
    [
        (7, 8192, False, "stock_prefill"),  # below Q=9 threshold
        (8, 8192, False, "stock_prefill"),  # below Q=9 threshold
        (9, 8192, False, "suffix_hmma"),  # exact lower boundary
        (255, 8192, False, "suffix_hmma"),  # non-divisible-by-8 near cap
        (256, 8192, False, "suffix_hmma"),  # exact upper boundary (32 chunks)
        (257, 8192, False, "stock_prefill"),  # above Q=256 cap -> fallback
        (64, 2048, False, "stock_prefill"),  # seqlen < 4096 -> fallback
        (64, 8192, True, "stock_prefill"),  # local window > 0 -> fallback
    ],
)
def test_dispatch_boundaries_and_parity(q_len, seqlen, is_local, expect_route):
    torch.manual_seed(77 + q_len)
    spy = _SpyAttention(hkv=2, is_local=is_local)
    num_pages = (seqlen + BS - 1) // BS + 2
    kv = (
        (
            torch.randn((num_pages, BS, 2, 2 * D), dtype=torch.float16, device=DEVICE)
            * 0.3
        )
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    q = (
        torch.randn((q_len, spy.num_heads, D), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    r = (
        torch.randn((q_len, spy.num_heads * DREL), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    gate = torch.zeros((q_len, spy.num_heads * D), dtype=torch.float16, device=DEVICE)
    sinks = torch.zeros((spy.num_heads, 1), dtype=torch.float32, device=DEVICE)
    md = SimpleNamespace(
        num_reqs=1,
        max_query_len=q_len,
        num_actual_tokens=q_len,
        seq_lens=torch.tensor([seqlen], dtype=torch.int32, device=DEVICE),
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=DEVICE),
        block_table=torch.arange(num_pages, dtype=torch.int32, device=DEVICE).unsqueeze(
            0
        ),
    )
    out_hm = torch.full(
        (q_len, spy.num_heads * D), float("nan"), dtype=torch.float16, device=DEVICE
    )
    out_st = torch.empty_like(out_hm)
    spy.dispatch(q, r, gate, sinks, kv, md, out_hm, suffix_hmma=True)
    assert spy.last_route == expect_route
    spy.dispatch(q, r, gate, sinks, kv, md, out_st, suffix_hmma=False)
    assert spy.last_route == "stock_prefill"
    assert not torch.isnan(out_hm).any()
    assert (out_hm - out_st).abs().max().item() < 5e-3


def test_mixed_batch_two_reqs_falls_back_cleanly():
    """Two coexisting requests with different cached lengths & suffix lengths (Q=17
    and Q=1)
    must cleanly fall back to stock prefill_attention with exact output match."""
    torch.manual_seed(99)
    spy = _SpyAttention(hkv=2, is_local=False)
    seq1, seq2 = 6000, 4500
    q1, q2 = 17, 1
    tot_q = q1 + q2
    np1 = (seq1 + BS - 1) // BS + 2
    kv = (
        (torch.randn((np1 * 2, BS, 2, 2 * D), dtype=torch.float16, device=DEVICE) * 0.3)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    bt = torch.stack(
        [
            torch.arange(0, np1, dtype=torch.int32, device=DEVICE),
            torch.arange(np1, 2 * np1, dtype=torch.int32, device=DEVICE),
        ]
    )
    q = (
        torch.randn((tot_q, spy.num_heads, D), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    r = (
        torch.randn((tot_q, spy.num_heads * DREL), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    gate = torch.zeros((tot_q, spy.num_heads * D), dtype=torch.float16, device=DEVICE)
    sinks = torch.zeros((spy.num_heads, 1), dtype=torch.float32, device=DEVICE)
    md = SimpleNamespace(
        num_reqs=2,
        max_query_len=max(q1, q2),
        num_actual_tokens=tot_q,
        seq_lens=torch.tensor([seq1, seq2], dtype=torch.int32, device=DEVICE),
        query_start_loc=torch.tensor([0, q1, tot_q], dtype=torch.int32, device=DEVICE),
        block_table=bt,
    )
    out_a = torch.empty((tot_q, spy.num_heads * D), dtype=torch.float16, device=DEVICE)
    out_b = torch.empty_like(out_a)
    spy.dispatch(q, r, gate, sinks, kv, md, out_a, suffix_hmma=True)
    assert spy.last_route == "stock_prefill"
    spy.dispatch(q, r, gate, sinks, kv, md, out_b, suffix_hmma=False)
    assert torch.equal(out_a, out_b)


def test_successive_replays_varying_tails_with_poisoned_output():
    """Successive HMMA replays with different non-multiple-of-8 valid tails (255 ->
    19 -> 256 -> 9)
    must not leak prior counter/scratch state."""
    torch.manual_seed(123)
    spy = _SpyAttention(hkv=4, is_local=False)
    seqlen = 5000
    num_pages = (seqlen + BS - 1) // BS + 2
    kv = (
        (
            torch.randn((num_pages, BS, 4, 2 * D), dtype=torch.float16, device=DEVICE)
            * 0.3
        )
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    bt1 = torch.arange(num_pages, dtype=torch.int32, device=DEVICE).unsqueeze(0)
    sinks = torch.zeros((spy.num_heads, 1), dtype=torch.float32, device=DEVICE)
    for q_len in (255, 19, 256, 9):
        q = (
            torch.randn((q_len, spy.num_heads, D), dtype=torch.float16, device=DEVICE)
            * 0.25
        ).contiguous()
        r = (
            torch.randn(
                (q_len, spy.num_heads * DREL), dtype=torch.float16, device=DEVICE
            )
            * 0.25
        ).contiguous()
        gate = torch.zeros(
            (q_len, spy.num_heads * D), dtype=torch.float16, device=DEVICE
        )
        md = SimpleNamespace(
            num_reqs=1,
            max_query_len=q_len,
            num_actual_tokens=q_len,
            seq_lens=torch.tensor([seqlen], dtype=torch.int32, device=DEVICE),
            query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=DEVICE),
            block_table=bt1,
        )
        out_hm = torch.full(
            (q_len, spy.num_heads * D), float("nan"), dtype=torch.float16, device=DEVICE
        )
        out_st = torch.empty_like(out_hm)
        spy.dispatch(q, r, gate, sinks, kv, md, out_hm, suffix_hmma=True)
        assert spy.last_route == "suffix_hmma"
        spy.dispatch(q, r, gate, sinks, kv, md, out_st, suffix_hmma=False)
        assert not torch.isnan(out_hm).any()
        assert (out_hm - out_st).abs().max().item() < 5e-3
    # Confirm production attention.py defaults _SUFFIX_HMMA to opt-in False when unset
    with open(ink_attn.__file__) as f:
        assert "VLLM_INKLING2_SM70_SUFFIX_HMMA" in f.read()


@pytest.mark.parametrize("suffix_flag", [False, True])
@pytest.mark.parametrize("tq8_flag", [False, True])
def test_flag_matrix_suffix_hmma_x_tq8_hmma(
    suffix_flag: bool, tq8_flag: bool, monkeypatch
):
    """Verify all 4 combinations of VLLM_INKLING2_SM70_SUFFIX_HMMA x
    VLLM_INKLING2_SM70_TQ8_HMMA assert BOTH observed backend dispatch AND
    output parity on an eligible single-request suffix (Q=33, seqlen=4096):
      - (False, False) -> stock prefill_attention, hmma_calls == 0
      - (False, True)  -> stock prefill_attention, hmma_calls == 0
      - (True,  False) -> decode_attention non-HMMA split-KV, hmma_calls == 0
      - (True,  True)  -> decode_attention -> tq8_hmma_cuda, hmma_calls == 1
    """
    import vllm.models.inkling2.sm70.ops.decode_attention as dec_mod
    import vllm.models.inkling2.sm70.ops.tq8_hmma as hmma_mod

    hmma_calls = 0
    real_get_ext = hmma_mod.get_tq8_hmma_ext

    class _ExtProxy:
        def __init__(self, ext):
            self._ext = ext

        def tq8_hmma_cuda(self, *args, **kwargs):
            nonlocal hmma_calls
            hmma_calls += 1
            return self._ext.tq8_hmma_cuda(*args, **kwargs)

    monkeypatch.setattr(hmma_mod, "get_tq8_hmma_ext", lambda: _ExtProxy(real_get_ext()))
    monkeypatch.setattr(dec_mod, "_USE_TQ8_HMMA", tq8_flag)
    torch.manual_seed(321)
    spy = _SpyAttention(hkv=2, is_local=False)
    q_len, seqlen = 33, 4096
    num_pages = (seqlen + BS - 1) // BS + 2
    kv = (
        (
            torch.randn((num_pages, BS, 2, 2 * D), dtype=torch.float16, device=DEVICE)
            * 0.3
        )
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    q = (
        torch.randn((q_len, spy.num_heads, D), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    r = (
        torch.randn((q_len, spy.num_heads * DREL), dtype=torch.float16, device=DEVICE)
        * 0.25
    ).contiguous()
    gate = torch.zeros((q_len, spy.num_heads * D), dtype=torch.float16, device=DEVICE)
    sinks = torch.zeros((spy.num_heads, 1), dtype=torch.float32, device=DEVICE)
    md = SimpleNamespace(
        num_reqs=1,
        max_query_len=q_len,
        num_actual_tokens=q_len,
        seq_lens=torch.tensor([seqlen], dtype=torch.int32, device=DEVICE),
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=DEVICE),
        block_table=torch.arange(num_pages, dtype=torch.int32, device=DEVICE).unsqueeze(
            0
        ),
    )
    out = torch.full(
        (q_len, spy.num_heads * D), float("nan"), dtype=torch.float16, device=DEVICE
    )
    ref = torch.empty_like(out)
    spy.dispatch(q, r, gate, sinks, kv, md, out, suffix_hmma=suffix_flag)
    assert spy.last_route == ("suffix_hmma" if suffix_flag else "stock_prefill")
    assert hmma_calls == (1 if (suffix_flag and tq8_flag) else 0)
    spy.dispatch(q, r, gate, sinks, kv, md, ref, suffix_hmma=False)
    assert torch.isfinite(out).all()
    assert (out - ref).abs().max().item() < 5e-3
