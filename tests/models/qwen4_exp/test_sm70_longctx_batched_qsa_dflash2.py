# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for SM70 long-context (8K-256K) & batched (B=1..8) QSA
direct-union Top-512 + Tensor-Core H1 and G=4 head-grouped DFlash2 paged GQA."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.attention import sm70_dflash2_qk_rope
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_shared_key


class _FakeCudaTensor(torch.Tensor):
    """Lightweight CPU-backed Tensor wrapper reporting is_cuda=True for admission."""

    @staticmethod
    def aligned_cpu(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        # Over-allocate by 16 bytes so storage_offset guarantees 16B alignment.
        numel = math.prod(shape)
        elem = torch.empty((), dtype=dtype).element_size()
        raw = torch.zeros(numel + 16 // max(1, elem), dtype=dtype)
        misalign = raw.data_ptr() % 16
        off = ((16 - misalign) % 16) // max(1, elem)
        view = raw[off : off + numel].view(shape)
        assert view.data_ptr() % 16 == 0
        return view

    @staticmethod
    def make(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return _FakeCudaTensor.aligned_cpu(shape, dtype).as_subclass(_FakeCudaTensor)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def test_batched_qsa_union_workspace_shapes_cpu():
    ws = qsa_shared_key._fused_topk_union_workspace(torch.device("cpu"))
    ws_umask, u_blocks, u_mask, u_count, ws_union_meta, scratch_out = ws
    assert ws_umask.shape == (8 * 16384,)
    assert u_blocks.shape == (8, 4224)
    assert u_mask.shape == (8, 4224)
    assert u_count.shape == (8,)
    assert ws_union_meta.shape == (8,)
    assert scratch_out.shape == (64, 512)


@pytest.mark.parametrize(
    ("b_reqs", "m_rows", "expected_ok", "expected_splits"),
    [
        (1, 1, True, 40),
        (1, 8, True, 40),
        (2, 16, True, 20),
        (3, 24, True, 13),
        (4, 32, True, 10),
        (8, 64, True, 5),
        # Non-divisible or out-of-range batch shapes must be rejected cleanly:
        (2, 15, False, 0),
        (2, 18, False, 0),
        (9, 72, False, 0),
    ],
)
def test_sm70_qsa_sparse_m8_batched_admission_and_splits_cpu(
    monkeypatch: pytest.MonkeyPatch,
    b_reqs: int,
    m_rows: int,
    expected_ok: bool,
    expected_splits: int,
):
    recorded: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    def _fake_op(
        q,
        kc,
        vc,
        u_blocks,
        u_mask,
        u_count,
        bt,
        pos,
        lens,
        out,
        gate,
        ws_o,
        ws_ml,
        splits=40,
    ):
        recorded.append((int(splits), tuple(ws_o.shape), tuple(ws_ml.shape)))

    monkeypatch.setattr(qsa_ops, "_SM70_QSA_SPARSE_M8_PROBED", True)
    monkeypatch.setattr(qsa_ops, "_SM70_QSA_SPARSE_M8_OP", _fake_op)

    hq = 4
    q = _FakeCudaTensor.make((max(1, m_rows), hq, 256), torch.float16)
    kc = _FakeCudaTensor.make((16, 64, 1, 256), torch.float16)
    vc = _FakeCudaTensor.make((16, 64, 1, 256), torch.float16)
    bt = _FakeCudaTensor.make((b_reqs, 16), torch.int32)
    pos = _FakeCudaTensor.make((max(1, m_rows),), torch.int64)
    lens = _FakeCudaTensor.make((b_reqs,), torch.int32)

    ok = qsa_ops.sm70_qsa_sparse_m8_supported(q, kc, vc, bt, pos, lens)
    assert ok is expected_ok

    if expected_ok:
        out = _FakeCudaTensor.make((m_rows, hq, 256), torch.float16)
        u_blocks = _FakeCudaTensor.make((b_reqs, 4224), torch.int32)
        u_mask = _FakeCudaTensor.make((b_reqs, 4224), torch.uint8)
        u_count = _FakeCudaTensor.make((b_reqs,), torch.int32)
        with (
            patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=0),
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            ran = qsa_ops.qsa_sparse_m8_w8_attention(
                q, kc, vc, u_blocks, u_mask, u_count, bt, pos, lens, out
            )
        assert ran is True
        assert len(recorded) == 1
        splits, ws_o_shape, ws_ml_shape = recorded[0]
        assert splits == expected_splits
        # HQ=4 * splits * B <= 160 single-wave budget across all B=1..8!
        assert b_reqs * hq * splits <= 160
        assert ws_o_shape == (b_reqs * hq * splits * 8 * 256,)
        assert ws_ml_shape == (b_reqs * hq * 8 * splits * 2,)


@pytest.mark.parametrize(
    ("num_seqs", "padded_rows"),
    [(1, 8), (2, 16), (3, 32), (4, 32), (8, 64)],
)
def test_dflash2_paged_gqa_m8_dispatches_batched_and_padded_cpu(
    monkeypatch: pytest.MonkeyPatch,
    num_seqs: int,
    padded_rows: int,
):
    assert sm70_dflash2_qk_rope._PAGED_GQA_M8_MAX_GROUP_SPLITS >= 2048
    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _fake_gqa_out(
        out,
        q,
        kc,
        vc,
        bt,
        sl,
        ws_o,
        ws_ml,
        scale,
        is_causal,
        win_l,
        win_r,
        splits,
    ):
        out.fill_(1.0)
        calls.append((tuple(q.shape), tuple(bt.shape), tuple(sl.shape)))

    monkeypatch.setattr(
        torch.ops._C, "sm70_dflash2_paged_gqa_m8_out", _fake_gqa_out, raising=False
    )

    q = _FakeCudaTensor.aligned_cpu((padded_rows, 512), torch.float16)
    k = _FakeCudaTensor.aligned_cpu((padded_rows, 128), torch.float16)
    v = _FakeCudaTensor.aligned_cpu((padded_rows, 128), torch.float16)
    out = _FakeCudaTensor.aligned_cpu((padded_rows, 512), torch.float16)
    out.fill_(7.0)
    kv_cache = _FakeCudaTensor.aligned_cpu((8, 2, 64, 1, 128), torch.float16)
    bt = _FakeCudaTensor.aligned_cpu((8, 8), torch.int32)
    sl = _FakeCudaTensor.aligned_cpu((num_seqs,), torch.int32)

    ws_o = _FakeCudaTensor.aligned_cpu((2048 * 8 * 128,), torch.float32)
    ws_ml = _FakeCudaTensor.aligned_cpu((2048 * 8 * 2,), torch.float32)
    monkeypatch.setattr(
        sm70_dflash2_qk_rope,
        "warm_paged_gqa_m8_workspace",
        lambda _dev: (ws_o, ws_ml),
    )

    attn_meta = SimpleNamespace(
        seq_lens=sl,
        block_table=bt,
        max_query_len=8,
        num_actual_tokens=8 * num_seqs,
        anchor_lens=None,
    )
    fallback_called = False

    def _fallback(*_a, **_kw):
        nonlocal fallback_called
        fallback_called = True

    layer = SimpleNamespace(sinks=None, impl=SimpleNamespace(forward=_fallback))
    with patch(
        "vllm.model_executor.layers.attention.attention.get_attention_context",
        return_value=(attn_meta, layer, kv_cache, None),
    ):
        sm70_dflash2_qk_rope.sm70_dflash2_paged_gqa_m8(
            q, k, v, out, 1.0 / math.sqrt(128), True, -1, -1, "layer.0"
        )

    assert not fallback_called
    assert calls == [((8 * num_seqs, 512), (num_seqs, 8), (num_seqs,))]
    assert torch.all(out[: 8 * num_seqs] == 1.0)
    if padded_rows > 8 * num_seqs:
        assert torch.all(out[8 * num_seqs :] == 0.0)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)),
    reason="SM70 GPU required",
)
@pytest.mark.parametrize("vis_cols", [512, 1024, 1025, 2048, 4096, 4097])
@pytest.mark.parametrize("all_negative_relu_zero", [False, True])
def test_sm70_qsa_topk_longctx_thresholds_and_zero_bin_exact(
    vis_cols: int,
    all_negative_relu_zero: bool,
):
    assert qsa_shared_key.load_operator()
    torch.manual_seed(1700 + vis_cols)
    rows = 8
    page_size = 64
    num_pages = (vis_cols + page_size - 1) // page_size + 1
    q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.float16)
    cache = torch.randn(
        num_pages, page_size, 1, 128, device="cuda", dtype=torch.float16
    )
    if all_negative_relu_zero:
        q.abs_().neg_()
        cache.abs_()
    table = torch.arange(num_pages, device="cuda", dtype=torch.int32)[None, :]
    requests = torch.zeros(rows, device="cuda", dtype=torch.int32)
    seq_len = vis_cols * 4
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) + (seq_len - rows)
    lengths = torch.tensor([seq_len], device="cuda", dtype=torch.int32)

    ref = qsa_ops.qsa_select_paged_tokens(
        q, cache, table, requests, positions, lengths, 2048, 4, shared_key_scoring=False
    )
    got = qsa_ops.qsa_select_paged_tokens(
        q, cache, table, requests, positions, lengths, 2048, 4, shared_key_scoring=True
    )
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)),
    reason="SM70 GPU required",
)
@pytest.mark.parametrize("b_reqs", [1, 2, 4, 8])
def test_sm70_qsa_batched_direct_union_and_h1_graph_exact(b_reqs: int):
    assert qsa_shared_key.load_operator()
    torch.manual_seed(4200 + b_reqs)
    m_rows = 8 * b_reqs
    hq = 4
    bs = 64
    blocks_per_req = 40  # 2560 tokens/req -> >2048 sparse regime
    total_blocks = b_reqs * blocks_per_req
    q_idx = torch.randn(m_rows, 4, 128, device="cuda", dtype=torch.float16)
    comp_cache = torch.randn(
        total_blocks, bs // 4, 1, 128, device="cuda", dtype=torch.float16
    )
    comp_bt = (
        torch.arange(total_blocks, device="cuda", dtype=torch.int32)
        .view(b_reqs, blocks_per_req)
        .contiguous()
    )
    q_main = torch.randn(m_rows, hq, 256, device="cuda", dtype=torch.float16)
    kc = torch.randn(total_blocks, bs, 1, 256, device="cuda", dtype=torch.float16)
    vc = torch.randn(total_blocks, bs, 1, 256, device="cuda", dtype=torch.float16)
    gate = torch.randn(m_rows, hq, 256, device="cuda", dtype=torch.float16)
    requests = torch.arange(b_reqs, device="cuda", dtype=torch.int32).repeat_interleave(
        8
    )
    seq_lens = torch.tensor(
        [2400 - 37 * r for r in range(b_reqs)], device="cuda", dtype=torch.int32
    )
    positions = torch.cat(
        [
            int(seq_lens[r].item()) - 8 + torch.arange(8, device="cuda")
            for r in range(b_reqs)
        ]
    )
    cols = blocks_per_req * (bs // 4)

    out_h1 = torch.empty_like(q_main)
    out_ref = torch.empty_like(q_main)

    def _run_h1():
        union = qsa_shared_key.maybe_shared_key_topk_union(
            q_idx,
            comp_cache,
            comp_bt,
            requests,
            positions,
            seq_lens,
            4,
            cols,
            math.sqrt(128),
        )
        assert union is not None
        u_b, u_m, u_c = union
        assert qsa_ops.qsa_sparse_m8_w8_attention(
            q_main,
            kc,
            vc,
            u_b,
            u_m,
            u_c,
            comp_bt,
            positions,
            seq_lens,
            out_h1,
            gate,
        )

    _run_h1()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_h1()

    for step in range(3):
        if step == 2 and b_reqs >= 2:
            # Simulate padded trailing request in FULL CUDA Graph replay.
            seq_lens[-1] = 0
            requests[-8:] = -1
            positions[-8:] = -1
        graph.replay()
        active_m = m_rows - (8 if (step == 2 and b_reqs >= 2) else 0)
        if active_m > 0:
            sel = qsa_ops.qsa_select_paged_tokens(
                q_idx[:active_m],
                comp_cache,
                comp_bt,
                requests[:active_m],
                positions[:active_m],
                seq_lens,
                2048,
                4,
                shared_key_scoring=False,
            )
            qsa_ops.qsa_sparse_paged_attention(
                q_main[:active_m],
                kc,
                vc,
                sel,
                comp_bt,
                requests[:active_m],
                out=out_ref[:active_m],
                output_gate=gate[:active_m],
                query_positions=positions[:active_m],
                sequence_lengths=seq_lens,
            )
            torch.testing.assert_close(
                out_h1[:active_m], out_ref[:active_m], rtol=2e-3, atol=2e-3
            )
        if active_m < m_rows:
            assert torch.count_nonzero(out_h1[active_m:]) == 0


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (7, 0)
        and hasattr(torch.ops._C, "sm70_dflash2_paged_gqa_m8_out")
    ),
    reason="SM70 GPU + sm70_dflash2_paged_gqa_m8_out required",
)
@pytest.mark.parametrize("b_reqs", [1, 2, 4, 8])
@pytest.mark.parametrize(("hq", "hkv"), [(4, 1), (8, 2)])
@pytest.mark.parametrize("window_left", [-1, 2047])
def test_sm70_dflash2_paged_gqa_g4_longctx_and_batched_exact(
    b_reqs: int,
    hq: int,
    hkv: int,
    window_left: int,
):
    torch.manual_seed(8100 + b_reqs * 31 + hq * 7 + (0 if window_left < 0 else 1))
    page_size = 64
    ctx_len = 8300
    pages_per_req = (ctx_len + page_size - 1) // page_size
    total_pages = b_reqs * pages_per_req
    q = torch.randn(8 * b_reqs, hq, 128, device="cuda", dtype=torch.float16)
    kc = torch.randn(
        total_pages, page_size, hkv, 128, device="cuda", dtype=torch.float16
    )
    vc = torch.randn(
        total_pages, page_size, hkv, 128, device="cuda", dtype=torch.float16
    )
    bt = (
        torch.arange(total_pages, device="cuda", dtype=torch.int32)
        .view(b_reqs, pages_per_req)
        .contiguous()
    )
    seq_lens = torch.tensor(
        [ctx_len - 53 * r for r in range(b_reqs)], device="cuda", dtype=torch.int32
    )
    ws = sm70_dflash2_qk_rope.warm_paged_gqa_m8_workspace(torch.device("cuda"))
    assert ws is not None
    ws_o, ws_ml = ws
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(128)
    win_r = 0 if window_left >= 0 else -1
    torch.ops._C.sm70_dflash2_paged_gqa_m8_out(
        out,
        q,
        kc,
        vc,
        bt,
        seq_lens,
        ws_o,
        ws_ml,
        scale,
        True,
        window_left,
        win_r,
        0,
    )

    g = hq // hkv
    ref = torch.empty_like(q)
    for b in range(b_reqs):
        n = int(seq_lens[b].item())
        flat_k = kc[bt[b]].reshape(-1, hkv, 128)[:n].repeat_interleave(g, dim=1).float()
        flat_v = vc[bt[b]].reshape(-1, hkv, 128)[:n].repeat_interleave(g, dim=1).float()
        qb = q[b * 8 : (b + 1) * 8].float()
        scores = torch.einsum("mhd,nhd->hmn", qb, flat_k) * scale
        q_pos = (n - 8) + torch.arange(8, device="cuda")[:, None]
        k_pos = torch.arange(n, device="cuda")[None, :]
        mask = k_pos <= q_pos
        if window_left >= 0:
            mask = mask & (k_pos >= (q_pos - window_left))
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ob = torch.einsum("hmn,nhd->mhd", probs, flat_v).to(torch.float16)
        ref[b * 8 : (b + 1) * 8] = ob
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
