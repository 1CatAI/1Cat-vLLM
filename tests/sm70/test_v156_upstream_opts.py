# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for v1.5.6 upstream-inspired lossless optimizations (Pillars 1-4)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

with contextlib.suppress(Exception):
    import vllm._C  # noqa: F401

# ---------------------------------------------------------------------------
# Pillar 1: Fused dual GemmaRMSNorm + PLE 6D fix + QSA buffer sharing
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rows", [0, 1, 4, 16, 64])
@pytest.mark.parametrize("dtype", [torch.float16])
def test_fused_pre_fc_norms_split_parity(rows: int, dtype: torch.dtype):
    from vllm.kernels.triton.fused_pre_fc_norms import (
        fused_pre_fc_norms,
        fused_pre_fc_norms_split,
    )

    torch.manual_seed(42)
    h_emb, h_hid = 2560, 10240
    eps = 1e-6
    emb = torch.randn(rows, h_emb, dtype=dtype, device="cuda")
    hid = torch.randn(rows, h_hid, dtype=dtype, device="cuda")
    ew = torch.randn(h_emb, dtype=dtype, device="cuda") * 0.1
    hw = torch.randn(h_hid, dtype=dtype, device="cuda") * 0.1

    def _ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
        y = y + y * w.float()
        return y.to(x.dtype)

    e_out, h_out = fused_pre_fc_norms_split(emb, hid, ew, hw, eps)
    torch.testing.assert_close(e_out, _ref(emb, ew), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(h_out, _ref(hid, hw), atol=1e-3, rtol=1e-3)

    # Also test equal-width concat variant
    hid_eq = torch.randn(rows, h_emb, dtype=dtype, device="cuda")
    hw_eq = torch.randn(h_emb, dtype=dtype, device="cuda") * 0.1
    cat_out = fused_pre_fc_norms(emb, hid_eq, ew, hw_eq, eps)
    expected_cat = torch.cat([_ref(emb, ew), _ref(hid_eq, hw_eq)], dim=-1)
    torch.testing.assert_close(cat_out, expected_cat, atol=1e-3, rtol=1e-3)


def test_shared_weights_calls_adopt_target_buffers():
    from vllm.model_executor.models.shared_weights import (
        DraftWeightContract,
        share_lm_head,
    )

    called: list[object] = []
    target_head = torch.nn.Linear(8, 8)
    target = SimpleNamespace(lm_head=target_head, model=SimpleNamespace())

    class _Draft:
        def __init__(self):
            self.lm_head = torch.nn.Linear(8, 8)
            self.model = SimpleNamespace()

        def adopt_target_buffers(self, target_model):
            called.append(target_model)

    draft = _Draft()
    contract = DraftWeightContract(legacy=False, share_mtp_auxiliary=True)
    assert share_lm_head(draft, target, target, contract)
    assert called == [target]


# ---------------------------------------------------------------------------
# Pillar 2: Anchor-First DFlash2 config helpers + 16-token SM70 GDN verify
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dflash_flag", "top_level_flag", "expected_anchor", "expected_queries"),
    [
        (False, None, False, 8),
        (True, None, True, 7),
        (None, True, True, 7),
        (None, False, False, 8),
        (True, True, True, 7),
        (None, None, False, 8),
    ],
)
def test_dflash_anchor_first_helpers(
    dflash_flag, top_level_flag, expected_anchor, expected_queries
):
    from vllm.config.speculative import (
        get_dflash_num_query_tokens,
        get_dflash_sample_from_anchor,
    )

    hf_cfg = SimpleNamespace(dflash_config={})
    if dflash_flag is not None:
        hf_cfg.dflash_config["sample_from_anchor"] = dflash_flag
    if top_level_flag is not None:
        hf_cfg.sample_from_anchor = top_level_flag
    spec = SimpleNamespace(
        method="dflash",
        num_speculative_tokens=7,
        ngram_assist=False,
        draft_model_config=SimpleNamespace(hf_config=hf_cfg),
    )
    assert get_dflash_sample_from_anchor(spec) is expected_anchor
    assert get_dflash_num_query_tokens(spec) == expected_queries


def test_dflash_anchor_first_rejects_conflict():
    from vllm.config.speculative import get_dflash_sample_from_anchor

    hf_cfg = SimpleNamespace(
        dflash_config={"sample_from_anchor": True},
        sample_from_anchor=False,
    )
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_cfg),
    )
    with pytest.raises(ValueError, match="Conflicting sample_from_anchor"):
        get_dflash_sample_from_anchor(spec)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops._C, "sm70_gdn_verify_out")
    or not hasattr(torch.ops._C, "sm70_gdn_causal_conv1d_spec_out"),
    reason="SM70 CUDA GDN verify ops required",
)
@pytest.mark.parametrize("batch_size,q_len", [(1, 16), (2, 16), (1, 12)])
def test_sm70_gdn_verify_16_token_parity(batch_size: int, q_len: int):
    torch.manual_seed(123)
    H, HV, K = 4, 12, 128
    T = batch_size * q_len
    channels = (2 * H + HV) * K
    num_slots = batch_size * q_len + 4

    # 1. Verify sm70_gdn_causal_conv1d_spec_out at q_len up to 16
    qkv = torch.randn(T, channels, dtype=torch.float16, device="cuda") * 0.25
    weight = torch.randn(channels, 4, dtype=torch.float16, device="cuda") * 0.25
    conv_state = (
        torch.randn(num_slots, channels, q_len + 2, dtype=torch.float16, device="cuda")
        * 0.25
    )
    state_indices_conv = torch.arange(batch_size, dtype=torch.int32, device="cuda")
    accepted = torch.ones(batch_size, dtype=torch.int32, device="cuda")
    cu = torch.arange(batch_size + 1, dtype=torch.int32, device="cuda") * q_len
    core_out = torch.ones(T, HV, K, dtype=torch.float16, device="cuda")

    # Compute exact reference for conv1d + SiLU (clone views before in-place writes!)
    qkv_ref = qkv.clone()
    st_ref = conv_state.clone()
    for n in range(batch_size):
        slot = int(state_indices_conv[n].item())
        c0 = st_ref[slot, :, 0].clone()
        c1 = st_ref[slot, :, 1].clone()
        c2 = st_ref[slot, :, 2].clone()
        st_ref[slot, :, 0] = c1
        st_ref[slot, :, 1] = c2
        for t in range(q_len):
            xt = qkv_ref[n * q_len + t].clone()
            st_ref[slot, :, 2 + t] = xt
            acc = (
                (c0 * weight[:, 0]).float()
                + (c1 * weight[:, 1]).float()
                + (c2 * weight[:, 2]).float()
                + (xt * weight[:, 3]).float()
            )
            qkv_ref[n * q_len + t] = (acc / (1.0 + torch.exp(-acc))).half()
            c0, c1, c2 = c1, c2, xt

    torch.ops._C.sm70_gdn_causal_conv1d_spec_out(
        qkv, weight, conv_state, state_indices_conv, accepted, cu, core_out
    )
    assert torch.all(core_out == 0)
    torch.testing.assert_close(qkv, qkv_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(conv_state, st_ref, atol=0.0, rtol=0.0)

    # 2. Verify sm70_gdn_verify_out at q_len up to 16 against exact FP32 reference
    a = torch.randn(T, HV, dtype=torch.float16, device="cuda") * 0.2
    b = torch.randn(T, HV, dtype=torch.float16, device="cuda") * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda") * 0.2 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda") * 0.2
    state = torch.randn(num_slots, HV, K, K, dtype=torch.float32, device="cuda") * 0.1
    state_ref = state.clone()
    out = torch.empty(T, HV, K, dtype=torch.float16, device="cuda")
    idx = (
        torch.arange(batch_size * q_len, dtype=torch.int32, device="cuda").view(
            batch_size, q_len
        )
        + 1
    )
    nacc = torch.ones(batch_size, dtype=torch.int32, device="cuda")
    scale = K**-0.5

    torch.ops._C.sm70_gdn_verify_out(
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        out,
        cu,
        idx,
        nacc,
        H,
        HV,
        scale,
        1,
        None,
        None,
        None,
        q_len,
        None,
        None,
        None,
    )

    out_ref = torch.empty_like(out)
    ratio = HV // H
    for n in range(batch_size):
        s_cur = state_ref[int(idx[n, 0].item())].clone()
        for t in range(q_len):
            row = qkv[n * q_len + t].float()
            qs = row[: H * K].view(H, K)
            ks = row[H * K : 2 * H * K].view(H, K)
            vs = row[2 * H * K :].view(HV, K)
            qs = qs * torch.rsqrt((qs * qs).sum(dim=-1, keepdim=True) + 1e-6) * scale
            ks = ks * torch.rsqrt((ks * ks).sum(dim=-1, keepdim=True) + 1e-6)
            for hv in range(HV):
                h = hv // ratio
                x = a[n * q_len + t, hv].float() + dt_bias[hv]
                sp = torch.nn.functional.softplus(x)
                decay = torch.exp(-torch.exp(A_log[hv]) * sp)
                beta = torch.sigmoid(b[n * q_len + t, hv].float())
                s_h = s_cur[hv] * decay
                hk = s_h @ ks[h]
                delta = (vs[hv] - hk) * beta
                s_h = s_h + delta[:, None] * ks[h][None, :]
                s_cur[hv] = s_h
                out_ref[n * q_len + t, hv] = (s_h @ qs[h]).half()
            state_ref[int(idx[n, t].item())] = s_cur

    torch.testing.assert_close(out, out_ref, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(state, state_ref, atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# Pillar 3: MRV2 Native GPU Suffix Decoding (zero external deps, lossless)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mrv2_gpu_suffix_decoding_local_and_cross_request():
    from vllm.v1.worker.gpu.spec_decode.suffix import SuffixDecodingSpeculator

    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="suffix",
            num_speculative_tokens=6,
            suffix_decoding_max_tree_depth=16,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )
    spec = SuffixDecodingSpeculator(vllm_config, device)

    all_token_ids = torch.zeros((8, 128), dtype=torch.int32, device=device)
    total_len = torch.zeros((8,), dtype=torch.int32, device=device)
    last_sampled = torch.zeros((8,), dtype=torch.int32, device=device)
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=all_token_ids),
        total_len=SimpleNamespace(gpu=total_len),
    )
    spec.set_req_states(req_states)

    # Request 0: repeats a 5-token pattern [10, 20, 30, 40, 50, 60, 70, 80]
    seq0 = [10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40]
    all_token_ids[0, : len(seq0)] = torch.tensor(seq0, dtype=torch.int32, device=device)
    total_len[0] = len(seq0)
    last_sampled[0] = 40

    # Request 1: unseen tokens -> must still emit valid in-vocab fallback (never -1)
    seq1 = [501, 502, 503]
    all_token_ids[1, : len(seq1)] = torch.tensor(seq1, dtype=torch.int32, device=device)
    total_len[1] = len(seq1)
    last_sampled[1] = 503

    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    drafts = spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0, device=device),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32, device=device),
        num_rejected=torch.zeros(2, dtype=torch.int32, device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=torch.empty(0, device=device),
        temperature=torch.zeros(8, device=device),
        seeds=torch.zeros(8, dtype=torch.int64, device=device),
    )
    assert drafts.shape == (2, 6)
    # Request 0 matches [10, 20, 30, 40] -> drafts [50, 60, 70, 80, 99, 10]
    assert drafts[0].tolist() == [50, 60, 70, 80, 99, 10]
    # Request 1 has no match -> padded safely with last_sampled (503), NEVER -1
    assert drafts[1].tolist() == [503] * 6
    assert torch.all(drafts >= 0)

    # Request 2 (cross-request corpus match!): ends with [10, 20, 30, 40] which
    # Request 0 already ingested into the HBM2 global corpus!
    seq2 = [900, 901, 10, 20, 30, 40]
    all_token_ids[2, : len(seq2)] = torch.tensor(seq2, dtype=torch.int32, device=device)
    total_len[2] = len(seq2)
    last_sampled[2] = 40
    batch2 = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([2], dtype=torch.int32, device=device),
    )
    drafts2 = spec.propose(
        input_batch=batch2,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0, device=device),
        aux_hidden_states=None,
        num_sampled=torch.ones(1, dtype=torch.int32, device=device),
        num_rejected=torch.zeros(1, dtype=torch.int32, device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=torch.empty(0, device=device),
        temperature=torch.zeros(8, device=device),
        seeds=torch.zeros(8, dtype=torch.int64, device=device),
    )
    assert drafts2[0].tolist() == [50, 60, 70, 80, 99, 10]


# ---------------------------------------------------------------------------
# Pillar 4: SM70 CUDA VMM Extensible KV Cache + Zero-Recapture Graph Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vmm_extensible_buffer_zero_recapture_cuda_graph():
    from vllm.triton_utils import tl, triton
    from vllm.utils.vmm_kv import VmmExtensibleBuffer, is_vmm_available

    @triton.jit
    def _paged_kv_write_kernel(
        kv_ptr, block_idx_ptr, val_ptr, BLOCK_ELEMS: tl.constexpr
    ):
        blk = tl.load(block_idx_ptr).to(tl.int64)
        v = tl.load(val_ptr)
        offs = tl.arange(0, BLOCK_ELEMS)
        tl.store(kv_ptr + blk * BLOCK_ELEMS + offs, v)

    device = torch.device("cuda", 0)
    if not is_vmm_available(device):
        pytest.skip("CUDA VMM not supported on this device/driver")

    block_elems = 1024  # int32 elements per block = 4096 bytes
    block_bytes = block_elems * 4
    init_blocks = 512  # 2 MiB
    reserve_blocks = 2048  # 8 MiB VA reservation

    buf = VmmExtensibleBuffer(
        device=device,
        initial_bytes=init_blocks * block_bytes,
        reserve_bytes=reserve_blocks * block_bytes,
    )
    try:
        raw0 = buf.as_tensor()
        base_ptr = raw0.data_ptr()
        kv0 = raw0.view(torch.int32).view(init_blocks, block_elems)
        assert kv0.data_ptr() == base_ptr
        assert torch.all(kv0 == 0)

        # Capture a CUDA graph running a paged-KV kernel that bakes `kv0` base VA
        # + block stride (just like FlashAttention / TritonAttention / Mamba).
        block_idx = torch.tensor([3], dtype=torch.int32, device=device)
        val = torch.tensor([77], dtype=torch.int32, device=device)
        s = torch.cuda.Stream(device=device)
        with torch.cuda.stream(s):
            _paged_kv_write_kernel[(1,)](kv0, block_idx, val, BLOCK_ELEMS=block_elems)
        torch.accelerator.synchronize(device)
        assert torch.all(kv0[3] == 77)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _paged_kv_write_kernel[(1,)](kv0, block_idx, val, BLOCK_ELEMS=block_elems)

        # Extend the VMM buffer in place from 512 -> 1536 blocks (3x)!
        snap = buf.snapshot()
        raw1 = buf.extend(1536 * block_bytes)
        assert raw1.data_ptr() == base_ptr
        kv1 = raw1.view(torch.int32).view(1536, block_elems)
        assert kv1.data_ptr() == base_ptr
        assert kv1.stride() == kv0.stride()
        # Newly mapped tail is zeroed while original data is preserved
        assert int(kv1[3, 0].item()) == 77
        assert torch.all(kv1[init_blocks:] == 0)

        # Replay the EXACT SAME CUDA graph targeting block 1400 (newly mapped!)
        # WITHOUT recapturing!
        block_idx.fill_(1400)
        val.fill_(999)
        g.replay()
        torch.accelerator.synchronize(device)
        assert torch.all(kv1[1400] == 999)

        # Test rollback cleanly unmaps the newly added chunks
        buf.rollback_to(snap)
        assert buf.logical_bytes == init_blocks * block_bytes
    finally:
        buf.close()


def test_vmm_measure_extra_blocks_subtracts_safety_reserve_from_budget(monkeypatch):
    from vllm.v1.worker.gpu_worker import Worker

    worker = Worker.__new__(Worker)
    worker.device = torch.device("cpu")
    worker.init_snapshot = SimpleNamespace(free_memory=32 << 30)
    worker.requested_memory = 20 << 30
    worker.peak_activation_memory = 2 << 30
    seen_reclaimable: list[int] = []

    def _capture_extra(reclaimable: int) -> int:
        seen_reclaimable.append(reclaimable)
        return 0

    worker.model_runner = SimpleNamespace(
        _vmm_kv_state=object(),
        max_extensible_kv_cache_extra_blocks=_capture_extra,
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda *a, **k: None)
    # 16 GiB physically free after warmup -> actual_used = 16 GiB, so
    # requested(20 GiB) - actual_used(16 GiB) = 4 GiB before reserve, and
    # 4 GiB - (2 GiB + 256 MiB) = 1.75 GiB after safety_reserve.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (16 << 30, 32 << 30))
    assert worker.measure_extensible_kv_cache_extra_blocks() == 0
    assert seen_reclaimable == [(20 << 30) - (16 << 30) - ((2 << 30) + (256 << 20))]


def test_dspine_2d_blockwise_fp8_lm_head_falls_back_to_quant_method():
    from vllm.model_executor.models.qwen3_dspine import _TransitionScorer

    hidden = 128
    vocab = 256
    quant_called = []

    class _FakeQuantMethod:
        def apply(self, layer, x, bias=None):
            quant_called.append(x.shape)
            return torch.ones((x.shape[0], vocab), dtype=x.dtype, device=x.device)

    fake_injection = SimpleNamespace(
        num_layers=1,
        feature_scale=1.0,
        project=lambda _idx, u: u.float(),
        refine=lambda _idx, u, _r, _e: u.expand(-1, -1, 4, -1),
    )
    fake_lm_head = SimpleNamespace(
        weight=torch.zeros((vocab, hidden), dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones((vocab // 128, hidden // 128), dtype=torch.float32),
        weight_scale_inv=None,
        quant_method=_FakeQuantMethod(),
        tp_size=1,
    )
    fake_lm = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(hidden_size=hidden),
            injection=fake_injection,
            transfer_codebook=torch.zeros((vocab, hidden), dtype=torch.float16),
            norm=SimpleNamespace(
                weight=torch.ones(hidden, dtype=torch.float16),
                variance_epsilon=1e-6,
            ),
        ),
        lm_head=fake_lm_head,
    )
    scorer = _TransitionScorer(fake_lm, top_k=4)

    candidate_ids = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]]], dtype=torch.int64)
    unary_logits = torch.zeros((1, 2, 4), dtype=torch.float32)
    hidden_states = torch.randn(1, 2, hidden * 2, dtype=torch.float16)
    anchor_token_ids = torch.tensor([1], dtype=torch.int64)
    out = scorer(candidate_ids, unary_logits, hidden_states, anchor_token_ids)
    assert out.shape == (1, 2, 4, 4)
    assert len(quant_called) == 1
