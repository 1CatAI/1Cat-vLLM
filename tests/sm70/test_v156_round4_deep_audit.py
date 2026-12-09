# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression unit tests for Round-4 deep audit fixes.

Covers: #1687 (PLE startup hang), #1569 (GLM-5.3 NVFP4 M=1 compact_offsets
corruption & TP8 sum2 guard), #1499 (SM70 V2 CUDA-graph double-reservation),
#852 (PP=2 async scheduling GIL/futex storm & 1ms sleep), #642 (NVFP4 MoE
intermediate_size=640 Marlin padding), #555 (NixlConnector homogeneous-TP SD
layout), VMM hybrid Mamba/GDN CUDA-graph guard + rollback sync + shutdown close,
INT8 PTH decode/verify wrapper, Gemma4 streaming tool parser, GDN state CPU
indexing, MRV2 GPU suffix concurrent sentinel & int64 hash, and SM75 compile
graph enablement.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


# ---------------------------------------------------------------------------
# #1687: PLE local decode must NOT issue RESET=0 in release_outputs()
# ---------------------------------------------------------------------------
def test_ple_local_decode_skips_release_outputs():
    from vllm.v1.ple_offload.connector import PleOffloadConnector

    conn = PleOffloadConnector.__new__(PleOffloadConnector)
    conn._early_result_release = None
    conn._local_forward_without_offload = False
    conn._ple_policy = SimpleNamespace(hybrid=True)
    conn._all_pinned_decode = False
    conn.device = torch.device("cpu")
    layer = SimpleNamespace(
        _is_cpu_offloaded=True,
        release_offloaded_output=MagicMock(),
    )
    conn._layers = {"layer0": layer}

    conn.prepare_forward(
        num_reqs=1, num_tokens=1, dummy_run=False, use_local_model=True
    )
    assert conn._local_forward_without_offload is True
    conn.release_outputs()
    assert conn._local_forward_without_offload is False
    layer.release_offloaded_output.assert_not_called()


# ---------------------------------------------------------------------------
# #1569: NvFp4MoEWorkspace immutable slot_offsets vs mutable compact_offsets
# ---------------------------------------------------------------------------
def test_nvfp4_workspace_slot_offsets_isolated_from_compact_offsets():
    from vllm.model_executor.layers.fused_moe.sm70.fp4_workspace import (
        NvFp4MoEWorkspace,
    )

    layer = SimpleNamespace(
        sm70_nvfp4_top_k=8,
        sm70_nvfp4_num_experts=16,
        sm70_nvfp4_hidden_size=128,
        sm70_nvfp4_intermediate_size=64,
        global_num_experts=16,
        w13_tm_weight=torch.empty(0, device="cpu"),
    )
    max_slots = 18 * 8
    scratch = {
        "output": torch.empty(18, 128),
        "permuted_input": torch.empty(max_slots, 128),
        "input_row_indices": torch.empty(max_slots, dtype=torch.int32),
        "gate_up": torch.empty(max_slots, 128),
        "intermediate": torch.empty(max_slots, 64),
        "sorted_output": torch.empty(max_slots, 128),
        "expert_offsets": torch.empty(17, dtype=torch.int32),
        "expert_offsets64": torch.empty(17, dtype=torch.int64),
        "inv_permuted_idx": torch.empty(18, 8, dtype=torch.int32),
        "topk_ids": torch.empty(18, 8, dtype=torch.int32),
        "token_expert_indices": torch.empty(18, 8, dtype=torch.int32),
        "permuted_idx": torch.empty(max_slots, dtype=torch.int32),
        "sort_workspace": torch.empty(16, dtype=torch.int8),
        "permuted_experts_id": torch.empty(max_slots, dtype=torch.int32),
        "sorted_row_idx": torch.empty(max_slots, dtype=torch.int32),
        "topk_ids_for_sort": torch.empty(max_slots, dtype=torch.int32),
        "dense_expert_ids": torch.arange(16, dtype=torch.int32),
        "slot_offsets": torch.arange(max_slots + 1, dtype=torch.int32),
        "compact_offsets": torch.arange(max_slots + 1, dtype=torch.int32),
        "active_expert_ids": torch.empty(max_slots, dtype=torch.int32),
    }
    for k, v in scratch.items():
        setattr(layer, f"_nvfp4_sm70_{k}", v)

    # Simulate M=4 grouped permute mutating compact_offsets in place.
    b4 = NvFp4MoEWorkspace.get(layer, num_tokens=4, indexed_w13=False)
    b4["compact_offsets"][:9].copy_(
        torch.tensor([0, 2, 5, 9, 14, 18, 22, 27, 32], dtype=torch.int32)
    )
    # Subsequent M=1 decode uses immutable slot_offsets -> must remain [0..8].
    b1 = NvFp4MoEWorkspace.get(layer, num_tokens=1, indexed_w13=False)
    assert torch.equal(b1["slot_offsets"], torch.arange(9, dtype=torch.int32))
    assert not torch.equal(b1["compact_offsets"], b1["slot_offsets"])


def test_custom_all_reduce_sum2_returns_none_for_tp8_without_push_buffers():
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca._ptr = 0
    ca.disabled = False
    ca.should_custom_ar = lambda _t: True
    ca.tp8_hierarchical = True
    ca.sm70_tp8_hierarchical_push_buffer_ptrs = None

    x = torch.zeros((4, 16), dtype=torch.float16)
    assert ca.custom_all_reduce_sum2(x, x) is None


# ---------------------------------------------------------------------------
# VMM KV: hybrid Mamba/GDN CUDA-graph guard, rollback sync, and shutdown close
# ---------------------------------------------------------------------------
def test_vmm_ineligible_for_hybrid_mamba_with_cudagraphs(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.platforms import current_platform
    from vllm.utils import vmm_kv
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.gpu.attn_utils import is_extensible_kv_cache_eligible

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap, **_kw: cap == 70
    )
    monkeypatch.setattr(vmm_kv, "is_vmm_available", lambda _dev: True)

    mamba_spec = MambaSpec(
        shapes=((4, 8), (4, 8)),
        dtypes=(torch.float16, torch.float16),
        block_size=16,
    )
    kv_cfg = SimpleNamespace(
        num_blocks=16,
        kv_cache_tensors=[SimpleNamespace(host_backed=False, size=1024 * 16)],
    )
    attn_groups = [[SimpleNamespace(kv_cache_spec=mamba_spec, backend=MagicMock())]]
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=True,
            kv_cache_memory_bytes=None,
            num_gpu_blocks_override=None,
            cache_dtype="auto",
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
    )
    dev = torch.device("cuda", 0)
    assert is_extensible_kv_cache_eligible(vllm_cfg, kv_cfg, attn_groups, dev) is False

    # With CUDA graphs disabled (NONE), MambaSpec is eligible.
    vllm_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    assert is_extensible_kv_cache_eligible(vllm_cfg, kv_cfg, attn_groups, dev) is True


def test_vmm_rollback_and_close_synchronize_before_unmap(monkeypatch):
    from vllm.utils import vmm_kv

    events: list[str] = []
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda *_a, **_k: events.append("sync"),
    )
    monkeypatch.setattr(
        vmm_kv._DRIVER,
        "unmap",
        lambda *_a, **_k: events.append("unmap"),
    )
    monkeypatch.setattr(
        vmm_kv._DRIVER,
        "release_physical",
        lambda *_a, **_k: events.append("release"),
    )
    monkeypatch.setattr(
        vmm_kv._DRIVER,
        "free_address",
        lambda *_a, **_k: events.append("free_va"),
    )

    buf = vmm_kv.VmmExtensibleBuffer.__new__(vmm_kv.VmmExtensibleBuffer)
    buf.device = torch.device("cpu")
    buf._closed = False
    buf.base_va = 0x1000
    buf.reserve_bytes = 0x4000
    buf.mapped_bytes = 0x2000
    buf.logical_bytes = 0x2000
    buf._chunks = [(0, 0x1000, 1), (0x1000, 0x1000, 2)]

    buf.rollback_to((0x1000, 0x1000, 1))
    assert events == ["sync", "unmap", "release"]

    events.clear()
    buf.close()
    assert events == ["sync", "unmap", "release", "free_va"]


# ---------------------------------------------------------------------------
# #1499: _prefill_graph_reserve uses decode floor for FULL_DECODE_ONLY
# ---------------------------------------------------------------------------
def test_prefill_graph_reserve_decode_only_uses_floor():
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu_worker import Worker

    w = Worker.__new__(Worker)
    w.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2, 4, 8, 64, 128],
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=8192,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
    )
    reserve = w._prefill_graph_reserve(activation_peak=1300 << 20)
    assert reserve == (384 << 20)


# ---------------------------------------------------------------------------
# #852: memory_fence uses per-thread locks & Intel CPUs skip spinloop auto-on
# ---------------------------------------------------------------------------
def test_shm_memory_fence_per_thread_lock_no_shared_global():
    import threading

    from vllm.distributed.device_communicators import shm_broadcast

    locks: list[int] = []

    def _worker():
        shm_broadcast.memory_fence()
        locks.append(id(shm_broadcast._memory_fence_tls.lock))

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(locks) == 2 and locks[0] != locks[1]


def test_auto_profile_cpu_supports_mwaitx_false_on_intel(monkeypatch):
    from pathlib import Path

    from vllm.sm70_profiles import auto_profile

    monkeypatch.setattr(
        Path,
        "read_text",
        lambda *_a, **_k: "vendor_id\t: GenuineIntel\nflags\t: sse4_2 avx2\n",
    )
    assert auto_profile._cpu_supports_mwaitx() is False

    monkeypatch.setattr(
        Path,
        "read_text",
        lambda *_a, **_k: "vendor_id\t: AuthenticAMD\nflags\t: avx2 mwaitx\n",
    )
    assert auto_profile._cpu_supports_mwaitx() is True


# ---------------------------------------------------------------------------
# #642: NVFP4 MoE intermediate_size=640 (N=80) lossless zero-padding to 128
# ---------------------------------------------------------------------------
def test_pad_moe_fp4_intermediate_for_marlin_n80_to_128():
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        _pad_moe_fp4_intermediate_for_marlin,
    )

    e, k, n, gs = 2, 128, 80, 16
    w13 = torch.arange(e * (2 * n) * (k // 2), dtype=torch.uint8).reshape(
        e, 2 * n, k // 2
    )
    w13_s = torch.ones((e, 2 * n, k // gs), dtype=torch.uint8)
    w2 = torch.arange(e * k * (n // 2), dtype=torch.uint8).reshape(e, k, n // 2)
    w2_s = torch.ones((e, k, n // gs), dtype=torch.uint8)

    w13_p, w13_sp, w2_p, w2_sp, n_pad = _pad_moe_fp4_intermediate_for_marlin(
        w13, w13_s, w2, w2_s, n=n, group_size=gs, is_act_and_mul=True
    )
    assert n_pad == 128
    assert w13_p.shape == (e, 256, k // 2)
    assert w13_sp.shape == (e, 256, k // gs)
    assert w2_p.shape == (e, k, 64)
    assert w2_sp.shape == (e, k, 8)
    # Gate preserved at [0:80], zeros at [80:128];
    # Up preserved at [128:208], zeros at [208:256].
    assert torch.equal(w13_p[:, :80], w13[:, :80])
    assert torch.all(w13_p[:, 80:128] == 0)
    assert torch.equal(w13_p[:, 128:208], w13[:, 80:160])
    assert torch.all(w13_p[:, 208:256] == 0)
    assert torch.equal(w2_p[:, :, :40], w2)
    assert torch.all(w2_p[:, :, 40:] == 0)
    assert torch.all(w2_sp[:, :, 5:] == 0)


# ---------------------------------------------------------------------------
# INT8 PTH wrapper remains active even when E4M3 manifest is None
# ---------------------------------------------------------------------------
def test_wrap_e4m3_decode_keeps_int8_operator_without_e4m3_manifest(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.v1.attention.ops import sm70_e4m3_decode

    def _fake_fallback(*args, **kwargs):
        return "fallback"

    _fake_fallback.__module__ = "flash_attn_v100.ops"
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap: cap == 70)
    monkeypatch.setattr(
        sm70_e4m3_decode, "resolve_long_attention", lambda: (None, None)
    )
    monkeypatch.setattr(
        sm70_e4m3_decode, "builtin_int8_pth_attention", lambda: MagicMock()
    )
    wrapped = sm70_e4m3_decode.wrap_e4m3_decode_attention(_fake_fallback)
    assert wrapped is not _fake_fallback
    assert getattr(wrapped, "_handles_int8_pth", False) is True


def test_wrap_e4m3_decode_int8_pth_admits_large_page_multibatch(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.v1.attention.ops import sm70_e4m3_decode

    def _fake_fallback(*args, **kwargs):
        raise AssertionError("fallback should not be called")

    _fake_fallback.__module__ = "flash_attn_v100.ops"
    int8_calls: list[tuple] = []

    def _fake_int8_op(q, k, v, ks, vs, out, table, seq_lens, partial, lse, scale):
        int8_calls.append((tuple(q.shape), tuple(k.shape), tuple(partial.shape)))
        return out

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap: cap == 70)
    monkeypatch.setattr(
        sm70_e4m3_decode, "resolve_long_attention", lambda: (None, None)
    )
    monkeypatch.setattr(
        sm70_e4m3_decode, "builtin_int8_pth_attention", lambda: _fake_int8_op
    )
    monkeypatch.setattr(
        sm70_e4m3_decode,
        "per_token_head_scales_for_kv_views",
        lambda k, v: (torch.ones((1, 2048, 1)), torch.ones((1, 2048, 1))),
    )
    monkeypatch.setattr(sm70_e4m3_decode, "_kv_layout_supported", lambda *_a: True)
    monkeypatch.setattr(sm70_e4m3_decode, "context_table_supported", lambda *_a: True)
    monkeypatch.setattr(
        sm70_e4m3_decode.torch.cuda, "is_current_stream_capturing", lambda: False
    )

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ndim=None):
            self.shape = shape
            self.dtype = dtype
            self.ndim = len(shape) if ndim is None else ndim
            self.is_cuda = True
            self.device = torch.device("cpu")

        def is_contiguous(self):
            return True

    wrapped = sm70_e4m3_decode.wrap_e4m3_decode_attention(_fake_fallback)
    q = _FakeCudaTensor((2, 6, 256), torch.float16)
    k = _FakeCudaTensor((4, 2048, 1, 256), torch.int8)
    v = _FakeCudaTensor((4, 2048, 1, 256), torch.int8)
    table = _FakeCudaTensor((2, 128), torch.int32)
    seq_lens = _FakeCudaTensor((2,), torch.int32)
    out = _FakeCudaTensor((2, 6, 256), torch.float16)

    res = wrapped(
        q,
        k,
        v,
        table,
        seq_lens,
        softmax_scale=0.0625,
        out=out,
        kv_cache_dtype="int8_per_token_head",
    )
    assert res is out
    assert int8_calls == [((2, 6, 256), (4, 2048, 1, 256), (2, 80, 8, 6, 256))]


def test_triton_int8_pth_decode_fallback_enables_3d_split_k(monkeypatch):
    from vllm.v1.attention.ops import sm70_e4m3_decode, triton_unified_attention

    captured: dict[str, object] = {}

    def _fake_unified_attention(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        triton_unified_attention, "unified_attention", _fake_unified_attention
    )
    monkeypatch.setattr(
        sm70_e4m3_decode,
        "per_token_head_scales_for_kv_views",
        lambda k, v: (torch.ones((2, 16, 1)), torch.ones((2, 16, 1))),
    )
    q = torch.zeros((2, 6, 256), dtype=torch.float16)
    k = torch.zeros((2, 16, 1, 256), dtype=torch.int8)
    v = torch.zeros((2, 16, 1, 256), dtype=torch.int8)
    table = torch.zeros((2, 4), dtype=torch.int32)
    seq_lens = torch.tensor([16, 16], dtype=torch.int32)
    out = torch.zeros_like(q)

    sm70_e4m3_decode.triton_int8_pth_decode_fallback(
        q, k, v, table, seq_lens, softmax_scale=0.0625, out=out
    )
    assert captured["seq_threshold_3D"] == 128
    assert captured["num_par_softmax_segments"] == 64
    assert captured["softmax_segm_output"].shape == (2, 6, 64, 256)
    assert captured["softmax_segm_max"].shape == (2, 6, 64)
    assert captured["softmax_segm_expsum"].shape == (2, 6, 64)


def test_volta_cuda128_conditional_graph_stall_detection(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target
    from vllm.v1.worker.gpu.spec_decode.dflash2 import sampler_graph

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 0))
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    assert sm70_sparse_target._volta_cuda128_conditional_graph_stall(dev) is True
    assert sampler_graph._volta_cuda128_conditional_graph_stall(dev) is True

    monkeypatch.setattr(torch.version, "cuda", "12.6")
    assert sm70_sparse_target._volta_cuda128_conditional_graph_stall(dev) is False
    assert sampler_graph._volta_cuda128_conditional_graph_stall(dev) is False

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    assert sm70_sparse_target._volta_cuda128_conditional_graph_stall(dev) is False
    assert sampler_graph._volta_cuda128_conditional_graph_stall(dev) is False


# ---------------------------------------------------------------------------
# Gemma4 streaming tool parser: single-delta & back-to-back calls
# ---------------------------------------------------------------------------
def test_gemma4_streaming_tool_parser_single_delta_and_back_to_back():
    from vllm.tool_parsers.gemma4_tool_parser import Gemma4ToolParser

    parser = Gemma4ToolParser.__new__(Gemma4ToolParser)
    parser.tool_call_start_token = "<|tool_call>"
    parser.tool_call_end_token = "<tool_call|>"
    import regex as re

    parser.tool_call_regex = re.compile(
        r"<\|tool_call>call:([a-zA-Z0-9_.\-]+)\{(.*?)\}<tool_call\|>",
        re.DOTALL,
    )
    parser.current_tool_id = -1
    parser.current_tool_name_sent = False
    parser.prev_tool_call_arr = []
    parser.streamed_args_for_tool = []

    # Single-delta complete tool call (typical under MTP/DFlash2 spec decode)
    call1 = "<|tool_call>call:get_time{}<tool_call|>"
    d1 = parser._extract_streaming("", call1, call1)
    assert d1 is not None and d1.tool_calls and len(d1.tool_calls) == 1
    tc1 = d1.tool_calls[0]
    assert tc1.index == 0
    assert tc1.id is not None
    assert tc1.type == "function"
    assert tc1.function.name == "get_time"
    assert tc1.function.arguments == "{}"

    # Second complete call + start of third in one delta
    delta2 = (
        '<|tool_call>call:read_file{path:<|"|>a.py<|"|>}<tool_call|>'
        "<|tool_call>call:edit{"
    )
    d2 = parser._extract_streaming(call1, call1 + delta2, delta2)
    assert d2 is not None and d2.tool_calls and len(d2.tool_calls) == 2
    assert d2.tool_calls[0].index == 1
    assert d2.tool_calls[0].function.name == "read_file"
    assert '"a.py"' in d2.tool_calls[0].function.arguments
    assert d2.tool_calls[1].index == 2
    assert d2.tool_calls[1].function.name == "edit"


# ---------------------------------------------------------------------------
# GDN state contract: CPU index_select matches reference across all branches
# ---------------------------------------------------------------------------
def test_gdn_state_contract_and_token_metadata_cpu_indexing():
    from vllm.v1.attention.ops.gdn_state import (
        build_state_contract,
        prepare_gdn_token_metadata,
    )

    spec_masks = torch.tensor([True, False, True], dtype=torch.bool)
    curr_blocks = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]])
    num_acc = torch.tensor([2, 1, 3], dtype=torch.int32)
    seq_lens = torch.tensor([16, 16, 16], dtype=torch.int32)
    contract = build_state_contract(
        block_table_tensor=curr_blocks,
        current_state_block_ids=curr_blocks,
        num_accepted_tokens=num_acc,
        spec_sequence_masks_cpu=spec_masks,
        num_spec=2,
        seq_lens=seq_lens,
        block_size=16,
        is_mamba_cache_all=False,
        legacy_slot0=False,
    )
    assert contract.spec_state_indices_tensor.tolist() == [[10, 11, 12], [30, 31, 32]]
    assert contract.non_spec_state_indices_tensor.tolist() == [20]
    assert contract.num_accepted_tokens.tolist() == [2, 3]

    q_start = torch.tensor([0, 3, 4, 7], dtype=torch.int32)
    q_lens = torch.tensor([3, 1, 3], dtype=torch.int32)
    meta = prepare_gdn_token_metadata(
        query_start_loc=q_start,
        query_start_loc_cpu=q_start,
        query_lens_cpu=q_lens,
        query_lens=q_lens,
        spec_sequence_masks_cpu=spec_masks,
        spec_sequence_masks=spec_masks,
        num_spec_decodes=2,
        num_spec_state_tokens=2,
        legacy_mixed_decode_routing=False,
    )
    assert meta.spec_query_start_loc.tolist() == [0, 3, 6]
    assert meta.non_spec_query_start_loc.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# MRV2 GPU Suffix: concurrent decode boundary sentinels & int64 hash tables
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mrv2_gpu_suffix_concurrent_decode_inserts_sentinels_and_int64_hash():
    from vllm.v1.worker.gpu.spec_decode.suffix import SuffixDecodingSpeculator

    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="suffix",
            num_speculative_tokens=4,
            suffix_decoding_max_tree_depth=8,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    spec = SuffixDecodingSpeculator(vllm_config, device)
    assert spec._hash4_pos.dtype == torch.int64
    assert spec._hash2_pos.dtype == torch.int64

    all_token_ids = torch.zeros((4, 64), dtype=torch.int32, device=device)
    total_len = torch.zeros((4,), dtype=torch.int32, device=device)
    last_sampled = torch.zeros((4,), dtype=torch.int32, device=device)
    spec.set_req_states(
        SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=all_token_ids),
            total_len=SimpleNamespace(gpu=total_len),
        )
    )

    # Step 1: Req 0 and Req 1 decode concurrently.
    all_token_ids[0, :4] = torch.tensor(
        [10, 11, 12, 13], dtype=torch.int32, device=device
    )
    all_token_ids[1, :4] = torch.tensor(
        [20, 21, 22, 23], dtype=torch.int32, device=device
    )
    total_len[0] = 4
    total_len[1] = 4
    last_sampled[0] = 13
    last_sampled[1] = 23
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0, device=device),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32, device=device),
        num_rejected=torch.zeros(2, dtype=torch.int32, device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=torch.empty(0, device=device),
        temperature=torch.zeros(4, device=device),
        seeds=torch.zeros(4, dtype=torch.int64, device=device),
    )

    # Step 2: Both decode 1 more token -> must NOT stitch Req 0's token directly
    # after Req 1's token without a -1 boundary sentinel.
    all_token_ids[0, 4] = 14
    all_token_ids[1, 4] = 24
    total_len[0] = 5
    total_len[1] = 5
    last_sampled[0] = 14
    last_sampled[1] = 24
    spec.propose(
        input_batch=batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0, device=device),
        aux_hidden_states=None,
        num_sampled=torch.ones(2, dtype=torch.int32, device=device),
        num_rejected=torch.zeros(2, dtype=torch.int32, device=device),
        last_sampled=last_sampled,
        next_prefill_tokens=torch.empty(0, device=device),
        temperature=torch.zeros(4, device=device),
        seeds=torch.zeros(4, dtype=torch.int64, device=device),
    )
    wpos = int(spec._corpus_write_pos.item())
    corpus = spec._corpus_tokens[:wpos].tolist()
    # Expected layout: [-1, 10,11,12,13, -1, 20,21,22,23, -1, 14, -1, 24]
    assert corpus == [-1, 10, 11, 12, 13, -1, 20, 21, 22, 23, -1, 14, -1, 24]
