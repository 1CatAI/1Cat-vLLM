# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for infinite-loop, repetition, and output-corruption fixes."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_xml_tools():
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionToolsParam,
    )
    from vllm.entrypoints.openai.engine.protocol import FunctionDefinition

    return [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="calc",
                parameters={
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "lr": {"type": "number"},
                        "count": {"type": "integer"},
                        "flag": {"type": "boolean"},
                        "meta": {"type": "object"},
                    },
                },
            ),
        )
    ]


# ---------------------------------------------------------------------------
# Group A: GDN / Mamba State & Prefix-Cache Poisoning Fixes
# ---------------------------------------------------------------------------


def test_a1_mamba_manager_skips_exact_decode_boundary_for_spec_replay():
    """Exact-boundary decode blocks must not be cached while spec_replay defers ssm_state."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    mgr = object.__new__(MambaManager)
    mgr.mamba_cache_mode = "align"
    mgr.num_speculative_blocks = 0
    mgr.block_size = 2048
    mgr.kv_cache_group_id = 0
    mgr.num_cached_block = {}
    mgr.req_to_blocks = {"r1": []}
    mgr.cached_blocks_this_step = set()
    mgr._pending_boundary_state_offloads = []

    seen_num_tokens: list[int] = []

    def _fake_num_hashed(request, num_tokens):
        seen_num_tokens.append(num_tokens)
        return 0  # early return before block_pool

    mgr.num_hashed_full_blocks = _fake_num_hashed

    # Decode ending right on 2048 (> prompt_len=100) must clamp to 2047.
    req_decode = SimpleNamespace(request_id="r1", num_prompt_tokens=100)
    mgr.cache_blocks(req_decode, 2048)
    assert seen_num_tokens[-1] == 2047

    # Decode past boundary (2049) must NOT clamp — B0 is now committed.
    mgr.cache_blocks(req_decode, 2049)
    assert seen_num_tokens[-1] == 2049

    # Prefill ending right on 2048 (== prompt_len) must NOT clamp.
    req_prefill = SimpleNamespace(request_id="r1", num_prompt_tokens=2048)
    mgr.cache_blocks(req_prefill, 2048)
    assert seen_num_tokens[-1] == 2048


def test_a2_gdn_attn_singleton_prefill_source_guard():
    """Singleton prefill must never route to decode even when use_spec_decode=False."""
    src = (REPO_ROOT / "vllm/v1/attention/backends/gdn_attn.py").read_text()
    assert "treat_short_extends_as_decodes=(m.is_prefilling is None)" in src
    assert "not (\n                        self.use_spec_decode" not in src


def test_a3_mamba_hybrid_non_align_num_spec_defined():
    """MambaHybridModelState must define self.num_spec and guard non-align tail."""
    src = (REPO_ROOT / "vllm/v1/worker/gpu/model_states/mamba_hybrid.py").read_text()
    assert "self.num_spec =" in src
    assert "self._needs_non_align_spec_tail" in src
    assert "if not self._needs_non_align_spec_tail:" in src


def test_a4_spec_replay_record_accepted_skips_negative_idx():
    """SpecReplayState.record_accepted must safely skip -1 entries in idx_mapping."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton SpecReplayState.record_accepted")
    from vllm.model_executor.layers.mamba.gdn.spec_replay import SpecReplayState

    device = torch.device("cuda")
    st = SpecReplayState(max_reqs=8, max_rows=8, num_groups=2, device=device)
    st.accepted.fill_(7)
    src = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32, device=device)
    idx_map = torch.tensor([2, -1, 5, -1], dtype=torch.int32, device=device)
    st.record_accepted(idx_map, src)
    torch.cuda.synchronize()
    got = st.accepted.cpu().tolist()
    assert got[2] == 3
    assert got[5] == 6
    assert got[0] == 7
    assert got[7] == 7


def test_a5_qwen_gdn_linear_attn_checks_uniform_spec_len():
    """_can_use_sm70_gdn_preprocess must require uniform spec query len under spec_replay."""
    src = (
        REPO_ROOT / "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    ).read_text()
    assert "metadata.max_spec_query_len == tokens // requests" in src


def test_a6_chunk_delta_h_clamps_fp16_v_new():
    """chunk_delta_h must clamp b_v to FP16 finite range before storing v_new."""
    src = (
        REPO_ROOT / "vllm/model_executor/layers/fla/ops/chunk_delta_h.py"
    ).read_text()
    assert "tl.clamp(b_v, -65504.0, 65504.0)" in src


# ---------------------------------------------------------------------------
# Group B: QSA / Flash-Next / Flash-V100 Fixes
# ---------------------------------------------------------------------------


def test_b1_dcp2_bulk_dtype_and_sync_offset_isolation():
    """DCP=2 bulk prefill must keep dtype consistent and never overlap FP32 slot 1."""
    qsa_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/qsa.py").read_text()
    assert "dtype=partial_output_buffer.dtype" in qsa_src

    cu_src = (
        REPO_ROOT / "csrc/sm70_turbomind/ops/flashnext_prefill_sm70.cu"
    ).read_text()
    assert "kOSyncOffsetFp16Bytes = kOSyncOffsetBytes;" in cu_src
    assert "kOSyncOffsetFp32Bytes = kOSyncOffsetBytes + 64;" in cu_src

    dcp2_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/sm70_dcp2.py").read_text()
    assert (
        "self.o_bulk_seq = torch.zeros(4, dtype=torch.int32, device=device)" in dcp2_src
    )


def test_b2_folded8_checks_min_score_elements():
    """folded8 producer must check qsa_cublas_min_score_elements and consumer honors flag."""
    ops_src = (REPO_ROOT / "vllm/_sm70_flashnext_prefill_ops.py").read_text()
    assert "qsa_cublas_min_score_elements" in ops_src
    assert "smallest_part * smallest_part >= min_score_elems" in ops_src

    qsa_ops_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa.py").read_text()
    assert "if q_already_folded8 or (" in qsa_ops_src


def test_b3_qsa_selected_count_no_dcp2_off_by_one():
    """All three QSA selected_count sites must use min(visible, Width)."""
    host_kv_src = (
        REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/host_kv.py"
    ).read_text()
    assert "selected_count = tl.minimum(visible, Width)" in host_kv_src

    qsa_ops_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa.py").read_text()
    assert "selected_count = tl.minimum(visible, TOPK)" in qsa_ops_src

    cu_src = (
        REPO_ROOT / "csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu"
    ).read_text()
    assert "min(visible, static_cast<int64_t>(width));" in cu_src


def test_b4_flash_v100_decode_int8_fallback_uses_query_head_dim():
    """flash_v100 dense fallback must not reference nonexistent self.config.head_size."""
    src = (REPO_ROOT / "vllm/v1/attention/backends/flash_v100/decode.py").read_text()
    assert "self.config.head_size" not in src
    assert "split_per_token_head_kv_cache(kv_cache, query.shape[-1])" in src


def test_b5_flashnext_cudagraph_m_gt_64_capture_guards():
    """Verify Flash-Next FULL CUDA graph capture > 64 rows is safe across prep/dcp2/eagle."""
    qsa_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/qsa.py").read_text()
    assert "for prep_start in range(0, num_tokens, 64):" in qsa_src

    dcp2_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/sm70_dcp2.py").read_text()
    assert "if torch.cuda.is_current_stream_capturing():" in dcp2_src

    spec_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/spec_decode/eagle/speculator.py"
    ).read_text()
    assert "and not is_sm70_decode_graph_compiling()" in spec_src


# ---------------------------------------------------------------------------
# Group C: Sampler, Thinking-Budget & SpecRejection Fixes
# ---------------------------------------------------------------------------


def test_c1_rejection_sampler_empty_residual_never_emits_token_zero():
    """sample_recovered_tokens_kernel must fall back to target_prob when residual == 0."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton sample_recovered_tokens_kernel")
    from vllm.v1.sample.rejection_sampler import sample_recovered_tokens_kernel

    device = torch.device("cuda")
    vocab = 1024
    # target_probs == draft_probs (concentrated on token 777) -> residual is identically 0.
    target_probs = torch.zeros((1, vocab), dtype=torch.float32, device=device)
    target_probs[0, 777] = 1.0
    draft_probs = target_probs.clone()
    draft_token_ids = torch.tensor([777], dtype=torch.int32, device=device)
    cu_num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    inv_q = torch.ones((1, vocab), dtype=torch.float32, device=device)
    out = torch.full((1,), -1, dtype=torch.int32, device=device)

    sample_recovered_tokens_kernel[(1, 1)](
        out,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        inv_q,
        vocab,
        BLOCK_SIZE=1024,
        NO_DRAFT_PROBS=False,
    )
    torch.cuda.synchronize()
    assert int(out[0].item()) == 777


def test_c2_fast_argmax_and_coupled_draw_nan_never_emit_int32_max():
    """NaN logits in fast_argmax and coupled_draw must return valid in-vocab token IDs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton argmax kernels")
    from vllm.v1.sample.ops import fast_argmax
    from vllm.v1.spec_decode.coupled_draw import keyed_argmax

    device = torch.device("cuda")
    vocab = 32768
    logits = torch.full((2, vocab), -10.0, dtype=torch.float16, device=device)
    # Row 0: one NaN + valid winner at 12345.
    logits[0, 5] = float("nan")
    logits[0, 12345] = 5.0
    # Row 1: all NaN.
    logits[1, :] = float("nan")

    old_enabled = fast_argmax.ENABLED
    try:
        fast_argmax.ENABLED = True
        toks = fast_argmax.argmax_rows(logits)
        torch.cuda.synchronize()
        assert int(toks[0].item()) == 12345
        assert 0 <= int(toks[1].item()) < vocab
    finally:
        fast_argmax.ENABLED = old_enabled

    temps = torch.zeros(2, dtype=torch.float32, device=device)
    keys = torch.tensor([1, 2], dtype=torch.int64, device=device)
    positions = torch.tensor([0, 0], dtype=torch.int64, device=device)
    out = keyed_argmax(logits, temps, keys, positions)
    torch.cuda.synchronize()
    assert int(out[0].item()) == 12345
    assert 0 <= int(out[1].item()) < vocab


def test_c3_expand_batch_to_tokens_handles_max_spec_len_plus_bonus():
    """expand_batch_to_tokens must populate all MAX_SPEC_LEN + 1 tokens including bonus."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton expand_batch_to_tokens")
    from vllm.v1.sample.rejection_sampler import MAX_SPEC_LEN, expand_batch_to_tokens

    device = torch.device("cuda")
    n = MAX_SPEC_LEN + 1
    x = torch.tensor([42], dtype=torch.int32, device=device)
    cu = torch.tensor([n], dtype=torch.int32, device=device)
    expanded = expand_batch_to_tokens(x, cu, n)
    torch.cuda.synchronize()
    assert expanded.shape == (n,)
    assert torch.all(expanded == 42).item()


def test_c4_thinking_budget_swap_pops_instead_of_aliasing():
    """ThinkingBudgetStateHolder.sync_batch SWAP must not alias state to unbudgeted slots."""
    from vllm.v1.sample.thinking_budget_state import (
        MoveDirectionality,
        ThinkingBudgetStateHolder,
    )

    holder = object.__new__(ThinkingBudgetStateHolder)
    holder._state = {0: {"budget": 100, "output_tok_ids": []}}
    holder.is_enabled = True

    # SWAP slot 0 (budgeted) with slot 1 (unbudgeted).
    update = SimpleNamespace(
        removed=[],
        added=[],
        moved=[(0, 1, MoveDirectionality.SWAP)],
    )
    holder.sync_batch(update)
    assert 0 not in holder._state
    assert 1 in holder._state and holder._state[1]["budget"] == 100

    # UNIDIRECTIONAL move from unbudgeted slot 0 -> budgeted slot 1 clears slot 1.
    update2 = SimpleNamespace(
        removed=[],
        added=[],
        moved=[(0, 1, MoveDirectionality.UNIDIRECTIONAL)],
    )
    holder.sync_batch(update2)
    assert 1 not in holder._state


def test_c5_c6_c7_c8_sampler_guards():
    """Verify greedy fastpath thinking-budget guard, token-matching, topk_topp, top20 +inf."""
    runner_src = (REPO_ROOT / "vllm/v1/worker/gpu_model_runner.py").read_text()
    assert 'self._trace_greedy_token_fastpath("thinking_budget")' in runner_src

    rej_src = (REPO_ROOT / "vllm/v1/sample/rejection_sampler.py").read_text()
    assert "sampling_metadata.thinking_budget_state_holder" in rej_src
    tm_idx = rej_src.index("def _sample_by_token_matching(")
    tm_block = rej_src[tm_idx : tm_idx + 1200]
    assert "replace_from=GREEDY_TEMPERATURE" not in tm_block

    topp_src = (REPO_ROOT / "vllm/v1/sample/ops/topk_topp_triton.py").read_text()
    assert "tl.maximum(k_pivot, topp_pivot)" in topp_src
    assert "needs_reference = tl.full((), True, tl.int1)" in topp_src
    assert "keep_mask = (logits_blk >= max_logit) & mask_n" in topp_src

    cu_src = (
        REPO_ROOT / "csrc/sm70_turbomind/ops/sm70_top20_philox_sampler.cu"
    ).read_text()
    assert "lane_raw_value > 0.0f ? FLT_MAX : -FLT_MAX" in cu_src


# ---------------------------------------------------------------------------
# Group D: Parsers, Structured Output, Scheduler & Streaming Output Fixes
# ---------------------------------------------------------------------------


def test_d1_d2_d3_scheduler_guards():
    """Verify reset_prefix_cache frame count, DDTree flat-restore, and PREEMPTED drain."""
    sched_src = (REPO_ROOT / "vllm/v1/core/sched/scheduler.py").read_text()
    assert "request.async_tokens_to_discard = request.num_in_flight_steps" in sched_src
    assert "if request.async_tokens_to_discard > 0:" in sched_src
    assert "if flat_len < num_scheduled_spec_tokens < tree_len:" in sched_src
    assert "if num_new_tokens <= 0:" in sched_src
    assert "request.status == RequestStatus.PREEMPTED" in sched_src
    assert "and request.num_in_flight_steps > 0" in sched_src


def test_d4_qwen3xml_streaming_parity_and_edge_cases():
    """Verify Qwen3XML streaming handles newlines, numbers, inf, single-quote dicts, trailing text."""
    from vllm.tool_parsers.qwen3xml_tool_parser import StreamingXMLToolCallParser

    tools = _make_xml_tools()

    # 1. Numeric precision: 0.00005, 1e-3, inf, empty integer, boolean, single-quote dict split,
    #    preserved intentional blank line, and text after </tool_call>.
    chunks = [
        "Intro ",
        "<tool_call>",
        "<function=calc>",
        "<parameter=code>",
        "\n",  # protocol newline right after <parameter=code> -> stripped once
        "\n",  # intentional blank line -> MUST be preserved!
        "x = 1",
        "</parameter>",
        "<parameter=lr>",
        "0.",
        "00005",
        "</parameter>",
        "<parameter=count>",
        "10",
        "</parameter>",
        "<parameter=flag>",
        "\n",
        "tr",
        "ue",
        "</parameter>",
        "<parameter=meta>",
        "{",
        "'k': 1}",
        "</parameter>",
        "</function>",
        "</tool_call>",
        " Trailing text.",
    ]

    parser = StreamingXMLToolCallParser()
    parser.set_tools(tools)
    content_parts: list[str] = []
    args_parts: list[str] = []
    fn_name = None
    for ch in chunks:
        d = parser.parse_single_streaming_chunks(ch)
        if d.content:
            content_parts.append(d.content)
        if d.tool_calls:
            for tc in d.tool_calls:
                if tc.function and tc.function.name:
                    fn_name = tc.function.name
                if tc.function and tc.function.arguments:
                    args_parts.append(tc.function.arguments)

    assert fn_name == "calc"
    parsed_args = json.loads("".join(args_parts))
    assert parsed_args["code"] == "\nx = 1"
    assert parsed_args["lr"] == pytest.approx(0.00005)
    assert parsed_args["count"] == 10
    assert parsed_args["flag"] is True
    assert parsed_args["meta"] == {"k": 1}
    assert "".join(content_parts) == "Intro  Trailing text."

    # 2. Scientific notation 1e-3 and non-finite "inf" must not corrupt or raise OverflowError.
    p2 = StreamingXMLToolCallParser()
    p2.set_tools(tools)
    a2: list[str] = []
    for ch in [
        "<tool_call><function=calc><parameter=lr>",
        "1e-",
        "3",
        "</parameter><parameter=count></parameter></function></tool_call>",
    ]:
        d = p2.parse_single_streaming_chunks(ch)
        if d.tool_calls:
            for tc in d.tool_calls:
                if tc.function and tc.function.arguments:
                    a2.append(tc.function.arguments)
    j2 = json.loads("".join(a2))
    assert j2["lr"] == pytest.approx(1e-3)
    assert j2["count"] is None

    p3 = StreamingXMLToolCallParser()
    p3.set_tools(tools)
    a3: list[str] = []
    for ch in [
        "<tool_call><function=calc><parameter=lr>inf</parameter></function></tool_call>"
    ]:
        d = p3.parse_single_streaming_chunks(ch)
        if d.tool_calls:
            for tc in d.tool_calls:
                if tc.function and tc.function.arguments:
                    a3.append(tc.function.arguments)
    j3 = json.loads("".join(a3))
    assert j3["lr"] == "inf"


def test_d5_structured_output_and_reasoning_parsers():
    """Verify prompt-token clamping, Qwen3 extract_content_ids, and basic_parsers find()."""
    from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
    from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser

    # Qwen3 extract_content_ids must not leak <tool_call> from inside <think>...</think>
    # when </think> is present and followed by empty content.
    q3 = object.__new__(Qwen3ReasoningParser)
    q3.start_token_id = 100
    q3.end_token_id = 101
    q3._tool_call_token_id = 200
    assert q3.extract_content_ids([100, 200, 5, 101]) == []
    # Without </think>, implicit <tool_call> still works.
    assert q3.extract_content_ids([100, 5, 200, 6]) == [200, 6]

    # basic_parsers must not corrupt text when end_token string is absent from delta_text
    # (e.g. skip_special_tokens=True).
    class _DummyThinkingParser(BaseThinkingReasoningParser):
        @property
        def start_token(self) -> str:
            return "<think>"

        @property
        def end_token(self) -> str:
            return "</think>"

    bp = object.__new__(_DummyThinkingParser)
    bp.start_token_id = 100
    bp.end_token_id = 101
    delta = bp.extract_reasoning_streaming(
        previous_text="abc",
        current_text="abcdef",
        delta_text="def",
        previous_token_ids=[100, 1],
        current_token_ids=[100, 1, 2, 101],
        delta_token_ids=[2, 101],
    )
    assert delta is not None
    assert delta.reasoning == "def"
    assert delta.content is None

    so_src = (REPO_ROOT / "vllm/v1/structured_output/__init__.py").read_text()
    assert "start = max(start, request.num_prompt_tokens)" in so_src


def test_d6_output_processor_empty_token_ids_and_streaming_events_and_bg_stream():
    """Verify logprobs[-0:] fix, compound tool_calls+content split, and bg stream exit."""
    from vllm.entrypoints.openai.engine.protocol import (
        DeltaFunctionCall,
        DeltaMessage,
        DeltaToolCall,
    )
    from vllm.entrypoints.openai.responses.streaming_events import (
        SimpleStreamingEventProcessor,
        split_delta,
    )

    op_src = (REPO_ROOT / "vllm/v1/engine/output_processor.py").read_text()
    assert "logprobs = logprobs[-len(token_ids) :] if token_ids else []" in op_src

    # Compound delta with continuation tool_call (name=None) + trailing content must emit
    # tool_call BEFORE content so SimpleStreamingEventProcessor does not crash.
    compound = DeltaMessage(
        content="All done.",
        tool_calls=[
            DeltaToolCall(
                index=0,
                id="call_1",
                type="function",
                function=DeltaFunctionCall(name=None, arguments="}"),
            )
        ],
    )
    parts = split_delta(compound)
    assert len(parts) == 2
    assert parts[0].tool_calls and not parts[0].content
    assert parts[1].content == "All done." and not parts[1].tool_calls

    # Even if open() ever receives name=None defensively, it must not raise ValidationError.
    proc = SimpleStreamingEventProcessor()
    events = proc.open(
        proc.resolve_target_state(parts[0])[0],
        parts[0].tool_calls[0],
    )
    assert len(events) > 0

    # responses_background_stream_generator must terminate on error/done without hanging.
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses

    srv = object.__new__(OpenAIServingResponses)
    q = deque([SimpleNamespace(type="response.failed")])
    ev = asyncio.Event()
    srv.event_store = {"resp_err": (q, ev)}
    srv._background_stream_done = {"resp_err"}

    async def _drain():
        out = []
        async for item in srv.responses_background_stream_generator("resp_err"):
            out.append(item)
        return out

    res = asyncio.run(asyncio.wait_for(_drain(), timeout=2.0))
    assert len(res) == 1 and res[0].type == "response.failed"


def test_flashnext_gdn_input_prefill_stride_contract():
    """_fn_gdn_input_prefill_fake must match real output contiguity so torch.compile
    cannot miscompile downstream FusedRMSNormGated with stale strides when no-MTP."""
    from vllm._sm70_flashnext_prefill_ops import _fn_gdn_input_prefill_fake

    x = torch.empty((512, 2560), dtype=torch.float16)
    qkvz_w = torch.empty((4096, 2560), dtype=torch.float16)
    ba_w = torch.empty((24, 2560), dtype=torch.float16)

    qkv, z, b, a = _fn_gdn_input_prefill_fake(x, qkvz_w, ba_w, False)
    assert qkv.shape == (512, 2560) and qkv.stride() == (4096, 1)
    assert z.is_contiguous() and z.shape == (512, 1536)
    assert b.is_contiguous() and b.shape == (512, 12)
    assert a.is_contiguous() and a.shape == (512, 12)

    qkv_s, z_s, b_s, a_s = _fn_gdn_input_prefill_fake(x, qkvz_w, ba_w, True)
    assert qkv_s.stride() == (4096, 1)
    assert z_s.stride() == (4096, 1)
    assert b_s.stride() == (24, 1)
    assert a_s.stride() == (24, 1)

    prefill_ops_src = (REPO_ROOT / "vllm/_prefill_custom_ops.py").read_text()
    assert "allow_strided_outputs = bool(" in prefill_ops_src
    assert "attn.gdn_policy.projection.output_projection" in prefill_ops_src

    gdn_prep_src = (
        REPO_ROOT / "vllm/model_executor/layers/fla/ops/gdn_preparation.py"
    ).read_text()
    assert "if not a.is_contiguous():" in gdn_prep_src
    assert "if not b.is_contiguous():" in gdn_prep_src


def test_warmup_device_state_blocks_and_sampler_precompile():
    """warmup.py must bound history blocks against device_state_blocks + admit_prefill
    and pre-warm greedy + top-p-only sampling to eliminate first-request JIT stalls."""
    src = (REPO_ROOT / "vllm/v1/worker/gpu/warmup.py").read_text()
    assert (
        "avail_history_blocks = max(1, kv_cache_config.num_blocks - max(1, state_blocks))"
        in src
    )
    assert "(count + 1) * default_history_blocks_per_req" in src
    assert "SamplingParams(temperature=0.0)" in src
    assert "SamplingParams(temperature=0.6, top_p=0.95, top_k=0)" in src


def test_qwen3xml_tool_parser_logs_import_once():
    """Qwen3XMLToolParser.__init__ must use info_once instead of per-request INFO spam."""
    src = (REPO_ROOT / "vllm/tool_parsers/qwen3xml_tool_parser.py").read_text()
    assert (
        'logger.info_once(\n            "vLLM Successfully import tool parser %s !"'
        in src
    )
