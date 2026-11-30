# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Phase 4 SM70 output quality & parity fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_non_thinking_sampling_defaults_no_presence_penalty() -> None:
    from vllm.models.sampling_defaults import QWEN38_NON_THINKING_SAMPLING_DEFAULTS

    assert QWEN38_NON_THINKING_SAMPLING_DEFAULTS["presence_penalty"] == 0.0


def test_effective_sampling_param_respects_checkpoint_generation_config() -> None:
    from vllm.config.model import ModelConfig

    dummy = SimpleNamespace(
        model="Qwen3.8-27B",
        served_model_name=None,
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        generation_config="auto",
        override_generation_config={},
        try_get_generation_config=lambda: {
            "temperature": 0.42,
            "presence_penalty": 0.25,
        },
    )
    dummy.get_diff_sampling_param = lambda: ModelConfig.get_diff_sampling_param(dummy)
    params = ModelConfig.get_effective_sampling_param(dummy, thinking_enabled=False)
    assert params["temperature"] == 0.42
    assert params["presence_penalty"] == 0.25
    assert params["top_p"] == 0.80


def test_dflash2_default_disables_uncertified_qpn8_rerank() -> None:
    from vllm.config.sm70_dflash2 import SM70_DFLASH2_VERIFIER_DEFAULTS

    assert SM70_DFLASH2_VERIFIER_DEFAULTS["VLLM_SM70_DFLASH2_QPN8_RERANK"] == "0"


def test_qsa_auto_kv_defaults_to_int8_per_token_head_on_sm70(monkeypatch) -> None:
    from vllm.models.qwen4_exp.common import kv_policy
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap: cap == 70)
    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(
            qsa_auto_e4m3=True,
            qsa_auto_e4m3_active=False,
            qsa_auto_e4m3_reason=None,
        ),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(indexer_n_heads=4),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            cache_dtype_from_checkpoint=True,
            calculate_kv_scales=False,
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        speculative_config=SimpleNamespace(method="mtp"),
    )
    assert kv_policy.resolve_qsa_auto_int8(cfg) is True
    assert cfg.cache_config.cache_dtype == "int8_per_token_head"
    assert cfg.cache_config.cache_dtype_from_checkpoint is False
    assert cfg.kernel_config.qsa_auto_e4m3_active is False

    # Explicit KV dtype must be respected.
    cfg.cache_config.cache_dtype = "float16"
    assert kv_policy.resolve_qsa_auto_int8(cfg) is False
    assert cfg.cache_config.cache_dtype == "float16"


def test_fp4_codec_use_raw_op_respects_raw_fast_qpn() -> None:
    from vllm.model_executor.layers.fused_moe.sm70.fp4_codec import Fp4MoECodec

    codec = Fp4MoECodec.__new__(Fp4MoECodec)
    object.__setattr__(codec, "raw_scale", True)
    object.__setattr__(codec, "raw_fast_qpn", False)
    assert codec._use_raw_op("active_grouped") is False
    assert codec._use_raw_op("grouped_batch_reduce") is False
    assert codec._use_raw_op("decode") is False

    object.__setattr__(codec, "raw_fast_qpn", True)
    assert codec._use_raw_op("active_grouped") is True
    assert codec._use_raw_op("grouped_batch_reduce") is True


def test_scheduler_mamba_tail_checkpoint_does_not_skip_mid_block_crossing() -> None:
    source = (REPO_ROOT / "vllm/v1/core/sched/scheduler.py").read_text()
    assert "crosses_partial_block" in source
    assert "and not crosses_partial_block" in source


def test_qsa_folded8_prefill_guards_max_rows_and_tp_rows() -> None:
    source = (REPO_ROOT / "vllm/_sm70_flashnext_prefill_ops.py").read_text()
    assert "2048 < m <= 16384" in source
    assert 'sparse_policy().value("qsa_prefill_tp_rows")' in source


def test_topk_topp_triton_fixes_present() -> None:
    source = (REPO_ROOT / "vllm/v1/sample/ops/topk_topp_triton.py").read_text()
    assert "num_kept_4 = tl.zeros((), dtype=tl.uint32)" in source
    assert source.count("tl.log(min_larger_prob * sum_exp_logits) + max_sample") == 1


def test_mamba_non_align_tail_and_barrier_fixes_present() -> None:
    hybrid_src = (
        REPO_ROOT / "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
    ).read_text()
    assert "_preprocess_mamba_non_align_tail_kernel" in hybrid_src
    mamba_utils_src = (REPO_ROOT / "vllm/v1/worker/mamba_utils.py").read_text()
    assert "tl.debug_barrier()" in mamba_utils_src


def test_gdn_verify_uses_exact_expf_and_hcx_prescales() -> None:
    gdn_src = (REPO_ROOT / "csrc/sm70_turbomind/ops/gdn_verify_sm70.cu").read_text()
    assert "__expf(" not in gdn_src
    hcx_src = (REPO_ROOT / "csrc/sm70_turbomind/ops/hcx_sm70.cu").read_text()
    assert "const float lsc = sqrtf(sums[b] * (1.f / 32.f) + a.eps);" in hcx_src
    assert "acc0[e] * rr[rw][2 * kh]" in hcx_src


def test_qwen3_reasoning_parser_parallel_tool_calls_and_streaming() -> None:
    from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser

    class _FakeTok:
        def get_vocab(self):
            return {
                "<think>": 100,
                "</think>": 101,
                "<tool_call>": 102,
                "</tool_call>": 103,
            }

    parser = Qwen3ReasoningParser(_FakeTok())
    # Parallel implicit tool calls without </think> must start at FIRST <tool_call>
    ids = [1, 2, 102, 10, 103, 102, 20, 103]
    assert parser.extract_content_ids(ids) == [102, 10, 103, 102, 20, 103]

    # Post-reasoning delta with literal </think> or second <tool_call> stays content
    delta = parser.extract_reasoning_streaming(
        previous_text="thought</think>ans ",
        current_text="thought</think>ans </think> more",
        delta_text="</think> more",
        previous_token_ids=[1, 101, 2],
        current_token_ids=[1, 101, 2, 101, 3],
        delta_token_ids=[101, 3],
    )
    assert delta is not None
    assert delta.reasoning is None
    assert delta.content == "</think> more"

    # thinking_enabled=False routes everything to content
    disabled = Qwen3ReasoningParser(
        _FakeTok(), chat_template_kwargs={"enable_thinking": False}
    )
    assert disabled.is_reasoning_end([1, 2, 3]) is True
    delta2 = disabled.extract_reasoning_streaming(
        previous_text="",
        current_text="hello",
        delta_text="hello",
        previous_token_ids=[],
        current_token_ids=[5],
        delta_token_ids=[5],
    )
    assert delta2 is not None
    assert delta2.reasoning is None
    assert delta2.content == "hello"


def test_base_thinking_parser_strips_burst_start_and_preserves_literal_think() -> None:
    from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser

    class _FakeTok:
        def get_vocab(self):
            return {"<think>": 100, "</think>": 101}

    parser = DeepSeekR1ReasoningParser(_FakeTok())
    delta = parser.extract_reasoning_streaming(
        previous_text="",
        current_text="<think>Let me check",
        delta_text="<think>Let me check",
        previous_token_ids=[],
        current_token_ids=[100, 10, 11],
        delta_token_ids=[100, 10, 11],
    )
    assert delta is not None
    assert delta.reasoning == "Let me check"

    reasoning, content = parser.extract_reasoning(
        "I explain the <think> tag here.</think>Final answer.",
        None,  # type: ignore[arg-type]
    )
    assert reasoning == "I explain the <think> tag here."
    assert content == "Final answer."


def test_qwen3xml_tool_parser_null_bool_and_leading_newline_object() -> None:
    import json

    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionToolsParam,
    )
    from vllm.tool_parsers.qwen3xml_tool_parser import StreamingXMLToolCallParser

    p = StreamingXMLToolCallParser()
    p.set_tools(
        [
            ChatCompletionToolsParam.model_validate(
                {
                    "type": "function",
                    "function": {
                        "name": "demo",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "flag": {"type": "boolean"},
                                "opt": {"type": "integer"},
                                "label": {"type": "string"},
                                "cfg": {"type": "object"},
                            },
                        },
                    },
                }
            )
        ]
    )
    chunks = [
        "<tool_call><function=demo>",
        "<parameter=flag>tr",
        "ue</parameter>",
        "<parameter=opt>null</parameter>",
        "<parameter=label>null</parameter>",
        "<parameter=cfg>\n",
        "{'a': 1}\n</parameter>",
        "</function></tool_call>",
    ]
    args_parts: list[str] = []
    for ch in chunks:
        d = p.parse_single_streaming_chunks(ch)
        if d and d.tool_calls:
            for tc in d.tool_calls:
                if tc.function and tc.function.arguments:
                    args_parts.append(tc.function.arguments)
    parsed = json.loads("".join(args_parts))
    assert parsed["flag"] is True
    assert parsed["opt"] is None
    assert parsed["label"] == "null"
    assert parsed["cfg"] == {"a": 1}


def test_logit_bias_apply_with_spec_decode() -> None:
    import torch

    from vllm.v1.sample.logits_processor.builtin import LogitBiasLogitsProcessor

    proc = LogitBiasLogitsProcessor(None, torch.device("cpu"), False)
    proc.biases = {0: {3: -10.0}, 2: {1: 5.0}}
    logits = torch.zeros((6, 8), dtype=torch.float32)
    out = proc.apply_with_spec_decode(logits, [2, 1, 3])
    assert torch.allclose(out[0:2, 3], torch.tensor([-10.0, -10.0]))
    assert torch.allclose(out[2, :], torch.zeros(8))
    assert torch.allclose(out[3:6, 1], torch.tensor([5.0, 5.0, 5.0]))


def test_responses_protocol_forwards_default_min_p() -> None:
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

    req = ResponsesRequest(model="test", input="hi")
    sp = req.to_sampling_params(
        default_max_tokens=128,
        default_sampling_params={"temperature": 0.7, "min_p": 0.05},
    )
    assert sp.min_p == 0.05


def test_phase5_cuda_and_triton_source_invariants() -> None:
    assert (
        "in_rot = cos_offsets < half_rd"
        in (
            REPO_ROOT / "vllm/model_executor/layers/rotary_embedding/mrope.py"
        ).read_text()
    )
    assert (
        "cast_overflow_tensors(hidden_states)"
        in (REPO_ROOT / "vllm/model_executor/models/qwen3_vl.py").read_text()
    )
    assert (
        "kVDecodeFactor = IS_INT8 ? 127.f : 256.f"
        in (
            REPO_ROOT / "csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu"
        ).read_text()
    )
    assert (
        "if (!current && count1 == 0) break;"
        not in (
            REPO_ROOT / "csrc/sm70_turbomind/ops/flashnext_prefill_sm70.cu"
        ).read_text()
    )
    assert (
        "make_uint4(__float_as_uint(v), tag, id, tag)"
        in (REPO_ROOT / "csrc/sm70_turbomind/ops/top1x_sm70.cu").read_text()
    )
    assert (
        "nvfp4_clamp_hmma_scale"
        in (REPO_ROOT / "csrc/sm70_turbomind/ops/mxfp4_qpn_m1_sm70.cu").read_text()
    )
    assert (
        "first_offset < packed_size"
        in (REPO_ROOT / "csrc/custom_all_reduce.cuh").read_text()
    )
    assert (
        "DCP2_DIM * 4 + 4"
        in (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/sm70_dcp2.py").read_text()
    )
    assert (
        "_is_cudagraph_replay_active()"
        in (REPO_ROOT / "vllm/_sm70_27b_prefill_ops.py").read_text()
    )
    assert (
        "drain_all_prefill_prefetchers()"
        in (REPO_ROOT / "vllm/compilation/cuda_graph.py").read_text()
    )
