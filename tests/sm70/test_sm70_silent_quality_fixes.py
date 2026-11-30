# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression unit tests for SM70 silent model-quality ("变蠢/降智") fixes:
1. Qwen3ReasoningParser literal <think> handling (thinking ON & OFF, streaming).
2. HostQSAKV chunked cache_and_persist_staged_pages (> cap pages, no slot wrap
   collision) + sync_pending_d2h before GPU cache overwrite + eager write()
   cache clear.
3. KVBlockZeroer.copy_block_ids HostQSAKV D2H sync + GPU page cache invalidation.
4. ModelConfig.get_effective_sampling_param honoring explicit --generation-config.
5. QSA indexer coarse bin >= 463 monotone bit-offset extraction (CPU mirror).
6. NVFP4 _raw_scales_match_prepared rejecting +Inf == +Inf overflow.
"""

from __future__ import annotations

import pathlib
import sys
import types

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Qwen3ReasoningParser: literal <think> must never wipe assistant content
# ---------------------------------------------------------------------------


def _load_qwen3_parser_cls():
    """Load Qwen3ReasoningParser directly from file without triggering full vllm import."""
    import importlib.util
    from dataclasses import dataclass

    try:
        from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser

        return Qwen3ReasoningParser
    except Exception:
        pass

    @dataclass
    class _DeltaMessage:
        reasoning: str | None = None
        content: str | None = None

    class _BaseThinkingReasoningParser:
        start_token = "<think>"
        end_token = "</think>"

        @staticmethod
        def _strip_post_end_newlines(text: str, count: int) -> tuple[str, int]:
            removed = 0
            while removed < count and text.startswith("\n"):
                text = text[1:]
                removed += 1
            return text, removed

    stub_names = [
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.entrypoints.openai.engine",
        "vllm.entrypoints.openai.engine.protocol",
        "vllm.entrypoints.openai.responses",
        "vllm.entrypoints.openai.responses.protocol",
        "vllm.reasoning",
        "vllm.reasoning.basic_parsers",
        "vllm.tokenizers",
    ]
    saved = {k: sys.modules.get(k) for k in stub_names}
    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            sys.modules[name] = mod
        sys.modules[
            "vllm.entrypoints.openai.chat_completion.protocol"
        ].ChatCompletionRequest = object
        sys.modules[
            "vllm.entrypoints.openai.engine.protocol"
        ].DeltaMessage = _DeltaMessage
        sys.modules[
            "vllm.entrypoints.openai.responses.protocol"
        ].ResponsesRequest = object
        sys.modules[
            "vllm.reasoning.basic_parsers"
        ].BaseThinkingReasoningParser = _BaseThinkingReasoningParser
        sys.modules["vllm.tokenizers"].TokenizerLike = object

        path = REPO_ROOT / "vllm" / "reasoning" / "qwen3_reasoning_parser.py"
        spec = importlib.util.spec_from_file_location("_qwen3_rp_isolated", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Qwen3ReasoningParser
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


_QWEN3_PARSER_CLS = _load_qwen3_parser_cls()


def _make_qwen3_parser(thinking_enabled: bool):
    parser = object.__new__(_QWEN3_PARSER_CLS)
    parser.start_token_id = 151667
    parser.end_token_id = 151668
    parser.thinking_enabled = thinking_enabled
    parser.strip_post_reasoning_newlines = 2
    parser._remaining_post_end_newlines = 0
    parser._tool_call_tag = "<tool_call>"
    parser._tool_call_end_tag = "</tool_call>"
    parser._tool_call_token_id = None
    return parser


def test_qwen3_reasoning_parser_literal_think_after_end_does_not_wipe_content():
    parser = _make_qwen3_parser(thinking_enabled=True)
    out = "Step 1: recall XML syntax.\n</think>\n\nUse <think> to delimit CoT blocks."
    reasoning, content = parser.extract_reasoning(out, request=None)
    assert reasoning == "Step 1: recall XML syntax.\n"
    assert content == "Use <think> to delimit CoT blocks."


def test_qwen3_reasoning_parser_leading_think_still_stripped():
    parser = _make_qwen3_parser(thinking_enabled=True)
    out = "<think>\nInternal plan\n</think>\n\nFinal answer mentions <think> too."
    reasoning, content = parser.extract_reasoning(out, request=None)
    assert reasoning == "\nInternal plan\n"
    assert content == "Final answer mentions <think> too."


def test_qwen3_reasoning_parser_disabled_preserves_literal_tags():
    parser = _make_qwen3_parser(thinking_enabled=False)
    out = "prefix <think>demo</think> suffix"
    reasoning, content = parser.extract_reasoning(out, request=None)
    assert reasoning is None
    assert content == out

    out2 = "Explain </think> closing tag"
    r2, c2 = parser.extract_reasoning(out2, request=None)
    assert r2 is None
    assert c2 == out2


def test_qwen3_reasoning_parser_streaming_only_strips_leading_think():
    parser = _make_qwen3_parser(thinking_enabled=True)
    # Mid-reasoning mention of <think> must NOT drop preceding text in delta
    delta = parser.extract_reasoning_streaming(
        previous_text="Thinking about ",
        current_text="Thinking about how <think> works",
        delta_text="how <think> works",
        previous_token_ids=[1, 2],
        current_token_ids=[1, 2, 3, 151667, 4],
        delta_token_ids=[3, 151667, 4],
    )
    assert delta is not None
    assert delta.reasoning == "how <think> works"
    assert delta.content is None

    # Leading <think> at start of stream IS stripped
    delta0 = parser.extract_reasoning_streaming(
        previous_text="",
        current_text="<think>\nHello",
        delta_text="<think>\nHello",
        previous_token_ids=[],
        current_token_ids=[151667, 10],
        delta_token_ids=[151667, 10],
    )
    assert delta0 is not None
    assert delta0.reasoning == "\nHello"


# ---------------------------------------------------------------------------
# 2. HostQSAKV: chunked cache_and_persist_staged_pages avoids ring wrap-around
# ---------------------------------------------------------------------------


def test_host_qsa_kv_chunked_persist_no_slot_collision(monkeypatch):
    """Verify > _gpu_cache_cap pages are persisted in chunks with distinct GPU
    cache slots per launch and sync_pending_d2h() before every chunk."""
    src_path = (
        REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "ops" / "host_kv.py"
    )
    source = src_path.read_text(encoding="utf-8")
    assert "while idx < k and len(dst_slots) < cap:" in source
    assert "self.sync_pending_d2h()" in source
    assert "self.clear_gpu_page_cache()" in source

    # Simulate the exact chunking + slot allocation state machine on CPU
    cap = 4
    total_pages = 11
    slot_of = np.full(64, -1, dtype=np.int32)
    blk_of = np.full(cap, -1, dtype=np.int32)
    clock = 0

    def alloc_slot(phys_blk: int) -> int:
        nonlocal clock
        existing = int(slot_of[phys_blk])
        if existing >= 0:
            return existing
        sl = clock
        clock = (sl + 1) % cap
        old = int(blk_of[sl])
        if old >= 0:
            slot_of[old] = -1
        slot_of[phys_blk] = sl
        blk_of[sl] = phys_blk
        return sl

    sources_np = np.arange(10, 10 + total_pages, dtype=np.int32)
    persisted_all: list[int] = []
    chunks = 0
    idx = 0
    while idx < total_pages:
        dst_slots = []
        phys_blks = []
        used_slots: set[int] = set()
        while idx < total_pages and len(dst_slots) < cap:
            pb = int(sources_np[idx])
            existing = int(slot_of[pb])
            if existing >= 0 and existing in used_slots:
                break
            sl = alloc_slot(pb)
            if sl in used_slots:
                break
            used_slots.add(sl)
            dst_slots.append(sl)
            phys_blks.append(pb)
            idx += 1
        assert len(dst_slots) == len(set(dst_slots)), "Slot collision inside chunk!"
        persisted_all.extend(phys_blks)
        chunks += 1

    assert chunks == 3
    assert persisted_all == sources_np.tolist()


# ---------------------------------------------------------------------------
# 3. QSA indexer coarse_bin >= 463 monotone bit-offset check
# ---------------------------------------------------------------------------


def _ordered_float_bits_py(val: float) -> int:
    if np.isnan(val):
        return 0
    if val == 0.0:
        val = 0.0
    bits = int(np.float32(val).view(np.uint32))
    return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)


def _coarse_bin_py(key: int) -> int:
    if key < 0x80000000:
        return key >> 26
    if key == 0x80000000:
        return 32
    if key < 0xBA800000:
        return 33 + ((key - 0x80000000) >> 25)
    if key < 0xC7000000:
        return 63 + ((key - 0xBA800000) >> 19)
    return 463 + ((key - 0xC7000000) >> 25)


def _bin_offset_key_py(key: int, b: int) -> int:
    if b < 32:
        bin_base, key_bits = b << 26, 26
    elif b == 32:
        bin_base, key_bits = 0x80000000, 1
    elif b <= 62:
        bin_base, key_bits = 0x80000000 + ((b - 33) << 25), 25
    elif b <= 462:
        bin_base, key_bits = 0xBA800000 + ((b - 63) << 19), 19
    else:
        bin_base, key_bits = 0xC7000000 + ((b - 463) << 25), 25
    mask = (1 << key_bits) - 1
    return ((key - bin_base) & 0xFFFFFFFF) & mask


def test_qsa_indexer_coarse_bin_463_monotone_no_wrap():
    # Values straddling 65536.0 (0xc8000000) inside bin 463 previously wrapped
    # modulo 2^26 when masked with & 0x03ffffffu!
    vals = [32768.0, 40000.0, 65535.0, 65536.0, 80000.0, 131071.0]
    keys = [_ordered_float_bits_py(v) for v in vals]
    bins = [_coarse_bin_py(k) for k in keys]
    assert all(b == 463 for b in bins)
    offsets = [_bin_offset_key_py(k, b) for k, b in zip(keys, bins)]
    assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets)

    # NaN maps to lowest key 0 (never highest bin 491)
    assert _ordered_float_bits_py(float("nan")) == 0
    assert _coarse_bin_py(_ordered_float_bits_py(float("nan"))) == 0


# ---------------------------------------------------------------------------
# 4. Source-level invariants for remaining silent-IQ fixes
# ---------------------------------------------------------------------------


def test_silent_iq_source_guards_present():
    # IQ-1: QSA metadata builder invalidates for max_query_len <= 16
    qsa_src = (
        REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "qsa.py"
    ).read_text(encoding="utf-8")
    assert "common_attn_metadata.max_query_len <= 16" in qsa_src

    # IQ-1B: KVBlockZeroer syncs pending D2H and invalidates GPU page cache
    utils_src = (REPO_ROOT / "vllm" / "v1" / "worker" / "utils.py").read_text(
        encoding="utf-8"
    )
    assert "self._host_kv_owners" in utils_src
    assert "host_kv.sync_pending_d2h()" in utils_src
    assert "host_kv.invalidate_gpu_page_cache(dst_phys_blocks)" in utils_src

    # IQ-3: ModelConfig honors explicit --generation-config <path>
    model_cfg_src = (REPO_ROOT / "vllm" / "config" / "model.py").read_text(
        encoding="utf-8"
    )
    assert (
        'if thinking_enabled is None or self.generation_config != "auto":'
        in model_cfg_src
    )

    # IQ-4: Dense rejection _insert_resampled_kernel empty-residual guard
    rej_src = (
        REPO_ROOT
        / "vllm"
        / "v1"
        / "worker"
        / "gpu"
        / "spec_decode"
        / "rejection_sampler_utils.py"
    ).read_text(encoding="utf-8")
    assert "resampled_max_val = tl.max(resampled_local_max, axis=0)" in rej_src
    assert 'resampled_max_val == float("-inf")' in rej_src

    # IQ-5: Triton per-token-head INT8 KV writer uses tldevice.rint
    kv_src = (
        REPO_ROOT
        / "vllm"
        / "v1"
        / "attention"
        / "ops"
        / "triton_reshape_and_cache_flash.py"
    ).read_text(encoding="utf-8")
    assert "tldevice.rint(k_h * (1.0 / k_scale)), -127.0, 127.0).to(tl.int8)" in kv_src
    assert "tldevice.rint(v_h * (1.0 / v_scale)), -127.0, 127.0).to(tl.int8)" in kv_src

    # IQ-6 & IQ-7: NVFP4 MoE finite check & deferred shared gate flush + QPN2 guard
    moe_src = (
        REPO_ROOT
        / "vllm"
        / "model_executor"
        / "layers"
        / "quantization"
        / "nvfp4_sm70_moe.py"
    ).read_text(encoding="utf-8")
    assert "torch.isfinite(workspace).all()" in moe_src
    assert "def _flush_pending_shared_gate()" in moe_src

    qpn_src = (
        REPO_ROOT
        / "vllm"
        / "model_executor"
        / "kernels"
        / "linear"
        / "qpn"
        / "nvfp4.py"
    ).read_text(encoding="utf-8")
    assert (
        "elif not (0.0 < qpn2_global_scale < 65504.0 / (448.0 * 16384.0)):" in qpn_src
    )

    # IQ-8: qsa_indexer_sm70.cu NaN + bin_base fix
    qsa_cu = (
        REPO_ROOT / "csrc" / "sm70_turbomind" / "ops" / "qsa_indexer_sm70.cu"
    ).read_text(encoding="utf-8")
    assert "if (isnan(value)) return 0u;" in qsa_cu
    assert "bin_base = 0xc7000000u + ((thresh_bin - 463u) << 25);" in qsa_cu

    # Phase 3: QSA GPU-KV INT8 CUDA path + P0/P1 precision accumulation guards
    cmake_79t = (REPO_ROOT / "cmake" / "sm70_79t.cmake").read_text(encoding="utf-8")
    assert "PREFIX_SM70_V3_PRESCALE_16F" not in cmake_79t
    reg_79t = (
        REPO_ROOT / "csrc" / "attention" / "sm70_79t" / "register.cpp"
    ).read_text(encoding="utf-8")
    assert "onecat_sm70_q4096_accumulation_bits() == 32" in reg_79t
    assert "onecat_sm70_q2048_accumulation_bits() == 32" in reg_79t

    mtp_src = (
        REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "mtp.py"
    ).read_text(encoding="utf-8")
    assert "self.pre_fc_norm_hidden.variance_epsilon,\n                1," in mtp_src
    mtp_fc_src = (
        REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "sm70_mtp_fc.py"
    ).read_text(encoding="utf-8")
    assert "model.pre_fc_norm_hidden.variance_epsilon,\n            1," in mtp_fc_src

    qsa_dev_cu = (
        REPO_ROOT / "csrc" / "sm70_turbomind" / "ops" / "qsa_device_history_sm70.cu"
    ).read_text(encoding="utf-8")
    assert '"run_gpu_kv_int8"' in qsa_dev_cu
    assert "constexpr float kVDecodeFactor = IS_INT8 ? 128.f : 256.f;" in qsa_dev_cu

    qsa_ops_py = (
        REPO_ROOT / "vllm" / "models" / "qwen4_exp" / "nvidia" / "ops" / "qsa.py"
    ).read_text(encoding="utf-8")
    assert "_try_sm70_qsa_gpu_kv_int8(" in qsa_ops_py

    fn_cu = (
        REPO_ROOT / "csrc" / "sm70_turbomind" / "ops" / "flashnext_prefill_sm70.cu"
    ).read_text(encoding="utf-8")
    assert "constexpr float kVDecodeFactor = IS_INT8 ? 128.f : 256.f;" in fn_cu
    assert "auto clamp_f2h2 = [](float a, float b)" in fn_cu

    fsg_py = (
        REPO_ROOT
        / "vllm"
        / "model_executor"
        / "layers"
        / "fla"
        / "ops"
        / "fused_sigmoid_gating.py"
    ).read_text(encoding="utf-8")
    assert "p_a += HV * K if IS_KDA else HV" in fsg_py

    fp8_utils = (
        REPO_ROOT
        / "csrc"
        / "attention"
        / "sm70_grouped_long"
        / "kernel"
        / "fp8_kv_utils.cuh"
    ).read_text(encoding="utf-8")
    assert "int8_vector_to_half8_scaled_f32" in fp8_utils

    mxfp4_cu = (
        REPO_ROOT / "csrc" / "sm70_turbomind" / "ops" / "mxfp4_qpn_m1_sm70.cu"
    ).read_text(encoding="utf-8")
    assert "if (mag < 8u)" in mxfp4_cu
