# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression unit tests for v1.5.5 / v1.5.6 bugfixes (#1638, #1647, #1648,
#1651, #1653, #1659, #1671, #1676, #1677, #1678, #1679, #1681, #1683).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# #1671: Every _sm70_* CMake extension target must be registered in setup.py
# ---------------------------------------------------------------------------
def test_all_sm70_cmake_extensions_registered_in_setup_py():
    cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")

    targets = re.findall(
        r"define_extension_target\s*\(\s*(_sm70_[A-Za-z0-9_]+)\s+DESTINATION\s+vllm",
        cmake_text,
    )
    assert "_sm70_27b_prefill_C" in targets
    assert "_sm70_flashnext_prefill_C" in targets
    for target in targets:
        expected = f'CMakeExtension(name="vllm.{target}"'
        assert expected in setup_text, (
            f"CMake target {target} is missing from setup.py ({expected})"
        )


# ---------------------------------------------------------------------------
# #1677: _uses_split_gdn_input_projections honors ModelOpt exclude_modules
# ---------------------------------------------------------------------------
def test_uses_split_gdn_input_projections_modelopt_exclude_modules():
    from vllm.model_executor.models.qwen3_5 import _uses_split_gdn_input_projections

    cfg_exact = SimpleNamespace(
        exclude_modules=["lm_head", "model.layers.0.linear_attn.in_proj_a"]
    )
    assert _uses_split_gdn_input_projections(cfg_exact) is True

    cfg_wildcard = SimpleNamespace(exclude_modules=["lm_head", "*in_proj_b*"])
    assert _uses_split_gdn_input_projections(cfg_wildcard) is True

    cfg_lin_wild = SimpleNamespace(exclude_modules=["*.linear_attn.*"])
    assert _uses_split_gdn_input_projections(cfg_lin_wild) is True

    cfg_raw = SimpleNamespace(config={"exclude_modules": ["*in_proj_a*"]})
    assert _uses_split_gdn_input_projections(cfg_raw) is True

    cfg_unrelated = SimpleNamespace(exclude_modules=["lm_head", "*visual*"])
    assert _uses_split_gdn_input_projections(cfg_unrelated) is False


# ---------------------------------------------------------------------------
# #1647: TP4 non-ring NVLink (2 isolated pairs) falls back to replicated HC
# ---------------------------------------------------------------------------
def test_auto_profile_tp4_non_ring_nvlink_uses_replicated_hc():
    from vllm.config.kernel import KernelConfig
    from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
    from vllm.sm70_profiles.hardware import (
        GpuDeviceSnapshot,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    def _make_hw(qualified: bool | None) -> HardwareSnapshot:
        gpus = [
            GpuDeviceSnapshot(
                index=i,
                name="Tesla V100-SXM2-32GB",
                compute_capability=(7, 0),
                total_mib=32768.0,
                free_mib=32000.0,
                nvlink_active_links=4,
            )
            for i in range(4)
        ]
        return HardwareSnapshot(
            is_sm70=True,
            gpu_count=4,
            visible_gpu_indices=[0, 1, 2, 3],
            gpus=gpus,
            min_gpu_vram_gib=32.0,
            min_gpu_free_vram_gib=31.0,
            vram_tier="32gb",
            interconnect="nvlink",
            has_nvlink=True,
            has_p2p=True,
            tp4_nvlink_hc_qualified=qualified,
            host_memory=HostMemorySnapshot(
                total_bytes=256 << 30,
                available_bytes=220 << 30,
                effective_total_bytes=256 << 30,
                effective_available_bytes=220 << 30,
                usable_bytes=200 << 30,
            ),
        )

    def _make_args(hc_storage=None):
        kc = (
            KernelConfig(hc_weight_storage=hc_storage)
            if hc_storage is not None
            else KernelConfig()
        )
        return SimpleNamespace(
            model="nvidia/Qwen3.8-Flash-Next-NVFP4",
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            decode_context_parallel_size=None,
            kv_cache_dtype="auto",
            gpu_memory_utilization=None,
            max_model_len=None,
            max_num_batched_tokens=None,
            max_num_seqs=None,
            block_size=None,
            mamba_block_size=None,
            mamba_cache_mode=None,
            mamba_ssm_cache_dtype=None,
            enable_prefix_caching=None,
            partial_prefix_cache=None,
            mixed_prefill_step_latency_ms=None,
            attention_backend=None,
            dtype="auto",
            speculative_config=None,
            enable_auto_tool_choice=False,
            tool_call_parser=None,
            reasoning_parser=None,
            kernel_config=kc,
            quantization=None,
            enforce_eager=False,
        )

    model_cfg = SimpleNamespace(
        model="nvidia/Qwen3.8-Flash-Next-NVFP4",
        architectures=["Qwen4ExpForCausalLM"],
        hf_text_config=SimpleNamespace(model_type="qwen4_exp"),
    )

    # Case 1: Two isolated NVLink pairs -> replicated HC storage
    args_pair = _make_args()
    report_pair = resolve_sm70_auto_profile(
        args_pair, model_cfg, hardware=_make_hw(False), argv=[]
    )
    assert args_pair.kernel_config.hc_weight_storage == "replicated"
    assert any("nvlink_non_ring_tp4" in d for d in report_pair.degradations)

    # Case 2: Qualified 4-ring/full-mesh NVLink -> sharded + auto flag True
    args_ring = _make_args()
    resolve_sm70_auto_profile(args_ring, model_cfg, hardware=_make_hw(True), argv=[])
    assert args_ring.kernel_config.hc_weight_storage == "sharded"
    assert args_ring.kernel_config.hc_weight_storage_auto is True

    # Case 3: Explicit user override -> hc_weight_storage_auto remains False
    args_explicit = _make_args(hc_storage="sharded")
    resolve_sm70_auto_profile(
        args_explicit, model_cfg, hardware=_make_hw(True), argv=[]
    )
    assert args_explicit.kernel_config.hc_weight_storage == "sharded"
    assert args_explicit.kernel_config.hc_weight_storage_auto is False


# ---------------------------------------------------------------------------
# #1678: share_embeddings works under PP>1 when draft sets share_target_io_weights
# ---------------------------------------------------------------------------
def test_share_embeddings_pp_when_share_target_io_weights():
    from vllm.model_executor.models.shared_weights import (
        EAGLE_DRAFT_WEIGHTS,
        share_embeddings,
    )
    from vllm.model_executor.models.utils import PPMissingLayer

    target_embed = torch.nn.Embedding(16, 8)
    target_lm = SimpleNamespace(model=SimpleNamespace(embed_tokens=target_embed))

    draft = SimpleNamespace(
        share_target_io_weights=True,
        has_own_embed_tokens=False,
        model=SimpleNamespace(embed_tokens=PPMissingLayer()),
    )
    assert share_embeddings(draft, target_lm, EAGLE_DRAFT_WEIGHTS, pp_size=3) is True
    assert draft.model.embed_tokens is target_embed

    # If target has PPMissingLayer on last PP stage, do not share it.
    target_missing = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=PPMissingLayer())
    )
    draft2 = SimpleNamespace(
        share_target_io_weights=True,
        has_own_embed_tokens=False,
        model=SimpleNamespace(embed_tokens=PPMissingLayer()),
    )
    assert (
        share_embeddings(draft2, target_missing, EAGLE_DRAFT_WEIGHTS, pp_size=3)
        is False
    )


# ---------------------------------------------------------------------------
# #1679: SharedExperts.clear_output() prevents stale-output AssertionError
# ---------------------------------------------------------------------------
def test_shared_experts_clear_output_recovers_from_exception():
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
        SharedExpertsOrder,
    )

    se = SharedExperts.__new__(SharedExperts)
    se.enable_dbo = False
    se._output = [None]
    se._layer = lambda x: x + 1
    se._determine_shared_experts_order = lambda x: SharedExpertsOrder.NO_OVERLAP

    x = torch.zeros(2, 4)
    se.apply(x, SharedExpertsOrder.NO_OVERLAP)
    assert se._output[0] is not None
    se.clear_output()
    assert se._output[0] is None
    # Next apply must not raise AssertionError
    se.apply(x, SharedExpertsOrder.NO_OVERLAP)
    out = se.output
    assert torch.equal(out, x + 1)


# ---------------------------------------------------------------------------
# #1638: qwen3_coder preserves literal closing/parameter tags in string args
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "literal_content",
    [
        "before</tool_call>after",
        "before</function>after",
        "</parameter><parameter=x>",
        "before</parameter>\n</function>\nafter",
        "before<tool_call>after",
        "before</parameter>after",
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 3, 7, 19, 1000])
def test_qwen3_coder_preserves_literal_xml_tags_in_string_arguments(
    literal_content: str, chunk_size: int
):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["file_path", "content"],
                },
            },
        }
    ]
    req = ChatCompletionRequest(
        model="qwen3-coder",
        messages=[{"role": "user", "content": "write file"}],
        tools=tools,
    )
    xml_out = (
        "<tool_call>\n"
        "<function=Write>\n"
        "<parameter=file_path>\n/tmp/a.py\n</parameter>\n"
        f"<parameter=content>\n{literal_content}\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )

    class _DummyTokenizer:
        def get_vocab(self):
            return {"<tool_call>": 151657, "</tool_call>": 151658}

        def encode(self, text, add_special_tokens=False):
            return list(text.encode("utf-8"))

    # 1) Non-streaming
    parser = Qwen3CoderToolParser(_DummyTokenizer())
    extracted = parser.extract_tool_calls(xml_out, req)
    assert extracted.tools_called is True
    assert len(extracted.tool_calls) == 1
    args = json.loads(extracted.tool_calls[0].function.arguments)
    assert args["file_path"] == "/tmp/a.py"
    assert args["content"] == literal_content

    # 2) Streaming across chunk sizes
    stream_parser = Qwen3CoderToolParser(_DummyTokenizer())
    prev = ""
    buf_args = ""
    for i in range(0, len(xml_out), chunk_size):
        delta = xml_out[i : i + chunk_size]
        cur = prev + delta
        res = stream_parser.extract_tool_calls_streaming(
            previous_text=prev,
            current_text=cur,
            delta_text=delta,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=req,
        )
        if res and res.tool_calls:
            for tc in res.tool_calls:
                if tc.function and tc.function.arguments:
                    buf_args += tc.function.arguments
        prev = cur
    stream_args = json.loads(buf_args)
    assert stream_args["file_path"] == "/tmp/a.py"
    assert stream_args["content"] == literal_content


# ---------------------------------------------------------------------------
# #1648 / #1651: docker/sm70_release/serve.sh optional draft & "$@" forwarding
# ---------------------------------------------------------------------------
def test_docker_serve_sh_flashnext_optional_mtp_and_forwards_args():
    serve_sh = (REPO_ROOT / "docker/sm70_release/serve.sh").read_text(encoding="utf-8")
    assert 'if [ -d "$MODEL_DIR/Qwen3.8-Flash-Next-mtp" ]' in serve_sh
    assert '"$@"' in serve_sh
    assert "--language-model-only" not in serve_sh


# ---------------------------------------------------------------------------
# #1676: _raw_scales_match_prepared admits exact normal + lossless subnormal
# ---------------------------------------------------------------------------
def test_raw_scales_match_prepared_subnormal_recovery(monkeypatch):
    from vllm.model_executor.layers.quantization import nvfp4_sm70_moe

    prepared = torch.tensor([0.5, 0.25, 2.0**-14, 2.0**-16, 0.0], dtype=torch.float16)
    # Simulated exact FP32 * 16384 output (preserves extra mantissa bits on subnormal
    # and on a subnormal value that rounded up onto the 2^-14 normal boundary)
    exact_scaled = torch.tensor(
        [
            0.5 * 16384.0,
            0.25 * 16384.0,
            1.0 - 2.0**-11,
            (2.0**-16 + 2.0**-25) * 16384.0,
            0.0,
        ],
        dtype=torch.float16,
    )
    assert not torch.equal(exact_scaled, prepared * 16384.0)

    def _fake_expand(workspace, codes, globals_, interleaved, fast_decode_rounding):
        if fast_decode_rounding:
            workspace.copy_(exact_scaled)
        else:
            workspace.copy_(prepared)

    monkeypatch.setattr(
        nvfp4_sm70_moe.sm70_ops, "nvfp4_expand_raw_scales_sm70_out", _fake_expand
    )
    ws = torch.empty_like(prepared)
    assert (
        nvfp4_sm70_moe._raw_scales_match_prepared(
            ws, torch.zeros(5, dtype=torch.uint8), torch.ones(1), prepared, False
        )
        is True
    )

    # Genuine mismatch on a normal entry must still be rejected.
    bad_scaled = exact_scaled.clone()
    bad_scaled[0] = torch.tensor(0.5 * 16384.0 + 8.0, dtype=torch.float16)

    def _fake_expand_bad(workspace, codes, globals_, interleaved, fast_decode_rounding):
        workspace.copy_(bad_scaled if fast_decode_rounding else prepared)

    monkeypatch.setattr(
        nvfp4_sm70_moe.sm70_ops, "nvfp4_expand_raw_scales_sm70_out", _fake_expand_bad
    )
    assert (
        nvfp4_sm70_moe._raw_scales_match_prepared(
            ws, torch.zeros(5, dtype=torch.uint8), torch.ones(1), prepared, False
        )
        is False
    )


# ---------------------------------------------------------------------------
# #1659: TopKTopPSampler enables no_host_sync on CUDA
# ---------------------------------------------------------------------------
def test_topk_topp_sampler_enables_no_host_sync_on_cuda(monkeypatch):
    from vllm.v1.sample.ops import topk_topp_sampler

    monkeypatch.setattr(topk_topp_sampler.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(topk_topp_sampler.envs, "VLLM_USE_FLASHINFER_SAMPLER", False)
    sampler = topk_topp_sampler.TopKTopPSampler()
    assert sampler.runtime.no_host_sync is True


# ---------------------------------------------------------------------------
# #1683: CustomAllreduce enable_direct_push=False skips push buffer registration
# ---------------------------------------------------------------------------
def test_custom_allreduce_enable_direct_push_default_and_signature():
    import inspect

    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    sig = inspect.signature(CustomAllreduce.__init__)
    assert "enable_direct_push" in sig.parameters
    assert sig.parameters["enable_direct_push"].default is True
