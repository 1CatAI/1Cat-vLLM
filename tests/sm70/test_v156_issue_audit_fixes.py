# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression unit tests for Round-3 issue-audit & proactive stability fixes.

Covers: #255, #419, #428, #430, #488, #531, #539, #567, #626, #632, #643,
#649, #719, #721, #722, #865, #1029, #1098, #1173, #1238, #1249, #1283,
#1285, #1465, #1572, #1577, #1638, #1658, plus proactive hardware/admission/
workspace/meta-stride fixes.
"""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


# ---------------------------------------------------------------------------
# Proactive #1: hardware.py nvidia-smi topo -p2p r header-row parsing
# ---------------------------------------------------------------------------
def test_hardware_detect_interconnect_parses_p2p_header_correctly(monkeypatch):
    from vllm.sm70_profiles import hardware

    p2p_output = (
        "\tGPU0\tGPU1\tGPU2\tGPU3\n"
        "GPU0\tX\tOK\tOK\tOK\n"
        "GPU1\tOK\tX\tOK\tOK\n"
        "GPU2\tOK\tOK\tX\tOK\n"
        "GPU3\tOK\tOK\tOK\tX\n"
        "\nLegend:\n  X = Self\n"
    )

    def _fake_run(cmd, **_kwargs):
        if "-p2p" in cmd:
            return SimpleNamespace(returncode=0, stdout=p2p_output)
        return SimpleNamespace(returncode=1, stdout="")

    gpus = [
        hardware.GpuDeviceSnapshot(
            index=i,
            name="Tesla V100-PCIE-32GB",
            compute_capability=(7, 0),
            total_mib=32768.0,
            free_mib=32000.0,
            nvlink_active_links=0,
        )
        for i in range(4)
    ]
    monkeypatch.setattr(hardware, "query_nvml_gpus", lambda **_kw: gpus)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    snap = hardware.probe_hardware(include_native_ops=False)
    assert snap.interconnect == "pcie_p2p"
    assert snap.has_nvlink is False
    assert snap.has_p2p is True


def test_hardware_detect_interconnect_p2p_false_when_ns(monkeypatch):
    from vllm.sm70_profiles import hardware

    p2p_output = "\tGPU0\tGPU1\nGPU0\tX\tNS\nGPU1\tNS\tX\n"

    def _fake_run(cmd, **_kwargs):
        if "-p2p" in cmd:
            return SimpleNamespace(returncode=0, stdout=p2p_output)
        return SimpleNamespace(returncode=1, stdout="")

    gpus = [
        hardware.GpuDeviceSnapshot(
            index=i,
            name="Tesla V100-PCIE-32GB",
            compute_capability=(7, 0),
            total_mib=32768.0,
            free_mib=32000.0,
            nvlink_active_links=0,
        )
        for i in range(2)
    ]
    monkeypatch.setattr(hardware, "query_nvml_gpus", lambda **_kw: gpus)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-1111,GPU-bbbb-2222")
    snap = hardware.probe_hardware(include_native_ops=False)
    assert snap.interconnect == "pcie_no_p2p"
    assert snap.has_nvlink is False
    assert snap.has_p2p is False


# ---------------------------------------------------------------------------
# Proactive #2: admission.py dp_local fallback when data_parallel_size_local=None
# ---------------------------------------------------------------------------
def test_admission_dp_local_falls_back_to_data_parallel_size():
    from vllm.sm70_profiles.admission import run_sm70_preflight_admission
    from vllm.sm70_profiles.hardware import (
        GpuDeviceSnapshot,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    hw = HardwareSnapshot(
        is_sm70=True,
        gpu_count=2,
        visible_gpu_indices=[0, 1],
        gpus=[
            GpuDeviceSnapshot(
                index=i,
                name="Tesla V100-SXM2-32GB",
                compute_capability=(7, 0),
                total_mib=32768.0,
                free_mib=31500.0,
                nvlink_active_links=4,
            )
            for i in range(2)
        ],
        min_gpu_vram_gib=32.0,
        min_gpu_free_vram_gib=30.8,
        vram_tier="32gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=256 << 30,
            available_bytes=200 << 30,
            usable_bytes=180 << 30,
            swap_total_bytes=0,
        ),
    )

    # TP=2 * DP=2 (data_parallel_size_local=None, single-node) needs 4 GPUs > 2
    args = SimpleNamespace(
        model="/nonexistent-model-path-for-unit-test",
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=2,
        data_parallel_size_local=None,
        data_parallel_external_lb=False,
        sm70_preflight="enforce",
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        max_num_seqs=8,
        kv_cache_dtype="auto",
        quantization=None,
        speculative_config=None,
        kernel_config=None,
    )
    model_cfg = SimpleNamespace(
        model="/nonexistent-model-path-for-unit-test",
        hf_config=SimpleNamespace(),
        hf_text_config=SimpleNamespace(),
        architectures=[],
        dtype=torch.float16,
        quantization=None,
        max_model_len=4096,
    )
    report = run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="warn")
    assert any(i.code == "insufficient_gpus" for i in report.issues)
    assert "DP_local=2" in next(
        i.message for i in report.issues if i.code == "insufficient_gpus"
    )

    # With data_parallel_external_lb=True, dp_local defaults to 1 -> 2 GPUs <= 2
    args.data_parallel_external_lb = True
    report_ext = run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="warn")
    assert not any(i.code == "insufficient_gpus" for i in report_ext.issues)


# ---------------------------------------------------------------------------
# #1098: flash_qla NVRTC >= 12.8 per-PID --pch-dir
# ---------------------------------------------------------------------------
def test_flash_qla_nvrtc_pch_options(monkeypatch):
    import sys

    from flash_qla import compiler

    compiler._nvrtc_pch_options.cache_clear()
    fake_mod = SimpleNamespace(get_nvrtc_version=lambda: (12, 8))
    monkeypatch.setitem(sys.modules, "tilelang.contrib.nvrtc", fake_mod)
    opts = compiler._nvrtc_pch_options()
    assert len(opts) == 1
    assert opts[0].startswith("--pch-dir=")
    assert f"flash_qla_pch_{os.getpid()}" in opts[0]
    pch_dir = opts[0].split("=", 1)[1]
    assert os.path.isdir(pch_dir)
    compiler._nvrtc_pch_options.cache_clear()

    fake_old = SimpleNamespace(get_nvrtc_version=lambda: (12, 6))
    monkeypatch.setitem(sys.modules, "tilelang.contrib.nvrtc", fake_old)
    assert compiler._nvrtc_pch_options() == ()
    compiler._nvrtc_pch_options.cache_clear()


# ---------------------------------------------------------------------------
# #626: gdn.py glibc >= 2.41 + CUDA < 12.9 auto-fallback
# ---------------------------------------------------------------------------
def test_gdn_glibc_cuda_incompatibility_detection(monkeypatch):
    from vllm.config import gdn

    monkeypatch.setattr(gdn.platform, "libc_ver", lambda: ("glibc", "2.41"))
    monkeypatch.setattr(torch.version, "cuda", "12.8", raising=False)
    assert gdn._glibc_incompatible_with_cuda128_nvcc() is True

    monkeypatch.setattr(torch.version, "cuda", "12.9", raising=False)
    assert gdn._glibc_incompatible_with_cuda128_nvcc() is False

    monkeypatch.setattr(gdn.platform, "libc_ver", lambda: ("glibc", "2.39"))
    monkeypatch.setattr(torch.version, "cuda", "12.8", raising=False)
    assert gdn._glibc_incompatible_with_cuda128_nvcc() is False


# ---------------------------------------------------------------------------
# #488: gdn_schedule.py default SM70 kkt_bk narrowed to [32]
# ---------------------------------------------------------------------------
def test_gdn_schedule_default_sm70_kkt_bk():
    from vllm.config.gdn_schedule import GDN_SCHEDULE_FIELDS

    assert GDN_SCHEDULE_FIELDS["kkt_bk"][1] == [32]


# ---------------------------------------------------------------------------
# #255 & #722: SM70 capability checks for WNA16 and Quark W8A8 FP8
# ---------------------------------------------------------------------------
def test_compressed_tensors_wna16_and_quark_fp8_min_capability_sm70(monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa: E501
        CompressedTensorsWNA16,
    )
    from vllm.model_executor.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
        QuarkW8A8Fp8,
    )
    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap: cap == (7, 0),
    )
    assert CompressedTensorsWNA16.get_min_capability() == 70

    with patch(
        "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8."
        "is_fp8_marlin_supported",
        return_value=True,
    ):
        assert QuarkW8A8Fp8.get_min_capability() == 70


# ---------------------------------------------------------------------------
# #428: _uses_split_gdn_input_projections supports bitsandbytes & HummingConfig
# ---------------------------------------------------------------------------
def test_uses_split_gdn_input_projections_bnb_and_humming():
    from vllm.model_executor.models.qwen3_5 import _uses_split_gdn_input_projections

    bnb_cfg = SimpleNamespace(get_name=lambda: "bitsandbytes")
    assert _uses_split_gdn_input_projections(bnb_cfg) is True

    humming_cfg = SimpleNamespace(
        get_name=lambda: "humming",
        full_config={"modules_to_not_convert": ["*in_proj_a*"]},
    )
    assert _uses_split_gdn_input_projections(humming_cfg) is True

    humming_unmatched = SimpleNamespace(
        get_name=lambda: "humming",
        full_config={"modules_to_not_convert": ["lm_head"]},
    )
    assert _uses_split_gdn_input_projections(humming_unmatched) is False


# ---------------------------------------------------------------------------
# #649: ModelOpt mixed quantized/unquantized shards + compressed-tensors format
# ---------------------------------------------------------------------------
def test_modelopt_mixed_precision_rejects_partial_quantized_fused_layer():
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        is_activation_quantization_format,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )

    assert is_activation_quantization_format("mixed-precision") is True

    cfg = ModelOptMixedPrecisionConfig.__new__(ModelOptMixedPrecisionConfig)
    cfg.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    cfg.quantized_layers = {
        "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"},
    }
    cfg.exclude_modules = []
    cfg.quant_method = "modelopt"
    with pytest.raises(ValueError, match="Mixed quantized/unquantized shards"):
        cfg._resolve_quant_algo("model.layers.0.self_attn.qkv_proj")


# ---------------------------------------------------------------------------
# #1283: TurboQuant key_fp8 (k8v4) rejected on pre-Ada (< SM89) GPUs
# ---------------------------------------------------------------------------
def test_turboquant_k8v4_rejects_pre_ada_gpu(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: False)
    with pytest.raises(ValueError, match="requires native FP8 E4M3"):
        TurboQuantAttentionImpl(
            num_heads=8,
            head_size=128,
            scale=1.0 / (128**0.5),
            num_kv_heads=4,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="turboquant_k8v4",
        )


# ---------------------------------------------------------------------------
# #1029: RoutedExperts.load_weights respects custom param.weight_loader
# ---------------------------------------------------------------------------
def test_routed_experts_load_weights_invokes_custom_param_weight_loader():
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE

    calls = []

    def _custom_loader(param, loaded_weight, weight_name, shard_id, expert_id):
        calls.append((weight_name, shard_id, expert_id, loaded_weight.shape))

    p = torch.nn.Parameter(torch.zeros(2, 4, 4), requires_grad=False)
    p.weight_loader = _custom_loader

    dummy = SimpleNamespace(
        quant_method=SimpleNamespace(is_monolithic=False),
        moe_config=SimpleNamespace(
            num_experts=2,
            num_local_experts=2,
            is_lora_enabled=False,
        ),
        ep_rank=0,
        ep_size=1,
        layer_name="layers.0.mlp.experts",
        expert_mapping=[("w13_weight", "w13_weight", 0, "w1")],
        _matching_expert_entries=lambda mapping,
        qual_name: FusedMoE._matching_expert_entries(FusedMoE, mapping, qual_name),
        weight_loader=MagicMock(side_effect=AssertionError("should not call default")),
        w13_weight=p,
        named_parameters=lambda: [("w13_weight", p)],
    )

    loaded = list(FusedMoE.load_weights(dummy, [("w13_weight", torch.ones(2, 4, 4))]))
    assert "w13_weight" in loaded
    assert len(calls) == 2
    assert calls[0][2] == 0 and calls[1][2] == 1


# ---------------------------------------------------------------------------
# #1638: Qwen3CoderToolParser ignores inline duplicate </parameter><parameter=dup>
# ---------------------------------------------------------------------------
def test_qwen3coder_tool_parser_ignores_inline_duplicate_parameter_tag():
    from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

    parser = Qwen3CoderToolParser.__new__(Qwen3CoderToolParser)
    parser.tool_call_prefix = "<function="
    parser.parameter_prefix = "<parameter="
    parser.parameter_end_token = "</parameter>"

    text = (
        "<function=edit_file>\n"
        "<parameter=content>\n"
        "example </parameter><parameter=content> inline literal\n"
        "</parameter>\n"
        "<parameter=path>\n"
        "foo.py\n"
        "</parameter>"
    )
    positions = parser._parameter_start_positions(
        text, {"content": {"type": "string"}, "path": {"type": "string"}}
    )
    assert len(positions) == 2
    assert text[positions[0] :].startswith("<parameter=content>\nexample")
    assert text[positions[1] :].startswith("<parameter=path>\nfoo.py")


# ---------------------------------------------------------------------------
# #1658: Gemma RMSNorm use_long_prefill_fused() disabled while compiling &
#        runtime_defaults enables compile_native for TP8 Qwen3.5 FP16
# ---------------------------------------------------------------------------
def test_gemma_rmsnorm_use_long_prefill_fused_false_when_compiling(monkeypatch):
    from vllm.model_executor.kernels.norm import sm70 as norm_sm70

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.zeros((4096, 5120), dtype=torch.float16)
    w = torch.zeros((5120,), dtype=torch.float16)
    r = torch.zeros((4096, 5120), dtype=torch.float16)
    policy = SimpleNamespace(gemma_long_prefill_fused=True)
    assert norm_sm70.use_long_prefill_fused(policy, w, x, r) is False


def test_runtime_defaults_enables_gemma_compile_native_for_tp8():
    from vllm.model_executor.models.runtime_defaults import apply_runtime_defaults

    class _FakeDefaults(dict):
        phase: str = ""

        def value(self, key: str, default=None):
            return self.get(key, default)

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(hidden_size=5120),
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        compilation_config=SimpleNamespace(runtime=SimpleNamespace(compile_graph=True)),
    )
    defaults = _FakeDefaults()
    apply_runtime_defaults(cfg, defaults, phase="collectives", is_sm70=True)
    assert defaults.get("VLLM_SM70_GEMMA_RMS_NORM_COMPILE_NATIVE") == "1"
    assert "VLLM_SM70_TP2_AR_GEMMA_RMS_FUSION" not in defaults


# ---------------------------------------------------------------------------
# #1577: DeepSeek-V4.1 skips default empty_cache when expandable_segments:True
# ---------------------------------------------------------------------------
def test_v41_empty_cache_tokens_respects_expandable_segments(monkeypatch):
    from vllm.models.deepseek_v41.model import _resolve_empty_cache_tokens

    monkeypatch.delenv("VLLM_V41_EMPTY_CACHE_TOKENS", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    assert _resolve_empty_cache_tokens() == 0

    monkeypatch.setenv("VLLM_V41_EMPTY_CACHE_TOKENS", "8192")
    assert _resolve_empty_cache_tokens() == 8192

    monkeypatch.delenv("VLLM_V41_EMPTY_CACHE_TOKENS", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert _resolve_empty_cache_tokens() == 2048


# ---------------------------------------------------------------------------
# #1572: DeepSeek-V4.1 PP microbatch + batch state FIFO deque
# ---------------------------------------------------------------------------
def test_v41_pp_after_forward_enqueues_multiple_microbatches(monkeypatch):
    import vllm.models.deepseek_v41.model as v41_mod

    monkeypatch.setattr(v41_mod, "_BATCH", True)
    model = v41_mod.DeepseekV41Model.__new__(v41_mod.DeepseekV41Model)
    model.stage_commit = object()
    model._snapshots = [
        (
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
        )
        for _ in range(2)
    ]
    model._snapshot_done = [None, None]
    model._snapshot_turn = 0
    model.batch_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    model.batch_prefill = torch.tensor([False, False, False, False], dtype=torch.bool)
    model.batch_lengths = torch.tensor([10, 10, 10, 10], dtype=torch.int32)
    model.batch_positions = torch.tensor([9, 9, 9, 9], dtype=torch.int32)
    model._commit_batch = MagicMock()

    # Two decode microbatches back-to-back must both enqueue into FIFO deque
    # instead of raising or overwriting a single slot (#1572).
    model.pp_after_forward(["req-a"], [10], [8])
    model.pp_after_forward(["req-b"], [12], [8])
    assert len(model._armed_rows_queue) == 2
    assert model._armed_rows_queue[0][0] == ["req-a"]
    assert model._armed_rows_queue[1][0] == ["req-b"]


# ---------------------------------------------------------------------------
# #1238 & #1285: Scheduler tolerates late finished_recving/sending & multi-group
# invalid blocks
# ---------------------------------------------------------------------------
def test_scheduler_update_connector_and_multigroup_invalid_blocks():
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.connector = None
    sched.requests = {}
    sched.finished_recving_kv_req_ids = set()
    sched._free_blocks = MagicMock()

    out = SimpleNamespace(
        finished_recving={"ghost_req_1"},
        finished_sending={"ghost_req_2"},
    )
    # Must not raise AssertionError when req_id was already removed (#1238).
    sched._update_from_kv_xfer_finished(out)
    sched._free_blocks.assert_not_called()

    req = SimpleNamespace(request_id="hybrid_req", num_computed_tokens=64)
    sched.kv_cache_manager = SimpleNamespace(
        get_block_ids=lambda _rid: ([0, 10, 11], [0, 20, 21])
    )
    affected, affected_tokens, blocks_to_evict = (
        sched._update_requests_with_invalid_blocks(
            requests=[req],
            invalid_block_ids={21},
            num_scheduled_tokens={"hybrid_req": 16},
            evict_blocks=True,
        )
    )
    assert affected == {"hybrid_req"}
    assert affected_tokens == 48
    assert req.num_computed_tokens == 0
    assert blocks_to_evict == {10, 11, 20, 21}


# ---------------------------------------------------------------------------
# #1249: OffloadingConnectorScheduler defers while transfer_jobs active
# ---------------------------------------------------------------------------
def test_offloading_scheduler_defers_when_transfer_jobs_pending():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    sched = OffloadingConnectorScheduler.__new__(OffloadingConnectorScheduler)
    sched._req_status = {"req-1": SimpleNamespace(transfer_jobs={42}, group_states=[])}
    req = SimpleNamespace(request_id="req-1")
    blocks, load_async = sched.get_num_new_matched_tokens(req, 0)
    assert blocks is None
    assert load_async is False
