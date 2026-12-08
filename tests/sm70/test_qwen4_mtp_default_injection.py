# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lock SM70 defaults that turned Qwen4 MTP auto-injection into garbage.

Issue #1741: auto-profile injects MTP4 for Qwen4Moe and then applies
sm70_draft_hot_vocab=147456 (Qwen4 BPE is 248320) plus greedy
use_local_argmax_reduction. With those defaults, short greedy probes
are deterministic garbage; with speculation left off they are correct.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.config.kernel import KernelConfig
from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile
from vllm.sm70_profiles.hardware import (
    GpuDeviceSnapshot,
    HardwareSnapshot,
    HostMemorySnapshot,
)

_GIB = 1024**3
_QWEN4_VOCAB = 248320
_QWEN4_HOT_VOCAB_DEFAULT = 147456


def _make_hw(*, interconnect: str = "pcie_no_p2p") -> HardwareSnapshot:
    vram_gib = 32.0
    gpus = [
        GpuDeviceSnapshot(
            index=i,
            name="Tesla V100S-PCIE-32GB",
            compute_capability=(7, 0),
            total_mib=vram_gib * 1024.0,
            used_mib=0.0,
            free_mib=vram_gib * 1024.0,
            nvlink_active_links=6 if interconnect == "nvlink" else 0,
            processes=[],
        )
        for i in range(4)
    ]
    return HardwareSnapshot(
        is_sm70=True,
        gpu_count=4,
        visible_gpu_indices=list(range(4)),
        gpus=gpus,
        min_gpu_vram_gib=vram_gib,
        min_gpu_free_vram_gib=vram_gib,
        vram_tier="32gb",
        interconnect=interconnect,
        has_nvlink=(interconnect == "nvlink"),
        has_p2p=(interconnect in ("nvlink", "pcie_p2p", "single_gpu")),
        host_memory=HostMemorySnapshot(
            total_bytes=int(256 * _GIB),
            available_bytes=int(200 * _GIB),
            swap_total_bytes=int(64 * _GIB),
            effective_total_bytes=int(256 * _GIB),
            effective_available_bytes=int(200 * _GIB),
            os_headroom_bytes=int(12 * _GIB),
            usable_bytes=int(188 * _GIB),
        ),
    )


def _make_engine_args(**overrides) -> SimpleNamespace:
    defaults = {
        "model": "/models/Qwen4-35B-A3B-NVFP4",
        "dtype": "half",
        "attention_backend": None,
        "kv_cache_dtype": "auto",
        "enable_prefix_caching": None,
        "mamba_cache_mode": "none",
        "mamba_ssm_cache_dtype": "auto",
        "block_size": None,
        "mamba_block_size": None,
        "max_num_batched_tokens": None,
        "max_num_seqs": None,
        "gpu_memory_utilization": 0.92,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "data_parallel_size_local": None,
        "decode_context_parallel_size": 1,
        "disable_custom_all_reduce": False,
        "mixed_prefill_step_latency_ms": 0,
        "split_mtp_phase_pure": None,
        "enforce_eager": False,
        "speculative_config": None,
        "kernel_config": KernelConfig(),
        "max_model_len": None,
        "language_model_only": False,
        "reasoning_parser": "",
        "partial_prefix_cache": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_qwen4_moe_cfg(*, vocab_size: int = _QWEN4_VOCAB) -> SimpleNamespace:
    return SimpleNamespace(
        model="/models/Qwen4-35B-A3B-NVFP4",
        architectures=["Qwen4MoeForConditionalGeneration"],
        is_moe=True,
        max_model_len=1048576,
        vocab_size=vocab_size,
        hf_text_config=SimpleNamespace(
            model_type="qwen4_moe_text",
            hidden_size=2048,
            hc_count=4,
            hc_lowrank=256,
            vocab_size=vocab_size,
            mtp_num_hidden_layers=1,
            num_nextn_predict_layers=1,
            layer_types=["linear_attention", "full_attention"],
        ),
    )


def _make_qwen38_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        model="/models/Qwen3.8-27B-NVFP4",
        architectures=["Qwen3_5ForConditionalGeneration"],
        is_moe=False,
        hf_text_config=SimpleNamespace(
            model_type="qwen3_5_text",
            hidden_size=5120,
            vocab_size=151936,
            mtp_num_hidden_layers=1,
            layer_types=["linear_attention", "full_attention"],
        ),
    )


def _profile(args, model_cfg, hw, argv):
    return resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=hw,
        argv=argv,
    )


@pytest.mark.parametrize("interconnect", ["pcie_no_p2p", "nvlink"])
def test_auto_profile_qwen4_moe_does_not_inject_mtp(
    monkeypatch: pytest.MonkeyPatch, interconnect: str
):
    monkeypatch.delenv("VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS", raising=False)
    monkeypatch.delenv("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", raising=False)
    args = _make_engine_args()
    cfg = _make_qwen4_moe_cfg()
    argv = ["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"]
    rep = _profile(args, cfg, _make_hw(interconnect=interconnect), argv)

    assert rep.enabled is True
    assert rep.family == "qwen38_flash_next"
    assert args.speculative_config is None
    assert "speculative_config" not in rep.applied_defaults
    assert args.kernel_config.sm70_draft_hot_vocab == 0
    assert args.kernel_config.sm70_draft_hot_vocab_ids == ""
    assert "kernel_config.sm70_draft_hot_vocab" not in rep.applied_defaults


def test_auto_profile_qwen4_moe_explicit_mtp_keeps_full_vocab(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS", raising=False)
    args = _make_engine_args(
        speculative_config={"method": "mtp", "num_speculative_tokens": 4}
    )
    cfg = _make_qwen4_moe_cfg()
    _profile(
        args,
        cfg,
        _make_hw(interconnect="pcie_no_p2p"),
        ["/models/Qwen4-35B-A3B-NVFP4", "-tp", "4"],
    )

    assert args.speculative_config["method"] == "mtp"
    assert args.speculative_config["num_speculative_tokens"] == 4
    assert args.speculative_config.get("use_local_argmax_reduction") is not True
    assert args.kernel_config.sm70_draft_hot_vocab != _QWEN4_HOT_VOCAB_DEFAULT
    assert args.kernel_config.sm70_draft_hot_vocab == 0
    assert args.kernel_config.sm70_draft_hot_vocab_ids == ""


def test_auto_profile_qwen4_moe_keeps_explicit_hot_vocab(
    monkeypatch: pytest.MonkeyPatch,
):
    kc = KernelConfig(
        sm70_draft_hot_vocab=_QWEN4_HOT_VOCAB_DEFAULT,
        sm70_draft_hot_vocab_ids="qwen4_bpe_special",
    )
    args = _make_engine_args(
        speculative_config={"method": "mtp", "num_speculative_tokens": 4},
        kernel_config=kc,
    )
    _profile(
        args,
        _make_qwen4_moe_cfg(),
        _make_hw(),
        [
            "/models/Qwen4-35B-A3B-NVFP4",
            "-tp",
            "4",
            "--kernel-config",
            (
                '{"sm70_draft_hot_vocab": 147456, '
                '"sm70_draft_hot_vocab_ids": "qwen4_bpe_special"}'
            ),
        ],
    )
    assert args.kernel_config.sm70_draft_hot_vocab == _QWEN4_HOT_VOCAB_DEFAULT
    assert args.kernel_config.sm70_draft_hot_vocab_ids == "qwen4_bpe_special"


def test_auto_profile_qwen38_27b_still_auto_enables_mtp(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS", raising=False)
    monkeypatch.delenv("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", raising=False)
    args = _make_engine_args(model="/models/Qwen3.8-27B-NVFP4")
    rep = _profile(
        args,
        _make_qwen38_cfg(),
        _make_hw(interconnect="nvlink"),
        ["/models/Qwen3.8-27B-NVFP4", "-tp", "4"],
    )
    assert rep.family == "qwen38_27b"
    assert args.speculative_config is not None
    assert args.speculative_config["method"] == "mtp"
    assert args.speculative_config["num_speculative_tokens"] == 4


def _mtp_local_argmax_config(*, moe_target: bool):
    import torch

    if moe_target:
        target = SimpleNamespace(
            architectures=["Qwen4MoeForConditionalGeneration"],
            hf_text_config=SimpleNamespace(
                model_type="qwen4_moe_text", vocab_size=_QWEN4_VOCAB
            ),
        )
    else:
        target = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        )
    return SimpleNamespace(
        use_local_argmax_reduction=None,
        method="mtp",
        draft_sample_method="greedy",
        parallel_drafting=False,
        draft_model_config=SimpleNamespace(
            dtype=torch.float16,
            hf_config=SimpleNamespace(architectures=["Qwen4ExpMTP"]),
        ),
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=4),
        target_model_config=target,
    )


def test_mtp_local_argmax_default_skips_qwen4_moe_target(monkeypatch):
    from vllm.config.speculative import SpeculativeConfig
    from vllm.platforms import current_platform

    config = _mtp_local_argmax_config(moe_target=True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda *_: True)
    SpeculativeConfig._resolve_local_argmax_reduction(config)
    assert config.use_local_argmax_reduction is False


def test_mtp_local_argmax_default_keeps_qwen4_exp_target(monkeypatch):
    from vllm.config.speculative import SpeculativeConfig
    from vllm.platforms import current_platform

    config = _mtp_local_argmax_config(moe_target=False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda *_: True)
    SpeculativeConfig._resolve_local_argmax_reduction(config)
    assert config.use_local_argmax_reduction is True
