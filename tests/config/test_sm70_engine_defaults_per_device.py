# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 engine defaults follow the devices the engine runs on, not device 0
of the API process (continuation of #412, #514, #542).

Cards are given as ``(major, minor)`` in visibility order. ``MIXED`` is the
development rig in PCI order (Turing on 0 and 2, Volta on 1, 3 and 4);
``RIG_PP5`` is the same five cards in the order the production PP5 engines
see them (Turing first and last).
"""

import pytest
import torch

from tests.config.sm70_device_fakes import (
    MIXED,
    MIXED_RTX_LAST,
    RIG_PP5,
    SM70,
    SM75,
    SM80,
    engine_device_args,
    fake_cuda_platform,
    install_cuda_platform,
    placement_config,
)
from vllm import platforms
from vllm.config.cache import CacheConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.engine.arg_utils import (
    EngineArgs,
    _resolve_sm70_flash_v100_kv_cache_dtype_alias,
)
from vllm.entrypoints.openai import api_server
from vllm.platforms.runtime_defaults import ProfileDevices, profile_devices
from vllm.usage.usage_lib import UsageContext

pytestmark = pytest.mark.cpu_test

# --- KV dtype alias and int8 default ----------------------------------------


class _AttentionModel:
    is_attention_free = False
    use_mla = False
    runner_type = "generate"
    hf_text_config = type("Text", (), {})()


_ATTENTION_MODEL = _AttentionModel()


def _kv_dtype(
    monkeypatch, devices, requested="auto", resolved="auto", model=_ATTENTION_MODEL
):
    install_cuda_platform(monkeypatch, devices)
    cfg = placement_config(world_size=max(len(devices), 1))
    profile = profile_devices(cfg.parallel_config, cfg.device_config.device)
    return _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        requested, resolved, profile=profile, model_config=model
    )


@pytest.fixture
def flash_v100_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_SM70_FLASH_ATTN_V100", raising=False)
    envs.disable_envs_cache()
    monkeypatch.setattr(
        "vllm.engine.arg_utils.current_platform", fake_cuda_platform([SM70])
    )


@pytest.mark.parametrize(
    ("cards", "alias", "int8_default"),
    [
        pytest.param([SM70, SM70, SM70], "fp8_e4m3", "int8_per_token_head", id="v100"),
        pytest.param(MIXED, "fp8_e4m3", "auto", id="mixed-rtx-first"),
        pytest.param(MIXED_RTX_LAST, "fp8_e4m3", "auto", id="mixed-rtx-last"),
        pytest.param(RIG_PP5, "fp8_e4m3", "auto", id="production-pp5"),
        pytest.param([SM75, SM75], "fp8", "auto", id="turing"),
        pytest.param([SM80], "fp8", "auto", id="ampere"),
    ],
)
def test_kv_dtype_alias_needs_one_v100_and_int8_default_needs_all(
    monkeypatch, flash_v100_on, cards, alias, int8_default
):
    assert _kv_dtype(monkeypatch, cards, "fp8", "fp8")[0] == alias
    assert _kv_dtype(monkeypatch, cards)[0] == int8_default


def test_kv_dtype_alias_without_engine_devices_is_left_alone(
    monkeypatch, flash_v100_on
):
    assert _kv_dtype(monkeypatch, [], "fp8", "fp8")[0] == "fp8"


# --- _maybe_apply_sm70_mtp_defaults ------------------------------------------


class _HybridText:
    mtp_num_hidden_layers = 1
    layer_types = ["linear_attention", "full_attention"]
    model_type = "qwen4_moe"


class _HybridModel:
    hf_text_config = _HybridText()
    is_moe = False


def _apply_defaults(
    monkeypatch,
    cards,
    *,
    pp=1,
    tp=1,
    speculative_config=None,
    memory_gib=None,
    max_num_seqs=None,
    env=None,
    usage=UsageContext.OPENAI_API_SERVER,
    device=None,
    visible_count=None,
    is_cuda=True,
    **placement,
):
    for key in (
        "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_ENABLE_QWEN35_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_QWEN35_MTP_DEFAULTS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    install_cuda_platform(
        monkeypatch,
        cards,
        memory_gib=memory_gib,
        device_count=visible_count,
        is_cuda=is_cuda,
    )
    monkeypatch.setattr(
        "vllm.engine.arg_utils.get_model_path", lambda model, revision: model
    )
    args = EngineArgs(model="dummy", max_num_seqs=max_num_seqs)
    args.speculative_config = speculative_config
    args._maybe_apply_sm70_mtp_defaults(
        usage, _HybridModel(), *engine_device_args(pp, tp, device, **placement)
    )
    return args


_AUTO_MTP = {"VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1"}


def _mtp_config():
    return {"method": "mtp", "num_speculative_tokens": 4}


@pytest.mark.parametrize("cards", [MIXED, MIXED_RTX_LAST, RIG_PP5])
def test_mixed_engine_gets_the_scheduler_defaults_but_not_the_cache_geometry(
    monkeypatch, cards
):
    """The mamba cache mode and block geometry change what every stage carries,
    so a mixed engine keeps them; the scheduler defaults hold for every stage."""
    args = _apply_defaults(monkeypatch, cards, pp=5, speculative_config=_mtp_config())
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == CacheConfig.mamba_cache_mode
    assert args.block_size is None and args.mamba_block_size is None
    assert args.speculative_config["draft_sample_method"] == "greedy"
    assert args.compilation_config.fast_moe_cold_start is True
    assert args.max_num_seqs == 8


def test_v100_only_engine_gets_the_cache_geometry(monkeypatch):
    args = _apply_defaults(
        monkeypatch, [SM70] * 4, tp=4, speculative_config=_mtp_config()
    )
    assert args.mamba_cache_mode == "align"
    assert args.block_size == 2048 and args.mamba_block_size == 2048


def test_drafter_pins_follow_the_drafter_stage_not_device_zero(monkeypatch):
    on_volta = _apply_defaults(
        monkeypatch, MIXED, pp=5, speculative_config=_mtp_config()
    )
    assert on_volta.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    assert on_volta.speculative_config["use_local_argmax_reduction"] is True

    on_turing = _apply_defaults(
        monkeypatch, MIXED_RTX_LAST, pp=5, speculative_config=_mtp_config()
    )
    assert "attention_backend" not in on_turing.speculative_config
    assert "use_local_argmax_reduction" not in on_turing.speculative_config


def test_production_pp5_drafter_stage_is_a_turing_card(monkeypatch):
    """CUDA_VISIBLE_DEVICES 0,1,4,3,2 puts an RTX on the last stage, so the
    drafter keeps its Turing defaults although three V100 carry the target."""
    args = _apply_defaults(monkeypatch, RIG_PP5, pp=5, speculative_config=_mtp_config())
    assert args.enable_prefix_caching is True
    assert "attention_backend" not in args.speculative_config
    assert "use_local_argmax_reduction" not in args.speculative_config


def test_dflash_pin_follows_the_drafter_stage(monkeypatch):
    dflash = {"method": "dflash", "num_speculative_tokens": 7}
    on_volta = _apply_defaults(
        monkeypatch, MIXED, pp=5, speculative_config=dict(dflash)
    )
    assert on_volta.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    on_turing = _apply_defaults(
        monkeypatch, MIXED_RTX_LAST, pp=5, speculative_config=dict(dflash)
    )
    assert "attention_backend" not in on_turing.speculative_config
    assert on_turing.speculative_config["draft_sample_method"] == "probabilistic"


def test_auto_mtp_adds_local_argmax_only_for_a_volta_drafter(monkeypatch):
    on_volta = _apply_defaults(monkeypatch, MIXED, pp=5, env=_AUTO_MTP)
    assert on_volta.speculative_config["use_local_argmax_reduction"] is True
    on_turing = _apply_defaults(monkeypatch, MIXED_RTX_LAST, pp=5, env=_AUTO_MTP)
    assert on_turing.speculative_config["method"] == "mtp"
    assert "use_local_argmax_reduction" not in on_turing.speculative_config


def test_v100_only_engine_keeps_the_reference_defaults(monkeypatch):
    """Frozen reference of the pre-change decision on a pure V100 engine; it
    holds for the old code as well (device 0 and the engine were the same)."""
    args = _apply_defaults(
        monkeypatch,
        [SM70] * 4,
        tp=4,
        speculative_config=_mtp_config(),
        memory_gib=[16] * 4,
    )
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert (args.block_size, args.mamba_block_size) == (2048, 2048)
    assert args.partial_prefix_cache is True
    assert args.prefix_cache_retention_interval == 8192
    assert args.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 4,
        "draft_sample_method": "greedy",
        "attention_backend": "FLASH_ATTN_V100",
        "use_local_argmax_reduction": True,
    }
    assert args.compilation_config.fast_moe_cold_start is True
    assert args.max_num_seqs == 8
    sizes = list(args.compilation_config.cudagraph_capture_sizes)
    assert sizes and sizes == sorted(sizes)
    assert args.compilation_config.max_cudagraph_capture_size == max(sizes)


@pytest.mark.parametrize(
    "cards", [[SM75, SM75], [SM80], [SM80, SM75]], ids=["turing", "ampere", "mixed-pre"]
)
def test_engines_without_a_v100_stay_unchanged(monkeypatch, cards):
    args = _apply_defaults(monkeypatch, cards, speculative_config={"method": "dflash"})
    assert args.speculative_config == {"method": "dflash"}
    assert args.enable_prefix_caching is None
    assert args.max_num_seqs is None
    assert args.block_size is None


def test_max_num_seqs_uses_the_smallest_engine_device(monkeypatch):
    mixed = _apply_defaults(monkeypatch, [SM75, SM70], pp=2, memory_gib=[48, 32])
    assert mixed.max_num_seqs == 8
    large_only = _apply_defaults(monkeypatch, [SM75, SM70], pp=2, memory_gib=[48, 48])
    assert large_only.max_num_seqs is None


def test_unused_visible_device_does_not_decide(monkeypatch):
    """The V100 on index 0 is visible but the single worker runs on the RTX at
    index 1: device 0 must not switch the SM70 defaults on."""
    args = _apply_defaults(
        monkeypatch, [SM70, SM75], memory_gib=[32, 48], device=torch.device("cuda:1")
    )
    assert args.enable_prefix_caching is None
    assert args.max_num_seqs is None
    on_v100 = _apply_defaults(
        monkeypatch, [SM70, SM75], memory_gib=[32, 48], device=torch.device("cuda:0")
    )
    assert on_v100.enable_prefix_caching is True


def test_non_cuda_platform_sets_no_sm70_default(monkeypatch):
    """A platform that is not CUDA must not even be asked for a capability."""
    platform = fake_cuda_platform([SM70], is_cuda=False)
    platform.get_device_capability = lambda device_id=None: pytest.fail(
        "non-CUDA platforms must not query an NVIDIA capability"
    )
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", platform)
    args = EngineArgs(model="dummy")
    args.speculative_config = _mtp_config()
    args._maybe_apply_sm70_mtp_defaults(
        UsageContext.OPENAI_API_SERVER, _HybridModel(), *engine_device_args()
    )
    assert args.enable_prefix_caching is None
    assert args.speculative_config == _mtp_config()


@pytest.mark.parametrize(
    ("cards", "defaults"),
    [
        pytest.param([SM70, SM75], True, id="v100-on-device-zero"),
        pytest.param([SM75, SM70], False, id="rtx-on-device-zero"),
    ],
)
def test_ray_engine_is_decided_by_device_zero(monkeypatch, cards, defaults):
    """Ray placement is not known in the API process, so it stays on device 0."""
    args = _apply_defaults(
        monkeypatch,
        cards,
        pp=2,
        speculative_config=_mtp_config(),
        distributed_executor_backend="ray",
    )
    assert (args.enable_prefix_caching is True) is defaults
    # Device 0 alone is the whole Ray engine, so the cache geometry follows it.
    assert (args.mamba_cache_mode == "align") is defaults


def test_ray_with_nothing_visible_sets_no_sm70_default(monkeypatch):
    args = _apply_defaults(
        monkeypatch, [SM70], visible_count=0, distributed_executor_backend="ray"
    )
    assert args.enable_prefix_caching is None


@pytest.mark.parametrize(
    ("cards", "defaults"),
    [
        pytest.param([SM75, SM70], True, id="replica-one-on-a-v100"),
        pytest.param([SM70, SM75], False, id="replica-one-on-an-rtx"),
    ],
)
def test_data_parallel_replica_runs_on_its_own_device(monkeypatch, cards, defaults):
    """Replica 1 of a data-parallel engine owns device 1, whatever device 0 is."""
    args = _apply_defaults(
        monkeypatch, cards, data_parallel_rank_local=1, data_parallel_index=1
    )
    assert (args.enable_prefix_caching is True) is defaults


def test_empty_cuda_visible_devices_sets_no_sm70_default(monkeypatch):
    """No visible card means no SM70 default, although NVML answers for 0."""
    args = _apply_defaults(monkeypatch, [SM70], visible_count=0)
    assert args.enable_prefix_caching is None
    assert args.max_num_seqs is None


# --- speculative config ------------------------------------------------------


def _expert_quant_probe(target_parallel):
    probe = SpeculativeConfig.__new__(SpeculativeConfig)
    object.__setattr__(probe, "__dict__", {})
    probe.__dict__.update(
        mtp_expert_quantization="fp8",
        method="mtp",
        rejection_sample_method="standard",
        target_parallel_config=target_parallel,
        draft_model_config=type(
            "Draft",
            (),
            {"hf_config": type("Hf", (), {"architectures": ["Qwen4ExpMTP"]})()},
        )(),
    )
    return probe


@pytest.mark.parametrize(
    ("cards", "drafter_is_volta"),
    [
        pytest.param(MIXED, True, id="rtx-on-device-zero-volta-drafter"),
        pytest.param(MIXED_RTX_LAST, False, id="volta-on-device-zero-rtx-drafter"),
        pytest.param(RIG_PP5, False, id="production-pp5-rtx-drafter"),
        pytest.param([SM70] * 4, True, id="v100-only"),
        pytest.param([SM75] * 2, False, id="turing-only"),
    ],
)
def test_mtp_expert_quantization_checks_the_drafter_stage(
    monkeypatch, cards, drafter_is_volta
):
    install_cuda_platform(monkeypatch, cards)
    parallel = placement_config(
        world_size=len(cards), pipeline_parallel_size=len(cards)
    ).parallel_config
    probe = _expert_quant_probe(parallel)
    if drafter_is_volta:
        SpeculativeConfig._verify_mtp_expert_quantization(probe)
    else:
        with pytest.raises(ValueError, match="requires CUDA SM70"):
            SpeculativeConfig._verify_mtp_expert_quantization(probe)


# --- frontend ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        pytest.param(MIXED, True, id="mixed"),
        pytest.param(RIG_PP5, True, id="production-pp5"),
        pytest.param([SM75, SM75], False, id="turing"),
        pytest.param([SM80], False, id="ampere"),
        pytest.param([SM70], True, id="v100"),
    ],
)
def test_frontend_defaults_apply_when_the_engine_has_a_v100(
    monkeypatch, cards, expected
):
    import argparse

    import vllm.envs as envs

    monkeypatch.setenv("VLLM_SM70_AUTO_PROFILE", "1")
    envs.disable_envs_cache()
    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(world_size=len(cards))
    cfg.cache_config = type("Cache", (), {"enable_prefix_caching": True})()
    cfg.model_config = None
    args = argparse.Namespace(
        enable_prompt_tokens_details=False,
        enable_auto_tool_choice=True,
        tool_call_parser="x",
    )
    api_server._apply_sm70_frontend_defaults(args, cfg, None, None)
    assert args.enable_prompt_tokens_details is expected


# --- the pieces the engine config wires together ----------------------------


def test_create_engine_config_hands_the_engine_devices_to_the_defaults(monkeypatch):
    """The devices come from the ParallelConfig that the engine config returns."""
    seen: dict[str, object] = {}
    marker = ProfileDevices(any_engine=False, all_engine=True, all_drafter_stage=False)

    def record(self, usage, model_config, parallel, device, profile):
        seen.update(parallel=parallel, profile=profile)

    monkeypatch.setattr(EngineArgs, "_maybe_apply_sm70_mtp_defaults", record)
    monkeypatch.setattr(
        "vllm.engine.arg_utils.profile_devices", lambda parallel, device: marker
    )
    config = EngineArgs(model="facebook/opt-125m").create_engine_config()
    assert seen["parallel"] is config.parallel_config
    assert seen["profile"] is marker


@pytest.mark.parametrize(
    ("cards", "tp", "fused"),
    [
        pytest.param([SM70] * 4, 4, True, id="v100-only"),
        pytest.param([SM75, SM70, SM70, SM70], 4, False, id="one-rtx-in-the-group"),
        pytest.param([SM75] * 4, 4, False, id="turing-only"),
    ],
)
def test_allreduce_rmsnorm_fusion_needs_every_rank_on_a_v100(
    monkeypatch, cards, tp, fused
):
    from vllm.config.vllm import enable_allreduce_rms_fusion

    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(
        world_size=tp, tensor_parallel_size=tp, pipeline_parallel_size=1
    )
    cfg.parallel_config.communication = type(
        "Communication", (), {"value": staticmethod(lambda name: False)}
    )()
    cfg.model_config = type(
        "Model",
        (),
        {
            "get_hidden_size": lambda self: 5120,
            "dtype": torch.float16,
        },
    )()
    assert enable_allreduce_rms_fusion(cfg) is fused


@pytest.mark.parametrize(
    ("cards", "native"),
    [
        pytest.param(MIXED, True, id="drafter-on-volta"),
        pytest.param(MIXED_RTX_LAST, False, id="drafter-on-turing"),
        pytest.param(RIG_PP5, False, id="production-pp5"),
    ],
)
def test_native_mtp_runner_follows_the_drafter_stage(monkeypatch, cards, native):
    """Device 0 decided before: the RTX of MIXED turned the runner off although
    the drafter runs on a V100, and the reverse for MIXED_RTX_LAST."""
    from vllm.model_executor.models.runtime_defaults import prefer_native_mtp_runner

    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(world_size=5, pipeline_parallel_size=5)
    cfg.speculative_config = type("Spec", (), {"method": "mtp"})()
    cfg.model_config = type("Model", (), {"architectures": ["Qwen4ExpForCausalLM"]})()
    assert prefer_native_mtp_runner(cfg) is native


def _local_argmax_probe(target_parallel):
    probe = _expert_quant_probe(target_parallel)
    probe.__dict__.update(
        use_local_argmax_reduction=None,
        draft_sample_method="greedy",
        parallel_drafting=False,
        draft_parallel_config=type("Draft", (), {"tensor_parallel_size": 2})(),
    )
    probe.draft_model_config.dtype = torch.float16
    probe._drafter_stage_in_profile = (
        lambda: SpeculativeConfig._drafter_stage_in_profile(probe)
    )
    return probe


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        pytest.param(MIXED, True, id="volta-drafter"),
        pytest.param(MIXED_RTX_LAST, False, id="turing-drafter"),
        pytest.param(RIG_PP5, False, id="production-pp5"),
    ],
)
def test_local_argmax_default_follows_the_drafter_stage(monkeypatch, cards, expected):
    install_cuda_platform(monkeypatch, cards)
    parallel = placement_config(world_size=5, pipeline_parallel_size=5).parallel_config
    probe = _local_argmax_probe(parallel)
    SpeculativeConfig._resolve_local_argmax_reduction(probe)
    assert probe.use_local_argmax_reduction is expected


def test_hardware_fallback_reads_every_device(monkeypatch):
    """Without NVML the probe asked device 0 for all cards."""
    from vllm.sm70_profiles import hardware

    fake = fake_cuda_platform([SM75, SM70], memory_gib=[48, 32])
    fake.get_device_name = lambda index: f"GPU-{index}"
    fake.is_cuda_alike = lambda: True
    monkeypatch.setattr(hardware, "query_nvml_gpus", lambda visible_only=True: [])
    monkeypatch.setattr(platforms, "current_platform", fake)
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 2)
    snapshot = hardware.probe_hardware(include_native_ops=False)
    assert [g.compute_capability for g in snapshot.gpus] == [SM75, SM70]
    assert [g.total_mib for g in snapshot.gpus] == [48 * 1024.0, 32 * 1024.0]
    assert snapshot.is_sm70 is False
