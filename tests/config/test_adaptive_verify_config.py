# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config.compilation import CUDAGraphMode
from vllm.config.kernel import (
    AdaptiveVerifyConfig,
    KernelConfig,
    check_adaptive_verify_scheduling,
    resolve_adaptive_verify,
)

pytestmark = pytest.mark.cpu_test

DFLASH = SimpleNamespace(method="dflash")
# rho of a GLM-5.3-Flash verify round on V100/RTX; any positive value works here.
COST_RATIO = 0.119


def _resolve(method_config=DFLASH, k_max: int = 7, **adaptive_verify):
    kernel = KernelConfig(adaptive_verify=AdaptiveVerifyConfig(**adaptive_verify))
    return resolve_adaptive_verify(method_config, kernel, k_max)


def test_adaptive_verify_does_not_change_the_compile_hash():
    assert (
        KernelConfig().compute_hash()
        == KernelConfig(
            adaptive_verify=AdaptiveVerifyConfig(
                enabled=True, forced_tokens=3, switch_margin=0.5
            )
        ).compute_hash()
    )


def test_disabled_is_fixed_length_for_dflash():
    assert _resolve() is None


def test_defaults_span_one_to_the_drafter_block():
    plan = _resolve(enabled=True, verify_cost_ratio=COST_RATIO)
    assert (plan.rule, plan.min_tokens, plan.max_tokens, plan.initial_tokens) == (
        "throughput",
        1,
        7,
        7,
    )


def test_explicit_bounds_and_first_round():
    plan = _resolve(
        enabled=True, min_tokens=2, initial_tokens=4, verify_cost_ratio=COST_RATIO
    )
    assert (plan.min_tokens, plan.max_tokens, plan.initial_tokens) == (2, 7, 4)


def test_the_throughput_rule_needs_a_measured_cost_ratio():
    with pytest.raises(ValueError, match="verify_cost_ratio is required"):
        _resolve(enabled=True)


def test_forced_tokens_select_the_calibration_rule():
    # The calibration rule measures rho; it does not need one.
    plan = _resolve(enabled=True, forced_tokens=5)
    assert (plan.rule, plan.initial_tokens) == ("forced", 5)


@pytest.mark.parametrize(
    "settings",
    [
        {"min_tokens": 8},
        {"initial_tokens": 8},
        {"min_tokens": 3, "initial_tokens": 2},
        {"forced_tokens": 8},
        {"min_tokens": 3, "forced_tokens": 2},
    ],
)
def test_inconsistent_bounds_are_rejected(settings):
    with pytest.raises(ValueError, match="adaptive_verify"):
        _resolve(enabled=True, verify_cost_ratio=COST_RATIO, **settings)


@pytest.mark.parametrize("method", ["eagle", "ngram", "medusa", None])
def test_enabling_it_for_another_method_is_an_error(method):
    with pytest.raises(ValueError, match="requires speculative method 'dflash'"):
        _resolve(SimpleNamespace(method=method), enabled=True)


def test_enabling_it_for_mtp_is_an_error():
    with pytest.raises(ValueError, match="does not apply to MTP"):
        _resolve(SimpleNamespace(method="mtp"), enabled=True)


def test_enabling_it_with_lookup_augmented_dflash_is_an_error():
    with pytest.raises(ValueError, match="does not support ngram_assist"):
        _resolve(
            SimpleNamespace(method="dflash", ngram_assist=True),
            enabled=True,
            verify_cost_ratio=COST_RATIO,
        )


@pytest.mark.parametrize("async_scheduling", [False, None])
def test_enabling_it_without_async_scheduling_is_an_error(async_scheduling):
    kernel = KernelConfig(adaptive_verify=AdaptiveVerifyConfig(enabled=True))
    with pytest.raises(ValueError, match="requires async scheduling"):
        check_adaptive_verify_scheduling(kernel, async_scheduling)


def test_engine_config_rejects_it_with_the_synchronous_scheduler():
    from vllm.config import SchedulerConfig, VllmConfig

    kernel = KernelConfig(adaptive_verify=AdaptiveVerifyConfig(enabled=True))
    with pytest.raises(ValueError, match="requires async scheduling"):
        VllmConfig(
            kernel_config=kernel,
            scheduler_config=SchedulerConfig(
                async_scheduling=False, max_model_len=8192, is_encoder_decoder=False
            ),
        )
    # Left to the engine, async scheduling resolves on and the setting stands.
    # (Rejected here only for the missing drafter; see the next test.)
    with pytest.raises(ValueError, match="requires speculative method 'dflash'"):
        VllmConfig(kernel_config=kernel)


def test_engine_config_rejects_a_bad_setting_before_any_model_is_loaded():
    from vllm.config import SchedulerConfig, SpeculativeConfig, VllmConfig

    kernel = KernelConfig(adaptive_verify=AdaptiveVerifyConfig(enabled=True))
    with pytest.raises(ValueError, match="requires speculative method 'dflash'"):
        VllmConfig(
            kernel_config=kernel,
            scheduler_config=SchedulerConfig(
                async_scheduling=True, max_model_len=8192, is_encoder_decoder=False
            ),
            speculative_config=SpeculativeConfig(
                method="ngram_gpu", num_speculative_tokens=3
            ),
        )


def test_scheduling_check_passes_for_async_or_when_disabled():
    enabled = KernelConfig(adaptive_verify=AdaptiveVerifyConfig(enabled=True))
    check_adaptive_verify_scheduling(enabled, True)
    check_adaptive_verify_scheduling(KernelConfig(), False)


@pytest.mark.parametrize("field", ["ema_alpha", "prior_weight", "verify_cost_ratio"])
def test_controller_parameters_must_be_positive(field):
    with pytest.raises(ValueError):
        AdaptiveVerifyConfig(**{field: 0})


class _FakeDraftGraphManager:
    def __init__(self, config, device, mode, *args, **kwargs):
        self.pool = None
        self.cudagraph_mode = mode
        self.capture_context = None
        self._capture_descs = {
            CUDAGraphMode.FULL: [SimpleNamespace(num_tokens=1, num_reqs=1)]
        }

    def get_capture_context(self):
        return None


@pytest.mark.parametrize(
    ("adaptive_mtp", "expected_depths"), [("on", [3, 4]), ("off", [])]
)
def test_single_graph_draft_depths_follow_the_resolved_plan(
    monkeypatch, adaptive_mtp, expected_depths
):
    # The MTP drafter captures one decode graph per depth the scheduler may pick;
    # it reads that range from resolve_adaptive_verify, the scheduler's source.
    from vllm.v1.worker.gpu.spec_decode.eagle import speculator as eagle

    monkeypatch.setattr(eagle, "PrefillEagleCudaGraphManager", _FakeDraftGraphManager)
    monkeypatch.setattr(eagle, "DecodeEagleCudaGraphManager", _FakeDraftGraphManager)
    monkeypatch.setattr(
        "vllm.config.speculative_sampling.resolve_sampling_policy",
        lambda _config: SimpleNamespace(
            adaptive_mtp=adaptive_mtp, adaptive_mtp_min_k=3
        ),
    )
    speculator = eagle.EagleSpeculator.__new__(eagle.EagleSpeculator)
    speculator.device = None
    speculator.num_speculative_steps = 5
    speculator.speculative_config = SimpleNamespace(method="mtp")
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
        kernel_config=SimpleNamespace(
            capture_all_draft_steps=True, adaptive_verify=AdaptiveVerifyConfig()
        ),
    )
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert sorted(speculator.adaptive_multistep_managers) == expected_depths
