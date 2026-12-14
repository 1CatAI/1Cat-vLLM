# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which devices an engine runs on: placement, drafter stage and predicates."""

import pytest
import torch

from tests.config.sm70_device_fakes import (
    MIXED,
    MIXED_RTX_LAST,
    RIG_PP5,
    SM70,
    SM75,
    caps,
    install_cuda_platform,
    placement_config,
)
from vllm import platforms
from vllm.platforms.runtime_defaults import (
    all_devices_are,
    any_device_is,
    drafter_stage_capabilities,
    participating_capabilities,
    participating_cuda_device_ids,
    profile_devices,
)

pytestmark = pytest.mark.cpu_test

# --- helper -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cards", "pp", "tp", "expected_drafter"),
    [
        pytest.param(MIXED, 5, 1, [SM70], id="pp5-drafter-on-volta"),
        pytest.param(MIXED_RTX_LAST, 5, 1, [SM75], id="pp5-drafter-on-turing"),
        pytest.param(RIG_PP5, 5, 1, [SM75], id="production-pp5-drafter-on-turing"),
        pytest.param(
            [SM70, SM70, SM75, SM75], 2, 2, [SM75, SM75], id="tp2pp2-last-stage"
        ),
        pytest.param([SM75, SM70], 1, 2, [SM75, SM70], id="tp2-single-stage"),
    ],
)
def test_drafter_stage_is_the_tail_of_the_engine_devices(
    monkeypatch, cards, pp, tp, expected_drafter
):
    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(
        world_size=len(cards),
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
    )
    parallel, device = cfg.parallel_config, cfg.device_config.device
    assert participating_capabilities(parallel, device) == caps(*cards)
    assert drafter_stage_capabilities(parallel, device) == caps(*expected_drafter)


def test_predicates_any_and_all():
    mixed = caps(*MIXED)
    assert any_device_is(mixed, SM70) and not all_devices_are(mixed, SM70)
    assert any_device_is(mixed, SM75) and not all_devices_are(mixed, SM75)
    assert all_devices_are(caps(SM70, SM70), SM70)
    assert not any_device_is((), SM70)
    assert not all_devices_are((), SM70)
    assert not any_device_is((None,), SM70)
    # A card whose capability is unknown never counts as a match.
    unknown = (*caps(SM70), None)
    assert any_device_is(unknown, SM70) and not all_devices_are(unknown, SM70)


def test_cuda_visible_devices_selects_the_engine_devices(monkeypatch):
    """Ordinals count in the visibility list: the engine sees the two V100 of
    a four-card box (physical 0 = RTX, 1 = V100, 2 = RTX, 3 = V100)."""
    from vllm.platforms import cuda

    physical = {0: (7, 5), 1: (7, 0), 2: (7, 5), 3: (7, 0)}
    fake_nvml = type(
        "FakeNvml",
        (),
        {
            "nvmlInit": staticmethod(lambda: None),
            "nvmlShutdown": staticmethod(lambda: None),
            "nvmlDeviceGetHandleByIndex": staticmethod(lambda index: index),
            "nvmlDeviceGetCudaComputeCapability": staticmethod(
                lambda handle: physical[handle]
            ),
        },
    )
    monkeypatch.setattr(cuda, "pynvml", fake_nvml)
    monkeypatch.setattr(cuda.NvmlCudaPlatform, "_nvml_cap_cache", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    monkeypatch.setattr(
        cuda.NvmlCudaPlatform, "device_count", classmethod(lambda cls: 2)
    )
    monkeypatch.setattr(platforms, "current_platform", cuda.NvmlCudaPlatform())

    cfg = placement_config(world_size=2)
    capabilities = participating_capabilities(
        cfg.parallel_config, cfg.device_config.device
    )
    assert capabilities == caps(SM70, SM70)
    assert all_devices_are(capabilities, SM70)


def test_empty_cuda_visible_devices_leaves_no_engine_device(monkeypatch):
    """With nothing visible no card takes part, although NVML still answers
    for device 0."""
    install_cuda_platform(monkeypatch, [SM70], device_count=0)
    cfg = placement_config()
    assert participating_cuda_device_ids(cfg.parallel_config, None) == ()


def test_ray_placement_stays_on_device_zero(monkeypatch):
    install_cuda_platform(monkeypatch, [SM70, SM75])
    ray = placement_config(world_size=2, distributed_executor_backend="ray")
    assert participating_cuda_device_ids(ray.parallel_config, None) == (0,)
    ray_dp = placement_config(world_size=1, data_parallel_backend="ray")
    assert participating_cuda_device_ids(ray_dp.parallel_config, None) == (0,)


def test_ray_with_nothing_visible_has_no_engine_device(monkeypatch):
    """An empty CUDA_VISIBLE_DEVICES leaves no device, for Ray as for mp."""
    install_cuda_platform(monkeypatch, [SM70, SM75], device_count=0)
    ray = placement_config(world_size=2, distributed_executor_backend="ray")
    assert participating_cuda_device_ids(ray.parallel_config, None) == ()
    ray_dp = placement_config(world_size=1, data_parallel_backend="ray")
    assert participating_cuda_device_ids(ray_dp.parallel_config, None) == ()


def test_external_launcher_uses_its_local_rank(monkeypatch):
    install_cuda_platform(monkeypatch, [SM75, SM70, SM75])
    monkeypatch.setenv("LOCAL_RANK", "1")
    cfg = placement_config(
        world_size=3, distributed_executor_backend="external_launcher"
    )
    assert participating_cuda_device_ids(cfg.parallel_config, None) == (1,)
    assert participating_capabilities(cfg.parallel_config, None) == caps(SM70)


def test_stage_of_a_multi_node_engine_is_not_determinable(monkeypatch):
    install_cuda_platform(monkeypatch, [SM70, SM70, SM70, SM70])
    cfg = placement_config(
        world_size=8,
        local_world_size=4,
        nnodes_within_dp=2,
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
    )
    parallel = cfg.parallel_config
    assert drafter_stage_capabilities(parallel, None) == ()
    assert participating_capabilities(parallel, None) == caps(*[SM70] * 4)


@pytest.mark.parametrize(
    ("cards", "pp", "expected"),
    [
        pytest.param([SM70] * 4, 1, (True, True, True), id="all-volta"),
        pytest.param([SM75] * 2, 1, (False, False, False), id="all-turing"),
        pytest.param(MIXED, 5, (True, False, True), id="pci-order"),
        pytest.param(RIG_PP5, 5, (True, False, False), id="production-pp5"),
        pytest.param(MIXED_RTX_LAST, 5, (True, False, False), id="turing-last"),
    ],
)
def test_profile_devices_rules(monkeypatch, cards, pp, expected):
    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(
        world_size=len(cards),
        tensor_parallel_size=len(cards) // pp,
        pipeline_parallel_size=pp,
    )
    found = profile_devices(cfg.parallel_config, cfg.device_config.device)
    assert (found.any_engine, found.all_engine, found.all_drafter_stage) == expected


def test_profile_devices_without_cuda_matches_nothing(monkeypatch):
    install_cuda_platform(monkeypatch, [SM70], is_cuda=False)
    cfg = placement_config()
    found = profile_devices(cfg.parallel_config, cfg.device_config.device)
    assert not (found.any_engine or found.all_engine or found.all_drafter_stage)
