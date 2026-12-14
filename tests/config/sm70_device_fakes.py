# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU fakes of a CUDA box and the engine placement for SM70 default tests."""

from types import SimpleNamespace

import torch

from vllm.config.kernel import KernelConfig
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.runtime_defaults import ProfileDevices, profile_devices
from vllm.sm70_profiles.hardware import (
    GpuDeviceSnapshot,
    HardwareSnapshot,
    HostMemorySnapshot,
)

SM70 = (7, 0)
SM75 = (7, 5)
SM80 = (8, 0)
GIB = 1 << 30
# The five cards of the Volta/Turing development rig in PCI order, which is
# what an engine sees without CUDA_VISIBLE_DEVICES (nvidia-smi: 0 RTX 8000,
# 1 V100, 2 RTX 8000, 3 V100, 4 V100).
MIXED = [SM75, SM70, SM75, SM70, SM70]
# The same cards as the production PP5 engines see them: CUDA_VISIBLE_DEVICES
# 0,1,4,3,2 with PCI_BUS_ID order (llama-swap), so an RTX stage opens and
# closes the pipeline: RTX, V100, V100, V100, RTX.
RIG_PP5 = [SM75, SM70, SM70, SM70, SM75]
# A synthetic order with the Turing cards last, for the drafter-stage rule.
MIXED_RTX_LAST = [SM70, SM70, SM70, SM75, SM75]


# What a profile-only engine (every engine and drafter-stage device) resolves to.
PROFILE_ONLY = ProfileDevices(any_engine=True, all_engine=True, all_drafter_stage=True)


def caps(*pairs: tuple[int, int]) -> tuple[DeviceCapability, ...]:
    return tuple(DeviceCapability(major, minor) for major, minor in pairs)


def fake_cuda_platform(
    capabilities: list[tuple[int, int]],
    is_cuda: bool = True,
    memory_gib: list[int] | None = None,
    device_count: int | None = None,
):
    """A platform whose device ``i`` is ``capabilities[i]`` (visibility order).

    ``device_count`` overrides the visible count the way an empty
    ``CUDA_VISIBLE_DEVICES`` does while NVML still answers for device 0.
    """
    memory = memory_gib or [32] * len(capabilities)
    return SimpleNamespace(
        is_cuda=lambda: is_cuda,
        is_cuda_alike=lambda: is_cuda,
        is_rocm=lambda: False,
        device_count=lambda: len(capabilities)
        if device_count is None
        else device_count,
        is_device_capability=lambda capability, device_id=0: (
            capabilities[device_id] == capability
        ),
        get_device_capability=lambda device_id=None: DeviceCapability(
            *capabilities[device_id or 0]
        ),
        get_device_total_memory=lambda device_id=0: memory[device_id] * GIB,
    )


def install_cuda_platform(monkeypatch, capabilities, **kwargs):
    """Make the fake the platform of the config process and of ``arg_utils``."""
    from vllm import platforms

    fake = fake_cuda_platform(capabilities, **kwargs)
    monkeypatch.setattr(platforms, "current_platform", fake)
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", fake)
    return fake


def placement_config(world_size=1, device=None, **overrides):
    values = dict(
        distributed_executor_backend="mp" if world_size > 1 else "uni",
        data_parallel_backend="mp",
        world_size=world_size,
        local_world_size=world_size,
        nnodes_within_dp=1,
        data_parallel_rank_local=0,
        data_parallel_index=0,
        tensor_parallel_size=1,
        pipeline_parallel_size=world_size,
    )
    values.update(overrides)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**values),
        device_config=SimpleNamespace(device=device or torch.device("cuda")),
    )


def engine_device_args(
    pipeline_parallel_size=1, tensor_parallel_size=1, device=None, **placement
):
    """The placement arguments of ``_maybe_apply_sm70_mtp_defaults``."""
    cfg = placement_config(
        world_size=pipeline_parallel_size * tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
        device=device,
        **placement,
    )
    parallel, device_config = cfg.parallel_config, cfg.device_config
    return parallel, device_config, profile_devices(parallel, device_config.device)


def hardware_snapshot(capabilities, vram_gib=32.0) -> HardwareSnapshot:
    """The SM70 profile's hardware probe result for cards of ``capabilities``."""
    gpus = [
        GpuDeviceSnapshot(
            index=i,
            name=f"GPU-{i}",
            compute_capability=capability,
            total_mib=vram_gib * 1024.0,
            used_mib=0.0,
            free_mib=vram_gib * 1024.0,
            nvlink_active_links=6,
        )
        for i, capability in enumerate(capabilities)
    ]
    host_bytes = 256 * GIB
    return HardwareSnapshot(
        is_sm70=bool(capabilities) and all(c == SM70 for c in capabilities),
        gpu_count=len(gpus),
        visible_gpu_indices=list(range(len(gpus))),
        gpus=gpus,
        min_gpu_vram_gib=vram_gib,
        min_gpu_free_vram_gib=vram_gib,
        vram_tier="32gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=host_bytes,
            available_bytes=200 * GIB,
            swap_total_bytes=64 * GIB,
            effective_total_bytes=host_bytes,
            effective_available_bytes=200 * GIB,
            os_headroom_bytes=12 * GIB,
            usable_bytes=188 * GIB,
        ),
    )


def profile_engine_args(**overrides) -> SimpleNamespace:
    """Engine arguments as the auto profile and admission read them."""
    values = {
        "model": "/models/dummy",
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
    }
    values.update(overrides)
    return SimpleNamespace(**values)
