# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Platform default checkpoints; model qualification is owned by adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.platforms.interface import DeviceCapability

import os
from dataclasses import dataclass

import torch

from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.config.sm70_runtime import (
    _SM70_BATCH_GEMM_DEFAULTS,  # noqa: F401 - compatibility export
    _apply_sm70_batch_gemm_defaults,
    min_participating_device_bytes,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

_SM70_NOMTP_CUDAGRAPH_CAPTURE_SIZES = (1, 2, 4, 8, 16, 32)


_SM70_MTP_CUDAGRAPH_REQUEST_SIZES = (1, 2, 3, 4, 6, 8, 12, 16)


_SM70_SPECULATIVE_AUX_CUDAGRAPH_CAPTURE_SIZES = (1, 2, 4, 8)


# Mixed steps that join a short prompt to the resident verifier rows. Without
# a piecewise graph each such step pays the eager launch cost of every layer.
# Power-of-two buckets avoid pinning 3 extra redundant piecewise graph pools
# (96, 160, 192) while keeping short-prompt prefill covered up to 256 tokens.
_SPECULATIVE_MIXED_CUDAGRAPH_CAPTURE_SIZES = (64, 128, 256)


def participating_cuda_device_ids(
    parallel_config: ParallelConfig, device: torch.device | None
) -> tuple[int, ...]:
    """Local device assignment used by UniProc/Multiproc and GPUWorker.

    Visibility is not participation: unused devices must not change engine
    defaults. Ray/custom placement is not known here, so preserve the legacy
    device-zero decision for those executors instead of guessing their ranks.
    ``device`` is only read for a single-worker engine, where it may name the
    device explicitly.

    Limit: with ``external_launcher`` every process is one rank and the
    engine devices of that process are only its own ``LOCAL_RANK`` device. On
    mixed cards the ranks can therefore decide differently; launch such an
    engine on one device type.
    """
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or current_platform.device_count() == 0:
        return ()
    backend = parallel_config.distributed_executor_backend
    if backend == "external_launcher":
        return (int(os.environ.get("LOCAL_RANK", "0")),)
    if (
        backend not in (None, "uni", "mp")
        or parallel_config.data_parallel_backend == "ray"
    ):
        return (0,)
    start = 0
    if (
        parallel_config.world_size == 1
        and isinstance(device, torch.device)
        and device.index is not None
    ):
        start = device.index
    if parallel_config.nnodes_within_dp == 1:
        dp_rank = parallel_config.data_parallel_rank_local
        if dp_rank is None:
            dp_rank = parallel_config.data_parallel_index
        start += (
            dp_rank
            * parallel_config.tensor_parallel_size
            * parallel_config.pipeline_parallel_size
        )
    return tuple(range(start, start + parallel_config.local_world_size))


def _capabilities_of(
    device_ids: tuple[int, ...],
) -> tuple[DeviceCapability | None, ...]:
    from vllm.platforms import current_platform

    return tuple(
        current_platform.get_device_capability(device_id=device_id)
        for device_id in device_ids
    )


def participating_capabilities(
    parallel_config: ParallelConfig, device: torch.device | None
) -> tuple[DeviceCapability | None, ...]:
    """Compute capability of every device the engine runs on.

    The single place that asks the platform: before a CUDA context exists the
    platform answers over NVML and honours ``CUDA_VISIBLE_DEVICES``.
    """
    return _capabilities_of(participating_cuda_device_ids(parallel_config, device))


def drafter_stage_capabilities(
    parallel_config: ParallelConfig, device: torch.device | None
) -> tuple[DeviceCapability | None, ...]:
    """Compute capability of the devices of the last pipeline stage.

    Speculative drafters run on the last pipeline stage (all of its tensor
    parallel ranks). Ranks are assigned in device order with the tensor
    parallel rank varying fastest, so that stage is the tail of the local
    device list. When the engine spans nodes the stage is not determinable
    here, so no device is returned and no stage-dependent default is set.
    """
    if parallel_config.nnodes_within_dp != 1:
        return ()
    device_ids = participating_cuda_device_ids(parallel_config, device)
    stage_size = parallel_config.world_size // parallel_config.pipeline_parallel_size
    device_ids = device_ids[-stage_size:]
    return _capabilities_of(device_ids)


def any_device_is(
    capabilities: tuple[DeviceCapability | None, ...], capability: tuple[int, int]
) -> bool:
    return any(c is not None and c == capability for c in capabilities)


def all_devices_are(
    capabilities: tuple[DeviceCapability | None, ...], capability: tuple[int, int]
) -> bool:
    """True only for a non-empty set of devices that all match.

    A device whose capability is unknown (None) does not match: an unknown
    device must not receive the profile defaults.
    """
    return bool(capabilities) and all(
        c is not None and c == capability for c in capabilities
    )


# Capability of the devices the default profile is written for.
_PROFILE_CAPABILITY = (7, 0)


@dataclass(frozen=True)
class ProfileDevices:
    """Where an engine runs, in the terms the default profile's rules use.

    ``any_engine``: at least one engine device is a profile device. It switches
    on what only needs one such device (scheduler defaults, spellings, API
    process defaults).
    ``all_engine``: every engine device is one. Defaults that change what every
    pipeline stage carries (cache layout, fusion across all ranks) need it.
    ``all_drafter_stage``: every device of the pipeline stage a speculative
    drafter runs on is one.
    """

    any_engine: bool
    all_engine: bool
    all_drafter_stage: bool


def profile_devices(
    parallel_config: ParallelConfig, device: torch.device | None
) -> ProfileDevices:
    engine = participating_capabilities(parallel_config, device)
    drafter_stage = drafter_stage_capabilities(parallel_config, device)
    return ProfileDevices(
        any_engine=any_device_is(engine, _PROFILE_CAPABILITY),
        all_engine=all_devices_are(engine, _PROFILE_CAPABILITY),
        all_drafter_stage=all_devices_are(drafter_stage, _PROFILE_CAPABILITY),
    )


def _any_participating_device_is_capability(
    cfg: VllmConfig, capability: tuple[int, int]
) -> bool:
    return any_device_is(
        participating_capabilities(cfg.parallel_config, cfg.device_config.device),
        capability,
    )


def _any_participating_device_is_pre_ampere(cfg: VllmConfig) -> bool:
    """Whether any participating CUDA device is Volta or Turing.

    The SM70 Flash-V100 baseline is a pre-Ampere tuning, not a Volta tuning:
    both capabilities take the same kernels, the same fp16 accumulation
    contract and the same compile graph. Gating it on exactly (7, 0) leaves a
    Turing-only deployment unconfigured, and that does not merely run slower.
    """
    capabilities = participating_capabilities(
        cfg.parallel_config, cfg.device_config.device
    )
    return any_device_is(capabilities, (7, 0)) or any_device_is(capabilities, (7, 5))


def checkpoint_kv_quant_allowed(cfg: VllmConfig) -> bool:
    """May the checkpoint's own metadata select a quantized KV cache here?

    A checkpoint that declares ``kv_cache_quant_algo`` or ``kv_cache_scheme``
    describes how its weights were produced. With ``--kv-cache-dtype auto``
    vLLM reads that as permission to also store the KV cache in FP8. On
    Volta and Turing there is no FP8 hardware: the cache is unpacked in
    software and decode attention loses its tensor-core route (measured on
    4x V100 with Qwen3.8-27B: +4.82 ms per decode round, 4.5x the cost of
    the FP8 weights the checkpoint ships with), and on Turing the FP8 cast
    is not compiled at all. So the directive is honored only when every
    participating device is Ampere or newer. An explicit ``--kv-cache-dtype``
    never reaches this policy.
    """
    return not _any_participating_device_is_pre_ampere(cfg)


def _apply_sm70_qwen38_disk_ple_defaults(
    parallel_config: ParallelConfig,
    *,
    defaults,
    model: str | None = None,
    offload_mode: str = "auto",
) -> tuple[str, float | None]:
    """Select full pinned-host or disk-mmap PLE placement for SM70.

    Respects ``--ple-offload`` (``auto``, ``disk``, ``ram``). When the full PLE
    table safely fits in pinned host RAM (0 GiB GPU VRAM, 0 disk rows), both
    decode and prefill gather from pinned-host shards without spawning a
    disk-backed PleOffloadWorker. Otherwise falls back to disk-mmap offload
    (~1.5 GiB row cache, 0 GiB GPU VRAM) and initializes the offload IPC path.
    """
    from vllm.models.qwen4_exp.common.ple import apply_sm70_ple_defaults

    mode, host_gib = apply_sm70_ple_defaults(
        defaults,
        model,
        parallel_config.tensor_parallel_size,
        offload_mode=offload_mode,
    )
    if mode != "pinned":
        # ParallelConfig is validated before these model-aware defaults are
        # applied, so initialize the endpoint that its validator would have
        # created for an explicit PLE configuration.
        parallel_config.ensure_ple_offload_ipc_path()
    return mode, host_gib


def _ple_disk_cascade_cuda_supported() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_cuda()


def _qwen4exp_ple_cascade_requested(cfg: VllmConfig, *, defaults) -> bool:
    """Resolve disk tiers from storage, dtype and worker topology capabilities."""
    policy = cfg.kernel_config
    policy.ple_disk_cascade_active = False
    reason = None
    model = cfg.model_config
    text = getattr(model, "hf_text_config", None)
    layers = getattr(text, "ple_layer_ids", None)
    if not policy.ple_disk_cascade:
        reason = "disabled by KernelConfig"
    elif model is None or not layers:
        reason = "no PLE layers"
    elif not _ple_disk_cascade_cuda_supported():
        reason = "requires CUDA resident tiers"
    elif model.dtype != torch.float16:
        reason = "requires FP16 embedding output"
    elif (
        defaults.value("VLLM_SM70_QWEN38_HYBRID_PLE")
        or defaults.value("VLLM_PLE_DISK_OFFLOAD")
        or defaults.value("VLLM_PLE_CPU_OFFLOAD")
        or defaults.get("VLLM_PLE_CPU_OFFLOAD") == "0"
    ):
        reason = "existing explicit PLE placement takes precedence"
    elif cfg.load_config.load_format not in ("auto", "safetensors", "gguf"):
        reason = "requires file-backed safetensors or GGUF shards"
    elif cfg.parallel_config.prefill_context_parallel_size != 1:
        reason = "PLE worker does not yet support prefill context-parallel groups"
    elif (
        cfg.parallel_config.nnodes != 1
        or cfg.parallel_config.data_parallel_backend != "mp"
        or cfg.parallel_config.data_parallel_size_local
        != cfg.parallel_config.data_parallel_size
        or cfg.parallel_config.use_ubatching
        or cfg.weight_transfer_config is not None
    ):
        reason = "requires local multiprocessing workers without DBO or weight transfer"
    else:
        from vllm.model_executor.models.runtime_defaults import ple_storage_rejection

        reason = ple_storage_rejection(cfg)
    policy.ple_disk_cascade_reason = reason
    policy.ple_disk_cascade_active = reason is None
    return policy.ple_disk_cascade_active


def _apply_qwen4exp_ple_cascade_defaults(parallel_config: ParallelConfig) -> None:
    """Prepare the worker endpoint without changing process environment."""
    parallel_config.ensure_ple_offload_ipc_path()


def _sm70_nomtp_cudagraph_capture_sizes(
    max_num_seqs: int,
    *,
    max_reqs_cap: int = 32,
) -> list[int]:
    # B32 is the largest concurrency with end-to-end SM70 graph validation.
    # Keep larger scheduler capacities usable through the regular piecewise
    # path without forcing an unvalidated, memory-heavy full-graph capture.
    max_graph_reqs = min(max(int(max_num_seqs), 1), max_reqs_cap)
    capture_sizes = {
        size for size in _SM70_NOMTP_CUDAGRAPH_CAPTURE_SIZES if size <= max_graph_reqs
    }
    capture_sizes.update((1, 2, max_graph_reqs))
    return sorted(capture_sizes)


def _sm70_max_cudagraph_capture_size(
    capture_sizes: list[int], max_num_batched_tokens: int
) -> int:
    # The generic sizing later drops capture sizes above max_num_batched_tokens.
    # A cap above the largest remaining size would then read as a user setting
    # that contradicts the capture sizes and fail config validation.
    return max(size for size in capture_sizes if size <= max_num_batched_tokens)


def _sm70_mtp_cudagraph_capture_sizes(
    max_num_seqs: int,
    decode_query_len: int,
    *,
    max_reqs_cap: int = 16,
) -> list[int]:
    """Return exact SM70 MTP verifier token shapes for production requests."""
    max_graph_reqs = min(max(int(max_num_seqs), 1), max_reqs_cap)
    request_sizes = {
        size for size in _SM70_MTP_CUDAGRAPH_REQUEST_SIZES if size <= max_graph_reqs
    }
    request_sizes.add(max_graph_reqs)
    return [decode_query_len * size for size in sorted(request_sizes)]


def _sm70_speculative_cudagraph_capture_sizes(
    max_num_seqs: int,
    decode_query_len: int,
    *,
    include_mixed: bool = True,
    max_reqs_cap: int = 32,
) -> list[int]:
    """Return bounded auxiliary and verifier shapes without a TP contract."""
    # DFlash verification has the same B32 attention/layout coverage as
    # ordinary decode. A 16-request cap leaves C32 outside CUDA Graph replay.
    max_graph_reqs = min(max(int(max_num_seqs), 1), max_reqs_cap)
    request_sizes = {
        size for size in _SM70_MTP_CUDAGRAPH_REQUEST_SIZES if size <= max_graph_reqs
    }
    request_sizes.add(max_graph_reqs)
    verifier_sizes = [decode_query_len * size for size in request_sizes]
    sizes = set(_SM70_SPECULATIVE_AUX_CUDAGRAPH_CAPTURE_SIZES) | set(verifier_sizes)
    if include_mixed:
        sizes |= set(_SPECULATIVE_MIXED_CUDAGRAPH_CAPTURE_SIZES)
    return sorted(sizes)


def apply_runtime_policy_defaults(self):
    from vllm.config.policy_defaults import PolicyDefaults
    from vllm.model_executor.models.runtime_defaults import (
        _is_sm70_qwen38_decode_compile_contract,
    )
    from vllm.platforms import current_platform

    defaults = PolicyDefaults(self)
    is_sm70 = current_platform.is_cuda() and _any_participating_device_is_capability(
        self, (7, 0)
    )
    for env_name in _apply_sm70_batch_gemm_defaults(
        is_sm70=is_sm70,
        defaults=defaults,
        device_bytes=min_participating_device_bytes(
            self.parallel_config, self.device_config.device
        )
        if is_sm70
        else None,
    ):
        logger.info_once(
            "Auto-setting %s=%s for SM70 batch GEMM. "
            "Local operators select compatible layouts and shapes. "
            "Set it explicitly to override.",
            env_name,
            defaults[env_name],
        )

    sm70_glm5_dflash_tp8_pp1_verifier = self.apply_model_runtime_defaults(
        defaults,
        "collectives",
        is_sm70=(
            current_platform.is_cuda()
            and _any_participating_device_is_capability(self, (7, 0))
        ),
    )

    if (
        self.model_config is not None
        and self.scheduler_config.enable_chunked_prefill
        and self.model_config.dtype == torch.float32
        and current_platform.get_device_capability() == (7, 5)
    ):
        logger.warning_once(
            "Turing devices tensor cores do not support float32 matmul. "
            "To workaround this limitation, vLLM will set 'ieee' input "
            "precision for chunked prefill triton kernels."
        )

    if defaults.value("VLLM_SM70_USE_BREAKABLE_CUDAGRAPH"):
        if current_platform.is_cuda() and _any_participating_device_is_capability(
            self, (7, 0)
        ):
            if "VLLM_USE_BREAKABLE_CUDAGRAPH" not in defaults:
                defaults["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
                logger.info_once(
                    "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1 because "
                    "VLLM_SM70_USE_BREAKABLE_CUDAGRAPH=1 was requested on "
                    "SM70/V100. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt "
                    "out."
                )
            elif defaults.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "0":
                logger.warning_once(
                    "VLLM_SM70_USE_BREAKABLE_CUDAGRAPH=1 was requested on "
                    "SM70/V100, but explicit VLLM_USE_BREAKABLE_CUDAGRAPH=0 "
                    "takes precedence."
                )
        else:
            logger.warning_once(
                "Ignoring VLLM_SM70_USE_BREAKABLE_CUDAGRAPH=1 because the "
                "current platform is not SM70/V100."
            )

    if self.model_config is not None and self.model_config.enforce_eager:
        logger.warning(
            "Enforce eager set, disabling torch.compile and CUDAGraphs. "
            "This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none"
        )
        self.compilation_config.mode = CompilationMode.NONE
        self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    if defaults.get("TORCH_COMPILE_DISABLE") == "1":
        logger.warning(
            "TORCH_COMPILE_DISABLE is set, disabling torch.compile. "
            "This is equivalent to setting -cc.mode=none"
        )
        self.compilation_config.mode = CompilationMode.NONE

    self.apply_model_runtime_defaults(defaults, "breakable", is_sm70=False)

    if defaults.value("VLLM_USE_BREAKABLE_CUDAGRAPH"):
        logger.warning_once(
            "VLLM_USE_BREAKABLE_CUDAGRAPH is set, disabling vLLM's "
            "torch.compile pipeline. Equivalent to -cc.mode=none."
        )
        self.compilation_config.mode = CompilationMode.NONE

    sm70_compile_disabled_by_user = (
        (self.model_config is not None and self.model_config.enforce_eager)
        or defaults.get("TORCH_COMPILE_DISABLE") == "1"
        or defaults.value("VLLM_USE_BREAKABLE_CUDAGRAPH")
    )
    sm70_no_compile_decode_graph_requested = defaults.value(
        "VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE"
    )

    attention_backend = self.attention_config.backend
    attention_backend_name = getattr(attention_backend, "name", attention_backend)
    sm70_flash_v100_backend = attention_backend is None or attention_backend_name in (
        "FLASH_ATTN_V100",
        "FLASHINFER_SM70",
    )
    sm70_flash_v100_baseline = (
        current_platform.is_cuda()
        and _any_participating_device_is_pre_ampere(self)
        and defaults.value("VLLM_SM70_FLASH_ATTN_V100")
        and sm70_flash_v100_backend
    )
    if sm70_flash_v100_baseline:
        if (
            self.model_config is not None
            and self.model_config.multimodal_config is not None
            and not self.model_config.multimodal_config.language_model_only
        ):
            from vllm.config.multimodal import VideoDummyOptions

            mm_cfg = self.model_config.multimodal_config
            limit_per_prompt = mm_cfg.limit_per_prompt
            if "video" not in limit_per_prompt:
                limit_per_prompt["video"] = VideoDummyOptions(
                    count=0,
                    num_frames=None,
                    width=None,
                    height=None,
                )
                logger.info_once(
                    "Using SM70 Flash-V100 multimodal default: image=unlimited, "
                    "video=0. Set --limit-mm-per-prompt to override."
                )
            if (
                mm_cfg.mm_encoder_batch_size == 0
                and mm_cfg.get_limit_per_prompt("image") >= 1
            ):
                mm_cfg.mm_encoder_batch_size = 1
        self.apply_model_runtime_defaults(defaults, "prefill", is_sm70=True)
        self.kernel_config.gdn.apply_platform_defaults()
        sm70_baseline_env_defaults = {
            "VLLM_SM70_GEMMA_RMS_NORM_COMPILE_NATIVE": "1",
        }
        if (
            not sm70_compile_disabled_by_user
            and not sm70_no_compile_decode_graph_requested
        ):
            sm70_baseline_env_defaults["VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH"] = "1"
        elif "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH" not in defaults:
            logger.info_once(
                "Not auto-setting "
                "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH=1 for the "
                "SM70 Flash-V100 baseline because no-compile decode graph "
                "is requested or compile was explicitly disabled."
            )
        for env_name, env_value in sm70_baseline_env_defaults.items():
            if env_name not in defaults:
                defaults[env_name] = env_value
                logger.info_once(
                    "Auto-setting %s=%s for the SM70 Flash-V100 "
                    "baseline. Set it explicitly to override.",
                    env_name,
                    env_value,
                )
        if (
            not sm70_compile_disabled_by_user
            and not sm70_no_compile_decode_graph_requested
            and defaults.value("VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH")
        ):
            for env_name in self.apply_model_runtime_defaults(
                defaults,
                "projections",
                is_sm70=profile_devices(
                    self.parallel_config, self.device_config.device
                ).all_engine,
            ):
                logger.info_once(
                    "Auto-setting %s=1 for shape-checked SM70 Qwen4Exp "
                    "FP16 decode operators. Set it explicitly to override.",
                    env_name,
                )
        if (
            _is_sm70_qwen38_decode_compile_contract(
                self.model_config,
                self.speculative_config,
                self.parallel_config,
            )
            and defaults.value("VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH")
            and (
                defaults.value("VLLM_SM70_QWEN38_FP16_GEMV")
                or defaults.value("VLLM_SM70_QWEN38_FUSED_GDN_INPUT_FP16")
                or defaults.value("VLLM_SM70_QWEN38_FUSED_HC_FP16")
            )
            and "VLLM_SM70_QWEN38_DUAL_COMPILE" not in defaults
        ):
            defaults["VLLM_SM70_QWEN38_DUAL_COMPILE"] = "1"
            logger.info_once(
                "Auto-enabling the SM70 Qwen3.8 dual-compile lane: "
                "large prefill and FULL decode graphs share one model."
            )
        if (
            _is_sm70_qwen38_decode_compile_contract(
                self.model_config,
                self.speculative_config,
                self.parallel_config,
            )
            and defaults.value("VLLM_SM70_QWEN38_DUAL_COMPILE")
            # The disk offload worker needs local multiprocessing endpoints.
            # Independently admitted projection operators retain their guards.
            and self.parallel_config.pipeline_parallel_size == 1
            and self.parallel_config.data_parallel_backend == "mp"
            and self.parallel_config.data_parallel_size_local
            == self.parallel_config.data_parallel_size
            and not any(
                name in defaults
                for name in (
                    "VLLM_SM70_QWEN38_HYBRID_PLE",
                    "VLLM_PLE_CPU_OFFLOAD",
                    "VLLM_PLE_DISK_OFFLOAD",
                )
            )
        ):
            # Host KV already holds history in pinned memory, so auto mode
            # keeps PLE on disk unless the user explicitly requested --ple-offload ram.
            host_kv = self.kernel_config.qsa_host_kv
            ple_offload_mode = getattr(self.offload_config, "ple_offload", "auto")
            ple_mode, host_gib = _apply_sm70_qwen38_disk_ple_defaults(
                self.parallel_config,
                defaults=defaults,
                model=(
                    None
                    if (host_kv and ple_offload_mode == "auto")
                    else self.model_config.model
                ),
                offload_mode=ple_offload_mode,
            )
            if ple_mode == "pinned":
                logger.info_once(
                    "Enabled full pinned-host PLE (ple_offload=%s): both decode "
                    "and prefill gather %s GiB pinned-host shards per rank "
                    "(0.0 GiB GPU VRAM, no disk offload worker).",
                    ple_offload_mode,
                    host_gib if host_gib is not None else "auto",
                )
            else:
                logger.info_once(
                    "Enabled disk-mmap PLE (ple_offload=%s): bounded row cache "
                    "(~1.5 GiB host RAM, 0.0 GiB GPU VRAM, no pinned table).",
                    ple_offload_mode,
                )
        elif (
            getattr(self.offload_config, "ple_offload", "auto") in ("disk", "ram")
            and getattr(
                getattr(self.model_config, "hf_text_config", None),
                "ple_layer_ids",
                None,
            )
            and self.parallel_config.pipeline_parallel_size == 1
            and not any(
                name in defaults
                for name in (
                    "VLLM_SM70_QWEN38_HYBRID_PLE",
                    "VLLM_PLE_CPU_OFFLOAD",
                    "VLLM_PLE_DISK_OFFLOAD",
                )
            )
        ):
            ple_offload_mode = self.offload_config.ple_offload
            ple_mode, host_gib = _apply_sm70_qwen38_disk_ple_defaults(
                self.parallel_config,
                defaults=defaults,
                model=self.model_config.model,
                offload_mode=ple_offload_mode,
            )
            logger.info_once(
                "Applied explicit --ple-offload %s placement (mode=%s, host_gib=%s).",
                ple_offload_mode,
                ple_mode,
                host_gib,
            )
    qualification = self.apply_model_runtime_defaults(
        defaults, "verifier", is_sm70=is_sm70
    )
    self.kernel_config.resolve_fp8_verifier_defaults(
        model_quantization=(
            self.model_config.quantization if self.model_config is not None else None
        ),
        speculative_config=self.speculative_config,
        qualification=qualification,
        use_native_block_prefill=is_sm70,
    )

    sm70_flash_0dot3_compile_graph = defaults.value(
        "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH"
    )
    sm70_flash_no_compile_graph = (
        defaults.value("VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE")
        and not sm70_flash_0dot3_compile_graph
    )
    sm70_flash_no_compile_graph_explicit = (
        "VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE" in defaults
    )
    if sm70_flash_0dot3_compile_graph:
        if sm70_compile_disabled_by_user:
            logger.warning_once(
                "Ignoring VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH=1 "
                "because enforce_eager, TORCH_COMPILE_DISABLE, or "
                "VLLM_USE_BREAKABLE_CUDAGRAPH explicitly disables the "
                "compile path."
            )
        elif (
            current_platform.is_cuda()
            and _any_participating_device_is_pre_ampere(self)
            and defaults.value("VLLM_SM70_FLASH_ATTN_V100")
        ):
            min_dev_bytes = min_participating_device_bytes(
                self.parallel_config, self.device_config.device
            )
            util = float(
                getattr(self.cache_config, "gpu_memory_utilization", 0.9) or 0.9
            )
            tight_vram = bool(
                min_dev_bytes is not None and int(min_dev_bytes * util) <= (18 << 30)
            )
            # None means unspecified; explicit modes take precedence.
            if self.compilation_config.mode is None:
                self.compilation_config.mode = CompilationMode.VLLM_COMPILE
            phase_pure_mtp = bool(
                getattr(self.scheduler_config, "split_mtp_phase_pure", False)
                and self.speculative_config is not None
                and self.speculative_config.method == "mtp"
            )
            if self.compilation_config.cudagraph_mode is None:
                # Under tight VRAM (e.g. 16 GB V100 / <= 18 GiB budget) or
                # phase-pure MTP (decode and prefill are separated so piecewise
                # mixed graphs are unused), keep FULL decode graphs while
                # skipping PIECEWISE graphs to save ~350-550 MiB/GPU of graph
                # memory without hurting decode throughput.
                self.compilation_config.cudagraph_mode = (
                    CUDAGraphMode.FULL_DECODE_ONLY
                    if (tight_vram or phase_pure_mtp)
                    else CUDAGraphMode.FULL_AND_PIECEWISE
                )
            if self.compilation_config.cudagraph_capture_sizes is None:
                cudagraph_capture_sizes = _sm70_nomtp_cudagraph_capture_sizes(
                    self.scheduler_config.max_num_seqs,
                    max_reqs_cap=8 if tight_vram else 32,
                )
                if (
                    self.speculative_config is not None
                    and self.speculative_config.num_speculative_tokens
                ):
                    decode_query_len = (
                        self.speculative_config.num_speculative_state_tokens() + 1
                    )
                    smallq_env = "VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q"
                    if smallq_env not in defaults and decode_query_len > defaults.value(
                        "VLLM_FLASH_V100_SMALLQ_DECODE_MAX_Q"
                    ):
                        defaults[smallq_env] = str(decode_query_len)
                        logger.info_once(
                            "Auto-setting %s=%s so SM70 Flash-V100 "
                            "speculative verifier graph capture uses the "
                            "graph-safe small-query decode branch.",
                            smallq_env,
                            decode_query_len,
                        )
                    if (
                        defaults.value("VLLM_SM70_MTP_SPLIT_DRAFT_CUDAGRAPHS")
                        and self.speculative_config.method == "mtp"
                    ):
                        cudagraph_capture_sizes = _sm70_mtp_cudagraph_capture_sizes(
                            self.scheduler_config.max_num_seqs,
                            decode_query_len,
                            max_reqs_cap=8 if tight_vram else 16,
                        )
                        logger.info_once(
                            "Using split SM70 MTP verifier cudagraph token "
                            "shapes %s for Flash-V100 compile graph.",
                            tuple(cudagraph_capture_sizes),
                        )
                    else:
                        cudagraph_capture_sizes = (
                            _sm70_speculative_cudagraph_capture_sizes(
                                self.scheduler_config.max_num_seqs,
                                decode_query_len,
                                include_mixed=not (tight_vram or phase_pure_mtp),
                                max_reqs_cap=8 if tight_vram else 32,
                            )
                        )
                        logger.info_once(
                            "Using bounded SM70 speculative cudagraph token "
                            "shapes %s for Flash-V100 compile graph.",
                            tuple(cudagraph_capture_sizes),
                        )
                elif cudagraph_capture_sizes != [1, 2]:
                    logger.info_once(
                        "Using SM70 no-MTP decode cudagraph request shapes %s.",
                        tuple(cudagraph_capture_sizes),
                    )
                self.compilation_config.cudagraph_capture_sizes = (
                    cudagraph_capture_sizes
                )
            if self.compilation_config.max_cudagraph_capture_size is None:
                self.compilation_config.max_cudagraph_capture_size = (
                    _sm70_max_cudagraph_capture_size(
                        self.compilation_config.cudagraph_capture_sizes,
                        self.scheduler_config.max_num_batched_tokens,
                    )
                )
            if self.compilation_config.use_inductor_graph_partition is None:
                self.compilation_config.use_inductor_graph_partition = False
            self.kernel_config.ir_op_priority.rms_norm = [
                "vllm_c",
                "native",
            ]
            self.kernel_config.ir_op_priority.fused_add_rms_norm = [
                "vllm_c",
                "native",
            ]
            logger.info_once(
                "Using vllm_c RMSNorm priority for SM70 Flash-V100 "
                "0.0.3 compile graph quality parity."
            )
            if defaults.value("VLLM_SM70_FLASH_V100_0DOT3_ELIMINATE_NOOPS"):
                self.compilation_config.pass_config.eliminate_noops = True
                logger.info_once(
                    "Using eliminate_noops=True for SM70 Flash-V100 "
                    "0.0.3 compile graph parity."
                )
            if "VLLM_MQ_BROADCASTER_MAX_CHUNKS" not in defaults:
                defaults["VLLM_MQ_BROADCASTER_MAX_CHUNKS"] = "64"
                logger.info_once(
                    "Auto-setting VLLM_MQ_BROADCASTER_MAX_CHUNKS=64 for "
                    "SM70 Flash-V100 0.0.3 compile graph startup."
                )
            if (
                not self.use_v2_model_runner
                and "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" not in defaults
            ):
                defaults["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
                logger.info_once(
                    "Disabling the legacy SM70 graph memory profiler; "
                    "V2 budgets its graph reserve before KV allocation."
                )
            if "VLLM_SM70_LM_HEAD_TOP1" not in defaults:
                defaults["VLLM_SM70_LM_HEAD_TOP1"] = "0"
                logger.info_once(
                    "Auto-setting VLLM_SM70_LM_HEAD_TOP1=0 for SM70 "
                    "Flash-V100 0.0.3 compile graph quality parity; "
                    "greedy decode keeps the local-logits top1 shortcut."
                )
            sm70_dflash2_graph_cache = self.apply_model_runtime_defaults(
                defaults, "graph_cache", is_sm70=True
            )
            if "VLLM_USE_AOT_COMPILE" not in defaults:
                defaults["VLLM_USE_AOT_COMPILE"] = "1"
                logger.info_once(
                    "Auto-setting VLLM_USE_AOT_COMPILE=1 for SM70 "
                    "Flash-V100 0.0.3 compile graph quality parity."
                )
            elif defaults.get("VLLM_USE_AOT_COMPILE") == "0":
                if sm70_dflash2_graph_cache:
                    logger.info_once(
                        "Using SM70 E4M3 DFlash2 compiled graph caches "
                        "without AOT FX-graph reload; CUDA graphs remain enabled."
                    )
                elif sm70_glm5_dflash_tp8_pp1_verifier:
                    logger.info_once(
                        "Using the quality-qualified regular torch.compile "
                        "path for SM70 GLM-5.3 DFlash2 TP8/PP1."
                    )
                else:
                    logger.warning_once(
                        "VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH=1 with "
                        "explicit VLLM_USE_AOT_COMPILE=0 is a diagnostic-only "
                        "configuration: regular torch.compile reproduced "
                        "deterministic greedy token drift."
                    )
            elif sm70_dflash2_graph_cache and defaults.value("VLLM_USE_AOT_COMPILE"):
                logger.warning_once(
                    "Explicit VLLM_USE_AOT_COMPILE=1 selects AOT cache reload, "
                    "which failed complete-output parity for the SM70 E4M3 "
                    "DFlash2 release contract. Remove this override to reuse "
                    "compiled graph caches without AOT FX-graph reload."
                )
            inductor = self.compilation_config.inductor_compile_config
            inductor["combo_kernels"] = True
            # Disable trial-tensor combo benchmarking on tight <= 18 GiB (16 GB
            # V100) devices where trial tensors can trigger capture-time OOM.
            inductor.setdefault("benchmark_combo_kernel", not tight_vram)
            logger.info_once(
                "Using combo_kernels=True and benchmark_combo_kernel=%s "
                "for SM70 Flash-V100 0.0.3 compile graph quality parity.",
                inductor["benchmark_combo_kernel"],
            )
            logger.info_once(
                "Using SM70 Flash-V100 0.0.3 compile CUDA graph policy: "
                "mode=%s, cudagraph_mode=%s, "
                "capture_sizes=%s.",
                self.compilation_config.mode.name,
                self.compilation_config.cudagraph_mode.name,
                tuple(self.compilation_config.cudagraph_capture_sizes),
            )
        else:
            logger.warning_once(
                "Ignoring VLLM_SM70_FLASH_V100_0DOT3_COMPILE_GRAPH=1 "
                "because the current platform is not SM70 CUDA or "
                "VLLM_SM70_FLASH_ATTN_V100 is disabled."
            )
    if sm70_flash_no_compile_graph:
        if self.model_config is not None and self.model_config.enforce_eager:
            logger.warning_once(
                "Ignoring VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE=1 "
                "because enforce_eager disables CUDA graphs."
            )
        elif (
            current_platform.is_cuda()
            and _any_participating_device_is_pre_ampere(self)
            and defaults.value("VLLM_SM70_FLASH_ATTN_V100")
        ):
            capture_size = max(
                1,
                defaults.value("VLLM_SM70_FLASH_V100_DECODE_GRAPH_CAPTURE_SIZE"),
            )
            if self.compilation_config.mode is None:
                self.compilation_config.mode = CompilationMode.NONE
            if self.compilation_config.cudagraph_mode is None:
                self.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            if self.compilation_config.cudagraph_capture_sizes is None:
                self.compilation_config.cudagraph_capture_sizes = list(
                    range(1, capture_size + 1)
                )
            if self.compilation_config.max_cudagraph_capture_size is None:
                self.compilation_config.max_cudagraph_capture_size = (
                    _sm70_max_cudagraph_capture_size(
                        self.compilation_config.cudagraph_capture_sizes,
                        self.scheduler_config.max_num_batched_tokens,
                    )
                )
            logger.info_once(
                "Using SM70 Flash-V100 no-compile decode CUDA graph "
                "policy: mode=%s, cudagraph_mode=%s, "
                "capture_size=%d.",
                self.compilation_config.mode.name,
                self.compilation_config.cudagraph_mode.name,
                capture_size,
            )
        else:
            if sm70_flash_no_compile_graph_explicit:
                logger.warning_once(
                    "Ignoring "
                    "VLLM_SM70_FLASH_V100_DECODE_GRAPH_NO_COMPILE=1 "
                    "because the current platform is not SM70 CUDA or "
                    "VLLM_SM70_FLASH_ATTN_V100 is disabled."
                )

    defaults.finish()
    if defaults.value("VLLM_BATCH_INVARIANT"):
        self.parallel_config.communication.symm_mem = False
        self.parallel_config.communication.sources["symm_mem"] = (
            "safety:batch_invariant"
        )
        self.compilation_config.runtime.aot_compile = False
        self.compilation_config.runtime.sources["aot_compile"] = (
            "safety:batch_invariant"
        )
        if self.compilation_config.runtime.sources.get("mega_aot") == "default":
            self.compilation_config.runtime.mega_aot = False
    if self.offload_config.ple.cpu or self.offload_config.ple.hybrid:
        self.parallel_config.ensure_ple_offload_ipc_path()

    return defaults
