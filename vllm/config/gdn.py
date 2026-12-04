# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Initialized GDN computation policy and legacy input provenance."""

import importlib.metadata
import os
import platform
import shutil
from dataclasses import fields
from typing import ClassVar, Literal

from pydantic import Field

from vllm.config.gdn_projection import GdnProjectionConfig
from vllm.config.gdn_schedule import GdnScheduleConfig
from vllm.config.gdn_state import GdnStateConfig
from vllm.config.utils import config, hash_factors
from vllm.logger import init_logger

logger = init_logger(__name__)

GDN_LEGACY_FIELDS = {
    "packed_recurrent_decode": "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE",
    "mixed_qkv_decode": "VLLM_SM70_FUSED_SIGMOID_MIXED_QKV",
    "flashqla_decode": "VLLM_SM70_GDN_DECODE_FLASHQLA",
    "legacy_prefill_prep": "VLLM_SM70_GDN_LEGACY_PREFILL_PREP",
}
GDN_TEXT_FLAGS = {
    "original_prefill": ("VLLM_SM70_FLASHQLA_ORIGINAL_PREFILL", True),
    "indexed_prefill": ("VLLM_SM70_FLASHQLA_INDEXED_PREFILL", False),
    "direct_prefill_output": ("VLLM_SM70_FLASHQLA_DIRECT_OUTPUT", True),
    "decode_warmup": ("VLLM_SM70_FLASHQLA_DECODE_WARMUP", False),
}

GDN_NATIVE_ALIASES = {
    "flashqla_column_groups": "FLASH_QLA_SM70_COLUMN_GROUPS_PER_BLOCK",
}

GDN_FALLBACK_ALIASES = {
    "original_prefill": "FLASH_QLA_SM70_USE_ORIGINAL_TILELANG",
}


def _glibc_incompatible_with_cuda128_nvcc() -> bool:
    """Detect glibc >= 2.41 + CUDA < 12.9 where nvcc hits C23 math header
    noexcept conflicts during TileLang JIT compilation (#626)."""
    try:
        lib, ver = platform.libc_ver()
        if lib != "glibc" or not ver:
            return False
        parts = tuple(int(p) for p in ver.split(".")[:2])
        if parts < (2, 41):
            return False
        import torch

        cuda_ver = getattr(torch.version, "cuda", None)
        if not cuda_ver:
            return False
        c_parts = tuple(int(p) for p in str(cuda_ver).split(".")[:2])
        return c_parts < (12, 9)
    except Exception:
        return False


def _tilelang_nvcc_available() -> bool:
    """Whether TileLang's JIT will find an ``nvcc`` to compile with.

    Follows ``tilelang.env._find_cuda_home``: ``CUDA_HOME``/``CUDA_PATH``, then
    ``nvcc`` on ``PATH``, then the ``nvidia-cuda-nvcc`` wheel, then
    ``/usr/local/cuda``. A runtime-only CUDA install has the directory but no
    compiler, so the chosen home must contain ``bin/nvcc``.
    """
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home:
        return os.path.isfile(os.path.join(home, "bin", "nvcc"))
    if shutil.which("nvcc"):
        return True
    try:
        files = importlib.metadata.files("nvidia-cuda-nvcc") or []
    except importlib.metadata.PackageNotFoundError:
        files = []
    if any(file.name == "nvcc" for file in files):
        return True
    return os.path.isfile("/usr/local/cuda/bin/nvcc")


@config
class GdnConfig:
    """Static policy; tensor admission and dynamic token dispatch stay in providers.

    Resolve after the existing model/platform default checkpoints, before loading
    GDN layers. A configuration without GDN does not read its legacy controls or
    contribute these options to graph hashes.
    """

    projection: GdnProjectionConfig = Field(default_factory=GdnProjectionConfig)
    """Projection, layout and opaque-boundary policy captured before compilation."""

    state: GdnStateConfig = Field(default_factory=GdnStateConfig)
    """State indices, metadata preparation and speculative boundary policy."""

    schedule: GdnScheduleConfig = Field(default_factory=GdnScheduleConfig)
    """Per-engine FLA tuning, shared by all recurrence and prefill stages."""

    prefill_backend: str | None = None
    """Requested backend; None preserves the additional_config compatibility key."""
    packed_recurrent_decode: bool | None = None
    """Use the existing packed recurrent decode candidate."""
    mixed_qkv_decode: bool | None = None
    """Admit the existing fused sigmoid mixed-QKV recurrence."""
    flashqla_decode: bool | None = None
    """Admit the existing FlashQLA global-state decode provider."""
    legacy_prefill_prep: bool | None = None
    """Keep separate prefill packing/gating as an explicit diagnostic algorithm."""
    original_prefill: bool | None = None
    """Use original TileLang FlashQLA prefill, including the historical alias."""
    original_prefill_threads: Literal[128, 256] | None = None
    """128 by default; 256 accelerates qualified long prefill tensors."""
    indexed_prefill: bool | None = None
    """Allow original prefill to address and update the resident state directly."""
    direct_prefill_output: bool | None = None
    """Supply the existing preallocated output when its tensor contract matches."""
    decode_warmup: bool | None = None
    """Warm the optional FlashQLA decode provider; not a computation hash input."""
    flashqla_column_groups: int | None = None
    """Native FlashQLA columns; -1 retains its dynamic M/head heuristic."""
    native_verify: bool | None = None
    """Existing sequential CUDA verifier; legacy KernelConfig flag remains valid."""
    resolved: bool = Field(default=False, init=False)
    """Whether an active engine has captured this configuration."""
    active_prefill_backend: str | None = Field(default=None, init=False)
    """Existing selector's bound result, captured before model compilation."""
    sources: dict[str, str] = Field(default_factory=dict, init=False)
    """Initialization provenance; excluded from computation hashes."""

    def apply_platform_defaults(self) -> None:
        """Called at the original baseline checkpoint, without process writes."""
        for name in ("packed_recurrent_decode", "flashqla_decode"):
            if (
                getattr(self, name) is None
                and GDN_LEGACY_FIELDS[name] not in os.environ
            ):
                setattr(self, name, True)
                self.sources[name] = "platform baseline"
        if self.original_prefill_threads is None:
            self.original_prefill_threads = 256
            self.sources["original_prefill_threads"] = "platform baseline"
        # Schedule defaults are already true. Their parser intentionally keeps
        # the original exact-'1' semantics and explicit legacy overrides.

    def resolve(self, *, additional_config=None, native_verify: bool = False) -> None:
        if self.resolved:
            return
        if self.original_prefill_threads is None:
            self.original_prefill_threads = 128
            self.sources["original_prefill_threads"] = "default"
        else:
            self.sources["original_prefill_threads"] = "typed"
        from vllm import envs

        if self.prefill_backend is None:
            supplied = (
                isinstance(additional_config, dict)
                and "gdn_prefill_backend" in additional_config
            )
            value = (
                additional_config.get("gdn_prefill_backend", "auto")
                if isinstance(additional_config, dict)
                else "auto"
            )
            self.prefill_backend = str(value).strip().lower()
            self.sources["prefill_backend"] = (
                "additional_config.gdn_prefill_backend" if supplied else "default"
            )
        else:
            self.prefill_backend = self.prefill_backend.strip().lower()
            self.sources["prefill_backend"] = "typed"
        for field, legacy in GDN_LEGACY_FIELDS.items():
            if getattr(self, field) is None:
                setattr(self, field, envs.environment_variables[legacy]())
                self.sources[field] = legacy if legacy in os.environ else "default"
            else:
                self.sources.setdefault(field, "typed")
        for field, (legacy, default) in GDN_TEXT_FLAGS.items():
            if getattr(self, field) is not None:
                self.sources[field] = "typed"
                continue
            raw = os.environ.get(legacy)
            source = legacy if raw is not None else "default"
            if raw is None and field == "original_prefill":
                raw = os.environ.get(GDN_FALLBACK_ALIASES[field])
                if raw is not None:
                    source = GDN_FALLBACK_ALIASES[field]
            value = (
                default
                if raw is None
                else raw.strip().lower() not in ("0", "false", "no", "off", "")
            )
            if (
                field == "original_prefill"
                and raw is None
                and value
                and (
                    not _tilelang_nvcc_available()
                    or _glibc_incompatible_with_cuda128_nvcc()
                )
            ):
                # The original prefill JIT-compiles with nvcc on first use. A
                # bare wheel install (or glibc >= 2.41 with CUDA < 12.9) cannot
                # compile TileLang cleanly; fall back to the prebuilt kernel.
                if _glibc_incompatible_with_cuda128_nvcc():
                    logger.warning_once(
                        "glibc >= 2.41 with CUDA < 12.9 detected; skipping "
                        "TileLang JIT prefill to avoid C23 math header "
                        "conflicts (#626) and using the prebuilt GDN kernel."
                    )
                    source = "default:glibc_incompatible"
                else:
                    logger.warning_once(
                        "No CUDA toolkit (nvcc) found for TileLang; GDN prefill "
                        "uses the prebuilt kernel. Set CUDA_HOME to a toolkit to "
                        "use the original TileLang prefill."
                    )
                    source = "default:no_nvcc"
                value = False
            setattr(self, field, value)
            self.sources[field] = source
        if self.native_verify is None:
            self.native_verify = native_verify
            self.sources["native_verify"] = (
                "KernelConfig.sm70_gdn_verify" if native_verify else "default"
            )
        else:
            self.sources["native_verify"] = "typed"
        if self.flashqla_column_groups is None:
            from vllm.config.flash_v100 import native_value

            alias = GDN_NATIVE_ALIASES["flashqla_column_groups"]
            raw = os.environ.get(alias)
            self.flashqla_column_groups = (
                -1 if raw is None or raw == "" else native_value("optional_atoi", raw)
            )
            # The owner uses -1 for an absent override. An explicit legacy
            # atoi result of -1 was invalid and must not become automatic.
            if raw and self.flashqla_column_groups == -1:
                self.flashqla_column_groups = 0
            self.sources["flashqla_column_groups"] = (
                alias if raw is not None else "default"
            )
        else:
            self.sources["flashqla_column_groups"] = "typed"
        self.projection.resolve()
        self.state.resolve()
        self.schedule.resolve()
        self.resolved = True

    def compile_ignored_aliases(self):
        from vllm.config.gdn_schedule import GDN_SCHEDULE_FIELDS
        from vllm.config.gdn_state import GDN_STATE_FIELDS

        return (
            set(GDN_LEGACY_FIELDS.values())
            | {name for name, _ in GDN_TEXT_FLAGS.values()}
            | set(GDN_NATIVE_ALIASES.values())
            | set(GDN_FALLBACK_ALIASES.values())
            | set(GDN_STATE_FIELDS.values())
            | {name for name, _, _ in GDN_SCHEDULE_FIELDS.values()}
            | set(self.projection.aliases.values())
        )

    def compute_hash(self) -> str:
        return hash_factors(self.graph_options())

    def graph_options(self) -> dict:
        if not self.resolved:
            return {}
        options = {
            field.name: (
                {
                    field: getattr(self.projection, field)
                    for field in self.projection.aliases
                }
                if field.name == "projection"
                else self.schedule.graph_options()
                if field.name == "schedule"
                else self.state.graph_options()
                if field.name == "state"
                else getattr(self, field.name)
            )
            for field in fields(self)
            if field.name
            not in {"resolved", "sources", "decode_warmup", "active_prefill_backend"}
        }
        flashqla_backend = self.active_prefill_backend == "flashqla_sm70"
        if self.active_prefill_backend is not None:
            options["prefill_backend"] = self.active_prefill_backend
            if not flashqla_backend:
                options.pop("original_prefill")
                options.pop("indexed_prefill")
            # Only the native prefill and FlashQLA's dtype fallback can consume
            # FLA chunk tuning. Recurrent schedules remain active in every plan.
            if self.active_prefill_backend in ("flashinfer", "cutedsl"):
                options["schedule"] = {
                    name: value
                    for name, value in self.schedule.graph_options().items()
                    if name.startswith(("recurrent_", "sigmoid_"))
                }
        if self.original_prefill is False or (
            self.active_prefill_backend is not None and not flashqla_backend
        ):
            options.pop("original_prefill_threads")
        if not self.flashqla_decode and (not flashqla_backend or self.original_prefill):
            options.pop("flashqla_column_groups")
        return options


def resolve_gdn_config(vllm_config) -> GdnConfig:
    """Bind once at GDN initialization, after existing engine defaults."""
    kernel = getattr(vllm_config, "kernel_config", None)
    policy = getattr(kernel, "gdn", None)
    if policy is None:
        policy = GdnConfig()
    if not policy.resolved:
        from vllm.config.kernel import KernelConfig

        mtp_native_verify = KernelConfig.mtp_native_gdn_verify(
            getattr(vllm_config, "model_config", None),
            getattr(vllm_config, "speculative_config", None),
            getattr(vllm_config, "parallel_config", None),
        )
        policy.resolve(
            additional_config=getattr(vllm_config, "additional_config", None),
            native_verify=bool(getattr(kernel, "sm70_gdn_verify", False))
            or mtp_native_verify,
        )
    return policy


@config
class GdnProfileConfig:
    """Prefill synchronization/timing diagnostics; never a graph hash input."""

    aliases: ClassVar[dict[str, str]] = {
        "enabled": "VLLM_SM70_GDN_PREFILL_PROFILE",
        "max_logs": "VLLM_SM70_GDN_PREFILL_PROFILE_MAX_LOGS",
        "max_per_stage": "VLLM_SM70_GDN_PREFILL_PROFILE_MAX_PER_STAGE",
    }

    enabled: bool | None = None
    """Enable the existing per-stage prefill timing log."""
    max_logs: int | None = None
    """Engine-wide log budget; preserve zero and negative legacy limits."""
    max_per_stage: int | None = None
    """Per-layer/stage log budget."""
    resolved: bool = Field(default=False, init=False)
    """Whether initialization captured the diagnostic policy."""

    def resolve(self) -> None:
        if self.resolved:
            return
        if self.enabled is None:
            raw = os.environ.get(self.aliases["enabled"], "")
            self.enabled = raw.strip().lower() in ("1", "true", "yes", "on")
        for name, legacy, default in (
            ("max_logs", self.aliases["max_logs"], 256),
            ("max_per_stage", self.aliases["max_per_stage"], 2),
        ):
            if getattr(self, name) is None:
                value = (
                    int(os.environ.get(legacy, str(default)))
                    if self.enabled
                    else default
                )
                setattr(self, name, value)
        self.resolved = True

    def compile_ignored_aliases(self):
        return set(self.aliases.values())
