# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from pydantic import Field, field_validator, model_validator

from vllm.config.execution_policy import LayerExecutionPolicy
from vllm.config.gdn import GdnConfig
from vllm.config.legacy_inputs import LegacyInputs
from vllm.config.sm70_moe import Sm70MoEConfig
from vllm.config.sm70_native import Sm70NativeConfig
from vllm.config.sm70_runtime import Sm70RuntimeConfig
from vllm.config.sm70_sparse import Sm70SparseConfig
from vllm.config.utils import config, get_hash_factors, hash_factors
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


SM70_AWQ_LINEAR_ALIASES = {
    "enabled": "VLLM_SM70_AWQ_TURBOMIND",
    "prefill_exact_dense": "VLLM_SM70_AWQ_PREFILL_EXACT_DENSE",
    "fused_silu": "VLLM_SM70_AWQ_MLP_ENGINE",
}
SM70_FP8_LINEAR_ALIASES = {
    "enabled": "VLLM_SM70_FP8_TURBOMIND",
    "dequant_fallback": "VLLM_SM70_FP8_DEQUANT_FALLBACK",
    "qpn8": "VLLM_SM70_FP8_QPN8",
    "qpn8_pp2_tp4": "VLLM_SM70_FP8_QPN8_PP2_TP4",
    "qpn8_shared_gate": "VLLM_SM70_FP8_QPN8_PP2_TP4_SHARED_GATE",
    "prescaled_decode": "VLLM_SM70_FP8_PRESCALED_M1_DECODE",
    "prescaled_shared_gate": "VLLM_SM70_FP8_PRESCALED_M1_SHARED_GATE",
    "prefill_prescaled": "VLLM_SM70_FP8_PREFILL_PRESCALED",
    "prefill_exact_dense": "VLLM_SM70_FP8_PREFILL_EXACT_DENSE",
    "prefill_visible_dense_mm": "VLLM_SM70_FP8_PREFILL_VISIBLE_DENSE_MM",
    "gated_silu": "VLLM_SM70_FP8_DENSE_GATED_SILU",
    "batch_prescaled": "VLLM_SM70_FP8_BATCH_PRESCALED",
}
SM70_NVFP4_LINEAR_ALIASES = {
    "qpn2": "VLLM_SM70_NVFP4_QPN2",
    "prefill": "VLLM_SM70_NVFP4_QPN2_PREFILL",
    "shared_weight": "VLLM_SM70_NVFP4_QPN2_SHARED_WEIGHT",
    "shared_scales": "VLLM_SM70_NVFP4_QPN2_SHARED_SCALES",
    "prefill_min_m": "VLLM_SM70_NVFP4_QPN2_PREFILL_MIN_M",
}


SM70_LOADER_ALIASES = {
    "awq": {"moe_disable": "VLLM_SM70_AWQ_MOE_DISABLE"},
    "fp8": {"moe_dequant_fallback": "VLLM_SM70_FP8_MOE_DEQUANT_FALLBACK"},
    "nvfp4": {
        "qpn4": "VLLM_SM70_NVFP4_QPN4",
        "enabled": "VLLM_SM70_NVFP4_TURBOMIND",
        "gated_silu": "VLLM_SM70_NVFP4_DENSE_GATED_SILU",
        "down_scale_code": "VLLM_SM70_NVFP4_QPN4_DOWN_SCALE_CODE",
    },
}


@config
class IrOpPriorityConfig:
    """
    Configuration for vLLM IR op priority for dispatching/lowering during the
    forward pass. Each member is a list of strings, which will be installed
    in worker init via vllm.ir.ops.<op_name>.set_default().
    A single comma-separated string is accepted as well,

    If specified manually, platform defaults will be appended to the lists.
    See KernelConfig.set_platform_defaults().
    """

    rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.rms_norm"""

    fused_add_rms_norm: list[str] = Field(default_factory=list)
    """Priority list for vllm.ir.ops.fused_add_rms_norm"""

    def compute_hash(self) -> str:
        """
        Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.

        Also, manually add IR op impl UUIDs to make sure they affect the compile cache.
        """
        factors = get_hash_factors(self, set())

        # Implementations are hidden from Dynamo,
        # so they don't show up in the traced files list.
        from vllm.ir.op import IrOp

        assert "_impls" not in factors
        factors["_impls"] = {
            name: {
                provider: IrOp.registry[name].impls[provider].uuid() for provider in p
            }
            for name, p in asdict(self).items()  # type: ignore[call-overload]
        }

        return hash_factors(factors)

    @field_validator("*", mode="before")
    @classmethod
    def _to_list_str(cls, value: str | list[str]):
        if isinstance(value, str):
            value = value.replace(" ", "").split(",")

        assert all(isinstance(v, str) for v in value)
        return value

    def _iter_op_priorities(self):
        """
        Yield (IrOp, priority_list) for each field, after importing platform
        kernels and validating each entry.
        """
        from vllm.ir.op import IrOp
        from vllm.platforms import current_platform

        current_platform.import_ir_kernels()

        for field in fields(self):  # type: ignore[arg-type]
            op_priority = getattr(self, field.name)
            assert op_priority is not None, (
                f"IR op priority for {field.name} must be set"
            )
            logger.debug("Setting IR op priority for %s to %s", field.name, op_priority)
            yield IrOp.registry[field.name], op_priority

    def set_default(self) -> None:
        """
        Permanently set the IR op priority for all op members.
        """
        for ir_op, op_priority in self._iter_op_priorities():
            ir_op.set_default(op_priority)

    @contextlib.contextmanager
    def set_priority(self):
        """
        Context manager to set the IR op priority for all op members.
        It also imports IR kernel implementations for the current platform
        to ensure all implementations are made available.
        """
        with contextlib.ExitStack() as stack:
            for ir_op, op_priority in self._iter_op_priorities():
                stack.enter_context(ir_op.set_priority(op_priority))
            yield

    @classmethod
    def with_default(
        cls, default: list[str], /, **kwargs: list[str]
    ) -> "IrOpPriorityConfig":
        """
        A helper to create an IrOpPriorityConfig where fields not specified in kwargs
        use the given default list.
        """
        for field in fields(cls):  # type: ignore[arg-type]
            if field.name not in kwargs:
                kwargs[field.name] = list(default)

        return cls(**kwargs)


MoEBackend = Literal[
    "auto",
    "triton",
    "deep_gemm",
    "deep_gemm_mega_moe",
    "cutlass",
    "flashinfer_trtllm",
    "flashinfer_cutlass",
    "flashinfer_cutedsl",
    "flashinfer_b12x",
    "marlin",
    "sm70_skinny",
    "humming",
    "triton_unfused",
    "aiter",
    "emulation",
]

LinearBackend = Literal[
    "auto",
    "turbomind",
    "cutlass",
    "flashinfer_cutlass",
    "flashinfer_trtllm",
    "flashinfer_cudnn",
    "marlin",
    "triton",
    "deep_gemm",
    "torch",
    "aiter",
    "machete",
    "fbgemm",
    "conch",
    "exllama",
    "emulation",
]


@config
class Sm70LinearCompatibility:
    """B's format policy keeps compatibility input capture separate from activation."""

    legacy: LegacyInputs = Field(default_factory=LegacyInputs)
    """Serializable input snapshot, excluded from effective calculation hashes."""
    input_aliases: ClassVar[tuple[str, ...]] = ()
    loader_aliases: ClassVar[dict[str, str]] = {}

    def capture_inputs(self) -> None:
        self.legacy.capture(
            (
                *self.input_aliases,
                *self.loader_aliases.values(),
                "VLLM_SM70_QUANT_BACKEND",
            )
        )

    def loader_value(self, field):
        self.capture_inputs()
        value = getattr(self, field)
        return self.legacy.value(self.loader_aliases[field]) if value is None else value

    def use_turbomind(self, value):
        backend = self.legacy.value("VLLM_SM70_QUANT_BACKEND")
        return backend == "turbomind" or (backend == "auto" and bool(value))


@config
class Sm70NvFp4Config(Sm70LinearCompatibility):
    """Per-engine weight-only NVFP4 policy; None retains legacy auto selection.

    Resolve before loading layers. Native capability and local layout checks
    remain with the linear kernels. Explicit fields override deprecated envs.
    """

    enabled: bool | None = None
    """Retain the native weight-only NVFP4 loader admission."""
    gated_silu: bool | None = None
    """Retain the qualified dense gate/up epilogue."""
    down_scale_code: bool | None = None
    """Retain the experimental down-projection scale-code layout."""
    active: bool = Field(default=False, init=False)
    """A loaded provider uses this format; inactive options do not salt graphs."""
    sources: dict[str, str] = Field(default_factory=dict, init=False)
    """Initialization provenance for explanations, excluded from graph hashing."""
    native: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """Captured native selectors/tuning; unused formats do not affect graph keys."""
    qpn4: bool | None = None
    """Retain the shape/model-qualified QPN4 provider."""
    qpn4_lazy_dense_workspace: bool | None = None
    """Auto uses native temporary scratch for eager, automatically profiled KV.

    True forces temporary scratch; False forces the resident workspace.
    Both paths retain load-time workspace admission and QPN4 qualification.
    """
    dense_qpn2: bool = True
    """Allow native QPN2 with FP16 dense prefill on supported Turing workers."""
    qpn2: bool | None = None
    """Enable QPN2 small-M kernels; auto follows the qualified draft workload."""
    prefill: bool | None = None
    """Enable the existing bounded QPN2 prefill dispatcher."""
    shared_weight: bool | None = None
    """Share packed codes with TurboMind instead of retaining a second copy."""
    bundled_down_decode: bool = False
    """Use adjacent QPN2 codes/scales for compatible local down projections.

    Compact shared-weight routes use the common TurboMind packing and native
    projection schedule without an extra weight copy. Separately qualified
    native-layout routes can bundle their existing packing; other routes may
    retain an additional bundled copy.
    """
    shared_scales: bool | None = None
    """Allow compact scales when batch layouts and native ABI permit them."""
    prefill_min_m: int | None = None
    """User override for the retained prefill threshold, normally 1024 rows."""
    qualified: bool = Field(default=False, init=False)
    """Whether the draft/state contract has passed the retained quality gate."""
    resolved: bool = Field(default=False, init=False)
    """Prevent reparsing process environment when a config is reused."""

    loader_aliases: ClassVar[dict[str, str]] = SM70_LOADER_ALIASES["nvfp4"]
    input_aliases: ClassVar[tuple[str, ...]] = (*SM70_NVFP4_LINEAR_ALIASES.values(),)

    def resolve(
        self,
        *,
        qualified: bool,
        active: bool = True,
        enforce_eager: bool = False,
        kv_cache_memory_bytes: int | None = None,
    ) -> None:
        self.capture_inputs()

        self.active = self.active or active
        if self.resolved:
            return
        self.qualified = qualified
        workspace_field = "qpn4_lazy_dense_workspace"
        self.sources[workspace_field] = (
            "configuration"
            if self.qpn4_lazy_dense_workspace is not None
            else "auto:eager-profile"
            if enforce_eager and kv_cache_memory_bytes is None
            else "auto:resident"
        )
        if self.qpn4_lazy_dense_workspace is None:
            # Fixed KV budgets skip peak-memory deduction. Graph pools can
            # retain temporary scratch, so auto keeps their resident contract.
            self.qpn4_lazy_dense_workspace = (
                enforce_eager and kv_cache_memory_bytes is None
            )
        defaults = {
            "qpn2": qualified,
            "prefill": qualified,
            "shared_weight": True,
            "shared_scales": True,
            "prefill_min_m": 256,
        }
        for field, default in defaults.items():
            name = SM70_NVFP4_LINEAR_ALIASES[field]
            self.sources[field] = (
                "configuration"
                if getattr(self, field) is not None
                else name
                if self.legacy.is_set(name)
                else "default"
            )
            if self.legacy.is_set(name):
                logger.warning_once(
                    "%s is deprecated; use kernel_config.sm70_nvfp4.%s. "
                    "Explicit configuration takes precedence.",
                    name,
                    field,
                )
            if getattr(self, field) is None:
                setattr(
                    self,
                    field,
                    self.legacy.value(name) if self.legacy.is_set(name) else default,
                )
        self.resolved = True


@config
class Sm70AwqConfig(Sm70LinearCompatibility):
    """Per-engine AWQ policy; native support is checked by the linear kernel."""

    sources: dict[str, str] = Field(default_factory=dict, init=False)
    """Initialization provenance for explanations, excluded from graph hashing."""
    native: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """Captured native selectors/tuning; unused formats do not affect graph keys."""
    enabled: bool | None = None
    """Use TurboMind AWQ; auto preserves the legacy backend preference."""
    prefill_exact_dense: bool | None = None
    """Use bounded exact-dense prefill for quality-qualified projections."""
    moe_disable: bool | None = None
    """Retained AWQ MoE rollback; does not disable dense linear layers."""
    fused_silu: bool | None = None
    """Experimental fused gate/up epilogue; auto remains disabled."""
    resolved: bool = Field(default=False, init=False)
    """Whether the compatibility adapter has resolved this engine's policy."""

    loader_aliases: ClassVar[dict[str, str]] = SM70_LOADER_ALIASES["awq"]
    input_aliases: ClassVar[tuple[str, ...]] = (*SM70_AWQ_LINEAR_ALIASES.values(),)

    def resolve(self) -> None:
        self.capture_inputs()

        if self.resolved:
            return
        for field, name in SM70_AWQ_LINEAR_ALIASES.items():
            self.sources[field] = (
                "configuration"
                if getattr(self, field) is not None
                else name
                if self.legacy.is_set(name)
                else "default"
            )
            if self.legacy.is_set(name):
                logger.warning_once(
                    "%s is deprecated for dense linear layers; use "
                    "kernel_config.sm70_awq.%s. Explicit configuration wins.",
                    name,
                    field,
                )
            if getattr(self, field) is None:
                value = self.legacy.value(name)
                if field == "batch_prescaled":
                    value = value == "1"
                if field == "enabled":
                    value = self.use_turbomind(value)
                setattr(self, field, value)
        self.resolved = True


@config
class Sm70Fp8Config(Sm70LinearCompatibility):
    """Per-engine serialized block-FP8 variants; native tuning stays unchanged.

    None preserves the legacy default and override precedence. Resolution is
    idempotent and never writes process environment. Shared aliases still serve
    unmigrated online and compressed-tensors FP8 loaders.
    """

    sources: dict[str, str] = Field(default_factory=dict, init=False)
    """Initialization provenance for explanations, excluded from graph hashing."""
    native: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """Captured native selectors/tuning; unused formats do not affect graph keys."""
    enabled: bool | None = None
    """Use TurboMind; auto retains the shared legacy backend preference."""
    block_qpn8: bool = True
    """Use native weight-only block QPN8 when its kernel capabilities match."""
    block_qpn8_volta_turbomind_prefill: bool | None = None
    """Keep a second, TurboMind-packed copy of each block QPN8 weight on Volta
    for rows beyond M=8. False holds one packed layout and serves those rows
    through the dense FP16 prefill that Turing uses. Auto keeps the copy only
    when decode can exceed 8 rows (max_num_seqs * (speculative tokens + 1)):
    below that it serves just prefill, where the dense path keeps pace."""
    dequant_fallback: bool | None = None
    """Keep the legacy dense dequantization route available when requested."""
    moe_dequant_fallback: bool | None = None
    """Retain the existing additional MoE dequantization admission gate."""
    qpn8: bool | None = None
    """Use the retained projection-qualified QPN8 weight layout."""
    qpn8_pp2_tp4: bool | None = None
    """Use the measured serialized PP2/TP4 QPN8 pipeline variant."""
    qpn8_shared_gate: bool | None = None
    """Enable the measured non-fused shared-expert QPN8 variant."""
    prescaled_decode: bool | None = None
    """Use reversible UE8M0 scale shifts in the qualified M1 decode lane."""
    prescaled_shared_gate: bool | None = None
    """Allow the qualified shared-expert M1 prescaled variant."""
    legacy_prefill_fast_selector: bool = Field(default=True, init=False)
    """Resolved native selector, retained for existing layout admission."""
    prefill_prescaled: bool | None = None
    """Prepare the retained exact-8K pre-scaled projection variant."""
    prefill_exact_dense: bool | None = None
    """Use the bounded exact-dense prefill workspace."""
    prefill_visible_dense_mm: bool | None = None
    """Diagnostic visible dense MM for existing AsyncTP experiments."""
    legacy_grouped_bmm_decode: bool = Field(default=True, init=False)
    """Resolved native grouped decode selector used during weight preparation."""
    gated_silu: bool | None = None
    """Prepare the existing fused gate/up epilogue."""
    batch_prescaled: bool | None = None
    """Retain the channel-FP8 exact batch-scale preparation experiment."""
    explicit_enables: tuple[str, ...] = Field(default=(), init=False)
    """Retain the legacy error for an explicit route with missing native ops."""
    resolved: bool = Field(default=False, init=False)
    """Whether compatibility values have been frozen for this engine."""
    force_marlin: bool = Field(default=False, init=False)
    """Retained legacy backend rollback, resolved alongside enabled."""

    loader_aliases: ClassVar[dict[str, str]] = SM70_LOADER_ALIASES["fp8"]
    input_aliases: ClassVar[tuple[str, ...]] = (
        *SM70_FP8_LINEAR_ALIASES.values(),
        "VLLM_SM70_FP8_GROUPED_BMM_DECODE",
        "VLLM_SM70_FP8_PREFILL_FAST_SELECTOR",
    )

    def resolve(self) -> None:
        self.capture_inputs()

        if self.resolved:
            return
        aliases = SM70_FP8_LINEAR_ALIASES
        explicit = []
        generic_is_auto = self.qpn8 is None
        specific_is_auto = self.qpn8_pp2_tp4 is None
        generic_override = self.legacy.is_set(aliases["qpn8"])
        specific_override = self.legacy.is_set(aliases["qpn8_pp2_tp4"])
        for field, name in aliases.items():
            self.sources[field] = (
                "configuration"
                if getattr(self, field) is not None
                else name
                if self.legacy.is_set(name)
                else "default"
            )
            if self.legacy.is_set(name):
                logger.warning_once(
                    "%s is deprecated for serialized FP8 linear layers; use "
                    "kernel_config.sm70_fp8.%s. Explicit configuration wins.",
                    name,
                    field,
                )
            value = getattr(self, field)
            if value is None:
                value = self.legacy.value(name)
                if field == "batch_prescaled":
                    value = value == "1"
                if field == "enabled":
                    value = self.use_turbomind(value)
                setattr(self, field, value)
                if self.legacy.is_set(name) and value:
                    explicit.append(field)
            elif value:
                explicit.append(field)
        if specific_is_auto:
            # An explicit generic rollback wins over a specific legacy enable.
            if generic_override and not self.qpn8:
                self.qpn8_pp2_tp4 = False
                self.sources["qpn8_pp2_tp4"] = "qpn8 rollback: " + self.sources["qpn8"]
            elif (
                not specific_override
                and generic_override
                or not generic_is_auto
                and not specific_override
            ):
                self.qpn8_pp2_tp4 = self.qpn8
                self.sources["qpn8_pp2_tp4"] = (
                    "qpn8 inheritance: " + self.sources["qpn8"]
                )
        self.explicit_enables = tuple(explicit)
        self.force_marlin = self.legacy.value("VLLM_SM70_QUANT_BACKEND") == "marlin"
        self.legacy_grouped_bmm_decode = self.legacy.value(
            "VLLM_SM70_FP8_GROUPED_BMM_DECODE"
        )
        self.legacy_prefill_fast_selector = self.legacy.value(
            "VLLM_SM70_FP8_PREFILL_FAST_SELECTOR"
        )
        self.resolved = True


@config
class Sm70GgufConfig:
    """Operation-level policy for native GGUF storage on Volta."""

    active: bool = Field(default=False, init=False)
    """A loaded provider uses this format; inactive options do not salt graphs."""
    native: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """Captured native selectors/tuning; unused formats do not affect graph keys."""
    enabled: bool = True
    """Admit the packaged native extension when the operator supports the format."""

    expert_storage: Literal["canonical", "original"] = "canonical"
    """Keep canonical expert banks or use the packaged original-block fallback.

    Original storage avoids retaining both canonical and original expert banks.
    It trades the calibrated TurboMind expert schedules for the native fallback
    and covers TP boundaries with original blocks and zero activation padding.
    """

    expert_arena: bool = False
    """Allocate original expert banks together before transient dense weights.
    This avoids interleaving permanent expert banks with loading temporaries.
    """

    expert_trace_tokens: int = Field(default=0, ge=0)
    """Diagnostic: record decode routing in a per-layer ring of this many
    tokens (and prefill expert histograms) for sizing an expert cache. Off at 0."""

    expert_cache_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    """Keep only this fraction of each layer's routed experts in GPU slots and
    the rest in pinned host memory (requires ``expert_arena``). Decode misses
    are copied in by a native host thread while the step waits in-graph; LRU
    keeps the slots hot. Prefill assembles each layer's full bank. Off at 0."""

    expert_cache_host_storage: Literal["rank_local", "shared_original"] = "rank_local"
    """Host expert representation. ``shared_original`` uses one unsliced GGUF
    cold pool per local TP4 group, with a single native swap coordinator."""

    expert_cache_offload_fraction: float = Field(default=0.30, ge=0.0, lt=1.0)
    """Actual fraction of cold experts in ``shared_original`` mode. GPU spare
    slots are additional capacity and do not reduce this fraction. 0 (only with
    ``expert_cache_spare_slots=0``) keeps every expert resident: no cold pool,
    no swap coordinator and no decode resolve (PP2 stages)."""

    expert_cache_spare_slots: int = Field(default=8, ge=0, le=64)
    """Free GPU slots kept per layer so decode misses never wait on eviction.
    ``shared_original``: 0 exactly when ``expert_cache_offload_fraction`` is 0."""

    expert_cache_host_slack: float = Field(default=0.1, ge=0.0, le=1.0)
    """Extra host slots per layer, as a fraction of experts, that keep copies
    of resident experts so evicting them needs no device-to-host copy."""

    expert_cache_profile: str | None = None
    """Optional ``[layers, experts]`` routing-count tensor (torch.save) that
    picks the initially resident experts; otherwise the lowest expert ids."""

    expert_cache_prefill: Literal["turbomind", "mmq"] = "turbomind"
    """Prefill with an expert cache: ``turbomind`` transcodes each layer's
    experts (GPU slots and host arena) into canonical banks on side streams,
    one layer ahead, and runs TurboMind grouped GEMMs with fused gate/up SiLU;
    ``mmq`` assembles the original bank and runs the upstream MMQ kernels."""

    expert_cache_prefill_tokens: int = Field(default=4096, ge=256)
    """Tokens per TurboMind MoE sub-batch within a prefill chunk. The layer's
    banks are transcoded once per chunk; sub-batches bound the routed
    activations (about 50 KiB per token at top-10)."""
    expert_load_prefetch_banks: int = Field(default=4, ge=1, le=4)
    """Banks queued in pinned host memory during original expert loading.
    One reduces startup transient reservation; runtime expert placement,
    weights and computation remain unchanged."""

    expert_cache_prefill_prepare: Literal["all", "predict", "predict_resident"] = "all"
    """TurboMind preparation: ``predict`` prefetches a previous pass's active
    experts and completes all current-route misses from mapped host memory.
    Eager SM70 batches of4096--8192 rows and at most512 experts qualify;
    capture and other inputs retain complete-bank preparation. Expert bytes
    and arithmetic are unchanged. ``predict_resident`` additionally admits
    completed routing hints into the existing LRU slots through DMA, retaining
    the configured GPU/host budget. Default ``all`` retains full DMA."""

    dense_storage: Literal["canonical", "original"] = "canonical"
    """Keep calibrated canonical projections or dispatch original packed rows."""

    embedding_storage: Literal["dense", "original"] = "dense"
    """Keep a dense token embedding or decode its original GGUF rows on lookup."""
    dequant_workspace_bytes: int = Field(default=32 * 1024**2, ge=1024**2)
    """Bound dequantized matrix chunks for the original dense storage policy."""

    projection_planes: bool = True
    """Use measured M8 shared-activation projection planes with canonical fallback."""

    projection_plane_scope: Literal["all", "gated_pair", "iq3_xxs"] = "all"
    """Select all planes, gated pairs, or XXS-containing layers for comparisons."""

    qkv_three_format_planes: bool = True
    """Admit measured M8 QKV planes mixing Q4_K, IQ4_XS and IQ3 formats."""

    iq2_signed_nibbles: bool = True
    """Expand IQ2 grids losslessly for qualified M8 gate/up and down shapes."""

    small_m_dp4a: bool = True
    """Use Q8_1 activations and FP32 integer dots for calibrated small GGUF batches."""

    lut4_expert_dp4a: bool = True
    """Admit canonical IQ4 gate/up integer dots at calibrated expert shapes."""

    small_m_hmma: bool = True
    """Use one coalesced integer bank and fused FP16 MMA projections at M1..8."""

    q8_expert_intermediate: bool = True
    """Encode routed intermediates once in qualified integer expert gate/up."""

    device_transcode: bool = True
    """Transcode IQ2_S/IQ3/IQ4/Q2_0 expert banks on the GPU while loading.

    Byte-identical to the host codecs; only startup time changes."""

    grouped_mma_gate_up: bool = False
    """Run routed IQ3 gate/up at M1..8 as expert-grouped FP16 MMA on repacked planes."""

    grouped_mma_release_raw: bool = True
    """Free the original-block IQ3 gate/up banks once the MMA planes replace them."""

    prefill_min_m: int = 8
    """Use dequantization plus tensor-core FP16 GEMM from this token count."""

    @field_validator("prefill_min_m")
    @classmethod
    def _positive_prefill_size(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("GGUF prefill_min_m must be positive")
        return value

    @model_validator(mode="after")
    def validate_shared_expert_storage(self) -> "Sm70GgufConfig":
        self.check_shared_expert_storage()
        return self

    def check_shared_expert_storage(self) -> None:
        if self.expert_cache_host_storage == "shared_original":
            if self.expert_storage != "original" or not self.expert_arena:
                raise ValueError("shared_original requires original experts and arena")
            if self.expert_cache_fraction or self.expert_cache_host_slack:
                raise ValueError(
                    "shared_original requires expert_cache_fraction=0 and "
                    "expert_cache_host_slack=0; use expert_cache_offload_fraction"
                )
            if self.expert_cache_profile is not None:
                raise ValueError("shared_original currently uses deterministic hot ids")
            if (self.expert_cache_offload_fraction == 0) != (
                self.expert_cache_spare_slots == 0
            ):
                raise ValueError(
                    "A cold set of zero is expert_cache_offload_fraction=0 with "
                    "expert_cache_spare_slots=0; any other offload needs spares"
                )
            if (
                self.expert_cache_prefill != "turbomind"
                or self.expert_cache_prefill_prepare != "all"
            ):
                raise ValueError("shared_original requires complete TurboMind prefill")
        elif 0 < self.expert_cache_fraction < 1 and not self.expert_cache_spare_slots:
            raise ValueError("The rank-local expert cache requires spare slots")


@config
class Sm70RingConfig:
    """Small FP16 collectives on a verified four-GPU NVLink ring."""

    enabled: bool = True
    """Admit the ring operator when topology and peer atomics are supported."""

    max_bytes: int = Field(default=25600, gt=0, le=102400)
    """Largest calibrated input payload; larger messages retain NCCL."""


@config
class TopologyAllReduceConfig:
    """Experimental measured single-node CUDA IPC all-reduce selection."""

    enabled: bool = False
    """Qualify and select routes before first model compilation and capture."""

    precision: Literal["fp16", "fp32"] = "fp16"
    """Use FP16 sums/transfers by default; opt into FP32 sums and partial
    transfers for accuracy at higher latency. Input and output stay FP16."""

    cache_dir: str | None = None
    """Selection cache directory; None uses PyTorch's default extension root."""


@config
class HostReduceConfig:
    """Two-rank FP16 all-reduce through pinned host memory for GPU pairs without
    peer access; exact, the same bits as NCCL's two-rank sum."""

    enabled: bool = True
    """Admit the operator for two-rank groups whose GPUs NCCL cannot connect
    peer to peer."""

    max_bytes: int = Field(default=262144, gt=0, le=4194304, multiple_of=16)
    """Largest payload; larger all-reduces stay on NCCL."""


@config
class AdaptiveVerifyConfig:
    """Per-round verification length of the async scheduler for DFlash drafters.

    The drafter keeps its full block (num_speculative_tokens = k_max); the
    scheduler picks how many of those drafts the target verifies each round.
    MTP keeps its own bands (speculative sampling policy adaptive_mtp)."""

    enabled: bool = False
    """Let the scheduler choose the verification length per round."""

    min_tokens: int = Field(default=1, ge=1)
    """Shortest verification length n (draft tokens per round); the longest is
    num_speculative_tokens, the drafter's block."""

    initial_tokens: int | None = Field(default=None, ge=1)
    """Length of a request's first decode round, before any feedback; None
    means num_speculative_tokens."""

    forced_tokens: int | None = Field(default=None, ge=1)
    """Calibration: verify exactly this many draft tokens every round."""

    ema_alpha: float = Field(default=0.28, gt=0, le=1)
    """Weight of the newest round in the per-position acceptance estimate."""

    prior_conditional_acceptance: float = Field(default=0.7, gt=0, lt=1)
    """Conditional acceptance assumed for a draft position before it has been
    observed."""

    prior_weight: float = Field(default=2.0, gt=0)
    """Observations the prior counts for; it decays with the EMA."""

    verify_cost_ratio: float | None = Field(default=None, gt=0)
    """Round cost per verified draft token relative to the fixed round cost
    (rho = c / t0 of the target verify round), measured for the model and the
    GPUs; required by the throughput rule, which has no generic value."""

    switch_margin: float = Field(default=0.02, ge=0)
    """Relative throughput gain a new length needs before it replaces the
    current one."""


AdaptiveVerifyRule = Literal["mtp_bands", "throughput", "forced"]


@dataclass(frozen=True)
class AdaptiveVerifyPlan:
    """Resolved, validated verification-length policy of one engine."""

    rule: AdaptiveVerifyRule
    min_tokens: int
    max_tokens: int
    initial_tokens: int
    settings: AdaptiveVerifyConfig


@config
class KernelConfig:
    """Configuration for kernel selection and warmup behavior."""

    topology_all_reduce: TopologyAllReduceConfig = Field(
        default_factory=TopologyAllReduceConfig
    )
    """Opt-in topology-aware peer reduction with startup measured selection."""

    layer_execution: LayerExecutionPolicy = Field(default_factory=LayerExecutionPolicy)
    """Per-engine execution decisions and initialization provenance."""

    gdn: GdnConfig = Field(default_factory=GdnConfig)
    """Initialized GDN computation policy; inactive models ignore it in hashes."""

    sm70_runtime: Sm70RuntimeConfig = Field(default_factory=Sm70RuntimeConfig)
    """Per-engine auxiliary warmup policy, outside compiled computation."""

    adaptive_verify: AdaptiveVerifyConfig = Field(default_factory=AdaptiveVerifyConfig)
    """Scheduler-side verification length of DFlash drafters, outside compiled
    computation."""

    sm70_mxfp4: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """Native MXFP4 linear policy, captured only when its weights are prepared."""
    sm70_moe: Sm70MoEConfig = Field(default_factory=Sm70MoEConfig)
    """Per-engine MoE stage policy; legacy switches resolve at construction."""

    ir_op_priority: IrOpPriorityConfig = Field(default_factory=IrOpPriorityConfig)
    """
    vLLM IR op priority for dispatching/lowering during the forward pass.
    Platform defaults appended automatically during VllmConfig.__post_init__.
    """

    enable_flashinfer_autotune: bool = None  # type: ignore[assignment]
    """If True, run FlashInfer autotuning during kernel warmup."""

    moe_backend: MoEBackend = "auto"
    """Backend for MoE expert computation kernels. Available options:

    - "auto": Automatically select the best backend based on model and hardware
    - "triton": Use Triton-based fused MoE kernels
    - "deep_gemm": Use DeepGEMM kernels (FP8 block-quantized only)
    - "deep_gemm_mega_moe": Use DeepGEMM mega MoE kernels
    - "cutlass": Use vLLM CUTLASS kernels
    - "flashinfer_trtllm": Use FlashInfer with TRTLLM-GEN kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_cutedsl": Use FlashInfer with CuteDSL kernels (FP4 only)
    - "flashinfer_b12x": Use FlashInfer CuteDSL fused MoE for SM12x
      (RTX Pro 6000 / DGX Spark)
    - "marlin": Use Marlin kernels (weight-only quantization)
    - "sm70_skinny": Use the skinny QPN kernels for NVFP4 and MXFP4 on SM70/SM75
      (weight-only quantization)
    - "humming": Use Humming Mixed Precision kernels
    - "triton_unfused": Use Triton unfused MoE kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "emulation": use BF16/FP16 GEMM, dequantizing weights and
                   running QDQ on activations.
    """

    linear_backend: LinearBackend = "auto"
    """Backend for quantized linear layer GEMM kernels. Available options:

    - "auto": Automatically select the best backend based on model and hardware
    - "turbomind": SM70 compressed-tensors NVFP4 weight-only kernels
    - "cutlass": Use CUTLASS-based kernels
    - "flashinfer_cutlass": Use FlashInfer with CUTLASS kernels
    - "flashinfer_trtllm": Use FlashInfer with TensorRT-LLM kernels
    - "flashinfer_cudnn": Use FlashInfer with cuDNN kernels
    - "marlin": Use Marlin kernels
    - "triton": Use Triton-based kernels
    - "deep_gemm": Use DeepGEMM kernels
    - "torch": Use PyTorch native scaled_mm kernels
    - "aiter": Use AMD AITer kernels (ROCm only)
    - "machete": Use Machete kernels (mixed-precision)
    - "fbgemm": Use FBGEMM kernels
    - "conch": Use Conch mixed-precision kernels
    - "exllama": Use Exllama mixed-precision kernels
    - "emulation": Use slow dequant-to-BF16 emulation (for testing only)"""

    sm70_packed_topk_gather: bool = True
    """Gather SM70 TP2/TP4 compact candidates in one lossless message."""

    sm70_decode_strategy: Literal["shared", "legacy"] = "shared"
    """Use shared FP16/E4M3 XQA partition planning when the native ABI declares
    support. E4M3 retains FP32 partials; older artifacts retain legacy adaptive
    planning with an explicit fallback. Legacy selects the retained policy."""

    sm70_fp16_grouped_short_splits: bool = True
    """Use K32 splits for FP16 q8/B1 grouped verification at 129..2048 tokens."""

    sm70_rmsnorm_gated_exact: bool | None = None
    """Native gated norm; auto follows the Flash-Next model quality boundary."""

    sm70_rmsnorm_gated_aliases: ClassVar[dict[str, str]] = {
        "sm70_rmsnorm_gated_exact": "VLLM_SM70_RMSNORM_GATED_EXACT",
    }

    def resolve_sm70_rmsnorm_gated(self, *, qualified: bool) -> None:
        if self.sm70_rmsnorm_gated_exact is not None:
            return
        import os

        from vllm import envs

        name = self.sm70_rmsnorm_gated_aliases["sm70_rmsnorm_gated_exact"]
        self.sm70_rmsnorm_gated_exact = (
            bool(envs.environment_variables[name]())
            if name in os.environ
            else qualified
        )

    sm70_nvfp4: Sm70NvFp4Config = Field(default_factory=Sm70NvFp4Config)
    """SM70 compressed-tensors NVFP4 policy, resolved per engine."""

    sm70_awq: Sm70AwqConfig = Field(default_factory=Sm70AwqConfig)
    """SM70 dense AWQ policy, resolved per engine."""

    sm70_fp8: Sm70Fp8Config = Field(default_factory=Sm70Fp8Config)
    """SM70 serialized block-FP8 variant policy, resolved per engine."""

    sm70_gguf: Sm70GgufConfig = Field(default_factory=Sm70GgufConfig)
    """Native GGUF admission and Volta tensor-core prefill policy."""

    sm70_ring: Sm70RingConfig = Field(default_factory=Sm70RingConfig)
    """SM70 ring collective policy, resolved from actual peer capabilities."""

    hc_ll_optimized_loads: bool = True
    """Prefetch HC down weights and pad the up shared-memory rows on SM70."""

    hc_ll_shard: bool = True
    """Use qualified TP4 sharded HC for M1..20 with direct NVLink forwarding."""
    hc_weight_storage: Literal["replicated", "sharded"] | None = None
    """Keep only losslessly packed TP4 HC shards; large M uses gathered GEMM."""
    hc_weight_storage_auto: bool = Field(default=False, init=False)
    """Whether sharded HC storage was selected automatically."""
    sm70_router_weight_storage: Literal["dual", "row_major"] = "dual"
    """Read the FP16 checkpoint router directly or retain its packed duplicate."""

    host_reduce: HostReduceConfig = Field(default_factory=HostReduceConfig)
    """Two-rank host-memory all-reduce policy, resolved from peer access."""

    collective_kernel_selections: dict[str, Any] = Field(
        default_factory=dict, init=False
    )
    """Observed per-group collective capabilities and rejection reasons."""

    sm70_sparse: Sm70SparseConfig = Field(default_factory=Sm70SparseConfig)
    """SM70 sparse attention policy; admission uses actual tensor capabilities."""

    sm70_skinny_moe: bool = True
    """Admit compatible NVFP4/MXFP4 skinny MoE kernels on SM70/SM75."""

    sm70_skinny_moe_applicable: bool = Field(default=False, init=False)
    """Whether a loaded MoE family consults the skinny kernel policy."""

    moe_kernel_selections: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed MoE capability decisions, excluded from compilation hashing."""

    fused_fp16_aux_gemv: bool = True
    """Fuse compatible auxiliary projections already using exact FP16 GEMV."""

    fused_fp16_aux_gemv_applicable: bool = Field(default=False, init=False)
    """Whether loaded auxiliary projections admit the exact GEMV fusion."""

    linear_kernel_selections: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed selector decisions for loaded local layouts; diagnostic only."""

    sm70_fused_side_projections: bool = False
    """Compute the GDN a/b and QSA indexer q/k FP16 projections inside the
    small-M GGUF input projection launch (packed dense_mv planes)."""

    sm70_qsa_prep: bool | None = None
    """Fuse QSA q/k GemmaRMSNorm, partial NeoX RoPE and the FP16 K/V cache
    write into one SM70 launch for decode batches."""

    sm70_draft_hot_vocab: int = 0
    """Greedy MTP drafts choose among this many lowest token ids (BPE merge
    order) spread evenly across TP ranks; 0 keeps the full vocabulary. Only
    the draft proposal changes; verification still uses the full head."""

    sm70_draft_hot_vocab_ids: str = ""
    """Optional file of token ids ranked most frequent first (.npy or one id
    per line). With ``sm70_draft_hot_vocab`` > 0, the draft keeps the first
    that many ranked ids, each rank reading its own vocabulary shard."""

    sm70_mtp_draft_qpn8: bool = True
    """Requantize the Qwen3.5/3.8 native MTP drafter's decoder projections to
    channel-QPN8 on SM70. Only draft proposals change; verification uses the
    target's own weights. Measured on the 27B: 15.7 -> 15.1 ms per MTP4 round
    with unchanged acceptance."""

    sm70_draft_single_graph: bool | None = None
    """Capture all MTP draft decode steps, including their slot mappings and
    attention metadata, as one CUDA graph instead of one replay per step."""
    sm70_mtp_lossless_storage: bool = False
    """Store BF16-origin FP16 MTP expert values in exact 13-bit planes on SM70
    TP4. Preserve subnormals, signed zero and FP32 accumulation; reject weights
    outside the lossless representation instead of requantizing."""

    sm70_mtp_q8_0_experts: bool | None = None
    """Store MTP draft experts as GGUF Q8_0 (about half of FP16). Drafts only
    propose tokens, so this can change acceptance but never verified output."""

    sm70_top1x: bool | None = None
    """Exchange TP-local greedy (value, id) pairs in two direct-NVLink hops
    instead of an all-gather."""

    sm70_mtp_refined_head: bool | None = None
    """Use full-vocabulary NVFP4 draft proposals with original-weight reranking
    on SM70 Qwen3.5/3.8 MTP. Each rank retains local candidates and about
    0.18 GB of proposal weights on TP4. Materializing a quantized head adds
    about 0.64 GB, while a dense FP16 head shares its existing storage.
    Candidate screening can change draft acceptance."""

    sm70_mtp_bounded_target_head: bool | None = None
    """Use bounded FP8 vocabulary search for the dense FP16 target head on
    SM70 Qwen3.5/3.8 MTP with up to eight rows. Score candidates with
    original FP16 weights and execute a full-vocabulary device fallback for
    inconclusive bounds. Additional search storage is about 0.32 GB per rank."""

    sm70_greedy_verify: bool | None = None
    """Verify greedy MTP drafts from TP-local target argmax pairs instead of
    gathering full-vocabulary logits for the rejection sampler. By default,
    enable this for the SM70 Qwen3.5/3.8 native MTP contract. Requests needing
    penalties, logprobs, grammar masks or random sampling retain the dense path.
    Explicit false keeps dense verification."""

    sm70_sparse_target_sampling: bool | None = None
    """Verify argmax drafts of top-k sampled requests from TP-local target
    candidates (merged global top-k) instead of full-vocabulary logits and the
    dense sampler. By default, enable this for the SM70 Qwen3.5/3.8 native MTP
    contract. Exact: requests with an ambiguous top-k/top-p cutoff fall back to
    the full-vocabulary sampler."""

    sm70_sparse_target_reference_check: bool | None = None
    """With sparse target sampling, copy the candidates to the host each round
    and send requests with an ambiguous cutoff (score ties at top-k, a top-p
    boundary within rounding) to the full-vocabulary sampler, for bit-exact
    agreement with it. Off: no host synchronization; those rare boundary cases
    are decided on the compact candidates (ties within the 64-candidate probe
    are kept in vocabulary order), still a valid top-k/top-p sample."""

    sm70_gdn_verify: bool = False
    """Run single-request MTP GDN verification with the SM70 sequential CUDA
    recurrence instead of the Triton fused kernel."""
    sm70_gdn_spec_replay: bool | None = None
    """Commit speculative GDN states by replay (MTP on SM70).

    The native verifier reads each request's committed recurrent state,
    replays the previous round's accepted tokens and stores no per-position
    states, so requests hold no speculative state blocks. Requires
    sm70_gdn_verify and mamba_cache_mode='align'. Results are identical to
    per-position state storage."""

    @property
    def gdn_spec_replay(self) -> bool:
        """Platform-neutral view of ``sm70_gdn_spec_replay`` for generic GDN
        and Mamba layers."""
        return bool(self.sm70_gdn_spec_replay)

    sm70_round_cost_diagnostics: bool = False
    """Record bounded decode routing histories for a byte/instruction cost
    ledger. Extra diagnostic kernels invalidate latency measurements."""

    sm70_hcx: bool | None = None
    """Leave block outputs as TP partials and run all-reduce, HC combine/norm,
    HC down and HC up as one SM70 kernel for verification batches up to 8."""

    sm70_hcx_local_schedule: bool | None = None
    """Experimentally delay HC up-weight prefetch and distribute gate-mix for
    full-mesh TP4 HCX, including fused Q4_K/Q6_K output projection when its
    input normalization is already complete. Keeps the reference arithmetic
    order. Opt in before graph capture; full-model quality
    qualification remains pending."""

    sm70_hcx_output_projection: bool = True
    """Fuse eligible output projections into HCX when HCX is enabled. Disable
    to compare the separate projection and HC boundary with identical weights."""

    sm70_hcx_diagnostics: bool = False
    """Record M5 HCX inputs and outputs in owned graph buffers for numerical
    diagnosis. Requires separate output projections; timings are diagnostic."""

    qsa_dense_short_context: bool = False
    """Attend densely, without index selection, in context-bucketed decode graphs
    whose bucket does not exceed the indexer budget (where QSA selects every
    visible token)."""

    sm70_turbomind_workspace_bytes: int = Field(
        default=32 * 1024**2, ge=1024**2, le=32 * 1024**2, multiple_of=256
    )
    """Per-stream FP32 split-K scratch bound in the engine-owned TurboMind
    runtime. Candidate selection respects the available scratch capacity.
    """

    qsa_auto_e4m3: bool = True
    """Default eligible calibrated QSA caches to E4M3 without speculation."""
    qsa_auto_e4m3_active: bool = Field(default=False, init=False)
    """Whether automatic calibrated QSA storage was selected."""
    qsa_auto_e4m3_reason: str | None = Field(default=None, init=False)
    """Startup reason when calibrated automatic storage cannot be selected."""

    sm70_qsa_device_history: bool = True
    """Read target device E4M3/FP16 QSA history directly with FP32 PV at
    M1..20, H6, D256. Speculative draft attention retains its existing path."""
    sm70_qsa_shared_key: bool = True
    """Share FP16 indexer keys across M2..8 queries of one request on SM70."""
    qsa_host_kv: bool = False
    """Keep QSA attention history in pinned host storage on SM70."""
    qsa_host_kv_dtype: Literal["int8_per_token_head", "int8", "fp8_e4m3", "float16"] = (
        "int8_per_token_head"
    )
    """Authoritative target history format; FP16 isolates placement error."""
    qsa_host_kv_draft_dtype: Literal[
        "int8_per_token_head", "int8", "fp8_e4m3", "float16"
    ] = "float16"
    """Preserve speculative cache precision independently of target storage."""
    qsa_host_kv_device_reference: bool = False
    """Keep identical encoded history on device for controlled placement A/B."""
    sm70_qsa_host_native: bool = True
    """With host-authoritative QSA history, run the native SM70 attention:
    selected pages resolve into the device hot cache, hot tokens are read on
    device and the remainder directly from mapped host history."""
    qsa_host_kv_hot_tokens: int = Field(default=8192, gt=0, multiple_of=16)
    """Per-layer device hot-page capacity; collisions use exact host gathers."""
    qsa_host_kv_hot_dtype: Literal[
        "auto", "float16", "fp8_e4m3", "int8_per_token_head", "int8"
    ] = "auto"
    """Target hot storage; 'auto' follows qsa_host_kv_dtype so encoded 8-bit
    history keeps matching 8-bit hot pages and 3 CTAs/SM native occupancy."""
    qsa_host_kv_draft_hot_tokens: int | None = Field(default=None, gt=0, multiple_of=16)
    """Optional independent draft hot capacity; None preserves target capacity."""
    qsa_host_kv_staging_rows: int = Field(default=32, gt=0, le=32)
    """Shared host-miss staging capacity; larger batches use bounded row chunks."""
    qsa_host_kv_share_replicas: bool = True
    """TP ranks holding the same replicated KV head share one host history pool
    (shared memory) instead of keeping identical copies."""
    qsa_host_kv_prefill_stage_tokens: int = Field(default=0, ge=0)
    """Prefill with host KV: copy each request's whole history for a layer to
    one shared device buffer (DMA, once per layer and chunk) and read it there,
    instead of resolving every query row's selection through the hot cache and
    mapped host memory (re-reading the same history per row over PCIe).
    Byte budget in E4M3-equivalent K/V tokens (0.5 KiB each at D256), shared
    by all layers and rounded down to complete pages. FP16 draft history fits
    half as many tokens in the same buffer; scales use additional storage.
    Histories exceeding that capacity keep the hot-cache path. 0 disables it."""
    qsa_host_kv_prefill_stage_slots: int = Field(default=2, ge=1, le=2)
    """Shared prefix staging buffers. One slot reuses the current layer's
    buffer after its attention completion event; prefetch still overlaps the
    following non-QSA computation. Two preserves the alternating layout."""
    qsa_host_kv_trim_warmup_cache: bool | None = None
    """Return unused allocator pages once after host-QSA kernel/graph warmup.
    Active tensors and captured private pools remain owned; inference does
    not trim pages. This initialization resource policy does not change
    compiled model computation."""
    qsa_host_kv_allocator_headroom_mib: int = Field(default=0, ge=0, le=4096)
    """Device bytes kept outside the Torch allocator after host-QSA warmup.
    MiB units; zero retains the existing allocator policy. This reservation
    limit preserves active tensors and graph pools and may reject workloads
    whose retained allocations cannot fit. It does not change computation."""
    qsa_host_indexer_history: bool = False
    """Keep the FP16 compressed indexer history and its co-owned compressor
    state in mapped host storage when QSA host KV is active. Exact score
    readers retain their arithmetic; host traffic is measured separately."""
    qsa_host_kv_state_blocks: int = Field(default=0, ge=0)
    """Bound the recurrent-state ID range with authoritative host KV.

    Zero retains the shared capacity. A nonzero pool retains active states and
    bounded prefix checkpoints while history IDs use a separate range. Blocks
    above the active minimum hold prefix checkpoints (4 blocks per checkpoint
    on Flash-Next); size with extra headroom (e.g. +8 blocks) when prefix
    caching is enabled.
    """
    qsa_host_kv_history_blocks: int = Field(default=0, ge=0)
    """Target history-block capacity when qsa_host_kv_state_blocks is nonzero.

    Zero retains the single-window default. A positive value expands the
    decoupled history pool up to this block count (capped by available GPU
    memory), multiplying total KV token capacity without inflating device
    recurrent-state storage.
    """
    qsa_host_kv_active: bool = Field(default=False, init=False)
    """Whether the host QSA cache geometry has been admitted."""
    qsa_host_kv_reason: str | None = Field(default=None, init=False)
    """Reason the requested host QSA storage is unavailable."""

    ple_disk_cascade: bool = True
    """Allow resident FP8 PLE tiers to spill to mapped checkpoint storage."""
    ple_disk_release_pages: bool = False
    """Release file-backed PLE mappings after gathers to reduce resident RAM."""
    ple_disk_row_gather: bool = True
    """Admit byte-preserving native CPU gathers for retained mapped PLE rows."""
    ple_disk_only: bool = False
    """Keep PLE tables on disk with only a sentinel row in each rank's staging."""
    ple_disk_row_readers: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed CPU row-reader admission and startup byte/performance checks."""
    ple_disk_cascade_active: bool = Field(default=False, init=False)
    """Resolved FP8 storage, dtype and pipeline capability admission."""
    ple_disk_cascade_reason: str | None = Field(default=None, init=False)
    """Startup reason when the disk cascade cannot serve this configuration."""

    ple_fast_lane: bool = True
    """Serve eligible CPU PLE requests from a native owner thread."""
    ple_draft_prefetch: bool = True
    """Read PLE table pages of drafted tokens into page cache while drafting."""
    ple_prefill_early_request: bool | None = None
    """Send prompt-only PLE batches from host token copies at scheduling time and
    release mapped results right after their consumer copy, so the CPU worker
    gathers the next prefill chunk while the GPU still runs the current one."""
    ple_row_cache_mib: int = Field(default=1536, ge=0)
    """Packed-row cache (MiB) for CPU-owned GGUF PLE: the native fast lane's
    cache when it serves requests, otherwise the mapped row reader's."""
    ple_disk_prefetch_window_kib: int = Field(default=4096, ge=0)
    """Page-cache read-ahead (KiB) the mapped row reader keeps ahead of its
    copy, which walks the rows in address order; 0 copies without read-ahead.
    Advising a whole long request up front let reclaim drop the pages under
    memory pressure before the copy reached them."""

    ple_pinned_decode: bool = True
    """Admit calibrated packed PLE decode rows from rank-local pinned storage."""
    ple_pinned_decode_active: bool = Field(default=False, init=False)
    """Whether every TP rank admitted the complete pinned decode table."""
    ple_pinned_decoders: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed pinned row decoder admission, capacity and fallback reasons."""

    ple_packed_gguf_results: bool = True
    """Transfer eligible CPU-owned GGUF PLE rows without CPU dequantization."""
    ple_packed_result_decoders: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed packed result geometry and decoder fallback reasons."""

    ple_result_transport: Literal["auto", "cuda", "mapped"] = "auto"
    """Select CPU PLE result transport by local operator/resource capability."""
    ple_result_transports: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed per-layer result transport and small pinned-buffer sizes."""

    ple_input_prepare: bool = True
    """Fuse qualified SM70 PLE context gathering and query-boundary staging."""
    ple_input_preparations: dict[str, Any] = Field(
        default_factory=dict, init=False, repr=False
    )
    """Observed PLE input operator selection and fallback reasons."""

    @field_validator("moe_backend", mode="before")
    @classmethod
    def _normalize_moe_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    @field_validator("linear_backend", mode="before")
    @classmethod
    def _normalize_linear_backend(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.lower().replace("-", "_")
        return value

    def prefer_speculative_runner(self, cfg) -> bool:
        from vllm.model_executor.models.runtime_defaults import prefer_native_mtp_runner

        return prefer_native_mtp_runner(cfg)

    def _prefer_qwen4_sm70(self, cfg) -> bool:
        import torch

        from vllm.platforms import current_platform

        model = getattr(cfg, "model_config", None)
        text = getattr(model, "hf_text_config", None)
        architectures = set(getattr(model, "architectures", ()) or ())
        if not (
            architectures
            & {
                "Qwen4ExpForConditionalGeneration",
                "Qwen4ExpForCausalLM",
                "Qwen4MoeForConditionalGeneration",
                "Qwen4MoeForCausalLM",
            }
            and getattr(model, "dtype", None) == torch.float16
            and not getattr(model, "enforce_eager", False)
            and getattr(text, "hidden_size", None) in (2048, 2560)
            and getattr(text, "hc_count", None) == 4
        ):
            return False
        try:
            cap = current_platform.get_device_capability()
        except Exception:
            return False
        return cap is not None and (cap.major, cap.minor) == (7, 0)

    def resolve_speculative_defaults(self, cfg) -> None:
        import torch

        prefer = self.prefer_speculative_runner(cfg)
        qwen4_sm70 = self._prefer_qwen4_sm70(cfg)
        if self.ple_prefill_early_request is None:
            self.ple_prefill_early_request = qwen4_sm70
        if self.sm70_qsa_prep is None:
            self.sm70_qsa_prep = qwen4_sm70
        if self.sm70_hcx is None:
            model = getattr(cfg, "model_config", None)
            text = getattr(model, "hf_text_config", None)
            self.sm70_hcx = bool(
                qwen4_sm70
                and (
                    getattr(text, "hc_count", None),
                    getattr(text, "hidden_size", None),
                    getattr(text, "hc_lowrank", None),
                )
                in ((4, 2560, 320), (4, 2048, 256))
                and not self.sm70_hcx_diagnostics
                and getattr(cfg, "lora_config", None) is None
            )
        if self.sm70_hcx_local_schedule is None:
            self.sm70_hcx_local_schedule = bool(self.sm70_hcx)
        if self.hc_weight_storage is None:
            model = getattr(cfg, "model_config", None)
            text = getattr(model, "hf_text_config", None)
            parallel = getattr(cfg, "parallel_config", None)
            tp_size = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
            if (
                qwen4_sm70
                and self.hc_ll_shard
                and tp_size == 4
                and getattr(cfg, "lora_config", None) is None
                and (
                    getattr(text, "hc_count", None),
                    getattr(text, "hidden_size", None),
                    getattr(text, "hc_lowrank", None),
                )
                in ((4, 2560, 320), (4, 2048, 256))
            ):
                self.hc_weight_storage = "sharded"
                self.hc_weight_storage_auto = True
            else:
                self.hc_weight_storage = "replicated"
        spec = getattr(cfg, "speculative_config", None)
        spec_method = getattr(spec, "method", None)
        dflash2_sm70 = False
        if spec_method in ("dflash", "dflash2"):
            from vllm.platforms import current_platform

            try:
                cap = current_platform.get_device_capability()
            except Exception:
                cap = None
            dflash2_sm70 = cap is not None and (cap.major, cap.minor) == (7, 0)
        if self.sm70_top1x is None:
            self.sm70_top1x = qwen4_sm70
        if self.sm70_greedy_verify is None:
            self.sm70_greedy_verify = bool(prefer or dflash2_sm70)
        if self.sm70_sparse_target_sampling is None:
            self.sm70_sparse_target_sampling = prefer
        if self.sm70_sparse_target_reference_check is None:
            self.sm70_sparse_target_reference_check = True
        if self.sm70_draft_single_graph is None:
            self.sm70_draft_single_graph = prefer
        if self.sm70_mtp_refined_head is None:
            self.sm70_mtp_refined_head = prefer
        if self.sm70_mtp_bounded_target_head is None:
            self.sm70_mtp_bounded_target_head = bool(prefer or dflash2_sm70)
        if self.sm70_mtp_q8_0_experts is None:
            spec = getattr(cfg, "speculative_config", None)
            draft = getattr(spec, "draft_model_config", None)
            draft_text = getattr(draft, "hf_text_config", None)
            parallel = getattr(cfg, "parallel_config", None)
            tp_size = max(int(getattr(parallel, "tensor_parallel_size", 1) or 1), 1)
            hidden_size = int(getattr(draft_text, "hidden_size", 0) or 0)
            moe_inter = int(getattr(draft_text, "moe_intermediate_size", 0) or 0)
            self.sm70_mtp_q8_0_experts = bool(
                prefer
                and qwen4_sm70
                and draft is not None
                and getattr(draft, "dtype", None) == torch.float16
                and getattr(spec, "mtp_expert_quantization", None) is None
                and not self.sm70_mtp_lossless_storage
                and not getattr(parallel, "enable_expert_parallel", False)
                and int(getattr(parallel, "data_parallel_size", 1) or 1) == 1
                and hidden_size > 0
                and hidden_size % 32 == 0
                and moe_inter > 0
                and (moe_inter // tp_size) % 32 == 0
            )
        if self.sm70_gdn_spec_replay is None:
            from vllm.model_executor.models.config import (
                sm70_dflash2_verifier_qualified,
                sm70_mtp_verifier_qualified,
            )

            cache = getattr(cfg, "cache_config", None)
            spec = getattr(cfg, "speculative_config", None)
            self.sm70_gdn_spec_replay = bool(
                (prefer or dflash2_sm70)
                and cache is not None
                and getattr(cache, "mamba_cache_mode", None) in ("align", "none")
                and getattr(cache, "mamba_ssm_cache_dtype", "auto")
                in ("auto", "float32")
                and spec is not None
                and 0 < spec.num_speculative_state_tokens() < 8
                and (
                    sm70_mtp_verifier_qualified(
                        cfg.model_config,
                        spec,
                        cfg.parallel_config,
                    )
                    or sm70_dflash2_verifier_qualified(
                        cfg.model_config,
                        spec,
                        cfg.parallel_config,
                    )
                )
            )

    def resolve_attention_history(self, cfg) -> bool:
        from vllm.models.qwen4_exp.common.kv_policy import resolve_qsa_host_kv

        active = resolve_qsa_host_kv(cfg)
        if self.qsa_host_kv_trim_warmup_cache is None:
            self.qsa_host_kv_trim_warmup_cache = bool(active)
        return active

    @property
    def capture_all_draft_steps(self) -> bool:
        """Policy consumed by the generic multistep draft graph manager."""
        return bool(self.sm70_draft_single_graph)

    def top1_exchange_callback(self):
        if not self.sm70_top1x:
            return None
        from vllm.models.qwen4_exp.nvidia.sm70_hcx import maybe_top1_exchange

        return maybe_top1_exchange

    def gdn_verification_callback(self):
        if not self.sm70_gdn_verify:
            return None
        from vllm.model_executor.layers.mamba.gdn.sm70_verify import native_verifier

        return native_verifier()

    @staticmethod
    def mtp_native_gdn_verify(
        model_config, speculative_config=None, parallel_config=None
    ) -> bool:
        from vllm.model_executor.models.config import (
            sm70_dflash2_verifier_qualified,
            sm70_mtp_verifier_qualified,
        )
        from vllm.platforms import current_platform

        if not (
            sm70_mtp_verifier_qualified(
                model_config, speculative_config, parallel_config
            )
            or sm70_dflash2_verifier_qualified(
                model_config, speculative_config, parallel_config
            )
        ):
            return False
        return bool(current_platform.is_device_capability(70))

    def resolve_gdn(
        self,
        model_config,
        additional_config,
        speculative_config=None,
        parallel_config=None,
    ) -> None:
        """Capture active GDN policy before worker serialization/cache hashing."""
        from vllm.model_executor.models.config import fla_schedule_family

        family = fla_schedule_family(model_config)
        self.gdn.schedule.active_family = family
        if family == "gdn":
            self.gdn.resolve(
                additional_config=additional_config,
                native_verify=self.sm70_gdn_verify
                or self.mtp_native_gdn_verify(
                    model_config, speculative_config, parallel_config
                ),
            )

    sm70_marlin: Sm70NativeConfig = Field(default_factory=Sm70NativeConfig)
    """B's native policy binding for the selected SM70 Marlin provider."""

    def capture_provider_inputs(self) -> None:
        """Freeze worker inputs without activating unused formats or parsing errors."""
        self.gdn.schedule.resolve()
        self.sm70_marlin.capture_inputs()
        for family in ("awq", "fp8", "nvfp4"):
            policy = getattr(self, "sm70_" + family)
            policy.capture_inputs()
            if self.layer_execution.quant_backend is not None:
                policy.legacy.values["VLLM_SM70_QUANT_BACKEND"] = (
                    self.layer_execution.quant_backend
                )
                policy.legacy.errors.pop("VLLM_SM70_QUANT_BACKEND", None)
            policy.native.capture_inputs()
        for family in ("mxfp4", "gguf"):
            policy = getattr(self, "sm70_" + family)
            native = policy if family == "mxfp4" else policy.native
            native.capture_inputs()
        self.sm70_moe.capture_inputs()

    def policy_aliases(self) -> set[str]:
        """Compatibility inputs represented by kernel policy or inactive features."""
        from vllm.config.sm70_native import compile_ignored_aliases

        return compile_ignored_aliases(self)

    def compute_hash(self) -> str:
        """
        Produces a hash unique to the pass configuration.
        Any new fields that affect compilation should be added to the hash.
        Any future fields that don't affect compilation should be excluded.
        """
        ignored_factors = {
            "topology_all_reduce",  # Include enabled math policy below, not cache path.
            "enable_flashinfer_autotune",
            "gdn",  # Hash only initialized computation policy below.
            "sm70_marlin",  # Hash only when the provider is prepared.
            "sm70_gdn_verify",  # Compatibility input is represented by gdn policy.
            "sm70_runtime",  # Warmup does not alter compiled model computation.
            "adaptive_verify",  # Scheduler decision; graphs are captured per shape.
            "sm70_sparse_target_sampling",  # Sampler dispatch outside compiled forward.
            "sm70_sparse_target_reference_check",  # Sampler dispatch outside forward.
            "ir_op_priority",  # handled separately below
            "linear_kernel_selections",
            "collective_kernel_selections",
            "sm70_hcx_local_schedule",  # Native dispatch inside the opaque HC op.
            "hc_weight_storage_auto",  # Diagnostic origin only.
            "moe_kernel_selections",
            "sm70_skinny_moe_applicable",
            "fused_fp16_aux_gemv_applicable",
            "ple_disk_cascade_reason",
            "ple_result_transports",
            "ple_pinned_decoders",
            "ple_packed_result_decoders",
            "ple_input_prepare",  # Input staging is outside the compiled model.
            "ple_input_preparations",
            "ple_disk_row_gather",  # CPU-only I/O; no compiled model change
            "ple_row_cache_mib",  # CPU-only reuse of bit-identical rows
            "ple_disk_prefetch_window_kib",  # Page-cache advice; same rows
            "ple_draft_prefetch",  # Page-cache readahead; results unchanged
            "ple_fast_lane",  # Same packed rows through a native owner thread
            "ple_prefill_early_request",  # Request timing only; same rows
            "ple_disk_row_readers",
            "qsa_auto_e4m3_reason",
            "qsa_host_kv_reason",
            "qsa_host_kv_trim_warmup_cache",  # Startup allocator hygiene only.
            "qsa_host_kv_allocator_headroom_mib",  # Process resource limit only.
            # Collective transport chosen outside the compiled graph.
            "host_reduce",
        }
        if not self.qsa_host_kv_prefill_stage_tokens or not (
            self.qsa_host_kv or self.qsa_host_kv_active
        ):
            ignored_factors.add("qsa_host_kv_prefill_stage_slots")
        if not self.sm70_skinny_moe_applicable:
            ignored_factors.add("sm70_skinny_moe")
        if not self.fused_fp16_aux_gemv_applicable:
            ignored_factors.add("fused_fp16_aux_gemv")
        if not self.qsa_auto_e4m3_active:
            ignored_factors.update({"qsa_auto_e4m3", "qsa_auto_e4m3_active"})
        if not self.ple_disk_cascade_active:
            ignored_factors.update(
                {
                    "ple_disk_cascade",
                    "ple_disk_release_pages",
                    "ple_disk_cascade_active",
                }
            )
        if not self.sm70_awq.resolved:
            # An unused format must not perturb another format's graph cache.
            ignored_factors.add("sm70_awq")
        if not self.sm70_fp8.resolved and not self.sm70_fp8.native.values:
            ignored_factors.add("sm70_fp8")
        if not self.sm70_moe.resolved:
            ignored_factors.add("sm70_moe")
        if not self.sm70_sparse.active:
            ignored_factors.add("sm70_sparse")
        for family in ("nvfp4", "gguf"):
            policy = getattr(self, "sm70_" + family)
            if not policy.active and not policy.native.values:
                ignored_factors.add("sm70_" + family)
        if not self.sm70_mxfp4.values:
            ignored_factors.add("sm70_mxfp4")
        factors = get_hash_factors(self, ignored_factors)
        if self.topology_all_reduce.enabled:
            factors["topology_all_reduce"] = dict(
                enabled=True, precision=self.topology_all_reduce.precision
            )
        factors["layer_execution"] = self.layer_execution.compute_hash()
        if self.sm70_sparse.active:
            factors["sm70_sparse"] = self.sm70_sparse.compute_hash()
        if self.gdn.resolved:
            factors["gdn"] = self.gdn.compute_hash()
        elif self.gdn.schedule.active_family == "kda":
            factors["fla_schedule"] = self.gdn.schedule.graph_options()
        if self.sm70_moe.resolved:
            factors["sm70_moe"] = self.sm70_moe.compute_hash()
        for family in ("awq", "fp8", "nvfp4", "gguf"):
            name = "sm70_" + family
            if name in factors:
                type_name, entries = cast(Any, factors[name])
                entries = dict(entries)
                native = getattr(self, name).native
                entries.pop("native", None)
                entries.pop("active", None)
                entries.pop("sources", None)
                entries.pop("legacy", None)
                if family == "gguf":
                    entries.pop("expert_load_prefetch_banks", None)
                if family == "gguf" and (
                    self.sm70_gguf.expert_cache_fraction <= 0
                    or self.sm70_gguf.expert_cache_prefill != "turbomind"
                    or self.sm70_gguf.expert_cache_prefill_prepare == "all"
                ):
                    entries.pop("expert_cache_prefill_prepare", None)
                for field, alias in getattr(
                    getattr(self, name), "loader_aliases", {}
                ).items():
                    policy = getattr(self, name)
                    value = getattr(policy, field)
                    if value is None and policy.legacy.captured:
                        value = policy.legacy.errors.get(
                            alias, policy.legacy.values.get(alias)
                        )
                    entries[field] = value
                if native.values:
                    entries["native"] = tuple(sorted(native.hash_options().items()))
                factors[name] = (type_name, tuple(sorted(entries.items())))
        if self.sm70_mxfp4.values:
            factors["sm70_mxfp4"] = self.sm70_mxfp4.hash_options()
        if self.sm70_marlin.values:
            factors["sm70_marlin"] = self.sm70_marlin.hash_options()
        factors["ir_op_priority"] = self.ir_op_priority.compute_hash()
        return hash_factors(factors)

    @field_validator("enable_flashinfer_autotune", mode="wrap")
    @classmethod
    def _skip_none_validation(cls, value: Any, handler: Callable) -> Any:
        """Skip validation if the value is `None` when initialization is delayed."""
        if value is None:
            return value
        return handler(value)

    def set_platform_defaults(self, vllm_config: "VllmConfig") -> None:
        """Set platform-specific defaults for the kernel config."""
        import torch

        from vllm.platforms import current_platform

        model = vllm_config.model_config
        text = getattr(model, "hf_text_config", None)
        self.sm70_moe.unquantized.resolve()
        self.sm70_moe.unquantized.active = bool(
            current_platform.is_cuda()
            and current_platform.is_device_capability((7, 0))
            and any(
                getattr(text, key, 0)
                for key in ("num_experts", "num_local_experts", "n_routed_experts")
            )
        )
        self.sm70_moe.routing.resolve()
        self.sm70_moe.routing.active = self.sm70_moe.unquantized.active
        from vllm.model_executor.models.runtime_defaults import sparse_execution_family

        sparse_family = sparse_execution_family(model)
        self.sm70_sparse.active = sparse_family is not None
        self.sm70_sparse.qualify(sparse_family)
        self.sm70_sparse.resolve()
        self.sm70_sparse.reason = (
            "no indexed sparse-attention metadata"
            if not self.sm70_sparse.active
            else (
                "requires CUDA compute capability 7.x"
                if not current_platform.is_cuda()
                or not current_platform.is_device_capability_family(70)
                else ("requires FP16 queries" if model.dtype != torch.float16 else None)
            )
        )

        self.sm70_sparse.active = self.sm70_sparse.reason is None
        self.sm70_sparse.validate_active()

        platform_op_priority = current_platform.get_default_ir_op_priority(vllm_config)
        logger.debug(
            "Setting platform-specific IR op priority defaults: %s, user-defined: %s",
            platform_op_priority,
            self.ir_op_priority,
        )
        for op_name, op_priority in asdict(platform_op_priority).items():
            current_op_priority: list[str] = getattr(self.ir_op_priority, op_name)
            if current_op_priority is None:
                setattr(self.ir_op_priority, op_name, op_priority)
            else:
                # Append platform-specific priorities
                # Must be idempotent because vllm_config.set_platform_defaults() may be
                # called multiple times (due to VllmConfig.__post_init__ manual call).
                unique_op_priority = [
                    op for op in op_priority if op not in current_op_priority
                ]
                current_op_priority.extend(unique_op_priority)

        logger.info(
            "Final IR op priority after setting platform defaults: %s",
            self.ir_op_priority,
        )

    def resolve_fp8_verifier_defaults(
        self,
        *,
        model_quantization: str | None,
        speculative_config: Any,
        qualification: dict[str, Any],
        use_native_block_prefill: bool,
    ) -> None:
        if speculative_config is not None:
            policy = speculative_config.sm70_dflash2
            policy.resolve(**qualification)
            if (
                model_quantization in ("fp8", "compressed-tensors")
                and self.sm70_fp8.qpn8 is None
                and (
                    policy.qualified
                    or qualification.get("mtp_qualified", False)
                    or "target_fp8_qpn8" in policy.explicit_fields
                )
            ):
                self.sm70_fp8.qpn8 = policy.target_fp8_qpn8
        if model_quantization in ("fp8", "compressed-tensors"):
            import torch

            if (
                use_native_block_prefill
                and self.sm70_fp8.block_qpn8_volta_turbomind_prefill is None
                and hasattr(torch.ops._C, "fp8_qpn8_block_native_sm70_out")
            ):
                self.sm70_fp8.block_qpn8_volta_turbomind_prefill = False
            # Resolve after the per-engine verifier defaults.
            self.sm70_fp8.resolve()


def capture_sm70_fp8_linear_config() -> Sm70Fp8Config:
    """Capture the shared serialized/channel/ModelOpt policy during loading."""
    from vllm.config import get_current_vllm_config_or_none

    engine = get_current_vllm_config_or_none()
    policy = engine.kernel_config.sm70_fp8 if engine else Sm70Fp8Config()
    policy.resolve()
    return policy


ADAPTIVE_MTP_FLOOR_K = 2
"""Smallest MTP draft depth the adaptive controller ever selects."""


def _is_adaptive_mtp_enabled(
    speculative_config: Any,
    num_spec_tokens: int,
) -> bool:
    """Return whether async adaptive MTP depth (EntMTP) is enabled."""
    if num_spec_tokens < 3:
        return False
    from vllm.config.speculative_sampling import resolve_sampling_policy

    policy = resolve_sampling_policy(speculative_config)
    raw = (
        str(policy.adaptive_mtp if policy.adaptive_mtp is not None else "auto")
        .strip()
        .lower()
    )
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw == "auto":
        from vllm.platforms import current_platform

        return bool(
            num_spec_tokens >= 5
            and current_platform.is_cuda()
            and current_platform.is_device_capability((7, 0))
        )
    return False


def _adaptive_mtp_min_k(
    num_spec_tokens: int,
    speculative_config: Any,
) -> int:
    """Return the minimum adaptive MTP draft depth clamped to [2, k_max]."""
    from vllm.config.speculative_sampling import resolve_sampling_policy

    policy = resolve_sampling_policy(speculative_config)
    try:
        val = (
            int(policy.adaptive_mtp_min_k)
            if policy.adaptive_mtp_min_k is not None
            else ADAPTIVE_MTP_FLOOR_K
        )
    except (TypeError, ValueError):
        val = ADAPTIVE_MTP_FLOOR_K
    return max(ADAPTIVE_MTP_FLOOR_K, min(val, num_spec_tokens))


def required_verify_cost_ratio(settings: AdaptiveVerifyConfig) -> float:
    """verify_cost_ratio of the throughput rule; it has no default."""
    if settings.verify_cost_ratio is None:
        raise ValueError(
            "adaptive_verify.verify_cost_ratio is required: the round cost per "
            "verified draft token relative to the fixed round cost, measured "
            "for this model and these GPUs"
        )
    return settings.verify_cost_ratio


def _resolve_dflash_verify(
    settings: AdaptiveVerifyConfig, num_spec_tokens: int
) -> AdaptiveVerifyPlan:
    max_tokens = num_spec_tokens
    if settings.min_tokens > max_tokens:
        raise ValueError(
            f"adaptive_verify.min_tokens ({settings.min_tokens}) exceeds "
            f"num_speculative_tokens ({max_tokens})"
        )
    initial = max_tokens if settings.initial_tokens is None else settings.initial_tokens
    for name, value in (
        ("initial_tokens", initial),
        ("forced_tokens", settings.forced_tokens),
    ):
        if value is not None and not settings.min_tokens <= value <= max_tokens:
            raise ValueError(
                f"adaptive_verify.{name} ({value}) is outside "
                f"[{settings.min_tokens}, {max_tokens}]"
            )
    if settings.forced_tokens is not None:
        return AdaptiveVerifyPlan(
            "forced",
            settings.min_tokens,
            max_tokens,
            settings.forced_tokens,
            settings,
        )
    required_verify_cost_ratio(settings)
    return AdaptiveVerifyPlan(
        "throughput", settings.min_tokens, max_tokens, initial, settings
    )


def resolve_adaptive_verify(
    speculative_config: Any,
    kernel_config: "KernelConfig",
    num_spec_tokens: int,
) -> AdaptiveVerifyPlan | None:
    """Return the verification-length policy, or None for a fixed length.

    The single source for the scheduler and the CUDA graph manager. MTP keeps
    1Cat's speculative-sampling policy; DFlash is driven by
    kernel_config.adaptive_verify. Enabling it for any other setup is an error,
    not a silent no-op.
    """
    settings = kernel_config.adaptive_verify
    method = getattr(speculative_config, "method", None)
    if method == "mtp":
        if settings.enabled:
            raise ValueError(
                "adaptive_verify.enabled does not apply to MTP; MTP depth is "
                "controlled by the speculative sampling policy adaptive_mtp"
            )
        if not _is_adaptive_mtp_enabled(speculative_config, num_spec_tokens):
            return None
        return AdaptiveVerifyPlan(
            "mtp_bands",
            _adaptive_mtp_min_k(num_spec_tokens, speculative_config),
            num_spec_tokens,
            num_spec_tokens,
            settings,
        )
    if not settings.enabled:
        return None
    if method != "dflash":
        raise ValueError(
            f"adaptive_verify.enabled requires speculative method 'dflash', "
            f"got {method!r}"
        )
    if getattr(speculative_config, "ngram_assist", False):
        raise ValueError(
            "adaptive_verify.enabled does not support ngram_assist: "
            "lookup-augmented DFlash2 verifies proposals wider than the "
            "drafter's block"
        )
    return _resolve_dflash_verify(settings, num_spec_tokens)


def check_adaptive_verify_scheduling(
    kernel_config: "KernelConfig", async_scheduling: bool | None
) -> None:
    """Only the async scheduler chooses a verification length per round."""
    if kernel_config.adaptive_verify.enabled and not async_scheduling:
        raise ValueError(
            "adaptive_verify.enabled requires async scheduling; the synchronous "
            "scheduler always verifies num_speculative_tokens"
        )
