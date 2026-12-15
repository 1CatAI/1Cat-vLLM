# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from vllm.config.execution_policy import layer_policy
from vllm.model_executor.layers.quantization.utils.sm70_layer_workspaces import (
    register_layer_workspace,
    workspace_pool,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm._sm70.policy import NativeBindings
    from vllm.model_executor.kernels.linear.sm70_provider import PreparedLinearProvider

U4_GROUP_SIZES = (32, 64, 128)
GPTQ_GROUP_SIZES = (128,)
COMPRESSED_UINT4_GROUP_SIZES = (32, 128)
MXFP4_GROUP_SIZE = 32
NVFP4_GROUP_SIZE = 16
# SM70 packed NVFP4 GEMM needs complete 32-column tiles. N=8240 (Qwen
# GDN on TP2) is 16-aligned but corrupts the result without this padding.
NVFP4_OUTPUT_ALIGNMENT = 32
NVFP4_QPN4_DENSE_WORKSPACE_ELEMENTS = 5120 * 8704
STATE_ATTR = "_sm70_turbomind_linear"
SM70QuantBackend = Literal["auto", "marlin", "turbomind"]


@dataclass
class SM70TurboMindLinearState:
    weight: torch.Tensor
    scales: torch.Tensor
    group_size: int
    k_ld: int
    q_ld: int
    output_size: int
    op_kind: Literal["uint4", "fp8", "mxfp4", "nvfp4", "nvfp4_qpn4", "nvfp4_qpn2_dense"]
    gated_silu: bool = False
    global_scale: float = 0.0
    use_scale_code: bool = False
    padded_output_size: int = 0
    prescaled_scales: bool = False
    # QPN2 launch configuration (split-K, independent accumulator chains).
    split_k: int = 0
    accumulator_chains: int = 0
    qpn4_lazy_dense_workspace: bool = False
    native_ops: "NativeBindings" = field(init=False, repr=False, compare=False)
    provider: "PreparedLinearProvider" = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from vllm._sm70.policy import NativeBindings
        from vllm.config.sm70_native import capture_linear_native_config

        family = "awq" if self.op_kind == "uint4" else self.op_kind.split("_", 1)[0]
        self.native_ops = NativeBindings(capture_linear_native_config(family).values)
        self.refresh_provider()

    def refresh_provider(self) -> None:
        """Bind after the final weight layout is known, including QPN2 reuse."""
        from vllm.model_executor.kernels.linear.sm70_provider import (
            bind_prepared_provider,
        )

        self.provider = bind_prepared_provider(self)


# Owns the bounded allocations the registered layer workspaces refer to.
_nvfp4_qpn4_dense_workspaces: dict[tuple, torch.Tensor] = {}


def clear_sm70_turbomind_workspaces() -> None:
    """Release process-global NVFP4 QPN4 dense workspaces."""
    workspace_pool("_nvfp4_qpn4_dense_workspaces", _nvfp4_qpn4_dense_workspaces).clear()
    from vllm.model_executor.kernels.linear.qpn.nvfp4_dequant import (
        clear_nvfp4_qpn2_dense_workspaces,
    )

    clear_nvfp4_qpn2_dense_workspaces()


def quant_backend() -> SM70QuantBackend:
    return layer_policy().value("quant_backend")


def use_turbomind(default_enabled: bool) -> bool:
    backend = quant_backend()
    return backend == "turbomind" or (backend == "auto" and bool(default_enabled))


def format_option(family: str, field: str) -> bool:
    """Loader admission from B's canonical format owner, before weight preparation.

    Raw enabled flags are retained for the two historical AWQMarlin gates that
    intentionally did not consult the shared backend selector.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.config.kernel import (
        SM70_AWQ_LINEAR_ALIASES,
        SM70_FP8_LINEAR_ALIASES,
        SM70_LOADER_ALIASES,
        Sm70AwqConfig,
        Sm70Fp8Config,
        Sm70NvFp4Config,
    )

    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        cls = {"awq": Sm70AwqConfig, "fp8": Sm70Fp8Config, "nvfp4": Sm70NvFp4Config}[
            family
        ]
        policy = cls()
        policy.capture_inputs()
    else:
        policy = getattr(cfg.kernel_config, "sm70_" + family)
    value = getattr(policy, field)
    source = policy.sources.get(field)
    if value is not None and (field != "enabled" or source in (None, "configuration")):
        return bool(value)
    aliases = dict(SM70_LOADER_ALIASES[family])
    aliases.update(
        {"awq": SM70_AWQ_LINEAR_ALIASES, "fp8": SM70_FP8_LINEAR_ALIASES}.get(family, {})
    )
    return bool(policy.legacy.value(aliases[field]))


def format_enabled(family: str) -> bool:
    """Explicit format configuration wins over a conflicting legacy backend."""
    from vllm.config import get_current_vllm_config_or_none

    value = format_option(family, "enabled")
    cfg = get_current_vllm_config_or_none()
    if cfg is not None:
        policy = getattr(cfg.kernel_config, "sm70_" + family)
        if policy.enabled is not None and policy.sources.get("enabled") in (
            None,
            "configuration",
        ):
            return value
    return use_turbomind(value)


def use_batched_gemm_layouts() -> bool:
    """Prepare compatible batch GEMM layouts once on SM70.

    Format-specific callers validate their own local weights and operators.
    Model name, quantization label, speculative method/width and max_num_seqs
    do not restrict this shared policy. Small-M kernels retain their existing
    packed layouts; larger batches consume prepared TurboMind weights/scales.
    """
    return bool(layer_policy().batch_gemm_layouts) and is_exact_sm70_cuda_platform()


def use_native_qpn_layouts(*, allow_large_batches: bool = False) -> bool:
    """Use one resident native QPN layout when native decode + bounded prefill
    cover the configured workload across tensor-parallel degrees.

    FP8 keeps ``allow_large_batches=False`` so >32-row batches retain their
    prepared TurboMind batch GEMM, whereas NVFP4 native QPN2 + bounded prefill
    is admitted across all speculative widths, TP sizes, and batch capacities.
    """
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return False
    model_config = getattr(config, "model_config", None)
    scheduler_config = getattr(config, "scheduler_config", None)
    if model_config is None or scheduler_config is None:
        return False
    text = getattr(model_config, "hf_text_config", None)
    hidden_size = getattr(text, "hidden_size", None)
    if not (
        is_exact_sm70_cuda_platform()
        and isinstance(hidden_size, int)
        and hidden_size >= 1024
        and hidden_size % 128 == 0
    ):
        return False
    if allow_large_batches:
        return True
    spec = getattr(config, "speculative_config", None)
    if spec is None:
        return False
    steps = int(getattr(spec, "num_speculative_tokens", 0) or 0)
    max_seqs = int(getattr(scheduler_config, "max_num_seqs", 0) or 0)
    return 0 < max_seqs * (steps + 1) <= 32


def fp8_backend_enabled() -> bool:
    """Shared serialized/channel/ModelOpt admission to the FP8 provider."""
    if not is_exact_sm70_cuda_platform():
        return False
    from vllm.config.kernel import capture_sm70_fp8_linear_config

    policy = capture_sm70_fp8_linear_config()
    return bool(policy.enabled and not policy.force_marlin)


def forces_marlin() -> bool:
    return quant_backend() == "marlin"


def is_exact_sm70_cuda(tensor: torch.Tensor, enabled: bool) -> bool:
    if not enabled or not tensor.is_cuda:
        return False
    return torch.cuda.get_device_capability(tensor.device) in ((7, 0), (7, 2))


def is_exact_sm70_cuda_platform() -> bool:
    """Return true for supported Volta SM70/SM72 CUDA workers.

    Quant-method selection runs before a layer owns a CUDA tensor, so it
    cannot use :func:`is_exact_sm70_cuda`. Keep this platform check separate
    from the tensor-based helpers used by linear weight preparation.

    The capability is read from the device this worker builds its layers on.
    Probing device 0 of the visibility list answers for a different card on a
    heterogeneous node: with a Turing card first the Volta workers lose their
    SM70 routes, and with a Volta first the Turing workers take them.
    """
    if not current_platform.is_cuda():
        return False
    device_id = torch.accelerator.current_device_index()
    return current_platform.is_device_capability((7, 0), device_id=device_id) or (
        current_platform.is_device_capability((7, 2), device_id=device_id)
    )


def should_use_mxfp4_moe_turbomind() -> bool:
    """Select the native MXFP4 MoE path only on exact SM70."""
    return is_exact_sm70_cuda_platform() and use_turbomind(
        layer_policy().value("mxfp4_turbomind")
    )


def should_use_nvfp4_moe_turbomind() -> bool:
    """Select the native NVFP4 MoE path only on exact SM70."""
    return is_exact_sm70_cuda_platform() and format_enabled("nvfp4")


def should_prepare_turbomind(
    tensor: torch.Tensor,
    default_enabled: bool,
) -> bool:
    return is_exact_sm70_cuda(tensor, use_turbomind(default_enabled))


def should_prepare_turbomind_or_marlin(
    tensor: torch.Tensor,
    default_enabled: bool,
) -> bool:
    return is_exact_sm70_cuda(tensor, use_turbomind(default_enabled) or forces_marlin())


def is_turing_cuda(tensor: torch.Tensor, enabled: bool) -> bool:
    if not enabled or not tensor.is_cuda:
        return False
    return torch.cuda.get_device_capability(tensor.device) == (7, 5)


def is_pre_ampere_cuda_platform() -> bool:
    """Return true for Volta and Turing workers, judged on the worker's device.

    Quant-method selection runs before a layer owns a CUDA tensor. The
    capability is read from the device this process computes on: on a node
    that mixes card generations, device 0 of the visibility list answers for
    another card.
    """
    if not current_platform.is_cuda():
        return False
    device_id = torch.accelerator.current_device_index()
    return current_platform.has_device_capability(70, device_id=device_id) and (
        not current_platform.has_device_capability(80, device_id=device_id)
    )


def is_turing_cuda_platform() -> bool:
    """Return true for Turing workers, judged on the worker's device."""
    if not current_platform.is_cuda():
        return False
    device_id = torch.accelerator.current_device_index()
    return current_platform.is_device_capability((7, 5), device_id=device_id)


def should_prepare_turing_qpn2(
    tensor: torch.Tensor,
    default_enabled: bool,
) -> bool:
    """Turing takes the QPN2 decode kernels with a dense fp16 prefill.

    The TurboMind GEMMs are registered for exact SM70 only (``Sm70`` is
    ``Arch<700, 750>``), so Turing cannot take the Volta path; the QPN2
    kernels and the dequantization do not depend on the TurboMind registry.
    The same switches as on Volta apply.
    """
    return is_turing_cuda(tensor, use_turbomind(default_enabled))


def _get_u4_slices(x: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
    if x.dtype == torch.int32:
        count = 8
    elif x.dtype == torch.uint8:
        count = 2
    else:
        raise TypeError(f"expected int32 or uint8 packed int4 tensor, got {x.dtype}")
    xs = []
    for _ in range(count):
        xs.append((x & 15).to(dtype))
        x = x >> 4
    return xs


def unpack_gptq_weight(qweight: torch.Tensor) -> torch.Tensor:
    xs = _get_u4_slices(qweight, torch.uint8)
    return torch.stack(xs, dim=1).reshape(-1, qweight.size(-1)).contiguous()


def unpack_gptq_zeros(qzeros: torch.Tensor) -> torch.Tensor:
    xs = _get_u4_slices(qzeros, torch.uint8)
    zeros = torch.stack(xs, dim=-1).reshape(qzeros.size(0), -1)
    return (zeros + 1).to(torch.float16).contiguous()


def unpack_compressed_weight(weight_packed: torch.Tensor) -> torch.Tensor:
    xs = _get_u4_slices(weight_packed, torch.uint8)
    weight = torch.stack(xs, dim=-1).reshape(*weight_packed.shape[:-1], -1)
    return weight.t().contiguous()


def unpack_compressed_zeros(weight_zero_point: torch.Tensor) -> torch.Tensor:
    xs = _get_u4_slices(weight_zero_point, torch.uint8)
    zeros = torch.stack(xs, dim=1).reshape(-1, weight_zero_point.size(-1))
    return zeros.t().to(torch.float16).contiguous()


def unpack_mxfp4_weight(weight_packed: torch.Tensor) -> torch.Tensor:
    if weight_packed.dim() > 2:
        weight_packed = torch.flatten(weight_packed, start_dim=-2)
    xs = _get_u4_slices(weight_packed, torch.uint8)
    weight = torch.flatten(
        torch.stack(xs, dim=-1),
        start_dim=-2,
    )
    return weight.t().contiguous()


def symmetric_int4_zeros_like(scales: torch.Tensor) -> torch.Tensor:
    return torch.full_like(scales, 8, dtype=torch.float16)


def _store_state(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
    meta: torch.Tensor | None,
    group_size: int,
    output_size: int,
    op_kind: Literal[
        "uint4", "fp8", "mxfp4", "nvfp4", "nvfp4_qpn4", "nvfp4_qpn2_dense"
    ],
    gated_silu: bool = False,
    global_scale: float = 0.0,
    use_scale_code: bool = False,
    padded_output_size: int = 0,
    prescaled_scales: bool = False,
    split_k: int = 0,
    accumulator_chains: int = 0,
    qpn4_lazy_dense_workspace: bool = False,
) -> None:
    state = SM70TurboMindLinearState(
        weight=weight,
        scales=scales,
        group_size=group_size,
        k_ld=0 if meta is None else int(meta[0]),
        q_ld=0 if meta is None else int(meta[1]),
        output_size=output_size,
        op_kind=op_kind,
        gated_silu=gated_silu,
        global_scale=global_scale,
        use_scale_code=use_scale_code,
        padded_output_size=padded_output_size,
        prescaled_scales=prescaled_scales,
        split_k=split_k,
        accumulator_chains=accumulator_chains,
        qpn4_lazy_dense_workspace=qpn4_lazy_dense_workspace,
    )
    setattr(layer, STATE_ATTR, state)


def has_prepared_linear(layer: torch.nn.Module) -> bool:
    return getattr(layer, STATE_ATTR, None) is not None


def prepare_gptq_linear(
    layer: torch.nn.Module,
    group_size: int,
    interleave_gated_silu: bool = False,
    symmetric: bool = False,
) -> None:
    if group_size not in GPTQ_GROUP_SIZES:
        raise RuntimeError(
            f"SM70 TurboMind GPTQ supports group_size 128, but got {group_size}."
        )
    if not hasattr(torch.ops._C, "uint4_sm70_prepare"):
        raise RuntimeError(
            "VLLM_SM70_GPTQ_TURBOMIND=1 requires a build with CUDA arch 7.0 "
            "and the SM70 TurboMind extension."
        )
    from vllm import _sm70_ops as sm70_ops

    qweight = unpack_gptq_weight(layer.qweight.data)
    scales = layer.scales.data.to(torch.float16).contiguous()
    # Symmetric GPTQ/AutoRound (is_sym=True) uses implicit zero-point 8 and may
    # leave layer.qzeros uninitialized or packed with 0x88888888 (#719).
    zeros = (
        symmetric_int4_zeros_like(scales)
        if symmetric
        else unpack_gptq_zeros(layer.qzeros.data)
    )
    tm_weight, tm_scales, meta = sm70_ops.uint4_sm70_prepare(
        qweight, scales, zeros, group_size, interleave_gated_silu
    )
    _store_state(
        layer,
        tm_weight,
        tm_scales,
        meta,
        group_size,
        qweight.size(1),
        "uint4",
    )


def prepare_compressed_uint4_linear(
    layer: torch.nn.Module,
    group_size: int,
    symmetric: bool,
    interleave_gated_silu: bool = False,
) -> None:
    if group_size not in COMPRESSED_UINT4_GROUP_SIZES:
        raise RuntimeError(
            "SM70 TurboMind compressed-tensors int4 supports "
            f"group_size 32/128, but got {group_size}."
        )
    if not hasattr(torch.ops._C, "uint4_sm70_prepare"):
        raise RuntimeError(
            "VLLM_SM70_COMPRESSED_TENSORS_TURBOMIND=1 requires a build with "
            "CUDA arch 7.0 and the SM70 TurboMind extension."
        )
    from vllm import _sm70_ops as sm70_ops

    qweight = unpack_compressed_weight(layer.weight_packed.data)
    scales = layer.weight_scale.data.t().to(torch.float16).contiguous()
    if symmetric:
        zeros = symmetric_int4_zeros_like(scales)
    else:
        zeros = unpack_compressed_zeros(layer.weight_zero_point.data)
    tm_weight, tm_scales, meta = sm70_ops.uint4_sm70_prepare(
        qweight, scales, zeros, group_size, interleave_gated_silu
    )
    _store_state(
        layer,
        tm_weight,
        tm_scales,
        meta,
        group_size,
        qweight.size(1),
        "uint4",
    )


def prepare_mxfp4_linear(
    layer: torch.nn.Module,
    interleave_gated_silu: bool = False,
) -> None:
    if not hasattr(torch.ops._C, "mxfp4_sm70_prepare"):
        raise RuntimeError(
            "VLLM_SM70_MXFP4_TURBOMIND=1 requires a build with CUDA arch 7.0 "
            "and the SM70 TurboMind extension."
        )
    from vllm import _sm70_ops as sm70_ops

    qweight = unpack_mxfp4_weight(layer.weight_packed.data)
    scales = layer.weight_scale.data.t().contiguous()
    tm_weight, tm_scales, meta = sm70_ops.mxfp4_sm70_prepare(
        qweight, scales, MXFP4_GROUP_SIZE, interleave_gated_silu
    )
    _store_state(
        layer,
        tm_weight,
        tm_scales,
        meta,
        MXFP4_GROUP_SIZE,
        qweight.size(1),
        "mxfp4",
    )


def _prescale_nvfp4_batch_scales(scales: torch.Tensor) -> bool:
    """Fold the exact FP4 conversion factor into the existing scale allocation."""
    if not float(scales.abs().amax()) <= 65504.0 / 16384.0:
        return False
    scales.mul_(16384.0)
    return True


def prepare_nvfp4_linear(
    layer: torch.nn.Module,
    interleave_gated_silu: bool = False,
    prescale_for_batch: bool = False,
) -> None:
    if not hasattr(torch.ops._C, "nvfp4_sm70_prepare"):
        raise RuntimeError(
            "VLLM_SM70_NVFP4_TURBOMIND=1 requires a build with CUDA arch 7.0 "
            "and the SM70 TurboMind NVFP4 extension."
        )
    from vllm import _sm70_ops as sm70_ops

    qweight = unpack_mxfp4_weight(layer.weight.data)
    scales = (
        (
            layer.weight_scale.data.t().to(torch.float32)
            * layer.weight_global_scale.to(torch.float32)
        )
        .to(torch.float16)
        .contiguous()
    )
    output_size = qweight.size(1)
    padded_output_size = (
        (output_size + NVFP4_OUTPUT_ALIGNMENT - 1) // NVFP4_OUTPUT_ALIGNMENT
    ) * NVFP4_OUTPUT_ALIGNMENT
    if padded_output_size != output_size:
        if interleave_gated_silu:
            raise RuntimeError(
                "SM70 TurboMind NVFP4 gated-SiLU does not support output padding."
            )
        padded_qweight = torch.zeros(
            (qweight.size(0), padded_output_size),
            dtype=qweight.dtype,
            device=qweight.device,
        )
        padded_scales = torch.zeros(
            (scales.size(0), padded_output_size),
            dtype=scales.dtype,
            device=scales.device,
        )
        padded_qweight[:, :output_size].copy_(qweight)
        padded_scales[:, :output_size].copy_(scales)
        qweight = padded_qweight
        scales = padded_scales
    tm_weight, tm_scales, meta = sm70_ops.nvfp4_sm70_prepare(
        qweight, scales, NVFP4_GROUP_SIZE, interleave_gated_silu
    )
    # QPN2 retains its independent compressed scales for M<=32. Larger decode
    # and prefill use the same scaled TM buffer, without a second allocation.
    prescaled_scales = bool(
        prescale_for_batch
        and hasattr(torch.ops._C, "nvfp4_gemm_sm70_prescaled_out")
        and _prescale_nvfp4_batch_scales(tm_scales)
    )
    _store_state(
        layer,
        tm_weight,
        tm_scales,
        meta,
        NVFP4_GROUP_SIZE,
        output_size,
        "nvfp4",
        interleave_gated_silu,
        padded_output_size=padded_output_size,
        prescaled_scales=prescaled_scales,
    )


# Compatibility export for the Python QPN2 dispatch range. Each native
# launch remains bounded at 32 rows; the no-copy provider chunks up to 128.
QPN2_DISPATCH_MAX_ROWS = 128
QPN2_GROUP_SIZE = 16

# Launch configurations (split-K, accumulator chains) measured on the
# Qwen3.8 TP2 shapes; other shapes take the heuristic below.
_QPN2_LAUNCH_TABLE: dict[tuple[int, int], tuple[int, int]] = {
    (1536, 5120): (16, 2),
    (4352, 5120): (16, 2),
    (5120, 8704): (8, 2),
    (5120, 8256): (16, 2),
    (5120, 4128): (16, 2),
    (5120, 4096): (16, 2),
    (5120, 2048): (32, 2),
    (5120, 62080): (8, 1),
    (5120, 3584): (16, 2),
}


def qpn2_launch_config(k: int, n: int) -> tuple[int, int]:
    """Split-K and accumulator chains for a QPN2 GEMM of ``[n, k]``."""
    groups = k // QPN2_GROUP_SIZE
    config = _QPN2_LAUNCH_TABLE.get((k, n))
    if config is not None and groups % config[0] == 0:
        return config
    # Smallest split that puts about 640 warps in flight (80 SMs x 8).
    for split_k in (8, 16, 32):
        if groups % split_k == 0 and (n // 32) * split_k >= 640:
            return split_k, 2 if split_k >= 16 else 1
    for split_k in (16, 8):
        if groups % split_k == 0:
            return split_k, 2 if split_k >= 16 else 1
    raise RuntimeError(f"no QPN2 launch configuration for K={k}, N={n}")


def pad_qpn2_output_rows(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad checkpoint-native output rows to QPN2's 32-column contract."""
    logical_n = weight.shape[0]
    physical_n = (logical_n + 31) // 32 * 32
    if physical_n == logical_n:
        return weight, scales, physical_n
    padded_weight = weight.new_zeros((physical_n, weight.shape[1]))
    padded_scales = scales.new_zeros((physical_n, scales.shape[1]))
    padded_weight[:logical_n].copy_(weight)
    padded_scales[:logical_n].copy_(scales)
    return padded_weight, padded_scales, physical_n


def prepare_nvfp4_qpn2_dense_linear(
    layer: torch.nn.Module, *, bundle_scales: bool = False
) -> None:
    """Prepare the QPN2 prepack as the only resident layout of an NVFP4 linear.

    Decode (M <= ``QPN2_DISPATCH_MAX_ROWS``) runs the QPN2 kernels on it;
    larger M dequantizes into a transient fp16 buffer and runs cuBLAS. No
    TurboMind weight is built, so this does not need the TurboMind registry.
    """
    if not hasattr(torch.ops._C, "nvfp4_qpn2_prepare_sm70"):
        raise RuntimeError(
            "The pre-Ampere NVFP4 QPN2 path requires a build with CUDA arch "
            "7.0 and the SM70 TurboMind NVFP4 extension."
        )
    from vllm import _sm70_ops as sm70_ops

    # Registers the dispatch op now, at weight loading, so it exists before
    # the first forward is traced.
    from vllm.model_executor.layers.quantization.utils import (  # noqa: F401
        nvfp4_qpn2_dequant,
    )

    weight, scales, padded_output_size = pad_qpn2_output_rows(
        layer.weight.data, layer.weight_scale.data
    )
    codes, qpn2_scales = sm70_ops.nvfp4_qpn2_prepare_sm70(weight, scales)
    if bundle_scales and hasattr(torch.ops._C, "nvfp4_qpn2_bundle_sm70"):
        codes, qpn2_scales = sm70_ops.nvfp4_qpn2_bundle_sm70(codes, qpn2_scales)
    output_size = int(layer.weight.shape[0])
    input_size = int(layer.weight.shape[1]) * 2
    split_k, accumulator_chains = qpn2_launch_config(input_size, padded_output_size)
    _store_state(
        layer,
        codes,
        qpn2_scales,
        None,
        QPN2_GROUP_SIZE,
        output_size,
        "nvfp4_qpn2_dense",
        global_scale=float(layer.weight_global_scale.item()),
        padded_output_size=padded_output_size,
        split_k=split_k,
        accumulator_chains=accumulator_chains,
    )


# FP8 weights on Turing: QPN8 decode kernels plus the QPN8 dense prefill
# (dequantization into a transient fp16 [K, N] workspace and cuBLAS), both
# provided by fp8_qpn8_sm70.cu without the TurboMind registry.
FP8_QPN8_STATE_ATTR = "_sm70_fp8_qpn8_state"


class FP8QPN8LinearState:
    def __init__(
        self,
        codes: torch.Tensor,
        group_scales: torch.Tensor,
        output_size: int,
        split_k: int,
        decode_split_k: int,
        accumulator_chains: int,
        prefetch_codes: bool,
        sm75_mma: bool = False,
    ) -> None:
        self.codes = codes
        self.group_scales = group_scales
        self.output_size = output_size
        self.split_k = split_k
        self.decode_split_k = decode_split_k
        self.accumulator_chains = accumulator_chains
        self.prefetch_codes = prefetch_codes
        # Turing's tensor-core GEMM serves M above 8 without rebuilding the
        # FP16 weight; it takes row-group scales on N, K multiples of 128.
        self.sm75_mma = sm75_mma


# Split-K values of the QPN8 launch table, largest first.
_QPN8_SPLIT_K = (16, 12, 8)


def fp8_qpn8_launch_config(k: int) -> tuple[int, int, bool]:
    """Split-K, accumulator chains and code prefetch for a QPN8 GEMM.

    The dispatcher admits split-K up to 16; the table takes the largest of
    16, 12 and 8 that divides K's 16-element code groups, with two
    accumulator chains.
    """
    groups = k // QPN2_GROUP_SIZE
    for split_k in _QPN8_SPLIT_K:
        if groups % split_k == 0:
            return split_k, 2, False
    raise RuntimeError(f"no QPN8 launch configuration for K={k}")


def fp8_qpn8_shape_reason(n: int, k: int) -> str | None:
    """Why QPN8 cannot pack an ``[N, K]`` weight, or None when it can: the
    packing needs N % 32 and K % 16 to be zero, the launch table a split-K
    that divides K's 16-element code groups."""
    if n % 32 != 0 or k % 16 != 0:
        return f"QPN8 needs N % 32 == 0 and K % 16 == 0, got N={n}, K={k}"
    if all((k // QPN2_GROUP_SIZE) % split_k for split_k in _QPN8_SPLIT_K):
        return f"no QPN8 launch configuration for K={k}"
    return None


# One CTA of the M <= 8 QPN8 GEMM covers this many output columns.
_QPN8_COLUMNS_PER_CTA = 32
# fp8_qpn8_occupancy_split_k was measured for the M <= 8 QPN8 GEMM only.
QPN8_OCCUPANCY_MAX_M = 8


def fp8_qpn8_occupancy_split_k(
    k: int, n: int, split_k: int, device: torch.device
) -> int:
    """Fit the split-K of the M <= 8 QPN8 GEMM to the device's occupancy.

    A CTA runs ``split_k`` warps along K (32 * split_k threads). Where a
    split-16 CTA fills half an SM (Turing, 1024 threads per SM) and the grid
    spills into a second wave that keeps fewer than half the SMs busy,
    split-K 8 fits it into one wave (3-27 % faster in CUDA graphs on RTX 8000
    at M = 1..8); with 2048 threads per SM (Volta) split-K 8 is slower there.
    Split-K 32 for grids with no more CTAs than SMs was faster in isolation as
    well, but on DeepSeek-V4 it gave no measurable step gain and lowered the
    sampled draft acceptance in all eight comparisons, so it is not used.
    """
    properties = torch.cuda.get_device_properties(device)
    sms = properties.multi_processor_count
    ctas_per_sm_at = {
        split: properties.max_threads_per_multi_processor // (32 * split)
        for split in (8, 16)
    }
    ctas = n // _QPN8_COLUMNS_PER_CTA
    groups = k // QPN2_GROUP_SIZE
    spill = ctas - sms * ctas_per_sm_at[16]
    if (
        split_k == 16
        and ctas_per_sm_at[16] <= 2
        and 0 < spill < sms // 2
        and ctas <= sms * ctas_per_sm_at[8]
        and groups % 8 == 0
    ):
        return 8
    return split_k


def prepare_fp8_qpn8_dense_linear(
    layer: torch.nn.Module, weight: torch.Tensor, weight_scale: torch.Tensor
) -> None:
    """Prepare a per-tensor FP8 linear as QPN8 codes with channel scales.

    ``weight`` is the checkpoint-native fp8-e4m3fn ``[N, K]`` tensor,
    ``weight_scale`` its single scale. The QPN8 prepack takes channel scales,
    so the scale is broadcast over the rows; the dequantization is then the
    same product the reference path computes.
    """
    n = int(weight.shape[0])
    prepare_fp8_qpn8_channel_linear(
        layer,
        weight,
        weight_scale.to(torch.float32).reshape(1, 1).expand(n, 1).contiguous(),
    )


def prepare_fp8_qpn8_channel_linear(
    layer: torch.nn.Module, weight: torch.Tensor, channel_scales: torch.Tensor
) -> None:
    """Prepare an fp8-e4m3fn ``[N, K]`` linear with FP32 ``[N, 1]`` row scales."""
    n = int(weight.shape[0])
    if channel_scales.shape != (n, 1) or channel_scales.dtype != torch.float32:
        raise RuntimeError(
            f"QPN8 needs FP32 channel scales of shape ({n}, 1), got "
            f"{tuple(channel_scales.shape)} {channel_scales.dtype}."
        )
    _prepare_fp8_qpn8_linear(layer, weight, channel_scales)


# QPN8 stores each scale times 256 in FP16. A power of two is exact there from
# the smallest FP16 subnormal (2^-24) to 2^15; the weight is then the exact
# product rounded once to FP16, as the load-time dequantization produces it.
MXFP8_QPN8_EXPONENT_RANGE = (127 - 24 - 8, 127 + 15 - 8)


def prepare_mxfp8_qpn8_linear(
    layer: torch.nn.Module, weight: torch.Tensor, weight_scale: torch.Tensor
) -> None:
    """Prepare an MXFP8 linear: fp8-e4m3fn ``[N, K]`` codes with uint8 E8M0
    ``[N, K/32]`` scales, one per row and 32-wide K group. The codes stay 8-bit;
    the scales become QPN8 row-group scales, exact for powers of two."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        _upcast_e8m0_to_fp32,
    )

    n, k = (int(dim) for dim in weight.shape)
    if weight_scale.shape != (n, k // 32) or weight_scale.dtype != torch.uint8:
        raise RuntimeError(
            f"MXFP8 QPN8 needs uint8 E8M0 scales of shape ({n}, {k // 32}), got "
            f"{tuple(weight_scale.shape)} {weight_scale.dtype}."
        )
    low, high = MXFP8_QPN8_EXPONENT_RANGE
    exponents = weight_scale.view(torch.uint8)
    smallest, largest = int(exponents.min()), int(exponents.max())
    if smallest < low or largest > high:
        raise RuntimeError(
            f"MXFP8 exponents {smallest}..{largest} leave the exact QPN8 range "
            f"{low}..{high}."
        )
    _prepare_fp8_qpn8_linear(
        layer, weight, _upcast_e8m0_to_fp32(exponents).contiguous()
    )


def _prepare_fp8_qpn8_linear(
    layer: torch.nn.Module, weight: torch.Tensor, scales: torch.Tensor
) -> None:
    """Pack ``[N, K]`` fp8-e4m3fn codes with FP32 row ``[N, 1]`` or row-group
    ``[N, K/32]`` scales and attach the QPN8 state to ``layer``."""
    if not hasattr(torch.ops._C, "fp8_qpn8_prepare_sm70"):
        raise RuntimeError(
            "The FP8 QPN8 path requires a build with CUDA arch 7.0 and "
            "the SM70 TurboMind FP8 extension."
        )
    from vllm import _sm70_ops as sm70_ops

    n, k = (int(dim) for dim in weight.shape)
    reason = fp8_qpn8_shape_reason(n, k)
    if reason is not None:
        raise RuntimeError(f"{reason}.")
    codes, group_scales = sm70_ops.fp8_qpn8_prepare_sm70(weight.contiguous(), scales)
    layer.register_buffer("_sm70_turing_fp8_packed_codes", codes, persistent=False)
    layer.register_buffer(
        "_sm70_turing_fp8_packed_scales", group_scales, persistent=False
    )
    split_k, accumulator_chains, prefetch_codes = fp8_qpn8_launch_config(k)
    setattr(
        layer,
        FP8_QPN8_STATE_ATTR,
        FP8QPN8LinearState(
            codes,
            group_scales,
            n,
            split_k,
            fp8_qpn8_occupancy_split_k(k, n, split_k, codes.device),
            accumulator_chains,
            prefetch_codes,
            sm75_mma=(
                scales.shape == (n, k // 32)
                and n % 128 == 0
                and k % 128 == 0
                and torch.cuda.get_device_capability(weight.device) == (7, 5)
            ),
        ),
    )


def has_prepared_fp8_qpn8_linear(layer: torch.nn.Module) -> bool:
    return getattr(layer, FP8_QPN8_STATE_ATTR, None) is not None


def apply_prepared_fp8_qpn8_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    state = getattr(layer, FP8_QPN8_STATE_ATTR)
    if x.dtype != torch.float16:
        raise RuntimeError(
            f"The Turing FP8 QPN8 path requires float16 activations, got {x.dtype}."
        )
    reshaped_x = x.reshape(-1, x.shape[-1])
    if reshaped_x.stride(-1) != 1:
        reshaped_x = reshaped_x.contiguous()
    out = torch.ops.vllm.turing_fp8_qpn8_linear(
        reshaped_x,
        state.codes,
        state.group_scales,
        state.output_size,
        state.split_k,
        state.decode_split_k,
        state.accumulator_chains,
        state.prefetch_codes,
        state.sm75_mma,
    )
    if bias is not None:
        out.add_(bias)
    return out.reshape(x.shape[:-1] + (state.output_size,))


def get_nvfp4_qpn4_dense_workspace(
    weight: torch.Tensor, *, temporary: bool = False
) -> torch.Tensor | None:
    """Admit the bounded workspace, optionally without retaining an allocation.

    Temporary admission uses the same bound as resident admission. The caller
    must drop the probe before preparing weights; neither pool nor layer owns it.
    """
    elements = max(NVFP4_QPN4_DENSE_WORKSPACE_ELEMENTS, weight.numel() * 2)
    if not temporary:
        # Share the unified FP16 linear prefill dense workspace with FP8 QPN8
        # and NVFP4 native routes instead of retaining a second 85-170 MiB
        # buffer per device (all linear layers execute serially on the model stream).
        from vllm.model_executor.kernels.linear.qpn.fp8 import (
            _get_sm70_fp8_prefill_exact_dense_workspace,
        )

        shared = _get_sm70_fp8_prefill_exact_dense_workspace(
            weight, min_elements=elements
        )
        if shared is not None:
            return shared
        device_index = weight.device.index
        if device_index is None:
            device_index = torch.accelerator.current_device_index()
        cache_key = (device_index, torch.float16, elements)
        pool = workspace_pool(
            "_nvfp4_qpn4_dense_workspaces", _nvfp4_qpn4_dense_workspaces
        )
        workspace = pool.get(cache_key)
        if workspace is not None:
            return workspace
    try:
        workspace = torch.empty(
            (elements,),
            dtype=torch.float16,
            device=weight.device,
        )
    except torch.OutOfMemoryError:
        return None
    if not temporary:
        pool[cache_key] = workspace
    return workspace


def prepare_nvfp4_qpn4_linear(
    layer: torch.nn.Module,
    workspace: torch.Tensor | None,
    gated_silu: bool,
) -> None:
    """Replace one accepted NVFP4 dense weight with memory-neutral QPN4."""
    from vllm import _sm70_ops as sm70_ops

    qweight = unpack_mxfp4_weight(layer.weight.data)
    use_scale_code = gated_silu or format_option("nvfp4", "down_scale_code")
    global_scale = 0.0
    if use_scale_code:
        global_scale = float(layer.weight_global_scale.detach().float().item())
        raw_scale_codes = layer.weight_scale.data.t().contiguous()
        packed_weight, packed_scales = sm70_ops.nvfp4_qpn4_prepare_scale_code_sm70(
            qweight, raw_scale_codes
        )
    else:
        fp16_scales = (
            (
                layer.weight_scale.data.t().to(torch.float32)
                * layer.weight_global_scale.to(torch.float32)
            )
            .to(torch.float16)
            .contiguous()
        )
        packed_weight, packed_scales = sm70_ops.nvfp4_qpn4_prepare_sm70(
            qweight, fp16_scales
        )
    if workspace is not None:
        register_layer_workspace(layer, workspace, family="nvfp4")
    _store_state(
        layer,
        packed_weight,
        packed_scales,
        None,
        NVFP4_GROUP_SIZE,
        qweight.size(1),
        "nvfp4_qpn4",
        gated_silu=gated_silu,
        global_scale=global_scale,
        use_scale_code=use_scale_code,
        qpn4_lazy_dense_workspace=workspace is None,
    )


def apply_prepared_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.sm70_provider import apply_prepared

    return apply_prepared(
        getattr(layer, STATE_ATTR), x, bias, getattr(layer, "prefix", "")
    )


def apply_prepared_fused_silu_and_mul(
    layer: torch.nn.Module,
    x: torch.Tensor,
) -> torch.Tensor | None:
    from vllm.model_executor.kernels.linear.sm70_provider import apply_prepared

    state = getattr(layer, STATE_ATTR, None)
    if state is None:
        return None
    return apply_prepared(state, x, None, getattr(layer, "prefix", ""), gated=True)


def should_prepare_channel_qpn8_batch_tm(
    linear_policy,
    *,
    platform=None,
) -> bool:
    active_platform = current_platform if platform is None else platform
    batch_prescaled_explicit = bool(
        linear_policy.batch_prescaled
        and linear_policy.sources.get("batch_prescaled") != "default"
    )
    native_only = bool(
        use_native_qpn_layouts(allow_large_batches=True)
        and active_platform.is_device_capability(70)
        and not batch_prescaled_explicit
    )
    return bool(use_batched_gemm_layouts() and not native_only)


def attach_channel_qpn8_prefill_workspace(
    layer: torch.nn.Module,
    workspace: torch.Tensor,
) -> None:
    layer.sm70_fp8_prefill_exact_dense_workspace_ptr = workspace.data_ptr()
    if getattr(layer, "prefix", ""):
        from vllm.model_executor.layers.quantization.utils import (
            sm70_layer_workspaces,
        )

        if (
            sm70_layer_workspaces._engine_workspace_registry() is not None
            or layer.prefix not in sm70_layer_workspaces._layer_workspaces
        ):
            sm70_layer_workspaces.register_layer_workspace(
                layer, workspace, family="fp8"
            )
