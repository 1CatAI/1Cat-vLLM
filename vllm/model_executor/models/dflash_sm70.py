# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Range-preserving BF16 arithmetic for DFlash2 drafts on SM70.

The checkpoint was trained with BF16 activations, but Volta executes its dense
GEMMs in FP16. These kernels retain FP16 Tensor Core transport while preserving
BF16 residual range and rounding at the model's trained rounding points.

Adapted from haohervchb/sglang-V100@5526ef1c6a82.
"""

from __future__ import annotations

import weakref

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

DFLASH_SM70_GATE_UP_INPUT_SCALE = 32.0
DFLASH_SM70_WIDE_OUTPUT_SCALE = 256.0

if hasattr(torch.ops._C, "sm70_dflash_rmsnorm_out"):

    @torch.library.register_fake("_C::sm70_dflash_rmsnorm_out")
    def _sm70_dflash_rmsnorm_out_fake(
        output, residual_output, x, residual, weight, eps, residual_scale, has_residual
    ):
        return None


if hasattr(torch.ops._C, "sm70_dflash_silu_and_mul_out"):

    @torch.library.register_fake("_C::sm70_dflash_silu_and_mul_out")
    def _sm70_dflash_silu_and_mul_out_fake(
        output, output_scales, gate_up, gate_up_scale
    ):
        return None


if hasattr(torch.ops._C, "sm70_dflash2_gate_up_silu_out"):

    @torch.library.register_fake("_C::sm70_dflash2_gate_up_silu_out")
    def _sm70_dflash2_gate_up_silu_out_fake(
        output, output_scales, x, gate_up_weight, inv_input_scale, gate_up_scale
    ):
        return None


if hasattr(torch.ops._C, "sm70_dflash_layered_rmsnorm_out"):

    @torch.library.register_fake("_C::sm70_dflash_layered_rmsnorm_out")
    def _sm70_dflash_layered_rmsnorm_out_fake(output, input, weight, eps):
        return None


if hasattr(torch.ops._C, "sm70_dflash_grouped_conv_out"):

    @torch.library.register_fake("_C::sm70_dflash_grouped_conv_out")
    def _sm70_dflash_grouped_conv_out_fake(
        out,
        hidden_states,
        delta,
        base,
        block_size,
        num_groups,
        group_size,
        taps,
        output_scale,
        in_row_scales,
        in_residual_scale,
    ):
        return None


@triton.jit
def _round_fp32_to_bf16_rne(value):
    """Round FP32 to BF16 RNE and keep the result represented as FP32."""
    bits = value.to(tl.uint32, bitcast=True)
    rounded_bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def _dflash_silu_and_mul_sm70_kernel(
    output_ptr,
    output_scales_ptr,
    gate_up_ptr,
    n_cols: tl.constexpr,
    gate_up_scale: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    input_offsets = row * 2 * n_cols + offsets
    output_offsets = row * n_cols + offsets

    gate = tl.load(gate_up_ptr + input_offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + input_offsets + n_cols, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = _round_fp32_to_bf16_rne(gate * gate_up_scale)
    up = _round_fp32_to_bf16_rne(up * gate_up_scale)
    activated_gate = _round_fp32_to_bf16_rne(gate * tl.sigmoid(gate))
    output = _round_fp32_to_bf16_rne(activated_gate * up)

    # A per-row power-of-two divisor retains exact transport scaling.
    max_abs = tl.max(tl.abs(output), axis=0)
    output_scale = tl.maximum(max_abs / 32752.0, 1.0)
    output_scale = tl.exp2(tl.ceil(tl.log2(output_scale)))
    tl.store(output_scales_ptr + row, output_scale)
    tl.store(output_ptr + output_offsets, output / output_scale, mask=mask)


@triton.jit
def _dflash_scale_output_sm70_kernel(
    output_ptr,
    row_scales_ptr,
    n_cols: tl.constexpr,
    residual_scale: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_offsets = row * n_cols + offsets
    value = tl.load(output_ptr + row_offsets, mask=mask, other=0.0).to(tl.float32)
    row_scale = tl.load(row_scales_ptr + row).to(tl.float32)
    tl.store(
        output_ptr + row_offsets,
        value * (row_scale / residual_scale),
        mask=mask,
    )


@triton.jit
def _dflash_rmsnorm_sm70_kernel(
    output_ptr,
    residual_output_ptr,
    x_ptr,
    residual_ptr,
    weight_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    residual_scale: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_offsets = row * n_cols + offsets

    value = tl.load(x_ptr + row_offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        residual = tl.load(residual_ptr + row_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        value = _round_fp32_to_bf16_rne(value * residual_scale + residual)
        tl.store(residual_output_ptr + row_offsets, value, mask=mask)

    variance = tl.sum(value * value, axis=0) / n_cols
    normalized = value * tl.rsqrt(variance + eps)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = _round_fp32_to_bf16_rne(weight)
    output = _round_fp32_to_bf16_rne(normalized * weight)
    tl.store(output_ptr + row_offsets, output, mask=mask)


@triton.jit
def _dflash_layered_rmsnorm_sm70_kernel(
    output_ptr,
    input_ptr,
    weight_ptr,
    rows_per_layer,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    VEC_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """RMSNorm with one independent weight row per leading layer."""
    row = tl.program_id(0).to(tl.int64)
    layer = row // rows_per_layer
    lanes = tl.arange(0, BLOCK_SIZE)
    row_base = row * n_cols
    weight_base = layer * n_cols

    # Mirror vLLM's CUDA RMSNorm reduction: each lane accumulates one aligned
    # 16-byte vector, then the lane partials are reduced. Besides preserving
    # its rounding topology, this uses only 16 lanes for a 128-wide FP16 head.
    variance = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for item in tl.static_range(0, VEC_SIZE):
        offsets = lanes * VEC_SIZE + item
        mask = offsets < n_cols
        value = tl.load(input_ptr + row_base + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        variance += value * value
    variance = tl.sum(variance, axis=0) / n_cols
    inv_rms = tl.rsqrt(variance + eps)
    for item in tl.static_range(0, VEC_SIZE):
        offsets = lanes * VEC_SIZE + item
        mask = offsets < n_cols
        value = tl.load(input_ptr + row_base + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        layer_weight = tl.load(
            weight_ptr + weight_base + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        tl.store(
            output_ptr + row_base + offsets,
            value * inv_rms * layer_weight,
            mask=mask,
        )


def _num_warps(n_cols: int) -> int:
    return max(min(triton.next_power_of_2(triton.cdiv(n_cols, 256)), 16), 4)


def _silu_and_mul_reference(
    gate_up: torch.Tensor, gate_up_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = (gate * gate_up_scale).to(torch.bfloat16).float()
    up = (up * gate_up_scale).to(torch.bfloat16).float()
    activated = (gate * torch.sigmoid(gate)).to(torch.bfloat16).float()
    output = (activated * up).to(torch.bfloat16).float()
    max_abs = output.abs().amax(dim=-1)
    row_scales = torch.maximum(max_abs / 32752.0, torch.ones_like(max_abs))
    row_scales = torch.pow(2.0, torch.ceil(torch.log2(row_scales)))
    return (output / row_scales.unsqueeze(-1)).to(gate_up.dtype), row_scales


def dflash_silu_and_mul_sm70(
    gate_up: torch.Tensor,
    gate_up_scale: float = DFLASH_SM70_GATE_UP_INPUT_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    if gate_up.ndim < 2 or gate_up.shape[-1] % 2:
        raise ValueError(
            "DFlash SM70 SwiGLU expects [..., 2 * intermediate_size], "
            f"got {tuple(gate_up.shape)}."
        )
    if gate_up_scale <= 0:
        raise ValueError(f"gate_up_scale must be positive, got {gate_up_scale}.")
    if not gate_up.is_cuda:
        return _silu_and_mul_reference(gate_up, gate_up_scale)
    if gate_up.dtype != torch.float16:
        raise ValueError(
            f"DFlash SM70 SwiGLU requires FP16 CUDA transport, got {gate_up.dtype}."
        )
    if not gate_up.is_contiguous():
        gate_up = gate_up.contiguous()

    n_cols = gate_up.shape[-1] // 2
    n_rows = gate_up.numel() // (2 * n_cols)
    output = torch.empty(
        (*gate_up.shape[:-1], n_cols),
        dtype=gate_up.dtype,
        device=gate_up.device,
    )
    output_scales = torch.empty(n_rows, dtype=torch.float32, device=gate_up.device)
    if (
        n_cols % 8 == 0
        and n_cols <= 8192
        and hasattr(torch.ops._C, "sm70_dflash_silu_and_mul_out")
    ):
        torch.ops._C.sm70_dflash_silu_and_mul_out(
            output, output_scales, gate_up, float(gate_up_scale)
        )
        return output, output_scales
    block_size = triton.next_power_of_2(n_cols)
    _dflash_silu_and_mul_sm70_kernel[(n_rows,)](
        output,
        output_scales,
        gate_up,
        n_cols=n_cols,
        gate_up_scale=gate_up_scale,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps(n_cols),
    )
    return output, output_scales


def dflash_scale_output_sm70(
    output: torch.Tensor,
    row_scales: torch.Tensor,
    residual_scale: float = DFLASH_SM70_WIDE_OUTPUT_SCALE,
) -> torch.Tensor:
    if output.ndim < 2:
        raise ValueError(f"DFlash SM70 output must have ndim >= 2, got {output.ndim}.")
    if residual_scale <= 0:
        raise ValueError(f"residual_scale must be positive, got {residual_scale}.")
    n_cols = output.shape[-1]
    n_rows = output.numel() // n_cols
    if row_scales.numel() != n_rows:
        raise ValueError(
            f"DFlash SM70 row-scale mismatch: rows={n_rows}, "
            f"scales={row_scales.numel()}."
        )
    if not output.is_cuda:
        return (output.float() * (row_scales.reshape(-1, 1) / residual_scale)).to(
            output.dtype
        )
    if output.dtype != torch.float16 or not output.is_contiguous():
        raise ValueError("DFlash SM70 W2 scaling requires contiguous CUDA FP16 output.")
    block_size = triton.next_power_of_2(n_cols)
    _dflash_scale_output_sm70_kernel[(n_rows,)](
        output,
        row_scales,
        n_cols=n_cols,
        residual_scale=residual_scale,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps(n_cols),
    )
    return output


def dflash_layered_rms_norm_sm70(
    input_: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Normalize ``[layers, ..., hidden]`` with one launch on SM70.

    The stable vLLM RMSNorm ABI only learned two-dimensional grouped weights
    recently. Older installed extensions silently reuse weight row zero for
    every layer, which destroys DFlash context K accuracy. This kernel keeps
    the grouped fast path independent of the installed extension version.
    """
    if input_.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            "DFlash layered RMSNorm expects [layers, ..., hidden] input and "
            f"[layers, hidden] weight, got {tuple(input_.shape)} and "
            f"{tuple(weight.shape)}."
        )
    if input_.shape[0] != weight.shape[0] or input_.shape[-1] != weight.shape[1]:
        raise ValueError(
            "DFlash layered RMSNorm shape mismatch: "
            f"input={tuple(input_.shape)}, weight={tuple(weight.shape)}."
        )
    if input_.dtype != weight.dtype:
        raise ValueError(
            "DFlash layered RMSNorm requires matching input and weight dtypes, "
            f"got {input_.dtype} and {weight.dtype}."
        )

    if not input_.is_cuda:
        normalized = input_.float() * torch.rsqrt(
            input_.float().square().mean(dim=-1, keepdim=True) + eps
        )
        weight_view = weight.view(
            weight.shape[0], *([1] * (input_.ndim - 2)), weight.shape[1]
        )
        return (normalized * weight_view.float()).to(input_.dtype)

    if input_.dtype != torch.float16:
        raise ValueError(
            "DFlash SM70 layered RMSNorm requires FP16 CUDA transport, "
            f"got {input_.dtype}."
        )
    if not input_.is_contiguous():
        input_ = input_.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    n_cols = input_.shape[-1]
    num_layers = input_.shape[0]
    n_rows = input_.numel() // n_cols
    rows_per_layer = n_rows // num_layers
    output = torch.empty_like(input_)
    if n_cols == 128 and hasattr(torch.ops._C, "sm70_dflash_layered_rmsnorm_out"):
        torch.ops._C.sm70_dflash_layered_rmsnorm_out(output, input_, weight, float(eps))
        return output
    vec_size = 8
    while n_cols % vec_size:
        vec_size //= 2
    block_size = triton.next_power_of_2(triton.cdiv(n_cols, vec_size))
    num_warps = max(min(triton.cdiv(block_size, 32), 8), 1)
    _dflash_layered_rmsnorm_sm70_kernel[(n_rows,)](
        output,
        input_,
        weight,
        rows_per_layer,
        n_cols=n_cols,
        eps=eps,
        VEC_SIZE=vec_size,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return output


class DFlashSM70RMSNorm(nn.Module):
    """RMSNorm with FP32 residual transport and explicit BF16 RNE."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        dtype: torch.dtype,
        residual_scale: float = DFLASH_SM70_WIDE_OUTPUT_SCALE,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.residual_scale = residual_scale
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))

    def _reference(
        self, x: torch.Tensor, residual: torch.Tensor | None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        value = x.float()
        residual_output = None
        if residual is not None:
            value = (
                (value * self.residual_scale + residual.float())
                .to(torch.bfloat16)
                .float()
            )
            residual_output = value
        variance = value.square().mean(dim=-1, keepdim=True)
        normalized = value * torch.rsqrt(variance + self.variance_epsilon)
        weight = self.weight.float().to(torch.bfloat16).float()
        output = (normalized * weight).to(torch.bfloat16).to(orig_dtype)
        if residual_output is None:
            return output
        return output, residual_output

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not x.is_cuda:
            return self._reference(x, residual)
        if x.dtype != torch.float16:
            raise ValueError(
                f"DFlash SM70 RMSNorm requires FP16 CUDA transport, got {x.dtype}."
            )
        if not x.is_contiguous():
            x = x.contiguous()
        if residual is not None and not residual.is_contiguous():
            residual = residual.contiguous()

        n_rows = x.numel() // self.hidden_size
        output = torch.empty_like(x)
        has_residual = residual is not None
        residual_output = (
            torch.empty_like(x, dtype=torch.float32)
            if has_residual
            else x.new_empty((0,), dtype=torch.float32)
        )
        residual_ptr = residual if residual is not None else x
        if (
            self.hidden_size % 8 == 0
            and self.hidden_size <= 6144
            and hasattr(torch.ops._C, "sm70_dflash_rmsnorm_out")
        ):
            torch.ops._C.sm70_dflash_rmsnorm_out(
                output,
                residual_output,
                x,
                residual_ptr,
                self.weight,
                float(self.variance_epsilon),
                float(self.residual_scale),
                has_residual,
            )
        else:
            block_size = triton.next_power_of_2(self.hidden_size)
            _dflash_rmsnorm_sm70_kernel[(n_rows,)](
                output,
                residual_output,
                x,
                residual_ptr,
                self.weight,
                n_cols=self.hidden_size,
                eps=self.variance_epsilon,
                residual_scale=self.residual_scale,
                HAS_RESIDUAL=has_residual,
                BLOCK_SIZE=block_size,
                num_warps=_num_warps(self.hidden_size),
            )
        if has_residual:
            return output, residual_output
        return output


_MLP_GATE_UP_LAYERS: dict[str, weakref.ReferenceType[nn.Module]] = {}


def _dflash2_mlp_gate_up_silu_op(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    layer_key: str,
    pre_scaled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    if (
        x.ndim == 2
        and 9 <= rows <= 64
        and x.is_cuda
        and x.dtype == torch.float16
        and gate_up_weight.dtype == torch.float16
        and (x.shape[1] % 64 == 0)
        and ((gate_up_weight.shape[0] // 2) % 32 == 0)
        and ((gate_up_weight.shape[0] // 2) <= 8192)
        and hasattr(torch.ops._C, "sm70_dflash2_gate_up_silu_out")
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        inter = gate_up_weight.shape[0] // 2
        out = x_c.new_empty((rows, inter))
        scales = x_c.new_empty((rows,), dtype=torch.float32)
        inv_in = 1.0 if pre_scaled else (1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE)
        torch.ops._C.sm70_dflash2_gate_up_silu_out(
            out,
            scales,
            x_c,
            gate_up_weight,
            float(inv_in),
            float(DFLASH_SM70_GATE_UP_INPUT_SCALE),
        )
        return out, scales
    inp = x if pre_scaled else (x / DFLASH_SM70_GATE_UP_INPUT_SCALE)
    ref = _MLP_GATE_UP_LAYERS.get(layer_key)
    gu = ref() if ref is not None else None
    if gu is not None:
        gate_up, _ = gu(inp)
    else:
        x_2d = inp.reshape(-1, inp.shape[-1])
        gate_up = torch.mm(x_2d, gate_up_weight.t()).view(
            *inp.shape[:-1], gate_up_weight.shape[0]
        )
    return dflash_silu_and_mul_sm70(gate_up)


def _dflash2_mlp_gate_up_silu_fake(
    x: torch.Tensor,
    gate_up_weight: torch.Tensor,
    layer_key: str,
    pre_scaled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del layer_key, pre_scaled
    inter = gate_up_weight.shape[0] // 2
    rows = x.numel() // x.shape[-1]
    return (
        x.new_empty((*x.shape[:-1], inter)),
        x.new_empty((rows,), dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="sm70_dflash2_mlp_gate_up_silu",
    op_func=_dflash2_mlp_gate_up_silu_op,
    fake_impl=_dflash2_mlp_gate_up_silu_fake,
)


class DFlashSM70MLP(nn.Module):
    """Wrap the official Qwen MLP with overflow-safe BF16-equivalent math."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self._sm70_layer_key = str(id(self))
        _MLP_GATE_UP_LAYERS[self._sm70_layer_key] = weakref.ref(
            self.gate_up_proj,
            lambda _r, k=self._sm70_layer_key: _MLP_GATE_UP_LAYERS.pop(k, None),
        )

    def _gate_up_and_silu(
        self, x: torch.Tensor, *, pre_scaled: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gu = self.gate_up_proj
        if (
            x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.float16
            and not envs.VLLM_BATCH_INVARIANT
            and getattr(gu, "bias", None) is None
            and isinstance(getattr(gu, "quant_method", None), UnquantizedLinearMethod)
            and gu.weight.dtype == torch.float16
            and gu.weight.ndim == 2
            and gu.weight.shape[1] == x.shape[1]
            and hasattr(torch.ops._C, "sm70_dflash2_gate_up_silu_out")
            and current_platform.is_device_capability(70, device_id=x.device.index)
        ):
            if not torch.compiler.is_compiling() and x.shape[0] <= 8:
                inp = x if pre_scaled else (x / DFLASH_SM70_GATE_UP_INPUT_SCALE)
                gate_up, _ = gu(inp)
                return dflash_silu_and_mul_sm70(gate_up)
            return torch.ops.vllm.sm70_dflash2_mlp_gate_up_silu(
                x, gu.weight, self._sm70_layer_key, bool(pre_scaled)
            )
        inp = x if pre_scaled else (x / DFLASH_SM70_GATE_UP_INPUT_SCALE)
        gate_up, _ = gu(inp)
        return dflash_silu_and_mul_sm70(gate_up)

    def forward_unscaled(
        self, x: torch.Tensor, *, pre_scaled: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, row_scales = self._gate_up_and_silu(x, pre_scaled=pre_scaled)
        x, _ = self.down_proj(x)
        return x, row_scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, row_scales = self.forward_unscaled(x, pre_scaled=False)
        return dflash_scale_output_sm70(x, row_scales)
