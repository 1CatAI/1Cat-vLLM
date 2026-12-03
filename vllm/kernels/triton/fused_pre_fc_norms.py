# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused dual-GemmaRMSNorm Triton kernels for MTP drafters (upstream vllm#67725)."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _gemma_rms_norm(x, w, eps, H: tl.constexpr):
    x_f32 = x.to(tl.float32)
    variance = tl.sum(x_f32 * x_f32, axis=0) / H
    rstd = tl.rsqrt(variance + eps)
    # Match GemmaRMSNorm / grouped_gemma_rmsnorm FMA lowering: y = y + y * w.
    y = x_f32 * rstd
    y += y * w.to(tl.float32)
    return y.to(x.dtype)


@triton.jit
def _fused_pre_fc_norms_kernel(
    embeds_ptr,
    embeds_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    out_ptr,
    out_stride,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    tok = tl.program_id(0)
    off = tl.arange(0, BLOCK_H)
    mask = off < H

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    e = tl.load(embeds_ptr + tok * embeds_stride + off, mask=mask, other=0.0)
    ew = tl.load(emb_w_ptr + off, mask=mask, other=0.0)
    h = tl.load(hidden_ptr + tok * hidden_stride + off, mask=mask, other=0.0)
    hw = tl.load(hid_w_ptr + off, mask=mask, other=0.0)

    e_normed = _gemma_rms_norm(e, ew, eps, H)
    h_normed = _gemma_rms_norm(h, hw, eps, H)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)
    tl.store(out_ptr + tok * out_stride + H + off, h_normed, mask=mask)


def _fused_pre_fc_norms_impl(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    assert inputs_embeds.dim() == 2 and inputs_embeds.stride(1) == 1
    assert hidden_states.dim() == 2 and hidden_states.stride(1) == 1
    assert inputs_embeds.shape == hidden_states.shape
    assert emb_weight.is_contiguous() and hid_weight.is_contiguous()

    n, h = inputs_embeds.shape
    out = torch.empty(n, 2 * h, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
    if n == 0:
        return out
    block_h = triton.next_power_of_2(h)
    pdl_fn = getattr(current_platform, "is_arch_support_pdl", None)
    use_pdl = bool(pdl_fn()) if callable(pdl_fn) else False
    _fused_pre_fc_norms_kernel[(n,)](
        inputs_embeds,
        inputs_embeds.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        out,
        out.stride(0),
        eps,
        H=h,
        BLOCK_H=block_h,
        launch_pdl=use_pdl,
        num_warps=max(4, min(32, block_h // 1024)),
    )
    return out


def _fused_pre_fc_norms_fake(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    n, h = inputs_embeds.shape
    return inputs_embeds.new_empty((n, 2 * h))


direct_register_custom_op(
    op_name="fused_pre_fc_norms",
    op_func=_fused_pre_fc_norms_impl,
    fake_impl=_fused_pre_fc_norms_fake,
)


def fused_pre_fc_norms(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse two equal-width GemmaRMSNorms + last-dim concat into one launch."""
    return torch.ops.vllm.fused_pre_fc_norms(
        inputs_embeds, hidden_states, emb_weight, hid_weight, eps
    )


@triton.jit
def _fused_pre_fc_norms_split_kernel(
    embeds_ptr,
    embeds_stride,
    hidden_ptr,
    hidden_stride,
    emb_w_ptr,
    hid_w_ptr,
    emb_out_ptr,
    emb_out_stride,
    hid_out_ptr,
    hid_out_stride,
    eps_emb,
    eps_hid,
    H_EMB: tl.constexpr,
    H_HID: tl.constexpr,
    BLOCK_EMB: tl.constexpr,
    BLOCK_HID: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    tok = tl.program_id(0)
    off_e = tl.arange(0, BLOCK_EMB)
    mask_e = off_e < H_EMB
    off_h = tl.arange(0, BLOCK_HID)
    mask_h = off_h < H_HID

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    e = tl.load(embeds_ptr + tok * embeds_stride + off_e, mask=mask_e, other=0.0)
    ew = tl.load(emb_w_ptr + off_e, mask=mask_e, other=0.0)
    h = tl.load(hidden_ptr + tok * hidden_stride + off_h, mask=mask_h, other=0.0)
    hw = tl.load(hid_w_ptr + off_h, mask=mask_h, other=0.0)

    e_normed = _gemma_rms_norm(e, ew, eps_emb, H_EMB)
    h_normed = _gemma_rms_norm(h, hw, eps_hid, H_HID)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    tl.store(emb_out_ptr + tok * emb_out_stride + off_e, e_normed, mask=mask_e)
    tl.store(hid_out_ptr + tok * hid_out_stride + off_h, h_normed, mask=mask_h)


def _fused_pre_fc_norms_split_impl(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps_emb: float,
    eps_hid: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs_embeds.stride(1) != 1:
        inputs_embeds = inputs_embeds.contiguous()
    if hidden_states.stride(1) != 1:
        hidden_states = hidden_states.contiguous()
    assert inputs_embeds.dim() == 2 and hidden_states.dim() == 2
    assert emb_weight.is_contiguous() and hid_weight.is_contiguous()

    n, h_emb = inputs_embeds.shape
    h_hid = hidden_states.shape[1]
    emb_out = torch.empty(
        n, h_emb, dtype=inputs_embeds.dtype, device=inputs_embeds.device
    )
    hid_out = torch.empty(
        n, h_hid, dtype=hidden_states.dtype, device=hidden_states.device
    )
    if n == 0:
        return emb_out, hid_out
    block_emb = triton.next_power_of_2(h_emb)
    block_hid = triton.next_power_of_2(h_hid)
    pdl_fn = getattr(current_platform, "is_arch_support_pdl", None)
    use_pdl = bool(pdl_fn()) if callable(pdl_fn) else False
    _fused_pre_fc_norms_split_kernel[(n,)](
        inputs_embeds,
        inputs_embeds.stride(0),
        hidden_states,
        hidden_states.stride(0),
        emb_weight,
        hid_weight,
        emb_out,
        emb_out.stride(0),
        hid_out,
        hid_out.stride(0),
        eps_emb,
        eps_hid,
        H_EMB=h_emb,
        H_HID=h_hid,
        BLOCK_EMB=block_emb,
        BLOCK_HID=block_hid,
        launch_pdl=use_pdl,
        num_warps=max(4, min(32, block_hid // 1024)),
    )
    return emb_out, hid_out


def _fused_pre_fc_norms_split_fake(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps_emb: float,
    eps_hid: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        inputs_embeds.new_empty(inputs_embeds.shape),
        hidden_states.new_empty(hidden_states.shape),
    )


direct_register_custom_op(
    op_name="fused_pre_fc_norms_split",
    op_func=_fused_pre_fc_norms_split_impl,
    fake_impl=_fused_pre_fc_norms_split_fake,
)


def fused_pre_fc_norms_split(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    emb_weight: torch.Tensor,
    hid_weight: torch.Tensor,
    eps_emb: float,
    eps_hid: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-width variant of ``fused_pre_fc_norms`` with separate contiguous outputs.

    Used by Qwen4Exp MTP where ``pre_fc_norm_embedding`` (width H) and
    ``pre_fc_norm_hidden`` (width hc_count * H) feed separate FC GEMMs, saving
    1-5 kernel launches per draft step while keeping exact FP32 accumulation.
    """
    return torch.ops.vllm.fused_pre_fc_norms_split(
        inputs_embeds,
        hidden_states,
        emb_weight,
        hid_weight,
        eps_emb,
        eps_emb if eps_hid is None else eps_hid,
    )
