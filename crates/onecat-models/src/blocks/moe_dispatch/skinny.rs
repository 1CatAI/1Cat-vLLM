// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unified Single-Pass SM70 Skinny MoE Pipeline (M = 1..=512, zero unsafe).
// Covers FP8 QPN8 and NVFP4 (VEC4/QPN2) across Qwen4-35B (H=2048, I in {128,256,512}, E=256, K=8)
// and Flash-Next 123B (H=2560, I=160, E=512, K=10) with zero 2x64 double-read chunking.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatMoeRouterPlanDesc, OnecatMoeSkinnyNvfp4W2Desc,
    OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatStream,
};

/// Shared single-pass (`M = 1..=512`) Skinny MoE execution buffers and dimensions.
#[derive(Debug, Clone, Copy)]
pub struct SkinnyMoeCommonArgs {
    pub x: DevicePtr,
    /// Packed router weight (`[H/8, E, 8]` for flagship `H=2048, E=256`) or raw FP16 `[E, H]`.
    pub rw_packed: DevicePtr,
    /// Packed shared gate+up weight (`[2*I_sh, H]` in 32-row HMMA tiles for flagship `I_sh in {128,256,512}`) or raw FP16 `[2*I_sh, H]`.
    pub sw_packed: DevicePtr,
    /// `[num_tokens, num_experts]` FP16 router logits buffer (used when `M >= 9` or non-flagship).
    pub router_logits: DeviceMutPtr,
    /// `[num_tokens, shared_inter]` FP16 shared-expert SwiGLU activations.
    pub shared_act: DeviceMutPtr,
    /// `[hidden_size, shared_inter]` FP16 shared-expert down weight.
    pub shared_down_w: DevicePtr,
    /// `[1, hidden_size]` FP16 shared-expert gate weight.
    pub shared_gate_w: DevicePtr,
    /// `[num_tokens, top_k]` FP32 routing weights output/input.
    pub expert_weights: DeviceMutPtr,
    /// `[num_tokens * top_k]` int32 CSR slot permutation.
    pub perm: DeviceMutPtr,
    /// `[num_experts]` int32 active expert IDs.
    pub gids: DeviceMutPtr,
    /// `[num_experts + 1]` int32 CSR expert slot offsets.
    pub goff: DeviceMutPtr,
    /// `[num_tokens * top_k, inter_size]` FP16 intermediate SwiGLU slots.
    pub inter_slots: DeviceMutPtr,
    /// `[num_tokens, hidden_size]` FP16 output buffer.
    pub output: DeviceMutPtr,
    /// Caller scratch workspace for zero-atomic W2 (`M > 8`, needs `M * top_k * H * 2` bytes).
    pub workspace: DeviceMutPtr,
    pub workspace_bytes: usize,
    /// Optional TP4 P2P-LL handle for DirectHcxPush (`M <= 64`, flagship shape only).
    pub p2p_ll_handle: *mut c_void,
    pub num_tokens: i32,
    pub num_experts: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub shared_inter: i32,
    pub top_k: i32,
    pub swiglu_limit: f32,
}

/// Prepacked FP8 QPN8 weights for single-pass Skinny MoE.
#[derive(Debug, Clone, Copy)]
pub struct SkinnyMoeFp8Weights {
    pub w13_qcodes: DevicePtr,
    pub w13_scales_f16: DevicePtr,
    pub w2_qcodes: DevicePtr,
    pub w2_scales_f16: DevicePtr,
}

/// Prepacked NVFP4 QPN2/VEC4 weights for single-pass Skinny MoE.
#[derive(Debug, Clone, Copy)]
pub struct SkinnyMoeNvfp4Weights {
    pub w13_qcodes: DevicePtr,
    pub w13_qscales: DevicePtr,
    pub w13_gscales: DevicePtr,
    pub w13_global_scale_host: f32,
    pub w2_qcodes: DevicePtr,
    pub w2_qscales: DevicePtr,
    pub w2_gscales: DevicePtr,
    pub w2_global_scale_host: f32,
    pub vec4_interleaved: bool,
}

#[inline]
fn run_router_plan_shared_up(args: &SkinnyMoeCommonArgs, stream: OnecatStream) -> Result<()> {
    let is_flagship = args.hidden_size == 2048
        && args.num_experts == 256
        && matches!(args.shared_inter, 128 | 256 | 512)
        && args.top_k == 8;
    let router_out = if is_flagship && args.num_tokens <= 8 {
        ptr::null_mut()
    } else {
        args.router_logits.as_mut_ptr()
    };
    ops_moe::moe_router_plan_shared_up(
        &OnecatMoeRouterPlanDesc {
            x: args.x.as_ptr(),
            rw_packed: args.rw_packed.as_ptr(),
            sw_packed: args.sw_packed.as_ptr(),
            router_out,
            shared_out: args.shared_act.as_mut_ptr(),
            weights: args.expert_weights.as_typed_mut_ptr::<f32>(),
            perm: args.perm.as_typed_mut_ptr::<i32>(),
            gids: args.gids.as_typed_mut_ptr::<i32>(),
            goff: args.goff.as_typed_mut_ptr::<i32>(),
            num_tokens: args.num_tokens,
            num_experts: args.num_experts,
            hidden_size: args.hidden_size,
            shared_inter: args.shared_inter,
            top_k: args.top_k,
        },
        stream,
    )
}

/// Executes single-pass (`M = 1..=512`) FP8 QPN8 Skinny MoE:
/// fused router+plan+shared_up -> W13+SwiGLU -> workspace-backed W2+shared_down (+optional HCX push).
pub fn run_skinny_fp8_single_pass(
    w: &SkinnyMoeFp8Weights,
    args: &SkinnyMoeCommonArgs,
    direct_hcx_push: bool,
    stream: OnecatStream,
) -> Result<()> {
    if args.num_tokens <= 0 {
        return Ok(());
    }
    run_router_plan_shared_up(args, stream)?;
    ops_moe::moe_skinny_fp8_w13_silu(
        &OnecatMoeSkinnyW13Desc {
            x: args.x.as_ptr(),
            w13_qcodes: w.w13_qcodes.as_ptr(),
            w13_scales_f16: w.w13_scales_f16.as_ptr(),
            perm: args.perm.as_const().as_typed_ptr::<i32>(),
            gids: args.gids.as_const().as_typed_ptr::<i32>(),
            goff: args.goff.as_const().as_typed_ptr::<i32>(),
            inter_slots: args.inter_slots.as_mut_ptr(),
            num_tokens: args.num_tokens,
            num_experts: args.num_experts,
            hidden_size: args.hidden_size,
            inter_size: args.inter_size,
            top_k: args.top_k,
            swiglu_limit: args.swiglu_limit,
        },
        stream,
    )?;
    let w2_desc = OnecatMoeSkinnyW2Desc {
        p2p_ll_handle: if direct_hcx_push {
            args.p2p_ll_handle
        } else {
            ptr::null_mut()
        },
        inter_slots: args.inter_slots.as_const().as_ptr(),
        w2_qcodes: w.w2_qcodes.as_ptr(),
        w2_scales_f16: w.w2_scales_f16.as_ptr(),
        topk_weights: args.expert_weights.as_const().as_typed_ptr::<f32>(),
        perm: args.perm.as_const().as_typed_ptr::<i32>(),
        gids: args.gids.as_const().as_typed_ptr::<i32>(),
        goff: args.goff.as_const().as_typed_ptr::<i32>(),
        hidden_x: args.x.as_ptr(),
        shared_act: args.shared_act.as_const().as_ptr(),
        shared_down_w: args.shared_down_w.as_ptr(),
        shared_gate_w: args.shared_gate_w.as_ptr(),
        output: args.output.as_mut_ptr(),
        workspace: args.workspace.as_mut_ptr(),
        workspace_bytes: args.workspace_bytes,
        num_tokens: args.num_tokens,
        hidden_size: args.hidden_size,
        inter_size: args.inter_size,
        top_k: args.top_k,
        num_experts: args.num_experts,
    };
    if direct_hcx_push && !args.p2p_ll_handle.is_null() {
        ops_moe::moe_skinny_fp8_w2_fused_hcx(&w2_desc, stream)
    } else {
        ops_moe::moe_skinny_fp8_w2_fused(&w2_desc, stream)
    }
}

/// Executes single-pass (`M = 1..=512`) NVFP4 VEC4/QPN2 Skinny MoE:
/// fused router+plan+shared_up -> W13+SwiGLU -> workspace-backed W2+shared_down (+optional HCX push).
pub fn run_skinny_nvfp4_single_pass(
    w: &SkinnyMoeNvfp4Weights,
    args: &SkinnyMoeCommonArgs,
    direct_hcx_push: bool,
    stream: OnecatStream,
) -> Result<()> {
    if args.num_tokens <= 0 {
        return Ok(());
    }
    run_router_plan_shared_up(args, stream)?;
    ops_moe::moe_skinny_nvfp4_w13_swiglu(
        &OnecatMoeSkinnyNvfp4W13Desc {
            x: args.x.as_ptr(),
            w13_qcodes: w.w13_qcodes.as_ptr(),
            w13_qscales: w.w13_qscales.as_ptr(),
            w13_gscales: w.w13_gscales.as_typed_ptr::<f32>(),
            w13_global_scale_host: w.w13_global_scale_host,
            perm: args.perm.as_const().as_typed_ptr::<i32>(),
            gids: args.gids.as_const().as_typed_ptr::<i32>(),
            goff: args.goff.as_const().as_typed_ptr::<i32>(),
            inter_slots: args.inter_slots.as_mut_ptr(),
            num_tokens: args.num_tokens,
            num_experts: args.num_experts,
            hidden_size: args.hidden_size,
            inter_size: args.inter_size,
            top_k: args.top_k,
            swiglu_limit: args.swiglu_limit,
            vec4_interleaved: w.vec4_interleaved,
        },
        stream,
    )?;
    ops_moe::moe_skinny_nvfp4_w2(
        &OnecatMoeSkinnyNvfp4W2Desc {
            p2p_ll_handle: if direct_hcx_push {
                args.p2p_ll_handle
            } else {
                ptr::null_mut()
            },
            inter_slots: args.inter_slots.as_const().as_ptr(),
            w2_qcodes: w.w2_qcodes.as_ptr(),
            w2_qscales: w.w2_qscales.as_ptr(),
            w2_gscales: w.w2_gscales.as_typed_ptr::<f32>(),
            w2_global_scale_host: w.w2_global_scale_host,
            topk_weights: args.expert_weights.as_const().as_typed_ptr::<f32>(),
            perm: args.perm.as_const().as_typed_ptr::<i32>(),
            gids: args.gids.as_const().as_typed_ptr::<i32>(),
            goff: args.goff.as_const().as_typed_ptr::<i32>(),
            hidden_x: args.x.as_ptr(),
            shared_act: args.shared_act.as_const().as_ptr(),
            shared_down_w: args.shared_down_w.as_ptr(),
            shared_gate_w: args.shared_gate_w.as_ptr(),
            output: args.output.as_mut_ptr(),
            workspace: args.workspace.as_mut_ptr(),
            workspace_bytes: args.workspace_bytes,
            num_tokens: args.num_tokens,
            hidden_size: args.hidden_size,
            inter_size: args.inter_size,
            top_k: args.top_k,
            num_experts: args.num_experts,
            vec4_packed: w.vec4_interleaved,
        },
        stream,
    )
}
