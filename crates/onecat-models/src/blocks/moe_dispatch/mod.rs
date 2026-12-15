// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Polymorphic Zero-Unsafe MoE Expert Dispatch Block.
// Resolves and executes MoE expert weights across FP8-Block, NVFP4 (RAW/QPN2/VEC4),
// WNA16 (AWQ/GPTQ/W8A16), GGUF-Native (15 formats), FP16, and BF16 without `unsafe`.

pub mod skinny;

pub use skinny::{
    SkinnyMoeCommonArgs, SkinnyMoeFp8Weights, SkinnyMoeNvfp4Weights, run_skinny_fp8_single_pass,
    run_skinny_nvfp4_single_pass,
};

use anyhow::{Result, bail};
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGgmlType, OnecatMoeDenseDesc, OnecatMoeFusedDesc,
    OnecatMoeGgufDesc, OnecatMoeNvfp4GroupedDesc, OnecatMoeWna16Desc, OnecatQuantLayout,
    OnecatStream, Session,
};
use onecat_weights::WeightArena;

/// Polymorphic 3D MoE expert weights bound directly into the GPU `WeightArena`.
///
/// Expected canonical `.1cw` tensor prefix: e.g. `layers.{i}.mlp.experts`
/// (resolves `{prefix}.w13.*` and `{prefix}.w2.*`).
#[derive(Debug, Clone, Copy)]
pub enum MoeExperts {
    Fp8Block {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
    Nvfp4 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w13_global_scale: f32,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        w2_global_scale: f32,
        layout: OnecatQuantLayout,
        vec4_interleaved: bool,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
    Wna16 {
        w13_qweight: DevicePtr,
        w13_scales: DevicePtr,
        w13_qzeros: DevicePtr,
        w2_qweight: DevicePtr,
        w2_scales: DevicePtr,
        w2_qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
    GgufNative {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        w13_type: OnecatGgmlType,
        w2_type: OnecatGgmlType,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
    Fp16 {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
    Bf16 {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
    },
}

/// Runtime dispatch arguments for `MoeExperts::forward` / `forward_moe_experts`.
#[derive(Debug, Clone, Copy)]
pub struct MoeForwardArgs {
    /// `[num_tokens, hidden_size]` FP16 input activations.
    pub hidden_states: DevicePtr,
    /// `[num_tokens, top_k]` int32 routed expert IDs.
    pub expert_ids: DevicePtr,
    /// `[num_tokens, top_k]` FP32 routing weights.
    pub expert_weights: DevicePtr,
    /// `[num_tokens, hidden_size]` output buffer (FP16, or FP32 when `out_fp32` is true).
    pub output: DeviceMutPtr,
    /// Scratch workspace buffer.
    pub workspace: DeviceMutPtr,
    pub workspace_bytes: usize,
    pub num_tokens: i32,
    pub top_k: i32,
    /// SwiGLU clamp limit (`<= 0.0` disables clamping).
    pub swiglu_limit: f32,
    /// Optional `[num_tokens, hidden_size]` FP16 shared-expert output (used by NVFP4 grouped).
    pub shared_out: DevicePtr,
    /// Optional `[num_tokens]` FP16 shared-expert gate logits (null => ungated add).
    pub shared_gate_logits: DevicePtr,
    /// Emit FP32 output (supported on FP8Block, Fp16, and Bf16; rejected elsewhere).
    pub out_fp32: bool,
    /// Prefer FP8 128x128 cuBLAS-backed prefill kernel when `block_n == 128 && block_k == 128`.
    pub prefer_fp8_block128_prefill: bool,
}

impl Default for MoeForwardArgs {
    fn default() -> Self {
        Self {
            hidden_states: DevicePtr::null(),
            expert_ids: DevicePtr::null(),
            expert_weights: DevicePtr::null(),
            output: DeviceMutPtr::null(),
            workspace: DeviceMutPtr::null(),
            workspace_bytes: 0,
            num_tokens: 0,
            top_k: 0,
            swiglu_limit: 0.0,
            shared_out: DevicePtr::null(),
            shared_gate_logits: DevicePtr::null(),
            out_fp32: false,
            prefer_fp8_block128_prefill: true,
        }
    }
}

/// Dimensions of a resolved `MoeExperts` weight bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeExpertDims {
    pub num_experts: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
}

fn infer_wna16_dims_and_group(
    w13_shape: &[i64],
    w13_nbytes: u64,
    w13_quant_group_size: i32,
    s13_shape: &[i64],
    s2_shape: &[i64],
    s13_layout: OnecatQuantLayout,
    bits: i32,
) -> Result<(i32, i32, i32, i32)> {
    if w13_shape.len() != 3 {
        bail!("WNA16 MoE w13.qweight expected 3D shape, got {w13_shape:?}");
    }
    let e = w13_shape[0] as i32;
    let n2 = w13_shape[1] as i32;
    let k_raw = w13_shape[2] as i32;
    if e <= 0 || n2 <= 0 || n2 % 2 != 0 || k_raw <= 0 {
        bail!("invalid WNA16 MoE w13.qweight shape {w13_shape:?}");
    }
    let inter_size = n2 / 2;
    // Support both logical `[E, 2*I, H]` (canonical pack_wna16) and packed `[E, 2*I, H/2]`.
    let shape_elems = (e as u64)
        .saturating_mul(n2 as u64)
        .saturating_mul(k_raw as u64);
    let hidden_size = if bits == 4 && shape_elems == w13_nbytes {
        k_raw * 2
    } else {
        k_raw
    };
    let groups_of = |s: &[i64]| -> i32 {
        if s.len() == 3 {
            if s13_layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                s[1] as i32
            } else {
                s[2] as i32
            }
        } else {
            0
        }
    };
    let ng13 = groups_of(s13_shape);
    let ng2 = groups_of(s2_shape);
    let group_size = if w13_quant_group_size > 0 {
        w13_quant_group_size
    } else if ng13 == 1 && ng2 <= 1 {
        -1
    } else if ng13 > 1 && hidden_size % ng13 == 0 {
        hidden_size / ng13
    } else if ng2 > 1 && inter_size % ng2 == 0 {
        inter_size / ng2
    } else {
        128
    };
    Ok((e, hidden_size, inter_size, group_size))
}

fn infer_fp8_block_size(weight_dim: i64, scale_dim: i64) -> i32 {
    if weight_dim > 0 && scale_dim > 0 {
        // Handle padded ceil-div block counts (e.g. Flash-Next 2*I=320 with 3 blocks of 128).
        if (weight_dim + 127) / 128 == scale_dim {
            128
        } else if (weight_dim + 63) / 64 == scale_dim {
            64
        } else if (weight_dim + 31) / 32 == scale_dim {
            32
        } else {
            ((weight_dim / scale_dim).max(1)) as i32
        }
    } else {
        128
    }
}

impl MoeExperts {
    /// Returns `Some(MoeExperts)` when `arena` contains any recognized `{prefix}.w13.*` bundle.
    pub fn resolve_opt(arena: &WeightArena, prefix: &str) -> Option<Self> {
        if arena.has(&format!("{prefix}.w13.qweight"))
            || arena.has(&format!("{prefix}.w13.weight_packed"))
            || arena.has(&format!("{prefix}.w13.weight"))
        {
            Self::resolve(arena, prefix).ok()
        } else {
            None
        }
    }

    /// Resolves a polymorphic 3D MoE expert bundle at `{prefix}` (e.g. `layers.0.mlp.experts`).
    pub fn resolve(arena: &WeightArena, prefix: &str) -> Result<Self> {
        // 1. WNA16 MoE (`w13.qweight` + `w13.scales` + optional `w13.qzeros`)
        let w13_qw_key = format!("{prefix}.w13.qweight");
        if let Some((w13_meta, w13_qw)) = arena.get_opt(&w13_qw_key) {
            let bits = match w13_meta.dtype {
                OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
                OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
                other => bail!("unsupported WNA16 MoE dtype {other:?} for '{w13_qw_key}'"),
            };
            let (s13_meta, w13_sc) = arena.get(&format!("{prefix}.w13.scales"))?;
            let (_, w2_qw) = arena.get(&format!("{prefix}.w2.qweight"))?;
            let (s2_meta, w2_sc) = arena.get(&format!("{prefix}.w2.scales"))?;
            let (num_experts, hidden_size, inter_size, group_size) = infer_wna16_dims_and_group(
                &w13_meta.shape,
                w13_meta.nbytes,
                w13_meta.quant_group_size,
                &s13_meta.shape,
                &s2_meta.shape,
                s13_meta.layout,
                bits,
            )?;
            let (w13_qzeros, has_zero_point, zeros_are_fp16) =
                if let Some((z_meta, z_ptr)) = arena.get_opt(&format!("{prefix}.w13.qzeros")) {
                    (
                        DevicePtr::from_raw(z_ptr),
                        true,
                        z_meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                    )
                } else {
                    (DevicePtr::null(), false, false)
                };
            let w2_qzeros = arena
                .get_opt(&format!("{prefix}.w2.qzeros"))
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            return Ok(Self::Wna16 {
                w13_qweight: DevicePtr::from_raw(w13_qw),
                w13_scales: DevicePtr::from_raw(w13_sc),
                w13_qzeros,
                w2_qweight: DevicePtr::from_raw(w2_qw),
                w2_scales: DevicePtr::from_raw(w2_sc),
                w2_qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout: w13_meta.layout,
                num_experts,
                hidden_size,
                inter_size,
            });
        }

        // 2. NVFP4 MoE (`w13.weight_packed` + `w13.weight_scale` + optional per-expert gscales)
        let w13_packed_key = format!("{prefix}.w13.weight_packed");
        if let Some((w13_meta, w13_c)) = arena.get_opt(&w13_packed_key) {
            if w13_meta.shape.len() != 3 {
                bail!(
                    "NVFP4 MoE '{w13_packed_key}' expected 3D shape, got {:?}",
                    w13_meta.shape
                );
            }
            let (_, w13_s) = arena.get(&format!("{prefix}.w13.weight_scale"))?;
            let (w2_meta, w2_c) = arena.get(&format!("{prefix}.w2.weight_packed"))?;
            let (_, w2_s) = arena.get(&format!("{prefix}.w2.weight_scale"))?;
            let w13_gscales = arena
                .get_opt(&format!("{prefix}.w13.weight_scale_2"))
                .or_else(|| arena.get_opt(&format!("{prefix}.w13.weight_gscales")))
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            let w2_gscales = arena
                .get_opt(&format!("{prefix}.w2.weight_scale_2"))
                .or_else(|| arena.get_opt(&format!("{prefix}.w2.weight_gscales")))
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            let layout = if w13_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
                OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
            } else {
                w13_meta.layout
            };
            let num_experts = w13_meta.shape[0] as i32;
            let inter_size = (w13_meta.shape[1] / 2) as i32;
            let hidden_size = (w13_meta.shape[2] * 2) as i32;
            return Ok(Self::Nvfp4 {
                w13_codes: DevicePtr::from_raw(w13_c),
                w13_scales: DevicePtr::from_raw(w13_s),
                w13_gscales,
                w13_global_scale: if w13_meta.global_scale != 0.0 {
                    w13_meta.global_scale
                } else {
                    1.0
                },
                w2_codes: DevicePtr::from_raw(w2_c),
                w2_scales: DevicePtr::from_raw(w2_s),
                w2_gscales,
                w2_global_scale: if w2_meta.global_scale != 0.0 {
                    w2_meta.global_scale
                } else {
                    1.0
                },
                layout,
                vec4_interleaved: false,
                num_experts,
                hidden_size,
                inter_size,
            });
        }

        // 3. `w13.weight` + `w2.weight` (GGUF-Native, FP8-Block, BF16, or FP16)
        let w13_key = format!("{prefix}.w13.weight");
        let (w13_meta, w13_ptr) = arena.get(&w13_key)?;
        let (w2_meta, w2_ptr) = arena.get(&format!("{prefix}.w2.weight"))?;
        if w13_meta.shape.len() != 3 {
            bail!(
                "MoE weight '{w13_key}' expected 3D shape [E, 2*I, H], got {:?}",
                w13_meta.shape
            );
        }
        let num_experts = w13_meta.shape[0] as i32;
        let inter_size = (w13_meta.shape[1] / 2) as i32;
        let hidden_size = w13_meta.shape[2] as i32;

        if w13_meta.dtype == OnecatDtype::ONECAT_DTYPE_GGUF_RAW {
            let w13_type = w13_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF MoE '{w13_key}' missing ggml_type metadata")
            })?;
            let w2_type = w2_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF MoE '{prefix}.w2.weight' missing ggml_type metadata")
            })?;
            return Ok(Self::GgufNative {
                w13_weight: DevicePtr::from_raw(w13_ptr),
                w2_weight: DevicePtr::from_raw(w2_ptr),
                w13_type,
                w2_type,
                num_experts,
                hidden_size,
                inter_size,
            });
        }

        if let Some((s13_meta, s13_ptr)) = arena.get_opt(&format!("{prefix}.w13.weight_scale_inv"))
        {
            let (_, s2_ptr) = arena.get(&format!("{prefix}.w2.weight_scale_inv"))?;
            let block_n = infer_fp8_block_size(
                w13_meta.shape[1],
                s13_meta.shape.get(1).copied().unwrap_or(0),
            );
            let block_k = infer_fp8_block_size(
                w13_meta.shape[2],
                s13_meta.shape.get(2).copied().unwrap_or(0),
            );
            return Ok(Self::Fp8Block {
                w13_codes: DevicePtr::from_raw(w13_ptr),
                w13_scales: DevicePtr::from_raw(s13_ptr),
                w2_codes: DevicePtr::from_raw(w2_ptr),
                w2_scales: DevicePtr::from_raw(s2_ptr),
                layout: w13_meta.layout,
                block_n,
                block_k,
                num_experts,
                hidden_size,
                inter_size,
            });
        }

        if w13_meta.dtype == OnecatDtype::ONECAT_DTYPE_BF16 {
            return Ok(Self::Bf16 {
                w13_weight: DevicePtr::from_raw(w13_ptr),
                w2_weight: DevicePtr::from_raw(w2_ptr),
                num_experts,
                hidden_size,
                inter_size,
            });
        }

        Ok(Self::Fp16 {
            w13_weight: DevicePtr::from_raw(w13_ptr),
            w2_weight: DevicePtr::from_raw(w2_ptr),
            num_experts,
            hidden_size,
            inter_size,
        })
    }

    #[inline]
    pub const fn dims(&self) -> MoeExpertDims {
        match *self {
            Self::Fp8Block {
                num_experts,
                hidden_size,
                inter_size,
                ..
            }
            | Self::Nvfp4 {
                num_experts,
                hidden_size,
                inter_size,
                ..
            }
            | Self::Wna16 {
                num_experts,
                hidden_size,
                inter_size,
                ..
            }
            | Self::GgufNative {
                num_experts,
                hidden_size,
                inter_size,
                ..
            }
            | Self::Fp16 {
                num_experts,
                hidden_size,
                inter_size,
                ..
            }
            | Self::Bf16 {
                num_experts,
                hidden_size,
                inter_size,
                ..
            } => MoeExpertDims {
                num_experts,
                hidden_size,
                inter_size,
            },
        }
    }

    #[inline]
    pub const fn format_name(&self) -> &'static str {
        match *self {
            Self::Fp8Block { .. } => "fp8_block",
            Self::Nvfp4 { .. } => "nvfp4",
            Self::Wna16 { .. } => "wna16",
            Self::GgufNative { .. } => "gguf_native",
            Self::Fp16 { .. } => "fp16",
            Self::Bf16 { .. } => "bf16",
        }
    }

    /// Executes the polymorphic MoE expert pass for `args.num_tokens` routed tokens.
    pub fn forward(
        &self,
        sess: &Session,
        args: &MoeForwardArgs,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_tokens <= 0 {
            return Ok(());
        }
        match *self {
            Self::Fp8Block {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                layout,
                block_n,
                block_k,
                num_experts,
                hidden_size,
                inter_size,
            } => {
                let desc = OnecatMoeFusedDesc {
                    hidden_states: args.hidden_states.as_ptr(),
                    w13_codes: w13_codes.as_ptr(),
                    w13_scales: w13_scales.as_ptr(),
                    w2_codes: w2_codes.as_ptr(),
                    w2_scales: w2_scales.as_ptr(),
                    expert_ids: args.expert_ids.as_typed_ptr::<i32>(),
                    expert_weights: args.expert_weights.as_typed_ptr::<f32>(),
                    output: args.output.as_mut_ptr(),
                    workspace: args.workspace.as_mut_ptr(),
                    workspace_bytes: args.workspace_bytes,
                    num_tokens: args.num_tokens,
                    num_experts,
                    top_k: args.top_k,
                    hidden_size,
                    intermediate_size: inter_size,
                    swiglu_limit: args.swiglu_limit,
                    layout,
                    block_n,
                    block_k,
                    ..Default::default()
                };
                if args.out_fp32 {
                    ops_moe::moe_fused_forward_fp32(sess, &desc, stream)
                } else if args.prefer_fp8_block128_prefill
                    && args.num_tokens > 16
                    && block_n == 128
                    && block_k == 128
                    && (hidden_size % 128) == 0
                    && (inter_size % 128) == 0
                {
                    ops_moe::moe_fp8_block128_prefill(sess, &desc, stream)
                } else {
                    ops_moe::moe_fused_forward(sess, &desc, stream)
                }
            }
            Self::Nvfp4 {
                w13_codes,
                w13_scales,
                w13_gscales,
                w13_global_scale,
                w2_codes,
                w2_scales,
                w2_gscales,
                w2_global_scale,
                layout,
                vec4_interleaved,
                num_experts,
                hidden_size,
                inter_size,
            } => {
                if args.out_fp32 {
                    bail!("MoeExperts::Nvfp4 does not support out_fp32=true");
                }
                let desc = OnecatMoeNvfp4GroupedDesc {
                    hidden_states: args.hidden_states.as_ptr(),
                    w13_codes: w13_codes.as_ptr(),
                    w13_scales: w13_scales.as_ptr(),
                    w13_gscales: w13_gscales.as_typed_ptr::<f32>(),
                    w13_global_scale_host: w13_global_scale,
                    w2_codes: w2_codes.as_ptr(),
                    w2_scales: w2_scales.as_ptr(),
                    w2_gscales: w2_gscales.as_typed_ptr::<f32>(),
                    w2_global_scale_host: w2_global_scale,
                    expert_ids: args.expert_ids.as_typed_ptr::<i32>(),
                    expert_weights: args.expert_weights.as_typed_ptr::<f32>(),
                    shared_out: args.shared_out.as_ptr(),
                    shared_gate_logits: args.shared_gate_logits.as_ptr(),
                    output: args.output.as_mut_ptr(),
                    workspace: args.workspace.as_mut_ptr(),
                    workspace_bytes: args.workspace_bytes,
                    num_tokens: args.num_tokens,
                    num_experts,
                    top_k: args.top_k,
                    hidden_size,
                    intermediate_size: inter_size,
                    swiglu_limit: args.swiglu_limit,
                    layout,
                    vec4_interleaved,
                    ..Default::default()
                };
                ops_moe::moe_nvfp4_grouped_forward(sess, &desc, stream)
            }
            Self::Wna16 {
                w13_qweight,
                w13_scales,
                w13_qzeros,
                w2_qweight,
                w2_scales,
                w2_qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout,
                num_experts,
                hidden_size,
                inter_size,
            } => {
                if args.out_fp32 {
                    bail!("MoeExperts::Wna16 does not support out_fp32=true");
                }
                let desc = OnecatMoeWna16Desc {
                    hidden_states: args.hidden_states.as_ptr(),
                    w13_qweight: w13_qweight.as_ptr(),
                    w13_scales: w13_scales.as_ptr(),
                    w13_qzeros: w13_qzeros.as_ptr(),
                    w2_qweight: w2_qweight.as_ptr(),
                    w2_scales: w2_scales.as_ptr(),
                    w2_qzeros: w2_qzeros.as_ptr(),
                    expert_ids: args.expert_ids.as_typed_ptr::<i32>(),
                    expert_weights: args.expert_weights.as_typed_ptr::<f32>(),
                    output: args.output.as_mut_ptr(),
                    workspace: args.workspace.as_mut_ptr(),
                    workspace_bytes: args.workspace_bytes,
                    num_tokens: args.num_tokens,
                    num_experts,
                    top_k: args.top_k,
                    hidden_size,
                    intermediate_size: inter_size,
                    bits,
                    group_size,
                    has_zero_point,
                    zeros_are_fp16,
                    swiglu_limit: args.swiglu_limit,
                    layout,
                    ..Default::default()
                };
                ops_moe::moe_wna16_forward(sess, &desc, stream)
            }
            Self::GgufNative {
                w13_weight,
                w2_weight,
                w13_type,
                w2_type,
                num_experts,
                hidden_size,
                inter_size,
            } => {
                if args.out_fp32 {
                    bail!("MoeExperts::GgufNative does not support out_fp32=true");
                }
                let desc = OnecatMoeGgufDesc {
                    hidden_states: args.hidden_states.as_ptr(),
                    w13_weight: w13_weight.as_ptr(),
                    w2_weight: w2_weight.as_ptr(),
                    expert_ids: args.expert_ids.as_typed_ptr::<i32>(),
                    expert_weights: args.expert_weights.as_typed_ptr::<f32>(),
                    output: args.output.as_mut_ptr(),
                    workspace: args.workspace.as_mut_ptr(),
                    workspace_bytes: args.workspace_bytes,
                    num_tokens: args.num_tokens,
                    num_experts,
                    top_k: args.top_k,
                    hidden_size,
                    intermediate_size: inter_size,
                    swiglu_limit: args.swiglu_limit,
                    w13_type,
                    w2_type,
                };
                ops_moe::moe_gguf_forward(sess, &desc, stream)
            }
            Self::Fp16 {
                w13_weight,
                w2_weight,
                num_experts,
                hidden_size,
                inter_size,
            } => dispatch_dense_moe(
                sess,
                w13_weight,
                w2_weight,
                OnecatDtype::ONECAT_DTYPE_FP16,
                num_experts,
                hidden_size,
                inter_size,
                args,
                stream,
            ),
            Self::Bf16 {
                w13_weight,
                w2_weight,
                num_experts,
                hidden_size,
                inter_size,
            } => dispatch_dense_moe(
                sess,
                w13_weight,
                w2_weight,
                OnecatDtype::ONECAT_DTYPE_BF16,
                num_experts,
                hidden_size,
                inter_size,
                args,
                stream,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dense_moe(
    sess: &Session,
    w13_weight: DevicePtr,
    w2_weight: DevicePtr,
    weight_dtype: OnecatDtype,
    num_experts: i32,
    hidden_size: i32,
    inter_size: i32,
    args: &MoeForwardArgs,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatMoeDenseDesc {
        hidden_states: args.hidden_states.as_ptr(),
        w13_weight: w13_weight.as_ptr(),
        w2_weight: w2_weight.as_ptr(),
        expert_ids: args.expert_ids.as_typed_ptr::<i32>(),
        expert_weights: args.expert_weights.as_typed_ptr::<f32>(),
        output: args.output.as_mut_ptr(),
        workspace: args.workspace.as_mut_ptr(),
        workspace_bytes: args.workspace_bytes,
        num_tokens: args.num_tokens,
        num_experts,
        top_k: args.top_k,
        hidden_size,
        intermediate_size: inter_size,
        swiglu_limit: args.swiglu_limit,
        weight_dtype,
        out_fp32: args.out_fp32,
    };
    ops_moe::moe_dense_forward(sess, &desc, stream)
}

/// Top-level functional entry point for polymorphic MoE expert execution.
#[inline]
pub fn forward_moe_experts(
    sess: &Session,
    experts: &MoeExperts,
    args: &MoeForwardArgs,
    stream: OnecatStream,
) -> Result<()> {
    experts.forward(sess, args, stream)
}

#[cfg(test)]
mod tests;
