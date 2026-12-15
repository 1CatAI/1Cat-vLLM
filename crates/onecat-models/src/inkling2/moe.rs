// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini 384-choose-8 Polymorphic MoE execution (NVFP4 / Dense-MXFP8 / FP8 / WNA16 / GGUF).

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatMoeDenseDesc,
    OnecatMoeDenseSoftcapDesc, OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeNvfp4GroupedDesc,
    OnecatMoeNvfp4SoftcapDesc, OnecatMoeRouterDesc, OnecatMoeWna16Desc, OnecatQuantLayout,
    OnecatStream, Session,
};
use onecat_weights::WeightArena;

use crate::blocks::get_tensor_opt_any;

use super::Inkling2Rank;
use super::types::{Inkling2Meta, Inkling2MoeFormat, Inkling2MoeWeights};

/// Resolves polymorphic Inkling-2-Mini MoE weights (`NVFP4` / `WNA16` / `FP8Block` / `Dense-FP16-BF16` / `GGUF`).
pub(super) fn resolve_inkling2_moe_opt(
    arena: &WeightArena,
    layer_idx: usize,
    hidden_size: i32,
    meta: &Inkling2Meta,
) -> Result<Option<Inkling2MoeWeights>> {
    let gate_opt = [
        format!("layers.{layer_idx}.mlp.gate.weight"),
        format!("model.layers.{layer_idx}.mlp.gate.weight"),
    ]
    .into_iter()
    .find_map(|k| arena.get_opt(&k).map(|(m, p)| (k, m, p)));
    let Some((gate_key, gate_meta, gate_ptr)) = gate_opt else {
        return Ok(None);
    };
    let mlp_prefix = gate_key.strip_suffix(".gate.weight").unwrap_or_default();
    let num_experts = if gate_meta.shape.len() >= 2 && gate_meta.shape[0] > 0 {
        gate_meta.shape[0] as i32
    } else if meta.num_experts > 0 {
        meta.num_experts
    } else {
        bail!(
            "Inkling2 layer {layer_idx} router gate has invalid shape {:?}",
            gate_meta.shape
        );
    };
    let gate_bias = get_tensor_opt_any(
        arena,
        &[
            format!("{mlp_prefix}.gate.bias"),
            format!("{mlp_prefix}.gate.e_score_correction_bias"),
        ],
    );
    let swiglu_limit = if meta.swiglu_gate_cap > 0.0 && meta.swiglu_up_cap > 0.0 {
        meta.swiglu_gate_cap.min(meta.swiglu_up_cap)
    } else {
        meta.swiglu_gate_cap.max(meta.swiglu_up_cap)
    };

    let w13_p = format!("{mlp_prefix}.experts.w13");
    let w2_p = format!("{mlp_prefix}.experts.w2");
    if let (Some((m13, p13)), Some((_, s13)), Some((m2, p2)), Some((_, s2))) = (
        arena.get_opt(&format!("{w13_p}.weight_packed")),
        arena.get_opt(&format!("{w13_p}.weight_scale")),
        arena.get_opt(&format!("{w2_p}.weight_packed")),
        arena.get_opt(&format!("{w2_p}.weight_scale")),
    ) {
        if m13.shape.len() < 3 {
            bail!(
                "Inkling2 layer {layer_idx} NVFP4 w13 invalid shape {:?}",
                m13.shape
            );
        }
        let inter_local = (m13.shape[1] / 2) as i32;
        let w13_gscales = get_tensor_opt_any(
            arena,
            &[
                format!("{w13_p}.weight_scale_2"),
                format!("{w13_p}.weight_gscales"),
            ],
        );
        let w2_gscales = get_tensor_opt_any(
            arena,
            &[
                format!("{w2_p}.weight_scale_2"),
                format!("{w2_p}.weight_gscales"),
            ],
        );
        let w13_global_scale = if m13.global_scale > 0.0 {
            m13.global_scale
        } else {
            1.0
        };
        let w2_global_scale = if m2.global_scale > 0.0 {
            m2.global_scale
        } else {
            1.0
        };
        return Ok(Some(Inkling2MoeWeights {
            gate: DevicePtr::from_raw(gate_ptr),
            gate_bias,
            num_experts,
            top_k: meta.top_k.max(1).min(num_experts),
            inter_local,
            route_scale: meta.route_scale,
            swiglu_limit,
            swiglu_gate_cap: meta.swiglu_gate_cap,
            swiglu_up_cap: meta.swiglu_up_cap,
            format: Inkling2MoeFormat::Nvfp4 {
                w13_codes: DevicePtr::from_raw(p13),
                w13_scales: DevicePtr::from_raw(s13),
                w13_gscales,
                w13_global_scale,
                w2_codes: DevicePtr::from_raw(p2),
                w2_scales: DevicePtr::from_raw(s2),
                w2_gscales,
                w2_global_scale,
                layout: m13.layout,
            },
        }));
    }

    if let (Some((m13, qw13)), Some((sc13_m, sc13)), Some((_, qw2)), Some((_, sc2))) = (
        arena.get_opt(&format!("{w13_p}.qweight")),
        arena.get_opt(&format!("{w13_p}.scales")),
        arena.get_opt(&format!("{w2_p}.qweight")),
        arena.get_opt(&format!("{w2_p}.scales")),
    ) {
        if m13.shape.len() < 3 {
            bail!(
                "Inkling2 layer {layer_idx} WNA16 w13 invalid shape {:?}",
                m13.shape
            );
        }
        let inter_local = (m13.shape[1] / 2) as i32;
        let bits = if m13.dtype == OnecatDtype::ONECAT_DTYPE_INT8
            || m13.dtype == OnecatDtype::ONECAT_DTYPE_UINT8
        {
            8
        } else {
            4
        };
        let groups = sc13_m.shape.last().copied().unwrap_or(1).max(1) as i32;
        let group_size = (hidden_size / groups).max(1);
        let qz13 = arena.get_opt(&format!("{w13_p}.qzeros"));
        let qz2 = arena.get_opt(&format!("{w2_p}.qzeros"));
        let zeros_are_fp16 = qz13.is_some_and(|(m, _)| m.dtype == OnecatDtype::ONECAT_DTYPE_FP16);
        return Ok(Some(Inkling2MoeWeights {
            gate: DevicePtr::from_raw(gate_ptr),
            gate_bias,
            num_experts,
            top_k: meta.top_k.max(1).min(num_experts),
            inter_local,
            route_scale: meta.route_scale,
            swiglu_limit,
            swiglu_gate_cap: meta.swiglu_gate_cap,
            swiglu_up_cap: meta.swiglu_up_cap,
            format: Inkling2MoeFormat::Wna16 {
                w13_qweight: DevicePtr::from_raw(qw13),
                w13_scales: DevicePtr::from_raw(sc13),
                w13_qzeros: qz13.map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p)),
                w2_qweight: DevicePtr::from_raw(qw2),
                w2_scales: DevicePtr::from_raw(sc2),
                w2_qzeros: qz2.map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p)),
                bits,
                group_size,
                zeros_are_fp16,
                layout: m13.layout,
            },
        }));
    }

    let Some((m13, p13)) = arena.get_opt(&format!("{w13_p}.weight")) else {
        return Ok(None);
    };
    let (m2, p2) = arena.get(&format!("{w2_p}.weight"))?;
    if m13.shape.len() < 3 {
        bail!(
            "Inkling2 layer {layer_idx} MoE w13 invalid shape {:?}",
            m13.shape
        );
    }
    let inter_local = (m13.shape[1] / 2) as i32;
    let format = if m13.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3 {
        let (s13_meta, s13_ptr) = arena.get(&format!("{w13_p}.weight_scale_inv"))?;
        let (_, s2_ptr) = arena.get(&format!("{w2_p}.weight_scale_inv"))?;
        let bn = if s13_meta.shape.len() >= 3 && s13_meta.shape[1] > 0 {
            ((2 * inter_local as i64) / s13_meta.shape[1]).max(1) as i32
        } else {
            128
        };
        let bk = if s13_meta.shape.len() >= 3 && s13_meta.shape[2] > 0 {
            ((hidden_size as i64) / s13_meta.shape[2]).max(1) as i32
        } else {
            128
        };
        Inkling2MoeFormat::Fp8Block {
            w13_codes: DevicePtr::from_raw(p13),
            w13_scales: DevicePtr::from_raw(s13_ptr),
            w2_codes: DevicePtr::from_raw(p2),
            w2_scales: DevicePtr::from_raw(s2_ptr),
            block_n: bn,
            block_k: bk,
        }
    } else if let (Some(w13_type), Some(w2_type)) = (m13.ggml_type, m2.ggml_type) {
        Inkling2MoeFormat::GgufNative {
            w13_weight: DevicePtr::from_raw(p13),
            w2_weight: DevicePtr::from_raw(p2),
            w13_type,
            w2_type,
        }
    } else if m13.dtype == OnecatDtype::ONECAT_DTYPE_FP16
        || m13.dtype == OnecatDtype::ONECAT_DTYPE_BF16
    {
        Inkling2MoeFormat::Dense {
            w13_weight: DevicePtr::from_raw(p13),
            w2_weight: DevicePtr::from_raw(p2),
            weight_dtype: m13.dtype,
        }
    } else {
        bail!(
            "unsupported Inkling2 layer {layer_idx} MoE w13 dtype {:?}",
            m13.dtype
        );
    };

    Ok(Some(Inkling2MoeWeights {
        gate: DevicePtr::from_raw(gate_ptr),
        gate_bias,
        num_experts,
        top_k: meta.top_k.max(1).min(num_experts),
        inter_local,
        route_scale: meta.route_scale,
        swiglu_limit,
        swiglu_gate_cap: meta.swiglu_gate_cap,
        swiglu_up_cap: meta.swiglu_up_cap,
        format,
    }))
}

impl Inkling2Rank {
    /// Runs Inkling-2-Mini MoE (FP32 sigmoid router with correction bias & `route_scale=8.0`
    /// followed by polymorphic NVFP4 / Dense(FP16/BF16/pre-decoded MXFP8) / FP8Block / WNA16 /
    /// GGUF expert execution) writing partial TP output into `self.d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_inkling2_moe(
        &self,
        sess: &Session,
        moe: &Inkling2MoeWeights,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let hidden_size = self.hidden_size;

        // 1. Router GEMM in FP32 (`x [T, H] @ gate [E, H]^T -> [T, E]` FP32 logits).
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: self.d_hidden.as_ptr(),
                b: moe.gate.as_ptr(),
                bias: std::ptr::null(),
                c: self.d_router_logits.as_mut_ptr(),
                m: num_tokens,
                n: moe.num_experts,
                k: hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            },
            stream,
        )?;

        // 2. Sigmoid + correction-bias top-K selection + normalized weights * route_scale (8.0).
        ops_moe::moe_router_topk(
            &OnecatMoeRouterDesc {
                logits: self.d_router_logits.as_ptr(),
                e_score_bias: moe.gate_bias.as_ptr(),
                out_expert_ids: self.d_expert_ids.as_mut_ptr() as *mut i32,
                out_expert_weights: self.d_expert_weights.as_mut_ptr() as *mut f32,
                num_tokens,
                num_experts: moe.num_experts,
                top_k: moe.top_k,
                scoring_func: 1, // sigmoid
                norm_topk_prob: true,
                routed_scaling_factor: moe.route_scale,
                logits_fp32: true,
            },
            stream,
        )?;

        // 3. Polymorphic expert GEMMs + SwiGLU -> `self.d_moe_out [T, H]` FP16.
        match &moe.format {
            Inkling2MoeFormat::Nvfp4 {
                w13_codes,
                w13_scales,
                w13_gscales,
                w13_global_scale,
                w2_codes,
                w2_scales,
                w2_gscales,
                w2_global_scale,
                layout,
            } => {
                if moe.swiglu_gate_cap > 0.0 || moe.swiglu_up_cap > 0.0 {
                    ops_moe::moe_nvfp4_softcap_forward(
                        sess,
                        &OnecatMoeNvfp4SoftcapDesc {
                            hidden_states: self.d_hidden.as_ptr(),
                            w13_codes: w13_codes.as_ptr(),
                            w13_scales: w13_scales.as_ptr(),
                            w13_gscales: w13_gscales.as_typed_ptr::<f32>(),
                            w13_global_scale_host: *w13_global_scale,
                            w2_codes: w2_codes.as_ptr(),
                            w2_scales: w2_scales.as_ptr(),
                            w2_gscales: w2_gscales.as_typed_ptr::<f32>(),
                            w2_global_scale_host: *w2_global_scale,
                            expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                            expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                            output: self.d_moe_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_tokens,
                            num_experts: moe.num_experts,
                            top_k: moe.top_k,
                            hidden_size,
                            intermediate_size: moe.inter_local,
                            gate_softcap: moe.swiglu_gate_cap,
                            up_softcap: moe.swiglu_up_cap,
                            layout: *layout,
                        },
                        stream,
                    )?;
                } else {
                    ops_moe::moe_nvfp4_grouped_forward(
                        sess,
                        &OnecatMoeNvfp4GroupedDesc {
                            hidden_states: self.d_hidden.as_ptr(),
                            w13_codes: w13_codes.as_ptr(),
                            w13_scales: w13_scales.as_ptr(),
                            w13_gscales: w13_gscales.as_typed_ptr::<f32>(),
                            w13_global_scale_host: *w13_global_scale,
                            w2_codes: w2_codes.as_ptr(),
                            w2_scales: w2_scales.as_ptr(),
                            w2_gscales: w2_gscales.as_typed_ptr::<f32>(),
                            w2_global_scale_host: *w2_global_scale,
                            expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                            expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                            shared_out: std::ptr::null(),
                            shared_gate_logits: std::ptr::null(),
                            output: self.d_moe_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_tokens,
                            num_experts: moe.num_experts,
                            top_k: moe.top_k,
                            hidden_size,
                            intermediate_size: moe.inter_local,
                            swiglu_limit: moe.swiglu_limit,
                            layout: *layout,
                            vec4_interleaved: false,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
            Inkling2MoeFormat::Dense {
                w13_weight,
                w2_weight,
                weight_dtype,
            } => {
                // Covers unquantized FP16/BF16 and MXFP8 pre-decoded to FP16 on SM70 Tensor Cores.
                if moe.swiglu_gate_cap > 0.0 || moe.swiglu_up_cap > 0.0 {
                    ops_moe::moe_dense_softcap_forward(
                        sess,
                        &OnecatMoeDenseSoftcapDesc {
                            hidden_states: self.d_hidden.as_ptr(),
                            w13_weight: w13_weight.as_ptr(),
                            w2_weight: w2_weight.as_ptr(),
                            expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                            expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                            output: self.d_moe_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_tokens,
                            num_experts: moe.num_experts,
                            top_k: moe.top_k,
                            hidden_size,
                            intermediate_size: moe.inter_local,
                            gate_softcap: moe.swiglu_gate_cap,
                            up_softcap: moe.swiglu_up_cap,
                            weight_dtype: *weight_dtype,
                            out_fp32: false,
                        },
                        stream,
                    )?;
                } else {
                    ops_moe::moe_dense_forward(
                        sess,
                        &OnecatMoeDenseDesc {
                            hidden_states: self.d_hidden.as_ptr(),
                            w13_weight: w13_weight.as_ptr(),
                            w2_weight: w2_weight.as_ptr(),
                            expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                            expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                            output: self.d_moe_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_tokens,
                            num_experts: moe.num_experts,
                            top_k: moe.top_k,
                            hidden_size,
                            intermediate_size: moe.inter_local,
                            swiglu_limit: moe.swiglu_limit,
                            weight_dtype: *weight_dtype,
                            out_fp32: false,
                        },
                        stream,
                    )?;
                }
            }
            Inkling2MoeFormat::Fp8Block {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                block_n,
                block_k,
            } => {
                ops_moe::moe_fused_forward(
                    sess,
                    &OnecatMoeFusedDesc {
                        hidden_states: self.d_hidden.as_ptr(),
                        w13_codes: w13_codes.as_ptr(),
                        w13_scales: w13_scales.as_ptr(),
                        w2_codes: w2_codes.as_ptr(),
                        w2_scales: w2_scales.as_ptr(),
                        expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                        expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                        output: self.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts: moe.num_experts,
                        top_k: moe.top_k,
                        hidden_size,
                        intermediate_size: moe.inter_local,
                        swiglu_limit: moe.swiglu_limit,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
                        block_n: *block_n,
                        block_k: *block_k,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            Inkling2MoeFormat::Wna16 {
                w13_qweight,
                w13_scales,
                w13_qzeros,
                w2_qweight,
                w2_scales,
                w2_qzeros,
                bits,
                group_size,
                zeros_are_fp16,
                layout,
            } => {
                ops_moe::moe_wna16_forward(
                    sess,
                    &OnecatMoeWna16Desc {
                        hidden_states: self.d_hidden.as_ptr(),
                        w13_qweight: w13_qweight.as_ptr(),
                        w13_scales: w13_scales.as_ptr(),
                        w13_qzeros: w13_qzeros.as_ptr(),
                        w2_qweight: w2_qweight.as_ptr(),
                        w2_scales: w2_scales.as_ptr(),
                        w2_qzeros: w2_qzeros.as_ptr(),
                        expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                        expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                        output: self.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts: moe.num_experts,
                        top_k: moe.top_k,
                        hidden_size,
                        intermediate_size: moe.inter_local,
                        bits: *bits,
                        group_size: *group_size,
                        has_zero_point: !w13_qzeros.is_null(),
                        swiglu_limit: moe.swiglu_limit,
                        zeros_are_fp16: *zeros_are_fp16,
                        layout: *layout,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            Inkling2MoeFormat::GgufNative {
                w13_weight,
                w2_weight,
                w13_type,
                w2_type,
            } => {
                ops_moe::moe_gguf_forward(
                    sess,
                    &OnecatMoeGgufDesc {
                        hidden_states: self.d_hidden.as_ptr(),
                        w13_weight: w13_weight.as_ptr(),
                        w2_weight: w2_weight.as_ptr(),
                        expert_ids: self.d_expert_ids.as_ptr() as *const i32,
                        expert_weights: self.d_expert_weights.as_ptr() as *const f32,
                        output: self.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts: moe.num_experts,
                        top_k: moe.top_k,
                        hidden_size,
                        intermediate_size: moe.inter_local,
                        swiglu_limit: moe.swiglu_limit,
                        w13_type: *w13_type,
                        w2_type: *w2_type,
                    },
                    stream,
                )?;
            }
        }

        let bytes = (num_tokens as usize) * (hidden_size as usize) * 2;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.d_hidden),
            DevicePtr::from_buf(&self.d_moe_out),
            bytes,
            stream,
        )
    }
}
