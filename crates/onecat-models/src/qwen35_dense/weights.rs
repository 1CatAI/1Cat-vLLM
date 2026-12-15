// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense weight binding & boot-time NVFP4/INT8 quantization.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatQuantLayout, OnecatQuantizeNvfp4Desc,
    OnecatStream, Session,
};
use onecat_plan::{LayerKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::warn;

use crate::LinearWeight;
use crate::blocks::dense_ops::prepack_fp8_qpn8_in_place;
use crate::blocks::dflash2::has_dflash2_weights;
use crate::blocks::{DenseMlpWeights, resolve_dense_mlp, resolve_linear_lm_head};

use super::types::{
    AttnBlockWeights, DecoderLayerWeights, FullAttnLayerWeights, FullAttnQkvProj, GdnBaProj,
    GdnLayerWeights, GdnQkvzProj, KvProj, MtpQuantizedLayer, MtpWeights, QuantizedMtpWeight,
};

pub(super) struct ResolvedWeights {
    pub(super) embed_tokens: DevicePtr,
    pub(super) lm_head: LinearWeight,
    pub(super) lm_head_vocab_local: i32,
    pub(super) lm_head_vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<DecoderLayerWeights>,
    pub(super) num_kv_layers: usize,
    pub(super) num_gdn_layers: usize,
    pub(super) mtp_weights: Option<MtpWeights>,
}

pub(super) fn resolve_weights(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<ResolvedWeights> {
    let tp_size = plan.tp_size;
    let vocab_size = model_cfg.vocab_size as i32;
    let hidden_size = model_cfg.hidden_size as i32;

    // 1. Bind global embeddings, lm_head (FP16 or quantized GGUF/NVFP4/FP8), and final norm
    let (_, embed_raw) = arena.get("embed_tokens.weight")?;
    let embed_tokens = DevicePtr::from_raw(embed_raw);
    let (lm_head, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
        resolve_linear_lm_head(
            arena,
            &["lm_head"],
            embed_tokens,
            model_cfg.tie_word_embeddings,
            vocab_size,
            hidden_size,
            tp_size,
            rank,
        )?;
    let (_, final_norm_raw) = arena.get("norm.weight")?;
    let final_norm = DevicePtr::from_raw(final_norm_raw);

    // 2. Bind hybrid decoder layers (GDN linear_attention + Full GQA attention)
    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    let mut num_kv_layers = 0usize;
    let mut num_gdn_layers = 0usize;

    for i in 0..model_cfg.num_hidden_layers {
        let (_, in_norm_raw) = arena.get(&format!("layers.{i}.input_layernorm.weight"))?;
        let (_, post_norm_raw) =
            arena.get(&format!("layers.{i}.post_attention_layernorm.weight"))?;

        let attn = match model_cfg.layer_types[i] {
            LayerKind::LinearAttention => {
                let gdn_state_idx = num_gdn_layers;
                num_gdn_layers += 1;
                let (_, conv_w_raw) =
                    arena.get(&format!("layers.{i}.linear_attn.conv1d.weight"))?;
                let conv_bias = arena
                    .get_opt(&format!("layers.{i}.linear_attn.conv1d.bias"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let (_, a_log_raw) = arena.get(&format!("layers.{i}.linear_attn.A_log"))?;
                let (_, dt_bias_raw) = arena.get(&format!("layers.{i}.linear_attn.dt_bias"))?;
                let (_, norm_w_raw) = arena.get(&format!("layers.{i}.linear_attn.norm.weight"))?;

                let in_proj_qkvz = if let Some(fused) = LinearWeight::resolve_opt(
                    arena,
                    &format!("layers.{i}.linear_attn.in_proj_qkvz"),
                ) {
                    GdnQkvzProj::Fused(fused)
                } else {
                    GdnQkvzProj::Separate {
                        in_proj_qkv: LinearWeight::resolve(
                            arena,
                            &format!("layers.{i}.linear_attn.in_proj_qkv"),
                        )?,
                        in_proj_z: LinearWeight::resolve(
                            arena,
                            &format!("layers.{i}.linear_attn.in_proj_z"),
                        )?,
                    }
                };

                let in_proj_ba = if let Some(fused) =
                    LinearWeight::resolve_opt(arena, &format!("layers.{i}.linear_attn.in_proj_ba"))
                {
                    GdnBaProj::Fused(fused)
                } else {
                    GdnBaProj::Separate {
                        in_proj_a: LinearWeight::resolve(
                            arena,
                            &format!("layers.{i}.linear_attn.in_proj_a"),
                        )?,
                        in_proj_b: LinearWeight::resolve(
                            arena,
                            &format!("layers.{i}.linear_attn.in_proj_b"),
                        )?,
                    }
                };

                AttnBlockWeights::Gdn(GdnLayerWeights {
                    in_proj_qkvz,
                    in_proj_ba,
                    out_proj: LinearWeight::resolve(
                        arena,
                        &format!("layers.{i}.linear_attn.out_proj"),
                    )?,
                    conv_weight: DevicePtr::from_raw(conv_w_raw),
                    conv_bias,
                    a_log: DevicePtr::from_raw(a_log_raw),
                    dt_bias: DevicePtr::from_raw(dt_bias_raw),
                    norm_weight: DevicePtr::from_raw(norm_w_raw),
                    gdn_state_idx,
                })
            }
            _ => {
                let kv_layer_idx = num_kv_layers;
                num_kv_layers += 1;
                let qkv = FullAttnQkvProj::resolve(
                    arena,
                    &format!("layers.{i}.self_attn"),
                    model_cfg.attn_output_gate,
                )?;
                let o_proj = LinearWeight::resolve(arena, &format!("layers.{i}.self_attn.o_proj"))?;
                let q_norm_w = arena
                    .get_opt(&format!("layers.{i}.self_attn.q_norm.weight"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let k_norm_w = arena
                    .get_opt(&format!("layers.{i}.self_attn.k_norm.weight"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                AttnBlockWeights::Full(FullAttnLayerWeights {
                    qkv,
                    o_proj,
                    q_norm_w,
                    k_norm_w,
                    kv_layer_idx,
                })
            }
        };

        let mlp = resolve_dense_mlp(arena, &[format!("layers.{i}.mlp")])?;

        layers.push(DecoderLayerWeights {
            input_layernorm: DevicePtr::from_raw(in_norm_raw),
            post_attention_layernorm: DevicePtr::from_raw(post_norm_raw),
            attn,
            mlp,
        });
    }

    // 3. Resolve optional MTP weights when plan enables spec decode, DFlash2 sidecar is absent,
    //    AND .1cw pack contains `mtp.fc`. When DFlash2 weights are packed alongside a Qwen3.5/3.8
    //    base checkpoint (Safetensors or GGUF), DFlash2 takes precedence over native MTP-4.
    let spec_requested = plan.mtp_steps > 0 || plan.accel.spec_draft_steps > 0;
    let dflash2_present = spec_requested && has_dflash2_weights(arena);
    let mtp_weights = if plan.mtp_steps > 0 && !dflash2_present {
        if let Some(fc) = LinearWeight::resolve_opt(arena, "mtp.fc") {
            let (_, pre_fc_norm_embedding) = arena.get("mtp.pre_fc_norm_embedding.weight")?;
            let (_, pre_fc_norm_hidden) = arena.get("mtp.pre_fc_norm_hidden.weight")?;
            let (_, mtp_final_norm) = arena.get("mtp.norm.weight")?;
            let (_, input_layernorm) = arena.get("mtp.layers.0.input_layernorm.weight")?;
            let (_, post_attention_layernorm) =
                arena.get("mtp.layers.0.post_attention_layernorm.weight")?;
            let attn_qkv = FullAttnQkvProj::resolve(
                arena,
                "mtp.layers.0.self_attn",
                model_cfg.attn_output_gate,
            )?;
            let attn_o = LinearWeight::resolve(arena, "mtp.layers.0.self_attn.o_proj")?;
            let q_norm_w = arena
                .get_opt("mtp.layers.0.self_attn.q_norm.weight")
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            let k_norm_w = arena
                .get_opt("mtp.layers.0.self_attn.k_norm.weight")
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            let mlp_gate_up = LinearWeight::resolve(arena, "mtp.layers.0.mlp.gate_up_proj")?;
            let mlp_down = LinearWeight::resolve(arena, "mtp.layers.0.mlp.down_proj")?;
            Some(MtpWeights {
                pre_fc_norm_embedding: DevicePtr::from_raw(pre_fc_norm_embedding),
                pre_fc_norm_hidden: DevicePtr::from_raw(pre_fc_norm_hidden),
                fc,
                input_layernorm: DevicePtr::from_raw(input_layernorm),
                post_attention_layernorm: DevicePtr::from_raw(post_attention_layernorm),
                attn_qkv,
                attn_o,
                q_norm_w,
                k_norm_w,
                mlp_gate_up,
                mlp_down,
                final_norm: DevicePtr::from_raw(mtp_final_norm),
            })
        } else {
            if rank == 0 {
                warn!(
                    "plan requested mtp_steps={}, but mtp.* tensors are absent in .1cw pack; disabling MTP (re-pack with `onecat pack`)",
                    plan.mtp_steps
                );
            }
            None
        }
    } else {
        None
    };

    Ok(ResolvedWeights {
        embed_tokens,
        lm_head,
        lm_head_vocab_local,
        lm_head_vocab_offset,
        lm_head_sharded,
        final_norm,
        layers,
        num_kv_layers,
        num_gdn_layers,
        mtp_weights,
    })
}

fn quantize_fp16_linear_to_qpn2(
    sess: &Session,
    orig: LinearWeight,
    d_workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<(LinearWeight, Option<QuantizedMtpWeight>)> {
    let LinearWeight::Fp16 { weight, n, k } = orig else {
        return Ok((orig, None));
    };
    if n <= 0 || n % 32 != 0 || k <= 0 || k % 16 != 0 {
        return Ok((orig, None));
    }

    let d_max = sess.alloc_buffer(4)?;
    ops_tensor::fp16_absmax(
        weight,
        (n as i64) * (k as i64),
        DeviceMutPtr::from_buf(&d_max),
        stream,
    )?;
    let mut absmax = [0.0f32; 1];
    d_max.copy_to_host_slice(&mut absmax, stream)?;
    ops_mem::stream_sync(stream)?;
    let global_scale = absmax[0].max(1e-12) / 2688.0f32;

    let codes_bytes = (n as usize) * (k as usize / 2);
    let scales_bytes = (n as usize) * (k as usize / 16);
    let total_raw = codes_bytes + scales_bytes;

    let temp_raw = if total_raw <= d_workspace.len() {
        None
    } else {
        Some(sess.alloc_buffer(total_raw)?)
    };
    let raw_buf = temp_raw.as_ref().unwrap_or(d_workspace);
    let raw_codes = DeviceMutPtr::from_buf_offset(raw_buf, 0);
    let raw_scales = DeviceMutPtr::from_buf_offset(raw_buf, codes_bytes);

    ops_tensor::quantize_fp16_to_nvfp4_raw(
        &OnecatQuantizeNvfp4Desc {
            src_fp16: weight.as_ptr(),
            row_indices: DevicePtr::null().as_typed_ptr::<i32>(),
            out_codes: raw_codes.as_mut_ptr(),
            out_scales: raw_scales.as_mut_ptr(),
            num_rows: n,
            k,
            global_scale,
        },
        stream,
    )?;

    let qpn2_codes = sess.alloc_buffer(codes_bytes)?;
    let qpn2_scales = sess.alloc_buffer(scales_bytes)?;
    ops_linear::repack_nvfp4_to_qpn2(
        sess,
        raw_codes.as_const(),
        raw_scales.as_const(),
        DeviceMutPtr::from_buf(&qpn2_codes),
        DeviceMutPtr::from_buf(&qpn2_scales),
        (n, k),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;

    let q_linear = LinearWeight::Nvfp4 {
        codes: DevicePtr::from_buf(&qpn2_codes),
        scales: DevicePtr::from_buf(&qpn2_scales),
        global_scale,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        n,
        k,
    };
    Ok((
        q_linear,
        Some(QuantizedMtpWeight {
            _codes: qpn2_codes,
            _scales: qpn2_scales,
        }),
    ))
}

fn quantize_kv_proj_to_qpn2(
    sess: &Session,
    kv: &KvProj,
    d_workspace: &DeviceBuffer,
    owned: &mut Vec<QuantizedMtpWeight>,
    stream: OnecatStream,
) -> Result<KvProj> {
    match kv {
        KvProj::Fused(w) => {
            let (qw, buf) = quantize_fp16_linear_to_qpn2(sess, *w, d_workspace, stream)?;
            if let Some(b) = buf {
                owned.push(b);
            }
            Ok(KvProj::Fused(qw))
        }
        KvProj::Separate { k_proj, v_proj } => {
            let (qk, bk) = quantize_fp16_linear_to_qpn2(sess, *k_proj, d_workspace, stream)?;
            if let Some(b) = bk {
                owned.push(b);
            }
            let (qv, bv) = quantize_fp16_linear_to_qpn2(sess, *v_proj, d_workspace, stream)?;
            if let Some(b) = bv {
                owned.push(b);
            }
            Ok(KvProj::Separate {
                k_proj: qk,
                v_proj: qv,
            })
        }
    }
}

pub(super) fn quantize_mtp_layer_weights(
    sess: &Session,
    weights: &MtpWeights,
    d_workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<Option<MtpQuantizedLayer>> {
    let mut owned = Vec::new();
    let (fc, b_fc) = quantize_fp16_linear_to_qpn2(sess, weights.fc, d_workspace, stream)?;
    if let Some(b) = b_fc {
        owned.push(b);
    }

    let attn_qkv = match &weights.attn_qkv {
        FullAttnQkvProj::FusedAll { qkv_gate, has_gate } => {
            let (qw, b) = quantize_fp16_linear_to_qpn2(sess, *qkv_gate, d_workspace, stream)?;
            if let Some(b) = b {
                owned.push(b);
            }
            FullAttnQkvProj::FusedAll {
                qkv_gate: qw,
                has_gate: *has_gate,
            }
        }
        FullAttnQkvProj::FusedQGate { q_qgate, kv } => {
            let (qw, b) = quantize_fp16_linear_to_qpn2(sess, *q_qgate, d_workspace, stream)?;
            if let Some(b) = b {
                owned.push(b);
            }
            let qkv = quantize_kv_proj_to_qpn2(sess, kv, d_workspace, &mut owned, stream)?;
            FullAttnQkvProj::FusedQGate {
                q_qgate: qw,
                kv: qkv,
            }
        }
        FullAttnQkvProj::Separate {
            q_proj,
            q_gate_proj,
            kv,
        } => {
            let (qq, bq) = quantize_fp16_linear_to_qpn2(sess, *q_proj, d_workspace, stream)?;
            if let Some(b) = bq {
                owned.push(b);
            }
            let qqgate = if let Some(g) = q_gate_proj {
                let (qg, bg) = quantize_fp16_linear_to_qpn2(sess, *g, d_workspace, stream)?;
                if let Some(b) = bg {
                    owned.push(b);
                }
                Some(qg)
            } else {
                None
            };
            let qkv = quantize_kv_proj_to_qpn2(sess, kv, d_workspace, &mut owned, stream)?;
            FullAttnQkvProj::Separate {
                q_proj: qq,
                q_gate_proj: qqgate,
                kv: qkv,
            }
        }
    };

    let (attn_o, b_o) = quantize_fp16_linear_to_qpn2(sess, weights.attn_o, d_workspace, stream)?;
    if let Some(b) = b_o {
        owned.push(b);
    }
    let (mlp_gate_up, b_gu) =
        quantize_fp16_linear_to_qpn2(sess, weights.mlp_gate_up, d_workspace, stream)?;
    if let Some(b) = b_gu {
        owned.push(b);
    }
    let (mlp_down, b_dn) =
        quantize_fp16_linear_to_qpn2(sess, weights.mlp_down, d_workspace, stream)?;
    if let Some(b) = b_dn {
        owned.push(b);
    }

    if owned.is_empty() {
        return Ok(None);
    }
    Ok(Some(MtpQuantizedLayer {
        _owned: owned,
        fc,
        attn_qkv,
        attn_o,
        mlp_gate_up,
        mlp_down,
    }))
}

fn prepack_kv_fp8(kv: &mut KvProj, ws: &DeviceBuffer, stream: OnecatStream) -> Result<usize> {
    let mut n = 0usize;
    match kv {
        KvProj::Fused(w) => {
            n += usize::from(prepack_fp8_qpn8_in_place(w, ws, stream)?);
        }
        KvProj::Separate { k_proj, v_proj } => {
            n += usize::from(prepack_fp8_qpn8_in_place(k_proj, ws, stream)?);
            n += usize::from(prepack_fp8_qpn8_in_place(v_proj, ws, stream)?);
        }
    }
    Ok(n)
}

fn prepack_full_attn_qkv_fp8(
    qkv: &mut FullAttnQkvProj,
    ws: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<usize> {
    let mut n = 0usize;
    match qkv {
        FullAttnQkvProj::FusedAll { qkv_gate, .. } => {
            n += usize::from(prepack_fp8_qpn8_in_place(qkv_gate, ws, stream)?);
        }
        FullAttnQkvProj::FusedQGate { q_qgate, kv } => {
            n += usize::from(prepack_fp8_qpn8_in_place(q_qgate, ws, stream)?);
            n += prepack_kv_fp8(kv, ws, stream)?;
        }
        FullAttnQkvProj::Separate {
            q_proj,
            q_gate_proj,
            kv,
        } => {
            n += usize::from(prepack_fp8_qpn8_in_place(q_proj, ws, stream)?);
            if let Some(g) = q_gate_proj {
                n += usize::from(prepack_fp8_qpn8_in_place(g, ws, stream)?);
            }
            n += prepack_kv_fp8(kv, ws, stream)?;
        }
    }
    Ok(n)
}

/// Boot-time in-place FP8 -> SM70 QPN8 prepack for all decoder layers + MTP layer
/// (zero extra persistent VRAM; reuses `d_workspace` scratch).
pub(super) fn prepack_qwen35_fp8_weights_in_place(
    layers: &mut [DecoderLayerWeights],
    mtp_weights: Option<&mut MtpWeights>,
    ws: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<usize> {
    let mut count = 0usize;
    for layer in layers.iter_mut() {
        match &mut layer.attn {
            AttnBlockWeights::Gdn(gdn) => {
                match &mut gdn.in_proj_qkvz {
                    GdnQkvzProj::Fused(w) => {
                        count += usize::from(prepack_fp8_qpn8_in_place(w, ws, stream)?);
                    }
                    GdnQkvzProj::Separate {
                        in_proj_qkv,
                        in_proj_z,
                    } => {
                        count += usize::from(prepack_fp8_qpn8_in_place(in_proj_qkv, ws, stream)?);
                        count += usize::from(prepack_fp8_qpn8_in_place(in_proj_z, ws, stream)?);
                    }
                }
                count += usize::from(prepack_fp8_qpn8_in_place(&mut gdn.out_proj, ws, stream)?);
            }
            AttnBlockWeights::Full(attn) => {
                count += prepack_full_attn_qkv_fp8(&mut attn.qkv, ws, stream)?;
                count += usize::from(prepack_fp8_qpn8_in_place(&mut attn.o_proj, ws, stream)?);
            }
        }
        match &mut layer.mlp {
            DenseMlpWeights::FusedGateUp {
                gate_up_proj,
                down_proj,
                ..
            } => {
                count += usize::from(prepack_fp8_qpn8_in_place(gate_up_proj, ws, stream)?);
                count += usize::from(prepack_fp8_qpn8_in_place(down_proj, ws, stream)?);
            }
            DenseMlpWeights::Separate {
                gate_proj,
                up_proj,
                down_proj,
                ..
            } => {
                count += usize::from(prepack_fp8_qpn8_in_place(gate_proj, ws, stream)?);
                count += usize::from(prepack_fp8_qpn8_in_place(up_proj, ws, stream)?);
                count += usize::from(prepack_fp8_qpn8_in_place(down_proj, ws, stream)?);
            }
        }
    }
    if let Some(mtp) = mtp_weights {
        count += usize::from(prepack_fp8_qpn8_in_place(&mut mtp.fc, ws, stream)?);
        count += prepack_full_attn_qkv_fp8(&mut mtp.attn_qkv, ws, stream)?;
        count += usize::from(prepack_fp8_qpn8_in_place(&mut mtp.attn_o, ws, stream)?);
        count += usize::from(prepack_fp8_qpn8_in_place(&mut mtp.mlp_gate_up, ws, stream)?);
        count += usize::from(prepack_fp8_qpn8_in_place(&mut mtp.mlp_down, ws, stream)?);
    }
    if count > 0 {
        ops_mem::stream_sync(stream)?;
    }
    Ok(count)
}
