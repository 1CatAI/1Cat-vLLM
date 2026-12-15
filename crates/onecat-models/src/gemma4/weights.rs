// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Weight Binding from `WeightArena` (Dense E2B/E4B/31B,
// MoE 26B-A4B, YOCO KV-shared, K=V, Double-Wide MLP, PLE, and Q-only MTP).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatStream};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{
    get_tensor_any, get_tensor_opt_any, resolve_dense_mlp, resolve_linear, resolve_linear_lm_head,
    resolve_linear_opt,
};

use super::types::{
    Gemma4AttnKind, Gemma4AttnProj, Gemma4LayerWeights, Gemma4Meta, Gemma4MoeExperts,
    Gemma4MoeWeights, Gemma4MtpLayerWeights, Gemma4MtpWeights, Gemma4PleGlobalWeights,
    Gemma4PleLayerWeights, Gemma4Schedule, build_gemma4_schedule, validate_moe_layout_match,
};

pub(super) struct ResolvedGemma4Weights {
    pub(super) meta: Gemma4Meta,
    pub(super) schedule: Gemma4Schedule,
    pub(super) embed_tokens: DevicePtr,
    pub(super) lm_head: LinearWeight,
    pub(super) lm_head_vocab_local: i32,
    pub(super) lm_head_vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
    pub(super) final_norm: DevicePtr,
    pub(super) ple_global: Option<Gemma4PleGlobalWeights>,
    pub(super) layers: Vec<Gemma4LayerWeights>,
    pub(super) max_mlp_inter_local: i32,
    pub(super) moe_inter_local: i32,
    pub(super) mtp: Option<Gemma4MtpWeights>,
}

pub(super) fn resolve_gemma4_weights(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    stream: OnecatStream,
) -> Result<ResolvedGemma4Weights> {
    let tp_size = plan.tp_size;
    let meta = load_gemma4_meta(arena, model_cfg, tp_size, stream)?;
    let schedule = build_gemma4_schedule(&meta, tp_size)?;

    let vocab_size = meta.vocab_size as i32;
    let hidden_size = meta.hidden_size as i32;

    let embed_tokens = get_tensor_any(
        arena,
        &[
            "embed_tokens.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ],
    )?;
    let (lm_head, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
        resolve_linear_lm_head(
            arena,
            &["lm_head", "language_model.lm_head"],
            embed_tokens,
            meta.tie_word_embeddings,
            vocab_size,
            hidden_size,
            tp_size,
            rank,
        )?;
    let final_norm = get_tensor_any(
        arena,
        &[
            "norm.weight",
            "model.norm.weight",
            "model.language_model.norm.weight",
        ],
    )?;

    let ple_global = resolve_ple_global(arena, &meta)?;

    let mut layers = Vec::with_capacity(meta.num_hidden_layers);
    let mut max_mlp_inter_local = 0i32;
    let mut moe_inter_local = 0i32;

    for layer_plan in &schedule.layers {
        let i = layer_plan.layer_idx;
        let input_layernorm = req_layer_tensor(arena, i, "input_layernorm.weight")?;
        let post_attention_layernorm =
            req_layer_tensor(arena, i, "post_attention_layernorm.weight")?;
        let pre_feedforward_layernorm =
            req_layer_tensor(arena, i, "pre_feedforward_layernorm.weight")?;
        let post_feedforward_layernorm =
            req_layer_tensor(arena, i, "post_feedforward_layernorm.weight")?;
        let q_norm = opt_layer_tensor(arena, i, "self_attn.q_norm.weight");
        let k_norm = if layer_plan.is_kv_shared {
            DevicePtr::null()
        } else {
            opt_layer_tensor(arena, i, "self_attn.k_norm.weight")
        };

        let attn_p = layer_prefixes(i, "self_attn");
        let (q_proj, _) = resolve_linear(arena, &attn_p, "q_proj")?;
        let attn = if layer_plan.is_kv_shared {
            Gemma4AttnProj::QOnly { q_proj }
        } else {
            let (k_proj, _) = resolve_linear(arena, &attn_p, "k_proj")?;
            if let Some((v_proj, _)) = resolve_linear_opt(arena, &attn_p, "v_proj") {
                Gemma4AttnProj::FullQkv {
                    q_proj,
                    k_proj,
                    v_proj,
                }
            } else if layer_plan.is_k_eq_v {
                Gemma4AttnProj::KEqV { q_proj, k_proj }
            } else {
                bail!("layer {i} missing self_attn.v_proj and attention_k_eq_v=false");
            }
        };
        let (o_proj, _) = resolve_linear(arena, &attn_p, "o_proj")?;

        let mlp_p = layer_prefixes(i, "mlp");
        let mlp = resolve_dense_mlp(arena, &mlp_p)?;
        let mlp_inter_local = mlp.inter_local();
        max_mlp_inter_local = max_mlp_inter_local.max(mlp_inter_local);

        let moe = if meta.enable_moe_block {
            let m = resolve_moe_layer(arena, i, &meta)?;
            moe_inter_local = moe_inter_local.max(m.inter_local);
            Some(m)
        } else {
            None
        };

        let ple = if ple_global.is_some() {
            Some(Gemma4PleLayerWeights {
                input_gate: req_layer_tensor(arena, i, "per_layer_input_gate.weight")?,
                projection: req_layer_tensor(arena, i, "per_layer_projection.weight")?,
                post_norm: req_layer_tensor(arena, i, "post_per_layer_input_norm.weight")?,
            })
        } else {
            None
        };

        let layer_scalar = read_layer_scalar(arena, &format!("layers.{i}.layer_scalar"), stream)?;

        layers.push(Gemma4LayerWeights {
            plan: *layer_plan,
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            q_norm,
            k_norm,
            attn,
            o_proj,
            mlp,
            mlp_inter_local,
            moe,
            ple,
            layer_scalar,
        });
    }

    if max_mlp_inter_local <= 0 {
        bail!("invalid resolved Gemma 4 max_mlp_inter_local={max_mlp_inter_local}");
    }

    let mtp = resolve_mtp_weights(arena, &meta, &schedule, tp_size, stream)?;
    if let Some(ref mtp_w) = mtp {
        for ml in &mtp_w.layers {
            max_mlp_inter_local = max_mlp_inter_local.max(ml.mlp_inter_local);
        }
    }

    Ok(ResolvedGemma4Weights {
        meta,
        schedule,
        embed_tokens,
        lm_head,
        lm_head_vocab_local,
        lm_head_vocab_offset,
        lm_head_sharded,
        final_norm,
        ple_global,
        layers,
        max_mlp_inter_local,
        moe_inter_local,
        mtp,
    })
}

fn load_gemma4_meta(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    tp_size: usize,
    stream: OnecatStream,
) -> Result<Gemma4Meta> {
    if let Some((tm, ptr)) = arena.get_opt("gemma4.meta_json") {
        let raw =
            ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(ptr), tm.nbytes as usize, stream)?;
        return Gemma4Meta::from_json_bytes(&raw, model_cfg);
    }
    Ok(Gemma4Meta::infer_from_arena(arena, model_cfg, tp_size))
}

fn resolve_ple_global(
    arena: &WeightArena,
    meta: &Gemma4Meta,
) -> Result<Option<Gemma4PleGlobalWeights>> {
    if meta.hidden_size_per_layer_input == 0 {
        return Ok(None);
    }
    let Some(emb) = opt_any(
        arena,
        &[
            "embed_tokens_per_layer.weight",
            "model.embed_tokens_per_layer.weight",
        ],
    ) else {
        return Ok(None);
    };
    let proj = get_tensor_any(
        arena,
        &[
            "per_layer_model_projection.weight",
            "model.per_layer_model_projection.weight",
        ],
    )?;
    let norm = get_tensor_any(
        arena,
        &[
            "per_layer_projection_norm.weight",
            "model.per_layer_projection_norm.weight",
        ],
    )?;
    Ok(Some(Gemma4PleGlobalWeights {
        embed_tokens_per_layer: emb,
        per_layer_model_projection: proj,
        per_layer_projection_norm: norm,
        ple_dim: meta.hidden_size_per_layer_input as i32,
        ple_vocab: meta.vocab_size_per_layer_input as i32,
    }))
}

fn resolve_moe_layer(arena: &WeightArena, i: usize, meta: &Gemma4Meta) -> Result<Gemma4MoeWeights> {
    let post_ffn_norm_1 = req_layer_tensor(arena, i, "post_feedforward_layernorm_1.weight")?;
    let pre_ffn_norm_2 = req_layer_tensor(arena, i, "pre_feedforward_layernorm_2.weight")?;
    let post_ffn_norm_2 = req_layer_tensor(arena, i, "post_feedforward_layernorm_2.weight")?;
    let router_scale = req_layer_tensor(arena, i, "router.scale")?;
    let router_p = layer_prefixes(i, "router");
    let (router_proj, _) = resolve_linear(arena, &router_p, "proj")?;

    let pes_opt = [
        format!("layers.{i}.moe.per_expert_scale"),
        format!("model.layers.{i}.moe.per_expert_scale"),
        format!("model.language_model.layers.{i}.moe.per_expert_scale"),
    ]
    .iter()
    .find_map(|name| arena.get_opt(name));
    let per_expert_scale = if meta.moe_per_expert_scale_folded_in_w2 {
        DevicePtr::null()
    } else if let Some((tm, ptr)) = pes_opt {
        if tm.dtype != OnecatDtype::ONECAT_DTYPE_FP32
            || (tm.nbytes as usize) < meta.num_experts * std::mem::size_of::<f32>()
        {
            bail!(
                "layer {i} moe.per_expert_scale expected FP32[{}], got {:?} ({} bytes)",
                meta.num_experts,
                tm.dtype,
                tm.nbytes
            );
        }
        DevicePtr::from_raw(ptr)
    } else {
        DevicePtr::null()
    };

    let base = format!("layers.{i}.moe.experts");
    let (experts, inter_local) = resolve_moe_experts(arena, &base)?;
    experts.validate_gemma4_support(i, !per_expert_scale.is_null())?;

    Ok(Gemma4MoeWeights {
        post_ffn_norm_1,
        pre_ffn_norm_2,
        post_ffn_norm_2,
        router_scale,
        router_proj,
        per_expert_scale,
        experts,
        inter_local,
    })
}

fn resolve_moe_experts(arena: &WeightArena, base: &str) -> Result<(Gemma4MoeExperts, i32)> {
    // 1. WNA16 MoE (`w13.qweight` + `w13.scales`)
    if let Some((m13, p13)) = arena.get_opt(&format!("{base}.w13.qweight")) {
        if m13.shape.len() != 3 {
            bail!("expected 3D '{base}.w13.qweight', got {:?}", m13.shape);
        }
        let (s13_m, s13_p) = arena.get(&format!("{base}.w13.scales"))?;
        let (m2, p2) = arena.get(&format!("{base}.w2.qweight"))?;
        let (_, s2_p) = arena.get(&format!("{base}.w2.scales"))?;
        validate_moe_layout_match(base, "WNA16", m13.layout, m2.layout)?;
        let (z13_p, has_zp, zp_f16) =
            if let Some((zm, zp)) = arena.get_opt(&format!("{base}.w13.qzeros")) {
                (
                    DevicePtr::from_raw(zp),
                    true,
                    zm.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                )
            } else {
                (DevicePtr::null(), false, false)
            };
        let z2_p = arena
            .get_opt(&format!("{base}.w2.qzeros"))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let bits = if m13.dtype == OnecatDtype::ONECAT_DTYPE_W8A16 {
            8
        } else {
            4
        };
        let inter_local = (m13.shape[1] / 2) as i32;
        let k_hidden = m13.shape[2] as i32;
        let ng = s13_m.shape.get(2).copied().unwrap_or(1).max(1) as i32;
        let group_size = if m13.quant_group_size > 0 {
            m13.quant_group_size
        } else if k_hidden % ng == 0 {
            k_hidden / ng
        } else {
            128
        };
        return Ok((
            Gemma4MoeExperts::Wna16 {
                w13_qweight: DevicePtr::from_raw(p13),
                w13_scales: DevicePtr::from_raw(s13_p),
                w13_qzeros: z13_p,
                w2_qweight: DevicePtr::from_raw(p2),
                w2_scales: DevicePtr::from_raw(s2_p),
                w2_qzeros: z2_p,
                bits,
                group_size,
                has_zero_point: has_zp,
                zeros_are_fp16: zp_f16,
                layout: m13.layout,
            },
            inter_local,
        ));
    }

    // 2. NVFP4 MoE (`w13.weight_packed` + `w13.weight_scale`)
    if let Some((m13, p13)) = arena.get_opt(&format!("{base}.w13.weight_packed")) {
        if m13.shape.len() != 3 {
            bail!(
                "expected 3D '{base}.w13.weight_packed', got {:?}",
                m13.shape
            );
        }
        let (_, s13_p) = arena.get(&format!("{base}.w13.weight_scale"))?;
        let (m2, p2) = arena.get(&format!("{base}.w2.weight_packed"))?;
        let (_, s2_p) = arena.get(&format!("{base}.w2.weight_scale"))?;
        validate_moe_layout_match(base, "NVFP4", m13.layout, m2.layout)?;
        let w13_gscales = arena
            .get_opt(&format!("{base}.w13.weight_scale_2"))
            .or_else(|| arena.get_opt(&format!("{base}.w13.weight_gscales")))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let w2_gscales = arena
            .get_opt(&format!("{base}.w2.weight_scale_2"))
            .or_else(|| arena.get_opt(&format!("{base}.w2.weight_gscales")))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let layout = if m13.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
        } else {
            m13.layout
        };
        let w13_global_scale = if m13.global_scale != 0.0 {
            m13.global_scale
        } else {
            1.0
        };
        let w2_global_scale = if m2.global_scale != 0.0 {
            m2.global_scale
        } else {
            1.0
        };
        let inter_local = (m13.shape[1] / 2) as i32;
        return Ok((
            Gemma4MoeExperts::Nvfp4 {
                w13_codes: DevicePtr::from_raw(p13),
                w13_scales: DevicePtr::from_raw(s13_p),
                w13_gscales,
                w13_global_scale,
                w2_codes: DevicePtr::from_raw(p2),
                w2_scales: DevicePtr::from_raw(s2_p),
                w2_gscales,
                w2_global_scale,
                layout,
            },
            inter_local,
        ));
    }

    // 3. FP8 block MoE (`w13.weight` + `w13.weight_scale_inv`)
    let (m13, p13) = arena.get(&format!("{base}.w13.weight"))?;
    if m13.shape.len() != 3 {
        bail!("expected 3D '{base}.w13.weight', got {:?}", m13.shape);
    }
    let (m2, p2) = arena.get(&format!("{base}.w2.weight"))?;
    let inter_local = (m13.shape[1] / 2) as i32;
    if let Some((s13_m, s13_p)) = arena.get_opt(&format!("{base}.w13.weight_scale_inv")) {
        if s13_m.shape.len() != 3 {
            bail!(
                "expected 3D '{base}.w13.weight_scale_inv', got {:?}",
                s13_m.shape
            );
        }
        validate_moe_layout_match(base, "FP8", m13.layout, m2.layout)?;
        let (_, s2_p) = arena.get(&format!("{base}.w2.weight_scale_inv"))?;
        let block_n = (m13.shape[1] as i32 / s13_m.shape[1].max(1) as i32).max(1);
        let block_k = (m13.shape[2] as i32 / s13_m.shape[2].max(1) as i32).max(1);
        return Ok((
            Gemma4MoeExperts::Fp8 {
                w13_codes: DevicePtr::from_raw(p13),
                w13_scales: DevicePtr::from_raw(s13_p),
                w2_codes: DevicePtr::from_raw(p2),
                w2_scales: DevicePtr::from_raw(s2_p),
                layout: if m13.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
                    OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
                } else {
                    m13.layout
                },
                block_n,
                block_k,
            },
            inter_local,
        ));
    }

    // 4. Dense FP16 MoE (`w13.weight` + `w2.weight`)
    Ok((
        Gemma4MoeExperts::Fp16 {
            w13: DevicePtr::from_raw(p13),
            w2: DevicePtr::from_raw(p2),
        },
        inter_local,
    ))
}

fn resolve_mtp_weights(
    arena: &WeightArena,
    meta: &Gemma4Meta,
    schedule: &Gemma4Schedule,
    tp_size: usize,
    stream: OnecatStream,
) -> Result<Option<Gemma4MtpWeights>> {
    let Some((pre_m, pre_p)) = arena.get_opt("mtp.pre_projection.weight") else {
        return Ok(None);
    };
    let (_, post_p) = arena.get("mtp.post_projection.weight")?;
    let final_norm = get_tensor_any(arena, &["mtp.norm.weight"])?;
    let draft_hidden_size = pre_m.shape[0] as i32;
    let n_layers = meta.mtp_num_layers.max(1);

    let mut layers = Vec::with_capacity(n_layers);
    for j in 0..n_layers {
        let p = format!("mtp.layers.{j}");
        if !arena.has(&format!("{p}.input_layernorm.weight")) {
            break;
        }
        let attn_p = vec![format!("{p}.self_attn")];
        let (q_proj, _) = resolve_linear(arena, &attn_p, "q_proj")?;
        let (o_proj, _) = resolve_linear(arena, &attn_p, "o_proj")?;
        let mlp_p = vec![format!("{p}.mlp")];
        let mlp = resolve_dense_mlp(arena, &mlp_p)?;
        let mlp_inter_local = mlp.inter_local();

        let local_q = (meta.num_attention_heads / tp_size).max(1) as i32;
        let hd = q_proj.out_features() / local_q;
        let is_full = hd == meta.global_head_dim as i32 && meta.global_head_dim != meta.head_dim;
        let (kind, kv_slot, local_kv, sw) =
            if is_full && let Some(fs) = schedule.last_nonshared_full_slot {
                (
                    Gemma4AttnKind::Full,
                    fs,
                    (meta.num_global_key_value_heads / tp_size).max(1) as i32,
                    0,
                )
            } else if let Some(ss) = schedule.last_nonshared_sliding_slot {
                (
                    Gemma4AttnKind::Sliding,
                    ss,
                    (meta.num_key_value_heads / tp_size).max(1) as i32,
                    meta.sliding_window as i32,
                )
            } else if let Some(fs) = schedule.last_nonshared_full_slot {
                (
                    Gemma4AttnKind::Full,
                    fs,
                    (meta.num_global_key_value_heads / tp_size).max(1) as i32,
                    0,
                )
            } else {
                bail!("Gemma 4 MTP layer {j} found no non-shared backbone KV layer to share");
            };

        layers.push(Gemma4MtpLayerWeights {
            kind,
            head_dim: hd,
            local_kv_heads: local_kv,
            sliding_window: sw,
            kv_arena_slot_idx: kv_slot,
            input_layernorm: get_tensor_any(arena, &[format!("{p}.input_layernorm.weight")])?,
            post_attention_layernorm: get_tensor_any(
                arena,
                &[format!("{p}.post_attention_layernorm.weight")],
            )?,
            pre_feedforward_layernorm: get_tensor_any(
                arena,
                &[format!("{p}.pre_feedforward_layernorm.weight")],
            )?,
            post_feedforward_layernorm: get_tensor_any(
                arena,
                &[format!("{p}.post_feedforward_layernorm.weight")],
            )?,
            q_norm: get_tensor_opt_any(arena, &[format!("{p}.self_attn.q_norm.weight")]),
            q_proj,
            o_proj,
            mlp,
            mlp_inter_local,
            layer_scalar: read_layer_scalar(arena, &format!("{p}.layer_scalar"), stream)?,
        });
    }

    if layers.is_empty() {
        return Ok(None);
    }
    Ok(Some(Gemma4MtpWeights {
        draft_hidden_size,
        pre_projection: DevicePtr::from_raw(pre_p),
        post_projection: DevicePtr::from_raw(post_p),
        final_norm,
        layers,
    }))
}

fn read_layer_scalar(arena: &WeightArena, key: &str, stream: OnecatStream) -> Result<f32> {
    if let Some((tm, ptr)) = arena.get_opt(key) {
        if tm.dtype == OnecatDtype::ONECAT_DTYPE_FP32 && tm.nbytes >= 4 {
            let v = ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(ptr), 1, stream)?;
            return Ok(v.first().copied().unwrap_or(1.0));
        }
        if tm.dtype == OnecatDtype::ONECAT_DTYPE_FP16 && tm.nbytes >= 2 {
            let v = ops_mem::read_device_vec::<u16>(DevicePtr::from_raw(ptr), 1, stream)?;
            return Ok(v.first().map_or(1.0, |&h| crate::blocks::f16_to_f32(h)));
        }
    }
    Ok(1.0)
}

fn layer_prefixes(i: usize, sub: &str) -> Vec<String> {
    vec![
        format!("layers.{i}.{sub}"),
        format!("model.layers.{i}.{sub}"),
        format!("model.language_model.layers.{i}.{sub}"),
    ]
}

fn req_layer_tensor(arena: &WeightArena, i: usize, suf: &str) -> Result<DevicePtr> {
    get_tensor_any(
        arena,
        &[
            format!("layers.{i}.{suf}"),
            format!("model.layers.{i}.{suf}"),
            format!("model.language_model.layers.{i}.{suf}"),
        ],
    )
}

fn opt_layer_tensor(arena: &WeightArena, i: usize, suf: &str) -> DevicePtr {
    get_tensor_opt_any(
        arena,
        &[
            format!("layers.{i}.{suf}"),
            format!("model.layers.{i}.{suf}"),
            format!("model.language_model.layers.{i}.{suf}"),
        ],
    )
}

fn opt_any(arena: &WeightArena, names: &[&str]) -> Option<DevicePtr> {
    names
        .iter()
        .find_map(|&n| arena.get_opt(n).map(|(_, p)| DevicePtr::from_raw(p)))
}
