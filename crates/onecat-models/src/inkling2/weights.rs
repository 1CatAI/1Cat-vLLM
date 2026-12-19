// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini top-level weight resolution.

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::blocks::{
    get_tensor_any, get_tensor_opt_any, resolve_dense_mlp, resolve_dense_qkv_proj, resolve_linear,
    resolve_linear_lm_head, resolve_linear_opt,
};

use super::moe::resolve_inkling2_moe_opt;
use super::types::{
    AttnResBlend, GqaMixerWeights, Inkling2LayerWeights, Inkling2Meta, Inkling2Mlp, LayerMixer,
    ResolvedWeights, SConvMixerWeights,
};
use super::weights_helpers::{
    resolve_attn_res_opt, resolve_attn_res_stack, resolve_loop_config, resolve_rel_attn_layer,
    resolve_sconv_op_opt,
};

pub(super) fn resolve_weights(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    stream: OnecatStream,
) -> Result<ResolvedWeights> {
    if model_cfg.num_hidden_layers == 0 {
        bail!("num_hidden_layers must be > 0 for Inkling2Rank");
    }
    let meta = Inkling2Meta::resolve(arena, model_cfg, stream)?;
    let tp_size = plan.tp_size;
    let vocab_size = model_cfg.vocab_size as i32;
    let hidden_size = model_cfg.hidden_size as i32;
    let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
    let local_kv_heads = (model_cfg.num_key_value_heads / tp_size).max(1) as i32;
    let head_dim = model_cfg.head_dim as i32;
    let q_dim_local = local_q_heads * head_dim;
    let kv_dim_local = local_kv_heads * head_dim;
    let default_kernel = model_cfg.linear_conv_kernel_dim.max(1) as i32;

    let embed_tokens = get_tensor_any(
        arena,
        &[
            "embed_tokens.weight",
            "model.embed_tokens.weight",
            "model.llm.embed.weight",
            "token_embd.weight",
        ],
    )?;
    let embed_norm = get_tensor_opt_any(
        arena,
        &[
            "embed_norm.weight",
            "model.embed_norm.weight",
            "model.llm.embed_norm.weight",
        ],
    );
    let (lm_head, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
        resolve_linear_lm_head(
            arena,
            &["lm_head", "model.llm.unembed", "output"],
            embed_tokens,
            model_cfg.tie_word_embeddings,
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
            "model.llm.norm.weight",
            "output_norm.weight",
        ],
    )?;
    let attn_res_stack = resolve_attn_res_stack(
        sess,
        arena,
        model_cfg.num_hidden_layers,
        hidden_size,
        &meta,
        stream,
    )?;
    let loop_cfg = resolve_loop_config(arena, model_cfg.num_hidden_layers, &meta)?;
    let final_attn_res = if attn_res_stack.is_some() {
        None
    } else {
        resolve_attn_res_opt(
            arena,
            &["attn_res.output_proj", "model.attn_res.output_proj"],
            &[
                "attn_res.output_alpha",
                "attn_res.output_weight",
                "model.attn_res.output_alpha",
                "model.attn_res.output_weight",
            ],
            hidden_size,
        )?
    };

    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    let mut sconv_specs: Vec<(i32, i32)> = Vec::new();
    let mut num_kv_layers = 0usize;
    let mut num_swa_kv_layers = 0usize;
    let mut max_swa_window = 0usize;
    let mut max_sconv_channels = 0usize;
    let mut max_moe_experts = 0i32;
    let mut max_moe_top_k = 0i32;
    let mut has_output_gate = false;
    let mut has_sconv_gate = false;
    let mut has_dynamic_sconv = false;
    let mut has_rel_attn = false;
    let mut has_separate_qkv_norms = false;
    let mut has_rel_r = false;
    let mut has_rel_sink = false;
    let mut has_attn_res = final_attn_res.is_some();
    let mut has_attn_res_proj = matches!(final_attn_res, Some(AttnResBlend::GateProj(_)));
    let mut needs_fused_proj = false;
    let mut needs_mlp_aux = false;
    let mut needs_dense_mlp_bufs = false;

    for i in 0..model_cfg.num_hidden_layers {
        let layer_passes = match &loop_cfg {
            Some(lc) if i >= lc.core_start && i < lc.core_end => lc.num_passes,
            _ => 1,
        };
        let q_in_norm = get_tensor_opt_any(
            arena,
            &[
                format!("layers.{i}.q_input_norm.weight"),
                format!("model.layers.{i}.q_input_norm.weight"),
            ],
        );
        let k_in_norm = get_tensor_opt_any(
            arena,
            &[
                format!("layers.{i}.k_input_norm.weight"),
                format!("model.layers.{i}.k_input_norm.weight"),
            ],
        );
        let v_in_norm = get_tensor_opt_any(
            arena,
            &[
                format!("layers.{i}.v_input_norm.weight"),
                format!("model.layers.{i}.v_input_norm.weight"),
            ],
        );
        let has_sep_norms = !q_in_norm.is_null() && !k_in_norm.is_null() && !v_in_norm.is_null();
        let in_norm = if has_sep_norms {
            q_in_norm
        } else {
            get_tensor_any(
                arena,
                &[
                    format!("layers.{i}.input_layernorm.weight"),
                    format!("model.layers.{i}.input_layernorm.weight"),
                    format!("layers.{i}.attn_norm.weight"),
                    format!("model.layers.{i}.attn_norm.weight"),
                ],
            )?
        };
        let post_norm = get_tensor_any(
            arena,
            &[
                format!("layers.{i}.post_attention_layernorm.weight"),
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                format!("layers.{i}.mlp_norm.weight"),
                format!("model.layers.{i}.mlp_norm.weight"),
            ],
        )?;

        let attn_res = if attn_res_stack.is_some() {
            None
        } else {
            resolve_attn_res_opt(
                arena,
                &[
                    format!("layers.{i}.attn_res_proj"),
                    format!("model.layers.{i}.attn_res_proj"),
                    format!("layers.{i}.attn_res.gate_proj"),
                    format!("layers.{i}.attn_res.proj"),
                ],
                &[
                    format!("layers.{i}.attn_res_alpha"),
                    format!("layers.{i}.attn_res.alpha"),
                    format!("layers.{i}.attn_res.weight"),
                    format!("model.layers.{i}.attn_res_alpha"),
                    format!("model.layers.{i}.attn_res.alpha"),
                    format!("model.layers.{i}.attn_res.weight"),
                ],
                hidden_size,
            )?
        };
        if let Some(ref blend) = attn_res {
            has_attn_res = true;
            if matches!(blend, AttnResBlend::GateProj(_)) {
                has_attn_res_proj = true;
            }
        }

        let attn_p = vec![
            format!("layers.{i}.self_attn"),
            format!("model.layers.{i}.self_attn"),
            format!("layers.{i}.attn"),
            format!("model.layers.{i}.attn"),
        ];
        let sconv_p = vec![
            format!("layers.{i}.sconv"),
            format!("model.layers.{i}.sconv"),
            format!("layers.{i}.short_conv"),
            format!("model.layers.{i}.short_conv"),
        ];
        let has_rel = resolve_linear_opt(arena, &attn_p, "wq_du").is_some();
        let has_gqa = resolve_linear_opt(arena, &attn_p, "qkv_gate_proj").is_some()
            || resolve_linear_opt(arena, &attn_p, "qkv_proj").is_some()
            || resolve_linear_opt(arena, &attn_p, "q_proj").is_some();
        let is_sconv_layer = !has_rel
            && (model_cfg.layer_types.get(i).copied() == Some(LayerKind::LinearAttention)
                || !has_gqa);

        let mixer = if has_rel {
            let mut rel = resolve_rel_attn_layer(
                sess,
                arena,
                model_cfg,
                &meta,
                i,
                hidden_size,
                local_q_heads,
                local_kv_heads,
                head_dim,
                default_kernel,
                layer_passes,
                &attn_p,
                q_in_norm,
                k_in_norm,
                v_in_norm,
                in_norm,
                has_sep_norms,
                Vec::with_capacity(layer_passes),
                &mut sconv_specs,
                &mut max_sconv_channels,
                &mut has_dynamic_sconv,
                stream,
            )?;
            let uses_swa_ring = rel.is_local && rel.sliding_window > 0;
            for _ in 0..layer_passes {
                if uses_swa_ring {
                    rel.kv_layer_indices.push(num_swa_kv_layers);
                    num_swa_kv_layers += 1;
                } else {
                    rel.kv_layer_indices.push(num_kv_layers);
                    num_kv_layers += 1;
                }
            }
            if uses_swa_ring {
                max_swa_window = max_swa_window.max(rel.sliding_window as usize);
            }
            has_rel_attn = true;
            has_separate_qkv_norms |= rel.has_separate_qkv_norms;
            has_output_gate |= rel.gate_attn.is_some();
            has_rel_r |= rel.wr_du.is_some();
            has_rel_sink |= rel.attn_sink_proj.is_some();
            LayerMixer::RelAttn(Box::new(rel))
        } else if is_sconv_layer {
            let sconv = resolve_sconv_op_opt(
                arena,
                &sconv_p,
                default_kernel,
                true,
                false,
                0,
                0,
                1,
                &mut sconv_specs,
            )?
            .ok_or_else(|| {
                anyhow::anyhow!("Inkling2 layer {i} is SConv but missing sconv weight")
            })?;
            let in_proj = resolve_linear_opt(arena, &sconv_p, "in_proj").map(|(w, _)| w);
            let has_gate = in_proj
                .as_ref()
                .is_some_and(|w| w.out_features() == 2 * sconv.channels);
            let (out_proj, out_bias) = match resolve_linear_opt(arena, &sconv_p, "out_proj") {
                Some((w, b)) => (Some(w), b),
                None => (None, DevicePtr::null()),
            };
            if let Some(ref ip) = in_proj {
                let n_out = ip.out_features();
                if n_out != sconv.channels && n_out != 2 * sconv.channels {
                    bail!(
                        "Inkling2 layer {i} sconv.in_proj out={n_out} != C/{}",
                        sconv.channels
                    );
                }
            } else if sconv.channels != hidden_size {
                bail!(
                    "Inkling2 layer {i} direct sconv C={} != H={hidden_size}",
                    sconv.channels
                );
            }
            if out_proj.is_none() && sconv.channels != hidden_size {
                bail!("Inkling2 layer {i} sconv without out_proj requires C=={hidden_size}");
            }
            max_sconv_channels = max_sconv_channels.max(sconv.channels as usize);
            has_sconv_gate |= has_gate;
            needs_fused_proj |= has_gate;
            LayerMixer::SConv(SConvMixerWeights {
                in_proj,
                has_gate,
                sconv,
                out_proj,
                out_bias,
            })
        } else {
            let kv_layer_idx = num_kv_layers;
            num_kv_layers += 1;
            let qkv = resolve_dense_qkv_proj(
                arena,
                &attn_p,
                q_dim_local,
                kv_dim_local,
                model_cfg.attn_output_gate,
            )?;
            let (o_proj, o_bias) = resolve_linear(arena, &attn_p, "o_proj")?;
            let q_norm_w = get_tensor_opt_any(
                arena,
                &[
                    format!("layers.{i}.self_attn.q_norm.weight"),
                    format!("model.layers.{i}.self_attn.q_norm.weight"),
                    format!("layers.{i}.attn.q_norm.weight"),
                ],
            );
            let k_norm_w = get_tensor_opt_any(
                arena,
                &[
                    format!("layers.{i}.self_attn.k_norm.weight"),
                    format!("model.layers.{i}.self_attn.k_norm.weight"),
                    format!("layers.{i}.attn.k_norm.weight"),
                ],
            );
            let attn_sconv = resolve_sconv_op_opt(
                arena,
                &[
                    format!("layers.{i}.attn_sconv"),
                    format!("model.layers.{i}.attn_sconv"),
                ],
                default_kernel,
                false,
                false,
                0,
                0,
                1,
                &mut sconv_specs,
            )?;
            if let Some(ref sc) = attn_sconv {
                if sc.channels != hidden_size {
                    bail!(
                        "Inkling2 layer {i} attn_sconv C={} != H={hidden_size}",
                        sc.channels
                    );
                }
                max_sconv_channels = max_sconv_channels.max(sc.channels as usize);
            }
            has_output_gate |= qkv.has_output_gate();
            needs_fused_proj |= qkv.uses_fused_buffer();
            LayerMixer::Gqa(GqaMixerWeights {
                qkv,
                q_norm_w,
                k_norm_w,
                o_proj,
                o_bias,
                kv_layer_idx,
                attn_sconv,
            })
        };

        let mlp = if let Some(moe) = resolve_inkling2_moe_opt(arena, i, hidden_size, &meta)? {
            max_moe_experts = max_moe_experts.max(moe.num_experts);
            max_moe_top_k = max_moe_top_k.max(moe.top_k);
            Inkling2Mlp::Moe(Box::new(moe))
        } else {
            let dense = resolve_dense_mlp(
                arena,
                &[format!("layers.{i}.mlp"), format!("model.layers.{i}.mlp")],
            )?;
            needs_mlp_aux |= dense.is_separate();
            needs_dense_mlp_bufs = true;
            Inkling2Mlp::Dense(dense)
        };

        let mlp_sconv = resolve_sconv_op_opt(
            arena,
            &[
                format!("layers.{i}.mlp_sconv"),
                format!("model.layers.{i}.mlp_sconv"),
            ],
            default_kernel,
            false,
            has_rel || attn_res_stack.is_some(),
            0,
            0,
            layer_passes,
            &mut sconv_specs,
        )?;
        if let Some(ref sc) = mlp_sconv {
            if sc.channels != hidden_size {
                bail!(
                    "Inkling2 layer {i} mlp_sconv C={} != H={hidden_size}",
                    sc.channels
                );
            }
            max_sconv_channels = max_sconv_channels.max(sc.channels as usize);
        }

        layers.push(Inkling2LayerWeights {
            input_layernorm: in_norm,
            post_attention_layernorm: post_norm,
            attn_res,
            mixer,
            mlp,
            mlp_sconv,
        });
    }

    let inter_local = layers[0].mlp.inter_local();
    if inter_local <= 0 {
        bail!("invalid resolved Inkling2 MLP inter_local={inter_local}");
    }
    let attn_res_block_size = attn_res_stack.as_ref().map_or(
        meta.n_layers_per_attn_res_block.min(layers.len()).max(1),
        |s| s.block_size,
    );
    let num_layer_visits = meta.num_layer_visits(layers.len());

    Ok(ResolvedWeights {
        meta,
        embed_tokens,
        embed_norm,
        lm_head,
        lm_head_vocab_local,
        lm_head_vocab_offset,
        lm_head_sharded,
        final_norm,
        final_attn_res,
        attn_res_stack,
        loop_cfg,
        layers,
        num_kv_layers,
        num_swa_kv_layers,
        max_swa_window,
        num_layer_visits,
        sconv_specs,
        inter_local,
        max_sconv_channels,
        max_moe_experts,
        max_moe_top_k,
        has_output_gate,
        has_sconv_gate,
        has_dynamic_sconv,
        has_rel_attn,
        has_separate_qkv_norms,
        has_rel_r,
        has_rel_sink,
        has_attn_res,
        has_attn_res_proj,
        attn_res_block_size,
        needs_fused_proj,
        needs_mlp_aux,
        needs_dense_mlp_bufs,
    })
}
