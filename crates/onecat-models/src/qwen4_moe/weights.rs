// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE WeightArena tensor resolution (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout};
use onecat_plan::{LayerKind, ModelConfig};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::VocabParallelEmbed;

use super::types::{
    HcWeights, MoeExpertFormat, MoeExpertsWeights, MoeOrDenseMlp, QsaIndexerWeights,
    Qwen4AttnBlock, Qwen4AttnWeights, Qwen4GdnBa, Qwen4GdnWeights, Qwen4Layer,
};

pub(super) fn resolve_hc_weights(
    arena: &WeightArena,
    prefix: &str,
    require_inject: bool,
) -> Result<HcWeights> {
    let (norm_meta, hc_norm_raw) = arena.get(&format!("{prefix}.hc_norm.weight"))?;
    let down = LinearWeight::resolve(arena, &format!("{prefix}.input_mix_weight_down"))?;
    let up = LinearWeight::resolve(arena, &format!("{prefix}.input_mix_weight_up"))?;
    let inject = if require_inject {
        Some(LinearWeight::resolve(
            arena,
            &format!("{prefix}.block_inject_weight"),
        )?)
    } else {
        LinearWeight::resolve_opt(arena, &format!("{prefix}.block_inject_weight"))
    };
    let per_branch_norm = norm_meta.shape.first().copied().unwrap_or(0) == up.out_features() as i64;
    Ok(HcWeights {
        hc_norm: DevicePtr::from_raw(hc_norm_raw),
        down,
        up,
        inject,
        per_branch_norm,
        m8_down_packed: None,
        m8_down_has_inj: false,
        m8_up_packed: None,
        hcx1_down_packed: None,
        hcx1_inj_packed: None,
        hcx1_up_packed: None,
    })
}

pub(super) struct EmbedAndLmHead {
    pub(super) vocab_embed: VocabParallelEmbed,
    pub(super) lm_head: DevicePtr,
    pub(super) lm_head_vocab_local: i32,
    pub(super) lm_head_vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
    pub(super) final_norm: DevicePtr,
}

pub(super) fn resolve_embed_and_lm_head(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    rank: usize,
    tp_size: usize,
    vocab_size: i32,
    use_hc: bool,
) -> Result<EmbedAndLmHead> {
    let vocab_embed = VocabParallelEmbed::resolve_from_arena(
        arena,
        "embed_tokens.weight",
        vocab_size,
        model_cfg.hidden_size as i32,
        rank,
        tp_size,
    )?;
    let embed_tokens = vocab_embed.weight_ptr();
    let (lm_head, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) = match arena
        .get_opt("lm_head.weight")
    {
        Some((meta, p)) => {
            let n = meta.shape.first().copied().unwrap_or(vocab_size as i64) as i32;
            if n == vocab_size {
                (DevicePtr::from_raw(p), vocab_size, 0, false)
            } else if n > 0 && n * (tp_size as i32) == vocab_size {
                (DevicePtr::from_raw(p), n, (rank as i32) * n, true)
            } else {
                bail!(
                    "unexpected lm_head.weight dim0={n} for vocab_size={vocab_size} tp={tp_size}"
                );
            }
        }
        None if model_cfg.tie_word_embeddings => (
            embed_tokens,
            vocab_embed.vocab_local(),
            vocab_embed.vocab_offset(),
            vocab_embed.is_sharded(),
        ),
        None => bail!("lm_head.weight missing in .1cw arena"),
    };

    let final_norm = if use_hc {
        DevicePtr::null()
    } else {
        DevicePtr::from_raw(arena.get("norm.weight")?.1)
    };

    Ok(EmbedAndLmHead {
        vocab_embed,
        lm_head,
        lm_head_vocab_local,
        lm_head_vocab_offset,
        lm_head_sharded,
        final_norm,
    })
}

pub(super) struct ResolvedLayers {
    pub(super) layers: Vec<Qwen4Layer>,
    pub(super) num_kv_layers: usize,
    pub(super) num_gdn_layers: usize,
    pub(super) has_qsa_indexer: bool,
    pub(super) qsa_indexer_heads: i32,
    pub(super) qsa_indexer_dim: i32,
}

/// Resolves one Full/QSA attention block under `attn_prefix` (shared by target and MTP layers).
/// Returns `(weights, Some((idx_heads, idx_dim)))` when a QSA indexer is present.
pub(super) fn resolve_qsa_or_full_attn_weights(
    arena: &WeightArena,
    attn_prefix: &str,
    kv_layer_idx: usize,
    attn_output_gate: bool,
) -> Result<(Qwen4AttnWeights, Option<(i32, i32)>)> {
    let mut idx_dims = None;
    let indexer = if let Some(qk_proj) =
        LinearWeight::resolve_opt(arena, &format!("{attn_prefix}.indexer.index_qk_proj"))
    {
        let (q_meta, q_norm_w) = arena.get(&format!("{attn_prefix}.indexer.q_layernorm.weight"))?;
        let (_, k_norm_w) = arena.get(&format!("{attn_prefix}.indexer.k_layernorm.weight"))?;
        let idx_dim = q_meta.shape.first().copied().unwrap_or(128).max(1) as i32;
        let idx_heads = ((qk_proj.out_features() / idx_dim) - 1).max(1);
        idx_dims = Some((idx_heads, idx_dim));
        Some(QsaIndexerWeights {
            qk_proj,
            q_norm_w: DevicePtr::from_raw(q_norm_w),
            k_norm_w: DevicePtr::from_raw(k_norm_w),
        })
    } else {
        None
    };
    let q_gate_proj = if attn_output_gate
        || arena.has(&format!("{attn_prefix}.q_gate_proj.weight"))
        || arena.has(&format!("{attn_prefix}.q_gate_proj.weight_packed"))
        || arena.has(&format!("{attn_prefix}.q_gate_proj.qweight"))
    {
        LinearWeight::resolve_opt(arena, &format!("{attn_prefix}.q_gate_proj"))
    } else {
        None
    };
    let weights = Qwen4AttnWeights {
        q_proj: LinearWeight::resolve(arena, &format!("{attn_prefix}.q_proj"))?,
        q_gate_proj,
        k_proj: LinearWeight::resolve(arena, &format!("{attn_prefix}.k_proj"))?,
        v_proj: LinearWeight::resolve(arena, &format!("{attn_prefix}.v_proj"))?,
        o_proj: LinearWeight::resolve(arena, &format!("{attn_prefix}.o_proj"))?,
        m8_in_proj: None,
        m8_in_ns: [0; 5],
        m8_in_count: 0,
        m8_in_has_gate: false,
        m8_in_has_idx: false,
        m8_o_proj: None,
        q_norm_w: arena
            .get_opt(&format!("{attn_prefix}.q_norm.weight"))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p)),
        k_norm_w: arena
            .get_opt(&format!("{attn_prefix}.k_norm.weight"))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p)),
        indexer,
        kv_layer_idx,
    };
    Ok((weights, idx_dims))
}

/// Resolves one polymorphic MoE (FP8 / NVFP4 / Dense FP16-BF16 / WNA16 / GGUF) or Dense MLP
/// block under `mlp_prefix` (shared by target and MTP layers).
pub(super) fn resolve_mlp_block(arena: &WeightArena, mlp_prefix: &str) -> Result<MoeOrDenseMlp> {
    let w13_qweight_key = format!("{mlp_prefix}.experts.w13.qweight");
    let w13_packed_key = format!("{mlp_prefix}.experts.w13.weight_packed");
    let w13_weight_key = format!("{mlp_prefix}.experts.w13.weight");

    let has_moe =
        arena.has(&w13_qweight_key) || arena.has(&w13_packed_key) || arena.has(&w13_weight_key);
    if !has_moe {
        return Ok(MoeOrDenseMlp::Dense {
            gate_up: LinearWeight::resolve(arena, &format!("{mlp_prefix}.gate_up_proj"))?,
            down: LinearWeight::resolve(arena, &format!("{mlp_prefix}.down_proj"))?,
        });
    }

    let gate = LinearWeight::resolve(arena, &format!("{mlp_prefix}.gate"))?;
    let shared_gate = LinearWeight::resolve_opt(arena, &format!("{mlp_prefix}.shared_expert_gate"));
    let shared_gate_up =
        LinearWeight::resolve_opt(arena, &format!("{mlp_prefix}.shared_expert.gate_up_proj"));
    let shared_down =
        LinearWeight::resolve_opt(arena, &format!("{mlp_prefix}.shared_expert.down_proj"));

    let format = if let Some((w13_meta, w13_qw)) = arena.get_opt(&w13_qweight_key) {
        let (_, w2_qw) = arena.get(&format!("{mlp_prefix}.experts.w2.qweight"))?;
        let (s13_meta, w13_sc) = arena.get(&format!("{mlp_prefix}.experts.w13.scales"))?;
        let (_, w2_sc) = arena.get(&format!("{mlp_prefix}.experts.w2.scales"))?;
        let bits = match w13_meta.dtype {
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
            OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
            other => bail!("unsupported WNA16 MoE dtype {other:?} for '{w13_qweight_key}'"),
        };
        let pack_factor = (8 / bits).max(1);
        let hidden_k = (w13_meta.shape.get(2).copied().unwrap_or(0) as i32) * pack_factor;
        let group_size = if w13_meta.quant_group_size > 0 {
            w13_meta.quant_group_size
        } else if s13_meta.shape.len() >= 3 && s13_meta.shape[2] > 0 && hidden_k > 0 {
            (hidden_k / (s13_meta.shape[2] as i32)).max(1)
        } else {
            128
        };
        let (w13_qzeros, has_zero_point, zeros_are_fp16) = if let Some((z_meta, z_ptr)) =
            arena.get_opt(&format!("{mlp_prefix}.experts.w13.qzeros"))
        {
            (
                DevicePtr::from_raw(z_ptr),
                true,
                z_meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
            )
        } else {
            (DevicePtr::null(), false, false)
        };
        let w2_qzeros = arena
            .get_opt(&format!("{mlp_prefix}.experts.w2.qzeros"))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        MoeExpertFormat::Wna16 {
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
        }
    } else if let Some((w13_meta, w13_c)) = arena.get_opt(&w13_packed_key) {
        let (_, w13_s) = arena.get(&format!("{mlp_prefix}.experts.w13.weight_scale"))?;
        let (w2_meta, w2_c) = arena.get(&format!("{mlp_prefix}.experts.w2.weight_packed"))?;
        let (_, w2_s) = arena.get(&format!("{mlp_prefix}.experts.w2.weight_scale"))?;
        let w13_gscales = arena
            .get_opt(&format!("{mlp_prefix}.experts.w13.weight_scale_2"))
            .or_else(|| arena.get_opt(&format!("{mlp_prefix}.experts.w13.weight_gscales")))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let w2_gscales = arena
            .get_opt(&format!("{mlp_prefix}.experts.w2.weight_scale_2"))
            .or_else(|| arena.get_opt(&format!("{mlp_prefix}.experts.w2.weight_gscales")))
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let layout = if w13_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
        } else {
            w13_meta.layout
        };
        MoeExpertFormat::Nvfp4 {
            w13_codes: DevicePtr::from_raw(w13_c),
            w13_scales: DevicePtr::from_raw(w13_s),
            w13_gscales,
            w13_global_scale_host: if w13_meta.global_scale != 0.0 {
                w13_meta.global_scale
            } else {
                1.0
            },
            w2_codes: DevicePtr::from_raw(w2_c),
            w2_scales: DevicePtr::from_raw(w2_s),
            w2_gscales,
            w2_global_scale_host: if w2_meta.global_scale != 0.0 {
                w2_meta.global_scale
            } else {
                1.0
            },
            layout,
            vec4_interleaved: false,
            qpn_w13_codes: None,
            qpn_w13_scales: None,
            qpn_w2_codes: None,
            qpn_w2_scales: None,
            rw_packed: None,
            sw_packed: None,
        }
    } else {
        let (w13_meta, w13_raw) = arena.get(&w13_weight_key)?;
        let (w2_meta, w2_raw) = arena.get(&format!("{mlp_prefix}.experts.w2.weight"))?;
        if w13_meta.dtype == OnecatDtype::ONECAT_DTYPE_GGUF_RAW {
            let w13_type = w13_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF MoE '{w13_weight_key}' missing ggml_type metadata")
            })?;
            let w2_type = w2_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF MoE '{mlp_prefix}.experts.w2.weight' missing ggml_type")
            })?;
            MoeExpertFormat::GgufNative {
                w13_weight: DevicePtr::from_raw(w13_raw),
                w2_weight: DevicePtr::from_raw(w2_raw),
                w13_type,
                w2_type,
            }
        } else if let Some((s13_meta, w13_s)) =
            arena.get_opt(&format!("{mlp_prefix}.experts.w13.weight_scale_inv"))
        {
            let w2_scales = arena
                .get_opt(&format!("{mlp_prefix}.experts.w2.weight_scale_inv"))
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
            let block_n = if w13_meta.shape.len() >= 3
                && s13_meta.shape.len() >= 3
                && s13_meta.shape[1] > 0
            {
                ((w13_meta.shape[1] / s13_meta.shape[1]).max(1)) as i32
            } else {
                128
            };
            let block_k = if w13_meta.shape.len() >= 3
                && s13_meta.shape.len() >= 3
                && s13_meta.shape[2] > 0
            {
                ((w13_meta.shape[2] / s13_meta.shape[2]).max(1)) as i32
            } else {
                128
            };
            MoeExpertFormat::Fp8Block {
                w13_codes: DevicePtr::from_raw(w13_raw),
                w13_scales: DevicePtr::from_raw(w13_s),
                w2_codes: DevicePtr::from_raw(w2_raw),
                w2_scales,
                layout: w13_meta.layout,
                block_n,
                block_k,
                qpn8_prepacked: false,
                w13_scales_f16: None,
                w2_scales_f16: None,
                rw_packed: None,
                sw_packed: None,
            }
        } else {
            let weight_dtype = match w13_meta.dtype {
                OnecatDtype::ONECAT_DTYPE_BF16 => OnecatDtype::ONECAT_DTYPE_BF16,
                _ => OnecatDtype::ONECAT_DTYPE_FP16,
            };
            MoeExpertFormat::Dense {
                w13_weight: DevicePtr::from_raw(w13_raw),
                w2_weight: DevicePtr::from_raw(w2_raw),
                weight_dtype,
            }
        }
    };

    Ok(MoeOrDenseMlp::Moe(Box::new(MoeExpertsWeights {
        gate,
        format,
        shared_gate,
        shared_gate_up,
        shared_down,
    })))
}

pub(super) fn resolve_target_layers(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    use_hc: bool,
) -> Result<ResolvedLayers> {
    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    let mut num_kv_layers = 0usize;
    let mut num_gdn_layers = 0usize;
    let mut has_qsa_indexer = false;
    let mut qsa_indexer_heads = 4i32;
    let mut qsa_indexer_dim = 128i32;

    for i in 0..model_cfg.num_hidden_layers {
        let (input_layernorm, post_attention_layernorm, attn_hc, mlp_hc) = if use_hc {
            (
                DevicePtr::null(),
                DevicePtr::null(),
                Some(resolve_hc_weights(
                    arena,
                    &format!("layers.{i}.attn_hyper_connection"),
                    true,
                )?),
                Some(resolve_hc_weights(
                    arena,
                    &format!("layers.{i}.mlp_hyper_connection"),
                    true,
                )?),
            )
        } else {
            (
                DevicePtr::from_raw(arena.get(&format!("layers.{i}.input_layernorm.weight"))?.1),
                DevicePtr::from_raw(
                    arena
                        .get(&format!("layers.{i}.post_attention_layernorm.weight"))?
                        .1,
                ),
                None,
                None,
            )
        };

        let attn = match model_cfg
            .layer_types
            .get(i)
            .copied()
            .unwrap_or(LayerKind::FullAttention)
        {
            LayerKind::LinearAttention => {
                let gdn_state_idx = num_gdn_layers;
                num_gdn_layers += 1;
                let (_, conv_weight) =
                    arena.get(&format!("layers.{i}.linear_attn.conv1d.weight"))?;
                let conv_bias = arena
                    .get_opt(&format!("layers.{i}.linear_attn.conv1d.bias"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let (_, a_log) = arena.get(&format!("layers.{i}.linear_attn.A_log"))?;
                let (_, dt_bias) = arena.get(&format!("layers.{i}.linear_attn.dt_bias"))?;
                let (_, norm_weight) = arena.get(&format!("layers.{i}.linear_attn.norm.weight"))?;
                let in_proj_ba = if let Some(fused_ba) =
                    LinearWeight::resolve_opt(arena, &format!("layers.{i}.linear_attn.in_proj_ba"))
                {
                    Qwen4GdnBa::Fused(fused_ba)
                } else {
                    Qwen4GdnBa::Separate {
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
                Qwen4AttnBlock::Gdn(Qwen4GdnWeights {
                    in_proj_qkv: LinearWeight::resolve(
                        arena,
                        &format!("layers.{i}.linear_attn.in_proj_qkv"),
                    )?,
                    in_proj_z: LinearWeight::resolve(
                        arena,
                        &format!("layers.{i}.linear_attn.in_proj_z"),
                    )?,
                    in_proj_ba,
                    out_proj: LinearWeight::resolve(
                        arena,
                        &format!("layers.{i}.linear_attn.out_proj"),
                    )?,
                    m8_in_proj: None,
                    m8_in_ns: [0; 2],
                    m8_in_ba_fused: false,
                    m8_ba_fp16: None,
                    m8_ba_n: 0,
                    m8_out_proj: None,
                    conv_weight: DevicePtr::from_raw(conv_weight),
                    conv_bias,
                    a_log: DevicePtr::from_raw(a_log),
                    dt_bias: DevicePtr::from_raw(dt_bias),
                    norm_weight: DevicePtr::from_raw(norm_weight),
                    gdn_state_idx,
                })
            }
            _ => {
                let kv_layer_idx = num_kv_layers;
                num_kv_layers += 1;
                let (attn_w, idx_dims) = resolve_qsa_or_full_attn_weights(
                    arena,
                    &format!("layers.{i}.self_attn"),
                    kv_layer_idx,
                    model_cfg.attn_output_gate,
                )?;
                if let Some((ih, id)) = idx_dims {
                    has_qsa_indexer = true;
                    qsa_indexer_heads = ih;
                    qsa_indexer_dim = id;
                }
                Qwen4AttnBlock::FullOrQsa(attn_w)
            }
        };

        let mlp = resolve_mlp_block(arena, &format!("layers.{i}.mlp"))?;

        layers.push(Qwen4Layer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc,
            mlp_hc,
            attn,
            mlp,
        });
    }

    Ok(ResolvedLayers {
        layers,
        num_kv_layers,
        num_gdn_layers,
        has_qsa_indexer,
        qsa_indexer_heads,
        qsa_indexer_dim,
    })
}
