// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic Llama / Qwen / Mistral dense GQA weight binding.

use anyhow::{Result, bail};
use onecat_ops::DevicePtr;
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{
    DenseMlpWeights, DenseQkvProj, get_tensor_any, get_tensor_opt_any, resolve_dense_mlp,
    resolve_dense_qkv_proj, resolve_linear, resolve_linear_lm_head,
};

pub(super) struct LlamaQwenLayerWeights {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) qkv: DenseQkvProj,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) o_proj: LinearWeight,
    pub(super) o_bias: DevicePtr,
    pub(super) mlp: DenseMlpWeights,
}

pub(super) struct ResolvedWeights {
    pub(super) embed_tokens: DevicePtr,
    pub(super) lm_head: LinearWeight,
    pub(super) lm_head_vocab_local: i32,
    pub(super) lm_head_vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<LlamaQwenLayerWeights>,
    pub(super) inter_local: i32,
    pub(super) has_output_gate: bool,
    pub(super) needs_fused_proj: bool,
    pub(super) needs_mlp_aux: bool,
}

pub(super) fn resolve_weights(
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<ResolvedWeights> {
    if model_cfg.num_hidden_layers == 0 {
        bail!("num_hidden_layers must be > 0 for LlamaQwenRank");
    }
    let tp_size = plan.tp_size;
    let vocab_size = model_cfg.vocab_size as i32;
    let hidden_size = model_cfg.hidden_size as i32;
    let q_dim_local = ((model_cfg.num_attention_heads / tp_size) * model_cfg.head_dim) as i32;
    let kv_dim_local =
        ((model_cfg.num_key_value_heads / tp_size).max(1) * model_cfg.head_dim) as i32;

    let embed_tokens = get_tensor_any(
        arena,
        &[
            "embed_tokens.weight",
            "model.embed_tokens.weight",
            "token_embd.weight",
        ],
    )?;

    let (lm_head, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
        resolve_linear_lm_head(
            arena,
            &["lm_head", "output"],
            embed_tokens,
            model_cfg.tie_word_embeddings,
            vocab_size,
            hidden_size,
            tp_size,
            rank,
        )?;

    let final_norm = get_tensor_any(
        arena,
        &["norm.weight", "model.norm.weight", "output_norm.weight"],
    )?;

    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    let mut has_output_gate = false;
    let mut needs_fused_proj = false;
    let mut needs_mlp_aux = false;

    for i in 0..model_cfg.num_hidden_layers {
        let in_norm = get_tensor_any(
            arena,
            &[
                format!("layers.{i}.input_layernorm.weight"),
                format!("model.layers.{i}.input_layernorm.weight"),
            ],
        )?;
        let post_norm = get_tensor_any(
            arena,
            &[
                format!("layers.{i}.post_attention_layernorm.weight"),
                format!("model.layers.{i}.post_attention_layernorm.weight"),
            ],
        )?;
        let attn_p = vec![
            format!("layers.{i}.self_attn"),
            format!("model.layers.{i}.self_attn"),
        ];
        let mlp_p = vec![format!("layers.{i}.mlp"), format!("model.layers.{i}.mlp")];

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
            ],
        );
        let k_norm_w = get_tensor_opt_any(
            arena,
            &[
                format!("layers.{i}.self_attn.k_norm.weight"),
                format!("model.layers.{i}.self_attn.k_norm.weight"),
            ],
        );
        let mlp = resolve_dense_mlp(arena, &mlp_p)?;

        has_output_gate |= qkv.has_output_gate();
        needs_fused_proj |= qkv.uses_fused_buffer();
        needs_mlp_aux |= mlp.is_separate();

        layers.push(LlamaQwenLayerWeights {
            input_layernorm: in_norm,
            post_attention_layernorm: post_norm,
            qkv,
            q_norm_w,
            k_norm_w,
            o_proj,
            o_bias,
            mlp,
        });
    }

    let inter_local = layers[0].mlp.inter_local();
    if inter_local <= 0 {
        bail!("invalid resolved MLP inter_local={inter_local}");
    }

    Ok(ResolvedWeights {
        embed_tokens,
        lm_head,
        lm_head_vocab_local,
        lm_head_vocab_offset,
        lm_head_sharded,
        final_norm,
        layers,
        inter_local,
        has_output_gate,
        needs_fused_proj,
        needs_mlp_aux,
    })
}
