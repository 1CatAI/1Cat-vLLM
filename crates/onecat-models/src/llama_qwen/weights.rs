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

/// Reconciles `LlamaQwenRank` KV cache blocks against the actual loaded `.1cw` weight arena
/// (`weight_delta`) and runtime activation/workspace footprint so unpacked multimodal or
/// high-vocab checkpoints never OOM when pre-load weight formulas underestimate arena size.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_llama_qwen_kv_blocks(
    plan: &SM70ExecutionPlan,
    arena_bytes: usize,
    non_kv_runtime_bytes: usize,
    num_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
) -> Result<usize> {
    let data = (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let per_block = (num_layers * 2 * (data + scale))
        .max(plan.vram.kv_block_bytes as usize)
        .max(1);
    let weight_delta = arena_bytes.saturating_sub(plan.vram.estimated_weights_bytes as usize);
    let kv_after_delta = (plan.vram.kv_cache_bytes as usize).saturating_sub(weight_delta);
    let kv_budget = if plan.vram.usable_vram_bytes > 0 {
        let total_non_kv = arena_bytes.saturating_add(non_kv_runtime_bytes);
        kv_after_delta.min((plan.vram.usable_vram_bytes as usize).saturating_sub(total_non_kv))
    } else {
        kv_after_delta
    };
    let clamped = (kv_budget / per_block).min(plan.vram.num_kv_blocks);
    onecat_plan::VramBudget::require_blocks(clamped, 16)
}

#[cfg(test)]
mod tests {
    use super::resolve_llama_qwen_kv_blocks;
    use onecat_ops::DeviceInfo;
    use onecat_plan::{EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan};
    use serde_json::json;

    fn sample_llama_plan() -> SM70ExecutionPlan {
        let cfg_json = json!({
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "vocab_size": 152064,
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 32768
        });
        let model = ModelConfig::from_json_value(&cfg_json).unwrap();
        let hw = vec![DeviceInfo {
            device_id: 0,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * 1024 * 1024 * 1024,
            free_vram_bytes: 31 * 1024 * 1024 * 1024,
            nvlink_peers_mask: 0,
            p2p_peers_mask: 0,
            peer_atomic_mask: 0,
            can_map_host_memory: true,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        }];
        let cfg = EngineConfig {
            tp_size: 1,
            kv_codec: KvCodecKind::Fp16,
            ..EngineConfig::default()
        };
        SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap()
    }

    #[test]
    fn llama_qwen_kv_guard_preserves_exact_plan_and_clamps_weight_delta() {
        let plan = sample_llama_plan();
        let est = plan.vram.estimated_weights_bytes as usize;
        let act = plan.vram.activation_workspace_bytes as usize;

        // Exact weight match preserves planned block count with zero regression.
        let exact = resolve_llama_qwen_kv_blocks(&plan, est, act, 28, 16, 4, 128).unwrap();
        assert_eq!(exact, plan.vram.num_kv_blocks);

        // Unpacked model whose actual arena exceeds estimate by 4 GiB shrinks KV cleanly instead of OOM.
        let extra = 4usize * 1024 * 1024 * 1024;
        let shrunk = resolve_llama_qwen_kv_blocks(&plan, est + extra, act, 28, 16, 4, 128).unwrap();
        let block_bytes = plan.vram.kv_block_bytes as usize;
        assert!(shrunk < exact);
        assert!(exact - shrunk >= extra / block_bytes);

        // Exhausted VRAM fails closed cleanly rather than allocating past usable VRAM.
        let oom = resolve_llama_qwen_kv_blocks(
            &plan,
            plan.vram.usable_vram_bytes as usize,
            act,
            28,
            16,
            4,
            128,
        );
        assert!(oom.is_err());
    }
}
