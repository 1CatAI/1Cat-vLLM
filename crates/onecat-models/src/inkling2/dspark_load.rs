// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini DSpark-7 weight loader, DFlare feature mixer & context KV commit.

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQkNormRopeKvDesc,
    OnecatSpecMixRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};
use onecat_plan::SM70ExecutionPlan;
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    DenseMlpWeights, PagedKvArena, get_tensor_any, get_tensor_opt_any, resolve_dense_mlp,
    resolve_linear,
};

use super::dspark_markov::RnnMarkovHead;

/// Magic header for `dspark.config_meta` FP32 tensor packed by `pack_inkling2.rs`.
pub const DSPARK_META_MAGIC: f32 = 202607.0;
pub const DSPARK_META_MIN_LEN: usize = 12;

pub(super) struct Inkling2DSparkLayer {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) dflare_norm: DevicePtr,
    pub(super) qkv_proj: LinearWeight,
    pub(super) kv_proj_ctx: LinearWeight,
    pub(super) o_proj: LinearWeight,
    pub(super) q_norm: DevicePtr,
    pub(super) k_norm: DevicePtr,
    pub(super) k_norm_ctx: DevicePtr,
    pub(super) mlp: DenseMlpWeights,
    pub(super) sliding_window: i32,
    pub(super) is_local: bool,
    pub(super) kv_layer_idx: usize,
}

/// Resolved pre-allocation KV budget info for DSpark draft layers.
#[derive(Debug, Clone, Copy)]
pub(super) struct DSparkKvBudget {
    pub(super) global_bytes_per_block: usize,
    pub(super) num_swa_layers: usize,
    pub(super) swa_window: usize,
    pub(super) local_kv_heads: usize,
    pub(super) head_dim: usize,
}

/// Legacy pre-folded BF16 Markov head weights (kept for backward compatibility with older packs).
pub(super) struct LegacyMarkovWeights {
    pub(super) markov_embed: DevicePtr,
    pub(super) markov_head_bf16: DevicePtr,
    pub(super) markov_rank: i32,
}

pub(super) struct Inkling2DSparkState {
    pub(super) draft_block_size: usize,
    pub(super) num_spec: usize,
    pub(super) max_batch: usize,
    pub(super) max_step_tokens: usize,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) inter_local: i32,
    pub(super) rms_eps: f32,
    pub(super) target_layer_ids: Vec<i32>,
    pub(super) layers: Vec<Inkling2DSparkLayer>,
    pub(super) mask_embed: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) rnn_markov: Option<RnnMarkovHead>,
    pub(super) legacy_markov: Option<LegacyMarkovWeights>,

    // Dedicated draft KV cache + RoPE + contiguous DFlare feature tap buffers
    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    pub(super) swa_kv_arena: Option<PagedKvArena>,
    pub(super) prefix_swa_kv_arena: Option<PagedKvArena>,
    /// Softmax-normalized `fuse_alpha` `[num_draft_layers + 1, num_taps]` FP32.
    pub(super) d_fuse_alpha: DeviceBuffer,
    /// Contiguous target feature taps `[num_taps, max_step_tokens, H]` FP16.
    pub(super) d_aux_taps: DeviceBuffer,
    pub(super) d_aux_mixed: DeviceBuffer,

    // Draft execution & staging buffers
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_fused_proj: DeviceBuffer,
    pub(super) d_q: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_mlp_aux: DeviceBuffer,
    pub(super) d_zero_ids: DeviceBuffer,
    pub(super) d_anchor_ids: DeviceBuffer,
    pub(super) d_anchor_embed: DeviceBuffer,
    pub(super) d_draft_positions: DeviceBuffer,
    pub(super) d_draft_slots: DeviceBuffer,
    pub(super) d_draft_block_table: DeviceBuffer,
    pub(super) d_draft_seq_lens: DeviceBuffer,
    pub(super) d_draft_q_start: DeviceBuffer,
    pub(super) d_ctx_positions: DeviceBuffer,
    pub(super) d_ctx_slots: DeviceBuffer,
    pub(super) d_swa_ctx_slots: DeviceBuffer,

    // Legacy folded Markov head scratch + draft token output buffer
    pub(super) d_markov_prev: DeviceBuffer,
    pub(super) d_markov_local_pair: DeviceBuffer,
    pub(super) d_markov_gather_pair: DeviceBuffer,
    pub(super) d_markov_state_ws: DeviceBuffer,
    pub(super) d_draft_out: DeviceBuffer,

    // Last verify step metadata for post-verify context KV & `f_rnn` commit
    pub(super) last_verify_slots: Vec<i32>,
    pub(super) last_verify_swa_slots: Vec<i32>,
    pub(super) last_verify_positions: Vec<i32>,
    pub(super) last_verify_mtp_slots: Vec<i32>,
    pub(super) last_verify_b: usize,
    pub(super) last_verify_k1: usize,
}

fn softmax_rows_flat(flat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let slice = &flat[r * cols..(r + 1) * cols];
        let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = slice.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-20);
        for e in &mut exps {
            *e /= sum;
        }
        out.extend_from_slice(&exps);
    }
    out
}

impl Inkling2DSparkState {
    /// Inspects `dspark.config_meta` (if present) to return global per-block bytes and SWA budget
    /// before allocating the main and draft KV arenas so both share `plan.vram.kv_cache_bytes` cleanly.
    pub(super) fn peek_kv_budget(
        arena: &WeightArena,
        plan: &SM70ExecutionPlan,
        block_size: usize,
        stream: OnecatStream,
    ) -> Result<Option<DSparkKvBudget>> {
        let Some((meta_t, meta_ptr)) = arena.get_opt("dspark.config_meta") else {
            return Ok(None);
        };
        let meta_len: usize = meta_t.shape.iter().copied().product::<i64>().max(0) as usize;
        if meta_len < DSPARK_META_MIN_LEN {
            return Ok(None);
        }
        let meta =
            ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(meta_ptr), meta_len, stream)?;
        if (meta[0] - DSPARK_META_MAGIC).abs() > 0.5 {
            return Ok(None);
        }
        let tp_size = plan.tp_size.max(1);
        let draft_block_size = (meta[1].round() as usize).max(2);
        let num_draft_layers = (meta[2].round() as usize).max(1);
        let total_kv_heads = (meta[4].round() as usize).max(tp_size);
        let head_dim = (meta[5].round() as usize).max(16);
        let sliding_window_cfg = meta[7].round().max(0.0) as usize;
        let local_layer_mask = meta[10].round().max(0.0) as u64;
        let mut num_global_layers = 0usize;
        let mut num_swa_layers = 0usize;
        for l in 0..num_draft_layers {
            let is_local = ((local_layer_mask >> (l as u64)) & 1) != 0 && sliding_window_cfg > 0;
            if is_local {
                num_swa_layers += 1;
            } else {
                num_global_layers += 1;
            }
        }
        let local_kv_heads = (total_kv_heads / tp_size).max(1);
        let ds_codec = if plan.kv_codec == onecat_plan::KvCodecKind::Tq4Nc {
            onecat_plan::KvCodecKind::Fp8E4m3
        } else {
            plan.kv_codec
        };
        let data = (block_size * local_kv_heads * head_dim * ds_codec.bytes_per_elem_x2()) / 2;
        let scale = if ds_codec.has_scales() {
            block_size * local_kv_heads * std::mem::size_of::<f32>()
        } else {
            0
        };
        let swa_window = if num_swa_layers > 0 {
            sliding_window_cfg + draft_block_size
        } else {
            0
        };
        Ok(Some(DSparkKvBudget {
            global_bytes_per_block: num_global_layers * 2 * (data + scale),
            num_swa_layers,
            swa_window,
            local_kv_heads,
            head_dim,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_load(
        sess: &Session,
        arena: &WeightArena,
        plan: &SM70ExecutionPlan,
        hidden_size: i32,
        num_target_visits: usize,
        rms_eps: f32,
        max_step_tokens: usize,
        max_batch_in: usize,
        max_blocks_per_seq_cap: usize,
        total_kv_blocks: usize,
        swa_ring_total_blocks: usize,
        swa_prefix_total_blocks: usize,
        rank: usize,
        lm_head_fp16: Option<DevicePtr>,
        vocab_local: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some((meta_t, meta_ptr)) = arena.get_opt("dspark.config_meta") else {
            return Ok(None);
        };
        let meta_len: usize = meta_t.shape.iter().copied().product::<i64>().max(0) as usize;
        if meta_len < DSPARK_META_MIN_LEN {
            return Ok(None);
        }
        let meta =
            ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(meta_ptr), meta_len, stream)?;
        if (meta[0] - DSPARK_META_MAGIC).abs() > 0.5 {
            return Ok(None);
        }

        let tp_size = plan.tp_size;
        let draft_block_size = (meta[1].round() as usize).max(2);
        let num_spec = draft_block_size - 1;
        let num_draft_layers = (meta[2].round() as usize).max(1);
        let total_q_heads = (meta[3].round() as usize).max(tp_size);
        let total_kv_heads = (meta[4].round() as usize).max(tp_size);
        let head_dim = (meta[5].round() as i32).max(16);
        let sliding_window_cfg = meta[7].round().max(0.0) as i32;
        let rope_theta = f64::from(if meta[8] > 0.0 { meta[8] } else { 100_000.0 });
        let markov_rank = meta[9].round().max(0.0) as i32;
        let local_layer_mask = meta[10].round().max(0.0) as u64;
        let num_taps = (meta[11].round() as usize).max(1);

        let mut target_layer_ids = Vec::with_capacity(num_taps);
        for t in 0..num_taps {
            let id = meta
                .get(12 + t)
                .map_or(num_target_visits as i32, |&v| v.round() as i32);
            target_layer_ids.push(id);
        }

        let local_q_heads = (total_q_heads / tp_size).max(1) as i32;
        let local_kv_heads = (total_kv_heads / tp_size).max(1) as i32;
        let mask_embed = get_tensor_any(arena, &["dspark.mask_embed", "dspark.mask_embed.weight"])?;
        let final_norm = get_tensor_any(arena, &["dspark.norm.weight"])?;

        let mut layers = Vec::with_capacity(num_draft_layers);
        let mut needs_mlp_aux = false;
        let mut num_global_draft_layers = 0usize;
        let mut num_swa_draft_layers = 0usize;
        for l in 0..num_draft_layers {
            let lp = format!("dspark.layers.{l}");
            let input_layernorm = get_tensor_any(arena, &[format!("{lp}.input_layernorm.weight")])?;
            let post_attention_layernorm =
                get_tensor_any(arena, &[format!("{lp}.post_attention_layernorm.weight")])?;
            let dflare_norm = get_tensor_any(arena, &[format!("{lp}.dflare_norm.weight")])?;
            let attn_p = vec![format!("{lp}.self_attn")];
            let (qkv_proj, _) = resolve_linear(arena, &attn_p, "qkv_proj")?;
            let (kv_proj_ctx, _) = resolve_linear(arena, &attn_p, "kv_proj_ctx")?;
            let (o_proj, _) = resolve_linear(arena, &attn_p, "o_proj")?;
            let q_norm = get_tensor_opt_any(arena, &[format!("{lp}.self_attn.q_norm.weight")]);
            let k_norm = get_tensor_opt_any(arena, &[format!("{lp}.self_attn.k_norm.weight")]);
            let k_norm_ctx =
                get_tensor_opt_any(arena, &[format!("{lp}.self_attn.k_norm_ctx.weight")]);
            let mlp = resolve_dense_mlp(arena, &[format!("{lp}.mlp")])?;
            needs_mlp_aux |= mlp.is_separate();
            let is_local = ((local_layer_mask >> (l as u64)) & 1) != 0 && sliding_window_cfg > 0;
            let sliding_window = if is_local {
                sliding_window_cfg + draft_block_size as i32
            } else {
                0
            };
            let uses_swa = is_local && swa_ring_total_blocks > 0;
            let kv_layer_idx = if uses_swa {
                let idx = num_swa_draft_layers;
                num_swa_draft_layers += 1;
                idx
            } else {
                let idx = num_global_draft_layers;
                num_global_draft_layers += 1;
                idx
            };
            layers.push(Inkling2DSparkLayer {
                input_layernorm,
                post_attention_layernorm,
                dflare_norm,
                qkv_proj,
                kv_proj_ctx,
                o_proj,
                q_norm,
                k_norm,
                k_norm_ctx,
                mlp,
                sliding_window,
                is_local: uses_swa,
                kv_layer_idx,
            });
        }
        let inter_local = layers[0].mlp.inter_local();

        let fuse_rows = num_draft_layers + 1;
        let fuse_alpha_flat = if let Some((fw_meta, fw_ptr)) = arena.get_opt("dspark.fuse_weight") {
            let elems = fuse_rows * num_taps;
            let raw_f32 = if fw_meta.dtype == OnecatDtype::ONECAT_DTYPE_FP32 {
                ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(fw_ptr), elems, stream)?
            } else {
                let raw_f16 =
                    ops_mem::read_device_vec::<u16>(DevicePtr::from_raw(fw_ptr), elems, stream)?;
                raw_f16.into_iter().map(crate::blocks::f16_to_f32).collect()
            };
            softmax_rows_flat(&raw_f32, fuse_rows, num_taps)
        } else {
            vec![1.0f32 / (num_taps as f32); fuse_rows * num_taps]
        };
        let d_fuse_alpha = sess.alloc_buffer(fuse_alpha_flat.len() * 4)?;
        d_fuse_alpha.copy_from_host_slice(&fuse_alpha_flat, stream)?;

        let max_batch = max_batch_in.clamp(1, 16);
        let rnn_markov = RnnMarkovHead::try_build(
            sess,
            arena,
            markov_rank,
            hidden_size,
            max_batch,
            num_spec,
            lm_head_fp16,
            vocab_local,
            stream,
        )?;
        let markov_embed = get_tensor_opt_any(arena, &["dspark.markov_embed.weight"]);
        let markov_head_bf16 = get_tensor_opt_any(arena, &["dspark.markov_head.weight"]);
        let legacy_markov =
            if rnn_markov.is_none() && !markov_embed.is_null() && !markov_head_bf16.is_null() {
                Some(LegacyMarkovWeights {
                    markov_embed,
                    markov_head_bf16,
                    markov_rank: markov_rank.max(1),
                })
            } else {
                None
            };

        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache =
            sess.alloc_buffer(max_pos * (head_dim as usize) * std::mem::size_of::<f32>())?;
        ops_attention::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            head_dim,
            rope_theta,
            1.0,
            stream,
        )?;
        let ds_codec = if plan.kv_codec == onecat_plan::KvCodecKind::Tq4Nc {
            onecat_plan::KvCodecKind::Fp8E4m3
        } else {
            plan.kv_codec
        };
        let kv_arena = PagedKvArena::alloc(
            sess,
            num_global_draft_layers,
            total_kv_blocks.max(16),
            plan.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            ds_codec,
            stream,
        )?;
        let swa_kv_arena = if num_swa_draft_layers > 0 && swa_ring_total_blocks > 0 {
            Some(PagedKvArena::alloc(
                sess,
                num_swa_draft_layers,
                swa_ring_total_blocks,
                plan.block_size,
                local_kv_heads as usize,
                head_dim as usize,
                ds_codec,
                stream,
            )?)
        } else {
            None
        };
        let prefix_swa_kv_arena = if num_swa_draft_layers > 0 && swa_prefix_total_blocks > 0 {
            Some(PagedKvArena::alloc(
                sess,
                num_swa_draft_layers,
                swa_prefix_total_blocks,
                plan.block_size,
                local_kv_heads as usize,
                head_dim as usize,
                ds_codec,
                stream,
            )?)
        } else {
            None
        };

        let max_draft_tokens = max_batch * draft_block_size;
        let max_tok = max_step_tokens.max(max_draft_tokens);
        let h = hidden_size as usize;
        let q_dim = (local_q_heads * head_dim) as usize;
        let kv_dim = (local_kv_heads * head_dim) as usize;

        let d_aux_taps = sess.alloc_zeroed(num_taps * max_step_tokens * h * 2, stream)?;
        let d_aux_mixed = sess.alloc_buffer(max_step_tokens * h * 2)?;

        let d_hidden = sess.alloc_buffer(max_draft_tokens * h * 2)?;
        let d_residual = sess.alloc_buffer(max_draft_tokens * h * 2)?;
        let d_fused_proj = sess.alloc_buffer(max_tok * (q_dim + 2 * kv_dim) * 2)?;
        let d_q = sess.alloc_buffer(max_draft_tokens * q_dim * 2)?;
        let d_k = sess.alloc_buffer(max_tok * kv_dim * 2)?;
        let d_v = sess.alloc_buffer(max_tok * kv_dim * 2)?;
        let d_attn_out = sess.alloc_buffer(max_draft_tokens * q_dim * 2)?;
        let d_gate_up = sess.alloc_buffer(max_draft_tokens * (2 * inter_local as usize) * 2)?;
        let d_mlp_mid = sess.alloc_buffer(max_draft_tokens * (inter_local as usize) * 2)?;
        let d_mlp_aux = sess.alloc_buffer(if needs_mlp_aux {
            max_draft_tokens * (inter_local as usize) * 2
        } else {
            0
        })?;
        let d_zero_ids = sess.alloc_zeroed(max_draft_tokens * 4, stream)?;
        let d_anchor_ids = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_anchor_embed = sess.alloc_buffer(max_batch * h * 2)?;
        let d_draft_positions = sess.alloc_zeroed(max_draft_tokens * 4, stream)?;
        let d_draft_slots = sess.alloc_zeroed(max_draft_tokens * 4, stream)?;
        let d_draft_block_table =
            sess.alloc_zeroed(max_batch * max_blocks_per_seq_cap.max(1) * 4, stream)?;
        let d_draft_seq_lens = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_draft_q_start = sess.alloc_zeroed((max_batch + 1) * 4, stream)?;
        let d_ctx_positions = sess.alloc_zeroed(max_step_tokens * 4, stream)?;
        let d_ctx_slots = sess.alloc_zeroed(max_step_tokens * 4, stream)?;
        let d_swa_ctx_slots = sess.alloc_zeroed(
            if swa_kv_arena.is_some() {
                max_step_tokens * 4
            } else {
                0
            },
            stream,
        )?;

        let has_legacy_markov = legacy_markov.is_some();
        let d_markov_prev =
            sess.alloc_zeroed(if has_legacy_markov { max_batch * 4 } else { 0 }, stream)?;
        let d_markov_local_pair = sess.alloc_zeroed(
            if has_legacy_markov {
                max_batch * 2 * 4
            } else {
                0
            },
            stream,
        )?;
        let d_markov_gather_pair = sess.alloc_zeroed(
            if has_legacy_markov {
                tp_size * max_batch * 2 * 4
            } else {
                0
            },
            stream,
        )?;
        let d_markov_state_ws =
            sess.alloc_zeroed(if has_legacy_markov { 16 * 1024 } else { 0 }, stream)?;
        let d_draft_out = sess.alloc_zeroed(max_draft_tokens * 4, stream)?;

        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            draft_layers = num_draft_layers,
            draft_block_size,
            num_spec,
            local_q_heads,
            local_kv_heads,
            head_dim,
            num_taps,
            target_layer_ids = ?target_layer_ids,
            has_rnn_markov = rnn_markov.is_some(),
            has_legacy_markov,
            "loaded Inkling2 DSpark speculative drafter"
        );

        Ok(Some(Self {
            draft_block_size,
            num_spec,
            max_batch,
            max_step_tokens,
            local_q_heads,
            local_kv_heads,
            head_dim,
            inter_local,
            rms_eps,
            target_layer_ids,
            layers,
            mask_embed,
            final_norm,
            rnn_markov,
            legacy_markov,
            cos_sin_cache,
            kv_arena,
            swa_kv_arena,
            prefix_swa_kv_arena,
            d_fuse_alpha,
            d_aux_taps,
            d_aux_mixed,
            d_hidden,
            d_residual,
            d_fused_proj,
            d_q,
            d_k,
            d_v,
            d_attn_out,
            d_gate_up,
            d_mlp_mid,
            d_mlp_aux,
            d_zero_ids,
            d_anchor_ids,
            d_anchor_embed,
            d_draft_positions,
            d_draft_slots,
            d_draft_block_table,
            d_draft_seq_lens,
            d_draft_q_start,
            d_ctx_positions,
            d_ctx_slots,
            d_swa_ctx_slots,
            d_markov_prev,
            d_markov_local_pair,
            d_markov_gather_pair,
            d_markov_state_ws,
            d_draft_out,
            last_verify_slots: Vec::new(),
            last_verify_swa_slots: Vec::new(),
            last_verify_positions: Vec::new(),
            last_verify_mtp_slots: Vec::new(),
            last_verify_b: 0,
            last_verify_k1: 0,
        }))
    }

    #[inline]
    pub(super) fn steps(&self) -> usize {
        self.num_spec
    }

    #[inline]
    pub(super) fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub(super) fn alpha_row_ptr(&self, row: usize) -> DevicePtr {
        let num_taps = self.target_layer_ids.len();
        DevicePtr::from_buf_offset(&self.d_fuse_alpha, row * num_taps * 4)
    }

    /// Captures a target hidden state `[num_tokens, H]` into any matching DSpark tap slot.
    pub(super) fn capture_target_tap(
        &self,
        visit_id: i32,
        src: DevicePtr,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let tap_stride_bytes = self.max_step_tokens * (hidden_size as usize) * 2;
        let bytes = (num_tokens as usize) * (hidden_size as usize) * 2;
        for (slot, &tid) in self.target_layer_ids.iter().enumerate() {
            if tid == visit_id {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_aux_taps, slot * tap_stride_bytes),
                    src,
                    bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Commits tapped target features as DFlare context K/V into all draft layers' `kv_arena`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_context_kv(
        &self,
        sess: &Session,
        positions_ptr: DevicePtr,
        slots_ptr: DevicePtr,
        swa_slots_ptr: Option<DevicePtr>,
        num_tokens: i32,
        hidden_size: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        let kv_dim = self.local_kv_heads * self.head_dim;
        let num_taps = self.target_layer_ids.len() as i32;
        for (li, layer) in self.layers.iter().enumerate() {
            ops_spec::spec_mix_rmsnorm_fp16(
                &OnecatSpecMixRmsNormDesc {
                    taps: self.d_aux_taps.as_ptr(),
                    row_indices: std::ptr::null(),
                    alpha_fp32: self.alpha_row_ptr(li).as_typed_ptr::<f32>(),
                    norm_weight: layer.dflare_norm.as_ptr(),
                    output: self.d_aux_mixed.as_mut_ptr(),
                    num_rows: num_tokens,
                    num_taps,
                    tap_stride_tokens: self.max_step_tokens as i32,
                    hidden_size,
                    eps: self.rms_eps,
                },
                stream,
            )?;
            layer.kv_proj_ctx.forward(
                sess,
                self.d_aux_mixed.as_ptr(),
                self.d_fused_proj.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: self.d_fused_proj.as_ptr(),
                    out0: self.d_k.as_mut_ptr(),
                    out1: self.d_v.as_mut_ptr(),
                    out2: DeviceMutPtr::null().as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens,
                    d0: kv_dim,
                    d1: kv_dim,
                    d2: 0,
                    d3: 0,
                },
                stream,
            )?;
            let (kv, layer_slots_ptr) = if layer.is_local {
                let swa = self
                    .swa_kv_arena
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DSpark SWA KV arena missing"))?;
                let sp = swa_slots_ptr
                    .ok_or_else(|| anyhow::anyhow!("DSpark SWA slot mapping missing"))?;
                (swa.layer(layer.kv_layer_idx), sp)
            } else {
                (self.kv_arena.layer(layer.kv_layer_idx), slots_ptr)
            };
            ops_attention::qk_norm_rope_kv_write(
                &OnecatQkNormRopeKvDesc {
                    q: std::ptr::null_mut(),
                    k: self.d_k.as_mut_ptr(),
                    v: self.d_v.as_ptr(),
                    q_norm_w: std::ptr::null(),
                    k_norm_w: layer.k_norm_ctx.as_ptr(),
                    cos_sin_cache: self.cos_sin_cache.as_ptr(),
                    positions: positions_ptr.as_typed_ptr::<i32>(),
                    slot_mapping: layer_slots_ptr.as_typed_ptr::<i32>(),
                    k_cache: kv.k_cache.as_mut_ptr(),
                    v_cache: kv.v_cache.as_mut_ptr(),
                    k_scales: kv.k_scales_mut_ptr(),
                    v_scales: kv.v_scales_mut_ptr(),
                    num_tokens,
                    num_q_heads: 0,
                    num_kv_heads: self.local_kv_heads,
                    head_dim: self.head_dim,
                    rotary_dim: self.head_dim,
                    block_size: self.kv_arena.block_size,
                    rms_eps: self.rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: self.kv_arena.kv_codec,
                },
                stream,
            )?;
        }
        Ok(())
    }
}
