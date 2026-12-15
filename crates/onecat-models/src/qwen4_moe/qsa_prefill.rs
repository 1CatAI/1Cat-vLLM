// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE QSA prefill indexer scoring & top-K selection (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQkNormMropeKvDesc, OnecatQkNormRopeKvDesc,
    OnecatQsaScorerDesc, OnecatQsaTopkPagesDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::shared::Qwen4ExecView;
use super::types::{Qwen4AttnWeights, TargetStepPtrs};

impl Qwen4ExecView<'_> {
    /// Applies QK-RMSNorm + 3D M-RoPE (multimodal prefill) or 1D RoPE (text/decode) + KV write.
    pub(super) fn run_qk_norm_rope_or_mrope_kv_write(
        &self,
        attn: &Qwen4AttnWeights,
        kv_layer_idx: usize,
        ptrs: &TargetStepPtrs,
        slot_mapping: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let kv = &sh.kv_arena.layers[kv_layer_idx];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());
        if sh.kv_arena.kv_codec_kind.has_scales() && (ks.is_null() || vs.is_null()) {
            bail!(
                "Qwen4 quantized KV codec ({}) requires non-null k_scales/v_scales on layer {kv_layer_idx}",
                sh.kv_arena.kv_codec_kind.as_str()
            );
        }
        if self.has_active_mrope {
            let mrope_desc = OnecatQkNormMropeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                mrope_positions: self.mrope_positions_ptr.as_typed_ptr::<i32>(),
                slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: ks.as_mut_ptr(),
                v_scales: vs.as_mut_ptr(),
                rope_theta: f64::from(sh.rope_theta),
                mrope_section: sh.mrope_section,
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                qkv_stride: 0,
                kv_block_size: sh.kv_arena.block_size,
                eps: sh.rms_eps,
                kv_codec: sh.kv_arena.kv_codec,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                interleaved_mrope: sh.mrope_interleaved,
            };
            ops_attn::qk_norm_mrope_kv_write(&mrope_desc, stream)
        } else {
            let qk_desc = OnecatQkNormRopeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.rope_positions.as_typed_ptr::<i32>(),
                slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: ks.as_mut_ptr(),
                v_scales: vs.as_mut_ptr(),
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                block_size: sh.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                kv_codec: sh.kv_arena.kv_codec,
            };
            ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)
        }
    }

    /// Runtime-gated decode QSA indexer scorer + top-K selector with:
    /// 1. TP2/TP4 column-sharded decode fast path (`num_tokens <= 64`, `max_blocks_per_seq > 1024`):
    ///    each rank scores 1/TP of 8-page HMMA tiles, runs pure-SMEM 1-CTA local Top-K (zero BSS),
    ///    P2P-AllGathers packed `(key, page)` pairs (~8 KiB), and bitonic-merges 100% bit-exact pages.
    /// 2. Transparent sub-chunking fallback whenever `score_bytes + 4096 > ws_bytes`.
    ///
    /// 100% CUDA-Graph safe (static shapes per bucket) and preserves short-seq skipping.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_gated_scorer_and_topk(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scorer_desc: &OnecatQsaScorerDesc,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        score_bytes: usize,
        gate_budget: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let min_cblocks = if gate_budget > 0 {
            (gate_budget / 4).saturating_sub(1)
        } else {
            0
        };
        let tp = sh.tp_size;
        let can_tp_col_shard = (tp == 2 || tp == 4)
            && comm.is_some()
            && num_tokens > 0
            && num_tokens <= 64
            && max_blocks_per_seq > 1024
            && sh.qsa_page_size_idx == 4
            && sh.qsa_indexer_heads == 4
            && sh.qsa_indexer_dim == 128
            && sh.qsa_topk_num_pages > 0
            && sh.qsa_topk_num_pages <= 512
            && (tp as i32) * sh.qsa_topk_num_pages <= 1024;
        if can_tp_col_shard {
            let global_col_tiles = ((max_blocks_per_seq as usize) * 4).div_ceil(32);
            let local_col_tiles = global_col_tiles.div_ceil(tp);
            let local_total_cols = local_col_tiles * 32;
            let local_scores_bytes =
                ((num_tokens as usize) * local_total_cols * 4).next_multiple_of(256);
            let local_pairs_elems_i32 =
                (num_tokens as usize) * (sh.qsa_topk_num_pages as usize) * 2;
            let local_pairs_bytes = (local_pairs_elems_i32 * 4).next_multiple_of(256);
            let gathered_pairs_bytes = (tp * local_pairs_elems_i32 * 4).next_multiple_of(256);
            let need_ws = local_scores_bytes + local_pairs_bytes + gathered_pairs_bytes;
            if need_ws <= ws_bytes {
                let local_pairs_ptr = ws_ptr.byte_add(local_scores_bytes);
                let gathered_pairs_ptr = ws_ptr.byte_add(local_scores_bytes + local_pairs_bytes);
                ops_attn::qsa_index_score_sharded(
                    sess,
                    scorer_desc,
                    min_cblocks,
                    sh.rank as i32,
                    tp as i32,
                    stream,
                )?;
                let topk_desc = OnecatQsaTopkPagesDesc {
                    scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                    token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                    query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                    out_topk_pages: DeviceMutPtr::from_buf(&sc.d_topk_pages)
                        .as_typed_mut_ptr::<i32>(),
                    num_seqs,
                    num_tokens,
                    max_pages: max_blocks_per_seq,
                    page_size_idx: sh.qsa_page_size_idx,
                    block_size: sh.kv_arena.block_size,
                    topk_num_pages: sh.qsa_topk_num_pages,
                    min_sparse_kv_len: gate_budget,
                };
                ops_attn::qsa_topk_pages_local_sharded(
                    &topk_desc,
                    local_pairs_ptr,
                    sh.rank as i32,
                    tp as i32,
                    stream,
                )?;
                ops_comm::all_gather(
                    require_comm(comm, "TP QSA decode topk")?,
                    local_pairs_ptr.as_const(),
                    gathered_pairs_ptr,
                    local_pairs_elems_i32,
                    OnecatDtype::ONECAT_DTYPE_INT32,
                    stream,
                )?;
                return ops_attn::qsa_topk_pages_merge_sharded(
                    &topk_desc,
                    gathered_pairs_ptr.as_const(),
                    tp as i32,
                    stream,
                );
            }
        }
        if score_bytes + 4096 <= ws_bytes {
            ops_attn::qsa_index_score_gated(sess, scorer_desc, min_cblocks, stream)?;
            return ops_attn::qsa_scores_to_topk_pages_gated(
                &OnecatQsaTopkPagesDesc {
                    scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                    token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                    query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                    out_topk_pages: DeviceMutPtr::from_buf(&sc.d_topk_pages)
                        .as_typed_mut_ptr::<i32>(),
                    num_seqs,
                    num_tokens,
                    max_pages: max_blocks_per_seq,
                    page_size_idx: sh.qsa_page_size_idx,
                    block_size: sh.kv_arena.block_size,
                    topk_num_pages: sh.qsa_topk_num_pages,
                    min_sparse_kv_len: gate_budget,
                },
                stream,
            );
        }
        let row_score_bytes =
            ((max_blocks_per_seq as usize) * (sh.qsa_page_size_idx as usize) * 4).max(1);
        let sub_cap = (ws_bytes.saturating_sub(4096) / row_score_bytes).max(1) as i32;
        let q_idx_row_bytes = ((sh.qsa_indexer_heads as usize) * (sh.qsa_indexer_dim as usize)) * 2;
        let topk_stride = sh.qsa_topk_num_pages as usize;
        let idx_q_base = DevicePtr::from_buf(&sc.d_idx_q);
        let topk_base = DeviceMutPtr::from_buf(&sc.d_topk_pages);
        let mut tok_off = 0i32;
        while tok_off < num_tokens {
            let sub_t = (num_tokens - tok_off).min(sub_cap);
            let off_u = tok_off as usize;
            let sub_q_idx = idx_q_base.byte_add(off_u * q_idx_row_bytes);
            let sub_t2s = ptrs.tok_to_seq.elem_add::<i32>(off_u);
            let sub_pos = ptrs.positions.elem_add::<i32>(off_u);
            let sub_topk = topk_base.elem_add::<i32>(off_u * topk_stride);
            let mut sub_scorer = *scorer_desc;
            sub_scorer.q_idx = sub_q_idx.as_ptr();
            sub_scorer.token_to_seq = sub_t2s.as_typed_ptr::<i32>();
            sub_scorer.num_rows = sub_t;
            ops_attn::qsa_index_score_gated(sess, &sub_scorer, min_cblocks, stream)?;
            ops_attn::qsa_scores_to_topk_pages_gated(
                &OnecatQsaTopkPagesDesc {
                    scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                    token_to_seq: sub_t2s.as_typed_ptr::<i32>(),
                    query_positions: sub_pos.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                    out_topk_pages: sub_topk.as_typed_mut_ptr::<i32>(),
                    num_seqs,
                    num_tokens: sub_t,
                    max_pages: max_blocks_per_seq,
                    page_size_idx: sh.qsa_page_size_idx,
                    block_size: sh.kv_arena.block_size,
                    topk_num_pages: sh.qsa_topk_num_pages,
                    min_sparse_kv_len: gate_budget,
                },
                stream,
            )?;
            tok_off += sub_t;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_prefill_scorer_and_topk(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scorer_desc: &OnecatQsaScorerDesc,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        score_bytes: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let topk_stride = sh.qsa_topk_num_pages as usize;
        let tp = sh.tp_size.max(1);
        let idx_lt = (num_tokens as usize).div_ceil(tp);
        let local_topk_elems = idx_lt * topk_stride;
        let local_topk_bytes = local_topk_elems * 4;
        let can_tp_shard_idx = (sh.tp_size == 2 || sh.tp_size == 4)
            && comm.is_some()
            && num_tokens >= 256
            && tp * idx_lt <= self.max_step_tokens
            && local_topk_bytes <= 16 * 1024 * 1024
            && local_topk_bytes <= sc.d_hc_gate_logits.len();

        if can_tp_shard_idx {
            // TP2/TP4 Row-Sharded QSA Indexer Prefill: `d_idx_q` & `k_idx_caches`
            // are replicated across TP ranks, so each rank scores only 1/TP of rows
            // into idle `d_hc_gate_logits` and P2P AllGathers exact INT32
            // `d_topk_pages` (~1-2 MiB -> TPx faster across all QSA layers!).
            let row_start = sh.rank * idx_lt;
            let my_rows = (num_tokens as usize).saturating_sub(row_start).min(idx_lt) as i32;
            let row_score_bytes =
                ((max_blocks_per_seq as usize) * (sh.qsa_page_size_idx as usize) * 4).max(1);
            let sub_cap = (ws_bytes.saturating_sub(4096) / row_score_bytes).max(1) as i32;
            let q_idx_row_bytes =
                ((sh.qsa_indexer_heads as usize) * (sh.qsa_indexer_dim as usize)) * 2;
            let local_topk_base = DeviceMutPtr::from_buf(&sc.d_hc_gate_logits);
            let idx_q_base = DevicePtr::from_buf(&sc.d_idx_q);
            let mut local_off = 0i32;
            while local_off < my_rows {
                let sub_t = (my_rows - local_off).min(sub_cap);
                let global_off = row_start + (local_off as usize);
                let sub_q_idx = idx_q_base.byte_add(global_off * q_idx_row_bytes);
                let sub_t2s = ptrs.tok_to_seq.elem_add::<i32>(global_off);
                let sub_pos = ptrs.positions.elem_add::<i32>(global_off);
                let sub_topk = local_topk_base.elem_add::<i32>((local_off as usize) * topk_stride);
                let mut sub_scorer = *scorer_desc;
                sub_scorer.q_idx = sub_q_idx.as_ptr();
                sub_scorer.token_to_seq = sub_t2s.as_typed_ptr::<i32>();
                sub_scorer.num_rows = sub_t;
                if sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
                    ops_attn::qsa_index_score_gated(sess, &sub_scorer, 0, stream)?;
                } else {
                    ops_attn::qsa_index_score(sess, &sub_scorer, stream)?;
                }
                ops_attn::attn_qsa_scores_to_topk_pages(
                    &OnecatQsaTopkPagesDesc {
                        scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                        token_to_seq: sub_t2s.as_typed_ptr::<i32>(),
                        query_positions: sub_pos.as_typed_ptr::<i32>(),
                        seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                        out_topk_pages: sub_topk.as_typed_mut_ptr::<i32>(),
                        num_seqs,
                        num_tokens: sub_t,
                        max_pages: max_blocks_per_seq,
                        page_size_idx: sh.qsa_page_size_idx,
                        block_size: sh.kv_arena.block_size,
                        topk_num_pages: sh.qsa_topk_num_pages,
                        ..Default::default()
                    },
                    stream,
                )?;
                local_off += sub_t;
            }
            ops_comm::all_gather(
                require_comm(comm, "TP4 QSA indexer")?,
                local_topk_base.as_const(),
                DeviceMutPtr::from_buf(&sc.d_topk_pages),
                local_topk_elems,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
        } else if score_bytes + 4096 <= ws_bytes {
            if sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
                ops_attn::qsa_index_score_gated(sess, scorer_desc, 0, stream)?;
            } else {
                ops_attn::qsa_index_score(sess, scorer_desc, stream)?;
            }
            ops_attn::attn_qsa_scores_to_topk_pages(
                &OnecatQsaTopkPagesDesc {
                    scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                    token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                    query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                    out_topk_pages: DeviceMutPtr::from_buf(&sc.d_topk_pages)
                        .as_typed_mut_ptr::<i32>(),
                    num_seqs,
                    num_tokens,
                    max_pages: max_blocks_per_seq,
                    page_size_idx: sh.qsa_page_size_idx,
                    block_size: sh.kv_arena.block_size,
                    topk_num_pages: sh.qsa_topk_num_pages,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            // Long-context prefill (e.g. 60K): sub-chunk scorer + topk
            // to fit d_workspace without falling back to O(N^2) dense!
            let row_score_bytes =
                ((max_blocks_per_seq as usize) * (sh.qsa_page_size_idx as usize) * 4).max(1);
            let sub_cap = (ws_bytes.saturating_sub(4096) / row_score_bytes).max(1) as i32;
            let q_idx_row_bytes =
                ((sh.qsa_indexer_heads as usize) * (sh.qsa_indexer_dim as usize)) * 2;
            let idx_q_base = DevicePtr::from_buf(&sc.d_idx_q);
            let topk_base = DeviceMutPtr::from_buf(&sc.d_topk_pages);
            let mut tok_off = 0i32;
            while tok_off < num_tokens {
                let sub_t = (num_tokens - tok_off).min(sub_cap);
                let off_u = tok_off as usize;
                let sub_q_idx = idx_q_base.byte_add(off_u * q_idx_row_bytes);
                let sub_t2s = ptrs.tok_to_seq.elem_add::<i32>(off_u);
                let sub_pos = ptrs.positions.elem_add::<i32>(off_u);
                let sub_topk = topk_base.elem_add::<i32>(off_u * topk_stride);
                let mut sub_scorer = *scorer_desc;
                sub_scorer.q_idx = sub_q_idx.as_ptr();
                sub_scorer.token_to_seq = sub_t2s.as_typed_ptr::<i32>();
                sub_scorer.num_rows = sub_t;
                if sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
                    ops_attn::qsa_index_score_gated(sess, &sub_scorer, 0, stream)?;
                } else {
                    ops_attn::qsa_index_score(sess, &sub_scorer, stream)?;
                }
                ops_attn::attn_qsa_scores_to_topk_pages(
                    &OnecatQsaTopkPagesDesc {
                        scores: ws_ptr.as_const().as_typed_ptr::<f32>(),
                        token_to_seq: sub_t2s.as_typed_ptr::<i32>(),
                        query_positions: sub_pos.as_typed_ptr::<i32>(),
                        seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                        out_topk_pages: sub_topk.as_typed_mut_ptr::<i32>(),
                        num_seqs,
                        num_tokens: sub_t,
                        max_pages: max_blocks_per_seq,
                        page_size_idx: sh.qsa_page_size_idx,
                        block_size: sh.kv_arena.block_size,
                        topk_num_pages: sh.qsa_topk_num_pages,
                        ..Default::default()
                    },
                    stream,
                )?;
                tok_off += sub_t;
            }
        }
        Ok(())
    }
}
