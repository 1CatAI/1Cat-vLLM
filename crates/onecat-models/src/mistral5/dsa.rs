// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 4-Head NoPE DSA Lightning Indexer &
// DCP Token-Sparse MQA-1 (D=256) Attention (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc,
    OnecatDcpTokenSparseMqaDesc, OnecatDsaIndexerPrepDesc, OnecatDtype, OnecatGemmFp16Desc,
    OnecatKvCodec, OnecatLayerNormDesc, OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc,
    OnecatMlaTopkMergeDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_split};
use super::types::{Mistral5DsaKvLayer, Mistral5DsaWeights, Mistral5ExecView};

/// Reusable input descriptor for one Mistral 5 DSA attention layer (trunk or MTP).
pub(super) struct DsaLayerArgs<'a> {
    pub(super) dsa: &'a Mistral5DsaWeights,
    pub(super) kv_layer: &'a Mistral5DsaKvLayer,
    pub(super) kv_codec: OnecatKvCodec,
    pub(super) normed_attn: DevicePtr,
    pub(super) block_table: DevicePtr,
    pub(super) token_to_seq: DevicePtr,
    pub(super) positions: DevicePtr,
    pub(super) seq_lens: DevicePtr,
    pub(super) out_attn: DeviceMutPtr,
    pub(super) num_seqs: i32,
    pub(super) num_tokens: i32,
    pub(super) max_q_len: i32,
    pub(super) max_kv_len: i32,
    pub(super) max_blocks_per_seq: i32,
    pub(super) defer_output_ar: bool,
}

/// Resolves a non-truncating 8-aligned `score_stride` and dynamic row `chunk` for Mode-A
/// DCP INT8 indexer scoring so worst-case 100% single-rank block skew can never silently
/// truncate tokens at any context length.
#[inline]
pub(super) fn resolve_idx_active_stride_and_chunk(
    max_comp_len: usize,
    block_size: usize,
    score_buf_elems: usize,
    max_chunk_rows: usize,
) -> (usize, usize) {
    let align = block_size.max(64).next_multiple_of(8);
    let full_stride = max_comp_len.max(align).next_multiple_of(align);
    let cap_aligned = (score_buf_elems / 8).saturating_mul(8).max(64);
    let active_stride = full_stride.min(cap_aligned).max(64);
    let chunk = max_chunk_rows
        .min(score_buf_elems.checked_div(active_stride).unwrap_or(1))
        .max(1);
    (active_stride, chunk)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_fp16_nn(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: b.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        accumulate_fp32: true,
        ..Default::default()
    };
    ops_linear::gemm_fp16(sess, &desc, stream)
}

impl Mistral5ExecView<'_> {
    /// Executes one Mistral 5 4-head NoPE DSA + DCP Token-Sparse MQA-1 (`D=256`) layer.
    /// Shared by all 8 trunk DSA layers (`self.shared.dsa_kv.kv_codec`) and MTP3 (`ONECAT_KV_FP16`).
    pub(super) fn forward_dsa_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_seqs <= 0 || args.num_tokens <= 0 {
            return Ok(());
        }
        let sh = self.shared;
        let dcp = sh.dcp_size.max(1);
        ensure!(
            dcp == 1 || dcp == sh.ctx.tp_size,
            "Mistral5 DSA requires dcp_size ({dcp}) == 1 or tp_size ({})",
            sh.ctx.tp_size
        );

        let (h, head_dim, local_q_heads) = (sh.ctx.hidden_size, sh.head_dim, sh.local_q_heads);
        let (local_q_dim, kv_dim) = (local_q_heads * head_dim, 2 * head_dim);
        let num_tokens_u = args.num_tokens as usize;
        let sc = self.scratch;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();

        // 1. Exact-FP16 fused 4/5-way M8-packed [wq, wkv, idx_wk, idx_wproj, pad] for 1 <= M <= 32,
        //    falling back to unfused row-major wqkv GEMMs for prefill (M > 32).
        let use_m8 = (1..=M8_PACKED_MAX_TOKENS).contains(&args.num_tokens);
        let (q_src_in_qkv, k_src_ptr, v_src_ptr, kv_stride, kw_ready) = if use_m8
            && let Some(ref f) = args.dsa.wqkv_idx_m8
        {
            let k_bytes = num_tokens_u * (f.idx_dim as usize) * 2;
            let w_bytes = num_tokens_u * (f.idx_heads as usize) * 2;
            ensure!(
                k_bytes + w_bytes <= sc.d_idx_kw.len(),
                "Mistral5 DSA d_idx_kw overflow"
            );
            let out_q = DeviceMutPtr::from_buf(&sc.d_dsa_out);
            let out_kv = DeviceMutPtr::from_buf(&sc.d_dsa_qkv);
            let out_k = DeviceMutPtr::from_buf(&sc.d_idx_kw);
            let out_w = DeviceMutPtr::from_buf_offset(&sc.d_idx_kw, k_bytes);
            if f.pad_rows > 0 {
                forward_m8_packed_split(
                    &f.weight,
                    args.normed_attn,
                    &[
                        out_q,
                        out_kv,
                        out_k,
                        out_w,
                        DeviceMutPtr::from_buf(&sc.d_update_tmp),
                    ],
                    &[f.q_dim, f.kv_dim, f.idx_dim, f.idx_heads, f.pad_rows],
                    args.num_tokens,
                    stream,
                )?;
            } else {
                forward_m8_packed_split(
                    &f.weight,
                    args.normed_attn,
                    &[out_q, out_kv, out_k, out_w],
                    &[f.q_dim, f.kv_dim, f.idx_dim, f.idx_heads],
                    args.num_tokens,
                    stream,
                )?;
            }
            (
                false,
                sc.d_dsa_qkv.as_ptr(),
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
                kv_dim,
                true,
            )
        } else if args.num_tokens == 1 {
            let total_qkv = local_q_dim + kv_dim;
            gemm_fp16_nn(
                sess,
                args.normed_attn,
                DevicePtr::from_buf(&args.dsa.wqkv),
                DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
                1,
                total_qkv,
                h,
                stream,
            )?;
            (
                true,
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (local_q_dim as usize) * 2).as_ptr(),
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, ((local_q_dim + head_dim) as usize) * 2)
                    .as_ptr(),
                total_qkv,
                false,
            )
        } else {
            gemm_fp16_nn(
                sess,
                args.normed_attn,
                DevicePtr::from_buf(&args.dsa.wqkv),
                DeviceMutPtr::from_buf(&sc.d_dsa_out),
                args.num_tokens,
                local_q_dim,
                h,
                stream,
            )?;
            gemm_fp16_nn(
                sess,
                args.normed_attn,
                DevicePtr::from_buf_offset(
                    &args.dsa.wqkv,
                    (local_q_dim as usize) * (h as usize) * 2,
                ),
                DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
                args.num_tokens,
                kv_dim,
                h,
                stream,
            )?;
            (
                false,
                sc.d_dsa_qkv.as_ptr(),
                DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
                kv_dim,
                false,
            )
        };

        // 2. DCP-filtered MQA-1 KV cache write (FP16 / UE8M0 FP8 E4M3 / INT8).
        let kv_desc = OnecatDcpMqaKvWriteDesc {
            k_src_fp16: k_src_ptr,
            v_src_fp16: v_src_ptr,
            k_cache: args.kv_layer.k_cache.as_mut_ptr(),
            v_cache: args.kv_layer.v_cache.as_mut_ptr(),
            k_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            v_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            k_row_stride: kv_stride,
            v_row_stride: kv_stride,
            num_kv_heads: 1,
            head_dim,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            kv_codec: args.kv_codec as i32,
            fp8_amax_floor: 0.0,
        };
        ops_mla::dcp_mqa_kv_write(&kv_desc, stream)?;

        // 3. 4-head NoPE DSA Lightning Indexer -> d_idx_topk [T, dsa_topk] global token IDs.
        self.run_dsa_indexer(sess, comm, args, kw_ready, mode_a_compacted, stream)?;

        // 4. DCP Token-Sparse MQA-1 D=256 attention + optional LSE combine.
        let attn_out_src = self.run_dsa_sparse_mqa(
            comm,
            args,
            (local_q_heads, head_dim, local_q_dim),
            q_src_in_qkv,
            dcp,
            num_tokens_u,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 5. Row-sharded o_proj [H, local_q_dim] -> out_attn [T, H] + TP AllReduce.
        if use_m8 && let Some(ref m8) = args.dsa.o_proj_m8 {
            forward_m8_packed(m8, attn_out_src, args.out_attn, args.num_tokens, stream)?;
        } else {
            args.dsa.o_proj.forward(
                sess,
                attn_out_src.as_ptr(),
                args.out_attn.as_mut_ptr(),
                args.num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }
        if sh.ctx.tp_size > 1 && !args.defer_output_ar {
            let comm_ref = require_comm(comm, "Mistral5 DSA o_proj AllReduce")?;
            ops_comm::all_reduce(
                comm_ref,
                args.out_attn.as_const(),
                args.out_attn,
                num_tokens_u * (h as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(())
    }

    /// KV-only DSA pass for intermediate MTP prefill chunks (`!produces_output`) and the Mini-PD
    /// prefill lane: projects ONLY `wkv` + `idx_wk` and populates the DCP-sharded KV cache + INT8
    /// indexer K cache, skipping `wq`, `wq_b`, indexer scoring/TopK/AG/merge, sparse MQA, A2A,
    /// `o_proj`, and TP AllReduce.
    pub(super) fn forward_dsa_kv_only(
        &self,
        sess: &Session,
        args: &DsaLayerArgs<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_seqs <= 0 || args.num_tokens <= 0 {
            return Ok(());
        }
        let (sh, sc, idx) = (self.shared, self.scratch, &args.dsa.indexer);
        let dcp = sh.dcp_size.max(1);
        ensure!(
            dcp == 1 || dcp == sh.ctx.tp_size,
            "Mistral5 DSA requires dcp_size ({dcp}) == 1 or tp_size ({})",
            sh.ctx.tp_size
        );
        let (h, head_dim, local_q_heads) = (sh.ctx.hidden_size, sh.head_dim, sh.local_q_heads);
        let (local_q_dim, kv_dim) = (local_q_heads * head_dim, 2 * head_dim);
        let (idx_dim, num_tokens_u) = (sh.dsa_head_dim, args.num_tokens as usize);

        // 1. Project only [wk; wv] (skipping wq) -> d_dsa_qkv [T, 2 * head_dim].
        gemm_fp16_nn(
            sess,
            args.normed_attn,
            DevicePtr::from_buf_offset(&args.dsa.wqkv, (local_q_dim as usize) * (h as usize) * 2),
            DeviceMutPtr::from_buf(&sc.d_dsa_qkv),
            args.num_tokens,
            kv_dim,
            h,
            stream,
        )?;

        // 2. DCP-filtered MQA-1 KV cache write.
        let kv_desc = OnecatDcpMqaKvWriteDesc {
            k_src_fp16: sc.d_dsa_qkv.as_ptr(),
            v_src_fp16: DevicePtr::from_buf_offset(&sc.d_dsa_qkv, (head_dim as usize) * 2).as_ptr(),
            k_cache: args.kv_layer.k_cache.as_mut_ptr(),
            v_cache: args.kv_layer.v_cache.as_mut_ptr(),
            k_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            v_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            k_row_stride: kv_dim,
            v_row_stride: kv_dim,
            num_kv_heads: 1,
            head_dim,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            kv_codec: args.kv_codec as i32,
            fp8_amax_floor: 0.0,
        };
        ops_mla::dcp_mqa_kv_write(&kv_desc, stream)?;

        // 3. Project only idx_wk (skipping wq_b & weights_proj) -> d_idx_kw [T, idx_dim].
        let k_bytes = num_tokens_u * (idx_dim as usize) * 2;
        ensure!(
            k_bytes <= sc.d_idx_kw.len(),
            "Mistral5 DSA d_idx_kw overflow: need {k_bytes} B > {} B",
            sc.d_idx_kw.len()
        );
        gemm_fp16_nn(
            sess,
            args.normed_attn,
            DevicePtr::from_buf(&idx.wk_weights_proj),
            DeviceMutPtr::from_buf(&sc.d_idx_kw),
            args.num_tokens,
            idx_dim,
            h,
            stream,
        )?;

        // 4. Indexer K LayerNorm + DCP-filtered per-64-group symmetric INT8 write (no Q-weights).
        let prep_desc = OnecatDsaIndexerPrepDesc {
            k_raw_fp16: sc.d_idx_kw.as_ptr(),
            k_norm_weight_fp16: idx.k_norm_w.as_ptr(),
            k_norm_bias_fp16: idx.k_norm_b.as_ptr(),
            weights_raw_fp16: ptr::null(),
            k_cache_i8: args.kv_layer.idx_k_cache_i8.as_mut_ptr(),
            k_scales_fp32: DeviceMutPtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                .as_typed_mut_ptr::<f32>(),
            q_weights_out_fp32: ptr::null_mut(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            idx_heads: 0,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            norm_eps: sh.dsa_norm_eps,
            weights_scale: 0.0,
        };
        ops_mla::dsa_indexer_prep_int8(&prep_desc, stream)
    }

    /// Runs the 4-head NoPE DSA lightning indexer and writes `[T, dsa_topk]` global token IDs
    /// into `self.scratch.d_idx_topk`. All indexer weights are replicated across TP/DCP.
    fn run_dsa_indexer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        kw_ready: bool,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, idx, sc) = (self.shared, &args.dsa.indexer, self.scratch);
        let (h, idx_heads, idx_dim) = (sh.ctx.hidden_size, sh.dsa_heads, sh.dsa_head_dim);
        let (topk, dcp, num_tokens_u) = (
            sh.dsa_topk.max(1),
            sh.dcp_size.max(1),
            args.num_tokens as usize,
        );
        let topk_u = topk as usize;

        // 3a. q_input_norm (LayerNorm) + wq_b -> d_idx_q [T, idx_heads, idx_dim] FP16.
        let ln_desc = OnecatLayerNormDesc {
            input: args.normed_attn.as_ptr(),
            weight: idx.q_input_norm_w.as_ptr(),
            bias: idx.q_input_norm_b.as_ptr(),
            output: sc.d_idx_q_in.as_mut_ptr(),
            num_tokens: args.num_tokens,
            hidden_size: h,
            eps: sh.dsa_norm_eps,
        };
        ops_mla::layernorm_fp16(&ln_desc, stream)?;
        if (1..=M8_PACKED_MAX_TOKENS).contains(&args.num_tokens)
            && let Some(ref m8) = idx.wq_b_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_idx_q_in),
                DeviceMutPtr::from_buf(&sc.d_idx_q),
                args.num_tokens,
                stream,
            )?;
        } else {
            idx.wq_b.forward(
                sess,
                sc.d_idx_q_in.as_ptr(),
                sc.d_idx_q.as_mut_ptr(),
                args.num_tokens,
                sc.d_workspace.as_mut_ptr(),
                sc.d_workspace.len(),
                stream,
            )?;
        }

        // 3b. Fused wk_weights_proj [idx_dim + idx_heads, H]: skipped when already produced by
        //     fused 4/5-way M8-packed DSA projection (`kw_ready`).
        let k_bytes = num_tokens_u * (idx_dim as usize) * 2;
        let w_bytes = num_tokens_u * (idx_heads as usize) * 2;
        ensure!(
            k_bytes + w_bytes <= sc.d_idx_kw.len(),
            "Mistral5 DSA d_idx_kw overflow: need {} B > {} B",
            k_bytes + w_bytes,
            sc.d_idx_kw.len()
        );
        let w_raw_mut = DeviceMutPtr::from_buf_offset(&sc.d_idx_kw, k_bytes);
        if !kw_ready {
            if args.num_tokens == 1 {
                gemm_fp16_nn(
                    sess,
                    args.normed_attn,
                    DevicePtr::from_buf(&idx.wk_weights_proj),
                    DeviceMutPtr::from_buf(&sc.d_idx_kw),
                    1,
                    idx_dim + idx_heads,
                    h,
                    stream,
                )?;
            } else {
                gemm_fp16_nn(
                    sess,
                    args.normed_attn,
                    DevicePtr::from_buf(&idx.wk_weights_proj),
                    DeviceMutPtr::from_buf(&sc.d_idx_kw),
                    args.num_tokens,
                    idx_dim,
                    h,
                    stream,
                )?;
                gemm_fp16_nn(
                    sess,
                    args.normed_attn,
                    DevicePtr::from_buf_offset(
                        &idx.wk_weights_proj,
                        (idx_dim as usize) * (h as usize) * 2,
                    ),
                    w_raw_mut,
                    args.num_tokens,
                    idx_heads,
                    h,
                    stream,
                )?;
            }
        }

        // 3c. K LayerNorm + DCP-filtered per-64-group symmetric INT8 write + Q-weight scaling.
        let prep_desc = OnecatDsaIndexerPrepDesc {
            k_raw_fp16: sc.d_idx_kw.as_ptr(),
            k_norm_weight_fp16: idx.k_norm_w.as_ptr(),
            k_norm_bias_fp16: idx.k_norm_b.as_ptr(),
            weights_raw_fp16: w_raw_mut.as_ptr(),
            k_cache_i8: args.kv_layer.idx_k_cache_i8.as_mut_ptr(),
            k_scales_fp32: DeviceMutPtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                .as_typed_mut_ptr::<f32>(),
            q_weights_out_fp32: DeviceMutPtr::from_buf(&sc.d_idx_q_weights)
                .as_typed_mut_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            idx_heads,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            norm_eps: sh.dsa_norm_eps,
            weights_scale: ((idx_dim as f32) * (idx_heads as f32)).powf(-0.5),
        };
        ops_mla::dsa_indexer_prep_int8(&prep_desc, stream)?;

        // 3d. Chunked Mode-A INT8 scoring + local Top-K (+ DCP AllGather & merge when dcp > 1).
        let block_size = sh.dsa_kv.block_size.max(1);
        let max_comp_len = args
            .max_kv_len
            .clamp(1, args.max_blocks_per_seq.saturating_mul(block_size).max(1));
        let max_owned = args
            .max_blocks_per_seq
            .min(sc.idx_max_owned_blocks.max(1) as i32)
            .max(1);
        let score_buf_elems = sc.d_idx_scores.len() / 2;
        let (active_stride, mut chunk) = resolve_idx_active_stride_and_chunk(
            max_comp_len as usize,
            block_size as usize,
            score_buf_elems,
            sc.idx_score_chunk_rows,
        );
        ensure!(
            chunk.saturating_mul(active_stride) <= score_buf_elems,
            "Mistral5 DSA d_idx_scores under-sized: {chunk} * {active_stride} > {score_buf_elems}"
        );
        if dcp > 1 {
            let by_pl = (sc.d_idx_pairs_local.len() / 8)
                .checked_div(topk_u)
                .unwrap_or(1);
            let by_pa = (sc.d_idx_pairs_ag.len() / 8)
                .checked_div(dcp * topk_u)
                .unwrap_or(1);
            chunk = chunk.min(by_pl).min(by_pa).max(1);
        }

        let (q_row_b, w_row_b) = ((idx_heads * idx_dim) as usize * 2, (idx_heads as usize) * 4);
        let mut row_start = 0usize;
        while row_start < num_tokens_u {
            let rows = (num_tokens_u - row_start).min(chunk);
            let q_ptr = DevicePtr::from_buf_offset(&sc.d_idx_q, row_start * q_row_b);
            let w_ptr = DevicePtr::from_buf_offset(&sc.d_idx_q_weights, row_start * w_row_b);
            let t2s_ptr = args.token_to_seq.byte_add(row_start * 4);
            let pos_ptr = args.positions.byte_add(row_start * 4);
            let tk_out = DeviceMutPtr::from_buf_offset(&sc.d_idx_topk, row_start * topk_u * 4);
            // Low 4 bits = 0 (indexer Q/W replicated across TP/DCP); 0x10 reuses owned map.
            let q_flags = if *mode_a_compacted || row_start > 0 {
                0x10
            } else {
                0x00
            };

            let score_desc = OnecatMlaIndexInt8Desc {
                q_idx_fp16: q_ptr.as_ptr(),
                k_idx_cache_i8: args.kv_layer.idx_k_cache_i8.as_ptr(),
                k_idx_scales_fp32: DevicePtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                    .as_typed_ptr::<f32>(),
                q_weights_fp32: w_ptr.as_typed_ptr::<f32>(),
                block_table: args.block_table.as_typed_ptr::<i32>(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                out_scores_fp16: sc.d_idx_scores.as_mut_ptr(),
                out_owned_lb: DeviceMutPtr::from_buf(&sc.d_idx_owned_lb).as_typed_mut_ptr::<i32>(),
                out_owned_counts: DeviceMutPtr::from_buf(&sc.d_idx_owned_counts)
                    .as_typed_mut_ptr::<i32>(),
                num_seqs: args.num_seqs,
                num_rows: rows as i32,
                idx_heads,
                page_size_comp: block_size,
                max_blocks_per_seq: args.max_blocks_per_seq,
                max_owned_blocks: max_owned,
                ratio: 1,
                max_comp_len,
                score_stride: active_stride as i32,
                dcp_size: dcp as i32,
                dcp_rank: sh.dcp_rank as i32,
                virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
                phys_dummy_block: sh.dsa_kv.phys_dummy_block,
                q_is_ag_layout: q_flags,
                ..Default::default()
            };
            ops_mla::attn_mla_index_score_int8_dcp(sess, &score_desc, stream)?;
            *mode_a_compacted = true;

            let topk_desc = OnecatMlaTopkLocalDesc {
                scores_fp16: sc.d_idx_scores.as_ptr(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                owned_lb: DevicePtr::from_buf(&sc.d_idx_owned_lb).as_typed_ptr::<i32>(),
                owned_counts: DevicePtr::from_buf(&sc.d_idx_owned_counts).as_typed_ptr::<i32>(),
                out_topk_i32: if dcp > 1 {
                    ptr::null_mut()
                } else {
                    tk_out.as_typed_mut_ptr::<i32>()
                },
                out_pairs_u64: if dcp > 1 {
                    DeviceMutPtr::from_buf(&sc.d_idx_pairs_local).as_typed_mut_ptr::<u64>()
                } else {
                    ptr::null_mut()
                },
                num_rows: rows as i32,
                score_stride: active_stride as i32,
                max_owned_blocks: max_owned,
                page_size_comp: block_size,
                ratio: 1,
                elem_group_size: 1,
                topk,
                ..Default::default()
            };
            ops_mla::attn_mla_index_topk_local(&topk_desc, stream)?;

            if dcp > 1 {
                let comm_ref = require_comm(comm, "Mistral5 DSA topk pairs AllGather")?;
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&sc.d_idx_pairs_local),
                    DeviceMutPtr::from_buf(&sc.d_idx_pairs_ag),
                    rows * topk_u * 8,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                let merge_desc = OnecatMlaTopkMergeDesc {
                    gathered_pairs_u64: DevicePtr::from_buf(&sc.d_idx_pairs_ag)
                        .as_typed_ptr::<u64>(),
                    out_topk_i32: tk_out.as_typed_mut_ptr::<i32>(),
                    num_rows: rows as i32,
                    dcp_size: dcp as i32,
                    topk,
                    sort_ascending: 0,
                };
                ops_mla::attn_mla_index_topk_merge(&merge_desc, stream)?;
            }
            row_start += rows;
        }
        Ok(())
    }

    /// Executes DCP Token-Sparse MQA-1 `D=256` attention (`q` in `self.scratch.d_dsa_out`)
    /// and returns a device pointer to the contiguous `[T, local_q_dim]` FP16 attention output.
    #[allow(clippy::too_many_arguments)]
    fn run_dsa_sparse_mqa(
        &self,
        comm: Option<&Comm>,
        args: &DsaLayerArgs<'_>,
        q_geom: (i32, i32, i32),
        q_src_in_qkv: bool,
        dcp: usize,
        num_tokens_u: usize,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let (local_q_heads, head_dim, local_q_dim) = q_geom;
        let (sh, sc) = (self.shared, self.scratch);
        let q_slice_elems = num_tokens_u * (local_q_dim as usize);
        let q_local_buf = if q_src_in_qkv {
            &sc.d_dsa_qkv
        } else {
            &sc.d_dsa_out
        };
        let out_chunk_b = (q_slice_elems * 2).next_multiple_of(16);
        let lse_chunk_b = (num_tokens_u * (local_q_heads as usize) * 4).next_multiple_of(16);
        let peer_stride_b = out_chunk_b + lse_chunk_b;
        let (q_ptr, out_local, lse_local, q_is_ag, peer_stride_i64) = if dcp > 1 {
            let comm_ref = require_comm(comm, "Mistral5 DCP Q AllGather")?;
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(q_local_buf),
                DeviceMutPtr::from_buf(&sc.d_dsa_q_ag),
                q_slice_elems,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            (
                sc.d_dsa_q_ag.as_ptr(),
                sc.d_dsa_out_local.as_mut_ptr(),
                DeviceMutPtr::from_buf_offset(&sc.d_dsa_out_local, out_chunk_b)
                    .as_typed_mut_ptr::<f32>(),
                1,
                peer_stride_b as i64,
            )
        } else {
            // Zero aliasing: write attention output into whichever of d_dsa_out / d_dsa_qkv does not hold Q.
            let dst = if q_src_in_qkv {
                sc.d_dsa_out.as_mut_ptr()
            } else {
                sc.d_dsa_qkv.as_mut_ptr()
            };
            (q_local_buf.as_ptr(), dst, ptr::null_mut(), 0, 0)
        };

        let mqa_desc = OnecatDcpTokenSparseMqaDesc {
            q: q_ptr,
            k_cache: args.kv_layer.k_cache.as_ptr(),
            v_cache: args.kv_layer.v_cache.as_ptr(),
            k_scales: DevicePtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_ptr::<f32>(),
            v_scales: DevicePtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            topk_tokens: DevicePtr::from_buf(&sc.d_idx_topk).as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            seq_lens: args.seq_lens.as_typed_ptr::<i32>(),
            query_positions: args.positions.as_typed_ptr::<i32>(),
            out_local,
            lse_local,
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            peer_stride_bytes: peer_stride_i64,
            num_seqs: args.num_seqs,
            num_tokens: args.num_tokens,
            max_q_len: args.max_q_len,
            top_k: sh.dsa_topk,
            topk_stride: sh.dsa_topk,
            max_blocks_per_seq: args.max_blocks_per_seq,
            num_q_heads: local_q_heads,
            num_kv_heads: 1,
            head_dim,
            block_size: sh.dsa_kv.block_size,
            dcp_size: dcp as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            q_is_ag_layout: q_is_ag,
            softmax_scale: (head_dim as f32).powf(-0.5),
            kv_codec: args.kv_codec,
        };
        ops_attn::attn_dcp_token_sparse_mqa(&mqa_desc, stream)?;
        if dcp == 1 {
            return Ok(DevicePtr::from_buf(if q_src_in_qkv {
                &sc.d_dsa_out
            } else {
                &sc.d_dsa_qkv
            }));
        }

        // Single fused NVLink AllToAll exchanging packed `[O_peer, LSE_peer]` per shard (1 RTT).
        let comm_ref = require_comm(comm, "Mistral5 DCP (O, LSE) AllToAll")?;
        ops_comm::all_to_all(
            comm_ref,
            DevicePtr::from_buf(&sc.d_dsa_out_local),
            DeviceMutPtr::from_buf(&sc.d_dsa_out_ag),
            peer_stride_b / 2,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let comb_desc = OnecatDcpLseCombineDesc {
            out_partials: sc.d_dsa_out_ag.as_ptr(),
            lse_partials: DevicePtr::from_buf_offset(&sc.d_dsa_out_ag, out_chunk_b)
                .as_typed_ptr::<f32>(),
            output: sc.d_dsa_out.as_mut_ptr(),
            peer_stride_bytes: peer_stride_i64,
            num_tokens: args.num_tokens,
            num_q_heads: local_q_heads,
            head_dim,
            num_shards: dcp as i32,
            ..Default::default()
        };
        ops_attn::attn_dcp_lse_combine(&comb_desc, stream)?;
        Ok(DevicePtr::from_buf(&sc.d_dsa_out))
    }
}
