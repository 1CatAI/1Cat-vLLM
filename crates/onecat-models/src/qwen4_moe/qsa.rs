// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE QSA sparse/dense attention block forward (safe Rust).

use std::ptr;

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc,
    OnecatPagedAttnDesc, OnecatQsaDenseDecodeDesc, OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc,
    OnecatQsaScorerDesc, OnecatQsaSparseAttnDesc, OnecatQsaTopkPagesDesc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::linear::{linear_forward_fast, linear_forward_m8_or_fast};
use super::shared::Qwen4ExecView;
use super::types::{PackedM8Weight, Qwen4AttnWeights, TargetStepPtrs};

impl Qwen4ExecView<'_> {
    /// Executes one Qwen4 full/QSA attention block (projections, QK-norm+RoPE+KV write,
    /// indexer scoring/top-K, sparse/dense attention, output gate, and o_proj).
    /// Returns `Some(pw)` when `o_proj` is deferred into the following 1-hop TP4 HCX kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_or_full_attn_block<'a>(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        attn: &'a Qwen4AttnWeights,
        attn_in_ptr: DevicePtr,
        attn_out_dst: DeviceMutPtr,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        q_dim_local: i32,
        can_hcx_after_attn: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Option<&'a PackedM8Weight>> {
        let sh = self.shared;
        let sc = self.scratch;
        let mut idx_qk_done = false;
        let mut qsa_in_fused = false;

        if self.allow_m8_decode_proj(max_q_len)
            && num_tokens <= 32
            && let Some(ref pw) = attn.m8_in_proj
        {
            let mut outs_arr = [DeviceMutPtr::null(); 5];
            let mut c = 0usize;
            outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_qkv);
            c += 1;
            outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_k);
            c += 1;
            outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_v);
            c += 1;
            if attn.m8_in_has_gate {
                outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_z_or_gate);
                c += 1;
            }
            if attn.m8_in_has_idx {
                outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_idx_qk_raw);
                idx_qk_done = true;
            }
            let cnt = attn.m8_in_count;
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: attn_in_ptr.as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr[..cnt]),
                    n_list: attn.m8_in_ns.as_ptr(),
                    num_outs: cnt as i32,
                    m: num_tokens,
                    k: pw.k,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
            qsa_in_fused = true;
        }

        if !qsa_in_fused
            && num_tokens <= 8
            && let (
                LinearWeight::Fp16 {
                    weight: qw,
                    n: qn,
                    k: qk,
                },
                LinearWeight::Fp16 {
                    weight: kw,
                    n: kn,
                    k: kk,
                },
                LinearWeight::Fp16 {
                    weight: vw,
                    n: vn,
                    k: vk,
                },
            ) = (&attn.q_proj, &attn.k_proj, &attn.v_proj)
            && *qk == *kk
            && *qk == *vk
            && (*qk % 64) == 0
            && (*qn % 16) == 0
            && (*kn % 16) == 0
            && (*vn % 16) == 0
        {
            let mut ws_arr = [DevicePtr::null(); 5];
            let mut outs_arr = [DeviceMutPtr::null(); 5];
            let mut ns_arr = [0i32; 5];
            let mut cnt = 0usize;
            ws_arr[cnt] = *qw;
            outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_qkv);
            ns_arr[cnt] = *qn;
            cnt += 1;
            ws_arr[cnt] = *kw;
            outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_k);
            ns_arr[cnt] = *kn;
            cnt += 1;
            ws_arr[cnt] = *vw;
            outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_v);
            ns_arr[cnt] = *vn;
            cnt += 1;
            let mut qg_ok = true;
            if let Some(ref qg) = attn.q_gate_proj {
                if let LinearWeight::Fp16 {
                    weight: qgw,
                    n: qgn,
                    k: qgk,
                } = *qg
                {
                    if qgk == *qk && (qgn % 32) == 0 {
                        ws_arr[cnt] = qgw;
                        outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_z_or_gate);
                        ns_arr[cnt] = qgn;
                        cnt += 1;
                    } else {
                        qg_ok = false;
                    }
                } else {
                    qg_ok = false;
                }
            }
            if qg_ok {
                if let Some(ref idx) = attn.indexer
                    && let LinearWeight::Fp16 {
                        weight: iw,
                        n: in_,
                        k: ik,
                    } = idx.qk_proj
                    && ik == *qk
                    && (in_ % 32) == 0
                    && cnt < 5
                {
                    ws_arr[cnt] = iw;
                    outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_idx_qk_raw);
                    ns_arr[cnt] = in_;
                    cnt += 1;
                    idx_qk_done = true;
                }
                ops_linear::gemm_fp16_multi5_sm70(
                    &OnecatGemmFp16MultiDesc {
                        a: attn_in_ptr.as_ptr(),
                        weights: DevicePtr::slice_as_raw_ptrs(&ws_arr[..cnt]),
                        outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr[..cnt]),
                        n_list: ns_arr.as_ptr(),
                        num_outs: cnt as i32,
                        m: num_tokens,
                        k: *qk,
                        ..Default::default()
                    },
                    stream,
                )?;
                qsa_in_fused = true;
            }
        }

        if !qsa_in_fused {
            linear_forward_fast(
                &attn.q_proj,
                sess,
                attn_in_ptr,
                DeviceMutPtr::from_buf(&sc.d_qkv),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            if let Some(ref qg) = attn.q_gate_proj {
                linear_forward_fast(
                    qg,
                    sess,
                    attn_in_ptr,
                    DeviceMutPtr::from_buf(&sc.d_z_or_gate),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            linear_forward_fast(
                &attn.k_proj,
                sess,
                attn_in_ptr,
                DeviceMutPtr::from_buf(&sc.d_k),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            linear_forward_fast(
                &attn.v_proj,
                sess,
                attn_in_ptr,
                DeviceMutPtr::from_buf(&sc.d_v),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }

        let li = attn.kv_layer_idx;
        let kv = &sh.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());
        let kv_slot_mapping = if let Some(dcp) = self.dcp {
            dcp.map_slots(ptrs.slot_mapping, num_tokens, &sh.kv_arena, stream)?
        } else {
            ptrs.slot_mapping
        };

        // QSA Indexer + QK-norm + RoPE/M-RoPE + KV-cache write.
        // Quantized KV codecs (FP8_E4M3 / INT8_PER_TOKEN_HEAD for 1M context) carry per-token-head
        // scale pointers and take the unified `qk_norm_rope_kv_write` + `qsa_sparse_attention` /
        // `paged_attention` quantized descriptor paths below; FP16-only fused kernels run when `!has_scales`.
        let kv_is_unscaled = !sh.kv_arena.kv_codec_kind.has_scales();
        let use_sparse = attn.indexer.is_some() && max_kv_len > sh.qsa_indexer_budget;
        let can_fuse_qk_pre_idx = !self.has_active_mrope
            && !self.has_rope_pos_delta
            && attn.indexer.is_some()
            && max_q_len <= 8
            && num_tokens <= 512
            && sh.head_dim == 256
            && sh.rotary_dim == 64
            && sh.qsa_indexer_dim == 128;
        if can_fuse_qk_pre_idx && let Some(ref idx) = attn.indexer {
            if !idx_qk_done {
                linear_forward_fast(
                    &idx.qk_proj,
                    sess,
                    attn_in_ptr,
                    DeviceMutPtr::from_buf(&sc.d_idx_qk_raw),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            let prep_desc = OnecatQsaFusedPrepDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.positions.as_typed_ptr::<i32>(),
                slot_mapping: kv_slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                qk_raw: sc.d_idx_qk_raw.as_ptr(),
                idx_q_norm_w: idx.q_norm_w.as_ptr(),
                idx_k_norm_w: idx.k_norm_w.as_ptr(),
                query_start_loc: ptrs.q_start.as_typed_ptr::<i32>(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                state_slots: ptrs.state_slots.as_typed_ptr::<i32>(),
                out_state_slots: ptrs.out_state_slots.as_typed_ptr::<i32>(),
                raw_k_ring: sh.qsa_raw_k_rings[li].as_mut_ptr(),
                k_idx_cache: sh.k_idx_caches[li].as_mut_ptr(),
                q_idx_out: sc.d_idx_q.as_mut_ptr(),
                num_seqs,
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                idx_heads: sh.qsa_indexer_heads,
                page_size_idx: sh.qsa_page_size_idx,
                max_pages: max_blocks_per_seq,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                compute_q: use_sparse,
            };
            ops_attn::qsa_qk_norm_rope_kv_write_and_pre_index_quant(
                &prep_desc,
                sh.kv_arena.kv_codec,
                ks,
                vs,
                stream,
            )?;
        } else {
            self.run_qk_norm_rope_or_mrope_kv_write(
                attn,
                li,
                ptrs,
                kv_slot_mapping,
                num_tokens,
                stream,
            )?;

            if let Some(ref idx) = attn.indexer {
                if !idx_qk_done {
                    linear_forward_fast(
                        &idx.qk_proj,
                        sess,
                        attn_in_ptr,
                        DeviceMutPtr::from_buf(&sc.d_idx_qk_raw),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
                ops_attn::attn_qsa_pre_index_fp16(
                    &OnecatQsaPreIndexDesc {
                        qk_raw: sc.d_idx_qk_raw.as_ptr(),
                        q_norm_w: idx.q_norm_w.as_ptr(),
                        k_norm_w: idx.k_norm_w.as_ptr(),
                        cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                        positions: ptrs.positions.as_typed_ptr::<i32>(),
                        query_start_loc: ptrs.q_start.as_typed_ptr::<i32>(),
                        block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                        state_slots: ptrs.state_slots.as_typed_ptr::<i32>(),
                        out_state_slots: ptrs.out_state_slots.as_typed_ptr::<i32>(),
                        raw_k_ring: sh.qsa_raw_k_rings[li].as_mut_ptr(),
                        k_idx_cache: sh.k_idx_caches[li].as_mut_ptr(),
                        q_idx_out: sc.d_idx_q.as_mut_ptr(),
                        num_seqs,
                        num_tokens,
                        idx_heads: sh.qsa_indexer_heads,
                        idx_dim: sh.qsa_indexer_dim,
                        rotary_dim: sh.rotary_dim,
                        page_size_idx: sh.qsa_page_size_idx,
                        max_pages: max_blocks_per_seq,
                        rms_eps: sh.rms_eps,
                        compute_q: use_sparse,
                        write_ring: true,
                    },
                    stream,
                )?;
            }
        }

        let score_bytes = (num_tokens as usize)
            * (max_blocks_per_seq as usize)
            * (sh.qsa_page_size_idx as usize)
            * 4;
        let gate_ptr = if attn.q_gate_proj.is_some() {
            DevicePtr::from_buf(&sc.d_z_or_gate)
        } else {
            DevicePtr::null()
        };
        let mut gate_fused = false;
        let can_g4_dense = self.allow_global_bss_decode_kernels()
            && max_q_len <= 8
            && num_seqs <= 64
            && sh.head_dim == 256
            && sh.kv_arena.block_size == 16
            && kv_is_unscaled
            && (sh.local_q_heads % (sh.local_kv_heads * 4)) == 0;
        let can_union_prefill = num_tokens >= 32
            && sh.head_dim == 256
            && sh.kv_arena.block_size == 16
            && kv_is_unscaled
            && (sh.local_q_heads % (sh.local_kv_heads * 4)) == 0
            && sh.qsa_topk_num_pages <= 192;

        if let Some(dcp) = self.dcp {
            if use_sparse {
                let scorer_desc = OnecatQsaScorerDesc {
                    q_idx: sc.d_idx_q.as_ptr(),
                    k_idx_cache: sh.k_idx_caches[li].as_ptr(),
                    block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                    token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens_cb.as_typed_ptr::<i32>(),
                    out_scores: ws_ptr.as_typed_mut_ptr::<f32>(),
                    out_topk_indices: ptr::null_mut(),
                    num_rows: num_tokens,
                    idx_heads: sh.qsa_indexer_heads,
                    idx_dim: sh.qsa_indexer_dim,
                    page_size: sh.qsa_page_size_idx,
                    max_pages: max_blocks_per_seq,
                    topk: 0,
                };
                if (max_q_len <= 8 || num_tokens <= 64)
                    && sh.qsa_indexer_heads == 4
                    && sh.qsa_indexer_dim == 128
                {
                    // Runtime-gated scorer skips -INFINITY past `visible` and skips
                    // short seqs on Main Path decode/verify (`max_q_len <= 8`).
                    // Jump-Forward (`M=9..64`) shares the TP-sharded Top-K with budget=0.
                    let gate_budget = if max_q_len <= 8
                        && self.allow_verify_gdn_3in1
                        && sh.qsa_indexer_budget <= sh.qsa_topk_num_pages * sh.kv_arena.block_size
                    {
                        sh.qsa_indexer_budget
                    } else {
                        0
                    };
                    self.run_qsa_gated_scorer_and_topk(
                        sess,
                        comm,
                        &scorer_desc,
                        ptrs,
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq,
                        score_bytes,
                        gate_budget,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                } else if score_bytes + 4096 <= ws_bytes
                    && !((sh.tp_size == 2 || sh.tp_size == 4)
                        && comm.is_some()
                        && num_tokens >= 256)
                {
                    if sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
                        ops_attn::qsa_index_score_gated(sess, &scorer_desc, 0, stream)?;
                    } else {
                        ops_attn::qsa_index_score(sess, &scorer_desc, stream)?;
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
                    self.run_qsa_prefill_scorer_and_topk(
                        sess,
                        comm,
                        &scorer_desc,
                        ptrs,
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq,
                        score_bytes,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            dcp.forward_attention(
                sess,
                comm,
                &crate::blocks::DcpAttentionArgs {
                    q: DevicePtr::from_buf(&sc.d_qkv),
                    kv_arena: &sh.kv_arena,
                    kv_layer_idx: li,
                    block_table: DevicePtr::from_buf(self.d_block_table),
                    topk_pages: if use_sparse {
                        DevicePtr::from_buf(&sc.d_topk_pages)
                    } else {
                        DevicePtr::null()
                    },
                    seq_lens: ptrs.seq_lens,
                    query_start_loc: ptrs.q_start,
                    query_positions: ptrs.positions,
                    q_gate: gate_ptr,
                    output: DeviceMutPtr::from_buf(&sc.d_attn_out),
                    workspace: ws_ptr,
                    workspace_bytes: ws_bytes,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_kv_len,
                    max_blocks_per_seq,
                    topk_num_pages: if use_sparse { sh.qsa_topk_num_pages } else { 0 },
                    softmax_scale,
                    is_causal: true,
                },
                stream,
            )?;
            gate_fused = true;
        } else if use_sparse {
            let scorer_desc = OnecatQsaScorerDesc {
                q_idx: sc.d_idx_q.as_ptr(),
                k_idx_cache: sh.k_idx_caches[li].as_ptr(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens_cb.as_typed_ptr::<i32>(),
                out_scores: ws_ptr.as_typed_mut_ptr::<f32>(),
                out_topk_indices: ptr::null_mut(),
                num_rows: num_tokens,
                idx_heads: sh.qsa_indexer_heads,
                idx_dim: sh.qsa_indexer_dim,
                page_size: sh.qsa_page_size_idx,
                max_pages: max_blocks_per_seq,
                topk: 0,
            };
            let sparse_desc = OnecatQsaSparseAttnDesc {
                q: sc.d_qkv.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: ks.as_ptr(),
                v_scales: vs.as_ptr(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                topk_pages: DevicePtr::from_buf(&sc.d_topk_pages).as_typed_ptr::<i32>(),
                token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                output: sc.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                topk_num_pages: sh.qsa_topk_num_pages,
                max_blocks_per_seq,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                block_size: sh.kv_arena.block_size,
                softmax_scale,
                kv_codec: sh.kv_arena.kv_codec,
            };

            if can_g4_dense
                && self.allow_verify_gdn_3in1
                && sh.qsa_indexer_heads == 4
                && sh.qsa_indexer_dim == 128
            {
                // Runtime-gated CUDA-Graph decode path (handles C=1..64 via automatic
                // workspace sub-chunking inside `run_qsa_gated_scorer_and_topk`):
                //   seq_len <= budget -> Volta HMMA884 G=4/8 Dense + fused q_gate
                //   seq_len >  budget -> Volta HMMA884 Scorer -> TopK -> Page16 Sparse + fused q_gate
                // For C=1 DFlash2 long_verify (`num_seqs == 1 && max_q_len > 1`),
                // short_verify_l1_39_graphs handles `<= budget`, so skip redundant dense launch!
                let budget = sh.qsa_indexer_budget;
                let skip_dense_c1_sparse = self.allow_verify_gdn_3in1
                    && num_seqs == 1
                    && max_q_len > 1
                    && sh.dflash2.is_some();
                if !skip_dense_c1_sparse {
                    ops_attn::qsa_dense_decode_g4_m8_fp16(
                        &OnecatQsaDenseDecodeDesc {
                            q: sc.d_qkv.as_ptr(),
                            k_cache: kv.k_cache.as_ptr(),
                            v_cache: kv.v_cache.as_ptr(),
                            block_table: DevicePtr::from_buf(self.d_block_table)
                                .as_typed_ptr::<i32>(),
                            token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                            seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                            query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                            q_gate: gate_ptr.as_ptr(),
                            output: sc.d_attn_out.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_seqs,
                            num_tokens,
                            max_blocks_per_seq,
                            num_q_heads: sh.local_q_heads,
                            num_kv_heads: sh.local_kv_heads,
                            block_size: sh.kv_arena.block_size,
                            softmax_scale,
                            max_dense_kv_len: budget,
                        },
                        stream,
                    )?;
                }
                self.run_qsa_gated_scorer_and_topk(
                    sess,
                    comm,
                    &scorer_desc,
                    ptrs,
                    num_seqs,
                    num_tokens,
                    max_blocks_per_seq,
                    score_bytes,
                    budget,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_attn::qsa_sparse_decode_gated(sess, &sparse_desc, gate_ptr, budget, stream)?;
                gate_fused = true;
            } else if can_union_prefill {
                self.run_qsa_prefill_scorer_and_topk(
                    sess,
                    comm,
                    &scorer_desc,
                    ptrs,
                    num_seqs,
                    num_tokens,
                    max_blocks_per_seq,
                    score_bytes,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_attn::qsa_sparse_prefill_union_d256_fp16(sess, &sparse_desc, gate_ptr, stream)?;
                gate_fused = true;
            } else {
                // Generic FP16 / FP8_E4M3 / INT8 QSA sparse path (handles both decode and
                // long-context 64K-128K prefill via sub-chunked/TP-sharded scorer + top-K).
                if (max_q_len <= 8 || num_tokens <= 64)
                    && sh.qsa_indexer_heads == 4
                    && sh.qsa_indexer_dim == 128
                {
                    self.run_qsa_gated_scorer_and_topk(
                        sess,
                        comm,
                        &scorer_desc,
                        ptrs,
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq,
                        score_bytes,
                        0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                } else if score_bytes + 4096 <= ws_bytes
                    && !((sh.tp_size == 2 || sh.tp_size == 4)
                        && comm.is_some()
                        && num_tokens >= 256)
                {
                    if sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
                        ops_attn::qsa_index_score_gated(sess, &scorer_desc, 0, stream)?;
                    } else {
                        ops_attn::qsa_index_score(sess, &scorer_desc, stream)?;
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
                    self.run_qsa_prefill_scorer_and_topk(
                        sess,
                        comm,
                        &scorer_desc,
                        ptrs,
                        num_seqs,
                        num_tokens,
                        max_blocks_per_seq,
                        score_bytes,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
                ops_attn::qsa_sparse_attention(sess, &sparse_desc, stream)?;
            }
        } else if can_g4_dense {
            ops_attn::qsa_dense_decode_g4_m8_fp16(
                &OnecatQsaDenseDecodeDesc {
                    q: sc.d_qkv.as_ptr(),
                    k_cache: kv.k_cache.as_ptr(),
                    v_cache: kv.v_cache.as_ptr(),
                    block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                    token_to_seq: ptrs.tok_to_seq.as_typed_ptr::<i32>(),
                    seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                    query_positions: ptrs.positions.as_typed_ptr::<i32>(),
                    q_gate: gate_ptr.as_ptr(),
                    output: sc.d_attn_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs,
                    num_tokens,
                    max_blocks_per_seq,
                    num_q_heads: sh.local_q_heads,
                    num_kv_heads: sh.local_kv_heads,
                    block_size: sh.kv_arena.block_size,
                    softmax_scale,
                    max_dense_kv_len: 0,
                },
                stream,
            )?;
            gate_fused = true;
        } else {
            let pa_desc = OnecatPagedAttnDesc {
                q: sc.d_qkv.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: ks.as_ptr(),
                v_scales: vs.as_ptr(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                query_start_loc: ptrs.q_start.as_typed_ptr::<i32>(),
                output: sc.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                block_size: sh.kv_arena.block_size,
                sliding_window: 0,
                softmax_scale,
                kv_codec: sh.kv_arena.kv_codec,
                is_causal: true,
            };
            if attn.q_gate_proj.is_some() {
                ops_attn::paged_attention_gated_fp16(sess, &pa_desc, gate_ptr, stream)?;
                gate_fused = true;
            } else {
                ops_attn::paged_attention(sess, &pa_desc, stream)?;
            }
        }

        if attn.q_gate_proj.is_some() && !gate_fused {
            ops_hc::sigmoid_mul_fp16(
                DevicePtr::from_buf(&sc.d_attn_out),
                DevicePtr::from_buf(&sc.d_z_or_gate),
                DeviceMutPtr::from_buf(&sc.d_attn_out),
                (num_tokens as i64) * (q_dim_local as i64),
                stream,
            )?;
        }

        let mut attn_oproj_fused_qpn8: Option<&'a PackedM8Weight> = None;
        if can_hcx_after_attn
            && self.allow_m8_decode_proj(max_q_len)
            && let Some(ref pw) = attn.m8_o_proj
            && ((pw.k == 1024 && pw.n == 2048) || (pw.k == 1536 && pw.n == 2560))
        {
            attn_oproj_fused_qpn8 = Some(pw);
        }
        if attn_oproj_fused_qpn8.is_none() {
            let m8_o_proj = if self.allow_m8_decode_proj(max_q_len) {
                attn.m8_o_proj.as_ref()
            } else {
                None
            };
            linear_forward_m8_or_fast(
                &attn.o_proj,
                m8_o_proj,
                sess,
                DevicePtr::from_buf(&sc.d_attn_out),
                attn_out_dst,
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(attn_oproj_fused_qpn8)
    }
}
