// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone Qwen4 / Flash-Next MTP attention & chunked QSA sparse/dense
// forward helpers (safe Rust).

use std::ptr;

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc,
    OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatQsaDenseDecodeDesc, OnecatQsaFusedPrepDesc,
    OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaSparseAttnDesc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::super::linear::{linear_forward_fast, linear_forward_m8_or_fast};
use super::super::mtp_weights::Qwen4MtpShared;
use super::super::shared::Qwen4ExecView;
use super::super::types::{PackedM8Weight, Qwen4AttnWeights, TargetStepPtrs};
use super::mtp_should_run_qsa_sparse;

impl Qwen4ExecView<'_> {
    /// Runs chunked/TP-sharded QSA scoring + top-K page selection (never falls back to dense O(N^2)).
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_qsa_scorer_topk(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scorer_desc: &OnecatQsaScorerDesc,
        qsa_ptrs: &TargetStepPtrs,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_blocks_per_seq: i32,
        score_bytes: usize,
        gate_budget: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        if max_q_len <= 8 && sh.qsa_indexer_heads == 4 && sh.qsa_indexer_dim == 128 {
            self.run_qsa_gated_scorer_and_topk(
                sess,
                comm,
                scorer_desc,
                qsa_ptrs,
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                score_bytes,
                gate_budget,
                ws_ptr,
                ws_bytes,
                stream,
            )
        } else {
            self.run_qsa_prefill_scorer_and_topk(
                sess,
                comm,
                scorer_desc,
                qsa_ptrs,
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                score_bytes,
                ws_ptr,
                ws_bytes,
                stream,
            )
        }
    }

    /// Runs QSA sparse/dense/DCP attention + output gate + `o_proj` -> `self.scratch.d_hidden`
    /// once `d_qkv` (normalized + rotated Q), `d_z_or_gate`, KV caches, and `d_idx_q` (when
    /// `use_sparse`) are already populated. Never falls back to dense O(N^2) when `use_sparse`.
    /// Returns `Some(pw)` when `o_proj` is deferred into the following 1-hop TP4 HCX kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_attn_compute_and_oproj<'a>(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &Qwen4MtpShared,
        attn: &'a Qwen4AttnWeights,
        positions_ptr: DevicePtr,
        seq_lens_ptr: DevicePtr,
        seq_lens_cb_ptr: DevicePtr,
        tok_to_seq_ptr: DevicePtr,
        q_start_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        use_sparse: bool,
        can_hcx_after_attn: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Option<&'a PackedM8Weight>> {
        let sh = self.shared;
        let sc = self.scratch;
        let li = attn.kv_layer_idx;
        let kv = &mtp.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());

        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let score_bytes = (num_tokens as usize)
            * (max_blocks_per_seq as usize)
            * (sh.qsa_page_size_idx as usize)
            * 4;
        let gate_ptr = if attn.q_gate_proj.is_some() {
            DevicePtr::from_buf(&sc.d_z_or_gate)
        } else {
            DevicePtr::null()
        };
        let kv_is_unscaled = !mtp.kv_arena.kv_codec_kind.has_scales();
        let can_g4_dense = self.allow_global_bss_decode_kernels()
            && max_q_len <= 8
            && num_seqs <= 64
            && sh.head_dim == 256
            && mtp.kv_arena.block_size == 16
            && kv_is_unscaled
            && (sh.local_q_heads % (sh.local_kv_heads * 4)) == 0
            && (num_seqs * (sh.local_q_heads / 4)) <= 1024;
        let can_union_prefill = num_tokens >= 32
            && sh.head_dim == 256
            && mtp.kv_arena.block_size == 16
            && kv_is_unscaled
            && (sh.local_q_heads % (sh.local_kv_heads * 4)) == 0
            && sh.qsa_topk_num_pages <= 192;

        let qsa_ptrs = TargetStepPtrs {
            token_ids: DevicePtr::null(),
            positions: positions_ptr,
            rope_positions: positions_ptr,
            slot_mapping: DevicePtr::null(),
            seq_lens: seq_lens_ptr,
            seq_lens_cb: seq_lens_cb_ptr,
            tok_to_seq: tok_to_seq_ptr,
            q_start: q_start_ptr,
            state_slots: DevicePtr::null(),
            gdn_state_slots: DevicePtr::null(),
            gdn_replay_lens: DevicePtr::null(),
            gdn_rmap: DevicePtr::null(),
            out_state_slots: DevicePtr::null(),
        };
        let make_scorer_desc = || OnecatQsaScorerDesc {
            q_idx: sc.d_idx_q.as_ptr(),
            k_idx_cache: mtp.k_idx_caches[li].as_ptr(),
            block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
            token_to_seq: tok_to_seq_ptr.as_typed_ptr::<i32>(),
            seq_lens: seq_lens_cb_ptr.as_typed_ptr::<i32>(),
            out_scores: ws_ptr.as_typed_mut_ptr::<f32>(),
            out_topk_indices: ptr::null_mut(),
            num_rows: num_tokens,
            idx_heads: sh.qsa_indexer_heads,
            idx_dim: sh.qsa_indexer_dim,
            page_size: sh.qsa_page_size_idx,
            max_pages: max_blocks_per_seq,
            topk: 0,
        };
        let make_dense_g4_desc = |max_dense_kv_len: i32| OnecatQsaDenseDecodeDesc {
            q: sc.d_qkv.as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
            token_to_seq: tok_to_seq_ptr.as_typed_ptr::<i32>(),
            seq_lens: seq_lens_ptr.as_typed_ptr::<i32>(),
            query_positions: positions_ptr.as_typed_ptr::<i32>(),
            q_gate: gate_ptr.as_ptr(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_seqs,
            num_tokens,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            block_size: mtp.kv_arena.block_size,
            softmax_scale,
            max_dense_kv_len,
        };

        let mut gate_fused = false;
        if let Some(dcp) = self.dcp {
            if use_sparse {
                let scorer_desc = make_scorer_desc();
                let gate_budget = if self.allow_verify_gdn_3in1
                    && sh.qsa_indexer_budget <= sh.qsa_topk_num_pages * mtp.kv_arena.block_size
                {
                    sh.qsa_indexer_budget
                } else {
                    0
                };
                self.run_mtp_qsa_scorer_topk(
                    sess,
                    comm,
                    &scorer_desc,
                    &qsa_ptrs,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_blocks_per_seq,
                    score_bytes,
                    gate_budget,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            dcp.forward_attention(
                sess,
                comm,
                &crate::blocks::DcpAttentionArgs {
                    q: DevicePtr::from_buf(&sc.d_qkv),
                    kv_arena: &mtp.kv_arena,
                    kv_layer_idx: li,
                    block_table: DevicePtr::from_buf(self.d_block_table),
                    topk_pages: if use_sparse {
                        DevicePtr::from_buf(&sc.d_topk_pages)
                    } else {
                        DevicePtr::null()
                    },
                    seq_lens: seq_lens_ptr,
                    query_start_loc: q_start_ptr,
                    query_positions: positions_ptr,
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
            let scorer_desc = make_scorer_desc();
            let sparse_desc = OnecatQsaSparseAttnDesc {
                q: sc.d_qkv.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: ks.as_ptr(),
                v_scales: vs.as_ptr(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                topk_pages: DevicePtr::from_buf(&sc.d_topk_pages).as_typed_ptr::<i32>(),
                token_to_seq: tok_to_seq_ptr.as_typed_ptr::<i32>(),
                seq_lens: seq_lens_ptr.as_typed_ptr::<i32>(),
                query_positions: positions_ptr.as_typed_ptr::<i32>(),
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
                block_size: mtp.kv_arena.block_size,
                softmax_scale,
                kv_codec: mtp.kv_arena.kv_codec,
            };
            if can_g4_dense
                && self.allow_verify_gdn_3in1
                && sh.qsa_indexer_heads == 4
                && sh.qsa_indexer_dim == 128
            {
                let budget = sh.qsa_indexer_budget;
                ops_attn::qsa_dense_decode_g4_m8_fp16(&make_dense_g4_desc(budget), stream)?;
                self.run_qsa_gated_scorer_and_topk(
                    sess,
                    comm,
                    &scorer_desc,
                    &qsa_ptrs,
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
                    &qsa_ptrs,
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
                self.run_mtp_qsa_scorer_topk(
                    sess,
                    comm,
                    &scorer_desc,
                    &qsa_ptrs,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_blocks_per_seq,
                    score_bytes,
                    0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_attn::qsa_sparse_attention(sess, &sparse_desc, stream)?;
            }
        } else if can_g4_dense {
            ops_attn::qsa_dense_decode_g4_m8_fp16(&make_dense_g4_desc(0), stream)?;
            gate_fused = true;
        } else {
            let pa_desc = OnecatPagedAttnDesc {
                q: sc.d_qkv.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: ks.as_ptr(),
                v_scales: vs.as_ptr(),
                block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                seq_lens: seq_lens_ptr.as_typed_ptr::<i32>(),
                query_start_loc: q_start_ptr.as_typed_ptr::<i32>(),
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
                block_size: mtp.kv_arena.block_size,
                softmax_scale,
                kv_codec: mtp.kv_arena.kv_codec,
                is_causal: true,
                ..Default::default()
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
                (num_tokens as i64) * ((sh.local_q_heads * sh.head_dim) as i64),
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
                DeviceMutPtr::from_buf(&sc.d_hidden),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(attn_oproj_fused_qpn8)
    }

    /// Executes one standalone MTP attention layer against `mtp.kv_arena` (FP16 / FP8 / INT8 KV)
    /// and optional MTP QSA indexer caches.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_attn_block<'a>(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &Qwen4MtpShared,
        attn: &'a Qwen4AttnWeights,
        positions_ptr: DevicePtr,
        rope_positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        seq_lens_ptr: DevicePtr,
        seq_lens_cb_ptr: DevicePtr,
        tok_to_seq_ptr: DevicePtr,
        q_start_ptr: DevicePtr,
        state_slots_ptr: DevicePtr,
        out_state_slots_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        can_hcx_after_attn: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Option<&'a PackedM8Weight>> {
        let sh = self.shared;
        let sc = self.scratch;
        let attn_in = DevicePtr::from_buf(&sc.d_hidden);
        let mut idx_qk_done = false;
        let mut in_fused = false;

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
            if attn.m8_in_has_idx && mtp.has_qsa_indexer {
                outs_arr[c] = DeviceMutPtr::from_buf(&sc.d_idx_qk_raw);
                idx_qk_done = true;
            }
            let cnt = attn.m8_in_count;
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: attn_in.as_ptr(),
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
            in_fused = true;
        }

        if !in_fused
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
            let mut ws_arr = [*qw, *kw, *vw, DevicePtr::null(), DevicePtr::null()];
            let mut outs_arr = [
                DeviceMutPtr::from_buf(&sc.d_qkv),
                DeviceMutPtr::from_buf(&sc.d_k),
                DeviceMutPtr::from_buf(&sc.d_v),
                DeviceMutPtr::null(),
                DeviceMutPtr::null(),
            ];
            let mut ns_arr = [*qn, *kn, *vn, 0, 0];
            let mut cnt = 3usize;
            let mut qg_ok = true;
            if let Some(ref qg) = attn.q_gate_proj {
                if let LinearWeight::Fp16 {
                    weight: qgw,
                    n: qgn,
                    k: qgk,
                } = *qg
                    && qgk == *qk
                    && (qgn % 32) == 0
                {
                    ws_arr[cnt] = qgw;
                    outs_arr[cnt] = DeviceMutPtr::from_buf(&sc.d_z_or_gate);
                    ns_arr[cnt] = qgn;
                    cnt += 1;
                } else {
                    qg_ok = false;
                }
            }
            if qg_ok {
                if mtp.has_qsa_indexer
                    && let Some(ref idx) = attn.indexer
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
                        a: attn_in.as_ptr(),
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
                in_fused = true;
            }
        }

        if !in_fused {
            linear_forward_fast(
                &attn.q_proj,
                sess,
                attn_in,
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
                    attn_in,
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
                attn_in,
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
                attn_in,
                DeviceMutPtr::from_buf(&sc.d_v),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }

        let li = attn.kv_layer_idx;
        let kv = &mtp.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());
        let kv_slot_mapping = if let Some(dcp) = self.dcp {
            dcp.map_slots(slot_mapping_ptr, num_tokens, &mtp.kv_arena, stream)?
        } else {
            slot_mapping_ptr
        };

        let use_sparse = mtp_should_run_qsa_sparse(
            attn.indexer.is_some(),
            mtp.has_qsa_indexer,
            max_kv_len,
            sh.qsa_indexer_budget,
        );
        let can_fuse_qk_pre_idx = !self.has_active_mrope
            && positions_ptr.as_ptr() == rope_positions_ptr.as_ptr()
            && attn.indexer.is_some()
            && mtp.has_qsa_indexer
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
                    attn_in,
                    DeviceMutPtr::from_buf(&sc.d_idx_qk_raw),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            ops_attn::qsa_qk_norm_rope_kv_write_and_pre_index_quant(
                &OnecatQsaFusedPrepDesc {
                    q: sc.d_qkv.as_mut_ptr(),
                    k: sc.d_k.as_mut_ptr(),
                    v: sc.d_v.as_ptr(),
                    q_norm_w: attn.q_norm_w.as_ptr(),
                    k_norm_w: attn.k_norm_w.as_ptr(),
                    cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                    positions: positions_ptr.as_typed_ptr::<i32>(),
                    slot_mapping: kv_slot_mapping.as_typed_ptr::<i32>(),
                    k_cache: kv.k_cache.as_mut_ptr(),
                    v_cache: kv.v_cache.as_mut_ptr(),
                    qk_raw: sc.d_idx_qk_raw.as_ptr(),
                    idx_q_norm_w: idx.q_norm_w.as_ptr(),
                    idx_k_norm_w: idx.k_norm_w.as_ptr(),
                    query_start_loc: q_start_ptr.as_typed_ptr::<i32>(),
                    block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                    state_slots: state_slots_ptr.as_typed_ptr::<i32>(),
                    out_state_slots: out_state_slots_ptr.as_typed_ptr::<i32>(),
                    raw_k_ring: mtp.qsa_raw_k_rings[li].as_mut_ptr(),
                    k_idx_cache: mtp.k_idx_caches[li].as_mut_ptr(),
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
                },
                mtp.kv_arena.kv_codec,
                ks,
                vs,
                stream,
            )?;
        } else {
            ops_attn::qk_norm_rope_kv_write(
                &OnecatQkNormRopeKvDesc {
                    q: sc.d_qkv.as_mut_ptr(),
                    k: sc.d_k.as_mut_ptr(),
                    v: sc.d_v.as_ptr(),
                    q_norm_w: attn.q_norm_w.as_ptr(),
                    k_norm_w: attn.k_norm_w.as_ptr(),
                    cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                    positions: rope_positions_ptr.as_typed_ptr::<i32>(),
                    slot_mapping: kv_slot_mapping.as_typed_ptr::<i32>(),
                    k_cache: kv.k_cache.as_mut_ptr(),
                    v_cache: kv.v_cache.as_mut_ptr(),
                    k_scales: ks.as_mut_ptr(),
                    v_scales: vs.as_mut_ptr(),
                    num_tokens,
                    num_q_heads: sh.local_q_heads,
                    num_kv_heads: sh.local_kv_heads,
                    head_dim: sh.head_dim,
                    rotary_dim: sh.rotary_dim,
                    block_size: mtp.kv_arena.block_size,
                    rms_eps: sh.rms_eps,
                    gemma_norm: sh.gemma_rms_norm,
                    neox_style: true,
                    kv_codec: mtp.kv_arena.kv_codec,
                },
                stream,
            )?;

            if let Some(ref idx) = attn.indexer
                && mtp.has_qsa_indexer
            {
                if !idx_qk_done {
                    linear_forward_fast(
                        &idx.qk_proj,
                        sess,
                        attn_in,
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
                        positions: positions_ptr.as_typed_ptr::<i32>(),
                        query_start_loc: q_start_ptr.as_typed_ptr::<i32>(),
                        block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                        state_slots: state_slots_ptr.as_typed_ptr::<i32>(),
                        out_state_slots: out_state_slots_ptr.as_typed_ptr::<i32>(),
                        raw_k_ring: mtp.qsa_raw_k_rings[li].as_mut_ptr(),
                        k_idx_cache: mtp.k_idx_caches[li].as_mut_ptr(),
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

        self.run_mtp_attn_compute_and_oproj(
            sess,
            comm,
            mtp,
            attn,
            positions_ptr,
            seq_lens_ptr,
            seq_lens_cb_ptr,
            tok_to_seq_ptr,
            q_start_ptr,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            use_sparse,
            can_hcx_after_attn,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }
}
