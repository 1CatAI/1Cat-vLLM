// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense MTP single-layer Transformer core forward.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec::{self as ops_spec, MtpCompactSyncArgs};
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommRmsNormDesc, OnecatDtype,
    OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatRmsNormDesc, OnecatSplit4WayDesc,
    OnecatStream, Session,
};

use crate::blocks::dense_ops::supports_k16_activation;
use crate::blocks::{is_unsupported, require_comm};

use super::Qwen35DenseRank;
use super::types::{FullAttnQkvProj, MtpShared, Qwen35ExecView, Qwen35MtpCoreScratch};

/// Device pointers for post-KV-write accepted-row compaction during MTP Sync (`M = eff_b`).
#[derive(Copy, Clone)]
pub(super) struct MtpSyncCompact {
    pub(super) accept_indices: DevicePtr,
    pub(super) sync_seq_lens: DeviceMutPtr,
    pub(super) sync_query_start_loc: DeviceMutPtr,
    pub(super) k_steps: i32,
}

/// Post-KV-write execution mode for the single-layer MTP Transformer block.
pub(super) enum MtpPostKvMode<'a> {
    Full,
    KvOnly,
    SyncCompact(MtpSyncCompact),
    PrefillCompact {
        finished: &'a [(usize, usize)],
        compact_seq_lens: DevicePtr,
        compact_query_start_loc: DevicePtr,
        block_table_mut: DeviceMutPtr,
    },
}

impl Qwen35DenseRank {
    /// Delegates to `Qwen35ExecView::forward_mtp_layer_core_ex` using Main Path's MTP shared & scratch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_layer_core(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: DevicePtr,
        in_hidden: DevicePtr,
        positions: DevicePtr,
        slot_mapping: DevicePtr,
        block_table: DevicePtr,
        seq_lens: DevicePtr,
        query_start_loc: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        post_kv: MtpPostKvMode<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let core_scratch = mtp.core_scratch();
        self.exec_view().forward_mtp_layer_core_ex(
            sess,
            comm,
            &mtp.shared,
            &core_scratch,
            token_ids,
            in_hidden,
            positions,
            slot_mapping,
            block_table,
            seq_lens,
            query_start_loc,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            post_kv,
            stream,
        )
    }
}

impl Qwen35ExecView<'_> {
    /// Prefill-lane MTP KV-cache population (intermediate chunk, `produces_output == false`):
    /// runs pre-FC + FC + KV write only and skips attention, O-proj, MLP, and final_norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_layer_core(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &MtpShared,
        mtp_sc: &Qwen35MtpCoreScratch<'_>,
        token_ids: DevicePtr,
        in_hidden: DevicePtr,
        positions: DevicePtr,
        slot_mapping: DevicePtr,
        block_table: DevicePtr,
        seq_lens: DevicePtr,
        query_start_loc: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_mtp_layer_core_ex(
            sess,
            comm,
            mtp,
            mtp_sc,
            token_ids,
            in_hidden,
            positions,
            slot_mapping,
            block_table,
            seq_lens,
            query_start_loc,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            MtpPostKvMode::KvOnly,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_layer_core_ex(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &MtpShared,
        mtp_sc: &Qwen35MtpCoreScratch<'_>,
        token_ids: DevicePtr,
        in_hidden: DevicePtr,
        positions: DevicePtr,
        slot_mapping: DevicePtr,
        block_table: DevicePtr,
        seq_lens: DevicePtr,
        query_start_loc: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        post_kv: MtpPostKvMode<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();
        let h = sh.hidden_size;
        let (fc_w, attn_qkv_w, attn_o_w, mlp_gate_up_w, mlp_down_w) = if num_tokens <= 256 {
            if let Some(ql) = mtp.quant_layer.as_ref() {
                (
                    &ql.fc,
                    &ql.attn_qkv,
                    &ql.attn_o,
                    &ql.mlp_gate_up,
                    &ql.mlp_down,
                )
            } else {
                (
                    &mtp.weights.fc,
                    &mtp.weights.attn_qkv,
                    &mtp.weights.attn_o,
                    &mtp.weights.mlp_gate_up,
                    &mtp.weights.mlp_down,
                )
            }
        } else {
            (
                &mtp.weights.fc,
                &mtp.weights.attn_qkv,
                &mtp.weights.attn_o,
                &mtp.weights.mlp_gate_up,
                &mtp.weights.mlp_down,
            )
        };

        let mtp_dp = if num_tokens <= 256 && (sh.tp_size == 2 || sh.tp_size == 4) {
            comm.and_then(DirectPushMailbox::query)
        } else {
            None
        };
        let mut did_input_norm = false;
        let mut used_fc_prefill_sp = false;
        let mut fc_k16_valid = false;
        let run_rms = |input: DevicePtr, weight: DevicePtr, output: DeviceMutPtr| -> Result<()> {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: input.as_ptr(),
                    weight: weight.as_ptr(),
                    output: output.as_mut_ptr(),
                    num_tokens,
                    hidden_size: h,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )
        };

        // 1. Pre-FC GemmaRMSNorm on embed(input_ids) and input hidden_states + row-parallel mtp.fc
        if sh.tp_size == 1 {
            ops_tensor::embedding_lookup_fp16(
                token_ids,
                sh.embed_tokens,
                DeviceMutPtr::from_buf(&sc.d_residual),
                num_tokens,
                h,
                sh.vocab_size,
                stream,
            )?;
            run_rms(
                DevicePtr::from_buf(&sc.d_residual),
                mtp.weights.pre_fc_norm_embedding,
                DeviceMutPtr::from_buf(mtp_sc.d_norm_tmp),
            )?;
            run_rms(
                in_hidden,
                mtp.weights.pre_fc_norm_hidden,
                DeviceMutPtr::from_buf(&sc.d_residual),
            )?;
            ops_tensor::concat_2way_fp16(
                DevicePtr::from_buf(mtp_sc.d_norm_tmp),
                DevicePtr::from_buf(&sc.d_residual),
                DeviceMutPtr::from_buf(mtp_sc.d_fc_buf),
                num_tokens,
                h,
                h,
                stream,
            )?;
            fc_w.forward(
                sess,
                mtp_sc.d_fc_buf.as_ptr(),
                sc.d_residual.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        } else {
            let fc_in = if sh.tp_size == 2 {
                if sh.rank == 0 {
                    ops_tensor::embedding_lookup_fp16(
                        token_ids,
                        sh.embed_tokens,
                        DeviceMutPtr::from_buf(&sc.d_residual),
                        num_tokens,
                        h,
                        sh.vocab_size,
                        stream,
                    )?;
                    run_rms(
                        DevicePtr::from_buf(&sc.d_residual),
                        mtp.weights.pre_fc_norm_embedding,
                        DeviceMutPtr::from_buf(mtp_sc.d_fc_buf),
                    )?;
                } else {
                    run_rms(
                        in_hidden,
                        mtp.weights.pre_fc_norm_hidden,
                        DeviceMutPtr::from_buf(mtp_sc.d_fc_buf),
                    )?;
                }
                DevicePtr::from_buf(mtp_sc.d_fc_buf)
            } else {
                // TP4 / TP8: lower half of ranks own embed slices, upper half own hidden slices.
                let half = sh.tp_size / 2;
                let slice_w = h / (half as i32);
                let shard_idx = sh.rank % half;
                if sh.rank < half {
                    ops_tensor::embedding_lookup_fp16(
                        token_ids,
                        sh.embed_tokens,
                        DeviceMutPtr::from_buf(&sc.d_residual),
                        num_tokens,
                        h,
                        sh.vocab_size,
                        stream,
                    )?;
                    run_rms(
                        DevicePtr::from_buf(&sc.d_residual),
                        mtp.weights.pre_fc_norm_embedding,
                        DeviceMutPtr::from_buf(mtp_sc.d_norm_tmp),
                    )?;
                } else {
                    run_rms(
                        in_hidden,
                        mtp.weights.pre_fc_norm_hidden,
                        DeviceMutPtr::from_buf(mtp_sc.d_norm_tmp),
                    )?;
                }

                let slab_bytes = (num_tokens as usize) * (slice_w as usize) * 2;
                if num_tokens == 1 {
                    DevicePtr::from_buf_offset(
                        mtp_sc.d_norm_tmp,
                        shard_idx * (slice_w as usize) * 2,
                    )
                } else {
                    if half != 2 && half != 4 {
                        bail!(
                            "unsupported TP size {} for MTP fc row-parallel sharding",
                            sh.tp_size
                        );
                    }
                    let (out2, out3, d23) = if half == 4 {
                        (
                            DeviceMutPtr::from_buf_offset(mtp_sc.d_fc_buf, 2 * slab_bytes),
                            DeviceMutPtr::from_buf_offset(mtp_sc.d_fc_buf, 3 * slab_bytes),
                            slice_w,
                        )
                    } else {
                        (DeviceMutPtr::null(), DeviceMutPtr::null(), 0)
                    };
                    ops_tensor::split_4way_fp16(
                        &OnecatSplit4WayDesc {
                            src: mtp_sc.d_norm_tmp.as_ptr(),
                            out0: DeviceMutPtr::from_buf_offset(mtp_sc.d_fc_buf, 0).as_mut_ptr(),
                            out1: DeviceMutPtr::from_buf_offset(mtp_sc.d_fc_buf, slab_bytes)
                                .as_mut_ptr(),
                            out2: out2.as_mut_ptr(),
                            out3: out3.as_mut_ptr(),
                            num_tokens,
                            d0: slice_w,
                            d1: slice_w,
                            d2: d23,
                            d3: d23,
                        },
                        stream,
                    )?;
                    DevicePtr::from_buf_offset(mtp_sc.d_fc_buf, shard_idx * slab_bytes)
                }
            };

            // Unified TP2 / TP4 / TP8 row-parallel mtp.fc + DirectPush overwrite_res (+ K16 twin).
            if num_tokens <= 256 {
                let did_fc_dp = self.forward_row_parallel_direct_push(
                    sess,
                    mtp_dp.as_ref(),
                    fc_w,
                    fc_in,
                    DevicePtr::null(),
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                let c = require_comm(comm, "Qwen35 MTP fc overwrite_res")?;
                let qkv_k16 = match attn_qkv_w {
                    FullAttnQkvProj::FusedAll { qkv_gate, .. } => supports_k16_activation(qkv_gate),
                    FullAttnQkvProj::FusedQGate { q_qgate, .. } => supports_k16_activation(q_qgate),
                    FullAttnQkvProj::Separate { q_proj, .. } => supports_k16_activation(q_proj),
                };
                let want_k16 = did_fc_dp && (9..=40).contains(&num_tokens) && qkv_k16;
                let k16_out = if want_k16 {
                    DeviceMutPtr::from_buf(&sc.d_hidden_k16)
                } else {
                    DeviceMutPtr::null()
                };
                let mut ran_overwrite = false;
                if (sh.tp_size == 2 || sh.tp_size == 4) && c.has_nvlink_p2p() {
                    match ops_comm::push_1stage_rms_norm_fp16_overwrite_res(
                        c,
                        &OnecatCommRmsNormDesc {
                            hidden_inout: sc.d_hidden.as_mut_ptr(),
                            residual_inout: sc.d_residual.as_mut_ptr(),
                            norm_weight: mtp.weights.input_layernorm.as_ptr(),
                            k16_output: k16_out.as_mut_ptr(),
                            num_tokens,
                            hidden_size: h,
                            eps: sh.rms_eps,
                            gemma_style: sh.gemma_rms_norm,
                            recv_only: did_fc_dp,
                        },
                        stream,
                    ) {
                        Ok(()) => {
                            ran_overwrite = true;
                            did_input_norm = true;
                            fc_k16_valid = want_k16;
                        }
                        Err(err) if is_unsupported(&err) => {}
                        Err(err) => return Err(err),
                    }
                }
                if !ran_overwrite {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf(&sc.d_residual),
                        0,
                        (num_tokens as usize) * (h as usize) * 2,
                        stream,
                    )?;
                    self.all_reduce_add_rms_norm(
                        comm,
                        mtp.weights.input_layernorm,
                        num_tokens,
                        stream,
                    )?;
                    did_input_norm = true;
                }
            } else {
                let c = require_comm(comm, "Qwen35 MTP fc all_reduce")?;
                let ptr_bits = (sc.d_hidden.as_ptr() as usize)
                    | (sc.d_residual.as_ptr() as usize)
                    | (mtp.weights.input_layernorm.as_ptr() as usize)
                    | (mtp.weights.post_attention_layernorm.as_ptr() as usize)
                    | (mtp.weights.final_norm.as_ptr() as usize);
                let can_prefill_sp = (sh.tp_size == 2 || sh.tp_size == 4)
                    && (num_tokens as usize).is_multiple_of(sh.tp_size)
                    && (h & 7) == 0
                    && h <= 8192
                    && (ptr_bits & 15) == 0
                    && c.has_nvlink_p2p();
                if can_prefill_sp {
                    fc_w.forward(
                        sess,
                        fc_in.as_ptr(),
                        sc.d_hidden.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    let tpr = (num_tokens as usize) / sh.tp_size;
                    let shard_bytes = tpr * (h as usize) * 2;
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(&sc.d_residual, sh.rank * shard_bytes),
                        0,
                        shard_bytes,
                        stream,
                    )?;
                    match ops_comm::prefill_push_rs_rms_norm_ag_fp16(
                        c,
                        &OnecatCommRmsNormDesc {
                            hidden_inout: sc.d_hidden.as_mut_ptr(),
                            residual_inout: sc.d_residual.as_mut_ptr(),
                            norm_weight: mtp.weights.input_layernorm.as_ptr(),
                            num_tokens,
                            hidden_size: h,
                            eps: sh.rms_eps,
                            gemma_style: sh.gemma_rms_norm,
                            ..Default::default()
                        },
                        stream,
                    ) {
                        Ok(()) => {
                            did_input_norm = true;
                            used_fc_prefill_sp = true;
                        }
                        Err(err) if is_unsupported(&err) => {
                            ops_comm::all_reduce(
                                c,
                                DevicePtr::from_buf(&sc.d_hidden),
                                DeviceMutPtr::from_buf(&sc.d_residual),
                                (num_tokens as usize) * (h as usize),
                                OnecatDtype::ONECAT_DTYPE_FP16,
                                stream,
                            )?;
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    fc_w.forward(
                        sess,
                        fc_in.as_ptr(),
                        sc.d_residual.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    ops_comm::all_reduce(
                        c,
                        DevicePtr::from_buf(&sc.d_residual),
                        DeviceMutPtr::from_buf(&sc.d_residual),
                        (num_tokens as usize) * (h as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }
            }
        }

        // 2. MTP layer 0 input_layernorm (d_residual holds fc_out residual, d_hidden gets norm)
        if !did_input_norm {
            run_rms(
                DevicePtr::from_buf(&sc.d_residual),
                mtp.weights.input_layernorm,
                DeviceMutPtr::from_buf(&sc.d_hidden),
            )?;
        }

        // 3. MTP layer 0 Full Attention with its dedicated 1-layer Paged KV cache
        let mtp_in_k16 = if fc_k16_valid {
            DevicePtr::from_buf(&sc.d_hidden_k16)
        } else {
            DevicePtr::null()
        };
        let kv_only = matches!(post_kv, MtpPostKvMode::KvOnly);
        if kv_only
            && let FullAttnQkvProj::FusedQGate { kv, .. } | FullAttnQkvProj::Separate { kv, .. } =
                attn_qkv_w
        {
            self.run_kv_proj(sess, kv, num_tokens, ws_ptr, ws_bytes, stream)?;
        } else {
            self.run_full_attn_qkv(
                sess, attn_qkv_w, mtp_in_k16, num_tokens, ws_ptr, ws_bytes, stream,
            )?;
        }

        let (q_ptr, q_norm_ptr, nq_heads) = if kv_only {
            (std::ptr::null_mut(), std::ptr::null(), 0)
        } else {
            (
                sc.d_qkv.as_mut_ptr(),
                mtp.weights.q_norm_w.as_ptr(),
                sh.local_q_heads,
            )
        };
        let qk_desc = OnecatQkNormRopeKvDesc {
            q: q_ptr,
            k: sc.d_k.as_mut_ptr(),
            v: sc.d_v.as_ptr(),
            q_norm_w: q_norm_ptr,
            k_norm_w: mtp.weights.k_norm_w.as_ptr(),
            cos_sin_cache: sh.cos_sin_cache.as_ptr(),
            positions: positions.as_typed_ptr::<i32>(),
            slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
            k_cache: mtp.kv.k_cache.as_mut_ptr(),
            v_cache: mtp.kv.v_cache.as_mut_ptr(),
            k_scales: mtp.kv.k_scales_mut_ptr(),
            v_scales: mtp.kv.v_scales_mut_ptr(),
            num_tokens,
            num_q_heads: nq_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            rotary_dim: sh.rotary_dim,
            block_size: sh.kv_arena.block_size,
            rms_eps: sh.rms_eps,
            gemma_norm: sh.gemma_rms_norm,
            neox_style: true,
            kv_codec: mtp.kv_codec,
        };
        ops_attention::qk_norm_rope_kv_write(&qk_desc, stream)?;
        if kv_only {
            return Ok(());
        }

        let (attn_num_seqs, attn_seq_lens, attn_q_start, attn_tokens, attn_max_q_len) =
            match post_kv {
                MtpPostKvMode::SyncCompact(scmp) => {
                    let q_dim_local = sh.local_q_heads * sh.head_dim;
                    let gate_inout = if attn_qkv_w.has_output_gate() {
                        DeviceMutPtr::from_buf(&sc.d_z_or_gate)
                    } else {
                        DeviceMutPtr::null()
                    };
                    ops_spec::mtp_compact_sync_rows(
                        &MtpCompactSyncArgs {
                            q_inout: DeviceMutPtr::from_buf(&sc.d_qkv),
                            gate_inout,
                            residual_inout: DeviceMutPtr::from_buf(&sc.d_residual),
                            verify_seq_lens: seq_lens,
                            accept_indices: scmp.accept_indices,
                            out_sync_seq_lens: scmp.sync_seq_lens,
                            out_sync_q_start: scmp.sync_query_start_loc,
                            eff_b: num_seqs,
                            k: scmp.k_steps,
                            q_dim: q_dim_local,
                            hidden_size: h,
                        },
                        stream,
                    )?;
                    (
                        num_seqs,
                        scmp.sync_seq_lens.as_const(),
                        scmp.sync_query_start_loc.as_const(),
                        num_seqs,
                        1,
                    )
                }
                MtpPostKvMode::PrefillCompact {
                    finished,
                    compact_seq_lens,
                    compact_query_start_loc,
                    block_table_mut,
                } => {
                    self.compact_mtp_prefill_rows(
                        comm,
                        mtp_sc,
                        finished,
                        attn_qkv_w.has_output_gate(),
                        used_fc_prefill_sp,
                        num_tokens,
                        max_blocks_per_seq,
                        block_table,
                        block_table_mut,
                        stream,
                    )?;
                    let n_fin = finished.len() as i32;
                    (n_fin, compact_seq_lens, compact_query_start_loc, n_fin, 1)
                }
                MtpPostKvMode::Full | MtpPostKvMode::KvOnly => {
                    (num_seqs, seq_lens, query_start_loc, num_tokens, max_q_len)
                }
            };

        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let pa_desc = OnecatPagedAttnDesc {
            q: sc.d_qkv.as_ptr(),
            k_cache: mtp.kv.k_cache.as_ptr(),
            v_cache: mtp.kv.v_cache.as_ptr(),
            k_scales: mtp.kv.k_scales_ptr(),
            v_scales: mtp.kv.v_scales_ptr(),
            block_table: block_table.as_typed_ptr::<i32>(),
            seq_lens: attn_seq_lens.as_typed_ptr::<i32>(),
            query_start_loc: attn_q_start.as_typed_ptr::<i32>(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_seqs: attn_num_seqs,
            num_tokens: attn_tokens,
            max_q_len: attn_max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            block_size: sh.kv_arena.block_size,
            sliding_window: 0,
            softmax_scale,
            kv_codec: mtp.kv_codec,
            is_causal: true,
        };
        if attn_qkv_w.has_output_gate() {
            ops_attention::paged_attention_gated_fp16(
                sess,
                &pa_desc,
                DevicePtr::from_buf(&sc.d_z_or_gate),
                stream,
            )?;
        } else {
            ops_attention::paged_attention(sess, &pa_desc, stream)?;
        }

        let did_mtp_attn_dp = self.forward_row_parallel_direct_push(
            sess,
            mtp_dp.as_ref(),
            attn_o_w,
            DevicePtr::from_buf(&sc.d_attn_out),
            DevicePtr::null(),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            attn_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 4. Post-attention AllReduce + Residual Add + RMSNorm (+ K16 twin or SP for M > 64)
        let mtp_k16_valid = self.all_reduce_add_rms_norm_target(
            comm,
            mtp.weights.post_attention_layernorm,
            attn_tokens,
            did_mtp_attn_dp,
            supports_k16_activation(mlp_gate_up_w),
            true,
            stream,
        )?;

        // 5. MTP layer 0 Dense SwiGLU MLP
        let (ran_mtp_gu, mtp_mid_k16) = self.forward_linear_qpn2_ex(
            sess,
            mlp_gate_up_w,
            DevicePtr::from_buf(&sc.d_hidden),
            if mtp_k16_valid {
                DevicePtr::from_buf(&sc.d_hidden_k16)
            } else {
                DevicePtr::null()
            },
            DeviceMutPtr::from_buf(&sc.d_mlp_mid),
            DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16),
            attn_tokens,
            true,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if !ran_mtp_gu {
            let fused = mlp_gate_up_w.try_forward_fused_silu_mul(
                sess,
                sc.d_hidden.as_ptr(),
                sc.d_mlp_mid.as_mut_ptr(),
                attn_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            if !fused {
                mlp_gate_up_w.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_gate_up.as_mut_ptr(),
                    attn_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_norm::silu_and_mul_fp16(
                    DevicePtr::from_buf(&sc.d_gate_up),
                    DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                    attn_tokens,
                    sh.inter_local,
                    0.0,
                    stream,
                )?;
            }
        }
        let did_mtp_mlp_dp = self.forward_row_parallel_direct_push(
            sess,
            mtp_dp.as_ref(),
            mlp_down_w,
            DevicePtr::from_buf(&sc.d_mlp_mid),
            if mtp_mid_k16 {
                DevicePtr::from_buf(&sc.d_mlp_mid_k16)
            } else {
                DevicePtr::null()
            },
            DeviceMutPtr::from_buf(&sc.d_hidden),
            attn_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 6. Final AllReduce + Residual Add + mtp.norm (Gemma 1+w) -> post-norm hidden in d_hidden
        let _ = self.all_reduce_add_rms_norm_target(
            comm,
            mtp.weights.final_norm,
            attn_tokens,
            did_mtp_mlp_dp,
            false,
            true,
            stream,
        )?;
        Ok(())
    }
}
