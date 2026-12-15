// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone Qwen4 / Flash-Next (dmtp/MTP-5) & Qwen3.5/3.6-MoE MTP
// single-step layer forward, 1-hop TP4 HCX / MoE post-combine, & LM-head argmax (safe Rust).

#[path = "mtp_attn.rs"]
mod mtp_attn;
#[path = "mtp_prefill.rs"]
mod mtp_prefill;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatHcNormDesc, OnecatRmsNormDesc, OnecatStream,
    P2pLlHandle, Session,
};

use super::Qwen4MoeRank;
use super::linear::linear_forward_fast;
use super::mtp_weights::{
    Qwen4MtpInputProj, Qwen4MtpShared, Qwen4MtpState, Qwen4MtpStepScratchRef,
};
use super::shared::Qwen4ExecView;
use super::types::{PackedM8Weight, Qwen4AttnBlock, Qwen4Layer};

#[cfg(test)]
pub(super) use mtp_prefill::{
    MtpPrefillFinishedSeq, collect_mtp_prefill_finished, mtp_use_1layer_prefill_fast_path,
    needs_block_table_compaction,
};

/// Returns `true` when QSA sparse attention should be active for a standalone MTP step.
/// Unlike the legacy path, this NEVER silently falls back to dense O(N^2) attention when
/// `score_bytes > ws_bytes` because `run_qsa_gated_scorer_and_topk` / `run_qsa_prefill_scorer_and_topk`
/// transparently sub-chunk and TP-shard scoring within `ws_bytes`.
#[inline]
pub(super) fn mtp_should_run_qsa_sparse(
    layer_has_indexer: bool,
    mtp_has_qsa_indexer: bool,
    max_kv_len: i32,
    qsa_indexer_budget: i32,
) -> bool {
    layer_has_indexer && mtp_has_qsa_indexer && max_kv_len > qsa_indexer_budget
}

impl Qwen4ExecView<'_> {
    /// Broadcasts `[num_tokens, hidden_size]` FP16 tensor `src` across `hc_count` streams
    /// into `dst [num_tokens, hc_count * hidden_size]`.
    pub(super) fn expand_single_to_hyper(
        &self,
        src: DevicePtr,
        dst: DeviceMutPtr,
        scratch: DeviceMutPtr,
        num_tokens: i32,
        hc_count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.shared.hidden_size;
        if hc_count <= 1 {
            ops_mem::memcpy_d2d_async(dst, src, (num_tokens as usize) * (h as usize) * 2, stream)
        } else if hc_count == 2 {
            ops_tensor::concat_2way_fp16(src, src, dst, num_tokens, h, h, stream)
        } else if hc_count == 4 {
            ops_tensor::concat_2way_fp16(src, src, scratch, num_tokens, h, h, stream)?;
            ops_tensor::concat_2way_fp16(
                scratch.as_const(),
                scratch.as_const(),
                dst,
                num_tokens,
                h * 2,
                h * 2,
                stream,
            )
        } else {
            let row_bytes = (h as usize) * 2;
            let dst_stride = row_bytes * (hc_count as usize);
            for t in 0..(num_tokens as usize) {
                let s_ptr = src.byte_add(t * row_bytes);
                let d_row = dst.byte_add(t * dst_stride);
                for c in 0..(hc_count as usize) {
                    ops_mem::memcpy_d2d_async(
                        d_row.byte_add(c * row_bytes),
                        s_ptr,
                        row_bytes,
                        stream,
                    )?;
                }
            }
            Ok(())
        }
    }

    /// Runs token embedding + MTP input projection (`FlashNextHc` or `StandardConcat`) +
    /// pre-attention HC mix / RMSNorm. Leaves pre-attention activations in `self.scratch.d_hidden`
    /// and pre-attention residual state in `d_hyper` (+ `d_hc_inj` when `compute_inject`) or `d_residual`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_input_proj_and_pre_attn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        mtp: &Qwen4MtpShared,
        mtp_sc: &Qwen4MtpStepScratchRef<'_>,
        layer: &Qwen4Layer,
        token_ids_ptr: DevicePtr,
        in_hidden_ptr: DevicePtr,
        num_tokens: i32,
        compute_inject: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let h = sh.hidden_size;

        sh.vocab_embed.lookup_with_scratch(
            comm,
            token_ids_ptr,
            DeviceMutPtr::from_buf(mtp_sc.d_emb),
            self.d_embed_local_ids,
            num_tokens,
            stream,
        )?;

        match &mtp.input_proj {
            Qwen4MtpInputProj::FlashNextHc {
                fc_embedding,
                fc_hidden,
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                per_branch_hidden_norm,
            } => {
                let emb_in = if !pre_fc_norm_embedding.is_null() {
                    ops_hc::rms_norm_fp16(
                        &OnecatRmsNormDesc {
                            input: mtp_sc.d_emb.as_ptr(),
                            weight: pre_fc_norm_embedding.as_ptr(),
                            output: sc.d_hidden.as_mut_ptr(),
                            num_tokens,
                            hidden_size: h,
                            eps: sh.rms_eps,
                            gemma_style: sh.gemma_rms_norm,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    DevicePtr::from_buf(&sc.d_hidden)
                } else {
                    DevicePtr::from_buf(mtp_sc.d_emb)
                };
                linear_forward_fast(
                    fc_embedding,
                    sess,
                    emb_in,
                    DeviceMutPtr::from_buf(mtp_sc.d_fc_emb),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;

                let hid_in = if !pre_fc_norm_hidden.is_null() {
                    ops_hc::hc_rms_norm_fp16(
                        &OnecatHcNormDesc {
                            x: in_hidden_ptr.as_ptr(),
                            weight: pre_fc_norm_hidden.as_ptr(),
                            output: sc.d_hc_normed.as_mut_ptr(),
                            num_tokens,
                            hc_count: mtp.hc_count,
                            hidden_size: h,
                            eps: sh.rms_eps,
                            per_branch_weight: *per_branch_hidden_norm,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    DevicePtr::from_buf(&sc.d_hc_normed)
                } else {
                    in_hidden_ptr
                };
                linear_forward_fast(
                    fc_hidden,
                    sess,
                    hid_in,
                    DeviceMutPtr::from_buf(&sc.d_hyper),
                    num_tokens * mtp.hc_count,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;

                self.expand_single_to_hyper(
                    DevicePtr::from_buf(mtp_sc.d_fc_emb),
                    DeviceMutPtr::from_buf(&sc.d_hc_normed),
                    DeviceMutPtr::from_buf(&sc.d_hc_gate_logits),
                    num_tokens,
                    mtp.hc_count,
                    stream,
                )?;
                ops_hc::add_fp16(
                    DevicePtr::from_buf(&sc.d_hyper),
                    DevicePtr::from_buf(&sc.d_hc_normed),
                    DeviceMutPtr::from_buf(&sc.d_hyper),
                    (num_tokens as i64) * (mtp.seq_hidden_dim as i64),
                    stream,
                )?;

                let ahc = layer
                    .attn_hc
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("MTP HC layer missing attn_hc"))?;
                if self.try_hc_1hop_tp4_ex(
                    p2p_ll,
                    DevicePtr::null(),
                    DevicePtr::null(),
                    DevicePtr::null(),
                    4,
                    Some(ahc),
                    num_tokens,
                    stream,
                )? {
                    return Ok(());
                }
                self.hc_mix_fast(
                    sess,
                    ahc,
                    num_tokens,
                    compute_inject,
                    false,
                    false,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )
            }
            Qwen4MtpInputProj::StandardConcat {
                fc,
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
            } => {
                ops_hc::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: mtp_sc.d_emb.as_ptr(),
                        weight: pre_fc_norm_embedding.as_ptr(),
                        output: mtp_sc.d_fc_emb.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                ops_hc::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: in_hidden_ptr.as_ptr(),
                        weight: pre_fc_norm_hidden.as_ptr(),
                        output: sc.d_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                ops_tensor::concat_2way_fp16(
                    DevicePtr::from_buf(mtp_sc.d_fc_emb),
                    DevicePtr::from_buf(&sc.d_hidden),
                    DeviceMutPtr::from_buf(mtp_sc.d_concat_2h),
                    num_tokens,
                    h,
                    h,
                    stream,
                )?;
                linear_forward_fast(
                    fc,
                    sess,
                    DevicePtr::from_buf(mtp_sc.d_concat_2h),
                    DeviceMutPtr::from_buf(&sc.d_residual),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_hc::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: sc.d_residual.as_ptr(),
                        weight: layer.input_layernorm.as_ptr(),
                        output: sc.d_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )
            }
        }
    }

    /// Runs post-attention AllReduce (1-hop TP4 HCX when available) + HC combine / Add+RMSNorm +
    /// MoE/Dense MLP + final HC/norm. Leaves LM-head input `[num_tokens, H]` in `self.scratch.d_hidden`
    /// and (when `d_out_multi` is `Some`) next-step state `[num_tokens, seq_hidden_dim]` in `d_out_multi`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_post_attn_mlp_and_final(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        mtp: &Qwen4MtpShared,
        layer: &Qwen4Layer,
        attn_oproj_fused_qpn8: Option<&PackedM8Weight>,
        d_out_multi: Option<&DeviceBuffer>,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let h = sh.hidden_size;

        match &mtp.input_proj {
            Qwen4MtpInputProj::FlashNextHc { .. } => {
                let mhc = layer
                    .mlp_hc
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("MTP HC layer missing mlp_hc"))?;
                let attn_hcx_done = if let Some(pw) = attn_oproj_fused_qpn8 {
                    self.try_hc_1hop_tp4_ex(
                        p2p_ll,
                        DevicePtr::from_buf(&sc.d_attn_out),
                        DevicePtr::from_buf(&pw.codes),
                        DevicePtr::from_buf(&pw.scales_f16),
                        1,
                        Some(mhc),
                        num_tokens,
                        stream,
                    )?
                } else {
                    self.try_hc_1hop_tp4(
                        p2p_ll,
                        DevicePtr::from_buf(&sc.d_hidden),
                        Some(mhc),
                        num_tokens,
                        stream,
                    )?
                };
                if !attn_hcx_done {
                    let (mlp_nd, mlp_id) = self.all_reduce_and_hc_combine_from(
                        comm,
                        DevicePtr::from_buf(&sc.d_hidden),
                        Some(mhc),
                        num_tokens,
                        stream,
                    )?;
                    self.hc_mix_fast(
                        sess, mhc, num_tokens, true, mlp_nd, mlp_id, ws_ptr, ws_bytes, stream,
                    )?;
                }

                let final_hc = mtp.final_hc.as_ref().or(sh.final_hc.as_ref());
                let can_hcx_final = self.can_hc_1hop_tp4(p2p_ll, final_hc, num_tokens);
                let p2p_for_mlp = if can_hcx_final { p2p_ll } else { None };
                let (out_in_moe, moe_ar_prepushed, _) = self.run_mlp_compute(
                    sess,
                    p2p_for_mlp,
                    &layer.mlp,
                    DevicePtr::from_buf(&sc.d_hidden),
                    None,
                    final_hc,
                    num_tokens,
                    max_q_len,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                let mlp_src = if out_in_moe {
                    DevicePtr::from_buf(&sc.d_moe_out)
                } else {
                    DevicePtr::from_buf(&sc.d_hidden)
                };
                let hcx_mode = if out_in_moe && moe_ar_prepushed { 3 } else { 0 };
                let final_hcx_done = can_hcx_final
                    && self.try_hc_1hop_tp4_ex(
                        p2p_for_mlp,
                        mlp_src,
                        DevicePtr::null(),
                        DevicePtr::null(),
                        hcx_mode,
                        final_hc,
                        num_tokens,
                        stream,
                    )?;
                if final_hcx_done {
                    if let Some(out_multi) = d_out_multi {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf(out_multi),
                            DevicePtr::from_buf(&sc.d_hyper),
                            (num_tokens as usize) * (mtp.seq_hidden_dim as usize) * 2,
                            stream,
                        )?;
                    }
                } else {
                    let (f_nd, f_id) = self.all_reduce_and_hc_combine_from(
                        comm, mlp_src, final_hc, num_tokens, stream,
                    )?;
                    if let Some(out_multi) = d_out_multi {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf(out_multi),
                            DevicePtr::from_buf(&sc.d_hyper),
                            (num_tokens as usize) * (mtp.seq_hidden_dim as usize) * 2,
                            stream,
                        )?;
                        if let Some(fhc) = final_hc {
                            self.hc_mix_fast(
                                sess, fhc, num_tokens, false, f_nd, f_id, ws_ptr, ws_bytes, stream,
                            )?;
                        } else {
                            ops_mem::memcpy_d2d_async(
                                DeviceMutPtr::from_buf(&sc.d_hidden),
                                DevicePtr::from_buf(&sc.d_hyper),
                                (num_tokens as usize) * (h as usize) * 2,
                                stream,
                            )?;
                        }
                    }
                }
            }
            Qwen4MtpInputProj::StandardConcat { .. } => {
                self.all_reduce_add_rms_norm(
                    comm,
                    layer.post_attention_layernorm,
                    num_tokens,
                    stream,
                )?;
                let (out_in_moe, _, _) = self.run_mlp_compute(
                    sess,
                    None,
                    &layer.mlp,
                    DevicePtr::from_buf(&sc.d_hidden),
                    None,
                    None,
                    num_tokens,
                    max_q_len,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                if out_in_moe {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&sc.d_hidden),
                        DevicePtr::from_buf(&sc.d_moe_out),
                        (num_tokens as usize) * (h as usize) * 2,
                        stream,
                    )?;
                }
                let fnorm = if !mtp.final_norm.is_null() {
                    mtp.final_norm
                } else {
                    sh.final_norm
                };
                self.all_reduce_add_rms_norm(comm, fnorm, num_tokens, stream)?;
                if let Some(out_multi) = d_out_multi {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(out_multi),
                        DevicePtr::from_buf(&sc.d_hidden),
                        (num_tokens as usize) * (h as usize) * 2,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Runs one MTP step (Flash-Next Scheme-A multi-stream HC or Qwen3.5/3.6-MoE single-stream).
    /// Preserves the 19-arg signature called by `Qwen4PrefillLaneRunner` while automatically
    /// taking the 1-layer KV+indexer-only prefill fast path when `mtp_sc.d_out_multi.is_none()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_step_core(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &Qwen4MtpShared,
        mtp_sc: &Qwen4MtpStepScratchRef<'_>,
        layer_idx: usize,
        token_ids_ptr: DevicePtr,
        in_hidden_ptr: DevicePtr,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        seq_lens_ptr: DevicePtr,
        seq_lens_cb_ptr: DevicePtr,
        tok_to_seq_ptr: DevicePtr,
        q_start_ptr: DevicePtr,
        state_slots_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_mtp_step_core_ex(
            sess,
            comm,
            None,
            mtp,
            mtp_sc,
            layer_idx,
            token_ids_ptr,
            in_hidden_ptr,
            positions_ptr,
            positions_ptr,
            slot_mapping_ptr,
            seq_lens_ptr,
            seq_lens_cb_ptr,
            tok_to_seq_ptr,
            q_start_ptr,
            state_slots_ptr,
            DevicePtr::null(),
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            stream,
        )
    }

    /// Full standalone MTP step with explicit `p2p_ll`, `rope_positions_ptr`, and
    /// `out_state_slots_ptr` (preserving `raw_k_ring[state_slots]` across speculative draft steps
    /// and writing exact per-candidate QSA ring snapshots during MTP sync).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_step_core_ex(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        mtp: &Qwen4MtpShared,
        mtp_sc: &Qwen4MtpStepScratchRef<'_>,
        layer_idx: usize,
        token_ids_ptr: DevicePtr,
        in_hidden_ptr: DevicePtr,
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
        stream: OnecatStream,
    ) -> Result<()> {
        // On Prefill Lane (`d_out_multi == None`) with a 1-layer MTP head, no output tokens are
        // produced: populate ONLY KV cache + QSA indexer cache (100% bit-exact!).
        if mtp_sc.d_out_multi.is_none() && mtp.layers.len() == 1 {
            return self.run_mtp_prefill_kv_only(
                sess,
                comm,
                mtp,
                mtp_sc,
                token_ids_ptr,
                in_hidden_ptr,
                positions_ptr,
                rope_positions_ptr,
                slot_mapping_ptr,
                q_start_ptr,
                state_slots_ptr,
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                false,
                stream,
            );
        }

        let sc = self.scratch;
        let layer = &mtp.layers[layer_idx % mtp.layers.len()];
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();

        self.run_mtp_input_proj_and_pre_attn(
            sess,
            comm,
            p2p_ll,
            mtp,
            mtp_sc,
            layer,
            token_ids_ptr,
            in_hidden_ptr,
            num_tokens,
            true,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        let Qwen4AttnBlock::FullOrQsa(ref attn) = layer.attn else {
            bail!("MTP layer expected FullOrQsa attention");
        };
        let can_hcx_after_attn = matches!(mtp.input_proj, Qwen4MtpInputProj::FlashNextHc { .. })
            && self.can_hc_1hop_tp4(p2p_ll, layer.mlp_hc.as_ref(), num_tokens);
        let attn_oproj_fused_qpn8 = self.run_mtp_attn_block(
            sess,
            comm,
            mtp,
            attn,
            positions_ptr,
            rope_positions_ptr,
            slot_mapping_ptr,
            seq_lens_ptr,
            seq_lens_cb_ptr,
            tok_to_seq_ptr,
            q_start_ptr,
            state_slots_ptr,
            out_state_slots_ptr,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            can_hcx_after_attn,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        self.run_mtp_post_attn_mlp_and_final(
            sess,
            comm,
            p2p_ll,
            mtp,
            layer,
            attn_oproj_fused_qpn8,
            mtp_sc.d_out_multi,
            num_tokens,
            max_q_len,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }
}

impl Qwen4MoeRank {
    #[inline]
    pub(super) fn mtp_ref(&self) -> Result<&Qwen4MtpState> {
        self.mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))
    }

    #[inline]
    pub(super) fn mtp_mut(&mut self) -> Result<&mut Qwen4MtpState> {
        self.mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))
    }

    /// Returns `true` when the standalone MTP draft LM head can execute greedy argmax
    /// inside CUDA Graph capture (TP=1 or NVLink P2P sharded vocab).
    #[inline]
    pub(super) fn can_capture_mtp_lm_head(&self, comm: Option<&Comm>) -> bool {
        if let Some(ref mtp) = self.mtp
            && let Some(ref own) = mtp.own_lm_head
        {
            return own.can_capture_argmax(comm);
        }
        self.lm_head.can_capture_argmax(comm)
    }

    /// Runs the MTP LM head (dedicated `mtp.own_lm_head`, or shared HotVocab QPN4/QPN8
    /// `self.lm_head`) and writes greedy token IDs to `out_ids`.
    pub(super) fn run_mtp_lm_head_argmax(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        hidden_ptr: DevicePtr,
        num_rows: i32,
        out_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 {
            return Ok(());
        }
        let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
        let ws_bytes = self.scratch.d_workspace.len();
        if let Some(ref mtp) = self.mtp
            && let Some(ref own_head) = mtp.own_lm_head
        {
            own_head.project_and_local_argmax(
                sess, hidden_ptr, num_rows, ws_ptr, ws_bytes, 8, 0, stream,
            )?;
            return own_head
                .finish_greedy_argmax(comm, num_rows, out_ids, true, true, false, stream);
        }
        self.lm_head.run_qpn_draft_argmax(
            sess, comm, hidden_ptr, num_rows, out_ids, ws_ptr, ws_bytes, stream,
        )
    }
}
