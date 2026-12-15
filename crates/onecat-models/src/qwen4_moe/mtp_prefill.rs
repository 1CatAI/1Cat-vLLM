// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Lossless 1-layer standalone MTP prefill fast path (KV + QSA indexer only
// on non-final tokens; attention + MoE + LM head strictly on output-producing final tokens).

use anyhow::{Result, bail, ensure};
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatQkNormRopeKvDesc, OnecatQsaPreIndexDesc, OnecatStream,
    P2pLlHandle, Session,
};

use crate::StepInput;

use super::super::Qwen4MoeRank;
use super::super::linear::linear_forward_fast;
use super::super::mtp_weights::{Qwen4MtpInputProj, Qwen4MtpShared, Qwen4MtpStepScratchRef};
use super::super::shared::Qwen4ExecView;
use super::super::types::Qwen4AttnBlock;
use super::mtp_should_run_qsa_sparse;

/// Descriptor for one sequence in a prefill chunk that finishes prefill and requires
/// `(d_seq_hidden[mtp_slot], d_seq_draft0[mtp_slot])` from the standalone MTP head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::qwen4_moe) struct MtpPrefillFinishedSeq {
    pub(in crate::qwen4_moe) seq_idx: usize,
    pub(in crate::qwen4_moe) mtp_slot: usize,
    pub(in crate::qwen4_moe) src_tok: usize,
}

/// Returns `true` when the 100% bit-exact 1-layer prefill skip fast path applies.
#[inline]
pub(in crate::qwen4_moe) fn mtp_use_1layer_prefill_fast_path(num_mtp_layers: usize) -> bool {
    num_mtp_layers == 1
}

/// Collects valid output-producing sequences from a prefill chunk without panicking on
/// empty `logit_token_indices` (e.g. `skip_logits == true` intermediate prefill chunks).
pub(in crate::qwen4_moe) fn collect_mtp_prefill_finished(
    num_seqs: usize,
    mtp_produces_output: &[bool],
    mtp_seq_slots: &[i32],
    logit_token_indices: &[i32],
    max_batch: usize,
    num_tokens: usize,
) -> Vec<MtpPrefillFinishedSeq> {
    let mut finished = Vec::new();
    for s in 0..num_seqs {
        if !mtp_produces_output.get(s).copied().unwrap_or(false) {
            continue;
        }
        let slot = mtp_seq_slots.get(s).copied().unwrap_or(-1);
        let raw_tok = logit_token_indices.get(s).copied().unwrap_or(-1);
        if slot >= 0
            && (slot as usize) < max_batch
            && raw_tok >= 0
            && (raw_tok as usize) < num_tokens
        {
            finished.push(MtpPrefillFinishedSeq {
                seq_idx: s,
                mtp_slot: slot as usize,
                src_tok: raw_tok as usize,
            });
        }
    }
    finished
}

/// Returns `true` when `finished` does not already occupy rows `[0..finished.len())` of
/// `step_io.d_block_table` and therefore needs alias-free ascending row compaction.
#[inline]
pub(in crate::qwen4_moe) fn needs_block_table_compaction(
    finished: &[MtpPrefillFinishedSeq],
) -> bool {
    finished
        .iter()
        .enumerate()
        .any(|(row_idx, f)| f.seq_idx != row_idx)
}

impl Qwen4ExecView<'_> {
    /// Phase 1 of the 1-layer MTP prefill fast path (also used by `Qwen4PrefillLaneRunner`):
    /// runs input projection + pre-attention HC/norm + `k_proj` / `v_proj` + KV-only
    /// `qk_norm_rope_kv_write` (`num_q_heads == 0`) + optional QSA indexer K-cache & ring update
    /// (`compute_q == false, write_ring == true`) across all `num_tokens`.
    /// Skips 100% of `q_proj`, `q_gate_proj`, QSA scoring/top-K, attention, `o_proj`, AllReduce,
    /// `mlp_hc`, MoE MLP, and `final_hc` on non-final tokens (100% mathematically bit-exact).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_prefill_kv_only(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        mtp: &Qwen4MtpShared,
        mtp_sc: &Qwen4MtpStepScratchRef<'_>,
        token_ids_ptr: DevicePtr,
        in_hidden_ptr: DevicePtr,
        positions_ptr: DevicePtr,
        rope_positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        q_start_ptr: DevicePtr,
        state_slots_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        compute_inject: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let layer = &mtp.layers[0];
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();

        self.run_mtp_input_proj_and_pre_attn(
            sess,
            comm,
            None,
            mtp,
            mtp_sc,
            layer,
            token_ids_ptr,
            in_hidden_ptr,
            num_tokens,
            compute_inject,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        let Qwen4AttnBlock::FullOrQsa(ref attn) = layer.attn else {
            bail!("MTP layer expected FullOrQsa attention");
        };
        let attn_in = DevicePtr::from_buf(&sc.d_hidden);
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

        let li = attn.kv_layer_idx;
        let kv = &mtp.kv_arena.layers[li];
        let ks = DeviceMutPtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DeviceMutPtr::from_opt_buf(kv.v_scales.as_ref());
        let kv_slot_mapping = if let Some(dcp) = self.dcp {
            dcp.map_slots(slot_mapping_ptr, num_tokens, &mtp.kv_arena, stream)?
        } else {
            slot_mapping_ptr
        };

        ops_attn::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: rope_positions_ptr.as_typed_ptr::<i32>(),
                slot_mapping: kv_slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: ks.as_mut_ptr(),
                v_scales: vs.as_mut_ptr(),
                num_tokens,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                block_size: mtp.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                kv_codec: mtp.kv_arena.kv_codec,
                ..Default::default()
            },
            stream,
        )?;

        if let Some(ref idx) = attn.indexer
            && mtp.has_qsa_indexer
        {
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
                    compute_q: false,
                    write_ring: true,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Phase 2 of the 1-layer MTP prefill fast path: runs `q_proj` (+ `q_gate_proj`), Q-only
    /// norm+RoPE (`num_kv_heads == 0`), Q-only QSA pre-index (`state_slots == -1`), sparse/dense
    /// attention, `o_proj`, AllReduce, `mlp_hc`, MoE MLP, and `final_hc` strictly on the
    /// `n_fin <= num_seqs` output-producing final tokens!
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_prefill_final_tokens_1layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        mtp: &Qwen4MtpShared,
        mtp_sc: &Qwen4MtpStepScratchRef<'_>,
        finished: &[MtpPrefillFinishedSeq],
        attn_in_fin: DevicePtr,
        fin_pos_ptr: DevicePtr,
        fin_rope_pos_ptr: DevicePtr,
        fin_seq_lens_ptr: DevicePtr,
        fin_seq_lens_cb_ptr: DevicePtr,
        fin_tok_to_seq_ptr: DevicePtr,
        fin_q_start_ptr: DevicePtr,
        fin_neg1_slots_ptr: DevicePtr,
        fin_max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let layer = &mtp.layers[0];
        let Qwen4AttnBlock::FullOrQsa(ref attn) = layer.attn else {
            bail!("MTP layer expected FullOrQsa attention");
        };
        let n_fin = finished.len() as i32;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();

        linear_forward_fast(
            &attn.q_proj,
            sess,
            attn_in_fin,
            DeviceMutPtr::from_buf(&sc.d_qkv),
            n_fin,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if let Some(ref qg) = attn.q_gate_proj {
            linear_forward_fast(
                qg,
                sess,
                attn_in_fin,
                DeviceMutPtr::from_buf(&sc.d_z_or_gate),
                n_fin,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }

        ops_attn::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: fin_rope_pos_ptr.as_typed_ptr::<i32>(),
                num_tokens: n_fin,
                num_q_heads: sh.local_q_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                block_size: mtp.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                kv_codec: mtp.kv_arena.kv_codec,
                ..Default::default()
            },
            stream,
        )?;

        let use_sparse = mtp_should_run_qsa_sparse(
            attn.indexer.is_some(),
            mtp.has_qsa_indexer,
            fin_max_kv_len,
            sh.qsa_indexer_budget,
        );
        if use_sparse && let Some(ref idx) = attn.indexer {
            let li = attn.kv_layer_idx;
            let qk_row_bytes = ((sh.qsa_indexer_heads + 1) * sh.qsa_indexer_dim) as usize * 2;
            let fin_idx_qk_ptr = if finished.len() == 1 {
                DevicePtr::from_buf_offset(&sc.d_idx_qk_raw, finished[0].src_tok * qk_row_bytes)
            } else {
                for (i, f) in finished.iter().enumerate() {
                    ops_mem::memcpy_d2d_async(
                        ws_ptr.byte_add(i * qk_row_bytes),
                        DevicePtr::from_buf_offset(&sc.d_idx_qk_raw, f.src_tok * qk_row_bytes),
                        qk_row_bytes,
                        stream,
                    )?;
                }
                ws_ptr.as_const()
            };
            // `state_slots = [-1; n_fin]` and `write_ring = false` compute ONLY `q_idx_out`.
            ops_attn::attn_qsa_pre_index_fp16(
                &OnecatQsaPreIndexDesc {
                    qk_raw: fin_idx_qk_ptr.as_ptr(),
                    q_norm_w: idx.q_norm_w.as_ptr(),
                    k_norm_w: idx.k_norm_w.as_ptr(),
                    cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                    positions: fin_pos_ptr.as_typed_ptr::<i32>(),
                    query_start_loc: fin_q_start_ptr.as_typed_ptr::<i32>(),
                    block_table: DevicePtr::from_buf(self.d_block_table).as_typed_ptr::<i32>(),
                    state_slots: fin_neg1_slots_ptr.as_typed_ptr::<i32>(),
                    raw_k_ring: mtp.qsa_raw_k_rings[li].as_mut_ptr(),
                    k_idx_cache: mtp.k_idx_caches[li].as_mut_ptr(),
                    q_idx_out: sc.d_idx_q.as_mut_ptr(),
                    num_seqs: n_fin,
                    num_tokens: n_fin,
                    idx_heads: sh.qsa_indexer_heads,
                    idx_dim: sh.qsa_indexer_dim,
                    rotary_dim: sh.rotary_dim,
                    page_size_idx: sh.qsa_page_size_idx,
                    max_pages: max_blocks_per_seq,
                    rms_eps: sh.rms_eps,
                    compute_q: true,
                    write_ring: false,
                    ..Default::default()
                },
                stream,
            )?;
        }

        let can_hcx_after_attn = matches!(mtp.input_proj, Qwen4MtpInputProj::FlashNextHc { .. })
            && self.can_hc_1hop_tp4(p2p_ll, layer.mlp_hc.as_ref(), n_fin);
        let attn_oproj_fused_qpn8 = self.run_mtp_attn_compute_and_oproj(
            sess,
            comm,
            mtp,
            attn,
            fin_pos_ptr,
            fin_seq_lens_ptr,
            fin_seq_lens_cb_ptr,
            fin_tok_to_seq_ptr,
            fin_q_start_ptr,
            n_fin,
            n_fin,
            1,
            fin_max_kv_len,
            max_blocks_per_seq,
            use_sparse,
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
            n_fin,
            1,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }
}

impl Qwen4MoeRank {
    /// Populates standalone MTP KV + QSA indexer caches after a target prefill chunk and saves
    /// `(d_seq_hidden[slot], d_seq_draft0[slot])` for sequences that finished prefill.
    /// When `mtp.layers.len() == 1`, runs the 100% bit-exact 2-phase prefill fast path so
    /// non-final tokens skip `q_proj`, `q_gate_proj`, QSA scoring, attention, `o_proj`,
    /// AllReduce, `mlp_hc`, 256E/512E MoE MLP, and `final_hc`.
    pub(in crate::qwen4_moe) fn mtp_prefill_sync_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.is_none()
            || input.mtp_shifted_tokens.is_empty()
            || input.num_tokens <= 0
            || input.num_seqs <= 0
        {
            return Ok(());
        }
        let num_seqs = input.num_seqs;
        let num_tokens = input.num_tokens;
        let mut shifted = input.mtp_shifted_tokens.clone();
        for s in 0..(num_seqs as usize) {
            if input.mtp_produces_output.get(s).copied().unwrap_or(false)
                && let Some(&raw_idx) = input.logit_token_indices.get(s)
                && raw_idx >= 0
            {
                let last_idx = raw_idx as usize;
                if last_idx < shifted.len() && s < sampled_tokens.len() {
                    shifted[last_idx] = sampled_tokens[s];
                }
            }
        }

        let (num_mtp_layers, use_hc, hc_count, max_batch, seq_h_bytes, tok_ptr, in_h_ptr) = {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))?;
            mtp.invalidate_bt_cache();
            mtp.sync_launched_in_round = false;
            mtp.d_tokens.copy_from_host_slice(&shifted, stream)?;
            let src_h = if mtp.shared.use_hc {
                DevicePtr::from_buf(&self.scratch.d_hyper)
            } else {
                DevicePtr::from_buf(&self.scratch.d_hidden)
            };
            let seq_h_bytes = (mtp.shared.seq_hidden_dim as usize) * 2;
            let bytes = (num_tokens as usize) * seq_h_bytes;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                src_h,
                bytes,
                stream,
            )?;
            (
                mtp.shared.layers.len(),
                mtp.shared.use_hc,
                mtp.shared.hc_count as usize,
                mtp.shared.max_batch,
                seq_h_bytes,
                DevicePtr::from_buf(&mtp.d_tokens),
                DevicePtr::from_buf(&mtp.d_in_hidden),
            )
        };

        let kv_pos_ptr = DevicePtr::from_buf(&self.step_io.d_positions);
        let rope_pos_ptr = if self.has_rope_pos_delta {
            DevicePtr::from_buf(&self.d_rope_positions)
        } else {
            kv_pos_ptr
        };
        let finished = collect_mtp_prefill_finished(
            num_seqs as usize,
            &input.mtp_produces_output,
            &input.mtp_seq_slots,
            &input.logit_token_indices,
            max_batch,
            num_tokens as usize,
        );
        ensure!(
            finished.len() <= max_batch,
            "MTP prefill finished count {} exceeds max_batch {max_batch}",
            finished.len()
        );
        let row_bytes = (self.shared.hidden_size as usize) * 2;

        if mtp_use_1layer_prefill_fast_path(num_mtp_layers) {
            {
                let mtp = self.mtp_ref()?;
                let mtp_sc = mtp.step_scratch_ref();
                self.exec_view(false).run_mtp_prefill_kv_only(
                    sess,
                    comm,
                    &mtp.shared,
                    &mtp_sc,
                    tok_ptr,
                    in_h_ptr,
                    kv_pos_ptr,
                    rope_pos_ptr,
                    DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                    DevicePtr::from_buf(&self.step_io.d_query_start_loc),
                    DevicePtr::from_buf(&self.step_io.d_state_slots),
                    num_seqs,
                    num_tokens,
                    input.max_blocks_per_seq,
                    !finished.is_empty(),
                    stream,
                )?;
            }
            if finished.is_empty() {
                return Ok(());
            }
            let n_fin = finished.len();
            let mut fin_pos = Vec::with_capacity(n_fin);
            let mut fin_rope_pos =
                Vec::with_capacity(if self.has_rope_pos_delta { n_fin } else { 0 });
            let mut fin_seq_lens = Vec::with_capacity(n_fin);
            let mut fin_seq_lens_cb = Vec::with_capacity(n_fin);
            let fin_tok_to_seq: Vec<i32> = (0..n_fin as i32).collect();
            let fin_q_start: Vec<i32> = (0..=n_fin as i32).collect();
            let fin_neg1_slots = vec![-1i32; n_fin];
            let mut fin_max_kv_len = 1i32;

            {
                let mtp = self.mtp_ref()?;
                let inj_row_bytes = hc_count * 2;
                let ws_mut = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
                for (i, f) in finished.iter().enumerate() {
                    let pos = input.positions.get(f.src_tok).copied().unwrap_or(0);
                    let sl = input.seq_lens.get(f.seq_idx).copied().unwrap_or(1).max(1);
                    fin_pos.push(pos);
                    if self.has_rope_pos_delta {
                        let delta = input.rope_pos_deltas.get(f.seq_idx).copied().unwrap_or(0);
                        fin_rope_pos.push((pos + delta).max(0));
                    }
                    fin_seq_lens.push(sl);
                    fin_seq_lens_cb.push(sl / 4);
                    fin_max_kv_len = fin_max_kv_len.max(sl);

                    // Alias-free gather of pre-attention input & residual into rows [0..n_fin)
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&mtp.d_fc_emb, i * row_bytes),
                        DevicePtr::from_buf_offset(&self.scratch.d_hidden, f.src_tok * row_bytes),
                        row_bytes,
                        stream,
                    )?;
                    if use_hc {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(
                                &self.scratch.d_hc_normed,
                                i * seq_h_bytes,
                            ),
                            DevicePtr::from_buf_offset(
                                &self.scratch.d_hyper,
                                f.src_tok * seq_h_bytes,
                            ),
                            seq_h_bytes,
                            stream,
                        )?;
                        ops_mem::memcpy_d2d_async(
                            ws_mut.byte_add(i * inj_row_bytes),
                            DevicePtr::from_buf_offset(
                                &self.scratch.d_hc_inj,
                                f.src_tok * inj_row_bytes,
                            ),
                            inj_row_bytes,
                            stream,
                        )?;
                    } else {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&mtp.d_in_hidden, i * row_bytes),
                            DevicePtr::from_buf_offset(
                                &self.scratch.d_residual,
                                f.src_tok * row_bytes,
                            ),
                            row_bytes,
                            stream,
                        )?;
                    }
                }

                if use_hc {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.scratch.d_hyper),
                        DevicePtr::from_buf(&self.scratch.d_hc_normed),
                        n_fin * seq_h_bytes,
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_inj),
                        ws_mut.as_const(),
                        n_fin * inj_row_bytes,
                        stream,
                    )?;
                } else {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.scratch.d_residual),
                        DevicePtr::from_buf(&mtp.d_in_hidden),
                        n_fin * row_bytes,
                        stream,
                    )?;
                }

                if needs_block_table_compaction(&finished) {
                    let bt_row_bytes = (input.max_blocks_per_seq.max(1) as usize) * 4;
                    for (i, f) in finished.iter().enumerate() {
                        if f.seq_idx != i {
                            let bt = &self.step_io.d_block_table;
                            ops_mem::memcpy_d2d_async(
                                DeviceMutPtr::from_buf_offset(bt, i * bt_row_bytes),
                                DevicePtr::from_buf_offset(bt, f.seq_idx * bt_row_bytes),
                                bt_row_bytes,
                                stream,
                            )?;
                        }
                    }
                }

                mtp.d_positions.copy_from_host_slice(&fin_pos, stream)?;
                mtp.d_seq_lens.copy_from_host_slice(&fin_seq_lens, stream)?;
                mtp.d_seq_lens_cb
                    .copy_from_host_slice(&fin_seq_lens_cb, stream)?;
                mtp.d_tok_to_seq
                    .copy_from_host_slice(&fin_tok_to_seq, stream)?;
                mtp.d_q_start.copy_from_host_slice(&fin_q_start, stream)?;
                mtp.d_state_slots
                    .copy_from_host_slice(&fin_neg1_slots, stream)?;
            }

            if self.has_rope_pos_delta {
                self.d_rope_positions
                    .copy_from_host_slice(&fin_rope_pos, stream)?;
            }

            let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
            {
                let mtp = self.mtp_ref()?;
                let mtp_sc = mtp.step_scratch_ref();
                let fin_pos_ptr = DevicePtr::from_buf(&mtp.d_positions);
                let fin_rope_pos_ptr = if self.has_rope_pos_delta {
                    DevicePtr::from_buf(&self.d_rope_positions)
                } else {
                    fin_pos_ptr
                };
                self.exec_view(false).run_mtp_prefill_final_tokens_1layer(
                    sess,
                    comm,
                    p2p_ll,
                    &mtp.shared,
                    &mtp_sc,
                    &finished,
                    DevicePtr::from_buf(&mtp.d_fc_emb),
                    fin_pos_ptr,
                    fin_rope_pos_ptr,
                    DevicePtr::from_buf(&mtp.d_seq_lens),
                    DevicePtr::from_buf(&mtp.d_seq_lens_cb),
                    DevicePtr::from_buf(&mtp.d_tok_to_seq),
                    DevicePtr::from_buf(&mtp.d_q_start),
                    DevicePtr::from_buf(&mtp.d_state_slots),
                    fin_max_kv_len,
                    input.max_blocks_per_seq,
                    stream,
                )?;
            }

            {
                let mtp = self.mtp_ref()?;
                for (row_idx, f) in finished.iter().enumerate() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&mtp.d_seq_hidden, f.mtp_slot * seq_h_bytes),
                        DevicePtr::from_buf_offset(&mtp.d_out_multi, row_idx * seq_h_bytes),
                        seq_h_bytes,
                        stream,
                    )?;
                }
            }
            return self.commit_mtp_prefill_draft0(
                sess,
                comm,
                &finished,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                stream,
            );
        }

        // Multi-layer MTP fallback (chunked/TP-sharded QSA scoring via `forward_mtp_step_core_ex`).
        self.forward_mtp_step_core_ex(
            sess,
            comm,
            0,
            tok_ptr,
            in_h_ptr,
            kv_pos_ptr,
            rope_pos_ptr,
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            DevicePtr::from_buf(&self.step_io.d_seq_lens),
            DevicePtr::from_buf(&self.d_seq_lens_cblocks),
            DevicePtr::from_buf(&self.step_io.d_token_to_seq),
            DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            DevicePtr::from_buf(&self.step_io.d_state_slots),
            DevicePtr::null(),
            num_seqs,
            num_tokens,
            input.max_q_len,
            input.max_kv_len,
            input.max_blocks_per_seq,
            stream,
        )?;

        if !finished.is_empty() {
            {
                let mtp = self.mtp_ref()?;
                for (dst_row, f) in finished.iter().enumerate() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&mtp.d_seq_hidden, f.mtp_slot * seq_h_bytes),
                        DevicePtr::from_buf_offset(&mtp.d_out_multi, f.src_tok * seq_h_bytes),
                        seq_h_bytes,
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.lm_head.d_last_hidden,
                            dst_row * row_bytes,
                        ),
                        DevicePtr::from_buf_offset(&self.scratch.d_hidden, f.src_tok * row_bytes),
                        row_bytes,
                        stream,
                    )?;
                }
            }
            self.commit_mtp_prefill_draft0(
                sess,
                comm,
                &finished,
                DevicePtr::from_buf(&self.lm_head.d_last_hidden),
                stream,
            )?;
        }
        Ok(())
    }

    /// Computes greedy `draft_0` via the MTP LM head and scatters into `mtp.d_seq_draft0[slot]`.
    fn commit_mtp_prefill_draft0(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        finished: &[MtpPrefillFinishedSeq],
        hidden_ptr: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let out_tmp = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
        self.run_mtp_lm_head_argmax(
            sess,
            comm,
            hidden_ptr,
            finished.len() as i32,
            out_tmp,
            stream,
        )?;
        let mtp = self.mtp_ref()?;
        for (row_idx, f) in finished.iter().enumerate() {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mtp.d_seq_draft0, f.mtp_slot * 4),
                DevicePtr::from_buf_offset(&mtp.d_draft_next_tok, row_idx * 4),
                4,
                stream,
            )?;
        }
        Ok(())
    }
}
