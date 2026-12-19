// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE target layer loop orchestrator (safe Rust).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHc1HopDesc, OnecatRmsNormDesc, OnecatStream,
    P2pLlHandle, Session,
};

use crate::blocks::{LayerCancelPacer, StepCancelContext, require_comm};

use super::Qwen4MoeRank;
use super::shared::{Qwen4ExecView, qwen4_allow_hc_1hop_tp4};
use super::types::{HcWeights, Qwen4AttnBlock, TargetStepPtrs};

impl Qwen4ExecView<'_> {
    /// Runs Qwen4 layers `[layer_start..layer_end)` with explicit step pointers and caller-owned
    /// `p2p_ll` handle, leaving final single-stream hidden states in `self.scratch.d_hidden`.
    /// Returns `Ok(false)` when cooperatively aborted via `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_range_with_ptrs(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        ptrs: &TargetStepPtrs,
        layer_start: usize,
        layer_end: usize,
        do_embed: bool,
        do_final_hc: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        // Gate 1-hop TP4 HCX (`p2p_ll`) strictly to decode / speculative verify (`max_q_len <= 8`)
        // so Main Path prefill (`M <= 512`) matches both larger prefill chunks (`M > 512`) and
        // `PrefillLane` (`p2p_ll == None`) bit-for-bit at pre-SP layers (RSI-0092).
        let p2p_ll = if qwen4_allow_hc_1hop_tp4(self.path_q(max_q_len)) {
            p2p_ll
        } else {
            None
        };
        let sh = self.shared;
        let sc = self.scratch;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();
        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let q_dim_local = sh.local_q_heads * sh.head_dim;
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        // 1. Token embedding lookup
        if do_embed {
            self.run_target_embedding(comm, ptrs.token_ids, num_tokens, stream)?;
        }

        let num_layers = sh.layers.len();

        // TP4 Sequence-Parallel HyperConnection prefill (general `H % 8 == 0`, `HC = 4`):
        // after optional Layer-1 PLE finishes on full `d_hyper`, shard the remaining HC
        // steps across all 4 TP ranks (4x less HBM2 traffic & 4x smaller HC GEMMs,
        // gathered via host-free <=16 MiB NVLink P2P AllGather into `d_hidden`!).
        let sp_start_layer = sh.ple.as_ref().map_or(0, |p| p.layer_idx);
        let sp_lt = (num_tokens as usize).div_ceil(4);
        let sp_row_start = sh.rank * sp_lt;
        let sp_my_rows = (num_tokens as usize)
            .saturating_sub(sp_row_start)
            .min(sp_lt) as i32;
        let mtp_needs_hyper = sh.mtp.as_ref().is_some_and(|m| m.use_hc);
        let sp_hc_eligible = sh.use_hc
            && sh.tp_size == 4
            && comm.is_some()
            && layer_start <= sp_start_layer
            && do_final_hc
            && tp4_sp_hc_dims_eligible(
                sh.hidden_size,
                sh.hc_count,
                sh.hc_lowrank,
                sh.hyper_dim,
                mtp_needs_hyper,
                num_tokens,
                self.max_step_tokens,
                (
                    sc.d_hidden.len(),
                    sc.d_hyper.len(),
                    sc.d_hc_gate_logits.len(),
                ),
            )
            && (sp_start_layer..layer_end)
                .all(|li| sh.layers[li].attn_hc.is_some() && sh.layers[li].mlp_hc.is_some())
            && sh.final_hc.is_some();

        let sp_hc_graph_safe = self.sp_hc_graph_safe;

        let hc_peer = if sp_hc_eligible {
            comm.and_then(|c| self.ensure_hc_peer_pool(sess, c, stream))
                .filter(|p| (4 * sp_lt) <= p.max_rows() as usize)
        } else {
            None
        };

        let mut sp_hc_active = false;
        let mut hc_norm_done = false;
        let mut hc_inj_done = false;
        let mut hc_mix_done = false;
        let mut hc_mix_in_tap: Option<usize> = None;

        let df_uses_hyper_mean = sh.use_hc && sh.dflash2.as_ref().is_some_and(|df| !df.is_causal);
        for i in layer_start..layer_end {
            if pacer.before_layer(i - layer_start)? {
                if let Some(ple_scratch) = self.ple_scratch
                    && ple_scratch.pending_async_wait.replace(false)
                {
                    ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
                }
                if let Some(fe_scratch) = self.foreign_engram_scratch {
                    fe_scratch.wait_all_pending(stream)?;
                }
                return Ok(false);
            }
            // Layer-1 PLE runs BEFORE Layer 1's attn_hyper_connection.mix!
            if let (Some(ple), Some(ple_scratch)) = (sh.ple.as_deref(), self.ple_scratch)
                && i == ple.layer_idx
            {
                self.run_ple_layer(
                    sess,
                    ple,
                    ple_scratch,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    ptrs.state_slots,
                    ptrs.out_state_slots,
                    ptrs.q_start,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                hc_norm_done = false;
                hc_inj_done = false;
                hc_mix_done = false;
                hc_mix_in_tap = None;
            }
            // Additive Foreign Engram adapters (DeepSeek-V4.1 L1 post-PLE and L14 pre-attn)
            if let (Some(fe), Some(fe_scratch)) =
                (sh.foreign_engram.as_deref(), self.foreign_engram_scratch)
                && let Some((ch_pos, fe_layer)) = fe.layer_for(i)
            {
                self.run_foreign_engram_layer(
                    sess,
                    fe_scratch,
                    ch_pos,
                    fe_layer,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    ptrs.state_slots,
                    ptrs.out_state_slots,
                    ptrs.q_start,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                hc_norm_done = false;
                hc_inj_done = false;
                hc_mix_done = false;
                hc_mix_in_tap = None;
            }
            if sp_hc_eligible && i == sp_start_layer {
                sp_hc_active = true;
            }

            if df_uses_hyper_mean
                && let (Some(df), Some(taps)) = (sh.dflash2.as_deref(), self.df_aux_taps)
                && let Some(tap_idx) = df.target_layer_ids.iter().position(|&lid| lid == i)
                && let Some(tap_buf) = taps.get(tap_idx)
            {
                self.capture_dflash2_hyper_mean_tap(
                    comm,
                    tap_buf,
                    sp_hc_active,
                    sp_row_start,
                    sp_my_rows,
                    sp_lt,
                    num_tokens,
                    stream,
                )?;
            }

            let mut attn_in_ptr = DevicePtr::from_buf(&sc.d_hidden);
            if sh.use_hc {
                let tap_direct = if hc_mix_done {
                    hc_mix_in_tap.take()
                } else {
                    let ahc = sh.layers[i]
                        .attn_hc
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("HC layer {i} missing attn_hc"))?;
                    let used_1hop_mix = if !sp_hc_active
                        && num_tokens <= 512
                        && self.can_hc_1hop_tp4(p2p_ll, Some(ahc), num_tokens)
                        && let (Some(h), Some(wd), Some(wi), Some(wu)) = (
                            p2p_ll,
                            ahc.hcx1_down_packed.as_ref(),
                            ahc.hcx1_inj_packed.as_ref(),
                            ahc.hcx1_up_packed.as_ref(),
                        ) {
                        ops_hc::hc_1hop_ex(
                            &OnecatHc1HopDesc {
                                p2p_ll_handle: h.raw(),
                                qpn8_mode: 4,
                                res_in: sc.d_hyper.as_ptr(),
                                norm_w: ahc.hc_norm.as_ptr(),
                                wd_fp16: wd.as_ptr(),
                                inj_w: wi.as_ptr(),
                                wu_fp16: wu.as_ptr(),
                                blk_out: sc.d_hidden.as_mut_ptr(),
                                inj_out: sc.d_hc_inj.as_mut_ptr(),
                                num_tokens,
                                hidden_size: sh.hidden_size,
                                lora_dim: sh.hc_lowrank,
                                hc_count: sh.hc_count,
                                per_branch_norm: ahc.per_branch_norm,
                                eps: sh.rms_eps,
                                ..Default::default()
                            },
                            stream,
                        )?;
                        true
                    } else {
                        false
                    };
                    if !used_1hop_mix {
                        if sp_hc_active {
                            attn_in_ptr = self.hc_mix_sp_tp4(
                                sess,
                                require_comm(comm, "TP4 SP-HC")?,
                                hc_peer,
                                ahc,
                                num_tokens,
                                sp_row_start,
                                sp_my_rows,
                                sp_lt,
                                true,
                                hc_norm_done,
                                hc_inj_done,
                                sp_hc_graph_safe,
                                ws_ptr,
                                ws_bytes,
                                stream,
                            )?;
                        } else {
                            self.hc_mix_fast(
                                sess,
                                ahc,
                                num_tokens,
                                true,
                                hc_norm_done,
                                hc_inj_done,
                                ws_ptr,
                                ws_bytes,
                                stream,
                            )?;
                        }
                    }
                    None
                };

                // Tap causal DFlash2 aux hidden state (`block_input` mode at layers [20,24,28,32,36]):
                // When Layer i-1's 1-hop HCX already wrote directly into `d_aux_taps[tap_idx]`,
                // read `attn_in_ptr` straight from `d_aux_taps[tap_idx]` (ZERO D2D memcpy!).
                if !df_uses_hyper_mean
                    && let (Some(df), Some(taps)) = (sh.dflash2.as_deref(), self.df_aux_taps)
                    && let Some(tap_idx) = df.target_layer_ids.iter().position(|&lid| lid == i)
                    && let Some(tap_buf) = taps.get(tap_idx)
                {
                    if tap_direct == Some(tap_idx) {
                        attn_in_ptr = DevicePtr::from_buf(tap_buf);
                    } else {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf(tap_buf),
                            attn_in_ptr,
                            (num_tokens as usize) * (sh.hidden_size as usize) * 2,
                            stream,
                        )?;
                    }
                }
            }

            let can_hcx_after_attn = sh.use_hc
                && !sp_hc_active
                && self.can_hc_1hop_tp4(p2p_ll, sh.layers[i].mlp_hc.as_ref(), num_tokens);
            // Every SP-HC target pass runs an EVEN number of `reduce_combine_norm` steps
            // (`2 * (layer_end - sp_start_layer)`), so RS bank parity is invariant across
            // CUDA Graph replays and direct-to-RS IPC writes (`skip_stage = true`) are safe!
            let sp_rs_direct_ok = !sp_hc_graph_safe || (num_tokens % 4 == 0);
            let attn_direct_rs =
                sp_hc_active && !can_hcx_after_attn && sp_rs_direct_ok && hc_peer.is_some();
            let attn_out_dst = if attn_direct_rs && let Some(peer) = hc_peer {
                peer.rs_slot_ptr()?
            } else {
                DeviceMutPtr::from_buf(&sc.d_hidden)
            };

            let attn_oproj_fused_qpn8 = match &sh.layers[i].attn {
                Qwen4AttnBlock::Gdn(gdn) => self.run_gdn_block(
                    sess,
                    gdn,
                    attn_in_ptr,
                    attn_out_dst,
                    ptrs,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    can_hcx_after_attn,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?,
                Qwen4AttnBlock::FullOrQsa(attn) => self.run_qsa_or_full_attn_block(
                    sess,
                    comm,
                    attn,
                    attn_in_ptr,
                    attn_out_dst,
                    ptrs,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_kv_len,
                    max_blocks_per_seq,
                    softmax_scale,
                    q_dim_local,
                    can_hcx_after_attn,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?,
            };

            let mut mlp_in_ptr = DevicePtr::from_buf(&sc.d_hidden);
            if sh.use_hc {
                let mhc = sh.layers[i]
                    .mlp_hc
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("HC layer {i} missing mlp_hc"))?;
                let hcx_done = if sp_hc_active {
                    false
                } else if let Some(pw) = attn_oproj_fused_qpn8 {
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
                if !hcx_done {
                    if sp_hc_active {
                        let c = require_comm(comm, "TP4 SP-HC")?;
                        let (mlp_norm_done, mlp_inj_done) = self.all_reduce_and_hc_combine_sp_tp4(
                            c,
                            hc_peer,
                            DevicePtr::from_buf(&sc.d_hidden),
                            attn_direct_rs,
                            Some(mhc),
                            num_tokens,
                            sp_row_start,
                            sp_my_rows,
                            sp_lt,
                            stream,
                        )?;
                        mlp_in_ptr = self.hc_mix_sp_tp4(
                            sess,
                            c,
                            hc_peer,
                            mhc,
                            num_tokens,
                            sp_row_start,
                            sp_my_rows,
                            sp_lt,
                            true,
                            mlp_norm_done,
                            mlp_inj_done,
                            sp_hc_graph_safe,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                    } else {
                        let (mlp_norm_done, mlp_inj_done) = self.all_reduce_and_hc_combine_from(
                            comm,
                            DevicePtr::from_buf(&sc.d_hidden),
                            Some(mhc),
                            num_tokens,
                            stream,
                        )?;
                        self.hc_mix_fast(
                            sess,
                            mhc,
                            num_tokens,
                            true,
                            mlp_norm_done,
                            mlp_inj_done,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                    }
                }
            } else {
                self.all_reduce_add_rms_norm(
                    comm,
                    sh.layers[i].post_attention_layernorm,
                    num_tokens,
                    stream,
                )?;
            }

            let next_is_df_hyper_tap = df_uses_hyper_mean
                && i + 1 < layer_end
                && sh
                    .dflash2
                    .as_ref()
                    .is_some_and(|df| df.target_layer_ids.contains(&(i + 1)));
            let next_after_mlp_hc: Option<&HcWeights> = if sh.use_hc {
                let next_is_ple = sh.ple.as_ref().is_some_and(|p| i + 1 == p.layer_idx);
                if next_is_ple || next_is_df_hyper_tap {
                    None
                } else if i + 1 < num_layers {
                    sh.layers[i + 1].attn_hc.as_ref()
                } else {
                    sh.final_hc.as_ref()
                }
            } else {
                None
            };

            let next_tap_idx: Option<usize> = if !df_uses_hyper_mean && i + 1 < layer_end {
                sh.dflash2
                    .as_ref()
                    .and_then(|df| df.target_layer_ids.iter().position(|&lid| lid == i + 1))
            } else {
                None
            };
            let next_blk_dst = if let (Some(tap_idx), Some(taps)) = (next_tap_idx, self.df_aux_taps)
                && let Some(tap_buf) = taps.get(tap_idx)
            {
                DeviceMutPtr::from_buf(tap_buf)
            } else {
                DeviceMutPtr::from_buf(&sc.d_hidden)
            };

            let post = self.run_mlp_and_post_combine(
                sess,
                comm,
                p2p_ll,
                hc_peer,
                i,
                num_layers,
                &sh.layers[i].mlp,
                mlp_in_ptr,
                next_after_mlp_hc,
                next_tap_idx,
                next_blk_dst,
                sp_hc_active,
                sp_hc_graph_safe,
                sp_row_start,
                sp_my_rows,
                sp_lt,
                num_tokens,
                max_q_len,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            hc_mix_done = post.hc_mix_done;
            hc_norm_done = post.hc_norm_done;
            hc_inj_done = post.hc_inj_done;
            hc_mix_in_tap = post.hc_mix_in_tap;
            pacer.after_layer(i - layer_start, stream)?;
        }
        if pacer.check_before_head(layer_end.saturating_sub(layer_start)) {
            if let Some(ple_scratch) = self.ple_scratch
                && ple_scratch.pending_async_wait.replace(false)
            {
                ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
            }
            return Ok(false);
        }

        // Final hyper_connection_mixer: [T, HC*H] -> [T, H] in d_hidden!
        if do_final_hc && sh.use_hc && !hc_mix_done {
            let fhc = sh
                .final_hc
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("HC model missing hyper_connection_mixer"))?;
            if sp_hc_active {
                let _ = self.hc_mix_sp_tp4(
                    sess,
                    require_comm(comm, "TP4 SP-HC")?,
                    hc_peer,
                    fhc,
                    num_tokens,
                    sp_row_start,
                    sp_my_rows,
                    sp_lt,
                    false,
                    hc_norm_done,
                    hc_inj_done,
                    true,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            } else {
                self.hc_mix_fast(
                    sess,
                    fhc,
                    num_tokens,
                    false,
                    hc_norm_done,
                    hc_inj_done,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
        }

        // Standalone HC-MTP reads full `[num_tokens, hyper_dim]` from `sc.d_hyper` after target
        // layers finish (prefill KV sync, prefill lane, and speculative verify). One in-place
        // AllGather restores bit-identical `d_hyper` on every TP rank while keeping all interior
        // HC steps 4x sequence-parallel.
        if sp_hc_active && mtp_needs_hyper {
            let hyper_row_bytes = (sh.hyper_dim as usize) * 2;
            ops_comm::all_gather(
                require_comm(comm, "TP4 SP-HC MTP d_hyper gather")?,
                DevicePtr::from_buf_offset(&sc.d_hyper, sp_row_start * hyper_row_bytes),
                DeviceMutPtr::from_buf(&sc.d_hyper),
                sp_lt * (sh.hyper_dim as usize),
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }

        Ok(true)
    }

    fn run_target_embedding(
        &self,
        comm: Option<&Comm>,
        token_ids_ptr: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.use_hc {
            sh.vocab_embed.lookup_with_scratch(
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    num_tokens,
                    stream,
                )?;
            }
            // Expand [T, H] -> [T, hc_count * H] (general `embed.repeat(1, hc_count)`)
            self.expand_single_to_hyper(
                DevicePtr::from_buf(&sc.d_hidden),
                DeviceMutPtr::from_buf(&sc.d_hyper),
                DeviceMutPtr::from_buf(&sc.d_hc_normed),
                num_tokens,
                sh.hc_count,
                stream,
            )?;
        } else {
            sh.vocab_embed.lookup_with_scratch(
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_residual),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_residual),
                    num_tokens,
                    stream,
                )?;
            }
            ops_hc::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: sc.d_residual.as_ptr(),
                    weight: sh.layers[0].input_layernorm.as_ptr(),
                    output: sc.d_hidden.as_mut_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    /// Runs all 40 Qwen4 layers, leaving final single-stream hidden states in `self.scratch.d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        use_ver_slab: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_target_layers_range(
            sess,
            comm,
            0,
            self.shared.layers.len(),
            true,
            true,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            out_state_slots,
            use_ver_slab,
            stream,
        )
    }

    /// Runs Qwen4 layers `[layer_start..layer_end)` with optional embedding lookup and final HC mixer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_range(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_start: usize,
        layer_end: usize,
        do_embed: bool,
        do_final_hc: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        use_ver_slab: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let ptrs = self.resolve_target_step_ptrs(use_ver_slab, out_state_slots)?;
        let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
        // When DFlash2/MTP graphs exist (or inside verify), keep `hc_peer` 100% GPU-self-clocked
        // (`skip_stage = false`, `write_to_d_hidden = true`) so host bank parity is never captured.
        let sp_hc_graph_safe = use_ver_slab || self.dflash2.is_some() || self.mtp.is_some();
        let mut view = self.exec_view(sp_hc_graph_safe);
        view.spec_verify_class = use_ver_slab;
        let _ = view.forward_target_layers_range_with_ptrs(
            sess,
            comm,
            p2p_ll,
            &ptrs,
            layer_start,
            layer_end,
            do_embed,
            do_final_hc,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            None,
            stream,
        )?;
        Ok(())
    }

    pub(super) fn resolve_target_step_ptrs(
        &self,
        use_ver_slab: bool,
        out_state_slots: DevicePtr,
    ) -> Result<TargetStepPtrs> {
        if use_ver_slab {
            let df = self.dflash2_ref()?;
            Ok(TargetStepPtrs {
                token_ids: df.ver_slot_ptr(0),
                positions: df.ver_slot_ptr(1),
                rope_positions: if self.has_rope_pos_delta {
                    df.ver_slot_ptr(12)
                } else {
                    df.ver_slot_ptr(1)
                },
                slot_mapping: df.ver_slot_ptr(2),
                seq_lens: df.ver_slot_ptr(3),
                seq_lens_cb: df.ver_slot_ptr(4),
                tok_to_seq: df.ver_slot_ptr(5),
                q_start: df.ver_slot_ptr(6),
                state_slots: df.ver_slot_ptr(7),
                gdn_state_slots: df.ver_slot_ptr(8),
                gdn_replay_lens: df.ver_slot_ptr(9),
                gdn_rmap: df.ver_slot_ptr(10),
                out_state_slots: if out_state_slots.is_null() {
                    DevicePtr::null()
                } else {
                    df.ver_slot_ptr(11)
                },
            })
        } else {
            let (rlen_p, rmap_p) = if let Some(ref df) = self.dflash2 {
                (df.ver_slot_ptr(9), df.ver_slot_ptr(10))
            } else if let Some(ref mtp) = self.mtp {
                (
                    DevicePtr::from_buf(&mtp.d_gdn_replay_lens),
                    DevicePtr::from_buf(&mtp.d_gdn_rmap),
                )
            } else {
                (DevicePtr::null(), DevicePtr::null())
            };
            Ok(TargetStepPtrs {
                token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
                positions: DevicePtr::from_buf(&self.step_io.d_positions),
                rope_positions: if self.has_rope_pos_delta {
                    DevicePtr::from_buf(&self.d_rope_positions)
                } else {
                    DevicePtr::from_buf(&self.step_io.d_positions)
                },
                slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                seq_lens_cb: DevicePtr::from_buf(&self.d_seq_lens_cblocks),
                tok_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                q_start: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
                gdn_state_slots: DevicePtr::from_buf(&self.d_gdn_state_slots),
                gdn_replay_lens: rlen_p,
                gdn_rmap: rmap_p,
                out_state_slots,
            })
        }
    }
}

/// Minimum row count owned by any rank in TP=4 SP-HC sharding (owned by rank 3).
/// Used for collective eligibility checks so all 4 ranks always enter or skip SP-HC together.
#[inline]
pub(super) fn tp4_sp_hc_min_rows(num_tokens: usize) -> usize {
    let sp_lt = num_tokens.div_ceil(4);
    num_tokens.saturating_sub(3 * sp_lt)
}

/// Rank-invariant TP=4 SP-HC geometry and scratch-buffer bounds check (shared by Qwen4-35B
/// `H=2048, LORA=256`, Flash-Next 48L `H=2560, LORA=320`, and standalone HC-MTP models).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tp4_sp_hc_dims_eligible(
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    max_step_tokens: usize,
    (d_hidden_bytes, d_hyper_bytes, d_hc_gate_logits_bytes): (usize, usize, usize),
) -> bool {
    if hidden_size <= 0
        || (hidden_size % 8) != 0
        || hc_count != 4
        || hc_lowrank <= 0
        || hc_count.checked_mul(hidden_size) != Some(hyper_dim)
        || num_tokens < 128
    {
        return false;
    }
    let nt = num_tokens as usize;
    let sp_lt = nt.div_ceil(4);
    let h_bytes = (hidden_size as usize) * 2;
    let hyper_bytes = (hyper_dim as usize) * 2;
    4 * sp_lt <= max_step_tokens
        && sp_lt * h_bytes <= 16 * 1024 * 1024
        && 4 * sp_lt * h_bytes <= d_hidden_bytes
        && sp_lt * hyper_bytes <= d_hc_gate_logits_bytes
        && (!mtp_needs_hyper || 4 * sp_lt * hyper_bytes <= d_hyper_bytes)
        && tp4_sp_hc_min_rows(nt) >= 32
}

#[cfg(test)]
#[path = "layers_tests.rs"]
mod tests;
