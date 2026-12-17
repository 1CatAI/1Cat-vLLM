// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 CUDA Graph capture setup for Draft & Split-Verify buckets (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatLmHeadQpnDesc, OnecatStream, Session,
};

use crate::spec_graph_key;

use super::Qwen4MoeRank;

impl Qwen4MoeRank {
    /// Runs single-pass lossless INT4/INT8-QPN certify (`<= 64` rows) or exact single-pass FP16
    /// cuBLAS + 1-hop `p2p_ll_top1x` (`65..=512` rows) greedy argmax inside captured CUDA Graphs
    /// with zero 2x64 LM-head double-read and zero inter-graph host gap.
    #[inline]
    pub(super) fn run_verify_greedy_lm_head_chunked(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_rows: i32,
        out_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 {
            return Ok(());
        }
        let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
        let ws_bytes = self.scratch.d_workspace.len();
        self.lm_head.run_qpn8_certify_argmax(
            sess,
            comm,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_rows,
            out_ids,
            false,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }

    /// Runs exact-FP16-certified QPN4 (global top-128/rank = 512 globally) or QPN8 Top-32 LM head
    /// + single fused INT32 TP AllGather of `(vals, ids)` inside captured split-verify graphs.
    pub(super) fn run_verify_topk_lm_head(
        &self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        const VERIFY_TOPK: i32 = 32;
        if num_rows <= 0 {
            return Ok(());
        }
        let df = self.dflash2_ref()?;
        let fp16_ptr = self
            .lm_head
            .weight
            .as_fp16_ptr()
            .ok_or_else(|| anyhow::anyhow!("verify topk requires fp16 lm_head"))?;
        let send_count = (num_rows as usize) * (VERIFY_TOPK as usize);
        let vals_bytes = send_count * 4;
        let out_vals = DeviceMutPtr::from_buf(&df.d_verify_topk_pair).as_typed_mut_ptr::<f32>();
        let out_ids = DeviceMutPtr::from_buf_offset(&df.d_verify_topk_pair, vals_bytes)
            .as_typed_mut_ptr::<i32>();
        if let Some(pw4) = self.lm_head.qpn4_draft()
            && matches!(self.lm_head.hidden_size, 2048 | 2560)
            && self.lm_head.vocab_local >= 10_240
        {
            ops_lm_head::lm_head_int4_qpn4_topk_sm70(
                &OnecatLmHeadQpnDesc {
                    input: self.scratch.d_hidden.as_ptr(),
                    codes: pw4.codes.as_ptr(),
                    scales_f16: pw4.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals,
                    out_ids,
                    m: num_rows,
                    n: self.lm_head.vocab_local,
                    k: self.lm_head.hidden_size,
                    vocab_offset: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                VERIFY_TOPK,
                stream,
            )?;
        } else {
            let pw8 = self
                .lm_head
                .qpn8_target()
                .ok_or_else(|| anyhow::anyhow!("verify topk requires qpn8_target"))?;
            ops_lm_head::lm_head_int8_qpn8_topk_sm70(
                &OnecatLmHeadQpnDesc {
                    input: self.scratch.d_hidden.as_ptr(),
                    codes: pw8.codes.as_ptr(),
                    scales_f16: pw8.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals,
                    out_ids,
                    m: num_rows,
                    n: self.lm_head.vocab_local,
                    k: self.lm_head.hidden_size,
                    vocab_offset: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                VERIFY_TOPK,
                stream,
            )?;
        }
        if self.lm_head.is_sharded() && self.lm_head.tp_size > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 verify topk requires Comm"))?;
            ops_comm::all_gather(
                c,
                DevicePtr::from_buf(&df.d_verify_topk_pair),
                DeviceMutPtr::from_buf(&df.d_verify_topk_gather_pair),
                2 * send_count,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_mtp_draft_capture_impl(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.prepare_mtp_draft_capture_dmtp(bucket_size, stream);
        }
        let active_k = self.active_capture_k();
        let Some(ref mut df) = self.dflash2 else {
            bail!("DFlash2 not enabled");
        };
        let k1 = active_k.clamp(1, df.shared.steps) + 1;
        let total = bucket_size * k1;
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size;
        let stride = self.step_io.max_blocks_per_seq_cap;
        let s = df.meta_slot_elems;
        let mask_id = df.shared.mask_token_id;
        for i in 0..bucket_size {
            df.h_df_meta_slab[3 * s + i] = k1 as i32;
            df.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            self.step_io.h_pad_block_table[i * stride] = dummy_kv;
            for j in 0..k1 {
                df.h_df_meta_slab[i * k1 + j] = if j == 0 { 0 } else { mask_id };
                df.h_df_meta_slab[s + i * k1 + j] = j as i32;
                df.h_df_meta_slab[2 * s + i * k1 + j] = dummy_slot + (j as i32).min(block_size - 1);
            }
        }
        df.h_df_meta_slab[4 * s + bucket_size] = total as i32;
        if let Some(r) = &mut df.ring {
            r.draft(
                None,
                stride,
                k1,
                &mut df.h_df_meta_slab[2 * s..2 * s + total],
                stream,
            )?;
        }
        df.d_df_meta_slab
            .copy_from_host_slice(&df.h_df_meta_slab[..5 * s], stream)?;
        self.step_io.d_block_table.copy_from_host_slice(
            &self.step_io.h_pad_block_table[..bucket_size * stride],
            stream,
        )?;
        df.invalidate_bt_cache();
        Ok(())
    }

    pub(super) fn forward_mtp_draft_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.forward_mtp_draft_prepared_dmtp(sess, comm, bucket_size, stream);
        }
        let active_k = self.active_capture_k();
        self.forward_dflash2_draft_inner(
            sess,
            comm,
            bucket_size,
            active_k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    pub(super) fn prepare_mtp_verify_capture_impl(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.prepare_mtp_verify_capture_dmtp(bucket_size, stream);
        }
        let active_k = self.active_capture_k();
        let Some(ref mut df) = self.dflash2 else {
            bail!("DFlash2 not enabled");
        };
        let k1 = active_k.clamp(1, df.shared.steps) + 1;
        let total = bucket_size * k1;
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let phys_dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let stride = self.step_io.max_blocks_per_seq_cap;
        let s = df.meta_slot_elems;
        for i in 0..bucket_size {
            df.h_ver_meta_slab[3 * s + i] = k1 as i32;
            df.h_ver_meta_slab[4 * s + i] = (k1 as i32) / 4;
            df.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;
            df.h_ver_meta_slab[7 * s + i] = dummy_gdn;
            df.h_ver_meta_slab[8 * s + i] = phys_dummy_gdn;
            df.h_ver_meta_slab[9 * s + i] = 0;
            df.h_ver_meta_slab[10 * s + i] = -1;
            df.h_ver_block_table[i * stride] = dummy_kv;
            for j in 0..k1 {
                df.h_ver_meta_slab[i * k1 + j] = 0;
                df.h_ver_meta_slab[s + i * k1 + j] = j as i32;
                df.h_ver_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size - 1);
                df.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
                df.h_ver_meta_slab[11 * s + i * k1 + j] = dummy_gdn;
            }
        }
        df.h_ver_meta_slab[6 * s + bucket_size] = total as i32;
        if let Some(ref ple_scratch) = self.ple_scratch {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&ple_scratch.d_emb),
                0,
                total * (self.shared.hidden_size as usize) * 2,
                stream,
            )?;
            ple_scratch.pending_async_wait.set(false);
        }
        df.h_ver_meta_slab[13 * s..13 * s + total].fill(-1);
        df.d_ver_meta_slab
            .copy_from_host_slice(&df.h_ver_meta_slab[..df.verify_slots(false) * s], stream)?;
        self.step_io
            .d_block_table
            .copy_from_host_slice(&df.h_ver_block_table[..bucket_size * stride], stream)?;
        df.invalidate_bt_cache();
        Ok(())
    }

    pub(super) fn forward_mtp_verify_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.forward_mtp_verify_prepared_dmtp(sess, comm, bucket_size, stream);
        }
        let can_split_verify = self.shared.use_hc
            && self.shared.ple.as_ref().is_some_and(|p| p.layer_idx == 1)
            && self.shared.layers.len() > 1;
        let has_short_mode = self.shared.qsa_indexer_budget > 0
            && self.shared.graph_max_kv_len > self.shared.qsa_indexer_budget;
        let active_k = self.active_capture_k();
        let (k_eff, k1, sub_key, out_slots_ptr, need_split_capture, need_short_capture) = {
            let df = self.dflash2_ref()?;
            let k_eff = active_k.clamp(1, df.shared.steps);
            let sub_key = spec_graph_key(0, bucket_size, k_eff, df.shared.steps) as usize;
            let in_batch_cap = bucket_size > 0 && bucket_size <= df.shared.max_batch;
            let need_split = can_split_verify
                && in_batch_cap
                && df.verify_l0_graphs.should_capture_on_warmup(sub_key);
            let need_short = !can_split_verify
                && has_short_mode
                && in_batch_cap
                && df.short_verify_graphs.should_capture_on_warmup(sub_key);
            (
                k_eff,
                k_eff + 1,
                sub_key,
                df.ver_slot_ptr(11),
                need_split,
                need_short,
            )
        };
        let num_seqs = bucket_size as i32;
        let num_tokens = (bucket_size * k1) as i32;
        let max_bt = self.step_io.max_blocks_per_seq_cap as i32;
        // Target Verify graphs end right after final RMSNorm (leaving exact post-norm hidden
        // states in `self.scratch.d_hidden`), so greedy QPN8-certify and non-greedy FP16 LM head share
        // the exact same captured MoE/GDN/QSA graphs without double LM-head execution!
        self.forward_target_layers(
            sess,
            comm,
            num_seqs,
            num_tokens,
            k1 as i32,
            self.shared.graph_max_kv_len,
            max_bt,
            out_slots_ptr,
            true,
            stream,
        )?;

        // During the startup warmup call (before engine.rs enters begin_capture for the
        // monolithic MTP_VERIFY_GRAPH), pre-capture our split Zero-Bubble Verify graphs:
        //   - `verify_l0_graphs`: scatter draft tokens + embed + Layer 0
        //   - `short/long_verify_l1_39_graphs`: PLE + L1..39 + captured greedy QPN8-certify LM head
        //   - `short/long_verify_l1_39_logit_graphs`: PLE + L1..39 + captured FP16 logits LM head (T>0)
        // Capturing LM head directly inside verify_l1_39_graphs eliminates the inter-graph host gap!
        let capture_greedy_lm = self.lm_head.can_capture_argmax(comm);
        let capture_topk_lm = self.lm_head.can_capture_qpn8_topk(comm) && num_tokens <= 64;
        if need_split_capture {
            let num_layers = self.shared.layers.len();
            let verify_out_ptr = DeviceMutPtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids);
            let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
            let ws_bytes = self.scratch.d_workspace.len();
            // Warm up all LM head paths once before entering CUDA Graph capture.
            if capture_greedy_lm {
                self.run_verify_greedy_lm_head_chunked(
                    sess,
                    comm,
                    num_tokens,
                    verify_out_ptr,
                    stream,
                )?;
            }
            if capture_topk_lm {
                self.run_verify_topk_lm_head(comm, num_tokens, stream)?;
            }
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                num_tokens,
                ws_ptr,
                ws_bytes,
                8,
                0,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            // 1. Layer-0 graph (scatter draft tokens + embed + Layer 0, independent of PLE embeddings)
            let (draft_ids_ptr, ver_tok_ptr, k_steps) = {
                let df = self.dflash2_ref()?;
                (
                    DevicePtr::from_buf(&df.d_draft_out_ids),
                    df.ver_slot_ptr_mut(0),
                    k_eff as i32,
                )
            };
            self.dflash2_ref()?.verify_l0_graphs.begin_capture(stream)?;
            ops_spec::spec_scatter_draft_tokens(
                draft_ids_ptr,
                ver_tok_ptr,
                bucket_size as i32,
                k_steps,
                stream,
            )?;
            self.forward_target_layers_range(
                sess,
                comm,
                0,
                1,
                true,
                false,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.graph_max_kv_len,
                max_bt,
                out_slots_ptr,
                true,
                stream,
            )?;
            self.dflash2_ref()?
                .verify_l0_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.dflash2_mut()?
                .verify_l0_graphs
                .record_captured_bucket(sub_key);

            // 2. Short-context Layer 1..39 graphs (dense QSA only): greedy + T>0 logits
            if has_short_mode {
                self.dflash2_ref()?
                    .short_verify_l1_39_graphs
                    .begin_capture(stream)?;
                self.forward_target_layers_range(
                    sess,
                    comm,
                    1,
                    num_layers,
                    false,
                    true,
                    num_seqs,
                    num_tokens,
                    k1 as i32,
                    self.shared.qsa_indexer_budget,
                    max_bt,
                    out_slots_ptr,
                    true,
                    stream,
                )?;
                if capture_greedy_lm {
                    self.run_verify_greedy_lm_head_chunked(
                        sess,
                        comm,
                        num_tokens,
                        verify_out_ptr,
                        stream,
                    )?;
                }
                self.dflash2_ref()?
                    .short_verify_l1_39_graphs
                    .end_capture_bucket(sub_key, stream)?;
                self.dflash2_mut()?
                    .short_verify_l1_39_graphs
                    .record_captured_bucket(sub_key);

                self.dflash2_ref()?
                    .short_verify_l1_39_logit_graphs
                    .begin_capture(stream)?;
                self.forward_target_layers_range(
                    sess,
                    comm,
                    1,
                    num_layers,
                    false,
                    true,
                    num_seqs,
                    num_tokens,
                    k1 as i32,
                    self.shared.qsa_indexer_budget,
                    max_bt,
                    out_slots_ptr,
                    true,
                    stream,
                )?;
                self.lm_head.project_logits_only(
                    sess,
                    DevicePtr::from_buf(&self.scratch.d_hidden),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    8,
                    0,
                    stream,
                )?;
                self.dflash2_ref()?
                    .short_verify_l1_39_logit_graphs
                    .end_capture_bucket(sub_key, stream)?;
                self.dflash2_mut()?
                    .short_verify_l1_39_logit_graphs
                    .record_captured_bucket(sub_key);

                if capture_topk_lm {
                    self.dflash2_ref()?
                        .short_verify_l1_39_topk_graphs
                        .begin_capture(stream)?;
                    self.forward_target_layers_range(
                        sess,
                        comm,
                        1,
                        num_layers,
                        false,
                        true,
                        num_seqs,
                        num_tokens,
                        k1 as i32,
                        self.shared.qsa_indexer_budget,
                        max_bt,
                        out_slots_ptr,
                        true,
                        stream,
                    )?;
                    self.run_verify_topk_lm_head(comm, num_tokens, stream)?;
                    self.dflash2_ref()?
                        .short_verify_l1_39_topk_graphs
                        .end_capture_bucket(sub_key, stream)?;
                    self.dflash2_mut()?
                        .short_verify_l1_39_topk_graphs
                        .record_captured_bucket(sub_key);
                }
            }

            // 3. Long-context Layer 1..39 graphs (sparse QSA enabled): greedy + T>0 logits
            self.dflash2_ref()?
                .long_verify_l1_39_graphs
                .begin_capture(stream)?;
            self.forward_target_layers_range(
                sess,
                comm,
                1,
                num_layers,
                false,
                true,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.graph_max_kv_len,
                max_bt,
                out_slots_ptr,
                true,
                stream,
            )?;
            if capture_greedy_lm {
                self.run_verify_greedy_lm_head_chunked(
                    sess,
                    comm,
                    num_tokens,
                    verify_out_ptr,
                    stream,
                )?;
            }
            self.dflash2_ref()?
                .long_verify_l1_39_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.dflash2_mut()?
                .long_verify_l1_39_graphs
                .record_captured_bucket(sub_key);

            self.dflash2_ref()?
                .long_verify_l1_39_logit_graphs
                .begin_capture(stream)?;
            self.forward_target_layers_range(
                sess,
                comm,
                1,
                num_layers,
                false,
                true,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.graph_max_kv_len,
                max_bt,
                out_slots_ptr,
                true,
                stream,
            )?;
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                num_tokens,
                ws_ptr,
                ws_bytes,
                8,
                0,
                stream,
            )?;
            self.dflash2_ref()?
                .long_verify_l1_39_logit_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.dflash2_mut()?
                .long_verify_l1_39_logit_graphs
                .record_captured_bucket(sub_key);

            if capture_topk_lm {
                self.dflash2_ref()?
                    .long_verify_l1_39_topk_graphs
                    .begin_capture(stream)?;
                self.forward_target_layers_range(
                    sess,
                    comm,
                    1,
                    num_layers,
                    false,
                    true,
                    num_seqs,
                    num_tokens,
                    k1 as i32,
                    self.shared.graph_max_kv_len,
                    max_bt,
                    out_slots_ptr,
                    true,
                    stream,
                )?;
                self.run_verify_topk_lm_head(comm, num_tokens, stream)?;
                self.dflash2_ref()?
                    .long_verify_l1_39_topk_graphs
                    .end_capture_bucket(sub_key, stream)?;
                self.dflash2_mut()?
                    .long_verify_l1_39_topk_graphs
                    .record_captured_bucket(sub_key);
            }
        } else if need_short_capture {
            let verify_out_ptr = DeviceMutPtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids);
            if capture_greedy_lm {
                self.run_verify_greedy_lm_head_chunked(
                    sess,
                    comm,
                    num_tokens,
                    verify_out_ptr,
                    stream,
                )?;
            }
            ops_mem::stream_sync(stream)?;
            self.dflash2_ref()?
                .short_verify_graphs
                .begin_capture(stream)?;
            self.forward_target_layers(
                sess,
                comm,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.qsa_indexer_budget,
                max_bt,
                out_slots_ptr,
                true,
                stream,
            )?;
            if capture_greedy_lm {
                self.run_verify_greedy_lm_head_chunked(
                    sess,
                    comm,
                    num_tokens,
                    verify_out_ptr,
                    stream,
                )?;
            }
            self.dflash2_ref()?
                .short_verify_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.dflash2_mut()?
                .short_verify_graphs
                .record_captured_bucket(sub_key);
        }
        Ok(())
    }
}
