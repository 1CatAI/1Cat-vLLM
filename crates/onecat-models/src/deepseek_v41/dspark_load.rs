// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 DSpark5 sidecar weight loader, QPN/QPN8 prepack, & buffer alloc.

use std::path::Path;
use std::sync::{Arc, Barrier, Mutex};

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, OnecatMoeMxfp4PrepackDesc, OnecatQuantLayout,
    OnecatSpecMarkovDesc, OnecatStream, PinnedBuf, Session,
};
use onecat_plan::{AccelDecision, SpecAccelPolicy};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use crate::blocks::{BucketedGraphRunner, GraphBucketPolicy};
use crate::{LinearWeight, StepInput};

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_CTX_GRAPH_KEY_BASE, DSPARK_CTX_TOKEN_BUCKETS,
    DSPARK_MAX_DRAFT_BATCH, DSPARK_META_I32_LEN, DSPARK_META_MAX_DT, DSPARK_META_OFF_ANCHORS,
    DSPARK_META_OFF_MARKOV_PREV, DSPARK_META_OFF_POSITIONS, DSPARK_META_OFF_SLOTS,
    DSPARK_META_OFF_TOKENS, DSPARK_NOISE_TOKEN_ID, DSPARK_NUM_EXPERTS, DSPARK_NUM_LAYERS,
    DSPARK_RING_LEN, DSPARK_TOP_K, DSPARK_VERIFY_K, DSV41_SLIDING_WINDOW, DraftD2hRing,
    DraftD2hSlot, DsparkDrafter, DsparkLayer, MhcWeights, MoeWeights, prepack_fp8_qpn8_in_place,
};

impl DeepseekV41Rank {
    /// Configures target aux feature capture for an eager prefill chunk (last <=128 tokens/seq).
    /// Returns `(ctx_slots, ctx_positions)` to pass to `dspark_commit_context_kv` right after forward.
    pub fn dspark_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let Some(dspark) = &mut self.dspark else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut src_indices = Vec::new();
        let mut ctx_slots = Vec::new();
        let mut ctx_positions = Vec::new();
        let per_seq_cap = (DSPARK_AUX_MAX_TOKS / (input.num_seqs.max(1) as usize))
            .min(DSV41_SLIDING_WINDOW as usize)
            .max(1);
        for s in 0..(input.num_seqs as usize) {
            let first = input.query_start_loc[s] as usize;
            let end = input.query_start_loc[s + 1] as usize;
            if end <= first {
                continue;
            }
            let slot = input
                .state_slots
                .get(s)
                .copied()
                .unwrap_or(self.dummy_state_slot);
            let keep_start = end.saturating_sub(per_seq_cap).max(first);
            for (tok, &pos) in input
                .positions
                .iter()
                .enumerate()
                .take(end)
                .skip(keep_start)
            {
                if src_indices.len() >= DSPARK_AUX_MAX_TOKS {
                    break;
                }
                src_indices.push(tok as i32);
                ctx_slots.push(slot);
                ctx_positions.push(pos);
            }
        }
        let count = src_indices.len();
        if count > 0 {
            dspark.h_aux_src_idx[..count].copy_from_slice(&src_indices);
            dspark
                .d_aux_src_idx
                .copy_from_host_slice(&dspark.h_aux_src_idx[..count], stream)?;
        }
        dspark.aux_capture_count = count as i32;
        dspark.aux_capture_direct = false;
        Ok((ctx_slots, ctx_positions))
    }

    /// Disables target aux capture for standard non-speculative steps.
    pub fn dspark_clear_aux_capture(&mut self) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Enables direct aux capture of `[0..num_tokens]` for eager verify steps on Stage 3.
    pub fn dspark_set_direct_aux_capture(&mut self, num_tokens: i32) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = num_tokens.min(DSPARK_AUX_MAX_TOKS as i32);
            dspark.aux_capture_direct = num_tokens > 0;
        }
    }

    /// Pre-stages verify context KV metadata (`d_ctx_slots`, `d_ctx_positions`) BEFORE the
    /// Stage-3 verify forward graph runs (zero extra sync; overlapped with Stage 2).
    pub fn dspark_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let b = input.num_seqs.max(0) as usize;
        let count = (b * verify_k).min(DSPARK_AUX_MAX_TOKS);
        if count == 0 || self.dspark.is_none() {
            return Ok(0);
        }
        let run_count = self
            .dspark_ref()?
            .ctx_runner
            .select_bucket(count)
            .unwrap_or(count);
        {
            let dspark = self.dspark_mut()?;
            let mut idx = 0usize;
            for s in 0..b {
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                let base = s * verify_k;
                for j in 0..verify_k {
                    if idx >= count {
                        break;
                    }
                    dspark.h_ctx_slots[idx] = slot;
                    dspark.h_ctx_positions[idx] =
                        input.positions.get(base + j).copied().unwrap_or(0);
                    idx += 1;
                }
            }
            for i in idx..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        Ok(count)
    }

    /// Launches the pre-staged `ctx_commit` CUDA Graph immediately after the verify forward graph
    /// on `stream` with ZERO host sync.
    pub fn dspark_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        if let Some(bucket) = self.dspark_ref()?.ctx_runner.select_bucket(count) {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, count as i32, stream)?;
        }
        Ok(())
    }
    #[inline]
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    #[inline]
    pub fn max_batch_cap(&self) -> usize {
        self.step_io.max_batch
    }

    /// Loads the packed TP-sharded `dsv41_dspark` sidecar `.1cw` arena on Stage 3,
    /// prepacks its 3x128 MXFP4 experts into Volta QPN layout in-place, and allocates
    /// per-slot 256-entry sliding-window context rings + coalesced Markov draft scratch.
    pub fn load_dspark(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dspark_dir: &Path,
        loader_threads: usize,
    ) -> Result<bool> {
        if !self.is_last_stage() {
            return Ok(false);
        }
        let load_opts = LoadOptions {
            loader_threads: loader_threads.max(2),
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024,
            repack_qpn2: false,
            strict_plan: false,
            expert_offload: None,
        };
        let arena = WeightArena::load_rank(
            sess,
            tp_comm,
            dspark_dir,
            self.rank,
            self.tp_size,
            &load_opts,
        )
        .with_context(|| {
            format!(
                "failed loading DSpark5 sidecar from {}",
                dspark_dir.display()
            )
        })?;

        let stream = sess.compute_stream();
        let embed_tokens = DevicePtr::from_raw(arena.get("embed_tokens.weight")?.1);
        let mut main_proj = LinearWeight::resolve(&arena, "main_proj")?;
        let mut dspark_qpn8_count = usize::from(prepack_fp8_qpn8_in_place(
            &mut main_proj,
            &self.d_workspace,
            stream,
        )?);
        let main_norm = DevicePtr::from_raw(arena.get("main_norm.weight")?.1);
        let final_norm = DevicePtr::from_raw(arena.get("norm.weight")?.1);
        let markov_embed = DevicePtr::from_raw(arena.get("markov_embed.weight")?.1);
        let markov_head_bf16 = DevicePtr::from_raw(arena.get("markov_head.weight")?.1);
        let can_qpn8_wo_a = self.local_o_groups <= 1 || (self.o_lora_rank % 32) == 0;

        let mut layers = Vec::with_capacity(DSPARK_NUM_LAYERS);
        for l in 0..DSPARK_NUM_LAYERS {
            let lp = format!("layers.{l}");
            let attn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn_norm.weight"))?.1);
            let ffn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn_norm.weight"))?.1);
            let q_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.q_norm.weight"))?.1);
            let kv_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.kv_norm.weight"))?.1);
            let attn_sink = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.attn_sink"))?.1);
            let hc_attn = MhcWeights {
                fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_fn.weight"))?.1),
                base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_base"))?.1),
                scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_scale"))?.1),
            };
            let hc_ffn = MhcWeights {
                fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_fn.weight"))?.1),
                base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_base"))?.1),
                scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_scale"))?.1),
            };
            let gate_weight = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.weight"))?.1);
            let gate_bias = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.bias"))?.1);
            let (w13_meta, w13_codes_raw) = arena.get(&format!("{lp}.ffn.experts.w13.weight"))?;
            let w13_codes = DevicePtr::from_raw(w13_codes_raw);
            let w13_scales =
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w13.scale"))?.1);
            let w2_codes =
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.weight"))?.1);
            let w2_scales =
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.scale"))?.1);
            let can_qpn = w13_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41
                && (self.hidden_size % 64) == 0
                && (self.moe_inter_local % 64) == 0;
            let w13_gscales = if can_qpn {
                sess.alloc_buffer((DSPARK_NUM_EXPERTS as usize) * 4)?
            } else {
                sess.alloc_buffer(0)?
            };
            let w2_gscales = if can_qpn {
                sess.alloc_buffer((DSPARK_NUM_EXPERTS as usize) * 4)?
            } else {
                sess.alloc_buffer(0)?
            };

            if can_qpn {
                ops_moe::moe_mxfp4_qpn_prepack(
                    sess,
                    &OnecatMoeMxfp4PrepackDesc {
                        codes_inout: DeviceMutPtr::from_raw_u64(w13_codes.as_u64()).as_mut_ptr(),
                        scales_inout: DeviceMutPtr::from_raw_u64(w13_scales.as_u64()).as_mut_ptr(),
                        gscales_out: DeviceMutPtr::from_buf(&w13_gscales).as_typed_mut_ptr::<f32>(),
                        workspace: self.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.d_workspace.len(),
                        num_experts: DSPARK_NUM_EXPERTS,
                        n_rows: 2 * self.moe_inter_local,
                        k_cols: self.hidden_size,
                    },
                    stream,
                )?;
                ops_moe::moe_mxfp4_qpn_prepack(
                    sess,
                    &OnecatMoeMxfp4PrepackDesc {
                        codes_inout: DeviceMutPtr::from_raw_u64(w2_codes.as_u64()).as_mut_ptr(),
                        scales_inout: DeviceMutPtr::from_raw_u64(w2_scales.as_u64()).as_mut_ptr(),
                        gscales_out: DeviceMutPtr::from_buf(&w2_gscales).as_typed_mut_ptr::<f32>(),
                        workspace: self.d_workspace.as_mut_ptr(),
                        workspace_bytes: self.d_workspace.len(),
                        num_experts: DSPARK_NUM_EXPERTS,
                        n_rows: self.hidden_size,
                        k_cols: self.moe_inter_local,
                    },
                    stream,
                )?;
            }

            let mut wq_a = LinearWeight::resolve(&arena, &format!("{lp}.attn.wq_a"))?;
            let mut wq_b = LinearWeight::resolve(&arena, &format!("{lp}.attn.wq_b"))?;
            let mut wkv = LinearWeight::resolve(&arena, &format!("{lp}.attn.wkv"))?;
            let mut wo_a = LinearWeight::resolve(&arena, &format!("{lp}.attn.wo_a"))?;
            let mut wo_b = LinearWeight::resolve(&arena, &format!("{lp}.attn.wo_b"))?;
            let mut shared_gate_up =
                LinearWeight::resolve(&arena, &format!("{lp}.ffn.shared_experts.gate_up_proj"))?;
            let mut shared_down =
                LinearWeight::resolve(&arena, &format!("{lp}.ffn.shared_experts.down_proj"))?;
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wq_a,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wq_b,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wkv,
                &self.d_workspace,
                stream,
            )?);
            if can_qpn8_wo_a {
                dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                    &mut wo_a,
                    &self.d_workspace,
                    stream,
                )?);
            }
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wo_b,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut shared_gate_up,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut shared_down,
                &self.d_workspace,
                stream,
            )?);

            layers.push(DsparkLayer {
                attn_norm,
                ffn_norm,
                hc_attn,
                hc_ffn,
                wq_a,
                q_norm,
                wq_b,
                wkv,
                kv_norm,
                wo_a,
                wo_b,
                attn_sink,
                moe: MoeWeights {
                    gate_weight,
                    gate_bias,
                    gate_bias_vl: None,
                    w13_codes,
                    w13_scales,
                    w13_gscales,
                    w2_codes,
                    w2_scales,
                    w2_gscales,
                    qpn_prepacked: can_qpn,
                    moe_layout: w13_meta.layout,
                    gguf: None,
                    shared_gate_up,
                    shared_down,
                },
            });
        }

        let total_slots = (self.dummy_state_slot as usize) + 1;
        let ring_bytes = total_slots * (DSPARK_RING_LEN as usize) * 512 * 2;
        let mut ctx_rings = Vec::with_capacity(DSPARK_NUM_LAYERS);
        for _ in 0..DSPARK_NUM_LAYERS {
            ctx_rings.push(sess.alloc_zeroed(ring_bytes, stream)?);
        }

        let max_db = DSPARK_MAX_DRAFT_BATCH;
        let max_dt = max_db * DSPARK_BLOCK_SIZE;
        let d_aux_cat = sess.alloc_zeroed(
            DSPARK_AUX_MAX_TOKS * 3 * (self.hidden_size as usize) * 2,
            stream,
        )?;
        let d_aux_src_idx = sess.alloc_zeroed(DSPARK_AUX_MAX_TOKS * 4, stream)?;
        let d_ctx_slots = sess.alloc_zeroed(DSPARK_AUX_MAX_TOKS * 4, stream)?;
        let d_ctx_positions = sess.alloc_zeroed(DSPARK_AUX_MAX_TOKS * 4, stream)?;
        let d_draft_meta = sess.alloc_zeroed(DSPARK_META_I32_LEN * 4, stream)?;
        let d_draft_query_kv = sess.alloc_zeroed(max_dt * 512 * 2, stream)?;
        let d_markov_local_pair = sess.alloc_zeroed(max_db * 2 * 4, stream)?;
        let d_markov_gather_pair = sess.alloc_zeroed(self.tp_size * max_db * 2 * 4, stream)?;
        let d_markov_state_ws = sess.alloc_zeroed(16 * 1024, stream)?;
        let d_draft_out = sess.alloc_zeroed(max_dt * 4, stream)?;
        let draft_runner = BucketedGraphRunner::new(
            sess,
            0,
            GraphBucketPolicy {
                eager_buckets: Vec::new(),
                allow_lazy_capture: false,
                max_bucket: DSPARK_MAX_DRAFT_BATCH,
            },
        )?;
        let ctx_runner = BucketedGraphRunner::new(
            sess,
            DSPARK_CTX_GRAPH_KEY_BASE,
            GraphBucketPolicy {
                eager_buckets: Vec::new(),
                allow_lazy_capture: false,
                max_bucket: DSPARK_AUX_MAX_TOKS,
            },
        )?;

        let mut h_draft_meta = PinnedBuf::filled(DSPARK_META_I32_LEN, 0)?;
        h_draft_meta[DSPARK_META_OFF_TOKENS..DSPARK_META_OFF_TOKENS + DSPARK_META_MAX_DT]
            .fill(DSPARK_NOISE_TOKEN_ID);
        h_draft_meta[DSPARK_META_OFF_SLOTS..DSPARK_META_OFF_SLOTS + max_db]
            .fill(self.dummy_state_slot);

        // Preload persistent 5-step Markov CUDA module on each rank BEFORE TP4 barrier so
        // CUDA 12 lazy module loading never deadlocks under concurrent NVLink P2P polling.
        ops_spec::spec_markov_multi_step_bf16(
            &OnecatSpecMarkovDesc {
                block_size: DSPARK_BLOCK_SIZE as i32,
                local_vocab: self.lm_head.vocab_local,
                full_vocab: self.vocab_size,
                vocab_start: self.lm_head.vocab_offset,
                ..Default::default()
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        // Warm up Stage 3 TP4 NVLink P2P-LL top1x handle in lockstep before any graph capture.
        let p2p_ll_top1x = self.lm_head.ensure_p2p_ll_ready(tp_comm, false)?.is_some();

        info!(
            rank = self.rank,
            layers = DSPARK_NUM_LAYERS,
            experts = DSPARK_NUM_EXPERTS,
            top_k = DSPARK_TOP_K,
            ring_mb = (ring_bytes * DSPARK_NUM_LAYERS) / (1024 * 1024),
            dspark_qpn8_count,
            p2p_ll_top1x,
            "loaded DSpark5 speculative drafter on Stage 3 (QPN + QPN8 prepacked)"
        );

        self.dspark = Some(DsparkDrafter {
            _arena: arena,
            embed_tokens,
            main_proj,
            main_norm,
            final_norm,
            markov_embed,
            markov_head_bf16,
            layers,
            ctx_rings,
            d_aux_cat,
            d_aux_src_idx,
            d_ctx_slots,
            d_ctx_positions,
            d_draft_meta,
            d_draft_query_kv,
            d_markov_local_pair,
            d_markov_gather_pair,
            d_markov_state_ws,
            d_draft_out,
            h_aux_src_idx: PinnedBuf::filled(DSPARK_AUX_MAX_TOKS, 0)?,
            h_ctx_slots: PinnedBuf::filled(DSPARK_AUX_MAX_TOKS, -1)?,
            h_ctx_positions: PinnedBuf::filled(DSPARK_AUX_MAX_TOKS, 0)?,
            h_draft_meta,
            draft_d2h_ring: Arc::new(DraftD2hRing {
                slots: [
                    Mutex::new(DraftD2hSlot {
                        ev_d2h_done: Event::new(sess, false)?,
                        h_buf: PinnedBuf::filled(max_dt, 0)?,
                        h_vtoks: PinnedBuf::filled(max_db * DSPARK_VERIFY_K, 0)?,
                    }),
                    Mutex::new(DraftD2hSlot {
                        ev_d2h_done: Event::new(sess, false)?,
                        h_buf: PinnedBuf::filled(max_dt, 0)?,
                        h_vtoks: PinnedBuf::filled(max_db * DSPARK_VERIFY_K, 0)?,
                    }),
                ],
            }),
            ev_verify_done: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_draft_compute: [Event::new(sess, false)?, Event::new(sess, false)?],
            ev_prev_vtoks_d2h: Event::new(sess, false)?,
            ev_prev_draft_d2h: Event::new(sess, false)?,
            next_draft_slot: 0,
            has_prev_vtoks_d2h: false,
            has_prev_draft_d2h: false,
            draft_runner,
            ctx_runner,
            aux_capture_count: 0,
            aux_capture_direct: false,
        });
        self.accel.spec = AccelDecision::active(
            SpecAccelPolicy::DSparkMarkov,
            format!("DSpark5 Markov drafter loaded on stage {}", self.pp_stage),
        );
        self.accel.spec_draft_steps = DSPARK_VERIFY_K - 1;
        Ok(true)
    }

    /// Captures CUDA Graphs for `dspark_draft_5` at batch buckets (e.g. `[1, 2, 4, 8]`) and
    /// `dspark_commit_context_kv` across all Track A & Track B verify token counts (`[5..48]`).
    pub fn capture_dspark_draft_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        buckets: &[usize],
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        if self.dspark.is_none() {
            return Ok(Vec::new());
        }
        let dummy_slot = self.dummy_state_slot;
        let mut captured = Vec::new();
        for &b in buckets {
            if b == 0 || b > DSPARK_MAX_DRAFT_BATCH {
                continue;
            }
            {
                let dspark = self.dspark_mut()?;
                for s in 0..b {
                    dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                    dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                    dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                    for j in 0..DSPARK_BLOCK_SIZE {
                        dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                            if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                        dspark.h_draft_meta
                            [DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] = 1 + j as i32;
                    }
                }
                dspark
                    .d_draft_meta
                    .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
            }
            self.run_dspark_draft_forward_raw(sess, tp_comm, b, DSPARK_BLOCK_SIZE, stream)?;
            ops_mem::stream_sync(stream)?;
            if let Some(bar) = tp_barrier {
                bar.wait();
            }

            let cap_res = (|| -> Result<()> {
                self.dspark_ref()?.draft_runner.begin_capture(stream)?;
                self.run_dspark_draft_forward_raw(sess, tp_comm, b, DSPARK_BLOCK_SIZE, stream)?;
                self.dspark_ref()?
                    .draft_runner
                    .end_capture_bucket(b, stream)?;
                Ok(())
            })();
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            if let Err(e) = cap_res {
                warn!(
                    rank = self.rank,
                    bucket = b,
                    error = %e,
                    "DSpark5 draft CUDA Graph capture failed; using eager fallback"
                );
                break;
            }
            self.dspark_mut()?.draft_runner.record_captured_bucket(b);
            captured.push(b);
        }

        // Also capture Track B trimmed `(b, draft_steps)` graphs so high-concurrency dynamic-K
        // rounds skip unused trailing `lm_head` rows & Markov transition steps!
        const TRIMMED_SHAPES: [(usize, usize); 9] = [
            (1, 4),
            (1, 3),
            (1, 2),
            (2, 3),
            (2, 2),
            (4, 2),
            (8, 2),
            (16, 2),
            (16, 1),
        ];
        for &(b, steps) in &TRIMMED_SHAPES {
            if !captured.contains(&b) {
                continue;
            }
            let key = super::dspark::dspark_trimmed_graph_key(b, steps);
            {
                let dspark = self.dspark_mut()?;
                for s in 0..b {
                    dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                    dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                    dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                    for j in 0..DSPARK_BLOCK_SIZE {
                        dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                            if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                        dspark.h_draft_meta
                            [DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] = 1 + j as i32;
                    }
                }
                dspark
                    .d_draft_meta
                    .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
            }
            self.run_dspark_draft_forward_raw(sess, tp_comm, b, steps, stream)?;
            ops_mem::stream_sync(stream)?;
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            let cap_res = (|| -> Result<()> {
                self.dspark_ref()?.draft_runner.begin_capture(stream)?;
                self.run_dspark_draft_forward_raw(sess, tp_comm, b, steps, stream)?;
                self.dspark_ref()?
                    .draft_runner
                    .end_capture_bucket(key, stream)?;
                Ok(())
            })();
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            if let Err(e) = cap_res {
                warn!(
                    rank = self.rank,
                    bucket = b,
                    draft_steps = steps,
                    error = %e,
                    "DSpark5 trimmed draft CUDA Graph capture failed; using full 5-step graph"
                );
                break;
            }
        }

        // Capture `dspark_commit_context_kv` CUDA Graphs keyed directly by token count so every
        // Track A (6,12,24,48) and Track B #1690 (5,6,8,12,16,24,48) verify shape hits a graph.
        for &cap in &DSPARK_CTX_TOKEN_BUCKETS {
            if cap == 0 || cap > DSPARK_AUX_MAX_TOKS {
                continue;
            }
            {
                let dspark = self.dspark_mut()?;
                for i in 0..cap {
                    dspark.h_ctx_slots[i] = -1;
                    dspark.h_ctx_positions[i] = 0;
                }
                dspark
                    .d_ctx_slots
                    .copy_from_host_slice(&dspark.h_ctx_slots[..cap], stream)?;
                dspark
                    .d_ctx_positions
                    .copy_from_host_slice(&dspark.h_ctx_positions[..cap], stream)?;
            }
            self.run_dspark_ctx_commit_raw(sess, cap as i32, stream)?;
            ops_mem::stream_sync(stream)?;
            let ctx_res = (|| -> Result<()> {
                self.dspark_ref()?.ctx_runner.begin_capture(stream)?;
                self.run_dspark_ctx_commit_raw(sess, cap as i32, stream)?;
                self.dspark_ref()?
                    .ctx_runner
                    .end_capture_bucket(cap, stream)?;
                Ok(())
            })();
            if let Err(e) = ctx_res {
                warn!(
                    rank = self.rank,
                    ctx_tokens = cap,
                    error = %e,
                    "DSpark5 ctx commit CUDA Graph capture failed; using eager fallback"
                );
                break;
            }
            self.dspark_mut()?.ctx_runner.record_captured_bucket(cap);
        }
        Ok(captured)
    }
}
