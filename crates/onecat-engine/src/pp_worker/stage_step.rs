// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Stage Rank Step Execution (Full-Duplex IB Ring, CUDA Graph & Zero-Sync Stage 3).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Barrier, OnceLock};
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::{
    Comm, DeviceBuffer, Event, GraphCache, OnecatStream, Session, stream_sync, stream_wait_event,
};
use tracing::info;

#[inline]
fn pp_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("ONECAT_PP_PROFILE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

static PP_PROF_COUNT: AtomicU64 = AtomicU64::new(0);

#[allow(clippy::too_many_arguments)]
fn log_pp_prof(
    kind: &'static str,
    step: &super::wire::PpStepWire,
    t0: Option<Instant>,
    tp: Option<Instant>,
    tr: Option<Instant>,
    tf: Option<Instant>,
    every: u64,
) {
    if let (Some(t0), Some(tp), Some(tr), Some(tf)) = (t0, tp, tr, tf) {
        let cnt = PP_PROF_COUNT.fetch_add(1, Ordering::Relaxed);
        if every <= 1 || cnt.is_multiple_of(every) {
            let now = Instant::now();
            info!(
                kind,
                num_seqs = step.input.num_seqs,
                num_tokens = step.input.num_tokens,
                max_kv = step.input.max_kv_len,
                prep_ms = format_args!("{:.2}", tp.duration_since(t0).as_secs_f64() * 1e3),
                recv_ms = format_args!("{:.2}", tr.duration_since(tp).as_secs_f64() * 1e3),
                fwd_ms = format_args!("{:.2}", tf.duration_since(tr).as_secs_f64() * 1e3),
                tail_ms = format_args!("{:.2}", now.duration_since(tf).as_secs_f64() * 1e3),
                tot_ms = format_args!("{:.2}", now.duration_since(t0).as_secs_f64() * 1e3),
                "PP_PROF stage"
            );
        }
    }
}

use super::adaptive_verify::{engram_pre_graph_key, resolve_step_graph_and_xfer, verify_graph_key};
use super::ib_ring::PpIbRecvShared;
use super::stage_step_spec::{
    record_output_tokens_tls, record_prompt_tokens_tls, reset_sparse_slots_tls,
    run_standard_sample, run_verify6_sparse_rejection, seed_penalty_slots_tls,
};
use super::stage_worker::{PinnedI32Buf, StageAsyncState, StageRankReply, StageSamplerBufs};
use super::wire::{
    PpWireFrame, PrefixControlDelta, STEP_MODE_PREFILL_DSPARK, STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    STEP_MODE_VERIFY6_DSPARK, StageStepReply, pack_verify_accepts,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_pp_rank_step(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut DeepseekV41Rank,
    graph_cache: &GraphCache,
    sb: &mut StageSamplerBufs,
    async_state: &mut StageAsyncState,
    tp_barrier: &Barrier,
    recv_ok: &AtomicBool,
    step_seq: u64,
    async_recv_gen: Option<u64>,
    ib_recv_shared: Option<&PpIbRecvShared>,
    frame: &PpWireFrame,
    vocab_size: i32,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
) -> Result<StageRankReply> {
    let prof = rank == 0 && pp_profile_enabled();
    let t_step0 = prof.then(Instant::now);

    // Ensure previous GPU-async step's host pinned H2D metadata copies (`h_kv_copy_*`, `h_pad_*`,
    // `h_token_to_seq`, `h_ctx_*`, `h_draft_meta`, Engram rows) finished reading host memory
    // before CPU overwrites them. Recorded right after prep/draft-meta H2D, so this returns
    // immediately while GPU executes the previous micro-batch and bounds queued depth to <= 2.
    let had_async_pending = async_state.prep_pending;
    if async_state.prep_pending {
        async_state.ev_prep_done.sync()?;
        async_state.prep_pending = false;
    }

    // 0. Apply any piggybacked Distributed RadixCache deltas (zero extra RTT) & post-verify commits!
    if !frame.prefix_deltas.is_empty() {
        if rank == 0 {
            async_state
                .radix_replica
                .apply_deltas(&frame.prefix_deltas)?;
        }
        if runner.is_last_stage() {
            let released: Vec<i32> = frame
                .prefix_deltas
                .iter()
                .filter_map(|d| match *d {
                    PrefixControlDelta::ReleaseSlot { slot } => Some(slot),
                    _ => None,
                })
                .collect();
            if !released.is_empty() {
                reset_sparse_slots_tls(&released);
            }
        }
    }
    if !frame.commit_slots.is_empty() {
        runner.commit_verify_accept(
            &frame.commit_slots,
            &frame.commit_accept_idx,
            DSPARK_VERIFY_K as i32,
            stream,
        )?;
        // Rank 0 rolls back the shared host Engram history; synchronize TP ranks only on
        // stages that own an Engram channel (Stages 0 & 1), skipping barrier on Stages 2 & 3!
        if runner.has_stage_engram() {
            tp_barrier.wait();
        }
    }
    if !frame.kv_copy_src.is_empty() {
        runner.copy_kv_blocks(tp_comm, &frame.kv_copy_src, &frame.kv_copy_dst, stream)?;
    }

    let step = &frame.step;
    let is_verify = frame.mode == STEP_MODE_VERIFY6_DSPARK;
    let is_prefill_dspark = frame.mode == STEP_MODE_PREFILL_DSPARK;
    let is_prefill_dspark_ctx = frame.mode == STEP_MODE_PREFILL_DSPARK_CTX_ONLY;
    let verify_k = if is_verify {
        (step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K)
    } else {
        1
    };

    let (use_graph_key, xfer_tokens, is_async_xfer) = resolve_step_graph_and_xfer(
        frame,
        |b| graph_cache.has(b as u64),
        |vb, vk| graph_cache.has(verify_graph_key(vb, vk)),
    );

    // 1. Prepare step metadata, CPU Engram pread + H2D, & Stage-3 pre-staged verify ctx metadata
    //    (overlaps 100% with upstream stage compute and IB transfer!).
    //    On eager steps (`use_graph_key.is_none()`), `prepare_step` issues pageable metadata H2D;
    //    drain any prior async GPU compute first so pageable copies never race with in-flight
    //    TP4 P2P-LL kernels under NVIDIA R575+/R580's process-global UVA rwlock.
    if had_async_pending && use_graph_key.is_none() {
        stream_sync(stream)?;
    }
    let mut prefill_ctx_meta: Option<(Vec<i32>, Vec<i32>)> = None;
    let mut staged_ctx_count = 0usize;
    if is_verify {
        match use_graph_key {
            Some((_, vb)) => {
                runner.prepare_verify_replay_async_engram(
                    sess,
                    &step.input,
                    vb,
                    verify_k,
                    stream,
                )?;
            }
            None => {
                runner.prepare_step(sess, &step.input, stream)?;
                runner.set_verify_save_c2(true);
                runner.dspark_set_direct_aux_capture(step.input.num_tokens);
            }
        }
        if runner.is_last_stage() && runner.has_dspark() {
            staged_ctx_count =
                runner.dspark_stage_verify_ctx_meta(&step.input, verify_k, stream)?;
        }
    } else {
        runner.set_verify_save_c2(false);
        match use_graph_key {
            Some((_, bucket)) => {
                runner.dspark_clear_aux_capture();
                runner.prepare_graph_replay_async_engram(sess, &step.input, bucket, stream)?;
            }
            None => {
                runner.prepare_step(sess, &step.input, stream)?;
                if (is_prefill_dspark || is_prefill_dspark_ctx)
                    && runner.is_last_stage()
                    && runner.has_dspark()
                {
                    prefill_ctx_meta =
                        Some(runner.dspark_prepare_prefill_aux(&step.input, stream)?);
                } else {
                    runner.dspark_clear_aux_capture();
                }
            }
        }
    }

    if !step.restore_state_copies.is_empty() {
        runner.restore_gdn_states(&step.restore_state_copies, stream)?;
    }

    // Record completion of pinned host->device metadata copies BEFORE forward so the next
    // micro-batch can safely overwrite host pinned buffers while this micro-batch computes.
    let b_seqs = step.input.num_seqs.max(0) as usize;
    let zero_sync_greedy_last = runner.is_last_stage()
        && is_verify
        && step.is_pure_greedy()
        && runner.has_dspark()
        && b_seqs > 0
        && b_seqs <= 16;
    if (!runner.is_last_stage() && (use_graph_key.is_some() || is_async_xfer))
        || zero_sync_greedy_last
    {
        async_state.ev_prep_done.record(stream)?;
        async_state.prep_pending = true;
    }
    let t_after_prep = prof.then(Instant::now);

    // 2. Upstream IB recv via Rank-0 non-blocking `PpIbRecvWorker` (`pp_recv_stream` + double-
    //    buffered `d_pp_recv_ring[2]`) -> NVLink P2P broadcast (`compute_stream`).
    //    Zero CPU sync on CUDA-Graph steps: GPU hardware waits on `ev_recv_done[slot]`, copies
    //    `ring[slot] -> d_pp_recv` (~1 us), and signals `ev_recv_consumed[slot]` so `PpIbRecvWorker`
    //    immediately posts `ncclRecv` for micro-batch `m+2` into `slot` while `m` computes!
    if !runner.is_first_stage() {
        if rank == 0 {
            let res = (|| -> Result<()> {
                let shared = ib_recv_shared.ok_or_else(|| {
                    anyhow::anyhow!("rank 0 missing PpIbRecvShared on non-first PP stage")
                })?;
                if let Some(agen) = async_recv_gen {
                    let slot = (agen as usize) & 1;
                    shared.wait_recv_posted(step_seq)?;
                    shared.wait_recv_event_on_compute(slot, stream)?;
                    runner.pp_stage_recv_slot_to_graph(slot, xfer_tokens, stream)?;
                } else {
                    // Large/eager step receiving directly into full `d_pp_recv`: drain prior
                    // reads of `d_pp_recv` on `compute_stream`, unblock IB receiver, then wait.
                    stream_sync(stream)?;
                    shared.mark_full_buf_free(step_seq);
                    shared.wait_recv_posted(step_seq)?;
                }
                Ok(())
            })();
            recv_ok.store(res.is_ok(), Ordering::Release);
            tp_barrier.wait();
            if let (Ok(()), Some(agen), Some(shared)) = (&res, async_recv_gen, ib_recv_shared) {
                tp_barrier.wait();
                shared.record_consumed_on_compute((agen as usize) & 1, agen, stream)?;
            }
            res?;
        } else {
            tp_barrier.wait();
            if !recv_ok.load(Ordering::Acquire) {
                bail!("upstream PP IB recv failed on rank 0");
            }
            if let (Some(agen), Some(shared)) = (async_recv_gen, ib_recv_shared) {
                let wait_res = shared.wait_recv_event_on_compute((agen as usize) & 1, stream);
                tp_barrier.wait();
                wait_res?;
            }
        }
        runner.pp_broadcast_recv_tp(tp_comm, xfer_tokens, stream)?;
    }
    if prof {
        let _ = stream_sync(stream);
    }
    let t_after_recv = prof.then(Instant::now);

    // 3. Local stage forward pass (CUDA Graph replay or eager prefill/decode/verify).
    if runner.is_last_stage() && runner.has_dspark() {
        runner.dspark_wait_prev_vtoks_d2h(stream)?;
    }
    match use_graph_key {
        Some((gkey, _)) => {
            let pre_key = engram_pre_graph_key(gkey);
            if graph_cache.has(pre_key) {
                // Stage 0 overlaps Layer-1 Engram peer RTT completely behind Layer-0 GPU compute.
                graph_cache.launch(pre_key, stream)?;
                runner.finish_engram_upload(stream)?;
                graph_cache.launch(gkey, stream)?;
            } else {
                runner.finish_engram_upload(stream)?;
                graph_cache.launch(gkey, stream)?;
            }
        }
        None => {
            let logit_indices = if step.input.is_pure_decode || is_verify {
                None
            } else {
                Some(step.input.logit_token_indices.as_slice())
            };
            let _ = runner.forward_prepared(
                sess,
                tp_comm,
                step.input.forward_dims(),
                logit_indices,
                stream,
            )?;
            if is_verify {
                runner.set_verify_save_c2(false);
                runner.dspark_clear_aux_capture();
            }
        }
    }
    if prof {
        let _ = stream_sync(stream);
    }
    let t_after_fwd = prof.then(Instant::now);

    // 4. Downstream full-duplex IB send on dedicated `pp_send_stream` + double-buffered
    //    `d_pp_send_ring[2]` (Stages `0..PP-2`) OR sampling + DSpark5 (last stage).
    if !runner.is_last_stage() {
        let mut used_send_ring = false;
        if rank == 0 {
            let send_stream = pp_send_stream.ok_or_else(|| {
                anyhow::anyhow!("rank 0 missing dedicated pp_send_stream on non-last PP stage")
            })?;
            if is_async_xfer && runner.pp_send_nbytes(xfer_tokens) > 0 {
                let (slot, wait_prev) = async_state.ring_tracker.next_send_slot();
                if wait_prev {
                    stream_wait_event(stream, &async_state.ev_send_done[slot])?;
                }
                if runner.pp_stage_graph_to_send_slot(slot, xfer_tokens, stream)? {
                    async_state.ev_compute_done[slot].record(stream)?;
                    stream_wait_event(send_stream, &async_state.ev_compute_done[slot])?;
                    runner.pp_send_ib_rank0_slot(slot, xfer_tokens, send_stream)?;
                    async_state.ev_send_done[slot].record(send_stream)?;
                    used_send_ring = true;
                }
            }
            if !used_send_ring {
                async_state.ev_compute_done[0].record(stream)?;
                stream_wait_event(send_stream, &async_state.ev_compute_done[0])?;
                runner.pp_send_after_forward(xfer_tokens, send_stream)?;
            }
        }
        // Snapshot per-batch C2 verify history into per-slot buffers so pipelined micro-batches
        // never overwrite each other's rollback state (overlapped with IB send on `pp_send_stream`).
        if is_verify && runner.has_c2_states() {
            runner.snapshot_verify_c2_by_slot(&step.input.state_slots, verify_k, stream)?;
        }
        if !step.save_state_copies.is_empty() {
            runner.save_gdn_states(&step.save_state_copies, stream)?;
        }
        if !is_async_xfer
            || (rank == 0 && !used_send_ring && runner.pp_send_nbytes(xfer_tokens) > 0)
        {
            // Eager prefill/decode/verify: drain both streams to bound cross-stage latency cleanly.
            if rank == 0
                && let Some(send_stream) = pp_send_stream
            {
                stream_sync(send_stream)?;
            }
            stream_sync(stream)?;
            async_state.prep_pending = false;
        }
        log_pp_prof(
            if is_verify {
                "verify"
            } else {
                "prefill_or_std"
            },
            step,
            t_step0,
            t_after_prep,
            t_after_recv,
            t_after_fwd,
            if is_verify { 16 } else { 1 },
        );
        return Ok(StageRankReply::Ready(StageStepReply::Empty));
    }

    // Last stage (Stage PP-1): snapshot C2 if any (no-op on Stage 3), save prefix tail states, then sample / DSpark5.
    if is_verify && runner.has_c2_states() {
        runner.snapshot_verify_c2_by_slot(&step.input.state_slots, verify_k, stream)?;
    }
    if !step.save_state_copies.is_empty() {
        runner.save_gdn_states(&step.save_state_copies, stream)?;
    }
    if !step.input.reset_state_slots.is_empty() {
        reset_sparse_slots_tls(&step.input.reset_state_slots);
    }
    if !step.restore_state_copies.is_empty() {
        let restored_dst: Vec<i32> = step
            .restore_state_copies
            .iter()
            .map(|&(_, dst)| dst)
            .collect();
        reset_sparse_slots_tls(&restored_dst);
    }
    if !step.penalty_history_seeds.is_empty() {
        seed_penalty_slots_tls(
            sess,
            world_size,
            &step.penalty_history_seeds,
            tp_barrier,
            stream,
        )?;
    }

    let b = step.input.num_seqs as usize;
    if is_verify {
        let total_verify = b * verify_k;
        if zero_sync_greedy_last {
            let has_fused = (xfer_tokens as usize) <= 512
                && runner
                    .verify_tokens_buf()
                    .is_some_and(|buf| buf.len() >= total_verify * 4);
            if !has_fused {
                runner.greedy_argmax_prepared(
                    tp_comm,
                    total_verify as i32,
                    sb.d_out_tokens.as_mut_ptr() as *mut i32,
                    stream,
                )?;
            }
            runner.dspark_record_verify_done(stream)?;
            if staged_ctx_count > 0 {
                runner.dspark_launch_staged_ctx_commit(sess, staged_ctx_count, stream)?;
            }
            let draft_steps = verify_k.saturating_sub(1).clamp(1, 5);
            let ticket = runner.dspark_enqueue_draft_5_gpu_greedy(
                sess,
                tp_comm,
                (!has_fused).then_some(&sb.d_out_tokens),
                b,
                verify_k,
                draft_steps,
                stream,
            )?;
            log_pp_prof(
                "verify_last",
                step,
                t_step0,
                t_after_prep,
                t_after_recv,
                t_after_fwd,
                16,
            );
            return Ok(if rank == 0 {
                if let Some(ticket) = ticket {
                    StageRankReply::PendingVerifyDsparkGreedy {
                        verify_k,
                        input_token_ids: step.input.token_ids[..total_verify].to_vec(),
                        ticket,
                    }
                } else {
                    StageRankReply::Ready(StageStepReply::Empty)
                }
            } else {
                StageRankReply::Ready(StageStepReply::Empty)
            });
        }
        let (raw_counts, raw_tokens, raw_logprobs, ctx_already_launched) = if step.is_pure_greedy()
        {
            let has_fused = (xfer_tokens as usize) <= 512
                && runner
                    .verify_tokens_buf()
                    .is_some_and(|buf| buf.len() >= total_verify * 4);
            if !has_fused {
                runner.greedy_argmax_prepared(
                    tp_comm,
                    total_verify as i32,
                    sb.d_out_tokens.as_mut_ptr() as *mut i32,
                    stream,
                )?;
            }
            // Eliminate double hard CPU sync on Stage 3: launch pre-staged `ctx_commit` on
            // `compute_stream` IMMEDIATELY after verify forward while `copy_stream` asynchronously
            // transfers `d_verify_tokens` to pinned host RAM and CPU prepares draft anchors!
            async_state.ev_verify_done.record(stream)?;
            let launched_ctx = if staged_ctx_count > 0 {
                runner.dspark_launch_staged_ctx_commit(sess, staged_ctx_count, stream)?;
                true
            } else {
                false
            };
            let tok_src_buf = if has_fused {
                runner
                    .verify_tokens_buf()
                    .ok_or_else(|| anyhow::anyhow!("verify_tokens_buf unavailable"))?
            } else {
                &sb.d_out_tokens
            };
            let copy_stream = sess.copy_stream();
            stream_wait_event(copy_stream, &async_state.ev_verify_done)?;
            let vtoks = read_dev_i32_event(
                tok_src_buf,
                &mut sb.h_out_tokens,
                total_verify,
                copy_stream,
                &async_state.ev_vtoks_ready,
            )?;
            let counts = (0..b)
                .map(|s| {
                    let base = s * verify_k;
                    let mut acc = 1usize;
                    while acc < verify_k
                        && vtoks[base + acc - 1] == step.input.token_ids[base + acc]
                    {
                        acc += 1;
                    }
                    acc as i32
                })
                .collect();
            (counts, vtoks, Vec::new(), launched_ctx)
        } else {
            runner.materialize_verify_logits_fp16(sess, total_verify as i32, stream)?;
            let (counts, tokens, logprobs) = run_verify6_sparse_rejection(
                rank, world_size, sess, tp_comm, tp_barrier, runner, step, verify_k, vocab_size,
                stream,
            )?;
            (counts, tokens, logprobs, false)
        };

        let (acc_counts, acc_tokens, anc_toks, anc_pos, anc_slots, ctx_slots, ctx_pos) =
            pack_verify_accepts(step, &raw_counts, &raw_tokens, b, verify_k);
        let draft_ticket = if runner.has_dspark() {
            if !ctx_already_launched {
                if staged_ctx_count > 0 {
                    runner.dspark_launch_staged_ctx_commit(sess, staged_ctx_count, stream)?;
                } else {
                    runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_pos, stream)?;
                }
            }
            let draft_steps = verify_k.saturating_sub(1).clamp(1, 5);
            let ticket = runner.dspark_enqueue_draft_5(
                sess,
                tp_comm,
                &anc_toks,
                &anc_pos,
                &anc_slots,
                draft_steps,
                stream,
                Some(&async_state.ev_prep_done),
            )?;
            // Zero tail `stream_sync` on ALL ranks (including Rank 0!): `ev_prep_done` guards
            // pinned host inputs at entry to the next micro-batch while the dedicated reply thread
            // completes `copy_stream` D2H via `DsparkDraftTicket`.
            async_state.prep_pending = true;
            ticket
        } else {
            None
        };
        log_pp_prof(
            "verify_last",
            step,
            t_step0,
            t_after_prep,
            t_after_recv,
            t_after_fwd,
            16,
        );
        return Ok(if rank == 0 {
            if let Some(ticket) = draft_ticket {
                StageRankReply::PendingVerifyDspark {
                    accepted_counts: acc_counts,
                    accepted_tokens: acc_tokens,
                    logprobs: raw_logprobs,
                    ticket,
                }
            } else {
                StageRankReply::Ready(StageStepReply::Verify6Dspark {
                    accepted_counts: acc_counts,
                    accepted_tokens: acc_tokens,
                    new_drafts: Vec::new(),
                    logprobs: raw_logprobs,
                })
            }
        } else {
            StageRankReply::Ready(StageStepReply::Empty)
        });
    }

    if is_prefill_dspark_ctx {
        if step.has_penalties() {
            record_prompt_tokens_tls(sess, world_size, step, tp_barrier, stream)?;
        }
        if let Some((ctx_slots, ctx_positions)) = prefill_ctx_meta {
            runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_positions, stream)?;
        }
        runner.dspark_clear_aux_capture();
        stream_sync(stream)?;
        log_pp_prof(
            "prefill_ctx",
            step,
            t_step0,
            t_after_prep,
            t_after_recv,
            t_after_fwd,
            1,
        );
        return Ok(StageRankReply::Ready(if rank == 0 {
            StageStepReply::Standard {
                tokens: Vec::new(),
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        }));
    }

    // Standard or PrefillWithDspark sampling
    let b_i32 = step.input.num_seqs;
    let has_pen = step.has_penalties();
    let is_dspark_prefill = is_prefill_dspark && runner.has_dspark();
    let need_all_ranks_tokens = is_dspark_prefill || has_pen;
    let step_logprobs = if step.is_pure_greedy() {
        runner.greedy_argmax_prepared(
            tp_comm,
            b_i32,
            sb.d_out_tokens.as_mut_ptr() as *mut i32,
            stream,
        )?;
        Vec::new()
    } else {
        if !step.input.is_pure_decode && has_pen {
            record_prompt_tokens_tls(sess, world_size, step, tp_barrier, stream)?;
        }
        run_standard_sample(
            rank,
            world_size,
            sess,
            tp_comm,
            tp_barrier,
            runner,
            sb,
            step,
            vocab_size,
            need_all_ranks_tokens,
            stream,
        )?
    };

    if is_dspark_prefill {
        let host_tokens = read_dev_i32(&sb.d_out_tokens, &mut sb.h_out_tokens, b, stream)?;
        if has_pen {
            record_output_tokens_tls(&step.input.state_slots, &host_tokens);
        }
        if let Some((ctx_slots, ctx_positions)) = prefill_ctx_meta {
            runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_positions, stream)?;
        }
        let mut anc_pos = Vec::with_capacity(b);
        let mut anc_slots = Vec::with_capacity(b);
        for s in 0..b {
            let end = step.input.query_start_loc[s + 1] as usize;
            let last_pos = if end > 0 {
                step.input.positions[end - 1]
            } else {
                0
            };
            anc_pos.push(last_pos + 1);
            anc_slots.push(step.input.state_slots[s]);
        }
        let mut drafts = Vec::new();
        for chunk_start in (0..b).step_by(16) {
            let chunk_end = (chunk_start + 16).min(b);
            let sub = runner.dspark_draft_5(
                sess,
                tp_comm,
                &host_tokens[chunk_start..chunk_end],
                &anc_pos[chunk_start..chunk_end],
                &anc_slots[chunk_start..chunk_end],
                stream,
            )?;
            drafts.extend(sub);
            if chunk_end < b {
                tp_barrier.wait();
            }
        }
        runner.dspark_clear_aux_capture();
        log_pp_prof(
            "prefill_last",
            step,
            t_step0,
            t_after_prep,
            t_after_recv,
            t_after_fwd,
            1,
        );
        return Ok(StageRankReply::Ready(if rank == 0 {
            StageStepReply::PrefillDspark {
                tokens: host_tokens,
                drafts,
                logprobs: step_logprobs,
            }
        } else {
            StageStepReply::Empty
        }));
    }

    if rank == 0 || has_pen {
        let host_tokens = read_dev_i32(&sb.d_out_tokens, &mut sb.h_out_tokens, b, stream)?;
        if has_pen {
            record_output_tokens_tls(&step.input.state_slots, &host_tokens);
        }
        Ok(StageRankReply::Ready(if rank == 0 {
            StageStepReply::Standard {
                tokens: host_tokens,
                logprobs: step_logprobs,
            }
        } else {
            StageStepReply::Empty
        }))
    } else {
        async_state.ev_prep_done.record(stream)?;
        async_state.prep_pending = true;
        Ok(StageRankReply::Ready(StageStepReply::Empty))
    }
}

fn read_dev_i32_event(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
    ev_ready: &Event,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        ev_ready.record(stream)?;
        ev_ready.sync()?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}

fn read_dev_i32(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        stream_sync(stream)?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}
