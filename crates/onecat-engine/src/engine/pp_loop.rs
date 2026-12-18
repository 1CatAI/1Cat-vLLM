// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multi-Node Pipeline-Parallel Coordinator Scheduler Loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use tracing::error;

use crate::pp_worker::{PpCoordinator, PpStepResult, PpStepWire};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};
use crate::tokenizer::OnecatTokenizer;

use super::pd_api::{flush_newly_held_prefills, handle_pp_control_cmd};
use super::types::take_control_cmd;
use super::{SharedState, update_stats};

const PD_HOLD_TTL: Duration = Duration::from_secs(120);

pub(super) fn pp_coordinator_loop(
    mut scheduler: ContinuousScheduler,
    shared: Arc<SharedState>,
    tokenizer: Arc<OnecatTokenizer>,
    mut pp_coord: PpCoordinator,
    captured_buckets: Vec<usize>,
    graph_max_kv_len: i32,
    mtp_steps: usize,
) {
    let _exit_guard = super::single_node_control::CoordinatorExitGuard::new(&shared);
    let vocab_size = pp_coord.vocab_size();
    let mut total_prompt_tokens = 0u64;
    let mut total_completion_tokens = 0u64;
    let mut last_prefill_tps = 0.0f64;
    let mut last_decode_tps = 0.0f64;
    let mut mtp_rounds = 0u64;
    let mut mtp_accepted_tokens = 0u64;
    let mut step_counter = 0u64;
    let mut spec_telemetry = super::telemetry::SpecTelemetryStats::default();
    let mut last_pd_sweep = Instant::now();

    loop {
        while let Some(cmd) = take_control_cmd(&shared) {
            handle_pp_control_cmd(cmd, &mut scheduler, &mut pp_coord, &tokenizer);
        }
        if last_pd_sweep.elapsed() >= Duration::from_secs(1) {
            last_pd_sweep = Instant::now();
            if scheduler.pd_expire_stale_holds(PD_HOLD_TTL) > 0 {
                for slot in scheduler.take_released_gdn_slots() {
                    pp_coord.release_finished_slot(slot);
                }
            }
        }
        {
            let mut inc = shared.incoming.lock();
            if inc.is_empty()
                && !scheduler.has_work()
                && !shared.has_control.load(Ordering::Acquire)
            {
                if shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                shared.wake.wait_for(&mut inc, Duration::from_millis(5));
                if shared.shutdown.load(Ordering::Acquire) && inc.is_empty() {
                    break;
                }
            }
            for req in inc.drain(..) {
                scheduler.enqueue(req);
            }
            shared.incoming_reqs.store(0, Ordering::Release);
        }

        while let Some(cmd) = take_control_cmd(&shared) {
            handle_pp_control_cmd(cmd, &mut scheduler, &mut pp_coord, &tokenizer);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }

        let Some(work) = scheduler.schedule_next() else {
            for slot in scheduler.take_released_gdn_slots() {
                pp_coord.release_finished_slot(slot);
            }
            if scheduler.running_count() == 0 && scheduler.waiting_count() > 0 {
                let _ = scheduler.reject_unadmittable_waiting();
                for slot in scheduler.take_released_gdn_slots() {
                    pp_coord.release_finished_slot(slot);
                }
            }
            update_stats(
                &shared,
                &scheduler,
                total_prompt_tokens,
                total_completion_tokens,
                last_prefill_tps,
                last_decode_tps,
                mtp_steps,
                mtp_rounds,
                mtp_accepted_tokens,
                &spec_telemetry,
                true,
            );
            continue;
        };

        let ScheduledWork::Standard(mut scheduled) = work else {
            error!("MTP round scheduled unexpectedly on PP coordinator");
            break;
        };
        // Release any slots freed by client cancellations or preemptions before dispatching the step
        // so in-flight verify micro-batches, staging blocks, radix state, and Stage-3 penalty
        // histories are flushed before a newly admitted sequence reuses the same slot.
        for slot in scheduled.released_gdn_slots.drain(..) {
            pp_coord.release_finished_slot(slot);
        }

        let graph_bucket =
            if scheduled.input.is_pure_decode && scheduled.input.max_kv_len <= graph_max_kv_len {
                let b = scheduled.input.num_seqs as usize;
                captured_buckets.iter().copied().find(|&cap| cap >= b)
            } else {
                None
            };

        let temperatures: Vec<f32> = scheduled
            .seqs
            .iter()
            .map(|s| s.sampling.temperature)
            .collect();
        let top_ps: Vec<f32> = scheduled.seqs.iter().map(|s| s.sampling.top_p).collect();
        let top_ks: Vec<i32> = scheduled.seqs.iter().map(|s| s.sampling.top_k).collect();
        let min_ps: Vec<f32> = scheduled.seqs.iter().map(|s| s.sampling.min_p).collect();
        let repetition_penalties: Vec<f32> = scheduled
            .seqs
            .iter()
            .map(|s| s.sampling.repetition_penalty)
            .collect();
        let presence_penalties: Vec<f32> = scheduled
            .seqs
            .iter()
            .map(|s| s.sampling.presence_penalty)
            .collect();
        let frequency_penalties: Vec<f32> = scheduled
            .seqs
            .iter()
            .map(|s| s.sampling.frequency_penalty)
            .collect();
        let all_greedy = scheduled.seqs.iter().all(|s| s.sampling.is_greedy());
        let seeds = scheduled.seqs.iter().map(|s| s.seed).collect();

        let any_logit_bias = scheduled
            .seqs
            .iter()
            .any(|s| s.produces_output && !s.sampling.logit_bias.is_empty());
        let logit_bias = if any_logit_bias {
            scheduled
                .seqs
                .iter()
                .map(|s| {
                    if s.produces_output {
                        s.sampling.logit_bias.clone()
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let any_token_mask_provider = scheduled.seqs.iter().any(|s| s.token_mask.is_some());
        let token_mask_bitmasks = if any_token_mask_provider {
            let mut any_active = false;
            let mut masks = Vec::with_capacity(scheduled.seqs.len());
            for s in &scheduled.seqs {
                if s.produces_output
                    && let Some(ref provider) = s.token_mask
                    && let Some(bits) =
                        provider.allowed_token_bitmask(&s.generated_prefix, vocab_size)
                {
                    any_active = true;
                    masks.push(Some(bits));
                } else {
                    masks.push(None);
                }
            }
            if any_active { masks } else { Vec::new() }
        } else {
            Vec::new()
        };

        let any_logprobs = scheduled
            .seqs
            .iter()
            .any(|s| s.produces_output && (s.sampling.logprobs || s.sampling.top_logprobs > 0));
        let (want_logprobs, top_logprobs) = if any_logprobs {
            let want = scheduled
                .seqs
                .iter()
                .map(|s| s.produces_output && (s.sampling.logprobs || s.sampling.top_logprobs > 0))
                .collect();
            let tops = scheduled
                .seqs
                .iter()
                .map(|s| {
                    if s.produces_output {
                        s.sampling.top_logprobs
                    } else {
                        0
                    }
                })
                .collect();
            (want, tops)
        } else {
            (Vec::new(), Vec::new())
        };

        // Seed Stage 3's per-slot penalty history from the scheduler's ground-truth `penalty_csr`:
        // - On prefill output steps: when cached prefix tokens were skipped (`start_pos > 0`) or
        //   preempted output counts exist (`cnt > 0`).
        // - On disaggregated PD Decode Round 1 (`meta.needs_penalty_seed`): seeds all prompt tokens
        //   (`cnt == 0`) + first generated token (`cnt == 1`) onto Decode Stage 3!
        let mut penalty_history_seeds: Vec<(i32, Vec<(i32, i32)>)> = Vec::new();
        if let Some(ref csr) = scheduled.penalty_csr {
            for (s, meta) in scheduled.seqs.iter().enumerate() {
                if !meta.produces_output {
                    continue;
                }
                let slot = scheduled.input.state_slots.get(s).copied().unwrap_or(-1);
                if slot < 0 {
                    continue;
                }
                let rep = meta.sampling.repetition_penalty;
                let uses_rep = rep != 1.0 && rep > 0.0;
                let h_beg = csr.offsets.get(s).copied().unwrap_or(0).max(0) as usize;
                let h_end = csr
                    .offsets
                    .get(s + 1)
                    .copied()
                    .unwrap_or(h_beg as i32)
                    .max(h_beg as i32) as usize;
                let h_end = h_end.min(csr.ids.len()).min(csr.counts.len());
                let should_seed = if scheduled.input.is_pure_decode {
                    meta.needs_penalty_seed
                } else {
                    let beg = scheduled.input.query_start_loc.get(s).copied().unwrap_or(0) as usize;
                    let start_pos = scheduled.input.positions.get(beg).copied().unwrap_or(0);
                    let restored_slot = scheduled
                        .restore_gdn_copies
                        .iter()
                        .any(|&(_, dst)| dst == slot);
                    let has_preempted = csr.counts[h_beg..h_end].iter().any(|&c| c > 0);
                    (uses_rep && (start_pos > 0 || restored_slot)) || has_preempted
                };
                if should_seed {
                    let entries: Vec<(i32, i32)> = csr.ids[h_beg..h_end]
                        .iter()
                        .copied()
                        .zip(csr.counts[h_beg..h_end].iter().copied())
                        .filter(|&(_, cnt)| uses_rep || cnt > 0)
                        .collect();
                    if !entries.is_empty() {
                        penalty_history_seeds.push((slot, entries));
                    }
                }
            }
        }

        // Always allow DSpark5 at step granularity; `PpCoordinator::execute_step_multi` isolates
        // individual masked / logprobs sequences per-seq without stalling other seqs.
        let allow_dspark = true;
        let step_offset = step_counter;
        step_counter = step_counter.wrapping_add(1);

        // Move large `StepInput` buffers (`block_table` up to 2+ MB at 256K C=32) into `wire`
        // without cloning; post-step commit only reads `scheduled.input.is_pure_decode` and
        // `scheduled.input.state_slots`.
        let step_state_slots = scheduled.input.state_slots.clone();
        let stub = onecat_models::StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: Vec::new(),
            positions: Vec::new(),
            slot_mapping: Vec::new(),
            block_table: Vec::new(),
            max_blocks_per_seq: 0,
            seq_lens: Vec::new(),
            query_start_loc: Vec::new(),
            state_slots: step_state_slots,
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            num_seqs: scheduled.input.num_seqs,
            num_tokens: scheduled.input.num_tokens,
            max_q_len: scheduled.input.max_q_len,
            max_kv_len: scheduled.input.max_kv_len,
            is_pure_decode: scheduled.input.is_pure_decode,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        };
        let wire_input = std::mem::replace(&mut scheduled.input, stub);
        let wire = Arc::new(PpStepWire {
            input: wire_input,
            graph_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks,
            want_logprobs,
            top_logprobs,
            restore_state_copies: scheduled.restore_gdn_copies.clone(),
            save_state_copies: scheduled.save_gdn_copies.clone(),
            penalty_history_seeds,
            all_greedy,
            seeds,
            step_offset,
        });

        let t_step = Instant::now();
        let PpStepResult {
            accepted_per_seq,
            logprobs,
            is_dspark_round,
        } = match pp_coord.execute_step_multi(wire, allow_dspark) {
            Ok(res) => res,
            Err(e) => {
                error!(error = %e, "PP multi-node step failed");
                break;
            }
        };
        let step_s = t_step.elapsed().as_secs_f64();

        let has_multi_token = is_dspark_round || accepted_per_seq.iter().any(|v| v.len() > 1);
        let commit_stats = if scheduled.input.is_pure_decode && has_multi_token {
            let cs = scheduler.commit_pp_spec_step(
                &scheduled,
                &accepted_per_seq,
                logprobs.as_deref(),
                is_dspark_round,
                &tokenizer,
            );
            if is_dspark_round {
                mtp_rounds += cs.mtp_rounds as u64;
                mtp_accepted_tokens += cs.mtp_accepted_tokens as u64;
                spec_telemetry.record_spec_batch(
                    scheduled.seqs.len(),
                    mtp_steps,
                    cs.mtp_rounds,
                    cs.mtp_draft_proposed,
                    cs.mtp_draft_accepted,
                    cs.mtp_draft_delivered,
                    cs.mtp_verified_tokens,
                    cs.mtp_accepted_tokens,
                    (step_s.max(0.0) * 1_000_000.0).round() as u64,
                );
            }
            cs
        } else {
            let sampled_tokens: Vec<i32> = accepted_per_seq
                .into_iter()
                .map(|v| v.first().copied().unwrap_or(0))
                .collect();
            let cs = if scheduled.needs_sync_detok() {
                scheduler.commit_step_with_logprobs(
                    &scheduled,
                    &sampled_tokens,
                    logprobs.as_deref(),
                    &tokenizer,
                )
            } else {
                let (cs, deferred) = scheduler.commit_step_fast_with_logprobs(
                    &scheduled,
                    &sampled_tokens,
                    logprobs.as_deref(),
                );
                scheduler.flush_emissions(deferred, &tokenizer);
                cs
            };
            if cs.prefill_tokens == 0 && cs.decode_tokens > 0 {
                spec_telemetry.record_regular_decode_step(
                    scheduled.seqs.len(),
                    cs.decode_tokens,
                    (step_s.max(0.0) * 1_000_000.0).round() as u64,
                );
            }
            cs
        };
        flush_newly_held_prefills(&mut scheduler, &pp_coord);
        let mut released_slots = scheduler.take_released_gdn_slots();
        for (i, meta) in scheduled.seqs.iter().enumerate() {
            if scheduler.active_generated_len(meta.seq_id).is_none()
                && let Some(&slot) = scheduled.input.state_slots.get(i)
                && slot >= 0
                && !scheduler.is_pd_protected_slot(slot)
                && !released_slots.contains(&slot)
            {
                released_slots.push(slot);
            }
        }
        for slot in released_slots {
            pp_coord.release_finished_slot(slot);
        }
        total_prompt_tokens += commit_stats.prefill_tokens as u64;
        total_completion_tokens += commit_stats.decode_tokens as u64;
        if step_s > 0.0 {
            let step_us = (step_s.max(0.0) * 1_000_000.0).round() as u64;
            scheduler.observe_step_timing(scheduled.input.is_pure_decode, step_us);
            if commit_stats.prefill_tokens > 0 {
                scheduler.observe_prefill(commit_stats.prefill_tokens, step_s);
                last_prefill_tps = commit_stats.prefill_tokens as f64 / step_s;
            }
            if commit_stats.decode_tokens > 0 {
                last_decode_tps = commit_stats.decode_tokens as f64 / step_s;
            }
        }

        update_stats(
            &shared,
            &scheduler,
            total_prompt_tokens,
            total_completion_tokens,
            last_prefill_tps,
            last_decode_tps,
            mtp_steps,
            mtp_rounds,
            mtp_accepted_tokens,
            &spec_telemetry,
            true,
        );
    }

    let aborted = scheduler.abort_all_requests();
    if aborted > 0 {
        error!(aborted, "aborted in-flight PP requests on coordinator exit");
    }
    pp_coord.shutdown();
}
