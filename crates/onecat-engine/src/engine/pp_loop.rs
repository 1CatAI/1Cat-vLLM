// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multi-Node Pipeline-Parallel Coordinator Scheduler Loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;
use tracing::error;

use crate::pp_worker::{PpCoordinator, PpStepResult, PpStepWire};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

use super::{SharedState, update_stats};

pub(super) fn pp_coordinator_loop(
    mut scheduler: ContinuousScheduler,
    shared: Arc<SharedState>,
    tokenizer: Arc<Tokenizer>,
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

    loop {
        {
            let mut inc = shared.incoming.lock();
            if inc.is_empty() && !scheduler.has_work() {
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

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }

        let Some(work) = scheduler.schedule_next() else {
            if scheduler.running_count() == 0 && scheduler.waiting_count() > 0 {
                let _ = scheduler.reject_unadmittable_waiting();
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

        // Always allow DSpark5 at step granularity; `PpCoordinator::execute_step_multi` isolates
        // individual masked / logprobs / top_k>64 sequences per-seq without stalling other seqs.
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
        for (i, meta) in scheduled.seqs.iter().enumerate() {
            if scheduler.active_generated_len(meta.seq_id).is_none()
                && let Some(&slot) = scheduled.input.state_slots.get(i)
                && slot >= 0
            {
                pp_coord.release_finished_slot(slot);
            }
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
