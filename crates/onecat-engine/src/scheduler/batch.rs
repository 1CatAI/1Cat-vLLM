// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Prefill, Pure Jump-Forward & Pure-Decode Step Batch Construction.

use std::sync::Arc;
use std::time::Instant;

use onecat_models::{StepInput, VisionStepInput};
use tracing::warn;

use crate::request::{FinishReason, SamplingParams, TokenMaskProvider, TokenOutput};

use super::{
    ContinuousScheduler, ScheduledSeqMeta, ScheduledStep, WaitingRequest, pack_block_tables,
    vision_prefix,
};

/// Single-token deterministic bitmask used during Jump-Forward multi-token ingest so the GPU
/// samples exact `forced.last()` at the final position (keeping MTP/DFlash2 sync bit-exact).
struct ForcedSingleTokenMask(i32);

impl TokenMaskProvider for ForcedSingleTokenMask {
    fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        let mut mask = vec![0u8; vocab_size];
        if self.0 >= 0 && (self.0 as usize) < vocab_size {
            mask[self.0 as usize] = 1;
        }
        Some(mask)
    }

    fn allowed_token_bitmask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        let mut bits = vec![0u32; vocab_size.div_ceil(32)];
        if self.0 >= 0 && (self.0 as usize) < vocab_size {
            let idx = self.0 as usize;
            bits[idx >> 5] |= 1u32 << (idx & 31);
        }
        Some(bits)
    }
}

impl ContinuousScheduler {
    pub(super) fn build_prefill_step(&mut self, budget: usize) -> Option<ScheduledStep> {
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut seq_lens = Vec::new();
        let mut query_start_loc = vec![0i32];
        let mut state_slots = Vec::new();
        let mut reset_state_slots = Vec::new();
        let mut logit_token_indices = Vec::new();
        let mut mtp_shifted_tokens = Vec::new();
        let mut mtp_seq_slots = Vec::new();
        let mut mtp_produces_output = Vec::new();
        let mut engram_prefix_seeds = Vec::new();
        let mut has_engram_seed = false;
        let mut vision_inputs: Vec<VisionStepInput> = Vec::new();
        let mut mrope_positions: Vec<[i32; 3]> = Vec::new();
        let mut has_mrope = false;
        let mut restore_gdn_copies = Vec::new();
        let mut save_gdn_copies = Vec::new();
        let mut pinned_restore_hashes = Vec::new();
        let mut pending_gdn_saves = Vec::new();
        let mut ngram_prefix_seeds = Vec::new();
        let mut seqs = Vec::new();
        let mut block_tables_tmp: Vec<Vec<i32>> = Vec::new();

        let mut remaining_budget = budget;
        let mut max_q_len = 0i32;
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;
        let use_mtp = self.mtp_steps > 0;
        let (tail_reserve, hold_tails) = self.pp_prefill_tail_reserve(budget);
        if hold_tails {
            let any_parked = self.running.iter().any(|s| {
                s.is_prefilling()
                    && s.req.prompt_tokens.len().saturating_sub(s.prompt_processed) <= tail_reserve
            });
            if any_parked {
                self.policy.note_pp_tail_hold();
            }
        } else {
            self.policy.clear_pp_tail_hold();
        }

        // Single stage keeps admission order only while every prompt left fits in the budget.
        // Past that, FIFO let one long cold prompt take every chunk while short and cached prompts
        // waited behind it, so the step goes by Aging-SRPT as in PP mode. FCFS keeps FIFO.
        let prefill_left: usize = self
            .running
            .iter()
            .filter(|s| s.is_prefilling())
            .map(|s| s.req.prompt_tokens.len().saturating_sub(s.prompt_processed))
            .sum();
        let prefill_order = super::policy::order_prefill_indices(
            &self.running,
            std::time::Instant::now(),
            hold_tails
                || (self.policy.pp_stages() <= 1 && prefill_left <= remaining_budget)
                || self.policy.schedule_policy() == super::SchedulePolicy::Fcfs,
        );
        for idx in prefill_order {
            if !self.running[idx].is_prefilling() || remaining_budget == 0 {
                continue;
            }
            let seq_id = self.running[idx].req.id;
            let start = self.running[idx].prompt_processed;
            let prompt_len = self.running[idx].req.prompt_tokens.len();
            let left = prompt_len - start;
            let eff_left = if hold_tails {
                left.saturating_sub(tail_reserve)
            } else {
                left
            };
            if eff_left == 0 {
                continue;
            }
            let chunk = self.choose_prefill_chunk(idx, eff_left, remaining_budget);
            if !self.can_ensure_kv(seq_id, start, chunk) {
                continue;
            }

            let slots = match self.ensure_kv_slots(seq_id, start, chunk) {
                Ok(s) => s,
                Err(_) => continue,
            };

            let end = start + chunk;
            let produces_output = end == prompt_len;
            let generated_prefix = if produces_output && self.running[idx].req.token_mask.is_some()
            {
                self.detok_states
                    .get(&seq_id)
                    .map(|d| d.decoded_text.clone())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            {
                let seq = &mut self.running[idx];
                let seq_step_base = token_ids.len();
                if !has_mrope && seq.req.mrope_positions.is_some() {
                    has_mrope = true;
                    mrope_positions = positions[..seq_step_base]
                        .iter()
                        .map(|&p| [p, p, p])
                        .collect();
                }
                vision_prefix::collect_chunk_vision_inputs(
                    &seq.req.vision_images,
                    start,
                    end,
                    seq_step_base,
                    &mut vision_inputs,
                );
                let chunk_mrope = if has_mrope {
                    vision_prefix::slice_chunk_mrope_positions(
                        seq.req.mrope_positions.as_deref(),
                        start,
                        end,
                    )
                } else {
                    None
                };
                for (tok_off, &tok) in seq.req.prompt_tokens[start..end].iter().enumerate() {
                    let pos_idx = start + tok_off;
                    let pos_i32 = pos_idx as i32;
                    token_ids.push(tok);
                    positions.push(pos_i32);
                    if has_mrope {
                        let coord = chunk_mrope
                            .as_ref()
                            .and_then(|mp| mp.get(tok_off).copied())
                            .unwrap_or([pos_i32, pos_i32, pos_i32]);
                        mrope_positions.push(coord);
                    }
                    if use_mtp {
                        let next_pos = pos_idx + 1;
                        if next_pos < prompt_len {
                            mtp_shifted_tokens.push(seq.req.prompt_tokens[next_pos]);
                        } else {
                            // Final prompt token: patched with sampled t_L inside mtp_prefill_sync!
                            mtp_shifted_tokens.push(0);
                        }
                    }
                }
                seq.kv_len = end;
                slot_mapping.extend_from_slice(&slots);

                let total_kv = end as i32;
                seq_lens.push(total_kv);
                query_start_loc.push(token_ids.len() as i32);
                logit_token_indices.push((token_ids.len() - 1) as i32);
                state_slots.push(seq.gdn_slot);
                if let Some((src_prefix_slot, pin_hash)) = seq.pending_gdn_restore.take() {
                    restore_gdn_copies.push((src_prefix_slot, seq.gdn_slot));
                    pinned_restore_hashes.push(pin_hash);
                    seq.needs_gdn_reset = false;
                } else if seq.needs_gdn_reset {
                    reset_state_slots.push(seq.gdn_slot);
                    seq.needs_gdn_reset = false;
                }
                if use_mtp {
                    mtp_seq_slots.push(seq.mtp_slot);
                    mtp_produces_output.push(produces_output && seq.mtp_slot >= 0);
                    if seq.needs_ngram_prefix_seed {
                        seq.needs_ngram_prefix_seed = false;
                        if seq.mtp_slot >= 0 && start > 0 {
                            let seed_start = start.saturating_sub(super::NGRAM_PREFIX_SEED_WINDOW);
                            ngram_prefix_seeds.push((
                                seq.mtp_slot,
                                seq.req.prompt_tokens[seed_start..start].to_vec(),
                            ));
                        }
                    }
                }

                max_q_len = max_q_len.max(chunk as i32);
                max_kv_len = max_kv_len.max(total_kv);
                remaining_budget -= chunk;

                let mut seed3 = [-1i32; 3];
                if start > 0 {
                    has_engram_seed = true;
                    for lag in 1..=3usize {
                        if start >= lag {
                            seed3[3 - lag] = seq.req.prompt_tokens[start - lag];
                        }
                    }
                }
                engram_prefix_seeds.push(seed3);
                let token_mask = if produces_output {
                    seq.req.token_mask.clone()
                } else {
                    None
                };
                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: chunk,
                    produces_output,
                    sampling: seq.req.sampling.clone(),
                    token_mask,
                    generated_prefix,
                    jump_forward_tokens: Vec::new(),
                    cancel: seq.req.cancel.clone(),
                });
            }

            self.maybe_plan_gdn_save(idx, end, &mut save_gdn_copies, &mut pending_gdn_saves);
            let bt = self.kv_pool.block_table(seq_id).unwrap_or(&[]).to_vec();
            max_blocks = max_blocks.max(bt.len());
            block_tables_tmp.push(bt);
        }

        if seqs.is_empty() {
            return None;
        }

        // Intermediate prefill chunks emit no token; skip LM head, sampling, and mid-chunk sync.
        if seqs.iter().all(|s| !s.produces_output) {
            logit_token_indices.clear();
        }

        let num_seqs = seqs.len();
        let block_table = pack_block_tables(&block_tables_tmp, max_blocks);
        let penalty_csr = self.build_penalty_csr_for_seqs(&seqs);
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);

        Some(ScheduledStep {
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: token_ids.len() as i32,
                num_seqs: num_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices,
                max_q_len,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens,
                mtp_seq_slots,
                mtp_produces_output,
                engram_prefix_seeds: if has_engram_seed {
                    engram_prefix_seeds
                } else {
                    Vec::new()
                },
                vision_inputs,
                mrope_positions: if has_mrope {
                    Some(mrope_positions)
                } else {
                    None
                },
                rope_pos_deltas: Vec::new(),
            },
            seqs,
            penalty_csr,
            restore_gdn_copies,
            save_gdn_copies,
            released_gdn_slots: self.take_released_gdn_slots(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            pinned_restore_hashes,
            pending_gdn_saves,
            ngram_prefix_seeds,
        })
    }

    /// Queries grammar-constrained decode sequences for deterministic Jump-Forward spans
    /// (`forced_tokens.len() >= 2`) and batches them into a single pure multi-token forward pass
    /// (`is_pure_decode = false`), updating KV/GDN/MTP state in 1 pass instead of `L` decode steps.
    pub(super) fn build_jump_forward_step(&mut self) -> Option<ScheduledStep> {
        if !self.allow_jump_forward {
            return None;
        }
        let mut candidates: Vec<(usize, Vec<i32>)> = Vec::new();
        let mut remaining_budget = self.prefill_chunk;

        for idx in 0..self.running.len() {
            if remaining_budget < 2 {
                break;
            }
            let seq = &self.running[idx];
            if seq.is_prefilling() || seq.req.sampling.logprobs || seq.req.sampling.top_logprobs > 0
            {
                continue;
            }
            let Some(ref mask) = seq.req.token_mask else {
                continue;
            };
            let rem_gen = seq
                .req
                .sampling
                .max_tokens
                .saturating_sub(seq.generated_tokens.len());
            let rem_ctx = self.max_context.saturating_sub(seq.all_tokens.len());
            let cap = rem_gen.min(rem_ctx).min(remaining_budget);
            if cap < 2 {
                continue;
            }
            let decoded_prefix = self
                .detok_states
                .get(&seq.req.id)
                .map(|d| d.decoded_text.as_str())
                .unwrap_or("");
            let raw = mask.forced_tokens(decoded_prefix, self.vocab_size);
            if raw.len() < 2 {
                continue;
            }
            let mut forced = Vec::with_capacity(raw.len().min(cap));
            for tok in raw.into_iter().take(cap) {
                if tok < 0 || (tok as usize) >= self.vocab_size {
                    break;
                }
                let is_stop = self.eos_token_ids.contains(&tok)
                    || seq.req.sampling.stop_token_ids.contains(&tok);
                forced.push(tok);
                if is_stop {
                    break;
                }
            }
            if forced.len() >= 2 && self.can_ensure_kv(seq.req.id, seq.kv_len, forced.len()) {
                remaining_budget -= forced.len();
                candidates.push((idx, forced));
            }
        }

        if candidates.is_empty() {
            return None;
        }

        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut slot_mapping = Vec::new();
        let mut seq_lens = Vec::new();
        let mut query_start_loc = vec![0i32];
        let mut state_slots = Vec::new();
        let mut logit_token_indices = Vec::new();
        let mut mtp_shifted_tokens = Vec::new();
        let mut mtp_seq_slots = Vec::new();
        let mut mtp_produces_output = Vec::new();
        let mut engram_prefix_seeds = Vec::new();
        let mut has_engram_seed = false;
        let mut rope_pos_deltas = Vec::with_capacity(candidates.len());
        let mut has_rope_delta = false;
        let mut seqs = Vec::with_capacity(candidates.len());
        let mut block_tables_tmp: Vec<Vec<i32>> = Vec::with_capacity(candidates.len());

        let mut max_q_len = 0i32;
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;
        let use_mtp = self.mtp_steps > 0;

        for (idx, forced) in candidates {
            let seq_id = self.running[idx].req.id;
            let start_pos = self.running[idx].kv_len;
            let chunk = forced.len();
            let slots = match self.ensure_kv_slots(seq_id, start_pos, chunk) {
                Ok(s) => s,
                Err(_) => continue,
            };
            {
                let seq = &mut self.running[idx];
                let last_tok = *seq
                    .generated_tokens
                    .last()
                    .unwrap_or(seq.req.prompt_tokens.last().unwrap_or(&0));
                let forced_last = forced[chunk - 1];

                let delta = seq.req.mrope_position_delta;
                let pos_bias = if self.uses_physical_kv_positions {
                    if delta != 0 {
                        has_rope_delta = true;
                    }
                    rope_pos_deltas.push(delta);
                    0
                } else {
                    delta
                };

                // Feed [last_tok, forced[0], ..., forced[L-2]] in 1 batched forward pass;
                // ForcedSingleTokenMask(forced[L-1]) locks the final logit to forced[L-1].
                token_ids.push(last_tok);
                positions.push(((start_pos as i32) + pos_bias).max(0));
                for (off, &ftok) in forced[..chunk - 1].iter().enumerate() {
                    token_ids.push(ftok);
                    positions.push((((start_pos + 1 + off) as i32) + pos_bias).max(0));
                }
                if use_mtp {
                    mtp_shifted_tokens.extend_from_slice(&forced[..chunk - 1]);
                    mtp_shifted_tokens.push(0);
                    let jf_mtp_active = seq.mtp_ready && seq.mtp_slot >= 0;
                    mtp_seq_slots.push(if jf_mtp_active { seq.mtp_slot } else { -1 });
                    mtp_produces_output.push(jf_mtp_active);
                }

                let end_pos = start_pos + chunk;
                seq.kv_len = end_pos;
                slot_mapping.extend_from_slice(&slots);
                let total_kv = end_pos as i32;
                seq_lens.push(total_kv);
                query_start_loc.push(token_ids.len() as i32);
                logit_token_indices.push((token_ids.len() - 1) as i32);
                state_slots.push(seq.gdn_slot);
                max_q_len = max_q_len.max(chunk as i32);
                max_kv_len = max_kv_len.max(total_kv);

                let mut seed3 = [-1i32; 3];
                if start_pos > 0 {
                    has_engram_seed = true;
                    for lag in 1..=3usize {
                        if let Some(p) = start_pos.checked_sub(lag)
                            && let Some(&prev_tok) = seq.all_tokens.get(p)
                        {
                            seed3[3 - lag] = prev_tok;
                        }
                    }
                }
                engram_prefix_seeds.push(seed3);

                let jf_sampling = SamplingParams {
                    temperature: 0.0,
                    max_tokens: seq.req.sampling.max_tokens,
                    stop_token_ids: seq.req.sampling.stop_token_ids.clone(),
                    stop_strings: seq.req.sampling.stop_strings.clone(),
                    seed: seq.req.sampling.seed,
                    logprobs: seq.req.sampling.logprobs,
                    top_logprobs: seq.req.sampling.top_logprobs,
                    ..SamplingParams::default()
                };
                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: chunk,
                    produces_output: true,
                    sampling: jf_sampling,
                    token_mask: Some(Arc::new(ForcedSingleTokenMask(forced_last))),
                    generated_prefix: String::new(),
                    jump_forward_tokens: forced,
                    cancel: seq.req.cancel.clone(),
                });
            }

            let bt = self.kv_pool.block_table(seq_id).unwrap_or(&[]).to_vec();
            max_blocks = max_blocks.max(bt.len());
            block_tables_tmp.push(bt);
        }

        if seqs.is_empty() {
            return None;
        }

        let num_seqs = seqs.len();
        let block_table = pack_block_tables(&block_tables_tmp, max_blocks);
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);
        Some(ScheduledStep {
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: token_ids.len() as i32,
                num_seqs: num_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: Vec::new(),
                logit_token_indices,
                max_q_len,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens,
                mtp_seq_slots,
                mtp_produces_output,
                engram_prefix_seeds: if has_engram_seed {
                    engram_prefix_seeds
                } else {
                    Vec::new()
                },
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: if has_rope_delta {
                    rope_pos_deltas
                } else {
                    Vec::new()
                },
            },
            seqs,
            penalty_csr: None,
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            released_gdn_slots: self.take_released_gdn_slots(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            pinned_restore_hashes: Vec::new(),
            pending_gdn_saves: Vec::new(),
            ngram_prefix_seeds: Vec::new(),
        })
    }

    /// Preempts `self.running[idx]` back to the front of `self.waiting`, freeing its KV blocks,
    /// GDN slot, and MTP slot while preserving any tokens already generated.
    pub(super) fn preempt_running_at(&mut self, idx: usize) {
        if idx >= self.running.len() {
            return;
        }
        let victim = self.running.remove(idx);
        self.policy.record_preemption();
        warn!(
            seq_id = victim.req.id,
            "KV pressure: preempting sequence back to waiting queue"
        );
        if let Some((_, pin_hash)) = victim.pending_gdn_restore {
            self.unpin_hybrid_hash(pin_hash);
        }
        self.kv_pool.free_sequence(victim.req.id);
        self.adaptive_spec.remove_seq(victim.req.id);
        self.release_gdn_slot(victim.gdn_slot);
        self.release_mtp_slot(victim.mtp_slot);
        let mut req = victim.req;
        req.prompt_tokens = victim.all_tokens;
        let cycle = self.enqueue_seq;
        self.enqueue_seq += 1;
        self.waiting.push_front(WaitingRequest {
            req,
            enqueued_at_cycle: cycle,
            enqueued_at: Instant::now(),
            wait_steps: self.lpm_max_wait_steps,
            bypassed_by_long: false,
            preempted_generated_tokens: victim.generated_tokens,
        });
    }

    /// Gracefully terminates a sole running sequence when even 1 additional KV block cannot be
    /// allocated from the entire GPU KV pool (prevents infinite stall until HTTP 504 timeout).
    pub(super) fn finish_sequence_kv_exhausted(&mut self, idx: usize) {
        if idx >= self.running.len() {
            return;
        }
        let victim = self.running.remove(idx);
        let seq_id = victim.req.id;
        warn!(
            seq_id,
            kv_len = victim.kv_len,
            free_blocks = self.kv_pool.free_blocks(),
            total_blocks = self.kv_pool.total_blocks(),
            "KV pool exhausted for sole running sequence; finishing with FinishReason::Length"
        );
        if let Some((_, pin_hash)) = victim.pending_gdn_restore {
            self.unpin_hybrid_hash(pin_hash);
        }
        self.kv_pool.free_sequence(seq_id);
        self.adaptive_spec.remove_seq(seq_id);
        self.release_gdn_slot(victim.gdn_slot);
        self.release_mtp_slot(victim.mtp_slot);
        let (prompt_tokens, cached_tokens, text_delta) = self.detok_states.remove(&seq_id).map_or(
            (victim.req.prompt_tokens.len(), 0, String::new()),
            |d| {
                let tail = d.decoded_text[d.emitted_len..].to_string();
                (d.prompt_len, d.cached_tokens, tail)
            },
        );
        let _ = victim.req.tx.send(TokenOutput {
            token_id: -1,
            text_delta,
            finish_reason: Some(FinishReason::Length),
            prompt_tokens,
            cached_tokens,
            completion_tokens: victim.generated_tokens.len(),
            logprob_info: None,
            matched_stop: None,
        });
    }

    pub(super) fn make_decode_space(&mut self) -> Option<()> {
        // Ensure aggregate KV block demand fits; preempt newest running sequence under OOM pressure.
        while self.running.len() > 1 {
            let total_extra_blocks: usize = self
                .running
                .iter()
                .map(|s| self.extra_kv_blocks_needed(s.req.id, s.kv_len, 1))
                .sum();
            if total_extra_blocks <= self.kv_pool.free_blocks() {
                break;
            }
            let last_idx = self.running.len() - 1;
            self.preempt_running_at(last_idx);
        }
        if self.running.len() == 1 {
            let need =
                self.extra_kv_blocks_needed(self.running[0].req.id, self.running[0].kv_len, 1);
            if need > self.kv_pool.free_blocks() {
                self.finish_sequence_kv_exhausted(0);
                return None;
            }
        }

        Some(())
    }

    pub(super) fn build_decode_step(&mut self, rows: &[usize]) -> Option<ScheduledStep> {
        let num_seqs = rows.len();
        let mut token_ids = Vec::with_capacity(num_seqs);
        let mut positions = Vec::with_capacity(num_seqs);
        let mut slot_mapping = Vec::with_capacity(num_seqs);
        let mut seq_lens = Vec::with_capacity(num_seqs);
        let mut query_start_loc = Vec::with_capacity(num_seqs + 1);
        let mut state_slots = Vec::with_capacity(num_seqs);
        let mut logit_token_indices = Vec::with_capacity(num_seqs);
        let mut rope_pos_deltas = Vec::with_capacity(num_seqs);
        let mut has_rope_delta = false;
        let mut seqs = Vec::with_capacity(num_seqs);

        query_start_loc.push(0);
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;

        for &idx in rows {
            let seq_id = self.running[idx].req.id;
            let pos = self.running[idx].kv_len;
            let slots = match self.ensure_kv_slots(seq_id, pos, 1) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let generated_prefix = if self.running[idx].req.token_mask.is_some() {
                self.detok_states
                    .get(&seq_id)
                    .map(|d| d.decoded_text.clone())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            {
                let seq = &mut self.running[idx];
                seq.kv_len = pos + 1;
                // Standard 1-token decode advances target KV without updating MTP KV.
                seq.mtp_ready = false;

                let last_tok = *seq
                    .generated_tokens
                    .last()
                    .unwrap_or(seq.req.prompt_tokens.last().unwrap_or(&0));
                let total_kv = seq.kv_len as i32;

                let delta = seq.req.mrope_position_delta;
                let rope_pos = if self.uses_physical_kv_positions {
                    if delta != 0 {
                        has_rope_delta = true;
                    }
                    rope_pos_deltas.push(delta);
                    pos as i32
                } else {
                    ((pos as i32) + delta).max(0)
                };

                token_ids.push(last_tok);
                positions.push(rope_pos);
                slot_mapping.push(slots[0]);
                seq_lens.push(total_kv);
                query_start_loc.push((seqs.len() + 1) as i32);
                logit_token_indices.push(seqs.len() as i32);
                state_slots.push(seq.gdn_slot);
                max_kv_len = max_kv_len.max(total_kv);

                seqs.push(ScheduledSeqMeta {
                    seq_id,
                    seed: crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    ),
                    lora_slot: seq.req.lora_adapter.as_ref().map_or(-1, |a| a.slot_id()),
                    chunk_tokens: 1,
                    produces_output: true,
                    sampling: seq.req.sampling.clone(),
                    token_mask: seq.req.token_mask.clone(),
                    generated_prefix,
                    jump_forward_tokens: Vec::new(),
                    cancel: seq.req.cancel.clone(),
                });
            }

            if let Some(bt) = self.kv_pool.block_table(seq_id) {
                max_blocks = max_blocks.max(bt.len());
            }
        }

        if seqs.is_empty() {
            return None;
        }

        let actual_seqs = seqs.len();
        let mut block_table = vec![-1i32; actual_seqs * max_blocks];
        for (row, meta) in seqs.iter().enumerate() {
            if let Some(bt) = self.kv_pool.block_table(meta.seq_id) {
                block_table[row * max_blocks..row * max_blocks + bt.len()].copy_from_slice(bt);
            }
        }
        let penalty_csr = self.build_penalty_csr_for_seqs(&seqs);
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);

        Some(ScheduledStep {
            input: StepInput {
                lora_adapter_ids: super::adapter_ids(&seqs),
                num_tokens: actual_seqs as i32,
                num_seqs: actual_seqs as i32,
                token_ids,
                positions,
                slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: Vec::new(),
                logit_token_indices,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: if has_rope_delta {
                    rope_pos_deltas
                } else {
                    Vec::new()
                },
            },
            seqs,
            penalty_csr,
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            released_gdn_slots: self.take_released_gdn_slots(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            pinned_restore_hashes: Vec::new(),
            pending_gdn_saves: Vec::new(),
            ngram_prefix_seeds: Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "batch_logit_tests.rs"]
mod logit_tests;
