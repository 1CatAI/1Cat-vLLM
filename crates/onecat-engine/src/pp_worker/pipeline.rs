// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Micro-Batch Pipelining, In-Flight State & Verify Frame Builders.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};
use onecat_models::{StepInput, VisionStepInput};

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, PrefetchedVerifyResult};
use super::coordinator::{PpCoordinator, is_dsv41_eos};
use super::radix_sync::{
    StandardReassembled, plan_micro_batches, reassemble_standard_with_logprobs,
};
use super::wire::{
    PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK, STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    STEP_MODE_STANDARD, StageStepReply, TAG_STEP, TAG_TOKENS, read_frame, write_frame,
};

pub(super) type VerifyReplyTuple = (u32, Vec<i32>, Vec<i32>, Vec<i32>);

impl PpCoordinator {
    pub(super) fn build_decode_subset_step(
        &self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> PpStepWire {
        let n = indices.len();
        let src_stride = base.input.max_blocks_per_seq as usize;
        let mut token_ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut block_table = Vec::with_capacity(n * src_stride);
        let mut seq_lens = Vec::with_capacity(n);
        let mut query_start_loc = Vec::with_capacity(n + 1);
        let mut state_slots = Vec::with_capacity(n);
        let mut logit_token_indices = Vec::with_capacity(n);
        let has_rope_deltas = !base.input.rope_pos_deltas.is_empty();
        let mut rope_pos_deltas = if has_rope_deltas {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let has_masks = base.has_token_masks();
        let has_lp = base.requests_logprobs();
        let mut logit_bias = Vec::new();
        let mut token_mask_bitmasks = Vec::new();
        let mut want_logprobs = Vec::new();
        let mut top_logprobs = Vec::new();
        let pure_greedy = base.is_pure_greedy();
        let mut max_kv_len = 0i32;

        for (k, &orig) in indices.iter().enumerate() {
            token_ids.push(base.input.token_ids[orig]);
            positions.push(base.input.positions[orig]);
            let sl = base.input.seq_lens[orig];
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push(k as i32);
            logit_token_indices.push(k as i32);
            state_slots.push(base.input.state_slots[orig]);
            if has_rope_deltas {
                rope_pos_deltas.push(base.input.rope_pos_deltas.get(orig).copied().unwrap_or(0));
            }
            block_table.extend_from_slice(
                &base.input.block_table[orig * src_stride..(orig + 1) * src_stride],
            );
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig).copied().unwrap_or(0.0));
                repetition_penalties
                    .push(base.repetition_penalties.get(orig).copied().unwrap_or(1.0));
                presence_penalties.push(base.presence_penalties.get(orig).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig).cloned().unwrap_or_default());
            }
            if has_masks {
                token_mask_bitmasks.push(base.token_mask_bitmasks.get(orig).cloned().flatten());
            }
            if has_lp {
                want_logprobs.push(base.want_logprobs.get(orig).copied().unwrap_or(false));
                top_logprobs.push(base.top_logprobs.get(orig).copied().unwrap_or(0));
            }
        }
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        if !token_mask_bitmasks.iter().any(Option::is_some) {
            token_mask_bitmasks.clear();
        }
        if !want_logprobs.iter().any(|&w| w) && !top_logprobs.iter().any(|&k| k > 0) {
            want_logprobs.clear();
            top_logprobs.clear();
        }
        query_start_loc.push(n as i32);
        let graph_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_buckets.iter().copied().find(|&cap| cap >= n)
        } else {
            None
        };
        let sub_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };
        PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: base.input.max_blocks_per_seq,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: if include_resets {
                    base.input.reset_state_slots.clone()
                } else {
                    Vec::new()
                },
                logit_token_indices,
                num_seqs: n as i32,
                num_tokens: n as i32,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas,
            },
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
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            all_greedy: sub_all_greedy,
            seeds: indices.iter().map(|&i| base.seeds[i]).collect(),
            step_offset: base.step_offset,
        }
    }

    /// Runs concurrent decode requests (`C >= 4`, `pp_size > 1`) as
    /// `num_mb = C.min(pp_size.min(4))` balanced pipelined micro-batches across all PP
    /// stages simultaneously, reassembling sampled tokens in strict original sequence order.
    pub(super) fn run_pipelined_standard_decode(
        &mut self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> Result<StandardReassembled> {
        let local_indices: Vec<usize> = (0..indices.len()).collect();
        let slices = plan_micro_batches(&local_indices, self.pp_size);
        let actual_mbs = slices.len();

        // Pipeline: launch micro-batch m+1 on Stage 0 right after sending micro-batch m to Stage 1.
        for slice in &slices {
            let mb_idx = slice.micro_batch_id as usize;
            let orig_subset: Vec<usize> = slice
                .seq_indices
                .iter()
                .map(|&local_i| indices[local_i])
                .collect();
            let sub =
                self.build_decode_subset_step(base, &orig_subset, include_resets && mb_idx == 0);
            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = if mb_idx == 0 {
                self.take_maintenance()
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            let prefix_deltas = if mb_idx == 0 {
                self.take_prefix_deltas()
            } else {
                Vec::new()
            };
            let frame = Arc::new(PpWireFrame {
                step: sub,
                mode: STEP_MODE_STANDARD,
                micro_batch_id: slice.micro_batch_id,
                commit_slots,
                commit_accept_idx,
                kv_copy_src,
                kv_copy_dst,
                prefix_deltas,
            });
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined micro-batch {mb_idx}/{actual_mbs} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        // Collect tagged replies from final PP stage and reassemble in strict original seq order.
        let mut replies = Vec::with_capacity(actual_mbs);
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        for mb_idx in 0..actual_mbs {
            let (tag, reply) = read_frame(last_sock).with_context(|| {
                format!("failed reading pipelined TAG_TOKENS for micro-batch {mb_idx}")
            })?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let (reply_mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
            match decoded {
                StageStepReply::Standard { tokens, logprobs } => {
                    replies.push((reply_mb_id, tokens, logprobs));
                }
                other => bail!("unexpected reply variant {other:?} in pipelined standard decode"),
            }
        }
        reassemble_standard_with_logprobs(indices.len(), &slices, &replies)
    }

    /// Pipelines a single long prefill (`num_seqs == 1`, `num_tokens >= 2048`) as `num_chunks`
    /// contiguous causal micro-chunks across all PP stages simultaneously (`Stage 0` executes
    /// chunk `c+1` while `Stages 1..PP-1` process chunk `c`), cutting PP4 fill/drain bubbles.
    pub(super) fn run_pipelined_prefill(
        &mut self,
        step: &PpStepWire,
        use_dspark: bool,
    ) -> Result<StageStepReply> {
        let total = step.input.num_tokens as usize;
        let num_chunks = self.pp_size.min(total / 1024).max(2);
        let chunk = total.div_ceil(num_chunks);

        let mut ranges = Vec::with_capacity(num_chunks);
        let mut s = 0usize;
        while s < total {
            let e = (s + chunk).min(total);
            ranges.push(s..e);
            s = e;
        }
        let actual_chunks = ranges.len();

        for (c_idx, range) in ranges.iter().enumerate() {
            let len = range.end - range.start;
            let last_pos = step.input.positions[range.end - 1];
            let chunk_mrope = step
                .input
                .mrope_positions
                .as_ref()
                .and_then(|mp| mp.get(range.clone()).map(<[[i32; 3]]>::to_vec));
            let mut chunk_vision_inputs = Vec::new();
            for vi in &step.input.vision_inputs {
                let mut any_in_chunk = false;
                let mut rebased = Vec::with_capacity(vi.step_token_positions.len());
                for &pos in &vi.step_token_positions {
                    if pos >= range.start as i32 && pos < range.end as i32 {
                        rebased.push(pos - range.start as i32);
                        any_in_chunk = true;
                    } else {
                        rebased.push(-1);
                    }
                }
                if any_in_chunk {
                    chunk_vision_inputs.push(VisionStepInput {
                        image: Arc::clone(&vi.image),
                        video_frames: vi.video_frames.clone(),
                        content_hash: vi.content_hash,
                        grid_thw: vi.grid_thw,
                        step_token_positions: rebased,
                    });
                }
            }
            let is_last = c_idx + 1 == actual_chunks;
            let sub = PpStepWire {
                input: StepInput {
                    lora_adapter_ids: Vec::new(),
                    token_ids: step.input.token_ids[range.clone()].to_vec(),
                    positions: step.input.positions[range.clone()].to_vec(),
                    slot_mapping: Vec::new(),
                    block_table: step.input.block_table.clone(),
                    max_blocks_per_seq: step.input.max_blocks_per_seq,
                    seq_lens: vec![last_pos + 1],
                    query_start_loc: vec![0, len as i32],
                    state_slots: step.input.state_slots.clone(),
                    reset_state_slots: if c_idx == 0 {
                        step.input.reset_state_slots.clone()
                    } else {
                        Vec::new()
                    },
                    logit_token_indices: if is_last {
                        vec![(len - 1) as i32]
                    } else {
                        Vec::new()
                    },
                    num_seqs: 1,
                    num_tokens: len as i32,
                    max_q_len: len as i32,
                    max_kv_len: last_pos + 1,
                    is_pure_decode: false,
                    mtp_shifted_tokens: Vec::new(),
                    mtp_seq_slots: Vec::new(),
                    mtp_produces_output: Vec::new(),
                    engram_prefix_seeds: if c_idx == 0 {
                        step.input.engram_prefix_seeds.clone()
                    } else {
                        Vec::new()
                    },
                    vision_inputs: chunk_vision_inputs,
                    mrope_positions: chunk_mrope,
                    rope_pos_deltas: step.input.rope_pos_deltas.clone(),
                },
                graph_bucket: None,
                temperatures: step.temperatures.clone(),
                top_ps: step.top_ps.clone(),
                top_ks: step.top_ks.clone(),
                min_ps: step.min_ps.clone(),
                repetition_penalties: step.repetition_penalties.clone(),
                presence_penalties: step.presence_penalties.clone(),
                frequency_penalties: step.frequency_penalties.clone(),
                logit_bias: if is_last {
                    step.logit_bias.clone()
                } else {
                    Vec::new()
                },
                token_mask_bitmasks: if is_last {
                    step.token_mask_bitmasks.clone()
                } else {
                    Vec::new()
                },
                want_logprobs: if is_last {
                    step.want_logprobs.clone()
                } else {
                    Vec::new()
                },
                top_logprobs: if is_last {
                    step.top_logprobs.clone()
                } else {
                    Vec::new()
                },
                restore_state_copies: if c_idx == 0 {
                    step.restore_state_copies.clone()
                } else {
                    Vec::new()
                },
                save_state_copies: if is_last {
                    step.save_state_copies.clone()
                } else {
                    Vec::new()
                },
                all_greedy: step.all_greedy,
                seeds: step.seeds.clone(),
                step_offset: step.step_offset,
            };

            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = if c_idx == 0 {
                self.take_maintenance()
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            let mode = if !is_last {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            } else if use_dspark {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_STANDARD
            };
            let prefix_deltas = if c_idx == 0 {
                self.take_prefix_deltas()
            } else {
                Vec::new()
            };
            let frame = Arc::new(PpWireFrame {
                step: sub,
                mode,
                micro_batch_id: c_idx as u32,
                commit_slots,
                commit_accept_idx,
                kv_copy_src,
                kv_copy_dst,
                prefix_deltas,
            });
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined prefill chunk {c_idx}/{actual_chunks} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        let mut final_reply = None;
        for c_idx in 0..actual_chunks {
            let (tag, reply) = read_frame(last_sock).with_context(|| {
                format!("failed reading pipelined prefill reply {c_idx}/{actual_chunks}")
            })?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let decoded = StageStepReply::decode(&reply)?;
            if c_idx + 1 == actual_chunks {
                final_reply = Some(decoded);
            }
        }
        final_reply.context("pipelined prefill returned no final reply")
    }

    pub(super) fn send_and_run_stage0(&mut self, frame: Arc<PpWireFrame>) -> Result<()> {
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            write_frame(sock, TAG_STEP, &payload)
                .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1))?;
        }
        let _ = self.stage0_pool.execute_local_step(frame)?;
        Ok(())
    }

    pub(super) fn read_verify_reply(&mut self) -> Result<VerifyReplyTuple> {
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        let (tag, reply) = read_frame(last_sock)
            .context("failed reading DSpark5 verify reply from final stage")?;
        if tag != TAG_TOKENS {
            bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
        }
        let (mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
        match decoded {
            StageStepReply::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                new_drafts,
                ..
            } => Ok((mb_id, accepted_counts, accepted_tokens, new_drafts)),
            other => bail!("unexpected reply {other:?} for DSpark5 verify step"),
        }
    }

    pub(super) fn drain_in_flight(&mut self) -> Result<()> {
        while let Some(mb) = self.in_flight.pop_front() {
            let (reply_mb_id, accepted_counts, accepted_tokens, new_drafts) =
                self.read_verify_reply()?;
            if reply_mb_id != mb.micro_batch_id {
                bail!(
                    "in-flight verify micro_batch_id mismatch: expected {}, got {reply_mb_id}",
                    mb.micro_batch_id
                );
            }
            let vb = mb.seqs.len();
            let verify_k = mb.verify_k.clamp(1, DSPARK_VERIFY_K);
            let mut tok_off = 0usize;
            for (s_idx, seq) in mb.seqs.iter().enumerate() {
                let acc_cnt = (accepted_counts[s_idx] as usize).clamp(1, verify_k);
                let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                tok_off += acc_cnt;

                let drafts_arr = if new_drafts.len() == vb * DSPARK_BLOCK_SIZE {
                    let mut d = [0i32; DSPARK_BLOCK_SIZE];
                    d.copy_from_slice(
                        &new_drafts[s_idx * DSPARK_BLOCK_SIZE..(s_idx + 1) * DSPARK_BLOCK_SIZE],
                    );
                    Some(d)
                } else {
                    None
                };

                if seq.slot >= 0 && (seq.slot as usize) < self.spec_slots.len() {
                    let st = &mut self.spec_slots[seq.slot as usize];
                    st.prune_unreached((seq.pos as usize) + acc_cnt - 1, self.block_size);
                    st.pending_drafts = None;
                    st.prefetched_result = Some(PrefetchedVerifyResult {
                        expected_pos: seq.pos,
                        expected_tok: seq.tok,
                        accepted_tokens: acc_slice.to_vec(),
                        new_drafts: drafts_arr,
                    });
                }
                self.pending_commit_slots.push(seq.slot);
                self.pending_commit_accept_idx.push((acc_cnt - 1) as i32);
            }
        }
        Ok(())
    }

    pub(super) fn in_flight_matches_step(&self, step: &PpStepWire) -> bool {
        let b = step.input.num_seqs as usize;
        if !self.dspark_enabled
            || !step.input.is_pure_decode
            || b > DSPARK_MAX_CONCURRENCY
            || !step.input.reset_state_slots.is_empty()
        {
            return false;
        }
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                let matched = (0..b).any(|i| {
                    step.input.state_slots[i] == seq.slot
                        && step.input.positions[i] == seq.pos
                        && step.input.token_ids[i] == seq.tok
                        && step.top_ks.get(i).copied().unwrap_or(-1) <= 64
                        && step.token_mask_bitmasks.get(i).is_none_or(Option::is_none)
                        && !step.want_logprobs.get(i).copied().unwrap_or(false)
                        && step.top_logprobs.get(i).copied().unwrap_or(0) == 0
                });
                if !matched {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn known_blocks_for_seq(&self, step: &PpStepWire, orig_i: usize) -> Vec<i32> {
        let src_stride = step.input.max_blocks_per_seq as usize;
        let alloc_blks = (step.input.seq_lens[orig_i].max(0) as usize).div_ceil(self.block_size);
        let valid_blks = alloc_blks.min(src_stride);
        step.input.block_table[orig_i * src_stride..orig_i * src_stride + valid_blks].to_vec()
    }

    pub(super) fn can_prelaunch_seq(
        &self,
        slot: i32,
        next_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        known_blocks: &[i32],
    ) -> bool {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return false;
        }
        if acc_slice.iter().any(|&t| is_dsv41_eos(t)) {
            return false;
        }
        let draft_k = verify_k.clamp(1, DSPARK_VERIFY_K).saturating_sub(1);
        if next_pos + (draft_k as i32) >= self.graph_max_kv_len {
            return false;
        }
        let st = &self.spec_slots[slot as usize];
        if st.pending_drafts.is_none() {
            return false;
        }
        st.can_prelaunch_blocks(
            next_pos as usize,
            draft_k,
            self.block_size,
            self.staging_per_slot,
            known_blocks,
        )
    }

    pub(super) fn build_verify_from_specs(
        &mut self,
        base: &PpStepWire,
        specs: &[(usize, i32, i32, i32, Vec<i32>)],
        verify_k: usize,
        reset_state_slots: Vec<i32>,
        step_offset: u64,
    ) -> Result<PpStepWire> {
        let vb = specs.len();
        let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
        let draft_k = vk - 1;
        let total_toks = vb * vk;
        let pure_greedy = base.is_pure_greedy();
        let mut verify_stride = 1usize;
        for (_, _, pos, _, known_blocks) in specs {
            let end_lblk = ((*pos as usize) + draft_k) / self.block_size;
            verify_stride = verify_stride.max(known_blocks.len()).max(end_lblk + 1);
        }

        let mut token_ids = Vec::with_capacity(total_toks);
        let mut positions = Vec::with_capacity(total_toks);
        let mut block_table = vec![0i32; vb * verify_stride];
        let mut seq_lens = Vec::with_capacity(vb);
        let mut query_start_loc = Vec::with_capacity(vb + 1);
        let mut state_slots = Vec::with_capacity(vb);
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let mut logit_bias = Vec::new();
        let mut max_kv_len = 0i32;

        for (s_idx, (orig_i, slot, pos, tok, known_blocks)) in specs.iter().enumerate() {
            let orig_i = *orig_i;
            let slot = *slot;
            let pos = *pos;
            let tok = *tok;
            let (_, _, drafts) = self.spec_slots[slot as usize]
                .pending_drafts
                .take()
                .ok_or_else(|| {
                    anyhow::anyhow!("missing pending_drafts for PP verify spec slot {slot}")
                })?;
            token_ids.push(tok);
            positions.push(pos);
            for (j, &draft) in drafts.iter().enumerate().take(draft_k) {
                token_ids.push(draft);
                positions.push(pos + (j as i32) + 1);
            }
            let sl = pos + (vk as i32);
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push((s_idx * vk) as i32);
            state_slots.push(slot);
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig_i).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig_i).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig_i).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig_i).copied().unwrap_or(0.0));
                repetition_penalties.push(
                    base.repetition_penalties
                        .get(orig_i)
                        .copied()
                        .unwrap_or(1.0),
                );
                presence_penalties
                    .push(base.presence_penalties.get(orig_i).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig_i).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig_i).cloned().unwrap_or_default());
            }

            let dst_row = &mut block_table[s_idx * verify_stride..(s_idx + 1) * verify_stride];
            dst_row[..known_blocks.len()].copy_from_slice(known_blocks);

            // Map every logical block touched by `[pos .. pos + draft_k]` to its real block,
            // an already-live staging block, or a freshly allocated staging block from the ring.
            let start_lblk = (pos as usize) / self.block_size;
            let end_lblk = ((pos as usize) + draft_k) / self.block_size;
            for lblk in start_lblk..=end_lblk {
                let st = &mut self.spec_slots[slot as usize];
                if let Some(sblk) = st.staged_block_for(lblk) {
                    dst_row[lblk] = sblk;
                    continue;
                }
                if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                    dst_row[lblk] = known_blocks[lblk];
                } else {
                    let sblk = st
                        .allocate_staging_block(
                            self.staging_base,
                            slot,
                            self.staging_per_slot,
                            lblk,
                            self.dcp_size,
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "exhausted {} staging blocks for PP verify slot {slot} at lblk {lblk}",
                                self.staging_per_slot
                            )
                        })?;
                    dst_row[lblk] = sblk;
                }
            }
        }
        query_start_loc.push(total_toks as i32);

        let verify_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_verify_shapes
                .iter()
                .filter(|&&(_, cap_vk)| cap_vk == vk)
                .map(|&(cap_vb, _)| cap_vb)
                .filter(|&cap_vb| cap_vb >= vb)
                .min()
        } else {
            None
        };
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        let verify_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };

        Ok(PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: verify_stride as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices: Vec::new(),
                num_seqs: vb as i32,
                num_tokens: total_toks as i32,
                max_q_len: vk as i32,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: verify_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            all_greedy: verify_all_greedy,
            seeds: specs.iter().map(|s| base.seeds[s.0]).collect(),
            step_offset,
        })
    }
}
