// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Continuous Cross-Chunk PP4 Prefill Pipelining (Single & Multi-Request).

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, PP_ASYNC_MAX_TOKENS};
use onecat_models::{StepInput, VisionStepInput};

use crate::request::TokenLogprobInfo;

use super::coordinator::PpCoordinator;
use super::wire::{
    PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK, STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    STEP_MODE_STANDARD, StageStepReply, TAG_STEP, TAG_TOKENS, read_frame, write_frame,
};

struct PrefillSubChunk {
    seq_idx: usize,
    range: std::ops::Range<usize>,
    is_seq_first: bool,
    is_seq_last: bool,
    emits_output: bool,
}

impl PpCoordinator {
    /// Drains all outstanding intermediate `STEP_MODE_PREFILL_DSPARK_CTX_ONLY` replies from
    /// the final PP stage so TCP framing, KV slots, and GPU streams stay 100% synchronized
    /// across prefill -> decode / reset / slot-release / shutdown transitions.
    pub(super) fn drain_in_flight_prefill(&mut self) -> Result<()> {
        if self.in_flight_prefill_replies == 0 {
            self.in_flight_prefill_slots.clear();
            return Ok(());
        }
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        while self.in_flight_prefill_replies > 0 {
            let (tag, reply) = read_frame(last_sock)
                .context("failed draining in-flight pipelined prefill reply")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS draining prefill reply, got tag {tag}");
            }
            let _ = StageStepReply::decode(&reply)?;
            self.in_flight_prefill_replies -= 1;
        }
        self.in_flight_prefill_slots.clear();
        Ok(())
    }

    /// Streams single- or multi-request prefill steps as `<= PP_ASYNC_MAX_TOKENS` (4096-tok)
    /// contiguous causal micro-chunks across all PP stages simultaneously:
    /// - Full `<= 4096`-tok multi-chunk or multi-request steps stay intact (amortizing 384-expert
    ///   MXFP4 MoE weight reads 4x and hitting `BM=64` TensorCore tiles!), keeping up to
    ///   `pp_size + 1` frames continuously in flight with ZERO inter-chunk fill/drain bubble.
    /// - Standalone short prompts (`num_seqs == 1`, `is_output_step`, `2048..=4096` tok, no prior
    ///   in-flight stream) split across `pp_size` stages (`512..1024` tok) for low single-req TTFT.
    /// - Output-producing chunks drain all in-flight replies and reassemble exact per-sequence
    ///   tokens, DSpark drafts, and logprobs.
    pub(super) fn run_pipelined_prefill(
        &mut self,
        step: &PpStepWire,
        use_dspark: bool,
    ) -> Result<StageStepReply> {
        let num_seqs = step.input.num_seqs as usize;
        let total_tokens = step.input.num_tokens as usize;
        let is_output_step = !step.input.logit_token_indices.is_empty();
        let max_chunk = PP_ASYNC_MAX_TOKENS.max(256);
        let max_in_flight = (self.pp_size + 1).max(2);

        // Fast path: stream an entire `<= max_chunk` (up to 4096-tok) step intact without
        // fragmenting multi-seq batches or 4096-tok chunks into 1024-tok pieces (4x fewer
        // 384-expert MoE weight reads + BM=64 TensorCore prefill + full async IB overlap!).
        let standalone_short_single = num_seqs == 1
            && is_output_step
            && self.in_flight_prefill_replies == 0
            && total_tokens >= 2048;
        let can_stream_whole = total_tokens <= max_chunk
            && !standalone_short_single
            && (!is_output_step || step.input.logit_token_indices.len() == num_seqs);
        if can_stream_whole {
            while self.in_flight_prefill_replies >= max_in_flight {
                let last_sock = self
                    .peer_streams
                    .last_mut()
                    .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
                let (tag, reply) =
                    read_frame(last_sock).context("failed reading pipelined prefill TAG_TOKENS")?;
                if tag != TAG_TOKENS {
                    bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
                }
                let _ = StageStepReply::decode(&reply)?;
                self.in_flight_prefill_replies -= 1;
            }
            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) =
                self.take_maintenance();
            let prefix_deltas = self.take_prefix_deltas();
            let mode = if !is_output_step {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            } else if use_dspark {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_STANDARD
            };
            let frame = Arc::new(PpWireFrame {
                step: step.clone(),
                mode,
                micro_batch_id: 0,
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
                        "failed sending streamed prefill chunk to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
            if !is_output_step {
                self.in_flight_prefill_replies += 1;
                for &slot in &step.input.state_slots {
                    if !self.in_flight_prefill_slots.contains(&slot) {
                        self.in_flight_prefill_slots.push(slot);
                    }
                }
                return Ok(StageStepReply::Standard {
                    tokens: vec![0i32; num_seqs],
                    logprobs: Vec::new(),
                });
            }
            self.drain_in_flight_prefill()?;
            let last_sock = self
                .peer_streams
                .last_mut()
                .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
            let (tag, reply) = read_frame(last_sock)
                .context("failed reading final streamed prefill TAG_TOKENS")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            return StageStepReply::decode(&reply);
        }

        let mut plan: Vec<PrefillSubChunk> = Vec::new();
        for s_idx in 0..num_seqs {
            let seq_start = step.input.query_start_loc[s_idx] as usize;
            let seq_end = step.input.query_start_loc[s_idx + 1] as usize;
            let seq_len = seq_end.saturating_sub(seq_start);
            if seq_len == 0 {
                continue;
            }
            let chunk_size = if standalone_short_single {
                let nc = self.pp_size.min(seq_len / 512).max(2);
                seq_len.div_ceil(nc).min(1024)
            } else {
                max_chunk
            };
            let mut pos = seq_start;
            let mut first = true;
            while pos < seq_end {
                let end = (pos + chunk_size).min(seq_end);
                let last = end == seq_end;
                plan.push(PrefillSubChunk {
                    seq_idx: s_idx,
                    range: pos..end,
                    is_seq_first: first,
                    is_seq_last: last,
                    emits_output: last && is_output_step,
                });
                pos = end;
                first = false;
            }
        }

        let mut pending: VecDeque<Option<usize>> =
            VecDeque::with_capacity(self.in_flight_prefill_replies + max_in_flight);
        for _ in 0..self.in_flight_prefill_replies {
            pending.push_back(None);
        }
        self.in_flight_prefill_replies = 0;

        let mut out_tokens = vec![0i32; num_seqs];
        let mut out_drafts = if use_dspark && is_output_step {
            vec![0i32; num_seqs * DSPARK_BLOCK_SIZE]
        } else {
            Vec::new()
        };
        let mut out_logprobs: Vec<Option<TokenLogprobInfo>> = Vec::new();
        let mut has_any_drafts = false;

        let consume_one_reply = |peer_streams: &mut [std::net::TcpStream],
                                 pending: &mut VecDeque<Option<usize>>,
                                 out_tokens: &mut [i32],
                                 out_drafts: &mut [i32],
                                 out_logprobs: &mut Vec<Option<TokenLogprobInfo>>,
                                 has_any_drafts: &mut bool|
         -> Result<()> {
            let expected = pending
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("prefill reply queue underflow"))?;
            let last_sock = peer_streams
                .last_mut()
                .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
            let (tag, reply) =
                read_frame(last_sock).context("failed reading pipelined prefill TAG_TOKENS")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let decoded = StageStepReply::decode(&reply)?;
            if let Some(si) = expected {
                match decoded {
                    StageStepReply::Standard { tokens, logprobs } => {
                        if let Some(&tok) = tokens.first() {
                            out_tokens[si] = tok;
                        }
                        if let Some(lp) = logprobs.into_iter().next().flatten() {
                            if out_logprobs.is_empty() {
                                out_logprobs.resize(out_tokens.len(), None);
                            }
                            out_logprobs[si] = Some(lp);
                        }
                    }
                    StageStepReply::PrefillDspark {
                        tokens,
                        drafts,
                        logprobs,
                    } => {
                        if let Some(&tok) = tokens.first() {
                            out_tokens[si] = tok;
                        }
                        if drafts.len() == DSPARK_BLOCK_SIZE
                            && (si + 1) * DSPARK_BLOCK_SIZE <= out_drafts.len()
                        {
                            out_drafts[si * DSPARK_BLOCK_SIZE..(si + 1) * DSPARK_BLOCK_SIZE]
                                .copy_from_slice(&drafts);
                            *has_any_drafts = true;
                        }
                        if let Some(lp) = logprobs.into_iter().next().flatten() {
                            if out_logprobs.is_empty() {
                                out_logprobs.resize(out_tokens.len(), None);
                            }
                            out_logprobs[si] = Some(lp);
                        }
                    }
                    other => bail!("unexpected reply {other:?} for pipelined prefill output"),
                }
            }
            Ok(())
        };

        let mut maintenance_taken = false;
        let bt_stride = step.input.max_blocks_per_seq as usize;

        for (c_idx, item) in plan.iter().enumerate() {
            while pending.len() >= max_in_flight {
                consume_one_reply(
                    &mut self.peer_streams,
                    &mut pending,
                    &mut out_tokens,
                    &mut out_drafts,
                    &mut out_logprobs,
                    &mut has_any_drafts,
                )?;
            }

            let sub = build_prefill_sub_step(step, item, bt_stride);
            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst, prefix_deltas) =
                if !maintenance_taken {
                    maintenance_taken = true;
                    let (cs, ca, ks, kd) = self.take_maintenance();
                    (cs, ca, ks, kd, self.take_prefix_deltas())
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
                };
            let mode = if !item.emits_output {
                STEP_MODE_PREFILL_DSPARK_CTX_ONLY
            } else if use_dspark {
                STEP_MODE_PREFILL_DSPARK
            } else {
                STEP_MODE_STANDARD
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
                        "failed sending pipelined prefill chunk {c_idx}/{} to PP stage {}",
                        plan.len(),
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
            pending.push_back(item.emits_output.then_some(item.seq_idx));
        }

        if !is_output_step {
            // Keep all `CTX_ONLY` micro-chunks flowing continuously into the next scheduler chunk!
            self.in_flight_prefill_replies = pending.len();
            for &slot in &step.input.state_slots {
                if !self.in_flight_prefill_slots.contains(&slot) {
                    self.in_flight_prefill_slots.push(slot);
                }
            }
            return Ok(StageStepReply::Standard {
                tokens: vec![0i32; num_seqs],
                logprobs: Vec::new(),
            });
        }

        while !pending.is_empty() {
            consume_one_reply(
                &mut self.peer_streams,
                &mut pending,
                &mut out_tokens,
                &mut out_drafts,
                &mut out_logprobs,
                &mut has_any_drafts,
            )?;
        }
        self.in_flight_prefill_slots.clear();

        if use_dspark && has_any_drafts {
            Ok(StageStepReply::PrefillDspark {
                tokens: out_tokens,
                drafts: out_drafts,
                logprobs: out_logprobs,
            })
        } else {
            Ok(StageStepReply::Standard {
                tokens: out_tokens,
                logprobs: out_logprobs,
            })
        }
    }
}

fn build_prefill_sub_step(
    step: &PpStepWire,
    item: &PrefillSubChunk,
    bt_stride: usize,
) -> PpStepWire {
    let s = item.seq_idx;
    let range = &item.range;
    let len = range.end - range.start;
    let last_pos = step.input.positions[range.end - 1];
    let slot = step.input.state_slots[s];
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

    let block_table = if bt_stride > 0 && (s + 1) * bt_stride <= step.input.block_table.len() {
        step.input.block_table[s * bt_stride..(s + 1) * bt_stride].to_vec()
    } else {
        step.input.block_table.clone()
    };
    let reset_state_slots = if item.is_seq_first {
        step.input
            .reset_state_slots
            .iter()
            .copied()
            .filter(|&rs| rs == slot)
            .collect()
    } else {
        Vec::new()
    };
    let engram_prefix_seeds = if item.is_seq_first {
        step.input
            .engram_prefix_seeds
            .get(s)
            .copied()
            .map(|seed| vec![seed])
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let rope_pos_deltas = step
        .input
        .rope_pos_deltas
        .get(s)
        .copied()
        .map(|d| vec![d])
        .unwrap_or_default();
    let restore_state_copies = if item.is_seq_first {
        step.restore_state_copies
            .iter()
            .copied()
            .filter(|&(_, dst)| dst == slot)
            .collect()
    } else {
        Vec::new()
    };
    let save_state_copies = if item.is_seq_last {
        step.save_state_copies
            .iter()
            .copied()
            .filter(|&(src, _)| src == slot)
            .collect()
    } else {
        Vec::new()
    };
    let penalty_history_seeds = if item.emits_output && !step.penalty_history_seeds.is_empty() {
        step.penalty_history_seeds
            .iter()
            .filter(|(s_slot, _)| *s_slot == slot)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };

    let pick_f32 = |v: &[f32], def: f32| -> Vec<f32> {
        if v.is_empty() {
            Vec::new()
        } else {
            vec![v.get(s).copied().unwrap_or(def)]
        }
    };
    let pick_i32 = |v: &[i32], def: i32| -> Vec<i32> {
        if v.is_empty() {
            Vec::new()
        } else {
            vec![v.get(s).copied().unwrap_or(def)]
        }
    };
    let temperatures = pick_f32(&step.temperatures, 0.0);
    let top_ps = pick_f32(&step.top_ps, 1.0);
    let top_ks = pick_i32(&step.top_ks, -1);
    let min_ps = pick_f32(&step.min_ps, 0.0);
    let repetition_penalties = pick_f32(&step.repetition_penalties, 1.0);
    let presence_penalties = pick_f32(&step.presence_penalties, 0.0);
    let frequency_penalties = pick_f32(&step.frequency_penalties, 0.0);
    let logit_bias = if item.emits_output && !step.logit_bias.is_empty() {
        let b = step.logit_bias.get(s).cloned().unwrap_or_default();
        if b.is_empty() { Vec::new() } else { vec![b] }
    } else {
        Vec::new()
    };
    let token_mask_bitmasks = if item.emits_output && !step.token_mask_bitmasks.is_empty() {
        match step.token_mask_bitmasks.get(s).cloned().flatten() {
            Some(m) => vec![Some(m)],
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    let want_logprobs = if item.emits_output && !step.want_logprobs.is_empty() {
        let w = step.want_logprobs.get(s).copied().unwrap_or(false);
        if w { vec![true] } else { Vec::new() }
    } else {
        Vec::new()
    };
    let top_logprobs = if item.emits_output && !step.top_logprobs.is_empty() {
        let k = step.top_logprobs.get(s).copied().unwrap_or(0);
        if k > 0 { vec![k] } else { Vec::new() }
    } else {
        Vec::new()
    };
    let sub_greedy = if step.all_greedy {
        true
    } else {
        temperatures.first().copied().unwrap_or(0.0) <= 0.0
            || top_ks.first().copied().unwrap_or(-1) == 1
    };

    PpStepWire {
        input: StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: step.input.token_ids[range.clone()].to_vec(),
            positions: step.input.positions[range.clone()].to_vec(),
            slot_mapping: Vec::new(),
            block_table,
            max_blocks_per_seq: step.input.max_blocks_per_seq,
            seq_lens: vec![last_pos + 1],
            query_start_loc: vec![0, len as i32],
            state_slots: vec![slot],
            reset_state_slots,
            logit_token_indices: if item.emits_output {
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
            engram_prefix_seeds,
            vision_inputs: chunk_vision_inputs,
            mrope_positions: chunk_mrope,
            rope_pos_deltas,
        },
        graph_bucket: None,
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
        restore_state_copies,
        save_state_copies,
        penalty_history_seeds,
        all_greedy: sub_greedy,
        seeds: vec![step.seeds.get(s).copied().unwrap_or(0)],
        step_offset: step.step_offset,
    }
}
