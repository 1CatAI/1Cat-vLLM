// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Disaggregated PD Scheduler Handoff (Prefill Hold & Decode Exact-Parity Reserve/Activate).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use onecat_kv::PrefixKey;
#[cfg(test)]
use tokenizers::Tokenizer;
use tokio::sync::oneshot;
use tracing::warn;

use crate::request::{GenerateRequest, TokenLogprobInfo, VisionImageInput};
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::{SeqDetokState, emit_deferred_token};
use super::vision_prefix::{commit_kv_prefix, image_spans};
use super::{ActiveSequence, ContinuousScheduler};

/// Metadata returned by a Prefill cluster once prefill completes and its KV + state slot are held.
#[derive(Debug, Clone)]
pub struct PdPrefillReady {
    pub xfer_id: u64,
    pub first_token: i32,
    pub first_logprob: Option<TokenLogprobInfo>,
    pub initial_drafts: Option<[i32; 5]>,
    pub has_dspark_ctx: bool,
    pub prefill_cached_tokens: usize,
    pub total_blocks: usize,
    pub block_parities: Vec<u8>,
}

/// Internal record held on the Prefill scheduler while Decode pulls KV blocks & slot state via IB.
pub(crate) struct HeldPrefillEntry {
    pub(crate) seq_id: u64,
    pub(crate) state_slot: i32,
    pub(crate) block_table: Vec<i32>,
    pub(crate) held_at: Instant,
    pub(crate) in_flight_send: bool,
}

/// Pending prefill registration waiting for its final prefill step to finish.
pub(crate) struct PendingPdPrefill {
    pub(crate) xfer_id: u64,
    pub(crate) ready_tx: oneshot::Sender<Result<PdPrefillReady>>,
}

/// Newly held prefill waiting for `pp_coordinator_loop` to attach DSpark-5 initial drafts & notify.
pub struct PdNewlyHeld {
    pub xfer_id: u64,
    pub state_slot: i32,
    pub first_token: i32,
    pub first_logprob: Option<TokenLogprobInfo>,
    pub prefill_cached_tokens: usize,
    pub total_blocks: usize,
    pub block_parities: Vec<u8>,
    pub ready_tx: oneshot::Sender<Result<PdPrefillReady>>,
}

/// Parameters to reserve Decode KV blocks & a recurrent state slot before IB RDMA recv.
pub struct PdDecodeReserveSpec {
    pub seq_id: u64,
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    pub lora_hash: u64,
    pub src_parities: Vec<u8>,
}

/// Exact-parity Decode reservation handed to `PdClusterTransport::transfer_kv_and_slot`.
#[derive(Debug, Clone)]
pub struct PdDecodeReservation {
    pub seq_id: u64,
    pub state_slot: i32,
    pub cached_blocks: usize,
    pub cached_tokens: usize,
    pub delta_block_ids: Vec<i32>,
    pub all_block_ids: Vec<i32>,
}

/// Result of attempting a Decode-side PD reservation (separating transient backpressure from fatal).
#[derive(Debug)]
pub enum PdReserveOutcome {
    Reserved(PdDecodeReservation),
    Busy(String),
    Fatal(String),
}

/// Parameters to promote a reserved + IB-transferred Decode sequence into active Decode execution.
pub struct PdActivateDecodeSpec {
    pub seq_id: u64,
    pub req: GenerateRequest,
    pub first_token: i32,
    pub first_logprob: Option<TokenLogprobInfo>,
    pub initial_drafts: Option<[i32; 5]>,
    pub prefill_cached_tokens: usize,
}

/// `(state_slot, decode_pos, first_token, initial_drafts)` injected into `PpCoordinator` after PD activation.
pub type PdDraftInject = (i32, i32, i32, [i32; 5]);

/// In-flight Decode reservation tracked until either `pd_activate_decode` or `pd_abort_decode_reserve`.
pub(crate) struct ReservedPdDecode {
    pub(crate) state_slot: i32,
    pub(crate) cached_tokens: usize,
}

impl ContinuousScheduler {
    /// Disables local prefill prefix reuse (used on `PdRole::Decode` when `hybrid_cache` is absent
    /// so any rare local fallback prefill starts cleanly from `pos = 0` while `UnifiedRadixCache`
    /// remains 100% active for PD delta-KV skips and decode-token caching).
    pub fn with_disable_local_prefill_prefix_reuse(mut self, disable: bool) -> Self {
        self.disable_local_prefill_prefix_reuse = disable;
        self
    }

    /// Read-only peek of how many leading full prompt blocks are resident in `UnifiedRadixCache`
    /// (called on `PdRole::Decode` before dispatching remote prefill so zero Decode slots are held).
    pub fn pd_peek_prefix_blocks(
        &self,
        prompt_tokens: &[i32],
        vision_images: &[VisionImageInput],
        lora_hash: u64,
    ) -> usize {
        if !self.allow_prefix_reuse {
            return 0;
        }
        self.match_req_prefix_blocks(prompt_tokens, vision_images, lora_hash)
    }

    /// Enqueues a Prefill-only request whose `state_slot` and KV block table are held upon
    /// completion instead of being freed immediately.
    pub fn pd_enqueue_prefill(
        &mut self,
        xfer_id: u64,
        req: GenerateRequest,
        ready_tx: oneshot::Sender<Result<PdPrefillReady>>,
    ) {
        let seq_id = req.id;
        let prompt_len = req.prompt_tokens.len();
        if prompt_len == 0 || req.sampling.max_tokens == 0 {
            let _ = ready_tx.send(Err(anyhow::anyhow!(
                "PD prefill requires non-empty prompt and max_tokens >= 1"
            )));
            return;
        }
        let before = self.waiting.len();
        self.pd_pending_holds
            .insert(seq_id, PendingPdPrefill { xfer_id, ready_tx });
        self.enqueue(req);
        if self.waiting.len() == before {
            self.fail_pending_pd_hold(
                seq_id,
                "prefill prompt exceeded max_context or total GPU KV capacity",
            );
        }
    }

    pub(super) fn fail_pending_pd_hold(&mut self, seq_id: u64, reason: &str) {
        if let Some(pending) = self.pd_pending_holds.remove(&seq_id) {
            let _ = pending
                .ready_tx
                .send(Err(anyhow::anyhow!("PD prefill aborted: {reason}")));
        }
    }

    /// Intercepts finished sequences in `free_finished_seqs`: if `seq` is a live PD prefill
    /// request that produced its first token, keeps `gdn_slot` & `kv_pool` pinned and moves it into
    /// `pd_held_prefills`, returning `None`. Otherwise returns `Some(seq)` for normal teardown.
    pub(super) fn try_hold_finished_prefill(
        &mut self,
        seq: ActiveSequence,
    ) -> Option<ActiveSequence> {
        let seq_id = seq.req.id;
        let Some(pending) = self.pd_pending_holds.remove(&seq_id) else {
            return Some(seq);
        };
        if seq.req.cancel.is_cancelled() || seq.generated_tokens.is_empty() {
            let _ = pending.ready_tx.send(Err(anyhow::anyhow!(
                "PD prefill cancelled before first token"
            )));
            return Some(seq);
        }

        let dcp = self.kv_pool.dcp_size().max(1);
        let block_table = self.kv_pool.block_table(seq_id).unwrap_or(&[]).to_vec();
        let total_blocks = seq
            .req
            .prompt_tokens
            .len()
            .div_ceil(self.kv_pool.block_size().max(1));
        if block_table.len() < total_blocks {
            let _ = pending.ready_tx.send(Err(anyhow::anyhow!(
                "PD prefill block_table length {} < total_blocks {}",
                block_table.len(),
                total_blocks
            )));
            return Some(seq);
        }
        let held_blocks = block_table[..total_blocks].to_vec();
        let block_parities: Vec<u8> = held_blocks
            .iter()
            .map(|&bid| ((bid.max(0) as usize) % dcp) as u8)
            .collect();
        let cached_tokens = self
            .detok_states
            .remove(&seq_id)
            .map_or(0, |d| d.cached_tokens);
        let first_token = seq.generated_tokens[0];
        let first_logprob = seq.last_logprob.clone();

        if let Some((_, pin_hash)) = seq.pending_gdn_restore {
            self.unpin_hybrid_hash(pin_hash);
        }
        self.release_mtp_slot(seq.mtp_slot);
        self.adaptive_spec.remove_seq(seq_id);
        self.promote_prefix_leader_followers(seq_id);

        let xfer_id = pending.xfer_id;
        let state_slot = seq.gdn_slot;
        self.pd_held_prefills.insert(
            xfer_id,
            HeldPrefillEntry {
                seq_id,
                state_slot,
                block_table: held_blocks,
                held_at: Instant::now(),
                in_flight_send: false,
            },
        );
        self.pd_newly_held.push(PdNewlyHeld {
            xfer_id,
            state_slot,
            first_token,
            first_logprob,
            prefill_cached_tokens: cached_tokens,
            total_blocks,
            block_parities,
            ready_tx: pending.ready_tx,
        });
        None
    }

    /// Drains newly completed PD prefill holds so the PP coordinator can attach DSpark-5 initial
    /// drafts from `spec_slots[state_slot]` and notify awaiting HTTP handlers.
    pub fn take_newly_held_prefills(&mut self) -> Vec<PdNewlyHeld> {
        std::mem::take(&mut self.pd_newly_held)
    }

    /// Returns `true` when `slot` currently belongs to a held Prefill or reserved Decode sequence
    /// and MUST NOT be cleared on `PpCoordinator`.
    #[inline]
    pub fn is_pd_protected_slot(&self, slot: i32) -> bool {
        if slot < 0 {
            return false;
        }
        self.pd_held_prefills.values().any(|e| e.state_slot == slot)
            || self
                .pd_reserved_decodes
                .values()
                .any(|e| e.state_slot == slot)
    }

    /// Looks up `(state_slot, block_table)` for a held Prefill sequence and marks it
    /// `in_flight_send = true` so the safety TTL reaper never races with an active IB RDMA Send.
    pub fn pd_begin_held_prefill_send(&mut self, xfer_id: u64) -> Option<(i32, Vec<i32>)> {
        let entry = self.pd_held_prefills.get_mut(&xfer_id)?;
        if entry.in_flight_send {
            return None;
        }
        entry.in_flight_send = true;
        Some((entry.state_slot, entry.block_table.clone()))
    }

    /// Read-only inspection of `(state_slot, block_table)` for a held Prefill sequence.
    pub fn pd_get_held_prefill(&self, xfer_id: u64) -> Option<(i32, Vec<i32>)> {
        self.pd_held_prefills
            .get(&xfer_id)
            .map(|e| (e.state_slot, e.block_table.clone()))
    }

    /// Releases a held Prefill's `state_slot` and unpins its KV sequence (leaving committed prompt
    /// blocks hot in Prefill's `UnifiedRadixCache` and `HybridPrefixCache`).
    pub fn pd_release_held_prefill(&mut self, xfer_id: u64) -> bool {
        let Some(entry) = self.pd_held_prefills.remove(&xfer_id) else {
            return false;
        };
        self.kv_pool.free_sequence(entry.seq_id);
        self.release_gdn_slot(entry.state_slot);
        true
    }

    /// Safety TTL reaper for abandoned Prefill holds (skips entries actively executing IB Send).
    pub fn pd_expire_stale_holds(&mut self, max_age: Duration) -> usize {
        let now = Instant::now();
        let expired: Vec<u64> = self
            .pd_held_prefills
            .iter()
            .filter(|(_, e)| {
                !e.in_flight_send && now.saturating_duration_since(e.held_at) >= max_age
            })
            .map(|(&id, _)| id)
            .collect();
        for xfer_id in &expired {
            warn!(xfer_id, "expiring stale PD held prefill after TTL");
            let _ = self.pd_release_held_prefill(*xfer_id);
        }
        expired.len()
    }

    #[inline]
    pub fn pd_held_count(&self) -> usize {
        self.pd_held_prefills.len()
    }

    #[inline]
    pub fn pd_reserved_count(&self) -> usize {
        self.pd_reserved_decodes.len()
    }

    /// Reserves a Decode `state_slot` and exact-DCP-parity delta KV blocks for an incoming remote
    /// Prefill sequence, reusing any locally cached prefix blocks in Decode's `UnifiedRadixCache`.
    pub fn pd_reserve_decode(&mut self, spec: PdDecodeReserveSpec) -> PdReserveOutcome {
        let prompt_len = spec.prompt_tokens.len();
        if prompt_len == 0 {
            return PdReserveOutcome::Fatal("empty prompt_tokens in pd_reserve_decode".to_string());
        }
        if prompt_len >= self.max_context {
            return PdReserveOutcome::Fatal(format!(
                "prompt length {prompt_len} exceeds Decode max_context {}",
                self.max_context
            ));
        }
        let bs = self.kv_pool.block_size().max(1);
        let total_blocks = prompt_len.div_ceil(bs);
        if total_blocks > self.kv_pool.total_blocks() {
            return PdReserveOutcome::Fatal(format!(
                "prompt blocks {total_blocks} exceed Decode KV capacity {}",
                self.kv_pool.total_blocks()
            ));
        }
        if self.running.len() + self.pd_reserved_decodes.len() >= self.max_concurrency {
            return PdReserveOutcome::Busy("Decode max_concurrency saturated".to_string());
        }
        let Some(state_slot) = self.free_gdn_slots.pop_front() else {
            return PdReserveOutcome::Busy("Decode state slots saturated".to_string());
        };

        let prefix_key = if self.allow_prefix_reuse && prompt_len > bs {
            let max_match = (prompt_len - 1) / bs;
            if spec.vision_images.is_empty() {
                PrefixKey::from_tokens_for_lora(
                    &spec.prompt_tokens[..max_match * bs],
                    bs,
                    spec.lora_hash,
                )
            } else {
                let spans = image_spans(&spec.vision_images);
                PrefixKey::from_tokens_with_images_for_lora(
                    &spec.prompt_tokens[..max_match * bs],
                    &spans,
                    bs,
                    spec.lora_hash,
                )
            }
        } else {
            PrefixKey::default()
        };

        let res = match self.kv_pool.reserve_remote_sequence_with_key(
            spec.seq_id,
            prompt_len,
            &prefix_key,
            &spec.src_parities,
            spec.lora_hash,
        ) {
            Ok(r) => r,
            Err(e) => {
                self.free_gdn_slots.push_back(state_slot);
                let msg = e.to_string();
                return if msg.contains("exhausted") {
                    PdReserveOutcome::Busy(msg)
                } else {
                    PdReserveOutcome::Fatal(msg)
                };
            }
        };

        self.pd_reserved_decodes.insert(
            spec.seq_id,
            ReservedPdDecode {
                state_slot,
                cached_tokens: res.cached_tokens,
            },
        );
        PdReserveOutcome::Reserved(PdDecodeReservation {
            seq_id: spec.seq_id,
            state_slot,
            cached_blocks: res.cached_blocks,
            cached_tokens: res.cached_tokens,
            delta_block_ids: res.delta_block_ids,
            all_block_ids: res.all_block_ids,
        })
    }

    /// Aborts a pending Decode reservation if IB RDMA transfer fails or the client disconnects.
    pub fn pd_abort_decode_reserve(&mut self, seq_id: u64) {
        if let Some(res) = self.pd_reserved_decodes.remove(&seq_id) {
            self.kv_pool.free_sequence(seq_id);
            self.release_gdn_slot(res.state_slot);
        }
    }

    /// Promotes a reserved + IB-transferred Decode sequence into active continuous Decode:
    /// 1. Commits all full prompt blocks into Decode's `UnifiedRadixCache` for future delta skips.
    /// 2. Emits `first_token` (applying stop-string & EOS/max_tokens checks).
    /// 3. Seeds `needs_engram_seed = true` and `needs_penalty_seed = has_penalties_or_bias()`.
    /// 4. Returns `Some((state_slot, decode_pos, first_token, initial_drafts))` when DSpark-5
    ///    initial drafts should be injected into `PpCoordinator` for immediate Step-1 verify!
    pub fn pd_activate_decode<T: TokenizerDecode + ?Sized>(
        &mut self,
        spec: PdActivateDecodeSpec,
        tokenizer: &T,
    ) -> Result<Option<PdDraftInject>> {
        let Some(reserved) = self.pd_reserved_decodes.remove(&spec.seq_id) else {
            bail!("missing PD Decode reservation for seq {}", spec.seq_id);
        };
        let state_slot = reserved.state_slot;
        let prompt_len = spec.req.prompt_tokens.len();

        if spec.req.cancel.is_cancelled() || spec.req.tx.is_closed() {
            self.kv_pool.free_sequence(spec.seq_id);
            self.release_gdn_slot(state_slot);
            return Ok(None);
        }

        // Commit all received full prompt KV blocks into Decode's UnifiedRadixCache!
        commit_kv_prefix(
            &mut self.kv_pool,
            spec.seq_id,
            &spec.req.prompt_tokens,
            prompt_len,
            &spec.req.vision_images,
        );
        self.prefix_cache_lookups = self.prefix_cache_lookups.saturating_add(1);
        self.prefix_cache_total_prompt_tokens = self
            .prefix_cache_total_prompt_tokens
            .saturating_add(prompt_len as u64);
        if reserved.cached_tokens > 0 {
            self.prefix_cache_hits = self.prefix_cache_hits.saturating_add(1);
            self.prefix_cache_hit_tokens = self
                .prefix_cache_hit_tokens
                .saturating_add(reserved.cached_tokens as u64);
        }

        let mut penalty_counts = HashMap::new();
        let has_penalties = spec.req.sampling.has_penalties_or_bias();
        if has_penalties {
            for &t in &spec.req.prompt_tokens {
                if t >= 0 {
                    penalty_counts.entry(t).or_insert(0i32);
                }
            }
        }
        let all_tokens = spec.req.prompt_tokens.clone();
        let reported_cached = spec.prefill_cached_tokens;
        let mut detok = SeqDetokState::new(
            prompt_len,
            reported_cached,
            spec.req.sampling.stop_strings.clone(),
            spec.req.tx.clone(),
        );
        let now = Instant::now();
        let decode_pos = if self.uses_physical_kv_positions {
            prompt_len as i32
        } else {
            ((prompt_len as i32) + spec.req.mrope_position_delta).max(0)
        };
        // PD-imported sequences have no local waiting history; stamp a fresh arrival cycle so
        // `(priority, arrival_cycle)` ordering stays well-defined if they are preempted later.
        let arrival_cycle = self.enqueue_seq;
        self.enqueue_seq += 1;
        let mut seq = ActiveSequence {
            req: spec.req,
            gdn_slot: state_slot,
            mtp_slot: -1,
            needs_gdn_reset: false,
            needs_engram_seed: true,
            needs_penalty_seed: has_penalties,
            needs_ngram_prefix_seed: false,
            pending_gdn_restore: None,
            restored_prefix_hash: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            split_checkpoints: Vec::new(),
            prompt_processed: prompt_len,
            initial_uncached_tokens: prompt_len.saturating_sub(reserved.cached_tokens),
            admitted_at: now,
            arrival_cycle,
            last_token_at: Some(now),
            kv_len: prompt_len,
            mtp_ready: false,
            generated_tokens: Vec::new(),
            all_tokens,
            penalty_counts,
            last_logprob: spec.first_logprob.clone(),
        };

        let item = Self::stage_token_for_seq(
            &mut seq,
            spec.first_token,
            spec.first_logprob,
            &self.eos_token_ids,
            self.max_context,
        );
        let finished = emit_deferred_token(&mut detok, &item, tokenizer);
        if finished {
            self.kv_pool.free_sequence(spec.seq_id);
            self.release_gdn_slot(state_slot);
            return Ok(None);
        }

        self.detok_states.insert(spec.seq_id, detok);
        self.running.push(seq);
        Ok(spec
            .initial_drafts
            .map(|drafts| (state_slot, decode_pos, spec.first_token, drafts)))
    }

    pub(super) fn abort_all_pd_state(&mut self) -> usize {
        let mut aborted = 0usize;
        for (_, pending) in self.pd_pending_holds.drain() {
            let _ = pending
                .ready_tx
                .send(Err(anyhow::anyhow!("engine shutting down")));
            aborted += 1;
        }
        for newly in self.pd_newly_held.drain(..) {
            let _ = newly
                .ready_tx
                .send(Err(anyhow::anyhow!("engine shutting down")));
            aborted += 1;
        }
        let held_ids: Vec<u64> = self.pd_held_prefills.keys().copied().collect();
        for xfer_id in held_ids {
            let _ = self.pd_release_held_prefill(xfer_id);
            aborted += 1;
        }
        let res_ids: Vec<u64> = self.pd_reserved_decodes.keys().copied().collect();
        for seq_id in res_ids {
            self.pd_abort_decode_reserve(seq_id);
            aborted += 1;
        }
        aborted
    }
}

/// Extracts and clears a one-shot Engram prefix tail seed (`[all_tokens[pos-3..pos]]`) for a
/// freshly imported PD Decode sequence on its first Decode step.
#[inline]
pub(super) fn take_pd_decode_engram_seed(seq: &mut ActiveSequence, pos: usize) -> ([i32; 3], bool) {
    let mut seed3 = [-1i32; 3];
    if !seq.needs_engram_seed {
        return (seed3, false);
    }
    seq.needs_engram_seed = false;
    if pos == 0 {
        return (seed3, false);
    }
    for lag in 1..=3usize {
        if let Some(p) = pos.checked_sub(lag)
            && let Some(&prev_tok) = seq.all_tokens.get(p)
        {
            seed3[3 - lag] = prev_tok;
        }
    }
    let active = seed3.iter().any(|&t| t >= 0);
    (seed3, active)
}

/// Single-token deterministic bitmask used during Jump-Forward multi-token ingest so the GPU
/// samples exact `forced.last()` at the final position (keeping MTP/DFlash2 sync bit-exact).
pub(super) struct ForcedSingleTokenMask(pub(super) i32);

impl crate::request::TokenMaskProvider for ForcedSingleTokenMask {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::{CancellationToken, SamplingParams, TokenOutput};
    use crate::scheduler::ScheduledWork;
    use onecat_kv::PagedKvPool;
    use tokio::sync::mpsc;

    fn dummy_tokenizer() -> Tokenizer {
        let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn make_req(
        id: u64,
        prompt_tokens: Vec<i32>,
        max_tokens: usize,
        rep_pen: f32,
    ) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens,
                    repetition_penalty: rep_pen,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                priority: 0,
                cancel: CancellationToken::new(),
                tx,
            },
            rx,
        )
    }

    #[test]
    fn pd_prefill_hold_and_decode_activate_end_to_end_with_engram_and_penalty_seeds() {
        let tok = dummy_tokenizer();
        // Prefill scheduler (DCP=4, block_size=4)
        let p_kv = PagedKvPool::new(32, 4, true).with_dcp_size(4);
        let mut p_sched = ContinuousScheduler::new(p_kv, 4, 4, 64, 256, true, 0, 0, vec![63]);

        // Decode scheduler (DCP=4, block_size=4)
        let d_kv = PagedKvPool::new(32, 4, true).with_dcp_size(4);
        let mut d_sched = ContinuousScheduler::new(d_kv, 4, 4, 64, 256, true, 0, 0, vec![63])
            .with_disable_local_prefill_prefix_reuse(true);

        let prompt: Vec<i32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; // 10 tok -> 3 blocks
        let (p_req, _p_rx) = make_req(1, prompt.clone(), 1, 1.0);
        let (ready_tx, _ready_rx) = oneshot::channel();
        p_sched.pd_enqueue_prefill(777, p_req, ready_tx);

        let ScheduledWork::Standard(p_step) = p_sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        let _ = p_sched.commit_step(&p_step, &[20], &tok);

        // Prefill finished: slot & KV MUST be held, NOT released!
        let newly = p_sched.take_newly_held_prefills();
        assert_eq!(newly.len(), 1);
        assert_eq!(newly[0].xfer_id, 777);
        assert_eq!(newly[0].first_token, 20);
        assert_eq!(newly[0].total_blocks, 3);
        assert_eq!(newly[0].block_parities.len(), 3);
        assert!(p_sched.is_pd_protected_slot(newly[0].state_slot));
        assert!(p_sched.pd_get_held_prefill(777).is_some());

        // Decode reserves with exact DCP parities!
        let PdReserveOutcome::Reserved(res) = d_sched.pd_reserve_decode(PdDecodeReserveSpec {
            seq_id: 500,
            prompt_tokens: prompt.clone(),
            vision_images: Vec::new(),
            lora_hash: 0,
            src_parities: newly[0].block_parities.clone(),
        }) else {
            panic!("expected Reserved");
        };
        assert_eq!(res.cached_blocks, 0);
        assert_eq!(res.delta_block_ids.len(), 3);
        for (&bid, &p) in res.all_block_ids.iter().zip(newly[0].block_parities.iter()) {
            assert_eq!((bid as usize) % 4, p as usize);
        }

        // Release Prefill hold after transfer
        assert!(p_sched.pd_release_held_prefill(777));
        assert!(!p_sched.is_pd_protected_slot(newly[0].state_slot));

        // Activate Decode with repetition_penalty > 1.0 and DSpark initial drafts!
        let (d_req, mut d_rx) = make_req(500, prompt.clone(), 8, 1.15);
        let inj = d_sched
            .pd_activate_decode(
                PdActivateDecodeSpec {
                    seq_id: 500,
                    req: d_req,
                    first_token: 20,
                    first_logprob: None,
                    initial_drafts: Some([21, 22, 23, 24, 25]),
                    prefill_cached_tokens: 0,
                },
                &tok,
            )
            .unwrap();
        assert_eq!(inj, Some((res.state_slot, 10, 20, [21, 22, 23, 24, 25])));

        // First token emitted immediately to client!
        let first_out = d_rx.try_recv().unwrap();
        assert_eq!(first_out.token_id, 20);
        assert_eq!(first_out.completion_tokens, 1);

        // First Decode step MUST carry engram_prefix_seeds=[17, 18, 19] AND needs_penalty_seed=true!
        let ScheduledWork::Standard(d_step1) = d_sched.schedule_next().unwrap() else {
            panic!("expected decode step 1");
        };
        assert!(d_step1.input.is_pure_decode);
        assert_eq!(d_step1.input.token_ids, vec![20]);
        assert_eq!(d_step1.input.positions, vec![10]);
        assert_eq!(d_step1.input.engram_prefix_seeds, vec![[17, 18, 19]]);
        assert!(d_step1.seqs[0].needs_penalty_seed);
        assert!(d_step1.penalty_csr.is_some());
        let _ = d_sched.commit_step(&d_step1, &[21], &tok);

        // Second Decode step MUST clear both one-shot seeds!
        let ScheduledWork::Standard(d_step2) = d_sched.schedule_next().unwrap() else {
            panic!("expected decode step 2");
        };
        assert!(d_step2.input.engram_prefix_seeds.is_empty());
        assert!(!d_step2.seqs[0].needs_penalty_seed);

        // Second turn on Decode hits the 2 full cached blocks (8 tokens) in UnifiedRadixCache!
        let mut prompt2 = prompt[..8].to_vec();
        prompt2.extend([30, 31, 32, 33, 34]); // 13 tokens -> 4 blocks (2 cached + 2 delta)
        assert_eq!(d_sched.pd_peek_prefix_blocks(&prompt2, &[], 0), 2);
        let parities2 = vec![
            newly[0].block_parities[0],
            newly[0].block_parities[1],
            2u8,
            1u8,
        ];
        let PdReserveOutcome::Reserved(res2) = d_sched.pd_reserve_decode(PdDecodeReserveSpec {
            seq_id: 501,
            prompt_tokens: prompt2,
            vision_images: Vec::new(),
            lora_hash: 0,
            src_parities: parities2,
        }) else {
            panic!("expected turn-2 Reserved");
        };
        assert_eq!(res2.cached_blocks, 2);
        assert_eq!(res2.cached_tokens, 8);
        assert_eq!(res2.delta_block_ids.len(), 2);
        assert_eq!((res2.delta_block_ids[0] as usize) % 4, 2);
        assert_eq!((res2.delta_block_ids[1] as usize) % 4, 1);
        d_sched.pd_abort_decode_reserve(501);
    }
}
