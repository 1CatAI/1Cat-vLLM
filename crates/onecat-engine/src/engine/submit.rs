// SPDX-License-Identifier: Apache-2.0
use super::*;

/// Derives HuggingFace `mrope_position_deltas = max_coord + 1 - seq_len` from prompt 3D M-RoPE
/// coordinates for backward-compatible callers of `submit_multimodal_mrope`.
fn derive_mrope_position_delta(positions: &[[i32; 3]]) -> i32 {
    if positions.is_empty() {
        return 0;
    }
    let max_coord = positions
        .iter()
        .flat_map(|p| p.iter().copied())
        .max()
        .unwrap_or(0);
    max_coord + 1 - positions.len() as i32
}

#[inline]
fn is_rejecting_incoming(shared: &SharedState) -> bool {
    shared.sleeping.load(Ordering::Acquire)
        || shared.coordinator_exited.load(Ordering::Acquire)
        || shared.shutdown.load(Ordering::Acquire)
}

/// Enqueues `req` into `shared.incoming` iff the engine is alive and awake.
/// Returns `false` (cancelling and dropping `req` without queueing) when sleeping,
/// shutting down, or after the scheduler coordinator has exited.
pub(super) fn enqueue_if_accepting(shared: &SharedState, req: GenerateRequest) -> bool {
    if is_rejecting_incoming(shared) {
        req.cancel.cancel();
        drop(req);
        return false;
    }
    {
        let mut q = shared.incoming.lock();
        if is_rejecting_incoming(shared) {
            req.cancel.cancel();
            drop(req);
            return false;
        }
        q.push(req);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
        shared.has_incoming.store(true, Ordering::Release);
    }
    shared.wake.notify_one();
    true
}

/// Atomically enqueues all `reqs` under a single `shared.incoming` lock and a single coordinator
/// wakeup iff the engine is alive and awake. Cancels and drops every request when sleeping,
/// shutting down, or after the scheduler coordinator has exited.
pub(super) fn enqueue_batch_if_accepting(shared: &SharedState, reqs: Vec<GenerateRequest>) -> bool {
    if reqs.is_empty() {
        return true;
    }
    if is_rejecting_incoming(shared) {
        for req in reqs {
            req.cancel.cancel();
        }
        return false;
    }
    {
        let mut q = shared.incoming.lock();
        if is_rejecting_incoming(shared) {
            for req in reqs {
                req.cancel.cancel();
            }
            return false;
        }
        q.extend(reqs);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
        shared.has_incoming.store(true, Ordering::Release);
    }
    shared.wake.notify_one();
    true
}

#[inline]
pub(super) fn drain_incoming_fast(shared: &SharedState, scheduler: &mut ContinuousScheduler) {
    if shared.has_incoming.load(Ordering::Acquire) {
        let mut inc = shared.incoming.lock();
        shared.has_incoming.store(false, Ordering::Release);
        shared.incoming_reqs.store(0, Ordering::Release);
        for req in inc.drain(..) {
            scheduler.enqueue(req);
        }
    }
}

#[inline]
pub(super) fn reject_incoming_fast(shared: &SharedState) {
    if shared.has_incoming.load(Ordering::Acquire) {
        let mut inc = shared.incoming.lock();
        shared.has_incoming.store(false, Ordering::Release);
        shared.incoming_reqs.store(0, Ordering::Release);
        inc.clear();
    }
}

/// Per-choice `(sampling, optional_token_mask)` specification for batched prompt submission.
pub type PromptChoiceSpec = (SamplingParams, Option<Arc<dyn TokenMaskProvider>>);

impl OnecatEngine {
    pub fn submit(&self, prompt_tokens: Vec<i32>, sampling: SamplingParams) -> GenerationHandle {
        self.submit_constrained(prompt_tokens, sampling, None)
    }

    /// Atomically submits a batch of text requests under one incoming-queue lock and one
    /// coordinator wakeup so burst arrivals are observed together by the scheduler.
    pub fn submit_batch(&self, items: Vec<(Vec<i32>, SamplingParams)>) -> Vec<GenerationHandle> {
        let mut handles = Vec::with_capacity(items.len());
        if items.is_empty() {
            return handles;
        }
        let rejecting = is_rejecting_incoming(&self.shared);
        let mut reqs = if rejecting {
            Vec::new()
        } else {
            Vec::with_capacity(items.len())
        };
        for (prompt_tokens, sampling) in items {
            let id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            let cancel = CancellationToken::new();
            if rejecting {
                cancel.cancel();
                drop(tx);
            } else {
                reqs.push(GenerateRequest {
                    lora_adapter: None,
                    id,
                    prompt_tokens,
                    vision_images: Vec::new(),
                    mrope_positions: None,
                    mrope_position_delta: 0,
                    sampling,
                    token_mask: None,
                    prefix_leader_id: None,
                    priority: 0,
                    cancel: cancel.clone(),
                    tx,
                });
            }
            handles.push(GenerationHandle::new(id, rx, cancel));
        }
        if !reqs.is_empty() {
            self.enqueue_batch_or_pd(reqs);
        }
        handles
    }

    pub fn submit_constrained(
        &self,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
        token_mask: Option<Arc<dyn TokenMaskProvider>>,
    ) -> GenerationHandle {
        self.submit_multimodal(prompt_tokens, Vec::new(), sampling, token_mask)
    }

    pub fn submit_multimodal(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        sampling: SamplingParams,
        token_mask: Option<Arc<dyn TokenMaskProvider>>,
    ) -> GenerationHandle {
        self.submit_multimodal_mrope(prompt_tokens, vision_images, None, sampling, token_mask)
    }

    pub fn submit_multimodal_mrope(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        mrope_positions: Option<Vec<[i32; 3]>>,
        sampling: SamplingParams,
        token_mask: Option<Arc<dyn TokenMaskProvider>>,
    ) -> GenerationHandle {
        let delta = mrope_positions
            .as_deref()
            .map(derive_mrope_position_delta)
            .unwrap_or(0);
        self.submit_multimodal_mrope_with_delta(
            prompt_tokens,
            vision_images,
            mrope_positions,
            delta,
            sampling,
            token_mask,
        )
    }

    pub fn submit_multimodal_mrope_with_delta(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        mrope_positions: Option<Vec<[i32; 3]>>,
        mrope_position_delta: i32,
        sampling: SamplingParams,
        token_mask: Option<Arc<dyn TokenMaskProvider>>,
    ) -> GenerationHandle {
        self.submit_with_lora(
            prompt_tokens,
            vision_images,
            mrope_positions,
            mrope_position_delta,
            sampling,
            token_mask,
            None,
        )
    }
    /// Returns `true` when every rank (or Stage 0 in PP mode) loaded an executable vision tower.
    #[inline]
    pub fn has_vision_tower(&self) -> bool {
        self.has_vision_tower
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_with_lora(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        mrope_positions: Option<Vec<[i32; 3]>>,
        mrope_position_delta: i32,
        sampling: SamplingParams,
        token_mask: Option<Arc<dyn TokenMaskProvider>>,
        lora_adapter: Option<LoraAdapter>,
    ) -> GenerationHandle {
        let id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        if is_rejecting_incoming(&self.shared)
            || (!vision_images.is_empty() && !self.has_vision_tower)
            || lora_adapter.as_ref().is_some_and(|a| !self.loras.owns(a))
        {
            cancel.cancel();
            drop(tx);
            return GenerationHandle::new(id, rx, cancel);
        }
        let req = GenerateRequest {
            lora_adapter,
            id,
            prompt_tokens,
            vision_images,
            mrope_positions,
            mrope_position_delta,
            sampling,
            token_mask,
            prefix_leader_id: None,
            priority: 0,
            cancel: cancel.clone(),
            tx,
        };
        if let Some(local_req) = self.pd_orchestrator.try_dispatch_decode(req) {
            let _ = enqueue_if_accepting(&self.shared, local_req);
        }
        GenerationHandle::new(id, rx, cancel)
    }

    /// Atomically submits `n >= 1` sibling choices sharing identical prompt, vision, M-RoPE, and
    /// LoRA inputs under one incoming-queue lock and one coordinator wakeup. Choice `0` acts as
    /// the co-prefill leader (`prefix_leader_id: None`), while choices `1..n` carry
    /// `prefix_leader_id: Some(leader_id)` so cold `n > 1` prompts prefill the shared prefix once
    /// and branch read-only into independent tails and sampling seeds. `priority` is the
    /// scheduler precedence (lower = higher priority; only honored under `--schedule-policy
    /// priority`).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_choices_with_lora(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        mrope_positions: Option<Vec<[i32; 3]>>,
        mrope_position_delta: i32,
        lora_adapter: Option<LoraAdapter>,
        priority: i32,
        choices: Vec<PromptChoiceSpec>,
    ) -> Vec<GenerationHandle> {
        let total = choices.len();
        let mut handles = Vec::with_capacity(total);
        if total == 0 {
            return handles;
        }
        let rejecting = is_rejecting_incoming(&self.shared)
            || (!vision_images.is_empty() && !self.has_vision_tower)
            || lora_adapter.as_ref().is_some_and(|a| !self.loras.owns(a));
        if rejecting {
            for _ in choices {
                let id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                let cancel = CancellationToken::new();
                cancel.cancel();
                drop(tx);
                handles.push(GenerationHandle::new(id, rx, cancel));
            }
            return handles;
        }
        let mut reqs = Vec::with_capacity(total);
        build_prompt_choice_reqs_into(
            &self.shared,
            prompt_tokens,
            vision_images,
            mrope_positions,
            mrope_position_delta,
            lora_adapter,
            priority,
            choices,
            &mut reqs,
            &mut handles,
        );
        self.enqueue_batch_or_pd(reqs);
        handles
    }

    /// Atomically submits multiple text prompts (each with `n >= 1` sibling choices) under ONE
    /// `shared.incoming` lock and ONE coordinator wakeup (`RSI-0080`), matching `submit_batch`
    /// atomicity for multi-prompt `/v1/completions` HTTP requests so the coordinator cannot wake
    /// mid-loop and split one client batch across staggered prefill/decode steps. `priority` is
    /// the scheduler precedence for every prompt in the batch (lower = higher priority; only
    /// honored under `--schedule-policy priority`).
    pub fn submit_prompt_batch_with_lora(
        &self,
        prompts: Vec<(Vec<i32>, Vec<PromptChoiceSpec>)>,
        lora_adapter: Option<LoraAdapter>,
        priority: i32,
    ) -> Vec<GenerationHandle> {
        let total: usize = prompts.iter().map(|(_, choices)| choices.len()).sum();
        let mut handles = Vec::with_capacity(total);
        if total == 0 {
            return handles;
        }
        let rejecting = is_rejecting_incoming(&self.shared)
            || lora_adapter.as_ref().is_some_and(|a| !self.loras.owns(a));
        if rejecting {
            for _ in 0..total {
                let id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
                let (tx, rx) = tokio_mpsc::unbounded_channel();
                let cancel = CancellationToken::new();
                cancel.cancel();
                drop(tx);
                handles.push(GenerationHandle::new(id, rx, cancel));
            }
            return handles;
        }
        let mut reqs = Vec::with_capacity(total);
        let prompt_count = prompts.len();
        let mut lora_opt = Some(lora_adapter);
        for (p_idx, (prompt_tokens, choices)) in prompts.into_iter().enumerate() {
            if choices.is_empty() {
                continue;
            }
            let prompt_lora = if p_idx + 1 == prompt_count {
                lora_opt.take().flatten()
            } else {
                lora_opt.clone().flatten()
            };
            build_prompt_choice_reqs_into(
                &self.shared,
                prompt_tokens,
                Vec::new(),
                None,
                0,
                prompt_lora,
                priority,
                choices,
                &mut reqs,
                &mut handles,
            );
        }
        self.enqueue_batch_or_pd(reqs);
        handles
    }

    fn enqueue_batch_or_pd(&self, reqs: Vec<GenerateRequest>) {
        if !self.pd_orchestrator.is_decode_client_active() {
            let _ = enqueue_batch_if_accepting(&self.shared, reqs);
            return;
        }
        let mut local_fallback = Vec::new();
        for req in reqs {
            if let Some(r) = self.pd_orchestrator.try_dispatch_decode(req) {
                local_fallback.push(r);
            }
        }
        if !local_fallback.is_empty() {
            let _ = enqueue_batch_if_accepting(&self.shared, local_fallback);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_prompt_choice_reqs_into(
    shared: &SharedState,
    prompt_tokens: Vec<i32>,
    vision_images: Vec<VisionImageInput>,
    mrope_positions: Option<Vec<[i32; 3]>>,
    mrope_position_delta: i32,
    lora_adapter: Option<LoraAdapter>,
    priority: i32,
    choices: Vec<PromptChoiceSpec>,
    reqs: &mut Vec<GenerateRequest>,
    handles: &mut Vec<GenerationHandle>,
) {
    let total = choices.len();
    let mut leader_id: Option<u64> = None;
    let mut prompt_opt = Some(prompt_tokens);
    let mut vision_opt = Some(vision_images);
    let mut mrope_opt = Some(mrope_positions);
    let mut lora_opt = Some(lora_adapter);
    for (idx, (sampling, token_mask)) in choices.into_iter().enumerate() {
        let id = shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let prefix_leader_id = leader_id;
        if leader_id.is_none() {
            leader_id = Some(id);
        }
        let is_last = idx + 1 == total;
        let (p_toks, v_imgs, m_pos, l_adp) = if is_last {
            (
                prompt_opt.take().unwrap_or_default(),
                vision_opt.take().unwrap_or_default(),
                mrope_opt.take().flatten(),
                lora_opt.take().flatten(),
            )
        } else {
            (
                prompt_opt.clone().unwrap_or_default(),
                vision_opt.clone().unwrap_or_default(),
                mrope_opt.clone().flatten(),
                lora_opt.clone().flatten(),
            )
        };
        reqs.push(GenerateRequest {
            lora_adapter: l_adp,
            id,
            prompt_tokens: p_toks,
            vision_images: v_imgs,
            mrope_positions: m_pos,
            mrope_position_delta,
            sampling,
            token_mask,
            prefix_leader_id,
            priority,
            cancel: cancel.clone(),
            tx,
        });
        handles.push(GenerationHandle::new(id, rx, cancel));
    }
}

/// Builds a CPU-only `StepInput` carrying cached prompt prefixes so `NgramLookupDrafter::observe_prefill`
/// resets each sequence's `mtp_slot` (`positions[start] == 0`) and restores its full prompt history
/// before observing the uncached tail chunk.
pub(crate) fn build_ngram_seed_step(seeds: &[(i32, Vec<i32>)]) -> onecat_models::StepInput {
    let total_tokens: usize = seeds
        .iter()
        .filter(|(slot, toks)| *slot >= 0 && !toks.is_empty())
        .map(|(_, toks)| toks.len())
        .sum();
    let mut token_ids = Vec::with_capacity(total_tokens);
    let mut positions = Vec::with_capacity(total_tokens);
    let mut query_start_loc = Vec::with_capacity(seeds.len() + 1);
    let mut mtp_seq_slots = Vec::with_capacity(seeds.len());
    let mut mtp_produces_output = Vec::with_capacity(seeds.len());
    let mut seq_lens = Vec::with_capacity(seeds.len());
    let mut max_q_len = 0i32;
    query_start_loc.push(0);

    for (slot, toks) in seeds {
        if *slot < 0 || toks.is_empty() {
            continue;
        }
        let len = toks.len();
        token_ids.extend_from_slice(toks);
        positions.extend(0..len as i32);
        query_start_loc.push(token_ids.len() as i32);
        mtp_seq_slots.push(*slot);
        mtp_produces_output.push(false);
        seq_lens.push(len as i32);
        max_q_len = max_q_len.max(len as i32);
    }

    let num_seqs = mtp_seq_slots.len() as i32;
    let num_tokens = token_ids.len() as i32;
    onecat_models::StepInput {
        token_ids,
        positions,
        slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        seq_lens,
        query_start_loc,
        state_slots: Vec::new(),
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs,
        num_tokens,
        max_q_len,
        max_kv_len: max_q_len,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots,
        mtp_produces_output,
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_req(
        id: u64,
        leader: Option<u64>,
    ) -> (
        GenerateRequest,
        tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    ) {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        (
            GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: vec![1, 2, 3, 4],
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams::default(),
                token_mask: None,
                prefix_leader_id: leader,
                priority: 0,
                cancel: CancellationToken::new(),
                tx,
            },
            rx,
        )
    }

    #[test]
    fn enqueue_batch_is_atomic_and_respects_lifecycle_guards() {
        let shared = SharedState::new(EngineStats::default());
        let (r1, _rx1) = test_req(1, None);
        let (r2, _rx2) = test_req(2, Some(1));
        let (r3, _rx3) = test_req(3, Some(1));
        assert!(enqueue_batch_if_accepting(&shared, vec![r1, r2, r3]));
        assert!(shared.has_incoming.load(Ordering::Acquire));
        assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 3);
        {
            let q = shared.incoming.lock();
            assert_eq!(q.len(), 3);
            assert_eq!(q[0].prefix_leader_id, None);
            assert_eq!(q[1].prefix_leader_id, Some(1));
            assert_eq!(q[2].prefix_leader_id, Some(1));
        }

        shared.coordinator_exited.store(true, Ordering::SeqCst);
        let (r4, mut rx4) = test_req(4, None);
        let c4 = r4.cancel.clone();
        assert!(!enqueue_batch_if_accepting(&shared, vec![r4]));
        assert!(c4.is_cancelled());
        assert!(matches!(
            rx4.try_recv(),
            Err(tokio_mpsc::error::TryRecvError::Disconnected)
        ));
        assert_eq!(shared.incoming.lock().len(), 3);
    }

    #[test]
    fn rsi0080_prompt_batch_choice_reqs_enqueue_atomically_in_order_with_per_prompt_leaders() {
        let shared = SharedState::new(EngineStats::default());
        let mut reqs = Vec::new();
        let mut handles = Vec::new();
        let prompts = vec![
            (vec![10, 11], vec![(SamplingParams::default(), None); 2]),
            (vec![20, 21, 22], vec![(SamplingParams::default(), None); 1]),
            (vec![30, 31], vec![(SamplingParams::default(), None); 2]),
        ];
        for (prompt_tokens, choices) in prompts {
            build_prompt_choice_reqs_into(
                &shared,
                prompt_tokens,
                Vec::new(),
                None,
                0,
                None,
                0,
                choices,
                &mut reqs,
                &mut handles,
            );
        }
        assert!(enqueue_batch_if_accepting(&shared, reqs));
        assert_eq!(handles.len(), 5);
        assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 5);
        let q = shared.incoming.lock();
        let summary: Vec<(u64, Vec<i32>, Option<u64>)> = q
            .iter()
            .map(|r| (r.id, r.prompt_tokens.clone(), r.prefix_leader_id))
            .collect();
        assert_eq!(
            summary,
            vec![
                (1, vec![10, 11], None),
                (2, vec![10, 11], Some(1)),
                (3, vec![20, 21, 22], None),
                (4, vec![30, 31], None),
                (5, vec![30, 31], Some(4)),
            ]
        );
    }
}
