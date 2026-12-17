// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — LPM Radix Admission & Sparse Hybrid Recurrent-State Prefix Coordination.

use anyhow::Result;
use onecat_kv::{
    HiCachePrefetchOp, HybridPrefixCache, HybridStateKind, PrefixKey, PrefixL2Match, PrefixMatch,
    SparseCheckpointPolicy,
};

use crate::request::{GenerateRequest, VisionImageInput};

use super::ContinuousScheduler;
use super::hybrid_checkpoint::touch_resident_ancestors;
use super::vision_prefix::{common_multimodal_prefix_len, image_spans};

pub(super) struct AdmittedPrefixPlan {
    pub(super) cached_tokens: usize,
    pub(super) needs_gdn_reset: bool,
    pub(super) pending_gdn_restore: Option<(i32, u64)>,
    pub(super) checkpoint_targets: Vec<usize>,
    pub(super) periodic_checkpoints: Vec<usize>,
    pub(super) split_checkpoints: Vec<usize>,
}

impl ContinuousScheduler {
    /// Enables the bounded L2 CPU host HiCache backing evicted L1 KV blocks & GDN snapshots.
    pub fn with_hicache(mut self, max_bytes: usize, bytes_per_block: usize) -> Self {
        self.enable_hicache(max_bytes, bytes_per_block);
        self
    }

    /// Enables (or disables when `max_bytes == 0`) the L2 CPU host HiCache on this scheduler.
    pub fn enable_hicache(&mut self, max_bytes: usize, bytes_per_block: usize) {
        if self.allow_prefix_reuse && max_bytes > 0 && bytes_per_block > 0 {
            self.kv_pool.enable_hicache(max_bytes, bytes_per_block);
        }
    }

    /// Attaches a GPU state prefix-snapshot checkpoint cache covering dedicated slots
    /// `[slot_start .. slot_start + num_prefix_slots)` disjoint from active slots, and enables
    /// FlashStates Unit Eviction + Orphan-First KV eviction on `PagedKvPool`.
    pub fn with_hybrid_prefix_cache(mut self, slot_start: i32, num_prefix_slots: usize) -> Self {
        if self.allow_prefix_reuse && num_prefix_slots > 0 {
            self.kv_pool.enable_state_unit_eviction();
            self.hybrid_cache = Some(HybridPrefixCache::new_gdn(slot_start, num_prefix_slots));
        }
        self
    }

    /// Configures the anti-starvation aging threshold (in bypass/wait steps) for LPM admission.
    pub fn with_lpm_max_wait_steps(mut self, max_wait_steps: u64) -> Self {
        self.lpm_max_wait_steps = max_wait_steps.max(1);
        self
    }

    /// Configures the V1 sparse recurrent-state checkpoint retention policy.
    pub fn with_sparse_checkpoint_policy(mut self, policy: SparseCheckpointPolicy) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_policy(policy);
        }
        self
    }

    #[inline]
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.prefix_cache_hit_tokens
    }

    #[inline]
    pub fn prefix_cache_total_prompt_tokens(&self) -> u64 {
        self.prefix_cache_total_prompt_tokens
    }

    #[inline]
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
    }

    #[inline]
    pub fn prefix_cache_lookups(&self) -> u64 {
        self.prefix_cache_lookups
    }

    pub(super) fn sync_hybrid_evictions(&mut self) {
        let evicted = self.kv_pool.take_evicted_hashes();
        if evicted.is_empty() {
            return;
        }
        let has_l2 = self.kv_pool.has_hicache();
        if let Some(ref mut hc) = self.hybrid_cache {
            for h in evicted {
                if let Some(removed) = hc.invalidate_hash(h)
                    && has_l2
                {
                    match removed.state {
                        HybridStateKind::GdnSlot(slot) if slot >= 0 => {
                            self.kv_pool
                                .attach_evicted_gdn_snapshot(h, slot as usize, None);
                        }
                        HybridStateKind::CompactBoundary(bytes) => {
                            self.kv_pool.attach_evicted_gdn_snapshot(h, 0, Some(bytes));
                        }
                        _ => {}
                    }
                }
            }
        }
        self.sync_state_unit_evictions(true);
    }

    pub(super) fn unpin_hybrid_hash(&mut self, block_hash: u64) {
        if let Some(ref mut hc) = self.hybrid_cache {
            let _ = hc.unpin(block_hash);
        }
    }

    pub(super) fn peek_resident_with_l2(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> PrefixL2Match {
        if images.is_empty() {
            return self
                .kv_pool
                .peek_prefix_with_l2_for_lora(prompt_tokens, tenant);
        }
        let bs = self.kv_pool.block_size();
        if bs == 0 || prompt_tokens.len() <= bs {
            return PrefixL2Match::default();
        }
        let max_match = (prompt_tokens.len() - 1) / bs;
        let spans = image_spans(images);
        let key = PrefixKey::from_tokens_with_images_for_lora(
            &prompt_tokens[..max_match * bs],
            &spans,
            bs,
            tenant,
        );
        self.kv_pool.peek_prefix_keys_with_l2(key.as_slice())
    }

    fn register_kv_prefix_with_l2<F>(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        max_blocks: usize,
        gdn_dst_slot_for_hash: F,
    ) -> Result<(PrefixMatch, Vec<HiCachePrefetchOp>)>
    where
        F: FnMut(u64) -> Option<usize>,
    {
        let bs = self.kv_pool.block_size();
        let max_match = if max_blocks > 0 && prompt_tokens.len() > bs {
            ((prompt_tokens.len() - 1) / bs).min(max_blocks)
        } else {
            0
        };
        let key = if max_match > 0 {
            if images.is_empty() {
                PrefixKey::from_tokens_for_lora(&prompt_tokens[..max_match * bs], bs, tenant)
            } else {
                let spans = image_spans(images);
                PrefixKey::from_tokens_with_images_for_lora(
                    &prompt_tokens[..max_match * bs],
                    &spans,
                    bs,
                    tenant,
                )
            }
        } else {
            PrefixKey::default()
        };
        self.kv_pool.register_sequence_with_l2_key_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            max_match,
            tenant,
            gdn_dst_slot_for_hash,
        )
    }

    pub(super) fn peek_matched_prefix_blocks(&self, resident: &[u64]) -> usize {
        if resident.is_empty() {
            return 0;
        }
        if let Some(ref hc) = self.hybrid_cache {
            for m in (1..=resident.len()).rev() {
                if hc.contains(resident[m - 1]) {
                    return m;
                }
            }
            0
        } else {
            resident.len()
        }
    }

    /// Returns `(l1_reusable, l2_reusable, total_kv_match)` for SGLang LPM sorting:
    /// L1 GPU hits strictly outrank L2 warm hits, and L2 warm hits strictly outrank cold prompts.
    fn waiting_lpm_score(&self, req: &GenerateRequest) -> (usize, usize, usize) {
        if !self.allow_prefix_reuse || req.prompt_tokens.len() <= self.kv_pool.block_size() {
            return (0, 0, 0);
        }
        if self.kv_pool.has_hicache() {
            let m =
                self.peek_resident_with_l2(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            if self.hybrid_cache.is_some() {
                let l1_reuse = self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks]);
                let l2_reuse = if m.l2_blocks > 0
                    && let Some(l2) = self.kv_pool.hicache()
                {
                    (m.l1_blocks + 1..=m.total_blocks())
                        .rev()
                        .find(|&blocks| l2.has_gdn_snapshot(m.hashes[blocks - 1]))
                        .map_or(0, |blocks| blocks.saturating_sub(m.l1_blocks))
                } else {
                    0
                };
                return (l1_reuse, l2_reuse, m.total_blocks());
            }
            return (m.l1_blocks, m.l2_blocks, m.total_blocks());
        }
        if self.hybrid_cache.is_some() {
            let resident =
                self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            let reusable = self.peek_matched_prefix_blocks(&resident);
            (reusable, 0, resident.len())
        } else {
            let kv_blocks = self.match_req_prefix_blocks(
                &req.prompt_tokens,
                &req.vision_images,
                req.lora_hash(),
            );
            (kv_blocks, 0, kv_blocks)
        }
    }

    /// Selects the next waiting queue index to admit using SGLang LPM priority with L2 HiCache
    /// warm-hit prioritization and anti-starvation aging (`wait_steps >= lpm_max_wait_steps`).
    pub(super) fn select_next_waiting_idx(&self) -> Option<usize> {
        if self.waiting.is_empty() {
            return None;
        }

        // 1. Starvation-protected tier takes strict precedence; hold head-of-line if KV-tight.
        if let Some((idx, entry)) = self
            .waiting
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                !self.is_waiting_on_prefix_leader(w)
                    && !self.should_hold_long_waiting_for_lane(&w.req)
                    && w.wait_steps >= self.lpm_max_wait_steps
            })
            .min_by_key(|(_, w)| w.enqueued_at_cycle)
        {
            return if self.can_admit_request(&entry.req) {
                Some(idx)
            } else {
                None
            };
        }

        // 2. SJF short-request fast-lane: prioritize the oldest KV-admissible short prompt
        //    (<= 256 tokens) once it has waited >= 2 steps or waited while a longer prompt ran.
        if let Some((idx, _)) = self
            .waiting
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                !self.is_waiting_on_prefix_leader(w)
                    && w.req.prompt_tokens.len() <= super::SJF_SHORT_PROMPT_TOKENS
                    && (w.wait_steps >= super::SJF_FAST_LANE_WAIT_STEPS || w.bypassed_by_long)
                    && self.can_admit_request(&w.req)
            })
            .min_by_key(|(_, w)| w.enqueued_at_cycle)
        {
            return Some(idx);
        }

        // 3. Pure FIFO when prefix caching is disabled (zero RadixTree lookups), skipping only
        //    requests explicitly gated on a co-prefill leader or held for the Mini-PD lane.
        if !self.allow_prefix_reuse {
            return self
                .waiting
                .iter()
                .enumerate()
                .find(|(_, w)| {
                    !self.is_waiting_on_prefix_leader(w)
                        && !self.should_hold_long_waiting_for_lane(&w.req)
                })
                .and_then(|(idx, w)| self.can_admit_request(&w.req).then_some(idx));
        }

        // 4. Longest Prefix Match (L1 > L2 warm > cold) among KV-admissible waiting requests,
        //    breaking equal-LPM ties by smaller uncached token count (SGLang LPM + short-uncached
        //    tie-breaker so short cold prompts don't sit behind 180K cold prompts), then FIFO.
        struct LpmCandidate {
            idx: usize,
            score: (usize, usize, usize),
            uncached: usize,
            cycle: u64,
        }
        let bs = self.kv_pool.block_size();
        let mut best: Option<LpmCandidate> = None;
        for (idx, w) in self.waiting.iter().enumerate() {
            if self.is_waiting_on_prefix_leader(w) || !self.can_admit_request(&w.req) {
                continue;
            }
            let score = self.waiting_lpm_score(&w.req);
            let uncached = w
                .req
                .prompt_tokens
                .len()
                .saturating_sub(score.0.saturating_mul(bs));
            let is_better = match &best {
                None => true,
                Some(b) => {
                    score > b.score
                        || (score == b.score
                            && (uncached < b.uncached
                                || (uncached == b.uncached && w.enqueued_at_cycle < b.cycle)))
                }
            };
            if is_better {
                best = Some(LpmCandidate {
                    idx,
                    score,
                    uncached,
                    cycle: w.enqueued_at_cycle,
                });
            }
        }
        best.map(|b| b.idx)
    }

    /// Total unallocated KV blocks still required to finish the remaining prompts of already-admitted
    /// `running` prefilling sequences (Prefill Lane jobs pre-allocate their full prompt blocks at
    /// admission so they are already reflected in `kv_pool.free_blocks()`).
    pub(super) fn pending_running_prefill_blocks(&self) -> usize {
        let bs = self.kv_pool.block_size().max(1);
        self.running
            .iter()
            .filter(|s| s.is_prefilling())
            .map(|s| {
                let needed_total = s.req.prompt_tokens.len().div_ceil(bs);
                let allocated = self.kv_pool.block_table(s.req.id).map_or(0, |bt| bt.len());
                needed_total.saturating_sub(allocated)
            })
            .sum()
    }

    /// Effective free KV blocks available for new admissions after reserving remaining prompt blocks
    /// promised to already-admitted `running` prefillers.
    #[inline]
    pub(super) fn effective_free_kv_blocks(&self) -> usize {
        self.kv_pool
            .free_blocks()
            .saturating_sub(self.pending_running_prefill_blocks())
    }

    /// Checks whether enough free/evictable KV blocks exist to admit a prompt (accounting for
    /// shared/reusable L1 blocks, L2 warm blocks prefetched into L1, and KV already reserved by
    /// active `running` prefillers or `Prefill Lane` jobs).
    /// When the engine is completely idle (`running` and `lane.jobs` empty), allows exact-fit
    /// admission (`free >= required`) so every request accepted by `enqueue()` is guaranteed
    /// admittable. When other sequences are active, requires the candidate's full remaining uncached
    /// prompt to fit inside effective free KV blocks to prevent futile partial prefill + OOM.
    pub(super) fn can_admit_request(&self, req: &GenerateRequest) -> bool {
        if self.should_hold_long_waiting_for_lane(req) {
            return false;
        }
        let bs = self.kv_pool.block_size().max(1);
        let idle = self.running.is_empty() && !self.has_active_lane_jobs();
        let free = self.effective_free_kv_blocks();
        let fits = |avail: usize, required: usize| {
            if idle {
                avail >= required
            } else {
                avail > required
            }
        };
        let demand_tokens = |uncached: usize| {
            if idle {
                uncached.min(self.prefill_chunk)
            } else {
                uncached
            }
        };
        if !self.allow_prefix_reuse {
            let min_blocks = demand_tokens(req.prompt_tokens.len()).div_ceil(bs);
            return fits(free, min_blocks);
        }
        if self.kv_pool.has_hicache() {
            let m =
                self.peek_resident_with_l2(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            let l1_matched = self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks]);
            let newly_pinned = self
                .kv_pool
                .count_unpinned_prefix_blocks(&m.hashes[..l1_matched]);
            let l2_matched = if self.hybrid_cache.is_some() {
                if m.l2_blocks > 0
                    && let Some(l2) = self.kv_pool.hicache()
                {
                    (m.l1_blocks + 1..=m.total_blocks())
                        .rev()
                        .find(|&blocks| l2.has_gdn_snapshot(m.hashes[blocks - 1]))
                        .map_or(0, |blocks| blocks.saturating_sub(m.l1_blocks))
                } else {
                    0
                }
            } else {
                m.l2_blocks
            };
            let reserve = if idle { 1 } else { 2 };
            let effective_l2 = if l2_matched > 0 {
                l2_matched.min(free.saturating_sub(newly_pinned + reserve))
            } else {
                0
            };
            let matched_blocks = l1_matched + effective_l2;
            let uncached = req
                .prompt_tokens
                .len()
                .saturating_sub(matched_blocks.saturating_mul(bs));
            let min_new_blocks = demand_tokens(uncached).div_ceil(bs);
            return fits(free, newly_pinned + effective_l2 + min_new_blocks);
        }
        let resident =
            self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, req.lora_hash());
        let matched_blocks = self.peek_matched_prefix_blocks(&resident);
        let newly_pinned = self
            .kv_pool
            .count_unpinned_prefix_blocks(&resident[..matched_blocks]);
        let uncached = req
            .prompt_tokens
            .len()
            .saturating_sub(matched_blocks.saturating_mul(bs));
        let min_new_blocks = demand_tokens(uncached).div_ceil(bs);
        fits(free, newly_pinned + min_new_blocks)
    }

    /// Detects shared-prefix split boundaries (in token offsets) against BOTH the persistent
    /// RadixTree and currently running peer sequences (catching simultaneous cold-batch splits).
    fn detect_shared_split_boundaries(
        &mut self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Vec<usize> {
        let bs = self.kv_pool.block_size();
        let mut splits = self.detect_kv_split_boundaries(prompt_tokens, images, tenant);
        if bs == 0 || prompt_tokens.len() <= bs {
            return splits;
        }
        // Checkpoint after each vision span on Hybrid GDN models so same-image queries reuse cached vision KV+GDN.
        for img in images {
            let img_end = img.token_offset.saturating_add(img.num_vision_tokens);
            let floor_b = (img_end.min(prompt_tokens.len() - 1) / bs) * bs;
            if floor_b > 0 {
                splits.push(floor_b);
            }
            let ceil_b = img_end.div_ceil(bs) * bs;
            if ceil_b > floor_b && ceil_b < prompt_tokens.len() {
                splits.push(ceil_b);
            }
        }
        let has_hybrid = self.hybrid_cache.is_some();
        for peer in &mut self.running {
            let peer_prompt = &peer.req.prompt_tokens;
            if peer.req.lora_hash() != tenant || peer_prompt.len() <= bs {
                continue;
            }
            let common_toks = common_multimodal_prefix_len(
                peer_prompt,
                &peer.req.vision_images,
                prompt_tokens,
                images,
            );
            let aligned = (common_toks.min(prompt_tokens.len() - 1) / bs) * bs;
            if aligned >= bs.saturating_mul(2) {
                splits.push(aligned);
                if has_hybrid && peer.prompt_processed < aligned && aligned < peer_prompt.len() {
                    if let Ok(p_idx) = peer.periodic_checkpoints.binary_search(&aligned) {
                        peer.periodic_checkpoints.remove(p_idx);
                    }
                    if peer.checkpoint_targets.binary_search(&aligned).is_err() {
                        peer.checkpoint_targets.push(aligned);
                        peer.checkpoint_targets.sort_unstable();
                    }
                    if peer.split_checkpoints.binary_search(&aligned).is_err() {
                        peer.split_checkpoints.push(aligned);
                        peer.split_checkpoints.sort_unstable();
                    }
                }
            }
        }
        self.collect_lane_split_boundaries(prompt_tokens, images, tenant, bs, &mut splits);
        splits.sort_unstable();
        splits.dedup();
        splits
    }

    /// Registers a newly admitted sequence in `PagedKvPool` (with L1 + L2 HiCache restore) and
    /// for hybrid GDN models pins/restores the longest synchronized GDN boundary checkpoint.
    pub(super) fn register_admitted_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Result<AdmittedPrefixPlan> {
        self.prefix_cache_lookups += 1;
        self.prefix_cache_total_prompt_tokens += prompt_tokens.len() as u64;

        if !self.allow_prefix_reuse {
            let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, 0)?;
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: Vec::new(),
                periodic_checkpoints: Vec::new(),
                split_checkpoints: Vec::new(),
            });
        }

        if self.hybrid_cache.is_some() {
            let bs = self.kv_pool.block_size();
            let split_boundaries =
                self.detect_shared_split_boundaries(prompt_tokens, images, tenant);
            let l2_peek = if self.kv_pool.has_hicache() {
                self.peek_resident_with_l2(prompt_tokens, images, tenant)
            } else {
                let hashes = self.peek_resident_hashes(prompt_tokens, images, tenant);
                PrefixL2Match {
                    l1_blocks: hashes.len(),
                    l2_blocks: 0,
                    hashes,
                }
            };

            // Check whether L2 CPU HiCache holds a deeper GDN boundary checkpoint that fits in L1.
            let l2_gdn_hit = if l2_peek.l2_blocks > 0
                && let Some(l2) = self.kv_pool.hicache()
            {
                (l2_peek.l1_blocks + 1..=l2_peek.total_blocks())
                    .rev()
                    .find(|&blocks| l2.has_gdn_snapshot(l2_peek.hashes[blocks - 1]))
                    .map(|blocks| (blocks, l2_peek.hashes[blocks - 1]))
            } else {
                None
            };
            let mut l2_attempted = false;
            if let Some((l2_total_blocks, boundary_hash)) = l2_gdn_hit {
                let newly_pinned = self
                    .kv_pool
                    .count_unpinned_prefix_blocks(&l2_peek.hashes[..l2_peek.l1_blocks]);
                let l2_needed = l2_total_blocks.saturating_sub(l2_peek.l1_blocks);
                if newly_pinned + l2_needed < self.kv_pool.free_blocks()
                    && let Some(dst_slot) = self
                        .hybrid_cache
                        .as_mut()
                        .and_then(HybridPrefixCache::alloc_checkpoint_slot)
                {
                    self.sync_state_unit_evictions(true);
                    l2_attempted = true;
                    let (m, mut prefetch_ops) = self.register_kv_prefix_with_l2(
                        seq_id,
                        prompt_tokens,
                        images,
                        tenant,
                        l2_total_blocks,
                        |h| (h == boundary_hash).then_some(dst_slot as usize),
                    )?;
                    let _ = self.kv_pool.take_prefetch_ops();
                    self.sync_hybrid_evictions();
                    if m.cached_blocks == l2_total_blocks && m.cached_tokens > 0 {
                        self.pending_hicache_prefetch.extend(prefetch_ops);
                        let (targets, periodic, splits) = self.plan_hybrid_checkpoints(
                            prompt_tokens.len(),
                            bs,
                            m.cached_tokens,
                            &split_boundaries,
                        );
                        if let Some(ref mut hc) = self.hybrid_cache {
                            touch_resident_ancestors(hc, &l2_peek.hashes, l2_total_blocks, bs);
                            hc.insert_checkpoint(
                                boundary_hash,
                                m.cached_tokens,
                                HybridStateKind::GdnSlot(dst_slot),
                            );
                            hc.pin(boundary_hash);
                        }
                        self.kv_pool.attach_state_anchor(boundary_hash);
                        self.sync_state_unit_evictions(true);
                        self.prefix_cache_hits += 1;
                        self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                        return Ok(AdmittedPrefixPlan {
                            cached_tokens: m.cached_tokens,
                            needs_gdn_reset: false,
                            pending_gdn_restore: Some((dst_slot, boundary_hash)),
                            checkpoint_targets: targets,
                            periodic_checkpoints: periodic,
                            split_checkpoints: splits,
                        });
                    }
                    // Partial L2 restore did not reach `boundary_hash`: strip GDN target from
                    // already-committed KV prefetches, queue them unconditionally, recycle
                    // `dst_slot`, free the partial KV registration, and fall through to L1/0.
                    for op in &mut prefetch_ops {
                        op.dst_gdn_snapshot_slot = None;
                    }
                    self.pending_hicache_prefetch.extend(prefetch_ops);
                    if let Some(ref mut hc) = self.hybrid_cache {
                        hc.recycle_gdn_slot(dst_slot);
                    }
                    self.kv_pool.free_sequence(seq_id);
                }
            }

            let fresh_l1;
            let resident: &[u64] = if l2_attempted {
                fresh_l1 = self.peek_resident_hashes(prompt_tokens, images, tenant);
                &fresh_l1
            } else {
                &l2_peek.hashes[..l2_peek.l1_blocks]
            };
            let hit = self.hybrid_cache.as_mut().and_then(|hc| {
                hc.lookup_longest_prefix_mut(&self.kv_pool, resident)
                    .and_then(|(matched_blocks, entry)| match entry.state {
                        HybridStateKind::GdnSlot(src_slot) if matched_blocks > 0 => {
                            Some((matched_blocks, src_slot, resident[matched_blocks - 1]))
                        }
                        _ => None,
                    })
            });
            if let Some((matched_blocks, src_slot, boundary_hash)) = hit {
                let m =
                    self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, matched_blocks)?;
                if m.cached_blocks == matched_blocks && m.cached_tokens > 0 {
                    let (targets, periodic, splits) = self.plan_hybrid_checkpoints(
                        prompt_tokens.len(),
                        bs,
                        m.cached_tokens,
                        &split_boundaries,
                    );
                    if let Some(ref mut hc) = self.hybrid_cache {
                        touch_resident_ancestors(hc, resident, matched_blocks, bs);
                        hc.pin(boundary_hash);
                    }
                    self.prefix_cache_hits += 1;
                    self.prefix_cache_hit_tokens += m.cached_tokens as u64;
                    return Ok(AdmittedPrefixPlan {
                        cached_tokens: m.cached_tokens,
                        needs_gdn_reset: false,
                        pending_gdn_restore: Some((src_slot, boundary_hash)),
                        checkpoint_targets: targets,
                        periodic_checkpoints: periodic,
                        split_checkpoints: splits,
                    });
                }
                // Partial L1 match did not reach `boundary_hash`: release the partial KV
                // registration and clamp to any shorter L1 checkpoint or 0 cached tokens so
                // `needs_gdn_reset == true` ALWAYS implies `cached_tokens == 0`.
                self.kv_pool.free_sequence(seq_id);
                let partial_slice = &resident[..m.cached_blocks];
                if m.cached_blocks > 0
                    && let Some((shorter_blocks, shorter_slot, shorter_hash)) =
                        self.hybrid_cache.as_mut().and_then(|hc| {
                            hc.lookup_longest_prefix_mut(&self.kv_pool, partial_slice)
                                .and_then(|(mb, entry)| match entry.state {
                                    HybridStateKind::GdnSlot(s) if mb > 0 => {
                                        Some((mb, s, resident[mb - 1]))
                                    }
                                    _ => None,
                                })
                        })
                {
                    let m2 = self.register_kv_prefix(
                        seq_id,
                        prompt_tokens,
                        images,
                        tenant,
                        shorter_blocks,
                    )?;
                    if m2.cached_blocks == shorter_blocks && m2.cached_tokens > 0 {
                        let (targets, periodic, splits) = self.plan_hybrid_checkpoints(
                            prompt_tokens.len(),
                            bs,
                            m2.cached_tokens,
                            &split_boundaries,
                        );
                        if let Some(ref mut hc) = self.hybrid_cache {
                            touch_resident_ancestors(hc, resident, shorter_blocks, bs);
                            hc.pin(shorter_hash);
                        }
                        self.prefix_cache_hits += 1;
                        self.prefix_cache_hit_tokens += m2.cached_tokens as u64;
                        return Ok(AdmittedPrefixPlan {
                            cached_tokens: m2.cached_tokens,
                            needs_gdn_reset: false,
                            pending_gdn_restore: Some((shorter_slot, shorter_hash)),
                            checkpoint_targets: targets,
                            periodic_checkpoints: periodic,
                            split_checkpoints: splits,
                        });
                    }
                    self.kv_pool.free_sequence(seq_id);
                }
            }
            let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, 0)?;
            let (targets, periodic, splits) =
                self.plan_hybrid_checkpoints(prompt_tokens.len(), bs, 0, &split_boundaries);
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: targets,
                periodic_checkpoints: periodic,
                split_checkpoints: splits,
            });
        }

        if self.kv_pool.has_hicache() {
            let (m, prefetch_ops) = self.register_kv_prefix_with_l2(
                seq_id,
                prompt_tokens,
                images,
                tenant,
                usize::MAX,
                |_| None,
            )?;
            let _ = self.kv_pool.take_prefetch_ops();
            self.sync_hybrid_evictions();
            self.pending_hicache_prefetch.extend(prefetch_ops);
            if m.cached_tokens > 0 {
                self.prefix_cache_hits += 1;
                self.prefix_cache_hit_tokens += m.cached_tokens as u64;
            }
            return Ok(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: Vec::new(),
                periodic_checkpoints: Vec::new(),
                split_checkpoints: Vec::new(),
            });
        }

        let m = self.register_kv_prefix(seq_id, prompt_tokens, images, tenant, usize::MAX)?;
        if m.cached_tokens > 0 {
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += m.cached_tokens as u64;
        }
        Ok(AdmittedPrefixPlan {
            cached_tokens: m.cached_tokens,
            needs_gdn_reset: true,
            pending_gdn_restore: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            split_checkpoints: Vec::new(),
        })
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
mod tests;
