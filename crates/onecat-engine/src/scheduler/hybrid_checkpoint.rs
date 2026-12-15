// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Multi-Scale Pool-Bounded Hybrid GDN Checkpoint Planning & Ancestor LRU Refresh.

use onecat_kv::{CheckpointTier, HybridPrefixCache, HybridStateKind, SparseCheckpointPolicy};

use super::ContinuousScheduler;
use super::vision_prefix::last_block_hash_for_prefix;

/// Default base periodic checkpoint stride for long hybrid GDN prefills.
///
/// Short prompts (`<= 8192` tokens, `replay <= 8176`) add zero periodic overhead beyond their
/// replay boundary and any detected shared-prefix split boundaries. Long prompts (`> 8K` up to
/// `256K+`) scale this stride upward by powers of two to fit cleanly inside the finite
/// `prefix_gdn_slots` pool without self-eviction or chunk chopping.
pub(crate) const DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS: usize = 8_192;

/// Hard upper bound on total GDN checkpoint slots (periodic + replay) per single prompt so
/// multiple long documents remain co-resident in the finite GDN prefix pool.
const MAX_CHECKPOINT_SLOTS_PER_PROMPT: usize = 16;

/// Minimum distance (in tokens) between a periodic checkpoint and `cached_tokens`, `replay`,
/// or a detected shared-prefix split boundary (`>= 129`, preventing Mini-PD `< 129`-token
/// tail chunks and avoiding wasted slots adjacent to existing boundaries).
const MIN_PERIODIC_BOUNDARY_GAP_TOKENS: usize = 256;

/// Plans sorted, deduplicated recurrent-state checkpoint offsets strictly inside
/// `(cached_tokens, prompt_len)` using pool-bounded multi-scale spacing.
///
/// When `policy.retention_interval_tokens == 0`, delegates directly to `policy.plan_boundaries`
/// (retaining only split + replay boundaries). When `retention_interval_tokens > 0`:
/// - Reserves capacity for multiple co-resident prompts (`max_concurrency.clamp(4, 8)`), capping
///   each prompt at `<= 16` slots (`<= 15` periodic + `1` replay) and `1` slot when
///   `gdn_slot_capacity < 4`.
/// - Scales the base grid upward by powers of two until `periodic_count <= max_periodic`,
///   keeping boundaries aligned to `block_size` and chunk sizes (`512/1024/2048/4096`).
/// - Refines the final interval before `replay` with binary half-steps down to `base_grid`
///   whenever unused per-prompt periodic budget remains (multi-scale tail retention).
#[cfg(test)]
pub(crate) fn plan_multiscale_boundaries(
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    split_boundaries: &[usize],
    policy: SparseCheckpointPolicy,
    gdn_slot_capacity: usize,
    max_concurrency: usize,
) -> Vec<usize> {
    plan_multiscale_boundaries_with_tiers(
        prompt_len,
        block_size,
        cached_tokens,
        split_boundaries,
        policy,
        gdn_slot_capacity,
        max_concurrency,
    )
    .0
}

/// Plans `(all_targets, periodic_targets)` strictly inside `(cached_tokens, prompt_len)`.
///
/// Any offset in `all_targets` absent from `periodic_targets` (terminal replay endpoints and
/// shared-prefix split boundaries) carries [`CheckpointTier::Endpoint`] priority, whereas
/// offsets in `periodic_targets` carry [`CheckpointTier::Periodic`] priority (`RSI-0076`).
pub(crate) fn plan_multiscale_boundaries_with_tiers(
    prompt_len: usize,
    block_size: usize,
    cached_tokens: usize,
    split_boundaries: &[usize],
    policy: SparseCheckpointPolicy,
    gdn_slot_capacity: usize,
    max_concurrency: usize,
) -> (Vec<usize>, Vec<usize>) {
    if block_size == 0 || prompt_len <= block_size {
        return (Vec::new(), Vec::new());
    }
    if policy.retention_interval_tokens == 0 {
        return (
            policy.plan_boundaries(prompt_len, block_size, cached_tokens, split_boundaries),
            Vec::new(),
        );
    }

    let replay = ((prompt_len - 1) / block_size) * block_size;
    let mut targets = Vec::new();
    let mut periodic_targets = Vec::new();
    if policy.retain_split_boundaries {
        // Require >= 2 blocks past `cached_tokens` so 1-block RadixTree leaf stubs never chop
        // prefill into a decode-path M=16 step or consume an extra GDN endpoint slot.
        let min_split_offset = cached_tokens.saturating_add(block_size.saturating_mul(2));
        for &b in split_boundaries {
            if b >= min_split_offset && b <= replay && b.is_multiple_of(block_size) {
                targets.push(b);
            }
        }
    }
    if policy.retain_replay_boundary && replay > cached_tokens && replay > 0 {
        targets.push(replay);
    }

    let target_docs = max_concurrency.max(1);
    let max_total_slots = if gdn_slot_capacity < 2 {
        1
    } else {
        (gdn_slot_capacity / target_docs).clamp(1, MAX_CHECKPOINT_SLOTS_PER_PROMPT)
    };
    let max_periodic = max_total_slots.saturating_sub(1);
    if max_periodic == 0 {
        targets.sort_unstable();
        targets.dedup();
        return (targets, Vec::new());
    }

    let base_grid = (policy.retention_interval_tokens / block_size).max(1) * block_size;
    let min_gap = MIN_PERIODIC_BOUNDARY_GAP_TOKENS
        .min(base_grid)
        .max(block_size);
    let periodic_limit = replay.saturating_sub(min_gap);
    if periodic_limit >= base_grid {
        let mut stride = base_grid;
        while periodic_limit / stride > max_periodic {
            let next = stride.saturating_mul(2);
            if next <= stride {
                break;
            }
            stride = next;
        }

        let mut last_periodic = 0usize;
        let mut periodic_count = 0usize;
        let mut pos = stride;
        while pos <= periodic_limit && periodic_count < max_periodic {
            last_periodic = pos;
            periodic_count += 1;
            if pos >= cached_tokens.saturating_add(min_gap)
                && targets.iter().all(|&t| t.abs_diff(pos) >= min_gap)
            {
                targets.push(pos);
                periodic_targets.push(pos);
            }
            match pos.checked_add(stride) {
                Some(next) => pos = next,
                None => break,
            }
        }

        // Multi-scale tail refinement: when coarse doubling leaves unused budget, bisect the
        // trailing span `(last_periodic, periodic_limit]` down to `base_grid` so 95%-tail edits
        // retain fine reuse without increasing total per-prompt slot consumption past budget.
        let mut step = stride / 2;
        while step >= base_grid && periodic_count < max_periodic {
            let cand = last_periodic.saturating_add(step);
            if cand <= periodic_limit {
                last_periodic = cand;
                periodic_count += 1;
                if cand >= cached_tokens.saturating_add(min_gap)
                    && targets.iter().all(|&t| t.abs_diff(cand) >= min_gap)
                {
                    targets.push(cand);
                    periodic_targets.push(cand);
                }
            }
            step /= 2;
        }
    }

    targets.sort_unstable();
    targets.dedup();
    periodic_targets.sort_unstable();
    periodic_targets.dedup();
    (targets, periodic_targets)
}

/// Refreshes LRU recency on cached interior periodic checkpoints along a prefix hit so hot
/// long documents retain mid-prompt edit checkpoints alongside their terminal replay snapshot.
/// Called before touching/pinning the terminal `boundary_hash` so the endpoint stays hottest.
pub(crate) fn touch_resident_ancestors(
    hc: &mut HybridPrefixCache,
    resident: &[u64],
    matched_blocks: usize,
    block_size: usize,
) {
    let interval = hc.policy().retention_interval_tokens;
    if interval == 0 || block_size == 0 || matched_blocks <= 1 {
        return;
    }
    let step_blocks = (interval / block_size).max(1);
    let limit = matched_blocks.min(resident.len()).saturating_sub(1);
    let mut blk = step_blocks;
    while blk <= limit {
        let _ = hc.touch(resident[blk - 1]);
        match blk.checked_add(step_blocks) {
            Some(next) => blk = next,
            None => break,
        }
    }
}

impl ContinuousScheduler {
    pub(super) fn plan_hybrid_checkpoints(
        &self,
        prompt_len: usize,
        bs: usize,
        cached_tokens: usize,
        split_boundaries: &[usize],
    ) -> (Vec<usize>, Vec<usize>) {
        let Some(ref hc) = self.hybrid_cache else {
            return (Vec::new(), Vec::new());
        };
        let cap = hc.gdn_slot_capacity();
        let observed_docs = hc
            .endpoint_count()
            .saturating_add(usize::from(cached_tokens == 0))
            .max(self.running.len() + self.lane.jobs.len() + self.waiting.len() + 1);
        let floor_docs = self.max_concurrency.max(4);
        let effective_conc = if cap >= floor_docs.saturating_mul(2) && self.max_concurrency <= 8 {
            floor_docs
        } else if cap >= 8 {
            observed_docs.clamp(4, floor_docs)
        } else {
            observed_docs.clamp(1, cap.max(1))
        };
        plan_multiscale_boundaries_with_tiers(
            prompt_len,
            bs,
            cached_tokens,
            split_boundaries,
            hc.policy(),
            cap,
            effective_conc,
        )
    }

    /// Selects the prefill chunk length for `seq_idx` using V1 sparse checkpoint scheduling:
    /// batches across discarded intermediate blocks at full `prefill_chunk` GEMM efficiency and
    /// stops ONLY at uncached `checkpoint_targets` (detected RadixTree splits & replay boundary).
    pub(super) fn choose_prefill_chunk(
        &self,
        seq_idx: usize,
        left: usize,
        remaining_budget: usize,
    ) -> usize {
        let mut chunk = left.min(remaining_budget);
        let Some(ref hc) = self.hybrid_cache else {
            return chunk;
        };
        let bs = self.kv_pool.block_size();
        let seq = &self.running[seq_idx];
        let start = seq.prompt_processed;
        let planned_end = start + chunk;

        for &target in &seq.checkpoint_targets {
            if target <= start {
                continue;
            }
            if target >= planned_end {
                break;
            }
            if let Some(h) = last_block_hash_for_prefix(
                &seq.req.prompt_tokens[..target],
                &seq.req.vision_images,
                seq.req.lora_hash(),
                bs,
            ) && !hc.contains(h)
            {
                chunk = target - start;
                break;
            }
        }
        chunk
    }

    /// Plans an async post-forward GDN snapshot D2D copy ONLY when a prefill chunk lands on a
    /// sparse checkpoint boundary (`checkpoint_targets`) not yet cached or queued in this step.
    pub(super) fn maybe_plan_gdn_save(
        &mut self,
        seq_idx: usize,
        end_len: usize,
        save_gdn_copies: &mut Vec<(i32, i32)>,
        pending_gdn_saves: &mut Vec<(u64, usize, i32, u64, CheckpointTier)>,
    ) {
        let bs = self.kv_pool.block_size();
        if end_len == 0 || !end_len.is_multiple_of(bs) || self.hybrid_cache.is_none() {
            return;
        }
        if self.running[seq_idx]
            .checkpoint_targets
            .binary_search(&end_len)
            .is_err()
        {
            return;
        }
        let tier = if self.running[seq_idx]
            .periodic_checkpoints
            .binary_search(&end_len)
            .is_ok()
        {
            CheckpointTier::Periodic
        } else {
            CheckpointTier::Endpoint
        };
        let seq_id = self.running[seq_idx].req.id;
        let src_gdn_slot = self.running[seq_idx].gdn_slot;
        let Some(boundary_hash) = last_block_hash_for_prefix(
            &self.running[seq_idx].req.prompt_tokens[..end_len],
            &self.running[seq_idx].req.vision_images,
            self.running[seq_idx].req.lora_hash(),
            bs,
        ) else {
            return;
        };
        if pending_gdn_saves
            .iter()
            .any(|&(_, _, _, h, _)| h == boundary_hash)
        {
            return;
        }
        let Some(ref mut hc) = self.hybrid_cache else {
            return;
        };
        if hc.contains(boundary_hash) {
            hc.touch(boundary_hash);
            return;
        }
        if let Some(dst_prefix_slot) = hc.alloc_checkpoint_slot_with_tier(tier) {
            save_gdn_copies.push((src_gdn_slot, dst_prefix_slot));
            pending_gdn_saves.push((seq_id, end_len, dst_prefix_slot, boundary_hash, tier));
        }
    }

    /// Commits materialized post-forward GDN snapshots into `HybridPrefixCache` once their KV
    /// blocks are registered in `PagedKvPool`, recycling any slot whose sequence was cancelled.
    pub(super) fn commit_pending_gdn_saves(
        &mut self,
        pending: &[(u64, usize, i32, u64, CheckpointTier)],
    ) {
        if pending.is_empty() || self.hybrid_cache.is_none() {
            return;
        }
        for &(seq_id, token_count, dst_prefix_slot, boundary_hash, tier) in pending {
            let alive = self
                .running
                .iter()
                .any(|s| s.req.id == seq_id && s.all_tokens.len() >= token_count);
            let resident = alive && self.kv_pool.contains_prefix_hash(boundary_hash);
            if let Some(ref mut hc) = self.hybrid_cache {
                if resident {
                    hc.insert_checkpoint_with_tier(
                        boundary_hash,
                        token_count,
                        HybridStateKind::GdnSlot(dst_prefix_slot),
                        tier,
                    );
                } else {
                    hc.recycle_gdn_slot(dst_prefix_slot);
                }
            }
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
    use tokenizers::Tokenizer;
    use tokio::sync::mpsc;

    use super::*;
    use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
    use crate::scheduler::ScheduledWork;

    fn test_tokenizer() -> Tokenizer {
        let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn run_one(
        sched: &mut ContinuousScheduler,
        id: u64,
        prompt: Vec<i32>,
        tok: &Tokenizer,
    ) -> usize {
        let (tx, mut rx) = mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        });
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, tok);
        }
        let mut cached = 0usize;
        while let Ok(out) = rx.try_recv() {
            cached = out.cached_tokens;
        }
        cached
    }

    fn make_sched(max_concurrency: usize, prefix_gdn_slots: usize) -> ContinuousScheduler {
        let kv = PagedKvPool::new(8192, 16, true);
        ContinuousScheduler::new(kv, 16, max_concurrency, 1024, 33_280, true, 0, 0, vec![63])
            .with_hybrid_prefix_cache(16, prefix_gdn_slots)
            .with_sparse_checkpoint_policy(
                SparseCheckpointPolicy::sparse_default()
                    .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
            )
    }

    fn make_doc(seed: usize, len: usize) -> Vec<i32> {
        (0..len)
            .map(|i| (((i.wrapping_mul(31) ^ seed.wrapping_mul(997)) % 59) + 1) as i32)
            .collect()
    }

    #[test]
    fn rsi0081_low_concurrency_tight_pool_retains_8192_mid_edit_and_multi_doc_endpoints() {
        let tok = test_tokenizer();
        let ledger_orig = make_doc(11, 15_638);
        let mut ledger_upd = ledger_orig.clone();
        for tok_val in &mut ledger_upd[9199..] {
            *tok_val = ((*tok_val + 7) % 59) + 1;
        }
        let ctrl_full = make_doc(29, 15_638);
        let ctrl_prefix = ctrl_full[..8193].to_vec();

        // Exact RSI-0081 matrix: K4 (cap=5,5,4,4) and K0 (cap=5,5,5,5) across max_conc 1..=4.
        for (max_conc, cap) in [(1, 5), (2, 5), (3, 4), (4, 4), (3, 5), (4, 5)] {
            let mut sched = make_sched(max_conc, cap);
            assert_eq!(run_one(&mut sched, 1, ledger_orig.clone(), &tok), 0);
            assert_eq!(
                run_one(&mut sched, 2, ledger_upd.clone(), &tok),
                8192,
                "max_conc={max_conc} cap={cap} must hit 8192 on mid-edit at 9199"
            );
            assert_eq!(
                run_one(&mut sched, 3, ledger_upd.clone(), &tok),
                15_632,
                "max_conc={max_conc} cap={cap} must hit full 15632 replay"
            );
            assert_eq!(run_one(&mut sched, 4, ctrl_prefix.clone(), &tok), 0);
            assert_eq!(
                run_one(&mut sched, 5, ctrl_full.clone(), &tok),
                8192,
                "max_conc={max_conc} cap={cap} explicit endpoint must still hit 8192"
            );
            let hc = sched.hybrid_cache.as_ref().unwrap();
            assert_eq!(hc.len() + hc.free_gdn_slots(), cap);
        }

        // Sequential 5-doc rotation on cap=5, max_conc=1 retains all 5 endpoints (zero leaks).
        let mut sched = make_sched(1, 5);
        let docs: Vec<Vec<i32>> = (1..=5).map(|s| make_doc(100 + s, 15_638)).collect();
        for (i, d) in docs.iter().enumerate() {
            assert_eq!(run_one(&mut sched, (i + 1) as u64, d.clone(), &tok), 0);
        }
        {
            let hc = sched.hybrid_cache.as_ref().unwrap();
            assert_eq!(hc.endpoint_count(), 5);
            assert_eq!(hc.periodic_count(), 0);
            assert_eq!(hc.len() + hc.free_gdn_slots(), 5);
        }
        assert_eq!(run_one(&mut sched, 10, docs[0].clone(), &tok), 15_632);
    }

    #[test]
    fn rsi0081_single_idle_document_always_plans_periodic_checkpoint_when_cap_ge_2() {
        for cap in [2usize, 3, 4, 5, 6, 7, 8, 12, 16, 17, 44, 64] {
            for max_conc in [1usize, 2, 3, 4, 8, 16] {
                let sched = make_sched(max_conc, cap);
                let (targets, periodic) = sched.plan_hybrid_checkpoints(15_638, 16, 0, &[]);
                assert!(
                    periodic.contains(&8192) && targets.contains(&15_632),
                    "single idle doc cap={cap} max_conc={max_conc} lost periodic 8192: targets={targets:?} periodic={periodic:?}"
                );
            }
        }
    }
}
