// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP4xTP4 Micro-Batch Partitioning/Reassembly & Zero-RTT RadixCache Sync.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{Result, bail};

use crate::request::TokenLogprobInfo;

use super::wire::{PpStepWire, PrefixControlDelta};

// ============================================================================
// Deterministic Balanced Micro-Batch Partitioning & Strict-Order Reassembly
// ============================================================================

/// One balanced micro-batch slice produced by `plan_micro_batches`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct MicroBatchSlice {
    pub(super) micro_batch_id: u32,
    pub(super) seq_indices: Vec<usize>,
}

/// Splits `indices` deterministically into balanced micro-batches when `pp_size > 1 && C >= 2`:
/// `num_micro_batches = C.min(pp_size.min(4))` so `C=2,3` already overlap across PP stages and
/// `C >= 4, PP=4` fills all 4 pipeline stages.
/// Otherwise emits a single micro-batch (`micro_batch_id = 0`) containing all `indices`.
pub(super) fn plan_micro_batches(indices: &[usize], pp_size: usize) -> Vec<MicroBatchSlice> {
    let c = indices.len();
    if c == 0 {
        return Vec::new();
    }
    let num_mb = if pp_size > 1 && c >= 2 {
        c.min(pp_size.min(4))
    } else {
        1
    };
    let base = c / num_mb;
    let rem = c % num_mb;
    let mut slices = Vec::with_capacity(num_mb);
    let mut off = 0usize;
    for mb_id in 0..num_mb {
        let len = base + usize::from(mb_id < rem);
        slices.push(MicroBatchSlice {
            micro_batch_id: mb_id as u32,
            seq_indices: indices[off..off + len].to_vec(),
        });
        off += len;
    }
    slices
}

/// Reassembles sampled standard-decode tokens from tagged `(micro_batch_id, tokens)` replies
/// into strict original sequence order `0..total_seqs` (order-independent over reply arrivals).
#[allow(dead_code)]
pub(super) fn reassemble_standard_results(
    total_seqs: usize,
    slices: &[MicroBatchSlice],
    replies: &[(u32, Vec<i32>)],
) -> Result<Vec<i32>> {
    if slices.len() != replies.len() {
        bail!(
            "micro-batch reply count mismatch: expected {}, got {}",
            slices.len(),
            replies.len()
        );
    }
    let mut out = vec![0i32; total_seqs];
    let mut filled = vec![false; total_seqs];
    let mut seen_mb = vec![false; slices.len()];

    for (mb_id, toks) in replies {
        let Some(pos) = slices.iter().position(|s| s.micro_batch_id == *mb_id) else {
            bail!("unknown micro_batch_id {mb_id} in standard decode reply");
        };
        if seen_mb[pos] {
            bail!("duplicate micro_batch_id {mb_id} in standard decode reply");
        }
        seen_mb[pos] = true;
        let slice = &slices[pos];
        if toks.len() != slice.seq_indices.len() {
            bail!(
                "micro-batch {mb_id} token count mismatch: expected {}, got {}",
                slice.seq_indices.len(),
                toks.len()
            );
        }
        for (&orig_idx, &tok) in slice.seq_indices.iter().zip(toks.iter()) {
            if orig_idx >= total_seqs {
                bail!("micro-batch {mb_id} index {orig_idx} out of bounds ({total_seqs})");
            }
            if filled[orig_idx] {
                bail!("duplicate sequence index {orig_idx} during micro-batch reassembly");
            }
            out[orig_idx] = tok;
            filled[orig_idx] = true;
        }
    }
    if filled.iter().any(|&ok| !ok) {
        bail!("incomplete micro-batch reassembly: missing sequence result(s)");
    }
    Ok(out)
}

pub(super) type StandardMbReply = (u32, Vec<i32>, Vec<Option<TokenLogprobInfo>>);
pub(super) type StandardReassembled = (Vec<i32>, Option<Vec<Option<TokenLogprobInfo>>>);

/// Reassembles sampled standard-decode tokens and optional per-sequence logprobs from tagged
/// `(micro_batch_id, tokens, logprobs)` replies into strict original sequence order `0..total_seqs`.
pub(super) fn reassemble_standard_with_logprobs(
    total_seqs: usize,
    slices: &[MicroBatchSlice],
    replies: &[StandardMbReply],
) -> Result<StandardReassembled> {
    if slices.len() != replies.len() {
        bail!(
            "micro-batch reply count mismatch: expected {}, got {}",
            slices.len(),
            replies.len()
        );
    }
    let mut out_toks = vec![0i32; total_seqs];
    let mut filled = vec![false; total_seqs];
    let mut seen_mb = vec![false; slices.len()];
    let has_any_lp = replies.iter().any(|(_, _, lps)| !lps.is_empty());
    let mut out_lps = if has_any_lp {
        vec![None; total_seqs]
    } else {
        Vec::new()
    };

    for (mb_id, toks, lps) in replies {
        let Some(pos) = slices.iter().position(|s| s.micro_batch_id == *mb_id) else {
            bail!("unknown micro_batch_id {mb_id} in standard decode reply");
        };
        if seen_mb[pos] {
            bail!("duplicate micro_batch_id {mb_id} in standard decode reply");
        }
        seen_mb[pos] = true;
        let slice = &slices[pos];
        if toks.len() != slice.seq_indices.len() {
            bail!(
                "micro-batch {mb_id} token count mismatch: expected {}, got {}",
                slice.seq_indices.len(),
                toks.len()
            );
        }
        if !lps.is_empty() && lps.len() != slice.seq_indices.len() {
            bail!(
                "micro-batch {mb_id} logprobs count mismatch: expected {}, got {}",
                slice.seq_indices.len(),
                lps.len()
            );
        }
        for (local_i, (&orig_idx, &tok)) in slice.seq_indices.iter().zip(toks.iter()).enumerate() {
            if orig_idx >= total_seqs {
                bail!("micro-batch {mb_id} index {orig_idx} out of bounds ({total_seqs})");
            }
            if filled[orig_idx] {
                bail!("duplicate sequence index {orig_idx} during micro-batch reassembly");
            }
            out_toks[orig_idx] = tok;
            filled[orig_idx] = true;
            if has_any_lp && let Some(lp) = lps.get(local_i).cloned().flatten() {
                out_lps[orig_idx] = Some(lp);
            }
        }
    }
    if filled.iter().any(|&ok| !ok) {
        bail!("incomplete micro-batch reassembly: missing sequence result(s)");
    }
    Ok((out_toks, has_any_lp.then_some(out_lps)))
}

/// Reassembles multi-token speculative verify outputs from tagged `(micro_batch_id, seq_tokens)`
/// replies into strict original sequence order `0..total_seqs`.
#[allow(dead_code)]
pub(super) fn reassemble_verify_results(
    total_seqs: usize,
    slices: &[MicroBatchSlice],
    replies: &[(u32, Vec<Vec<i32>>)],
) -> Result<Vec<Vec<i32>>> {
    if slices.len() != replies.len() {
        bail!(
            "verify micro-batch reply count mismatch: expected {}, got {}",
            slices.len(),
            replies.len()
        );
    }
    let mut out: Vec<Option<Vec<i32>>> = vec![None; total_seqs];
    let mut seen_mb = vec![false; slices.len()];

    for (mb_id, seq_toks) in replies {
        let Some(pos) = slices.iter().position(|s| s.micro_batch_id == *mb_id) else {
            bail!("unknown micro_batch_id {mb_id} in verify reply");
        };
        if seen_mb[pos] {
            bail!("duplicate micro_batch_id {mb_id} in verify reply");
        }
        seen_mb[pos] = true;
        let slice = &slices[pos];
        if seq_toks.len() != slice.seq_indices.len() {
            bail!(
                "verify micro-batch {mb_id} seq count mismatch: expected {}, got {}",
                slice.seq_indices.len(),
                seq_toks.len()
            );
        }
        for (&orig_idx, toks) in slice.seq_indices.iter().zip(seq_toks.iter()) {
            if orig_idx >= total_seqs {
                bail!("verify micro-batch {mb_id} index {orig_idx} out of bounds ({total_seqs})");
            }
            if out[orig_idx].is_some() {
                bail!("duplicate sequence index {orig_idx} during verify reassembly");
            }
            out[orig_idx] = Some(toks.clone());
        }
    }
    let mut assembled = Vec::with_capacity(total_seqs);
    for (idx, item) in out.into_iter().enumerate() {
        let Some(toks) = item else {
            bail!("missing verify result for sequence index {idx}");
        };
        assembled.push(toks);
    }
    Ok(assembled)
}

// ============================================================================
// Stage 0 Distributed RadixCache Tracker & Stage 1..P-1 Lockstep Replica
// ============================================================================

/// Stage 0 tracker that observes `PpStepWire` KV block tables & Engram prefix seeds and emits
/// compact `PrefixControlDelta` updates piggybacked onto outgoing `PpWireFrame`s (zero extra RTT).
#[derive(Debug, Default)]
pub(super) struct DistributedRadixTracker {
    block_size: usize,
    next_seq_id: u64,
    slot_seq_id: HashMap<i32, u64>,
    slot_blocks: HashMap<i32, Vec<i32>>,
    cached_blocks: HashSet<i32>,
}

impl DistributedRadixTracker {
    pub(super) fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            next_seq_id: 0,
            slot_seq_id: HashMap::new(),
            slot_blocks: HashMap::new(),
            cached_blocks: HashSet::new(),
        }
    }

    /// Releases a finished sequence's slot on Stage 0 and returns `ReleaseSeq` delta if active.
    pub(super) fn release_slot(&mut self, slot: i32) -> Option<PrefixControlDelta> {
        self.slot_blocks.remove(&slot);
        self.slot_seq_id
            .remove(&slot)
            .map(|seq_id| PrefixControlDelta::ReleaseSeq { seq_id })
    }

    /// Observes one scheduled PP step on Stage 0 and produces the exact lockstep
    /// `PrefixControlDelta` batch for Stages 1..P-1.
    pub(super) fn observe_step(&mut self, step: &PpStepWire) -> Vec<PrefixControlDelta> {
        let mut deltas = Vec::new();
        for &slot in &step.input.reset_state_slots {
            if let Some(old_seq_id) = self.slot_seq_id.remove(&slot) {
                deltas.push(PrefixControlDelta::ReleaseSeq { seq_id: old_seq_id });
            }
            self.slot_blocks.remove(&slot);
        }

        let b = step.input.num_seqs.max(0) as usize;
        let stride = step.input.max_blocks_per_seq.max(0) as usize;
        if b == 0 || stride == 0 {
            return deltas;
        }

        for s in 0..b {
            let Some(&slot) = step.input.state_slots.get(s) else {
                continue;
            };
            if slot < 0 {
                continue;
            }
            let seq_len = step.input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
            let n_blks = seq_len.div_ceil(self.block_size).min(stride);
            let row_beg = s * stride;
            let row_end = (row_beg + n_blks).min(step.input.block_table.len());
            if row_beg >= row_end {
                continue;
            }

            let is_new_prefill =
                !step.input.is_pure_decode && !self.slot_seq_id.contains_key(&slot);
            if is_new_prefill {
                let cur_blocks: Vec<i32> = step.input.block_table[row_beg..row_end]
                    .iter()
                    .copied()
                    .filter(|&blk| blk >= 0)
                    .collect();
                if cur_blocks.is_empty() {
                    continue;
                }
                self.next_seq_id += 1;
                let seq_id = self.next_seq_id;
                self.slot_seq_id.insert(slot, seq_id);

                let q_beg = step
                    .input
                    .query_start_loc
                    .get(s)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize;
                let start_pos =
                    step.input.positions.get(q_beg).copied().unwrap_or(0).max(0) as usize;
                let cached_cnt = if start_pos > 0 {
                    (start_pos / self.block_size).min(cur_blocks.len())
                } else {
                    0
                };
                if cached_cnt > 0 {
                    let cached_block_ids = cur_blocks[..cached_cnt].to_vec();
                    let engram_seeds = step
                        .input
                        .engram_prefix_seeds
                        .get(s)
                        .copied()
                        .unwrap_or([0; 3]);
                    deltas.push(PrefixControlDelta::PinPrefixHit {
                        seq_id,
                        cached_block_ids,
                        cached_tokens: start_pos as u32,
                        engram_seeds,
                    });
                }
                let fresh = &cur_blocks[cached_cnt..];
                let evicted: Vec<i32> = fresh
                    .iter()
                    .copied()
                    .filter(|blk| self.cached_blocks.contains(blk))
                    .collect();
                if !evicted.is_empty() {
                    for &blk in &evicted {
                        self.cached_blocks.remove(&blk);
                    }
                    deltas.push(PrefixControlDelta::EvictBlocks { block_ids: evicted });
                }
                if !fresh.is_empty() {
                    deltas.push(PrefixControlDelta::AllocateBlocks {
                        seq_id,
                        block_ids: fresh.to_vec(),
                    });
                }
                for &blk in &cur_blocks {
                    self.cached_blocks.insert(blk);
                }
                self.slot_blocks.insert(slot, cur_blocks);
            } else {
                // O(1) steady-state decode fast path: zero alloc & zero scan when no new KV block
                // was appended (15 out of 16 decode steps!).
                let prev_len = self.slot_blocks.get(&slot).map_or(0, Vec::len);
                let row = &step.input.block_table[row_beg..row_end];
                if row.len() <= prev_len {
                    continue;
                }
                // Check only newly added tail `[prev_len..]` when existing prefix has no holes,
                // falling back to a full count only if the row starts from empty (`prev_len == 0`).
                let added: Vec<i32> = row[prev_len..]
                    .iter()
                    .copied()
                    .filter(|&blk| blk >= 0)
                    .collect();
                if added.is_empty() {
                    continue;
                }
                let seq_id = *self.slot_seq_id.entry(slot).or_insert_with(|| {
                    self.next_seq_id += 1;
                    self.next_seq_id
                });
                let evicted: Vec<i32> = added
                    .iter()
                    .copied()
                    .filter(|blk| self.cached_blocks.contains(blk))
                    .collect();
                if !evicted.is_empty() {
                    for &blk in &evicted {
                        self.cached_blocks.remove(&blk);
                    }
                    deltas.push(PrefixControlDelta::EvictBlocks { block_ids: evicted });
                }
                deltas.push(PrefixControlDelta::AllocateBlocks {
                    seq_id,
                    block_ids: added.clone(),
                });
                for &blk in &added {
                    self.cached_blocks.insert(blk);
                }
                self.slot_blocks.entry(slot).or_default().extend(added);
            }
        }
        deltas
    }
}

/// Replicated KV/MLA RadixCache metadata maintained in lockstep on PP Stages 0..P-1.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct StageRadixReplica {
    pub(super) seq_blocks: BTreeMap<u64, Vec<i32>>,
    pub(super) seq_cached_tokens: BTreeMap<u64, u32>,
    pub(super) seq_engram_seeds: BTreeMap<u64, [i32; 3]>,
    pub(super) block_pin_refs: BTreeMap<i32, u32>,
    pub(super) resident_blocks: BTreeSet<i32>,
    pub(super) applied_deltas: u64,
}

impl StageRadixReplica {
    /// Applies a batch of piggybacked `PrefixControlDelta` commands in strict order.
    pub(super) fn apply_deltas(&mut self, deltas: &[PrefixControlDelta]) -> Result<()> {
        for delta in deltas {
            match delta {
                PrefixControlDelta::AllocateBlocks { seq_id, block_ids } => {
                    let entry = self.seq_blocks.entry(*seq_id).or_default();
                    for &blk in block_ids {
                        if blk < 0 {
                            bail!("invalid negative block_id {blk} in AllocateBlocks");
                        }
                        entry.push(blk);
                        self.resident_blocks.insert(blk);
                        *self.block_pin_refs.entry(blk).or_insert(0) += 1;
                    }
                }
                PrefixControlDelta::PinPrefixHit {
                    seq_id,
                    cached_block_ids,
                    cached_tokens,
                    engram_seeds,
                } => {
                    self.seq_cached_tokens.insert(*seq_id, *cached_tokens);
                    self.seq_engram_seeds.insert(*seq_id, *engram_seeds);
                    let entry = self.seq_blocks.entry(*seq_id).or_default();
                    for &blk in cached_block_ids {
                        if blk < 0 {
                            bail!("invalid negative block_id {blk} in PinPrefixHit");
                        }
                        entry.push(blk);
                        self.resident_blocks.insert(blk);
                        *self.block_pin_refs.entry(blk).or_insert(0) += 1;
                    }
                }
                PrefixControlDelta::EvictBlocks { block_ids } => {
                    for &blk in block_ids {
                        self.resident_blocks.remove(&blk);
                        self.block_pin_refs.remove(&blk);
                    }
                }
                PrefixControlDelta::ReleaseSeq { seq_id } => {
                    self.release_seq(*seq_id);
                }
                PrefixControlDelta::ReleaseSlot { .. } => {}
            }
            self.applied_deltas = self.applied_deltas.wrapping_add(1);
        }
        Ok(())
    }

    /// Releases active sequence pins (leaving blocks resident in the RadixCache with refcount 0).
    pub(super) fn release_seq(&mut self, seq_id: u64) {
        if let Some(blks) = self.seq_blocks.remove(&seq_id) {
            for blk in blks {
                if let Some(rc) = self.block_pin_refs.get_mut(&blk) {
                    *rc = rc.saturating_sub(1);
                }
            }
        }
        self.seq_cached_tokens.remove(&seq_id);
        self.seq_engram_seeds.remove(&seq_id);
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the stage's entire RadixCache replica state.
    #[allow(dead_code)]
    pub(super) fn state_digest(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0100_0000_01b3;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(FNV_PRIME);
            }
        };
        let mut h = FNV_OFFSET;
        mix(&mut h, &(self.resident_blocks.len() as u64).to_le_bytes());
        for &blk in &self.resident_blocks {
            mix(&mut h, &blk.to_le_bytes());
        }
        mix(&mut h, &(self.block_pin_refs.len() as u64).to_le_bytes());
        for (&blk, &rc) in &self.block_pin_refs {
            mix(&mut h, &blk.to_le_bytes());
            mix(&mut h, &rc.to_le_bytes());
        }
        mix(&mut h, &(self.seq_blocks.len() as u64).to_le_bytes());
        for (&sid, blks) in &self.seq_blocks {
            mix(&mut h, &sid.to_le_bytes());
            mix(&mut h, &(blks.len() as u64).to_le_bytes());
            for &blk in blks {
                mix(&mut h, &blk.to_le_bytes());
            }
        }
        for (&sid, &toks) in &self.seq_cached_tokens {
            mix(&mut h, &sid.to_le_bytes());
            mix(&mut h, &toks.to_le_bytes());
        }
        for (&sid, seeds) in &self.seq_engram_seeds {
            mix(&mut h, &sid.to_le_bytes());
            for &s in seeds {
                mix(&mut h, &s.to_le_bytes());
            }
        }
        h
    }
}
