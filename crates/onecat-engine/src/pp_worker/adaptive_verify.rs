// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 #1690 Batch-Adaptive Verify Widths & Multi-Block Staging Ring.

use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K, PP_ASYNC_MAX_TOKENS};

use super::wire::{PpWireFrame, STEP_MODE_VERIFY6_DSPARK, VERIFY_GRAPH_KEY_BASE};

/// Maximum decode concurrency eligible for DSpark5 PP4 pipelined speculative verify (`C=1..64`).
pub(super) const DSPARK_MAX_CONCURRENCY: usize = 64;

/// Number of reserved physical staging blocks per sequence slot (multiple of DCP=4 so each slot
/// owns 2 staging blocks per DCP shard for zero-broadcast local copy on 16-token boundary crossings).
pub(super) const STAGING_BLOCKS_PER_SLOT: usize = 8;

/// `#1690` batch-adaptive draft-width breakpoints `(min_total_batch, draft_k)`:
/// `B=1: 5, B=2: 5, B=4: 4, B=8: 3, B=16: 2, B=32: 2, B=64: 1` (`verify_k = 1 + draft_k`).
pub(super) const ADAPTIVE_DSPARK_WIDTHS: [(usize, usize); 7] =
    [(1, 5), (2, 5), (4, 4), (8, 3), (16, 2), (32, 2), (64, 1)];

/// Resolves the active speculative draft width `k_draft` in `1..=DSPARK_BLOCK_SIZE`:
/// - Track A (`spec_dynamic == false`, `--no-spec-dynamic`): exact Fixed-K (`5`).
/// - Track B (`spec_dynamic == true`): `#1690` breakpoints `1:5, 2:5, 4:4, 8:3, 16:2, 32:2, 64:1`.
#[inline]
pub(super) fn resolve_dspark_draft_width(total_batch: usize, spec_dynamic: bool) -> usize {
    if !spec_dynamic {
        return DSPARK_BLOCK_SIZE;
    }
    let b = total_batch.max(1);
    let mut chosen = ADAPTIVE_DSPARK_WIDTHS[0].1;
    for &(min_b, width) in &ADAPTIVE_DSPARK_WIDTHS {
        if b >= min_b {
            chosen = width;
        } else {
            break;
        }
    }
    chosen.clamp(1, DSPARK_BLOCK_SIZE)
}

/// Resolves the target verify query length `verify_k = 1 + draft_width` (`2..=DSPARK_VERIFY_K`).
#[inline]
pub(super) fn resolve_dspark_verify_k(total_batch: usize, spec_dynamic: bool) -> usize {
    resolve_dspark_draft_width(total_batch, spec_dynamic) + 1
}

/// Returns all `(verify_batch, verify_k)` CUDA Graph shapes to capture across PP stages.
/// Covers `C=1..64` with PP4 micro-batch sizes `1, 2, 4, 8, 16` for both Track A Fixed-K
/// (`verify_k=6`) and Track B 2D dynamic widths (`verify_k = 2..6`).
pub(super) fn verify_capture_shapes(spec_dynamic: bool) -> Vec<(usize, usize)> {
    let mut shapes = vec![
        (1, DSPARK_VERIFY_K),
        (2, DSPARK_VERIFY_K),
        (4, DSPARK_VERIFY_K),
        (8, DSPARK_VERIFY_K),
        (16, DSPARK_VERIFY_K),
    ];
    if spec_dynamic {
        shapes.extend_from_slice(&[
            (1, 5),
            (1, 4),
            (1, 3),
            (2, 5),
            (2, 4),
            (2, 3),
            (4, 5),
            (4, 4),
            (4, 3),
            (8, 4),
            (8, 3),
            (16, 3),
            (16, 2),
        ]);
    }
    shapes
}

/// Deterministic `GraphCache` key for `(verify_batch, verify_k)` verify CUDA Graphs.
#[inline]
pub(super) const fn verify_graph_key(vb: usize, verify_k: usize) -> u64 {
    VERIFY_GRAPH_KEY_BASE + ((verify_k as u64) * 1024) + (vb as u64)
}

/// Bit flag identifying Stage 0's pre-Engram CUDA Graph (`embed + Layer 0`), which runs while
/// CPU overlaps Layer-1 Engram peer fetch before launching the main `[Layer 1..end]` graph.
pub(super) const ENGRAM_PRE_GRAPH_FLAG: u64 = 1u64 << 62;

#[inline]
pub(super) const fn engram_pre_graph_key(main_key: u64) -> u64 {
    main_key | ENGRAM_PRE_GRAPH_FLAG
}

/// Shared deterministic resolver used by BOTH the non-blocking IB receiver queue and TP rank
/// workers so both sides agree 100% on `(graph_key, xfer_tokens, is_async_ring)`.
pub(super) fn resolve_step_graph_and_xfer<FD, FV>(
    frame: &PpWireFrame,
    has_decode: FD,
    has_verify: FV,
) -> (Option<(u64, usize)>, i32, bool)
where
    FD: Fn(usize) -> bool,
    FV: Fn(usize, usize) -> bool,
{
    let step = &frame.step;
    if frame.mode == STEP_MODE_VERIFY6_DSPARK {
        let verify_k = (step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K);
        if let Some(vb) = step.graph_bucket
            && has_verify(vb, verify_k)
        {
            let xfer = (vb * verify_k) as i32;
            let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
            return (Some((verify_graph_key(vb, verify_k), vb)), xfer, is_async);
        }
        let xfer = step.input.num_tokens;
        let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (None, xfer, is_async);
    }

    if let Some(b) = step.graph_bucket
        && has_decode(b)
    {
        let xfer = b as i32;
        let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (Some((b as u64, b)), xfer, is_async);
    }
    let xfer = step.input.num_tokens;
    let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
    (None, xfer, is_async)
}

#[derive(Debug, Clone)]
pub(super) struct PrefetchedVerifyResult {
    pub(super) expected_pos: i32,
    pub(super) expected_tok: i32,
    pub(super) accepted_tokens: Vec<i32>,
    pub(super) new_drafts: Option<[i32; DSPARK_BLOCK_SIZE]>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct SpecSlotState {
    /// Next 5 drafted tokens `[d1..d5]` anchored at `(expected_anchor_pos, expected_anchor_tok)`.
    pub(super) pending_drafts: Option<(i32, i32, [i32; DSPARK_BLOCK_SIZE])>,
    /// Live `(logical_blk, phys_staging_blk)` mappings holding speculative KV for logical blocks
    /// crossed ahead of scheduler allocation (up to `staging_per_slot` concurrent blocks).
    pub(super) staged_blocks: Vec<(usize, i32)>,
    pub(super) staging_parity: usize,
    /// Cached verified output when a speculatively pre-launched PP micro-batch was drained
    /// ahead of a prefill / batch-shape transition.
    pub(super) prefetched_result: Option<PrefetchedVerifyResult>,
}

impl SpecSlotState {
    pub(super) fn clear(&mut self) {
        self.pending_drafts = None;
        self.staged_blocks.clear();
        self.prefetched_result = None;
    }

    #[inline]
    pub(super) fn staged_block_for(&self, lblk: usize) -> Option<i32> {
        self.staged_blocks
            .iter()
            .find(|&&(l, _)| l == lblk)
            .map(|&(_, sblk)| sblk)
    }

    #[inline]
    pub(super) fn free_staging_blocks(&self, cap: usize) -> usize {
        cap.saturating_sub(self.staged_blocks.len())
    }

    /// Allocates an unused physical staging block from `[staging_base + slot * cap .. + cap]`
    /// without evicting still-live staged logical blocks. Under `dcp_size > 1`, prefers a candidate
    /// whose DCP shard matches `lblk % dcp_size` so later `sblk -> real_blk` copies stay local.
    pub(super) fn allocate_staging_block(
        &mut self,
        staging_base: i32,
        slot: i32,
        cap: usize,
        lblk: usize,
        dcp_size: usize,
    ) -> Option<i32> {
        if let Some(existing) = self.staged_block_for(lblk) {
            return Some(existing);
        }
        if cap == 0 || self.staged_blocks.len() >= cap {
            return None;
        }
        let base = staging_base + slot * (cap as i32);
        let dcp = dcp_size.max(1);
        if dcp > 1 {
            let want_shard = lblk % dcp;
            for off in 0..cap {
                let idx = (self.staging_parity + off) % cap;
                let cand = base + (idx as i32);
                if (cand as usize) % dcp == want_shard
                    && !self.staged_blocks.iter().any(|&(_, sb)| sb == cand)
                {
                    self.staging_parity = (idx + 1) % cap;
                    self.staged_blocks.push((lblk, cand));
                    return Some(cand);
                }
            }
        }
        for off in 0..cap {
            let idx = (self.staging_parity + off) % cap;
            let cand = base + (idx as i32);
            if !self.staged_blocks.iter().any(|&(_, sb)| sb == cand) {
                self.staging_parity = (idx + 1) % cap;
                self.staged_blocks.push((lblk, cand));
                return Some(cand);
            }
        }
        None
    }

    /// Drops staged entries for logical blocks beyond `last_accepted_pos` (never committed).
    pub(super) fn prune_unreached(&mut self, last_accepted_pos: usize, block_size: usize) {
        let bs = block_size.max(1);
        self.staged_blocks
            .retain(|&(lblk, _)| last_accepted_pos >= lblk * bs);
    }

    /// Emits GPU KV block copies (`sblk -> real_blk`) for every staged logical block that now has
    /// a real physical block in `known_blocks`, immediately releasing the staging block.
    pub(super) fn drain_ready_copies(
        &mut self,
        known_blocks: &[i32],
        src_out: &mut Vec<i32>,
        dst_out: &mut Vec<i32>,
    ) {
        self.staged_blocks.retain(|&(lblk, sblk)| {
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                let real_blk = known_blocks[lblk];
                if real_blk != sblk {
                    src_out.push(sblk);
                    dst_out.push(real_blk);
                }
                false
            } else {
                true
            }
        });
    }

    /// Returns `true` when enough free staging blocks exist to prelaunch `[next_pos .. next_pos + draft_k]`
    /// across any 16-token KV block boundary without stalling the PP4 pipeline.
    pub(super) fn can_prelaunch_blocks(
        &self,
        next_pos: usize,
        draft_k: usize,
        block_size: usize,
        cap: usize,
        known_blocks: &[i32],
    ) -> bool {
        let bs = block_size.max(1);
        let start_lblk = next_pos / bs;
        let end_lblk = (next_pos + draft_k) / bs;
        let mut needed = 0usize;
        for lblk in start_lblk..=end_lblk {
            if self.staged_block_for(lblk).is_some() {
                continue;
            }
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                continue;
            }
            needed += 1;
        }
        self.free_staging_blocks(cap) >= needed
    }
}
