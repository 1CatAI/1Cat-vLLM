// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Per-Slot Delta `block_table` Sync for PP4xTP4 TCP Framing.
//
// Eliminates redundant 524 KB–1.57 MB per-micro-batch `block_table` serialization on long
// contexts (128K–1M) by caching each active slot's last transmitted block list on Stage 0
// and Stages 1..P-1 in strict FIFO TCP order and sending only the changed suffix (typically
// 0–2 i32s per pure-decode / speculative-verify micro-batch).

use std::collections::HashMap;

use anyhow::{Result, bail};
use onecat_models::StepInput;

/// Compact per-sequence delta describing the changed suffix `[diff_start..total_len]` of a
/// sequence slot's KV block table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BlockTableDelta {
    pub(super) slot: i32,
    pub(super) total_len: u32,
    pub(super) diff_start: u32,
    pub(super) changed: Vec<i32>,
}

/// Minimum flat `block_table` i32 count before delta encoding is considered (skips tiny frames).
const DELTA_MIN_BT_ELEMS: usize = 64;

/// Lockstep per-slot `block_table` cache maintained on Stage 0 (sender) and Stages `1..P-1`
/// (single-threaded TCP reader, strict FIFO order).
#[derive(Debug, Default)]
pub(super) struct SlotBlockTableSync {
    slots: HashMap<i32, Vec<i32>>,
}

impl SlotBlockTableSync {
    /// Clears cached block tables for reset / recycled sequence slots.
    pub(super) fn reset_slots(&mut self, reset_slots: &[i32]) {
        for &slot in reset_slots {
            if slot >= 0 {
                self.slots.remove(&slot);
            }
        }
    }

    /// Removes a finished sequence slot from the Stage 0 sender cache (optional cleanup).
    pub(super) fn release_slot(&mut self, slot: i32) {
        if slot >= 0 {
            self.slots.remove(&slot);
        }
    }

    /// Computes per-slot deltas for `input` on Stage 0 and updates the sender cache in lockstep.
    /// Returns `Some(deltas)` when delta encoding cuts wire size by >= 50%, or `None` when the
    /// caller should transmit the full `input.block_table` (while still updating the cache so the
    /// next decode/verify frame achieves a near-zero diff).
    pub(super) fn encode_deltas(
        &mut self,
        input: &StepInput,
        block_size: usize,
    ) -> Option<Vec<BlockTableDelta>> {
        self.reset_slots(&input.reset_state_slots);
        let b = input.num_seqs.max(0) as usize;
        let stride = input.max_blocks_per_seq.max(0) as usize;
        if b == 0 || stride == 0 || input.block_table.len() < b * stride {
            return None;
        }
        let bs = block_size.max(1);

        // Require non-negative, unique slots within a single frame so updates stay unambiguous.
        let mut can_delta = input.block_table.len() > DELTA_MIN_BT_ELEMS;
        if can_delta {
            for s in 0..b {
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                if slot < 0 || input.state_slots[..s].contains(&slot) {
                    can_delta = false;
                    break;
                }
            }
        }

        let mut deltas = if can_delta {
            Vec::with_capacity(b)
        } else {
            Vec::new()
        };
        let mut total_delta_elems = 0usize;

        for s in 0..b {
            let slot = input.state_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 {
                continue;
            }
            let seq_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
            let n_blks = seq_len.div_ceil(bs).min(stride);
            let row = &input.block_table[s * stride..s * stride + n_blks];
            let cached = self.slots.entry(slot).or_default();
            if can_delta {
                // Fast paths avoid full-row allocations and leverage vectorized `memcmp`:
                // 1) exact match (most decode rounds), 2) append-only growth, 3) last-block swap.
                let diff_start = if cached.as_slice() == row {
                    row.len()
                } else if cached.len() < row.len() && cached.as_slice() == &row[..cached.len()] {
                    cached.len()
                } else if !row.is_empty()
                    && cached.len() == row.len()
                    && cached[..row.len() - 1] == row[..row.len() - 1]
                {
                    row.len() - 1
                } else {
                    let common = cached.len().min(row.len());
                    let mut d = 0usize;
                    while d < common && cached[d] == row[d] {
                        d += 1;
                    }
                    d
                };
                let changed = if diff_start == row.len() {
                    Vec::new()
                } else {
                    row[diff_start..].to_vec()
                };
                if diff_start < cached.len() {
                    cached.truncate(diff_start);
                }
                if !changed.is_empty() {
                    cached.extend_from_slice(&changed);
                }
                total_delta_elems += 4 + changed.len();
                deltas.push(BlockTableDelta {
                    slot,
                    total_len: row.len() as u32,
                    diff_start: diff_start as u32,
                    changed,
                });
            } else {
                cached.clear();
                cached.extend_from_slice(row);
            }
        }

        if can_delta && deltas.len() == b && total_delta_elems * 2 < input.block_table.len() {
            Some(deltas)
        } else {
            None
        }
    }

    /// Applies incoming `deltas` on Stages `1..P-1` to reconstruct the exact `input.block_table`,
    /// OR records the full incoming `input.block_table` when `deltas` is empty.
    pub(super) fn apply_or_record(
        &mut self,
        input: &mut StepInput,
        deltas: &[BlockTableDelta],
        block_size: usize,
    ) -> Result<()> {
        self.reset_slots(&input.reset_state_slots);
        let b = input.num_seqs.max(0) as usize;
        let stride = input.max_blocks_per_seq.max(0) as usize;
        let bs = block_size.max(1);

        if deltas.is_empty() {
            if b > 0 && stride > 0 && input.block_table.len() >= b * stride {
                for s in 0..b {
                    let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                    if slot < 0 {
                        continue;
                    }
                    let seq_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
                    let n_blks = seq_len.div_ceil(bs).min(stride);
                    let row = &input.block_table[s * stride..s * stride + n_blks];
                    self.slots.insert(slot, row.to_vec());
                }
            }
            return Ok(());
        }

        if deltas.len() != b {
            bail!("block_table delta count {} != num_seqs {b}", deltas.len());
        }
        let mut reconstructed = vec![-1i32; b * stride];
        for (s, delta) in deltas.iter().enumerate() {
            let total_len = delta.total_len as usize;
            let diff_start = delta.diff_start as usize;
            if diff_start > total_len || diff_start + delta.changed.len() != total_len {
                bail!(
                    "invalid BlockTableDelta for slot {}: diff_start={diff_start}, changed={}, total_len={total_len}",
                    delta.slot,
                    delta.changed.len()
                );
            }
            let cached = self.slots.entry(delta.slot).or_default();
            if diff_start > cached.len() {
                bail!(
                    "BlockTableDelta desync for slot {}: diff_start={diff_start} > cached_len={}",
                    delta.slot,
                    cached.len()
                );
            }
            cached.truncate(diff_start);
            cached.extend_from_slice(&delta.changed);
            let copy_len = cached.len().min(stride);
            let dst = &mut reconstructed[s * stride..s * stride + copy_len];
            dst.copy_from_slice(&cached[..copy_len]);
        }
        input.block_table = reconstructed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_step(slots: &[i32], seq_lens: &[i32], rows: &[Vec<i32>], resets: &[i32]) -> StepInput {
        let b = slots.len();
        let stride = rows.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut bt = vec![-1i32; b * stride];
        for (s, row) in rows.iter().enumerate() {
            bt[s * stride..s * stride + row.len()].copy_from_slice(row);
        }
        StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: vec![1; b],
            positions: seq_lens.iter().map(|&l| l - 1).collect(),
            slot_mapping: Vec::new(),
            block_table: bt,
            max_blocks_per_seq: stride as i32,
            seq_lens: seq_lens.to_vec(),
            query_start_loc: (0..=b as i32).collect(),
            state_slots: slots.to_vec(),
            reset_state_slots: resets.to_vec(),
            logit_token_indices: Vec::new(),
            num_seqs: b as i32,
            num_tokens: b as i32,
            max_q_len: 1,
            max_kv_len: *seq_lens.iter().max().unwrap_or(&0),
            is_pure_decode: true,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        }
    }

    #[test]
    fn delta_sync_reconstructs_256k_decode_boundary_staging_swap_and_reset_bit_exact() -> Result<()>
    {
        let mut tx = SlotBlockTableSync::default();
        let mut rx = SlotBlockTableSync::default();
        let bs = 16usize;

        // 1. Initial 256K prefill for 2 slots (16,384 blocks each): first time sends full table.
        let mut r0: Vec<i32> = (1000..1000 + 16_384).collect();
        let mut r1: Vec<i32> = (30_000..30_000 + 16_384).collect();
        let s0 = mk_step(&[0, 1], &[262_140, 262_142], &[r0.clone(), r1.clone()], &[]);
        assert!(tx.encode_deltas(&s0, bs).is_none());
        let mut rx_s0 = s0.clone();
        rx.apply_or_record(&mut rx_s0, &[], bs)?;
        assert_eq!(rx_s0.block_table, s0.block_table);

        // 2. Pure decode staying within current block -> 0 changed blocks!
        let s1 = mk_step(&[0, 1], &[262_142, 262_144], &[r0.clone(), r1.clone()], &[]);
        let d1 = tx.encode_deltas(&s1, bs).expect("must delta encode");
        assert!(d1[0].changed.is_empty() && d1[1].changed.is_empty());
        let mut rx_s1 = s1.clone();
        rx_s1.block_table.clear();
        rx.apply_or_record(&mut rx_s1, &d1, bs)?;
        assert_eq!(rx_s1.block_table, s1.block_table);

        // 3. Cross 16-token boundary into staging block 999_001 on slot 1 -> only 1 changed i32!
        r1.push(999_001);
        let s2 = mk_step(&[0, 1], &[262_144, 262_149], &[r0.clone(), r1.clone()], &[]);
        let d2 = tx.encode_deltas(&s2, bs).expect("must delta encode");
        assert!(d2[0].changed.is_empty());
        assert_eq!(d2[1].diff_start, 16_384);
        assert_eq!(d2[1].changed, vec![999_001]);
        let mut rx_s2 = s2.clone();
        rx_s2.block_table.clear();
        rx.apply_or_record(&mut rx_s2, &d2, bs)?;
        assert_eq!(rx_s2.block_table, s2.block_table);

        // 4. Staging swap (999_001 -> real block 50_000) + slot 0 growth -> 1 changed i32 each!
        r0.push(50_001);
        *r1.last_mut().expect("non-empty") = 50_000;
        let s3 = mk_step(&[0, 1], &[262_148, 262_152], &[r0.clone(), r1.clone()], &[]);
        let d3 = tx.encode_deltas(&s3, bs).expect("must delta encode");
        assert_eq!(d3[0].changed, vec![50_001]);
        assert_eq!(d3[1].changed, vec![50_000]);
        let mut rx_s3 = s3.clone();
        rx_s3.block_table.clear();
        rx.apply_or_record(&mut rx_s3, &d3, bs)?;
        assert_eq!(rx_s3.block_table, s3.block_table);

        // 5. Reset slot 0 with a fresh short prompt: falls back to full or clean reset, bit-exact!
        let fresh0: Vec<i32> = (700..700 + 128).collect();
        let s4 = mk_step(&[0], &[2048], &[fresh0], &[0]);
        let d4 = tx.encode_deltas(&s4, bs);
        assert!(d4.is_none());
        let mut rx_s4 = s4.clone();
        rx.apply_or_record(&mut rx_s4, &[], bs)?;
        assert_eq!(rx_s4.block_table, s4.block_table);
        Ok(())
    }
}
