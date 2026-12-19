// SPDX-License-Identifier: Apache-2.0
//! Shared shortlist admission and gathering for standard and speculative sampling.

use std::ffi::c_void;
use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{self as ops_spec, OnecatLocalTopkDesc};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, stream_sync};

use super::{SPARSE_TOPK_K, SPARSE_TOPK_PACK_STRIDE, SamplerBuffers};
use crate::request::SamplingParams;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shortlist {
    Bounded,
    CheckNucleus,
    Full,
}

#[inline]
pub(crate) fn shortlist_for(temperature: f32, top_p: f32, top_k: i32, min_p: f32) -> Shortlist {
    if temperature <= 0.0 || (1..=SPARSE_TOPK_K as i32).contains(&top_k) {
        Shortlist::Bounded
    } else if temperature > 0.0
        && temperature.is_finite()
        && temperature.recip().is_finite()
        && top_k <= 0
        && (0.0..1.0).contains(&min_p)
        && !top_p.is_nan()
        && ((top_p > 0.0 && top_p < 1.0) || min_p > 0.0)
    {
        Shortlist::CheckNucleus
    } else {
        Shortlist::Full
    }
}

fn shortlist(p: &SamplingParams) -> Shortlist {
    shortlist_for(p.temperature, p.top_p, p.top_k, p.min_p)
}

/// Certifies whether the gathered per-shard top-K shortlist covers the exact filtered
/// support of `onecat_sample_tokens` with zero output distribution shift:
///
/// - When `min_p > 0`: proves 100% of tokens surviving `min_p` across the full vocabulary
///   fit inside the merged K-entry shortlist (every shard's K-th score is strictly below
///   the conservative logit cutoff and total survivors across all shards `<= K`). Because
///   `top_p` is applied strictly after `min_p` on that identical surviving set, combined
///   `min_p + top_p` is also mathematically exact whenever this holds.
/// - When `min_p == 0` and `0 < top_p < 1`: runs an exact `O(K)` `tp`-way merge to find
///   the global K-th score `pivot_64`, sets `strict_pivot = pivot_64.max(tail_max)`, and
///   counts only scores strictly above `strict_pivot` (guaranteed in the merged top-K with
///   zero omitted ties) against `total * (top_p + margin)`.
pub(crate) fn covers_nucleus_for(
    packed: &[f32],
    rows: usize,
    row: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
) -> bool {
    let stride = SPARSE_TOPK_PACK_STRIDE;
    let Some(rank_stride) = rows.checked_mul(stride) else {
        return false;
    };
    if row >= rows
        || packed.len() < rank_stride
        || !packed.len().is_multiple_of(rank_stride)
        || !(temperature > 0.0 && temperature.is_finite() && temperature.recip().is_finite())
        || !(0.0..1.0).contains(&min_p)
        || top_p.is_nan()
    {
        return false;
    }
    let shards = packed.chunks_exact(rank_stride);
    let num_shards = shards.len();
    if num_shards == 0 {
        return false;
    }

    let mut max_lse = f32::NEG_INFINITY;
    let mut global_max = f32::NEG_INFINITY;
    let mut tail_max = f32::NEG_INFINITY;
    for shard in shards.clone() {
        let scores = &shard[row * stride..row * stride + stride];
        let lse = scores[2 * SPARSE_TOPK_K];
        if lse.is_nan() || lse == f32::INFINITY {
            return false;
        }
        max_lse = max_lse.max(lse);
        let head = scores[0];
        let tail = scores[SPARSE_TOPK_K - 1];
        if head.is_nan() || head == f32::INFINITY || tail.is_nan() || tail == f32::INFINITY {
            return false;
        }
        global_max = global_max.max(head);
        tail_max = tail_max.max(tail);
    }
    if !max_lse.is_finite() || !global_max.is_finite() {
        return false;
    }

    if min_p > 0.0 {
        // `sample_tokens` and `tp_merge_topk_and_sample` keep token v iff
        // `exp((v - global_max) / T) >= min_p`, i.e. `v >= global_max + T * ln(min_p)`.
        let margin_logit = 1e-3 * temperature.max(1.0) + 1e-4;
        let cutoff_safe = global_max + temperature * min_p.ln() - margin_logit;
        if !cutoff_safe.is_finite() || tail_max >= cutoff_safe {
            return false;
        }
        let mut surviving = 0usize;
        for shard in shards {
            let scores = &shard[row * stride..row * stride + SPARSE_TOPK_K];
            for &v in scores {
                if v.is_nan() || v == f32::INFINITY {
                    return false;
                }
                if v >= cutoff_safe {
                    surviving += 1;
                    if surviving > SPARSE_TOPK_K {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    if !(top_p > 0.0 && top_p < 1.0) {
        return false;
    }

    let mut stack_cursors = [0usize; 16];
    let mut heap_cursors = Vec::new();
    let cursors: &mut [usize] = if num_shards <= stack_cursors.len() {
        &mut stack_cursors[..num_shards]
    } else {
        heap_cursors.resize(num_shards, 0);
        &mut heap_cursors
    };
    let mut pivot_64 = f32::NEG_INFINITY;
    for _ in 0..SPARSE_TOPK_K {
        let mut best: Option<(usize, f32)> = None;
        for (r, shard) in shards.clone().enumerate() {
            let c = cursors[r];
            if c >= SPARSE_TOPK_K {
                continue;
            }
            let v = shard[row * stride + c];
            if v.is_nan() || v == f32::INFINITY {
                return false;
            }
            if best.is_none_or(|(_, bv)| v > bv) {
                best = Some((r, v));
            }
        }
        let Some((r, v)) = best else {
            return false;
        };
        pivot_64 = v;
        cursors[r] += 1;
    }
    let strict_pivot = pivot_64.max(tail_max);

    let mut total = 0.0f32;
    let mut covered = 0.0f32;
    let inv_t = temperature.recip();
    for shard in shards {
        let scores = &shard[row * stride..row * stride + stride];
        total += (scores[2 * SPARSE_TOPK_K] - max_lse).exp();
        for &v in &scores[..SPARSE_TOPK_K] {
            if v <= strict_pivot {
                break;
            }
            if !v.is_finite() {
                return false;
            }
            covered += (v * inv_t - max_lse).exp();
        }
    }
    let margin = 2e-4 + 8.0 * f32::EPSILON * max_lse.abs();
    covered.is_finite() && covered > total * (top_p + margin)
}

fn covers_nucleus(packed: &[f32], rows: usize, row: usize, p: &SamplingParams) -> bool {
    covers_nucleus_for(packed, rows, row, p.temperature, p.top_p, p.min_p)
}

pub(super) struct GatheredShortlist {
    pub packed: *const u32,
    /// Contiguous verify rows requiring a full-vocabulary draw.
    pub uncovered: Vec<Range<usize>>,
    /// Number of packed `f32` elements copied into `sb.h_shortlist.gathered_packed` (0 if not copied).
    pub host_packed_len: usize,
}

fn uncovered_rows(
    packed: &[f32],
    sampling: &[SamplingParams],
    rows_per_seq: usize,
) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    let rows = sampling.len() * rows_per_seq;
    for (seq, p) in sampling.iter().enumerate() {
        if shortlist(p) != Shortlist::CheckNucleus {
            continue;
        }
        let start = seq * rows_per_seq;
        for row in start..start + rows_per_seq {
            if covers_nucleus(packed, rows, row, p) {
                continue;
            }
            if let Some(last) = runs.last_mut().filter(|r| r.end == row) {
                last.end += 1;
            } else {
                runs.push(row..row + 1);
            }
        }
    }
    runs
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gather_shortlist(
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &SamplerBuffers,
    sampling: &[SamplingParams],
    num_rows: i32,
    rows_per_seq: i32,
    local_vocab: i32,
    vocab_offset: i32,
    force_host_copy_r0: bool,
    stream: OnecatStream,
) -> Result<Option<GatheredShortlist>> {
    if rows_per_seq <= 0
        || sampling.len().checked_mul(rows_per_seq as usize) != Some(num_rows as usize)
    {
        bail!("invalid shortlist row dimensions");
    }
    if num_rows as usize > sb.max_rows
        || sampling.len() > sb.max_batch
        || sampling.iter().any(|p| shortlist(p) == Shortlist::Full)
    {
        return Ok(None);
    }
    if sharded || rank == 0 {
        if logits_ptr.is_null() {
            bail!("local_topk_fp16: null logits_ptr on active rank {rank}");
        }
        {
            let mut h = sb
                .h_shortlist
                .lock()
                .map_err(|_| anyhow::anyhow!("SamplerBuffers h_shortlist lock poisoned"))?;
            let slot = h.temp_slot;
            h.temp_slot ^= 1;
            let dst = &mut h.temps[slot][..sampling.len()];
            for (d, p) in dst.iter_mut().zip(sampling) {
                *d = p.temperature;
            }
            sb.d_temperatures.copy_from_host_slice(dst, stream)?;
        }
        let topk_desc = OnecatLocalTopkDesc {
            logits: logits_ptr,
            temperatures: sb.d_temperatures.as_ptr() as *const f32,
            out_packed: sb.d_local_packed.as_mut_ptr() as *mut u32,
            num_rows,
            local_vocab_size: local_vocab,
            vocab_offset,
            k: SPARSE_TOPK_K as i32,
            rows_per_seq,
            logits_fp32: false,
            ..OnecatLocalTopkDesc::default()
        };
        ops_spec::local_topk_fp16(&topk_desc, stream)?;
    }
    let packed = if sharded && world_size > 1 {
        let d_gather = sb
            .d_gather_packed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("TP > 1 missing SamplerBuffers::d_gather_packed"))?;
        let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
        ops_comm::all_gather(
            c,
            DevicePtr::from_buf(&sb.d_local_packed),
            DeviceMutPtr::from_buf(d_gather),
            (num_rows as usize) * SPARSE_TOPK_PACK_STRIDE,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        d_gather
    } else {
        &sb.d_local_packed
    };
    // All sharded ranks see identical gathered bytes and must make the same
    // decision before entering any additional full-logit collectives.
    let mut uncovered = Vec::new();
    let mut host_packed_len = 0usize;
    let check_nucleus = sampling
        .iter()
        .any(|p| shortlist(p) == Shortlist::CheckNucleus);
    let need_host = ((sharded || rank == 0) && check_nucleus) || (rank == 0 && force_host_copy_r0);
    if need_host {
        let ranks = if sharded { world_size } else { 1 };
        let rows = num_rows as usize;
        let n_packed = ranks * rows * SPARSE_TOPK_PACK_STRIDE;
        let mut h = sb
            .h_shortlist
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers h_shortlist lock poisoned"))?;
        if n_packed > h.gathered_packed.len() {
            return Ok(None);
        }
        let host = &mut h.gathered_packed[..n_packed];
        packed.copy_to_host_slice(host, stream)?;
        stream_sync(stream)?;
        host_packed_len = n_packed;
        if check_nucleus {
            uncovered = uncovered_rows(host, sampling, rows_per_seq as usize);
            if uncovered.first() == Some(&(0..rows)) {
                return Ok(None);
            }
        }
    }
    Ok(Some(GatheredShortlist {
        packed: packed.as_ptr() as *const u32,
        uncovered,
        host_packed_len,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_bounded_or_greedy_rows_can_use_a_shortlist() {
        let row = |temperature, top_k| SamplingParams {
            temperature,
            top_k,
            ..SamplingParams::default()
        };
        for k in [-1, 0, 65, 128] {
            assert_eq!(shortlist(&row(0.7, k)), Shortlist::Full);
            assert_eq!(shortlist(&row(0.0, k)), Shortlist::Bounded);
        }
        for k in [1, 20, 64] {
            assert_eq!(shortlist(&row(1.0, k)), Shortlist::Bounded);
        }
    }

    #[test]
    fn nucleus_coverage_uses_full_mass_and_excludes_cutoff_ties() {
        let mut p = SamplingParams {
            temperature: 0.5,
            top_k: -1,
            top_p: 0.95,
            ..SamplingParams::default()
        };
        assert_eq!(shortlist(&p), Shortlist::CheckNucleus);
        let stride = SPARSE_TOPK_PACK_STRIDE;
        let mut packed = vec![f32::NEG_INFINITY; 4 * stride];
        // Two ranks, two positions. A dominant token plus a diffuse tail on
        // both ranks. Row 0 fits, while the second row would discard real mass.
        for (i, row) in packed.chunks_exact_mut(stride).enumerate() {
            row[0] = 1.0;
            let head = if i % 2 == 0 { 0.96f32 } else { 0.94f32 };
            row[2 * SPARSE_TOPK_K] = 2.0 - head.ln();
        }
        assert!(covers_nucleus(&packed, 2, 0, &p));
        assert!(!covers_nucleus(&packed, 2, 1, &p));
        p.top_p = 0.96;
        assert!(!covers_nucleus(&packed, 2, 0, &p));
        p.top_p = 0.45;
        for row in packed.chunks_exact_mut(stride) {
            row[..SPARSE_TOPK_K].fill(0.0);
            row[2 * SPARSE_TOPK_K] = (SPARSE_TOPK_K as f32).ln();
        }
        assert!(!covers_nucleus(&packed, 2, 0, &p));
        assert!(!covers_nucleus(&packed[..stride], 1, 0, &p));
        assert!(!covers_nucleus(&[], 0, 0, &p));
        p.min_p = 0.01;
        assert_eq!(shortlist(&p), Shortlist::CheckNucleus);
        p.min_p = 1.0;
        assert_eq!(shortlist(&p), Shortlist::Full);
        p.min_p = f32::NAN;
        assert_eq!(shortlist(&p), Shortlist::Full);
    }

    #[test]
    fn min_p_exact_coverage_passes_when_all_survivors_fit_and_tails_below_cutoff() {
        // Official Mistral 5 default: T=1.0, top_p=1.0, top_k=-1, min_p=0.005.
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.005,
            ..SamplingParams::default()
        };
        assert_eq!(shortlist(&p), Shortlist::CheckNucleus);
        let stride = SPARSE_TOPK_PACK_STRIDE;
        let mut packed = vec![f32::NEG_INFINITY; 4 * stride];
        // Global max = 10.0 -> exact min_p cutoff ~= 4.7017, cutoff_safe ~= 4.7006.
        // Place exactly 64 survivors (40 on rank 0, 8 each on ranks 1..3), all tails = 4.0.
        let shard_counts = [40usize, 8, 8, 8];
        for (r, &cnt) in shard_counts.iter().enumerate() {
            let row = &mut packed[r * stride..(r + 1) * stride];
            for (i, slot) in row[..cnt].iter_mut().enumerate() {
                *slot = if r == 0 && i == 0 {
                    10.0
                } else {
                    6.0 - 0.01 * (i as f32)
                };
            }
            row[cnt..SPARSE_TOPK_K].fill(4.0);
            row[2 * SPARSE_TOPK_K] = 12.0;
        }
        assert!(covers_nucleus(&packed, 1, 0, &p));

        // Sparse masked shards with -Inf padding (< K valid tokens) also pass cleanly.
        let mut sparse = vec![f32::NEG_INFINITY; 4 * stride];
        sparse[0] = 10.0;
        sparse[1] = 8.0;
        sparse[2 * SPARSE_TOPK_K] = 10.2;
        assert!(covers_nucleus(&sparse, 1, 0, &p));
    }

    #[test]
    fn min_p_conservatively_rejects_high_tail_or_over_k_survivors() {
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.005,
            ..SamplingParams::default()
        };
        let stride = SPARSE_TOPK_PACK_STRIDE;

        // 1. Any shard tail >= cutoff_safe (~4.7006) must reject even if below exact 4.7017.
        let mut high_tail = vec![f32::NEG_INFINITY; 4 * stride];
        high_tail[0] = 10.0;
        high_tail[1..SPARSE_TOPK_K].fill(4.0);
        high_tail[2 * SPARSE_TOPK_K] = 11.0;
        let r3 = &mut high_tail[3 * stride..4 * stride];
        r3[..SPARSE_TOPK_K].fill(4.701);
        r3[2 * SPARSE_TOPK_K] = 11.0;
        assert!(!covers_nucleus(&high_tail, 1, 0, &p));

        // 2. > 64 combined survivors (33 on rank 0 + 32 on rank 1 = 65) rejects even when
        //    every shard's tail is strictly below cutoff_safe.
        let mut too_many = vec![f32::NEG_INFINITY; 4 * stride];
        for (r, cnt) in [(0usize, 33usize), (1, 32)] {
            let row = &mut too_many[r * stride..(r + 1) * stride];
            row[..cnt].fill(8.0);
            if r == 0 {
                row[0] = 10.0;
            }
            row[cnt..SPARSE_TOPK_K].fill(0.0);
            row[2 * SPARSE_TOPK_K] = 12.0;
        }
        assert!(!covers_nucleus(&too_many, 1, 0, &p));

        // 3. Non-finite LSE rejects safely.
        let mut bad_lse = vec![f32::NEG_INFINITY; 4 * stride];
        bad_lse[0] = 10.0;
        bad_lse[2 * SPARSE_TOPK_K] = f32::INFINITY;
        assert!(!covers_nucleus(&bad_lse, 1, 0, &p));
    }

    #[test]
    fn min_p_plus_top_p_combined_requires_full_min_p_coverage() {
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: -1,
            min_p: 0.005,
            ..SamplingParams::default()
        };
        assert_eq!(shortlist(&p), Shortlist::CheckNucleus);
        let stride = SPARSE_TOPK_PACK_STRIDE;

        // Complete min_p set (<= 64 survivors, all tails < cutoff_safe) passes.
        let mut ok = vec![f32::NEG_INFINITY; 4 * stride];
        ok[0] = 10.0;
        ok[1..10].fill(6.0);
        ok[10..SPARSE_TOPK_K].fill(3.0);
        ok[2 * SPARSE_TOPK_K] = 10.5;
        assert!(covers_nucleus(&ok, 1, 0, &p));

        // Even when top-1 holds >99% mass, >64 min_p survivors must reject so post-min_p
        // top_p normalization matches full-vocab `sample_tokens` exactly.
        let mut over = vec![f32::NEG_INFINITY; 4 * stride];
        for (r, cnt) in [(0usize, 33usize), (1, 32)] {
            let row = &mut over[r * stride..(r + 1) * stride];
            row[..cnt].fill(5.0);
            if r == 0 {
                row[0] = 10.0;
            }
            row[cnt..SPARSE_TOPK_K].fill(0.0);
            row[2 * SPARSE_TOPK_K] = 10.01;
        }
        assert!(!covers_nucleus(&over, 1, 0, &p));
    }

    #[test]
    fn skewed_tp4_nucleus_passes_beyond_per_shard_slot_cap() {
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: -1,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        let stride = SPARSE_TOPK_PACK_STRIDE;

        // Skewed TP4 distribution: 40 of the top-64 tokens sit on rank 0 and 8 each on
        // ranks 1..3 (64 high tokens with descending scores; 63 strictly > pivot_64).
        // Old per-shard `slots = 64/4 = 16` falsely rejected this row.
        let mut packed = vec![f32::NEG_INFINITY; 4 * stride];
        let counts = [40usize, 8, 8, 8];
        let mut global_idx = 0usize;
        for (r, &cnt) in counts.iter().enumerate() {
            let row = &mut packed[r * stride..(r + 1) * stride];
            let mut sum_shifted = 0.0f32;
            for slot in &mut row[..cnt] {
                let v = 10.0 - 0.01 * (global_idx as f32);
                *slot = v;
                sum_shifted += (v - 10.0).exp();
                global_idx += 1;
            }
            row[cnt..SPARSE_TOPK_K].fill(-10.0);
            // 99% of shard probability mass sits in its high tokens.
            row[2 * SPARSE_TOPK_K] = 10.0 + (sum_shifted / 0.99).ln();
        }
        assert!(covers_nucleus(&packed, 1, 0, &p));

        // 65 tokens tied at the top score across shards must reject (excludes cutoff ties).
        let mut tied = vec![f32::NEG_INFINITY; 4 * stride];
        for (r, cnt) in [(0usize, 33usize), (1, 32)] {
            let row = &mut tied[r * stride..(r + 1) * stride];
            row[..cnt].fill(5.0);
            row[cnt..SPARSE_TOPK_K].fill(0.0);
            row[2 * SPARSE_TOPK_K] = 5.0 + (cnt as f32).ln();
        }
        assert!(!covers_nucleus(&tied, 1, 0, &p));
    }

    #[test]
    fn coalesce_uncovered_rows_without_overwriting_bounded_neighbors() {
        let p = SamplingParams {
            temperature: 1.0,
            top_k: -1,
            top_p: 0.95,
            ..SamplingParams::default()
        };
        let bounded = SamplingParams {
            top_k: 20,
            ..p.clone()
        };
        let stride = SPARSE_TOPK_PACK_STRIDE;
        // Four sequences, three verify positions, two ranks. A block can
        // span a sequence boundary, but must skip all three bounded rows.
        let mut packed = vec![f32::NEG_INFINITY; 2 * 12 * stride];
        for (i, row) in packed.chunks_exact_mut(stride).enumerate() {
            row[0] = 0.0;
            row[2 * SPARSE_TOPK_K] = if matches!(i % 12, 1 | 4 | 10) {
                0.0
            } else {
                1.0
            };
        }
        let sampling = [p.clone(), p.clone(), bounded, p];
        assert_eq!(
            uncovered_rows(&packed, &sampling, 3),
            [0..1, 2..4, 5..6, 9..10, 11..12]
        );
    }
}
