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
    } else if top_k <= 0 && min_p == 0.0 && top_p > 0.0 && top_p < 1.0 {
        Shortlist::CheckNucleus
    } else {
        Shortlist::Full
    }
}

fn shortlist(p: &SamplingParams) -> Shortlist {
    shortlist_for(p.temperature, p.top_p, p.top_k, p.min_p)
}

/// Each shard contributes its sorted scores, IDs, temperature-scaled full LSE
/// and probe. Only count scores strictly above every shard's first omitted
/// score. This fits in K even across ties. If the lower bound misses top-p,
/// or is too close to call with FP32 LSEs, use the full-vocabulary sampler.
pub(crate) fn covers_nucleus_for(
    packed: &[f32],
    rows: usize,
    row: usize,
    temperature: f32,
    top_p: f32,
) -> bool {
    let stride = SPARSE_TOPK_PACK_STRIDE;
    let Some(rank_stride) = rows.checked_mul(stride) else {
        return false;
    };
    if row >= rows || packed.len() < rank_stride || !packed.len().is_multiple_of(rank_stride) {
        return false;
    }
    let shards = packed.chunks_exact(rank_stride);
    let slots = (SPARSE_TOPK_K / shards.len()).min(SPARSE_TOPK_K - 1);
    let mut pivot = f32::NEG_INFINITY;
    let mut max_lse = f32::NEG_INFINITY;
    for shard in shards.clone() {
        let scores = &shard[row * stride..];
        let lse = scores[2 * SPARSE_TOPK_K];
        if lse.is_nan() || lse == f32::INFINITY {
            return false;
        }
        max_lse = max_lse.max(lse);
        pivot = pivot.max(scores[slots]);
    }
    if !max_lse.is_finite() {
        return false;
    }
    let mut total = 0.0;
    let mut covered = 0.0;
    let inv_t = temperature.recip();
    for shard in shards {
        let scores = &shard[row * stride..];
        total += (scores[2 * SPARSE_TOPK_K] - max_lse).exp();
        for &v in &scores[..slots] {
            if v <= pivot {
                break;
            }
            covered += (v * inv_t - max_lse).exp();
        }
    }
    let margin = 2e-4 + 8.0 * f32::EPSILON * max_lse.abs();
    covered.is_finite() && covered > total * (top_p + margin)
}

fn covers_nucleus(packed: &[f32], rows: usize, row: usize, p: &SamplingParams) -> bool {
    covers_nucleus_for(packed, rows, row, p.temperature, p.top_p)
}

pub(super) struct GatheredShortlist {
    pub packed: *const u32,
    /// Contiguous verify rows requiring a full-vocabulary draw.
    pub uncovered: Vec<Range<usize>>,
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
    stream: OnecatStream,
) -> Result<Option<GatheredShortlist>> {
    if rows_per_seq <= 0
        || sampling.len().checked_mul(rows_per_seq as usize) != Some(num_rows as usize)
    {
        bail!("invalid shortlist row dimensions");
    }
    if num_rows as usize > sb.max_rows || sampling.iter().any(|p| shortlist(p) == Shortlist::Full) {
        return Ok(None);
    }
    if sharded || rank == 0 {
        if logits_ptr.is_null() {
            bail!("local_topk_fp16: null logits_ptr on active rank {rank}");
        }
        let temperatures: Vec<_> = sampling.iter().map(|p| p.temperature).collect();
        sb.d_temperatures
            .copy_from_host_slice(&temperatures, stream)?;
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
    if (sharded || rank == 0)
        && sampling
            .iter()
            .any(|p| shortlist(p) == Shortlist::CheckNucleus)
    {
        let ranks = if sharded { world_size } else { 1 };
        let rows = num_rows as usize;
        let mut host = vec![0.0f32; ranks * rows * SPARSE_TOPK_PACK_STRIDE];
        packed.copy_to_host_slice(&mut host, stream)?;
        stream_sync(stream)?;
        uncovered = uncovered_rows(&host, sampling, rows_per_seq as usize);
        if uncovered.first() == Some(&(0..rows)) {
            return Ok(None);
        }
    }
    Ok(Some(GatheredShortlist {
        packed: packed.as_ptr() as *const u32,
        uncovered,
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
        assert_eq!(shortlist(&p), Shortlist::Full);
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
