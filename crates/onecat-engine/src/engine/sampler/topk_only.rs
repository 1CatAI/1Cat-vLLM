// SPDX-License-Identifier: Apache-2.0
//! Sampling from packed candidate lists instead of full logits, with a check that nothing outside
//! the lists could have been sampled.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream};

use crate::request::SamplingParams;

use super::spec::{SpecRejectionOutput, sample_gathered_rows};
use super::{SPARSE_TOPK_K, SPARSE_TOPK_PACK_STRIDE, SamplerBuffers, validate_seeds};

impl SamplerBuffers {
    /// Where a runner leaves this rank's packed top-64 rows (`ModelRunner::sampled_topk`).
    pub(in crate::engine) fn local_packed(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_local_packed)
    }
}

/// Gathers every shard's `d_local_packed` rows and returns where the packed lists are.
pub(super) fn gather_packed_topk(
    world_size: usize,
    comm: Option<&Comm>,
    sharded: bool,
    sb: &SamplerBuffers,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<*const u32> {
    if sharded && world_size > 1 {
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
        Ok(d_gather.as_ptr() as *const u32)
    } else {
        Ok(sb.d_local_packed.as_ptr() as *const u32)
    }
}

/// Rejection sampling over packed rows that the runner already left in `sb.d_local_packed`
/// ([`onecat_models::ModelRunner::sampled_topk`]). `Ok(None)`: some row could need a token that is
/// not in its list, so the round must be sampled again from exact logits. All ranks decide alike
/// because all of them read the same gathered lists; the draws do not depend on the attempt.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn execute_sampled_topk_rejection(
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    sharded: bool,
    sb: &SamplerBuffers,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    num_seqs: i32,
    verify_k: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
) -> Result<Option<SpecRejectionOutput>> {
    validate_seeds(sampling, seq_seeds, num_seqs as usize)?;
    let rows = (num_seqs as usize) * (verify_k as usize);
    let temperatures: Vec<f32> = sampling.iter().map(|s| s.temperature).collect();
    sb.d_temperatures
        .copy_from_host_slice(&temperatures, stream)?;
    let gathered = gather_packed_topk(world_size, comm, sharded, sb, rows as i32, stream)?;
    let out = sample_gathered_rows(
        rank,
        world_size,
        sharded,
        sb,
        gathered,
        draft_tokens,
        sampling,
        num_seqs,
        verify_k,
        seq_seeds,
        stream,
    )?;
    let shards = if sharded { world_size } else { 1 };
    let mut lists = vec![0u32; shards * rows * SPARSE_TOPK_PACK_STRIDE];
    match sb.d_gather_packed.as_ref() {
        Some(all) if shards > 1 => all.copy_to_host_slice(&mut lists, stream)?,
        _ => sb.d_local_packed.copy_to_host_slice(&mut lists, stream)?,
    }
    let complete = sampling.iter().enumerate().all(|(s, params)| {
        params.candidate_rank().is_some_and(|rank| {
            (s * verify_k as usize..(s + 1) * verify_k as usize)
                .all(|row| row_lists_cover_rank(&lists, shards, rows, row, rank))
        })
    });
    if !complete {
        tracing::debug!(rows, "sampled top-k not certified; using exact logits");
    }
    Ok(complete.then_some(out))
}

/// Whether the `rank`-th best listed logit of `row` beats what any unlisted token can have, i.e.
/// the ceiling that every shard leaves in its probe slot.
fn row_lists_cover_rank(
    lists: &[u32],
    shards: usize,
    rows: usize,
    row: usize,
    rank: usize,
) -> bool {
    let shard = |s: usize| {
        let at = (s * rows + row) * SPARSE_TOPK_PACK_STRIDE;
        &lists[at..at + SPARSE_TOPK_PACK_STRIDE]
    };
    let ceiling = (0..shards)
        .map(|s| f32::from_bits(shard(s)[2 * SPARSE_TOPK_K + 1]))
        .fold(f32::NEG_INFINITY, f32::max);
    let above = (0..shards)
        .flat_map(|s| &shard(s)[..SPARSE_TOPK_K])
        .filter(|&&v| f32::from_bits(v) > ceiling)
        .count();
    rank >= 1 && ceiling.is_finite() && above >= rank
}

#[cfg(test)]
mod sampled_topk_tests {
    use super::*;

    /// Two shards, one row: shard lists of three logits each and their ceilings.
    fn lists(a: [f32; 3], ceil_a: f32, b: [f32; 3], ceil_b: f32) -> Vec<u32> {
        let mut out = Vec::new();
        for (vals, ceil) in [(a, ceil_a), (b, ceil_b)] {
            let mut row = vec![f32::NEG_INFINITY.to_bits(); SPARSE_TOPK_PACK_STRIDE];
            for (slot, v) in row.iter_mut().zip(vals) {
                *slot = v.to_bits();
            }
            row[2 * SPARSE_TOPK_K + 1] = ceil.to_bits();
            out.extend(row);
        }
        out
    }

    #[test]
    fn a_row_is_covered_only_while_its_listed_logits_beat_every_shard_ceiling() {
        let l = lists([20.0, 12.0, 9.0], 8.0, [15.0, 11.0, 10.0], 10.5);
        // 20, 15, 12 and 11 beat the higher ceiling (10.5); 10 and 9 do not.
        assert!(row_lists_cover_rank(&l, 2, 1, 0, 1));
        assert!(row_lists_cover_rank(&l, 2, 1, 0, 4));
        assert!(!row_lists_cover_rank(&l, 2, 1, 0, 5));
        assert!(!row_lists_cover_rank(&l, 2, 1, 0, 0));
        let broken = lists(
            [20.0, 12.0, 9.0],
            f32::NAN,
            [15.0, 11.0, 10.0],
            f32::INFINITY,
        );
        assert!(!row_lists_cover_rank(&broken, 2, 1, 0, 1));
    }

    #[test]
    fn only_requests_that_stay_inside_the_list_use_it() {
        let base = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            ..SamplingParams::default()
        };
        assert_eq!(base.candidate_rank(), Some(20));
        let with = |f: fn(&mut SamplingParams)| {
            let mut s = base.clone();
            f(&mut s);
            s.candidate_rank()
        };
        assert_eq!(with(|s| s.temperature = 0.0), Some(1));
        assert_eq!(with(|s| s.top_k = 32), Some(32));
        for changed in [
            with(|s| s.top_k = 33),
            with(|s| s.top_k = -1),
            with(|s| s.top_k = 0),
            with(|s| s.logprobs = true),
            with(|s| s.top_logprobs = 1),
            with(|s| s.presence_penalty = 0.5),
            with(|s| s.repetition_penalty = 1.1),
            with(|s| s.logit_bias = vec![(7, 1.0)]),
        ] {
            assert_eq!(changed, None);
        }
    }
}
