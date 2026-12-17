// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Target sampling for deterministic speculative drafts for MTP-4 / DFlash2-7.

use std::ffi::c_void;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{self as ops_spec, OnecatTpMergeSampleDesc};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSampleDesc, OnecatStream,
    Session, stream_sync,
};

use crate::request::{MAX_TOP_LOGPROBS, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::PenaltyHistoryCsr;

use super::{
    SEED_STEP_MIX, SPARSE_TOPK_K, SamplerBuffers, apply_penalties_bias_and_mask, shard_vocab_range,
    try_gather_shortlist, validate_seeds,
};

const FULL_VOCAB_SPEC_MAX_CHUNK_ROWS: usize = 32;

pub(super) fn full_vocab_chunks(
    runs: &[Range<usize>],
    capacity: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    runs.iter().flat_map(move |run| {
        run.clone()
            .step_by(capacity)
            .map(move |start| (start, (run.end - start).min(capacity)))
    })
}

/// Target sampling and verification for MTP-4 / DFlash2-7 rounds.
pub(in crate::engine) type SpecRejectionOutput =
    (Vec<i32>, Vec<i32>, Option<Vec<Option<TokenLogprobInfo>>>);

struct SpecSampleSlabPtrs {
    temps: *const f32,
    top_ps: *const f32,
    top_ks: *const i32,
    min_ps: *const f32,
    seeds: *const u64,
}

fn upload_spec_sample_slab(
    sb: &mut SamplerBuffers,
    sampling: &[SamplingParams],
    seq_seeds: &[u64],
    vk: usize,
    total_rows: usize,
    stream: OnecatStream,
) -> Result<SpecSampleSlabPtrs> {
    let stride = total_rows.max(1).next_multiple_of(16);
    let h_slab = sb
        .h_spec_sample_slab
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 h_spec_sample_slab"))?;
    let d_slab = sb
        .d_spec_sample_slab
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_sample_slab"))?;
    let total_u32 = 6 * stride;
    if total_u32 > h_slab.len() || total_u32 * 4 > d_slab.len() {
        bail!("spec sample slab overflow: need {total_u32} u32s");
    }
    let mut row = 0usize;
    for (p, &seed) in sampling.iter().zip(seq_seeds) {
        let mut offset = seed ^ p.seed;
        for _ in 0..vk {
            let s = p.seed ^ offset;
            offset = offset.wrapping_add(SEED_STEP_MIX);
            h_slab[row] = p.temperature.to_bits();
            h_slab[stride + row] = p.top_p.to_bits();
            h_slab[2 * stride + row] = p.top_k as u32;
            h_slab[3 * stride + row] = p.min_p.to_bits();
            h_slab[4 * stride + 2 * row] = s as u32;
            h_slab[4 * stride + 2 * row + 1] = (s >> 32) as u32;
            row += 1;
        }
    }
    while row < total_rows {
        h_slab[row] = 0.0f32.to_bits();
        h_slab[stride + row] = 1.0f32.to_bits();
        h_slab[2 * stride + row] = 1u32;
        h_slab[3 * stride + row] = 0.0f32.to_bits();
        h_slab[4 * stride + 2 * row] = 0u32;
        h_slab[4 * stride + 2 * row + 1] = 0u32;
        row += 1;
    }
    d_slab.copy_from_host_slice(&h_slab[..total_u32], stream)?;
    Ok(SpecSampleSlabPtrs {
        temps: DevicePtr::from_buf(d_slab).as_typed_ptr::<f32>(),
        top_ps: DevicePtr::from_buf_offset(d_slab, stride * 4).as_typed_ptr::<f32>(),
        top_ks: DevicePtr::from_buf_offset(d_slab, 2 * stride * 4).as_typed_ptr::<i32>(),
        min_ps: DevicePtr::from_buf_offset(d_slab, 3 * stride * 4).as_typed_ptr::<f32>(),
        seeds: DevicePtr::from_buf_offset(d_slab, 4 * stride * 4).as_typed_ptr::<u64>(),
    })
}

/// Zero-bubble non-greedy speculative verification over pre-gathered exact-FP16-certified
/// Top-K candidates (`1 <= top_k <= 32`, no logprobs/penalties/bias/masks):
///   1. Rank 0 uploads all sampling params in ONE 64B-aligned pinned H2D slab and launches
///      `tp_merge_topk_and_sample` on `stream`.
///   2. All ranks immediately enqueue `launch_sync` (`MTP_SYNC_GRAPH`) on `stream`.
///   3. Rank 0 reads `actual_rows` sampled tokens on `copy_stream` (overlapped with sync);
///      ranks 1..N return immediately with zero host `stream_sync` (identical to greedy).
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn execute_pre_gathered_spec_rejection<F>(
    sess: &Session,
    rank: usize,
    world_size: usize,
    sharded: bool,
    gathered_vals: *const f32,
    gathered_ids: *const i32,
    graph_rows: i32,
    top_k: i32,
    sb: &mut SamplerBuffers,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    num_seqs: i32,
    verify_k: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
    mut launch_sync: F,
) -> Result<SpecRejectionOutput>
where
    F: FnMut(OnecatStream) -> Result<bool>,
{
    let n_seqs = num_seqs as usize;
    let vk = verify_k.max(1) as usize;
    validate_seeds(sampling, seq_seeds, n_seqs)?;
    let actual_rows = n_seqs * vk;
    let total_rows = (graph_rows as usize).max(actual_rows);
    if actual_rows == 0 {
        return Ok((Vec::new(), Vec::new(), None));
    }
    if total_rows > sb.max_rows || n_seqs > sb.max_batch {
        bail!(
            "pre-gathered spec rejection rows {total_rows} exceed capacity {}",
            sb.max_rows
        );
    }

    if rank == 0 {
        let copy_stream = sess.copy_stream();
        // Overlap the 384B pinned H2D on `copy_stream` with the in-flight `verify_l1_39` graph on
        // `stream` so there is ZERO Compute -> CopyEngine -> Compute stall before sampling!
        let slab = upload_spec_sample_slab(sb, sampling, seq_seeds, vk, total_rows, copy_stream)?;
        let h2d_ev = sb
            .spec_d2h_done_ev
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 spec_d2h_done_ev"))?;
        h2d_ev.record(copy_stream)?;
        ops_mem::stream_wait_event(stream, h2d_ev)?;
        let out_tokens = sb
            .d_spec_scratch_tokens
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_scratch_tokens"))?;
        let merge = OnecatTpMergeSampleDesc {
            gathered_vals,
            gathered_ids,
            temperatures: slab.temps,
            top_ps: slab.top_ps,
            top_ks: slab.top_ks,
            min_ps: slab.min_ps,
            seeds: slab.seeds,
            out_token_ids: out_tokens.as_mut_ptr() as *mut i32,
            tp_size: if sharded { world_size as i32 } else { 1 },
            num_rows: total_rows as i32,
            k: top_k,
            ..OnecatTpMergeSampleDesc::default()
        };
        ops_spec::tp_merge_topk_and_sample(&merge, stream)?;
        sb.spec_sample_done_ev
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 spec_sample_done_ev"))?
            .record(stream)?;
    }

    // Overlap MTP_SYNC_GRAPH on `stream` with Rank 0's `copy_stream` D2H + host match!
    let _ = launch_sync(stream)?;

    if rank == 0 {
        let copy_stream = sess.copy_stream();
        let done_ev = sb
            .spec_sample_done_ev
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 spec_sample_done_ev"))?;
        let d2h_ev = sb
            .spec_d2h_done_ev
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 spec_d2h_done_ev"))?;
        let out_tokens = sb
            .d_spec_scratch_tokens
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_scratch_tokens"))?;
        let h_out = sb
            .h_spec_out_tokens
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 h_spec_out_tokens"))?;
        ops_mem::stream_wait_event(copy_stream, done_ev)?;
        out_tokens.copy_to_host_slice(&mut h_out[..actual_rows], copy_stream)?;
        d2h_ev.record(copy_stream)?;
        d2h_ev.sync()?;
        let (counts, accepted_tokens) =
            match_spec_samples(draft_tokens, &h_out[..actual_rows], n_seqs, vk);
        Ok((counts, accepted_tokens, None))
    } else if !sharded || world_size <= 1 {
        stream_sync(stream)?;
        Ok((Vec::new(), Vec::new(), None))
    } else {
        Ok((Vec::new(), Vec::new(), None))
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn execute_sparse_spec_rejection(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &mut SamplerBuffers,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    penalty_csr: Option<&PenaltyHistoryCsr>,
    num_seqs: i32,
    verify_k: i32,
    vocab_size: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
) -> Result<SpecRejectionOutput> {
    execute_sparse_spec_rejection_masked(
        sess,
        rank,
        world_size,
        comm,
        logits_ptr,
        sharded,
        sb,
        draft_tokens,
        sampling,
        penalty_csr,
        &[],
        num_seqs,
        verify_k,
        vocab_size,
        seq_seeds,
        stream,
    )
}

/// Apply penalties and per-row grammar masks before drawing target tokens.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn execute_sparse_spec_rejection_masked(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &mut SamplerBuffers,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    penalty_csr: Option<&PenaltyHistoryCsr>,
    token_masks: &[Option<(Arc<dyn TokenMaskProvider>, String)>],
    num_seqs: i32,
    verify_k: i32,
    vocab_size: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
) -> Result<SpecRejectionOutput> {
    validate_seeds(sampling, seq_seeds, num_seqs as usize)?;
    let total_rows = (num_seqs as usize) * (verify_k as usize);
    if total_rows == 0 {
        return Ok((Vec::new(), Vec::new(), None));
    }
    if total_rows > sb.max_rows || (num_seqs as usize) > sb.max_batch {
        bail!(
            "spec rejection rows {total_rows} exceed SamplerBuffers capacity {}",
            sb.max_rows
        );
    }
    let (local_vocab, vocab_offset) = shard_vocab_range(vocab_size, rank, world_size, sharded);
    apply_penalties_bias_and_mask(
        sess,
        rank,
        world_size,
        comm,
        logits_ptr,
        sharded,
        sb,
        sampling,
        penalty_csr,
        token_masks,
        draft_tokens,
        num_seqs,
        verify_k,
        local_vocab,
        vocab_offset,
        vocab_size,
        stream,
    )?;

    // MTP and DFlash propose deterministic tokens. Draw from the target at
    // each absolute output position, just as in standard decoding. Accept
    // matching drafts up to the first mismatch and emit that draw (or the
    // bonus token). This keeps the random draws independent of round width.
    let gathered = try_gather_shortlist(
        rank,
        world_size,
        comm,
        logits_ptr,
        sharded,
        sb,
        sampling,
        total_rows as i32,
        verify_k,
        local_vocab,
        vocab_offset,
        stream,
    )?;
    let (packed, full_rows) = match gathered {
        Some(batch) => (Some(batch.packed), batch.uncovered),
        None => (None, std::iter::once(0..total_rows).collect()),
    };
    let n_seqs = num_seqs as usize;
    let vk = verify_k.max(1) as usize;
    if (sharded || rank == 0) && logits_ptr.is_null() {
        bail!("spec rejection: null logits_ptr on active rank {rank}");
    }
    let want_logprobs = sampling.iter().any(|s| s.logprobs || s.top_logprobs > 0);
    let max_top_lp = sampling
        .iter()
        .map(|s| s.top_logprobs)
        .max()
        .unwrap_or(0)
        .min(MAX_TOP_LOGPROBS);

    let need_gather = !full_rows.is_empty() && sharded && world_size > 1;
    let chunk_rows_cap = if need_gather {
        let longest = full_rows.iter().map(Range::len).max().unwrap_or(total_rows);
        FULL_VOCAB_SPEC_MAX_CHUNK_ROWS.max(vk).min(longest)
    } else {
        total_rows
    };
    let full_v = vocab_size as usize;
    let local_v = local_vocab as usize;
    let d_full_tmp = if need_gather {
        Some(sess.alloc_buffer(chunk_rows_cap * full_v * 2)?)
    } else {
        None
    };

    let slab_ptrs = if rank == 0 {
        Some(upload_spec_sample_slab(
            sb, sampling, seq_seeds, vk, total_rows, stream,
        )?)
    } else {
        None
    };
    let r0_bufs = if rank == 0 {
        Some(resolve_rank0_spec_bufs(sb)?)
    } else {
        None
    };

    let dt = OnecatDtype::ONECAT_DTYPE_FP16;
    if let (Some(gathered_ptr), Some(b0), Some(sp)) = (packed, &r0_bufs, &slab_ptrs) {
        // The standard sparse sampler also returns the requested logprobs.
        // Avoid a second merge and an independent draw for the same row.
        let merge = OnecatTpMergeSampleDesc {
            gathered_packed: gathered_ptr,
            temperatures: sp.temps,
            top_ps: sp.top_ps,
            top_ks: sp.top_ks,
            min_ps: sp.min_ps,
            seeds: sp.seeds,
            out_token_ids: b0.out_tokens.as_mut_ptr() as *mut i32,
            out_token_logprobs: if want_logprobs {
                b0.out_lp.as_mut_ptr() as *mut f32
            } else {
                ptr::null_mut()
            },
            out_top_logprob_vals: if max_top_lp > 0 {
                b0.out_tlp_v.as_mut_ptr() as *mut f32
            } else {
                ptr::null_mut()
            },
            out_top_logprob_ids: if max_top_lp > 0 {
                b0.out_tlp_i.as_mut_ptr() as *mut i32
            } else {
                ptr::null_mut()
            },
            top_logprobs_n: max_top_lp as i32,
            tp_size: if sharded { world_size as i32 } else { 1 },
            num_rows: total_rows as i32,
            k: SPARSE_TOPK_K as i32,
            ..OnecatTpMergeSampleDesc::default()
        };
        ops_spec::tp_merge_topk_and_sample(&merge, stream)?;
    }
    // On the same stream overwrite provisional samples and logprobs only
    // where the shortlist could not certify the requested probability mass.
    for (row_start, chunk_rows) in full_vocab_chunks(&full_rows, chunk_rows_cap) {
        let chunk_logits_ptr = if let Some(ref full_buf) = d_full_tmp {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            for r in 0..chunk_rows {
                let src = DevicePtr::from_raw(logits_ptr).byte_add((row_start + r) * local_v * 2);
                let dst = DeviceMutPtr::from_buf_offset(full_buf, r * full_v * 2);
                ops_comm::all_gather(c, src, dst, local_v, dt, stream)?;
            }
            full_buf.as_ptr()
        } else {
            DevicePtr::from_raw(logits_ptr)
                .byte_add(row_start * full_v * 2)
                .as_ptr()
        };

        if let (Some(b0), Some(sp)) = (&r0_bufs, &slab_ptrs) {
            let off4 = row_start * 4;
            let off8 = row_start * 8;
            let off_tlp = row_start * max_top_lp * 4;
            let sample_desc = OnecatSampleDesc {
                logits: chunk_logits_ptr,
                out_token_ids: DeviceMutPtr::from_buf_offset(b0.out_tokens, off4)
                    .as_typed_mut_ptr::<i32>(),
                temperatures: DevicePtr::from_typed(sp.temps)
                    .byte_add(off4)
                    .as_typed_ptr::<f32>(),
                top_ps: DevicePtr::from_typed(sp.top_ps)
                    .byte_add(off4)
                    .as_typed_ptr::<f32>(),
                top_ks: DevicePtr::from_typed(sp.top_ks)
                    .byte_add(off4)
                    .as_typed_ptr::<i32>(),
                seed: 0,
                step_offset: 0,
                batch_size: chunk_rows as i32,
                vocab_size,
                logits_fp32: false,
                min_ps: DevicePtr::from_typed(sp.min_ps)
                    .byte_add(off4)
                    .as_typed_ptr::<f32>(),
                seeds: DevicePtr::from_typed(sp.seeds)
                    .byte_add(off8)
                    .as_typed_ptr::<u64>(),
                out_token_logprobs: if want_logprobs {
                    DeviceMutPtr::from_buf_offset(b0.out_lp, off4).as_typed_mut_ptr::<f32>()
                } else {
                    ptr::null_mut()
                },
                out_top_logprob_vals: if max_top_lp > 0 {
                    DeviceMutPtr::from_buf_offset(b0.out_tlp_v, off_tlp).as_typed_mut_ptr::<f32>()
                } else {
                    ptr::null_mut()
                },
                out_top_logprob_ids: if max_top_lp > 0 {
                    DeviceMutPtr::from_buf_offset(b0.out_tlp_i, off_tlp).as_typed_mut_ptr::<i32>()
                } else {
                    ptr::null_mut()
                },
                top_logprobs_n: max_top_lp as i32,
            };
            ops_spec::sample_tokens(&sample_desc, stream)?;
        }
    }

    if let Some(b0) = r0_bufs {
        let mut sampled_tokens = vec![0i32; total_rows];
        b0.out_tokens
            .copy_to_host_slice(&mut sampled_tokens, stream)?;
        let mut lp_vals = if want_logprobs {
            vec![0.0f32; total_rows]
        } else {
            Vec::new()
        };
        let mut top_vals = if max_top_lp > 0 {
            vec![0.0f32; total_rows * max_top_lp]
        } else {
            Vec::new()
        };
        let mut top_ids = if max_top_lp > 0 {
            vec![-1i32; total_rows * max_top_lp]
        } else {
            Vec::new()
        };
        if want_logprobs {
            b0.out_lp.copy_to_host_slice(&mut lp_vals, stream)?;
        }
        if max_top_lp > 0 {
            b0.out_tlp_v.copy_to_host_slice(&mut top_vals, stream)?;
            b0.out_tlp_i.copy_to_host_slice(&mut top_ids, stream)?;
        }
        stream_sync(stream)?;
        drop(d_full_tmp);
        let (counts, accepted_tokens) =
            match_spec_samples(draft_tokens, &sampled_tokens, n_seqs, vk);
        let logprobs = want_logprobs.then(|| {
            build_spec_logprob_infos(sampling, vk, &lp_vals, &top_vals, &top_ids, max_top_lp)
        });
        Ok((counts, accepted_tokens, logprobs))
    } else {
        stream_sync(stream)?;
        drop(d_full_tmp);
        Ok((Vec::new(), Vec::new(), None))
    }
}

struct Rank0SpecBufs<'a> {
    out_tokens: &'a DeviceBuffer,
    out_lp: &'a DeviceBuffer,
    out_tlp_v: &'a DeviceBuffer,
    out_tlp_i: &'a DeviceBuffer,
}

fn resolve_rank0_spec_bufs(sb: &SamplerBuffers) -> Result<Rank0SpecBufs<'_>> {
    Ok(Rank0SpecBufs {
        out_tokens: sb
            .d_spec_scratch_tokens
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_scratch_tokens"))?,
        out_lp: sb
            .d_out_logprobs
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_logprobs"))?,
        out_tlp_v: sb
            .d_out_top_lp_vals
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_vals"))?,
        out_tlp_i: sb
            .d_out_top_lp_ids
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_ids"))?,
    })
}

/// Expands per-sequence float sampling parameter `[num_seqs]` into `[num_seqs * verify_k]`.
#[cfg(test)]
pub(super) fn expand_row_f32(
    sampling: &[SamplingParams],
    verify_k: usize,
    extract: impl Fn(&SamplingParams) -> f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(sampling.len().saturating_mul(verify_k));
    for p in sampling {
        let val = extract(p);
        for _ in 0..verify_k {
            out.push(val);
        }
    }
    out
}

/// Expands per-sequence integer sampling parameter `[num_seqs]` into `[num_seqs * verify_k]`.
#[cfg(test)]
pub(super) fn expand_row_i32(
    sampling: &[SamplingParams],
    verify_k: usize,
    extract: impl Fn(&SamplingParams) -> i32,
) -> Vec<i32> {
    let mut out = Vec::with_capacity(sampling.len().saturating_mul(verify_k));
    for p in sampling {
        let val = extract(p);
        for _ in 0..verify_k {
            out.push(val);
        }
    }
    out
}

/// Derives independent per-verify-position deterministic PRNG seeds `[num_seqs * verify_k]` for
/// the GPU samplers (batch-position invariant; `j == 0` preserves exact `seq_seeds[s]`).
#[cfg(test)]
pub(super) fn expand_spec_row_seeds(
    sampling: &[SamplingParams],
    seq_seeds: &[u64],
    verify_k: usize,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(seq_seeds.len().saturating_mul(verify_k));
    for (params, &seed) in sampling.iter().zip(seq_seeds) {
        // Undo the base-seed XOR before advancing the absolute token position.
        // XORing a second relative offset would cancel it when step == j.
        let mut offset = seed ^ params.seed;
        for _ in 0..verify_k {
            out.push(params.seed ^ offset);
            offset = offset.wrapping_add(SEED_STEP_MIX);
        }
    }
    out
}

/// Exact deterministic-draft speculative acceptance over target-distribution draws
/// `[num_seqs * verify_k]` from either GPU sampler.
pub(super) fn match_spec_samples(
    draft_tokens: &[i32],
    sampled_tokens: &[i32],
    num_seqs: usize,
    verify_k: usize,
) -> (Vec<i32>, Vec<i32>) {
    let vk = verify_k.max(1);
    let k = vk.saturating_sub(1);
    let mut counts = vec![1i32; num_seqs];
    let mut out_tokens = vec![0i32; num_seqs * vk];
    for (s, count) in counts.iter_mut().enumerate() {
        let row_base = s * vk;
        let draft_base = s * k;
        let mut accepted_drafts = 0usize;
        while accepted_drafts < k
            && draft_base + accepted_drafts < draft_tokens.len()
            && row_base + accepted_drafts < sampled_tokens.len()
            && sampled_tokens[row_base + accepted_drafts]
                == draft_tokens[draft_base + accepted_drafts]
        {
            out_tokens[row_base + accepted_drafts] = draft_tokens[draft_base + accepted_drafts];
            accepted_drafts += 1;
        }
        if row_base + accepted_drafts < sampled_tokens.len() {
            out_tokens[row_base + accepted_drafts] = sampled_tokens[row_base + accepted_drafts];
        }
        *count = (accepted_drafts + 1) as i32;
    }
    (counts, out_tokens)
}

/// Expands per-sequence temperatures `[num_seqs]` into per-verify-row `[num_seqs * verify_k]`
/// layout expected by `onecat_tp_merge_topk_and_sample`.
#[cfg(test)]
pub(super) fn expand_row_temperatures(sampling: &[SamplingParams], verify_k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(sampling.len().saturating_mul(verify_k));
    for p in sampling {
        for _ in 0..verify_k {
            out.push(p.temperature);
        }
    }
    out
}

/// Packs per-verify-row exact logprobs and top-k candidate `(token_id, logprob)` pairs into
/// `Vec<Option<TokenLogprobInfo>>` aligned with `[num_seqs, verify_k]`.
pub(super) fn build_spec_logprob_infos(
    sampling: &[SamplingParams],
    verify_k: usize,
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    let total_rows = sampling.len().saturating_mul(verify_k);
    let mut infos = Vec::with_capacity(total_rows);
    for (s, sp) in sampling.iter().enumerate() {
        let req_lp = sp.logprobs || sp.top_logprobs > 0;
        let take_n = sp.top_logprobs.min(max_top_lp);
        for j in 0..verify_k {
            let row = s * verify_k + j;
            if req_lp {
                let mut tops = Vec::with_capacity(take_n);
                if take_n > 0 && max_top_lp > 0 {
                    let base = row * max_top_lp;
                    for m in 0..take_n {
                        let id = top_ids[base + m];
                        if id >= 0 {
                            tops.push((id, top_vals[base + m]));
                        }
                    }
                }
                infos.push(Some(TokenLogprobInfo {
                    logprob: lp_vals[row],
                    top_logprobs: tops,
                }));
            } else {
                infos.push(None);
            }
        }
    }
    infos
}
