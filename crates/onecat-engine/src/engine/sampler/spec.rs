// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Target sampling for deterministic speculative drafts for MTP-4 / DFlash2-7.

use std::ffi::c_void;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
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

pub(crate) fn full_vocab_chunks(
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

#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn execute_sparse_spec_rejection(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &SamplerBuffers,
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
    sb: &SamplerBuffers,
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
    let full_logits_guard = if need_gather {
        let mut guard = sb
            .d_full_spec_logits
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers d_full_spec_logits lock poisoned"))?;
        let need_bytes = chunk_rows_cap * full_v * 2;
        if guard.as_ref().is_none_or(|b| b.len() < need_bytes) {
            *guard = Some(sess.alloc_buffer(need_bytes)?);
        }
        Some(guard)
    } else {
        None
    };

    let r0_bufs = if rank == 0 {
        let b0 = resolve_rank0_spec_bufs(sb)?;
        let row_temps = expand_row_temperatures(sampling, vk);
        let row_top_ps = expand_row_f32(sampling, vk, |p| p.top_p);
        let row_top_ks = expand_row_i32(sampling, vk, |p| p.top_k);
        let row_min_ps = expand_row_f32(sampling, vk, |p| p.min_p);
        let row_seeds = expand_spec_row_seeds(sampling, seq_seeds, vk);
        b0.row_temps.copy_from_host_slice(&row_temps, stream)?;
        b0.top_ps.copy_from_host_slice(&row_top_ps, stream)?;
        b0.top_ks.copy_from_host_slice(&row_top_ks, stream)?;
        b0.min_ps.copy_from_host_slice(&row_min_ps, stream)?;
        b0.seeds.copy_from_host_slice(&row_seeds, stream)?;
        Some(b0)
    } else {
        None
    };

    let dt = OnecatDtype::ONECAT_DTYPE_FP16;
    if let (Some(gathered_ptr), Some(b0)) = (packed, &r0_bufs) {
        // The standard sparse sampler also returns the requested logprobs.
        // Avoid a second merge and an independent draw for the same row.
        let merge = OnecatTpMergeSampleDesc {
            gathered_packed: gathered_ptr,
            temperatures: b0.row_temps.as_ptr() as *const f32,
            top_ps: b0.top_ps.as_ptr() as *const f32,
            top_ks: b0.top_ks.as_ptr() as *const i32,
            min_ps: b0.min_ps.as_ptr() as *const f32,
            seeds: b0.seeds.as_ptr() as *const u64,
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
        let chunk_logits_ptr = if let Some(full_buf) =
            full_logits_guard.as_deref().and_then(|opt| opt.as_ref())
        {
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

        if let Some(ref b0) = r0_bufs {
            let off4 = row_start * 4;
            let off8 = row_start * 8;
            let off_tlp = row_start * max_top_lp * 4;
            let sample_desc = OnecatSampleDesc {
                logits: chunk_logits_ptr,
                out_token_ids: DeviceMutPtr::from_buf_offset(b0.out_tokens, off4)
                    .as_typed_mut_ptr::<i32>(),
                temperatures: DevicePtr::from_buf_offset(b0.row_temps, off4).as_typed_ptr::<f32>(),
                top_ps: DevicePtr::from_buf_offset(b0.top_ps, off4).as_typed_ptr::<f32>(),
                top_ks: DevicePtr::from_buf_offset(b0.top_ks, off4).as_typed_ptr::<i32>(),
                seed: 0,
                step_offset: 0,
                batch_size: chunk_rows as i32,
                vocab_size,
                logits_fp32: false,
                min_ps: DevicePtr::from_buf_offset(b0.min_ps, off4).as_typed_ptr::<f32>(),
                seeds: DevicePtr::from_buf_offset(b0.seeds, off8).as_typed_ptr::<u64>(),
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
        let (counts, accepted_tokens) =
            match_spec_samples(draft_tokens, &sampled_tokens, n_seqs, vk);
        let logprobs = want_logprobs.then(|| {
            build_spec_logprob_infos(sampling, vk, &lp_vals, &top_vals, &top_ids, max_top_lp)
        });
        Ok((counts, accepted_tokens, logprobs))
    } else {
        stream_sync(stream)?;
        Ok((Vec::new(), Vec::new(), None))
    }
}

struct Rank0SpecBufs<'a> {
    row_temps: &'a DeviceBuffer,
    top_ps: &'a DeviceBuffer,
    top_ks: &'a DeviceBuffer,
    min_ps: &'a DeviceBuffer,
    seeds: &'a DeviceBuffer,
    out_tokens: &'a DeviceBuffer,
    out_lp: &'a DeviceBuffer,
    out_tlp_v: &'a DeviceBuffer,
    out_tlp_i: &'a DeviceBuffer,
}

fn resolve_rank0_spec_bufs(sb: &SamplerBuffers) -> Result<Rank0SpecBufs<'_>> {
    Ok(Rank0SpecBufs {
        row_temps: sb
            .d_spec_row_temps
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_row_temps"))?,
        top_ps: sb
            .d_top_ps
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_top_ps"))?,
        top_ks: sb
            .d_top_ks
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_top_ks"))?,
        min_ps: sb
            .d_min_ps
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_min_ps"))?,
        seeds: sb
            .d_seeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_seeds"))?,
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
pub(crate) fn match_spec_samples(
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
