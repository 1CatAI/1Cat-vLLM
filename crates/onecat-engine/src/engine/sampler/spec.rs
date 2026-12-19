// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GPU-fused sparse Top-K speculative rejection sampling for MTP-4 / DFlash2-7.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{self as ops_spec, OnecatSpecRejectionTopkDesc, OnecatTpMergeSampleDesc};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSampleDesc, OnecatStream,
    Session, stream_sync,
};

use crate::request::{MAX_TOP_LOGPROBS, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::PenaltyHistoryCsr;

use super::{
    SPARSE_TOPK_K, SamplerBuffers, apply_penalties_bias_and_mask, derive_seq_seed,
    run_local_topk_and_gather, shard_vocab_range, validate_seeds,
};

const FULL_VOCAB_SPEC_MAX_CHUNK_ROWS: usize = 32;

/// GPU-fused penalties + sparse Top-K stochastic rejection sampling for MTP-4 / DFlash2-7 rounds.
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

/// GPU-fused penalties + per-verify-row grammar bitmasks + sparse Top-K stochastic rejection
/// sampling for MTP-4 / DFlash2-7 rounds (zero 1-token fallback for constrained generation!).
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

    // Support top_k > 64 inside the main speculative batch via exact full-vocab target sampling
    // (eliminates B=1 batch splitting for top_k=128 requests).
    if sampling.iter().any(|s| s.top_k > SPARSE_TOPK_K as i32) {
        return execute_full_vocab_spec_rejection(
            sess,
            rank,
            world_size,
            comm,
            logits_ptr,
            sharded,
            sb,
            draft_tokens,
            sampling,
            num_seqs,
            verify_k,
            local_vocab,
            vocab_size,
            seq_seeds,
            stream,
        );
    }

    let temperatures: Vec<f32> = sampling.iter().map(|s| s.temperature).collect();
    let gathered_ptr = run_local_topk_and_gather(
        rank,
        world_size,
        comm,
        logits_ptr,
        sharded,
        sb,
        &temperatures,
        total_rows as i32,
        verify_k,
        local_vocab,
        vocab_offset,
        stream,
    )?;

    sample_gathered_rows(
        rank,
        world_size,
        sharded,
        sb,
        gathered_ptr,
        draft_tokens,
        sampling,
        num_seqs,
        verify_k,
        seq_seeds,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_gathered_rows(
    rank: usize,
    world_size: usize,
    sharded: bool,
    sb: &SamplerBuffers,
    gathered_ptr: *const u32,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    num_seqs: i32,
    verify_k: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
) -> Result<SpecRejectionOutput> {
    let total_rows = (num_seqs as usize) * (verify_k as usize);
    if rank == 0 {
        let top_ps: Vec<f32> = sampling.iter().map(|s| s.top_p).collect();
        let top_ks: Vec<i32> = sampling.iter().map(|s| s.top_k).collect();
        let min_ps: Vec<f32> = sampling.iter().map(|s| s.min_p).collect();
        let want_logprobs = sampling.iter().any(|s| s.logprobs || s.top_logprobs > 0);
        let max_top_lp = sampling
            .iter()
            .map(|s| s.top_logprobs)
            .max()
            .unwrap_or(0)
            .min(MAX_TOP_LOGPROBS);
        let d_top_p = sb
            .d_top_ps
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_top_ps"))?;
        let d_top_k = sb
            .d_top_ks
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_top_ks"))?;
        let d_min_p = sb
            .d_min_ps
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_min_ps"))?;
        let d_seeds = sb
            .d_seeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_seeds"))?;
        let d_acc_cnt = sb
            .d_accepted_counts
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_accepted_counts"))?;
        let d_acc_tok = sb
            .d_accepted_tokens
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_accepted_tokens"))?;
        let d_acc_lp = sb
            .d_out_logprobs
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_logprobs"))?;
        d_top_p.copy_from_host_slice(&top_ps, stream)?;
        d_top_k.copy_from_host_slice(&top_ks, stream)?;
        d_min_p.copy_from_host_slice(&min_ps, stream)?;
        d_seeds.copy_from_host_slice(seq_seeds, stream)?;
        if !draft_tokens.is_empty() {
            sb.d_draft_tokens
                .copy_from_host_slice(draft_tokens, stream)?;
        }
        let tp_size = if sharded { world_size as i32 } else { 1 };
        let rej_desc = OnecatSpecRejectionTopkDesc {
            gathered_packed: gathered_ptr,
            draft_tokens: if draft_tokens.is_empty() {
                ptr::null()
            } else {
                sb.d_draft_tokens.as_ptr() as *const i32
            },
            temperatures: sb.d_temperatures.as_ptr() as *const f32,
            top_ps: d_top_p.as_ptr() as *const f32,
            top_ks: d_top_k.as_ptr() as *const i32,
            min_ps: d_min_p.as_ptr() as *const f32,
            out_accepted_counts: d_acc_cnt.as_mut_ptr() as *mut i32,
            out_accepted_tokens: d_acc_tok.as_mut_ptr() as *mut i32,
            out_accepted_logprobs: if want_logprobs {
                d_acc_lp.as_mut_ptr() as *mut f32
            } else {
                ptr::null_mut()
            },
            seed: 0,
            step_offset: 0,
            tp_size,
            num_seqs,
            verify_k,
            k: SPARSE_TOPK_K as i32,
            draft_row_stride: (verify_k - 1).max(0),
            draft_col_offset: 0,
            seeds: d_seeds.as_ptr() as *const u64,
            ..OnecatSpecRejectionTopkDesc::default()
        };
        ops_spec::spec_rejection_sample_topk(&rej_desc, stream)?;
        let mut counts = vec![0i32; num_seqs as usize];
        let mut tokens = vec![0i32; total_rows];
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
        if max_top_lp > 0 {
            let d_row_temps = sb
                .d_spec_row_temps
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_row_temps"))?;
            let d_scratch_tok = sb
                .d_spec_scratch_tokens
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_scratch_tokens"))?;
            let d_tlp_v = sb
                .d_out_top_lp_vals
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_vals"))?;
            let d_tlp_i = sb
                .d_out_top_lp_ids
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_ids"))?;
            let row_temps = expand_row_temperatures(sampling, verify_k as usize);
            let row_seeds = expand_row_seeds(seq_seeds, verify_k as usize);
            d_row_temps.copy_from_host_slice(&row_temps, stream)?;
            d_seeds.copy_from_host_slice(&row_seeds, stream)?;
            let merge_desc = OnecatTpMergeSampleDesc {
                gathered_packed: gathered_ptr,
                temperatures: d_row_temps.as_ptr() as *const f32,
                out_token_ids: d_scratch_tok.as_mut_ptr() as *mut i32,
                out_top_logprob_vals: d_tlp_v.as_mut_ptr() as *mut f32,
                out_top_logprob_ids: d_tlp_i.as_mut_ptr() as *mut i32,
                seed: 0,
                step_offset: 0,
                tp_size,
                num_rows: total_rows as i32,
                k: SPARSE_TOPK_K as i32,
                top_logprobs_n: max_top_lp as i32,
                seeds: d_seeds.as_ptr() as *const u64,
                ..OnecatTpMergeSampleDesc::default()
            };
            ops_spec::tp_merge_topk_and_sample(&merge_desc, stream)?;
            d_tlp_v.copy_to_host_slice(&mut top_vals, stream)?;
            d_tlp_i.copy_to_host_slice(&mut top_ids, stream)?;
        }
        d_acc_cnt.copy_to_host_slice(&mut counts, stream)?;
        d_acc_tok.copy_to_host_slice(&mut tokens, stream)?;
        if want_logprobs {
            d_acc_lp.copy_to_host_slice(&mut lp_vals, stream)?;
        }
        stream_sync(stream)?;
        let logprobs = want_logprobs.then(|| {
            build_spec_logprob_infos(
                sampling,
                verify_k as usize,
                &lp_vals,
                &top_vals,
                &top_ids,
                max_top_lp,
            )
        });
        Ok((counts, tokens, logprobs))
    } else {
        stream_sync(stream)?;
        Ok((Vec::new(), Vec::new(), None))
    }
}

struct Rank0FullVocabBufs<'a> {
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

fn resolve_rank0_full_vocab_bufs(sb: &SamplerBuffers) -> Result<Rank0FullVocabBufs<'_>> {
    Ok(Rank0FullVocabBufs {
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

/// Full-vocab exact speculative verification for batches containing any `top_k > 64` request.
/// Draws `X_j ~ p_target_j` via `onecat_sample_tokens` across `[num_seqs * verify_k]` rows
/// (gathering TP-sharded logits in bounded-VRAM chunks) and accepts deterministic drafts while
/// `X_j == d_j` — mathematically identical to exact Leviathan/Chen rejection sampling for
/// deterministic point-mass drafts `q = delta_{d_j}`.
#[allow(clippy::too_many_arguments)]
fn execute_full_vocab_spec_rejection(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &SamplerBuffers,
    draft_tokens: &[i32],
    sampling: &[SamplingParams],
    num_seqs: i32,
    verify_k: i32,
    local_vocab: i32,
    vocab_size: i32,
    seq_seeds: &[u64],
    stream: OnecatStream,
) -> Result<SpecRejectionOutput> {
    let n_seqs = num_seqs as usize;
    let vk = verify_k.max(1) as usize;
    let total_rows = n_seqs * vk;
    if (sharded || rank == 0) && logits_ptr.is_null() {
        bail!("full-vocab spec rejection: null logits_ptr on active rank {rank}");
    }
    let want_logprobs = sampling.iter().any(|s| s.logprobs || s.top_logprobs > 0);
    let max_top_lp = sampling
        .iter()
        .map(|s| s.top_logprobs)
        .max()
        .unwrap_or(0)
        .min(MAX_TOP_LOGPROBS);

    let need_gather = sharded && world_size > 1;
    let chunk_rows_cap = if need_gather {
        FULL_VOCAB_SPEC_MAX_CHUNK_ROWS.max(vk).min(total_rows)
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

    let r0_bufs = if rank == 0 {
        let b0 = resolve_rank0_full_vocab_bufs(sb)?;
        let row_temps = expand_row_temperatures(sampling, vk);
        let row_top_ps = expand_row_f32(sampling, vk, |p| p.top_p);
        let row_top_ks = expand_row_i32(sampling, vk, |p| p.top_k);
        let row_min_ps = expand_row_f32(sampling, vk, |p| p.min_p);
        let row_seeds = expand_full_vocab_spec_row_seeds(seq_seeds, vk);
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
    let mut row_start = 0usize;
    while row_start < total_rows {
        let chunk_rows = (total_rows - row_start).min(chunk_rows_cap);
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
        row_start += chunk_rows;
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
            match_full_vocab_spec_samples(draft_tokens, &sampled_tokens, n_seqs, vk);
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
/// `onecat_sample_tokens` (batch-position invariant; `j == 0` preserves exact `seq_seeds[s]`).
pub(super) fn expand_full_vocab_spec_row_seeds(seq_seeds: &[u64], verify_k: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(seq_seeds.len().saturating_mul(verify_k));
    for &seed in seq_seeds {
        for j in 0..verify_k {
            out.push(derive_seq_seed(seed, j as u64));
        }
    }
    out
}

/// Exact deterministic-draft speculative acceptance over target-distribution draws
/// `[num_seqs * verify_k]` from `onecat_sample_tokens`.
pub(super) fn match_full_vocab_spec_samples(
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

/// Expands per-sequence PRNG seeds `[num_seqs]` into per-verify-row `[num_seqs * verify_k]`.
pub(super) fn expand_row_seeds(seeds: &[u64], verify_k: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(seeds.len().saturating_mul(verify_k));
    for &seed in seeds {
        for _ in 0..verify_k {
            out.push(seed);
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
