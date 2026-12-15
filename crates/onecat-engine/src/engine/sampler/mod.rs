// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Zero-Unsafe GPU Penalties, Bitmask, Sparse Top-K & Speculative Rejection Sampler.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_models::ModelRunner;
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{
    self as ops_spec, OnecatLocalTopkDesc, OnecatPenaltyMaskDesc, OnecatTpMergeSampleDesc,
    SPARSE_TOPK_MAX_K, sparse_topk_packed_u32_stride,
};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSampleDesc, OnecatStream,
    Session, stream_sync,
};

use crate::request::{MAX_TOP_LOGPROBS, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::PenaltyHistoryCsr;

mod spec;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub(in crate::engine) use self::spec::{
    execute_sparse_spec_rejection, execute_sparse_spec_rejection_masked,
};

pub(in crate::engine) const SPARSE_TOPK_K: usize = SPARSE_TOPK_MAX_K;
pub(in crate::engine) const SPARSE_TOPK_PACK_STRIDE: usize =
    sparse_topk_packed_u32_stride(SPARSE_TOPK_K);
const INIT_HIST_CAP: usize = 16_384;
const INIT_BIAS_CAP: usize = 1_024;
const SEED_STEP_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Derives a batch-position-independent deterministic PRNG seed for one sequence from its
/// `SamplingParams::seed` and its own generation step (`generated_tokens.len() as u64`).
/// Returns `base_seed` unchanged when `seq_step == 0`.
#[inline]
pub(crate) fn derive_seq_seed(base_seed: u64, seq_step: u64) -> u64 {
    base_seed ^ seq_step.wrapping_mul(SEED_STEP_MIX)
}

/// All ranks must reject malformed metadata before launching a collective.
fn validate_seeds(sampling: &[SamplingParams], seeds: &[u64], batch: usize) -> Result<()> {
    if sampling.len() != batch || seeds.len() != batch {
        bail!(
            "expected {batch} sampling parameters and seeds, got {} and {}",
            sampling.len(),
            seeds.len()
        );
    }
    Ok(())
}

/// Returns `true` when the batch fits inside `SamplerBuffers::max_rows` and every sequence's
/// `top_k` is handled by the GPU sparse Top-K (`<= 64`) merge kernel.
#[inline]
pub(super) fn should_use_sparse_topk(batch_size: usize, max_rows: usize, top_ks: &[i32]) -> bool {
    batch_size <= max_rows && top_ks.iter().all(|&tk| tk <= SPARSE_TOPK_K as i32)
}

/// Assembles per-sequence `Option<TokenLogprobInfo>` from device readback slices for both the
/// sparse Top-K (`top_k <= 64`) and full-vocab (`top_k > 64`) standard sampling paths.
pub(super) fn build_standard_logprob_infos(
    sampling: &[SamplingParams],
    lp_vals: &[f32],
    top_vals: &[f32],
    top_ids: &[i32],
    max_top_lp: usize,
) -> Vec<Option<TokenLogprobInfo>> {
    (0..sampling.len())
        .map(|i| {
            let req_lp = sampling[i].logprobs || sampling[i].top_logprobs > 0;
            if !req_lp {
                return None;
            }
            let take_n = sampling[i].top_logprobs.min(max_top_lp);
            let mut tops = Vec::with_capacity(take_n);
            if take_n > 0 && max_top_lp > 0 {
                let base = i * max_top_lp;
                for j in 0..take_n {
                    let id = top_ids[base + j];
                    if id >= 0 {
                        tops.push((id, top_vals[base + j]));
                    }
                }
            }
            Some(TokenLogprobInfo {
                logprob: lp_vals[i],
                top_logprobs: tops,
            })
        })
        .collect()
}

pub(in crate::engine) struct SamplerBuffers {
    pub(in crate::engine) d_out_tokens: DeviceBuffer,
    pub(super) d_temperatures: DeviceBuffer,
    pub(super) d_top_ps: Option<DeviceBuffer>,
    pub(super) d_top_ks: Option<DeviceBuffer>,
    pub(super) d_min_ps: Option<DeviceBuffer>,
    pub(super) d_seeds: Option<DeviceBuffer>,
    d_rep_pen: DeviceBuffer,
    d_pres_pen: DeviceBuffer,
    d_freq_pen: DeviceBuffer,
    d_hist_offsets: DeviceBuffer,
    d_hist_ids: DeviceBuffer,
    d_hist_counts: DeviceBuffer,
    d_bias_offsets: DeviceBuffer,
    d_bias_ids: DeviceBuffer,
    d_bias_vals: DeviceBuffer,
    d_local_packed: DeviceBuffer,
    d_gather_packed: Option<DeviceBuffer>,
    d_bitmask: DeviceBuffer,
    d_row_bitmask_idx: DeviceBuffer,
    pub(super) d_draft_tokens: DeviceBuffer,
    pub(super) d_accepted_counts: Option<DeviceBuffer>,
    pub(super) d_accepted_tokens: Option<DeviceBuffer>,
    pub(super) d_out_logprobs: Option<DeviceBuffer>,
    pub(super) d_out_top_lp_vals: Option<DeviceBuffer>,
    pub(super) d_out_top_lp_ids: Option<DeviceBuffer>,
    pub(super) d_spec_row_temps: Option<DeviceBuffer>,
    pub(super) d_spec_scratch_tokens: Option<DeviceBuffer>,
    pub(super) max_batch: usize,
    pub(super) max_rows: usize,
    bitmask_words: usize,
}

impl SamplerBuffers {
    pub(in crate::engine) fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        max_batch: usize,
        max_rows: usize,
        vocab_size: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let bitmask_words = vocab_size.div_ceil(32).max(1);
        let alloc_r0 = |bytes: usize| -> Result<Option<DeviceBuffer>> {
            Ok(if rank == 0 {
                Some(sess.alloc_zeroed(bytes.max(4), stream)?)
            } else {
                None
            })
        };
        Ok(Self {
            d_out_tokens: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_temperatures: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_top_ps: alloc_r0(max_rows * 4)?,
            d_top_ks: alloc_r0(max_rows * 4)?,
            d_min_ps: alloc_r0(max_rows * 4)?,
            d_seeds: alloc_r0(max_rows * 8)?,
            d_rep_pen: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_pres_pen: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_freq_pen: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_hist_offsets: sess.alloc_zeroed((max_batch + 1) * 4, stream)?,
            d_hist_ids: sess.alloc_zeroed(INIT_HIST_CAP * 4, stream)?,
            d_hist_counts: sess.alloc_zeroed(INIT_HIST_CAP * 4, stream)?,
            d_bias_offsets: sess.alloc_zeroed((max_batch + 1) * 4, stream)?,
            d_bias_ids: sess.alloc_zeroed(INIT_BIAS_CAP * 4, stream)?,
            d_bias_vals: sess.alloc_zeroed(INIT_BIAS_CAP * 4, stream)?,
            d_local_packed: sess.alloc_zeroed(max_rows * SPARSE_TOPK_PACK_STRIDE * 4, stream)?,
            d_gather_packed: if world_size > 1 {
                Some(
                    sess.alloc_zeroed(world_size * max_rows * SPARSE_TOPK_PACK_STRIDE * 4, stream)?,
                )
            } else {
                None
            },
            d_bitmask: sess.alloc_zeroed(max_rows * bitmask_words * 4, stream)?,
            d_row_bitmask_idx: sess.alloc_zeroed(max_rows * 4, stream)?,
            d_draft_tokens: sess.alloc_zeroed(max_rows * 4, stream)?,
            d_accepted_counts: alloc_r0(max_batch * 4)?,
            d_accepted_tokens: alloc_r0(max_rows * 4)?,
            d_out_logprobs: alloc_r0(max_rows * 4)?,
            d_out_top_lp_vals: alloc_r0(max_rows * MAX_TOP_LOGPROBS * 4)?,
            d_out_top_lp_ids: alloc_r0(max_rows * MAX_TOP_LOGPROBS * 4)?,
            d_spec_row_temps: alloc_r0(max_rows * 4)?,
            d_spec_scratch_tokens: alloc_r0(max_rows * 4)?,
            max_batch,
            max_rows,
            bitmask_words,
        })
    }
}

pub(super) struct BiasCsr {
    pub(super) offsets: Vec<i32>,
    pub(super) ids: Vec<i32>,
    pub(super) vals: Vec<f32>,
}

pub(super) fn pack_bias_csr(params: &[SamplingParams]) -> BiasCsr {
    let mut offsets = Vec::with_capacity(params.len() + 1);
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    offsets.push(0);
    for p in params {
        for &(tok, bias) in &p.logit_bias {
            if tok >= 0 && bias != 0.0 {
                ids.push(tok);
                vals.push(bias);
            }
        }
        offsets.push(ids.len() as i32);
    }
    BiasCsr { offsets, ids, vals }
}

pub(super) fn build_bitmask_batch(
    token_masks: &[Option<(Arc<dyn TokenMaskProvider>, String)>],
    batch_size: usize,
    vocab_size: usize,
    words: usize,
) -> (Vec<u32>, Vec<i32>) {
    let mut bitmask = vec![0u32; batch_size * words];
    let mut row_idx = vec![-1i32; batch_size];
    for r in 0..batch_size {
        if let Some(Some((provider, prefix))) = token_masks.get(r)
            && let Some(bits) = provider.allowed_token_bitmask(prefix, vocab_size)
        {
            let dst = &mut bitmask[r * words..(r + 1) * words];
            let copy_n = bits.len().min(words);
            dst[..copy_n].copy_from_slice(&bits[..copy_n]);
            row_idx[r] = r as i32;
        }
    }
    (bitmask, row_idx)
}

/// Builds packed `[num_seqs * verify_k, words]` compact `u32` grammar bitmasks and
/// `row_bitmask_indices` (`-1` = unconstrained, `row as i32` = constrained verify row)
/// for a speculative verify round with `draft_tokens` (`[num_seqs, verify_k - 1]`).
pub(super) fn build_spec_bitmask_batch(
    token_masks: &[Option<(Arc<dyn TokenMaskProvider>, String)>],
    draft_tokens: &[i32],
    num_seqs: usize,
    verify_k: usize,
    vocab_size: usize,
    words: usize,
) -> (Vec<u32>, Vec<i32>) {
    let vk = verify_k.max(1);
    let total_rows = num_seqs * vk;
    let k = vk.saturating_sub(1);
    let mut bitmask = vec![0u32; total_rows * words];
    let mut row_idx = vec![-1i32; total_rows];

    for s in 0..num_seqs {
        let Some(Some((provider, prefix))) = token_masks.get(s) else {
            continue;
        };
        let seq_drafts = if k > 0 && draft_tokens.len() >= (s + 1) * k {
            &draft_tokens[s * k..(s + 1) * k]
        } else {
            &[]
        };
        let Some(per_pos) = provider.spec_verify_bitmasks(prefix, seq_drafts, vocab_size) else {
            continue;
        };
        for j in 0..vk {
            if let Some(Some(bits)) = per_pos.get(j) {
                let row = s * vk + j;
                let dst = &mut bitmask[row * words..(row + 1) * words];
                let copy_n = bits.len().min(words);
                dst[..copy_n].copy_from_slice(&bits[..copy_n]);
                row_idx[row] = row as i32;
            }
        }
    }
    (bitmask, row_idx)
}

#[inline]
pub(super) fn shard_vocab_range(
    vocab_size: i32,
    rank: usize,
    world_size: usize,
    sharded: bool,
) -> (i32, i32) {
    if sharded {
        let local = vocab_size / (world_size as i32);
        (local, (rank as i32) * local)
    } else {
        (vocab_size, 0)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_penalties_bias_and_mask(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &SamplerBuffers,
    sampling: &[SamplingParams],
    penalty_csr: Option<&PenaltyHistoryCsr>,
    token_masks: &[Option<(Arc<dyn TokenMaskProvider>, String)>],
    draft_tokens: &[i32],
    num_seqs: i32,
    verify_k: i32,
    local_vocab: i32,
    vocab_offset: i32,
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    let b = num_seqs as usize;
    let has_penalties = penalty_csr.is_some();
    let has_bias = sampling.iter().any(|p| !p.logit_bias.is_empty());
    let has_masks = token_masks.iter().any(Option::is_some);
    if b == 0 || (!has_penalties && !has_bias && !has_masks) {
        return Ok(());
    }
    if b > sb.max_batch {
        bail!(
            "penalty/mask batch {b} exceeds SamplerBuffers::max_batch {}",
            sb.max_batch
        );
    }
    let active_rank = sharded || rank == 0;
    if active_rank && logits_ptr.is_null() {
        bail!("apply_penalties_bias_and_mask: null logits_ptr on active rank {rank}");
    }

    // Dynamic overflow buffers (only allocated if unique history > 16,384 or bias > 1,024).
    let mut dyn_hist_ids: Option<DeviceBuffer> = None;
    let mut dyn_hist_counts: Option<DeviceBuffer> = None;
    let mut dyn_bias_ids: Option<DeviceBuffer> = None;
    let mut dyn_bias_vals: Option<DeviceBuffer> = None;

    let mut desc = OnecatPenaltyMaskDesc {
        logits: logits_ptr as *mut c_void,
        num_rows: num_seqs * verify_k.max(1),
        local_vocab_size: local_vocab,
        vocab_offset,
        full_vocab_size: vocab_size,
        logits_fp32: false,
        num_seqs,
        verify_k: verify_k.max(1),
        draft_row_stride: (verify_k - 1).max(0),
        draft_col_offset: 0,
        ..OnecatPenaltyMaskDesc::default()
    };

    if let Some(csr) = penalty_csr
        && active_rank
    {
        let rep: Vec<f32> = sampling.iter().map(|p| p.repetition_penalty).collect();
        let pres: Vec<f32> = sampling.iter().map(|p| p.presence_penalty).collect();
        let freq: Vec<f32> = sampling.iter().map(|p| p.frequency_penalty).collect();
        sb.d_rep_pen.copy_from_host_slice(&rep, stream)?;
        sb.d_pres_pen.copy_from_host_slice(&pres, stream)?;
        sb.d_freq_pen.copy_from_host_slice(&freq, stream)?;
        sb.d_hist_offsets
            .copy_from_host_slice(&csr.offsets, stream)?;
        desc.repetition_penalties = sb.d_rep_pen.as_ptr() as *const f32;
        desc.presence_penalties = sb.d_pres_pen.as_ptr() as *const f32;
        desc.frequency_penalties = sb.d_freq_pen.as_ptr() as *const f32;
        desc.hist_offsets = sb.d_hist_offsets.as_ptr() as *const i32;
        if !csr.ids.is_empty() {
            if csr.ids.len() <= INIT_HIST_CAP {
                sb.d_hist_ids.copy_from_host_slice(&csr.ids, stream)?;
                sb.d_hist_counts.copy_from_host_slice(&csr.counts, stream)?;
                desc.hist_token_ids = sb.d_hist_ids.as_ptr() as *const i32;
                desc.hist_token_counts = sb.d_hist_counts.as_ptr() as *const i32;
            } else {
                let ids_buf = sess.alloc_buffer(csr.ids.len() * 4)?;
                let cnt_buf = sess.alloc_buffer(csr.counts.len() * 4)?;
                ids_buf.copy_from_host_slice(&csr.ids, stream)?;
                cnt_buf.copy_from_host_slice(&csr.counts, stream)?;
                desc.hist_token_ids = ids_buf.as_ptr() as *const i32;
                desc.hist_token_counts = cnt_buf.as_ptr() as *const i32;
                dyn_hist_ids = Some(ids_buf);
                dyn_hist_counts = Some(cnt_buf);
            }
        }
        if verify_k > 1 && !draft_tokens.is_empty() {
            sb.d_draft_tokens
                .copy_from_host_slice(draft_tokens, stream)?;
            desc.spec_draft_tokens = sb.d_draft_tokens.as_ptr() as *const i32;
        }
    }

    if has_bias && active_rank {
        let bias = pack_bias_csr(sampling);
        sb.d_bias_offsets
            .copy_from_host_slice(&bias.offsets, stream)?;
        desc.bias_offsets = sb.d_bias_offsets.as_ptr() as *const i32;
        if !bias.ids.is_empty() {
            if bias.ids.len() <= INIT_BIAS_CAP {
                sb.d_bias_ids.copy_from_host_slice(&bias.ids, stream)?;
                sb.d_bias_vals.copy_from_host_slice(&bias.vals, stream)?;
                desc.bias_token_ids = sb.d_bias_ids.as_ptr() as *const i32;
                desc.bias_values = sb.d_bias_vals.as_ptr() as *const f32;
            } else {
                let ids_buf = sess.alloc_buffer(bias.ids.len() * 4)?;
                let val_buf = sess.alloc_buffer(bias.vals.len() * 4)?;
                ids_buf.copy_from_host_slice(&bias.ids, stream)?;
                val_buf.copy_from_host_slice(&bias.vals, stream)?;
                desc.bias_token_ids = ids_buf.as_ptr() as *const i32;
                desc.bias_values = val_buf.as_ptr() as *const f32;
                dyn_bias_ids = Some(ids_buf);
                dyn_bias_vals = Some(val_buf);
            }
        }
    }

    if has_masks {
        let words = sb.bitmask_words;
        let vk = verify_k.max(1) as usize;
        let total_rows = b * vk;
        if total_rows > sb.max_rows {
            bail!(
                "grammar bitmask rows {total_rows} exceed SamplerBuffers::max_rows {}",
                sb.max_rows
            );
        }
        if rank == 0 {
            let (bitmask, row_idx) = if vk > 1 {
                build_spec_bitmask_batch(
                    token_masks,
                    draft_tokens,
                    b,
                    vk,
                    vocab_size as usize,
                    words,
                )
            } else {
                build_bitmask_batch(token_masks, b, vocab_size as usize, words)
            };
            sb.d_row_bitmask_idx
                .copy_from_host_slice(&row_idx, stream)?;
            sb.d_bitmask.copy_from_host_slice(&bitmask, stream)?;
        }
        if sharded && world_size > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_buf(&sb.d_row_bitmask_idx),
                total_rows * 4,
                0,
                stream,
            )?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_buf(&sb.d_bitmask),
                total_rows * words * 4,
                0,
                stream,
            )?;
        }
        desc.grammar_bitmask = sb.d_bitmask.as_ptr() as *const u32;
        desc.row_bitmask_indices = sb.d_row_bitmask_idx.as_ptr() as *const i32;
        desc.bitmask_words = words as i32;
    }

    if active_rank {
        ops_spec::apply_penalties_and_mask_fp16(&desc, stream)?;
    }
    // Keep overflow buffers alive until the stream finishes consuming them.
    if dyn_hist_ids.is_some()
        || dyn_hist_counts.is_some()
        || dyn_bias_ids.is_some()
        || dyn_bias_vals.is_some()
    {
        stream_sync(stream)?;
        drop((dyn_hist_ids, dyn_hist_counts, dyn_bias_ids, dyn_bias_vals));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_local_topk_and_gather(
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    logits_ptr: *const c_void,
    sharded: bool,
    sb: &SamplerBuffers,
    temperatures: &[f32],
    num_rows: i32,
    rows_per_seq: i32,
    local_vocab: i32,
    vocab_offset: i32,
    stream: OnecatStream,
) -> Result<*const u32> {
    if sharded || rank == 0 {
        if logits_ptr.is_null() {
            bail!("local_topk_fp16: null logits_ptr on active rank {rank}");
        }
        sb.d_temperatures
            .copy_from_host_slice(temperatures, stream)?;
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

fn read_standard_logprobs(
    sb: &SamplerBuffers,
    sampling: &[SamplingParams],
    bu: usize,
    max_top_lp: usize,
    stream: OnecatStream,
) -> Result<Option<Vec<Option<TokenLogprobInfo>>>> {
    let d_lp = sb
        .d_out_logprobs
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_logprobs"))?;
    let d_tlp_v = sb
        .d_out_top_lp_vals
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_vals"))?;
    let d_tlp_i = sb
        .d_out_top_lp_ids
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_ids"))?;
    let mut lp_vals = vec![0.0f32; bu];
    d_lp.copy_to_host_slice(&mut lp_vals, stream)?;
    let mut top_vals = vec![0.0f32; bu * max_top_lp];
    let mut top_ids = vec![-1i32; bu * max_top_lp];
    if max_top_lp > 0 {
        d_tlp_v.copy_to_host_slice(&mut top_vals, stream)?;
        d_tlp_i.copy_to_host_slice(&mut top_ids, stream)?;
    }
    stream_sync(stream)?;
    Ok(Some(build_standard_logprob_infos(
        sampling, &lp_vals, &top_vals, &top_ids, max_top_lp,
    )))
}

/// Non-greedy / penalized / grammar-masked / logprobs sampling for a standard 1-token step.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine) fn sample_standard_step(
    sess: &Session,
    rank: usize,
    world_size: usize,
    comm: Option<&Comm>,
    runner: &mut dyn ModelRunner,
    sb: &SamplerBuffers,
    sampling: &[SamplingParams],
    penalty_csr: Option<&PenaltyHistoryCsr>,
    token_masks: &[Option<(Arc<dyn TokenMaskProvider>, String)>],
    seq_seeds: &[u64],
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<Option<Vec<Option<TokenLogprobInfo>>>> {
    let bu = sampling.len();
    validate_seeds(sampling, seq_seeds, bu)?;
    let b = bu as i32;
    let sharded = runner.lm_head_is_sharded();
    let (local_vocab, vocab_offset) = shard_vocab_range(vocab_size, rank, world_size, sharded);
    apply_penalties_bias_and_mask(
        sess,
        rank,
        world_size,
        comm,
        runner.logits_ptr(),
        sharded,
        sb,
        sampling,
        penalty_csr,
        token_masks,
        &[],
        b,
        1,
        local_vocab,
        vocab_offset,
        vocab_size,
        stream,
    )?;

    let temperatures: Vec<f32> = sampling.iter().map(|s| s.temperature).collect();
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

    let use_sparse = should_use_sparse_topk(bu, sb.max_rows, &top_ks);

    if use_sparse {
        let gathered_ptr = run_local_topk_and_gather(
            rank,
            world_size,
            comm,
            runner.logits_ptr(),
            sharded,
            sb,
            &temperatures,
            b,
            1,
            local_vocab,
            vocab_offset,
            stream,
        )?;
        if rank == 0 {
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
            d_top_p.copy_from_host_slice(&top_ps, stream)?;
            d_top_k.copy_from_host_slice(&top_ks, stream)?;
            d_min_p.copy_from_host_slice(&min_ps, stream)?;
            d_seeds.copy_from_host_slice(seq_seeds, stream)?;
            let d_lp = sb
                .d_out_logprobs
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_logprobs"))?;
            let d_tlp_v = sb
                .d_out_top_lp_vals
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_vals"))?;
            let d_tlp_i = sb
                .d_out_top_lp_ids
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_ids"))?;
            let merge_desc = OnecatTpMergeSampleDesc {
                gathered_packed: gathered_ptr,
                temperatures: sb.d_temperatures.as_ptr() as *const f32,
                top_ps: d_top_p.as_ptr() as *const f32,
                top_ks: d_top_k.as_ptr() as *const i32,
                min_ps: d_min_p.as_ptr() as *const f32,
                out_token_ids: sb.d_out_tokens.as_mut_ptr() as *mut i32,
                out_token_logprobs: if want_logprobs {
                    d_lp.as_mut_ptr() as *mut f32
                } else {
                    ptr::null_mut()
                },
                out_top_logprob_vals: if max_top_lp > 0 {
                    d_tlp_v.as_mut_ptr() as *mut f32
                } else {
                    ptr::null_mut()
                },
                out_top_logprob_ids: if max_top_lp > 0 {
                    d_tlp_i.as_mut_ptr() as *mut i32
                } else {
                    ptr::null_mut()
                },
                seed: 0,
                step_offset: 0,
                tp_size: if sharded { world_size as i32 } else { 1 },
                num_rows: b,
                k: SPARSE_TOPK_K as i32,
                top_logprobs_n: max_top_lp as i32,
                seeds: d_seeds.as_ptr() as *const u64,
                ..OnecatTpMergeSampleDesc::default()
            };
            ops_spec::tp_merge_topk_and_sample(&merge_desc, stream)?;
            if want_logprobs {
                return read_standard_logprobs(sb, sampling, bu, max_top_lp, stream);
            }
        }
        return Ok(None);
    }

    let full_logits = runner.gather_full_logits(comm, b, stream)?;
    if rank == 0 {
        if bu > sb.max_rows {
            bail!(
                "full-vocab sample batch {bu} exceeds SamplerBuffers::max_rows {}",
                sb.max_rows
            );
        }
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
        let d_lp = sb
            .d_out_logprobs
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_logprobs"))?;
        let d_tlp_v = sb
            .d_out_top_lp_vals
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_vals"))?;
        let d_tlp_i = sb
            .d_out_top_lp_ids
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_out_top_lp_ids"))?;
        sb.d_temperatures
            .copy_from_host_slice(&temperatures, stream)?;
        d_top_p.copy_from_host_slice(&top_ps, stream)?;
        d_top_k.copy_from_host_slice(&top_ks, stream)?;
        d_min_p.copy_from_host_slice(&min_ps, stream)?;
        d_seeds.copy_from_host_slice(seq_seeds, stream)?;
        let sample_desc = OnecatSampleDesc {
            logits: full_logits,
            out_token_ids: sb.d_out_tokens.as_mut_ptr() as *mut i32,
            temperatures: sb.d_temperatures.as_ptr() as *const f32,
            top_ps: d_top_p.as_ptr() as *const f32,
            top_ks: d_top_k.as_ptr() as *const i32,
            seed: 0,
            step_offset: 0,
            batch_size: b,
            vocab_size,
            logits_fp32: false,
            min_ps: d_min_p.as_ptr() as *const f32,
            seeds: d_seeds.as_ptr() as *const u64,
            out_token_logprobs: if want_logprobs {
                d_lp.as_mut_ptr() as *mut f32
            } else {
                ptr::null_mut()
            },
            out_top_logprob_vals: if max_top_lp > 0 {
                d_tlp_v.as_mut_ptr() as *mut f32
            } else {
                ptr::null_mut()
            },
            out_top_logprob_ids: if max_top_lp > 0 {
                d_tlp_i.as_mut_ptr() as *mut i32
            } else {
                ptr::null_mut()
            },
            top_logprobs_n: max_top_lp as i32,
        };
        ops_spec::sample_tokens(&sample_desc, stream)?;
        if want_logprobs {
            return read_standard_logprobs(sb, sampling, bu, max_top_lp, stream);
        }
    }
    Ok(None)
}
