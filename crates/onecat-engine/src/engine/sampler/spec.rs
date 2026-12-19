// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Target sampling for deterministic speculative drafts for MTP-4 / DFlash2-7.
// onecat-loc-exempt: cohesive sparse/shortlist/full-vocab spec-rejection sampler core

use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Range;
use std::ptr;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use onecat_models::DraftTopKDist;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{self as ops_spec, OnecatTpMergeSampleDesc};
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSampleDesc,
    OnecatSliceCopyDesc, OnecatStream, Session, stream_sync,
};

use crate::request::{MAX_TOP_LOGPROBS, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::PenaltyHistoryCsr;

use super::leviathan::eval_leviathan_batch;
use super::{
    Rank0HostBufs, SEED_STEP_MIX, SPARSE_TOPK_K, SamplerBuffers, apply_penalties_bias_and_mask,
    shard_vocab_range, try_gather_shortlist, validate_seeds,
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
    draft_dist: Option<&DraftTopKDist>,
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
        draft_dist,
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
    draft_dist: Option<&DraftTopKDist>,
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
        draft_dist.is_some(),
        stream,
    )?;
    let (packed, host_packed_len, full_rows) = match gathered {
        Some(batch) => (Some(batch.packed), batch.host_packed_len, batch.uncovered),
        None => (None, 0, std::iter::once(0..total_rows).collect()),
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
    let batch_gather_ok = sharded && world_size > 1 && world_size.saturating_mul(local_v) == full_v;
    let chunk_bytes_cap = chunk_rows_cap * full_v * 2;
    let transpose_dst_off = chunk_bytes_cap.next_multiple_of(256);
    let full_logits_guard = if need_gather {
        let mut guard = sb
            .d_full_spec_logits
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers d_full_spec_logits lock poisoned"))?;
        let need_bytes = if rank == 0 && batch_gather_ok && chunk_rows_cap > 1 {
            transpose_dst_off + chunk_bytes_cap
        } else {
            chunk_bytes_cap
        };
        if guard.as_ref().is_none_or(|b| b.len() < need_bytes) {
            if guard.is_some() {
                // Drain in-flight async collectives on non-zero ranks before freeing old storage.
                stream_sync(stream)?;
            }
            *guard = Some(sess.alloc_buffer(need_bytes)?);
        }
        Some(guard)
    } else {
        None
    };

    let r0_bufs = if rank == 0 {
        let (params, offsets) = upload_staged_row_params(sb, sampling, seq_seeds, vk, stream)?;
        Some(resolve_rank0_spec_bufs(sb, params, offsets)?)
    } else {
        None
    };

    let dt = OnecatDtype::ONECAT_DTYPE_FP16;
    if let Some(q_dist) = draft_dist {
        let mut uncovered_f16: HashMap<usize, Vec<u16>> = HashMap::new();
        for (row_start, chunk_rows) in full_vocab_chunks(&full_rows, chunk_rows_cap) {
            let chunk_logits_ptr =
                if let Some(full_buf) = full_logits_guard.as_deref().and_then(|opt| opt.as_ref()) {
                    let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
                    if chunk_rows == 1 {
                        let src = DevicePtr::from_raw(logits_ptr).byte_add(row_start * local_v * 2);
                        ops_comm::all_gather(
                            c,
                            src,
                            DeviceMutPtr::from_buf(full_buf),
                            local_v,
                            dt,
                            stream,
                        )?;
                        full_buf.as_ptr()
                    } else if batch_gather_ok {
                        let src = DevicePtr::from_raw(logits_ptr).byte_add(row_start * local_v * 2);
                        ops_comm::all_gather(
                            c,
                            src,
                            DeviceMutPtr::from_buf(full_buf),
                            chunk_rows * local_v,
                            dt,
                            stream,
                        )?;
                        if rank == 0 {
                            transpose_gathered_shards_fp16(
                                full_buf,
                                transpose_dst_off,
                                world_size,
                                chunk_rows,
                                local_v,
                                full_v,
                                stream,
                            )?;
                            DevicePtr::from_buf_offset(full_buf, transpose_dst_off).as_ptr()
                        } else {
                            full_buf.as_ptr()
                        }
                    } else {
                        for r in 0..chunk_rows {
                            let src = DevicePtr::from_raw(logits_ptr)
                                .byte_add((row_start + r) * local_v * 2);
                            let dst = DeviceMutPtr::from_buf_offset(full_buf, r * full_v * 2);
                            ops_comm::all_gather(c, src, dst, local_v, dt, stream)?;
                        }
                        full_buf.as_ptr()
                    }
                } else {
                    DevicePtr::from_raw(logits_ptr)
                        .byte_add(row_start * full_v * 2)
                        .as_ptr()
                };
            if rank == 0 {
                let mut host_chunk = vec![0u16; chunk_rows * full_v];
                ops_mem::memcpy_d2h_slice_async(
                    &mut host_chunk,
                    DevicePtr::from_raw(chunk_logits_ptr),
                    stream,
                )?;
                stream_sync(stream)?;
                for r in 0..chunk_rows {
                    uncovered_f16.insert(
                        row_start + r,
                        host_chunk[r * full_v..(r + 1) * full_v].to_vec(),
                    );
                }
            }
        }
        if rank != 0 {
            return Ok((Vec::new(), Vec::new(), None));
        }
        let h_sl = sb
            .h_shortlist
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers h_shortlist lock poisoned"))?;
        return eval_leviathan_batch(
            &h_sl.gathered_packed[..host_packed_len],
            &uncovered_f16,
            &full_rows,
            q_dist,
            draft_tokens,
            sampling,
            seq_seeds,
            if sharded { world_size } else { 1 },
            n_seqs,
            vk,
            want_logprobs,
            max_top_lp,
        );
    }

    if let (Some(gathered_ptr), Some(b0)) = (packed, &r0_bufs) {
        // The standard sparse sampler also returns the requested logprobs.
        // Avoid a second merge and an independent draw for the same row.
        let merge = OnecatTpMergeSampleDesc {
            gathered_packed: gathered_ptr,
            temperatures: DevicePtr::from_buf_offset(b0.params, b0.offsets.temps)
                .as_typed_ptr::<f32>(),
            top_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ps).as_typed_ptr::<f32>(),
            top_ks: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ks).as_typed_ptr::<i32>(),
            min_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.min_ps).as_typed_ptr::<f32>(),
            seeds: DevicePtr::from_buf_offset(b0.params, b0.offsets.seeds).as_typed_ptr::<u64>(),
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
        let chunk_logits_ptr =
            if let Some(full_buf) = full_logits_guard.as_deref().and_then(|opt| opt.as_ref()) {
                let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
                if chunk_rows == 1 {
                    let src = DevicePtr::from_raw(logits_ptr).byte_add(row_start * local_v * 2);
                    let dst = DeviceMutPtr::from_buf(full_buf);
                    ops_comm::all_gather(c, src, dst, local_v, dt, stream)?;
                    full_buf.as_ptr()
                } else if batch_gather_ok {
                    // Gather `[world_size, chunk_rows, local_v]` in 1 collective, then transpose
                    // locally on rank 0 into `[chunk_rows, full_v]` instead of `chunk_rows` calls.
                    let src = DevicePtr::from_raw(logits_ptr).byte_add(row_start * local_v * 2);
                    ops_comm::all_gather(
                        c,
                        src,
                        DeviceMutPtr::from_buf(full_buf),
                        chunk_rows * local_v,
                        dt,
                        stream,
                    )?;
                    if rank == 0 {
                        transpose_gathered_shards_fp16(
                            full_buf,
                            transpose_dst_off,
                            world_size,
                            chunk_rows,
                            local_v,
                            full_v,
                            stream,
                        )?;
                        DevicePtr::from_buf_offset(full_buf, transpose_dst_off).as_ptr()
                    } else {
                        full_buf.as_ptr()
                    }
                } else {
                    for r in 0..chunk_rows {
                        let src =
                            DevicePtr::from_raw(logits_ptr).byte_add((row_start + r) * local_v * 2);
                        let dst = DeviceMutPtr::from_buf_offset(full_buf, r * full_v * 2);
                        ops_comm::all_gather(c, src, dst, local_v, dt, stream)?;
                    }
                    full_buf.as_ptr()
                }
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
                temperatures: DevicePtr::from_buf_offset(b0.params, b0.offsets.temps + off4)
                    .as_typed_ptr::<f32>(),
                top_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ps + off4)
                    .as_typed_ptr::<f32>(),
                top_ks: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ks + off4)
                    .as_typed_ptr::<i32>(),
                seed: 0,
                step_offset: 0,
                batch_size: chunk_rows as i32,
                vocab_size,
                logits_fp32: false,
                min_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.min_ps + off4)
                    .as_typed_ptr::<f32>(),
                seeds: DevicePtr::from_buf_offset(b0.params, b0.offsets.seeds + off8)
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
        let mut h = b0
            .host
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers h_rank0 lock poisoned"))?;
        let top_n = total_rows * max_top_lp;
        b0.out_tokens
            .copy_to_host_slice(&mut h.sampled_tokens[..total_rows], stream)?;
        if want_logprobs {
            b0.out_lp
                .copy_to_host_slice(&mut h.lp_vals[..total_rows], stream)?;
        }
        if max_top_lp > 0 {
            b0.out_tlp_v
                .copy_to_host_slice(&mut h.top_vals[..top_n], stream)?;
            b0.out_tlp_i
                .copy_to_host_slice(&mut h.top_ids[..top_n], stream)?;
        }
        stream_sync(stream)?;
        let (counts, accepted_tokens) =
            match_spec_samples(draft_tokens, &h.sampled_tokens[..total_rows], n_seqs, vk);
        let logprobs = want_logprobs.then(|| {
            build_spec_logprob_infos(
                sampling,
                vk,
                &h.lp_vals[..total_rows],
                &h.top_vals[..top_n],
                &h.top_ids[..top_n],
                max_top_lp,
            )
        });
        Ok((counts, accepted_tokens, logprobs))
    } else {
        // Non-zero TP ranks do not read back sampled tokens onto CPU. Subsequent GPU work
        // executes FIFO on the same stream, shortlist host staging is double-buffered, and
        // rank 0's `all_gather` + `stream_sync` causally drains every peer collective before
        // the coordinator dispatches the next round.
        Ok((Vec::new(), Vec::new(), None))
    }
}

/// Rejection-sample already-gathered packed top-k rows (the sampled suffix-draft fast path).
/// Stages row params through the same rank-0 machinery as
/// [`execute_sparse_spec_rejection_masked`], draws provisional tokens with
/// `tp_merge_topk_and_sample`, reads them back through the pinned rank-0 staging, and derives
/// acceptance counts on the CPU with [`match_spec_samples`]. Callers certify top-k coverage and
/// fall back to the exact path when the shortlist cannot cover the requested rank.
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
        let want_logprobs = sampling.iter().any(|s| s.logprobs || s.top_logprobs > 0);
        let max_top_lp = sampling
            .iter()
            .map(|s| s.top_logprobs)
            .max()
            .unwrap_or(0)
            .min(MAX_TOP_LOGPROBS);
        let (params, offsets) =
            upload_staged_row_params(sb, sampling, seq_seeds, verify_k as usize, stream)?;
        let b0 = resolve_rank0_spec_bufs(sb, params, offsets)?;
        let merge = OnecatTpMergeSampleDesc {
            gathered_packed: gathered_ptr,
            temperatures: DevicePtr::from_buf_offset(b0.params, b0.offsets.temps)
                .as_typed_ptr::<f32>(),
            top_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ps).as_typed_ptr::<f32>(),
            top_ks: DevicePtr::from_buf_offset(b0.params, b0.offsets.top_ks).as_typed_ptr::<i32>(),
            min_ps: DevicePtr::from_buf_offset(b0.params, b0.offsets.min_ps).as_typed_ptr::<f32>(),
            seeds: DevicePtr::from_buf_offset(b0.params, b0.offsets.seeds).as_typed_ptr::<u64>(),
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
        let mut h = b0
            .host
            .lock()
            .map_err(|_| anyhow::anyhow!("SamplerBuffers h_rank0 lock poisoned"))?;
        let top_n = total_rows * max_top_lp;
        b0.out_tokens
            .copy_to_host_slice(&mut h.sampled_tokens[..total_rows], stream)?;
        if want_logprobs {
            b0.out_lp
                .copy_to_host_slice(&mut h.lp_vals[..total_rows], stream)?;
        }
        if max_top_lp > 0 {
            b0.out_tlp_v
                .copy_to_host_slice(&mut h.top_vals[..top_n], stream)?;
            b0.out_tlp_i
                .copy_to_host_slice(&mut h.top_ids[..top_n], stream)?;
        }
        stream_sync(stream)?;
        let (counts, accepted_tokens) = match_spec_samples(
            draft_tokens,
            &h.sampled_tokens[..total_rows],
            num_seqs as usize,
            verify_k as usize,
        );
        let logprobs = want_logprobs.then(|| {
            build_spec_logprob_infos(
                sampling,
                verify_k as usize,
                &h.lp_vals[..total_rows],
                &h.top_vals[..top_n],
                &h.top_ids[..top_n],
                max_top_lp,
            )
        });
        Ok((counts, accepted_tokens, logprobs))
    } else {
        stream_sync(stream)?;
        Ok((Vec::new(), Vec::new(), None))
    }
}

fn transpose_gathered_shards_fp16(
    full_buf: &DeviceBuffer,
    dst_byte_off: usize,
    world_size: usize,
    chunk_rows: usize,
    local_v: usize,
    full_v: usize,
    stream: OnecatStream,
) -> Result<()> {
    let shard_bytes = chunk_rows * local_v * 2;
    let dst = DeviceMutPtr::from_buf_offset(full_buf, dst_byte_off).as_mut_ptr();
    for r in 0..world_size {
        let desc = OnecatSliceCopyDesc {
            src: DevicePtr::from_buf_offset(full_buf, r * shard_bytes).as_ptr(),
            dst,
            num_rows: chunk_rows as i32,
            copy_cols: local_v as i32,
            src_stride: local_v as i32,
            src_col_off: 0,
            dst_stride: full_v as i32,
            dst_col_off: (r * local_v) as i32,
        };
        ops_tensor::tensor_slice_copy_fp16(&desc, stream)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StagedParamOffsets {
    pub(super) seeds: usize,
    pub(super) temps: usize,
    pub(super) top_ps: usize,
    pub(super) top_ks: usize,
    pub(super) min_ps: usize,
    pub(super) total_u32s: usize,
}

/// Packs `[num_seqs * verify_k]` per-row seeds, temperatures, top_p, top_k, and min_p into a
/// single contiguous `u32` staging buffer for one pinned H2D upload (zero heap allocations,
/// zero `unsafe`). `seeds` starts at byte offset 0 (8-byte aligned); all `f32`/`i32` sections
/// follow at 4-byte aligned offsets.
pub(super) fn pack_staged_row_params(
    sampling: &[SamplingParams],
    seq_seeds: &[u64],
    verify_k: usize,
    dst: &mut [u32],
) -> Result<StagedParamOffsets> {
    if sampling.len() != seq_seeds.len() {
        bail!(
            "staged row params length mismatch: {} sampling vs {} seeds",
            sampling.len(),
            seq_seeds.len()
        );
    }
    let total_rows = sampling
        .len()
        .checked_mul(verify_k)
        .ok_or_else(|| anyhow::anyhow!("staged row params row count overflow"))?;
    let total_u32s = total_rows
        .checked_mul(6)
        .ok_or_else(|| anyhow::anyhow!("staged row params buffer size overflow"))?;
    if dst.len() < total_u32s {
        bail!(
            "staged row params host buffer too small: need {total_u32s} u32s, got {}",
            dst.len()
        );
    }
    let off_temps = 2 * total_rows;
    let off_top_ps = 3 * total_rows;
    let off_top_ks = 4 * total_rows;
    let off_min_ps = 5 * total_rows;
    let mut row = 0usize;
    for (params, &seed) in sampling.iter().zip(seq_seeds) {
        // Undo base-seed XOR before advancing absolute token position across `verify_k` rows.
        let mut offset = seed ^ params.seed;
        let t_bits = params.temperature.to_bits();
        let p_bits = params.top_p.to_bits();
        let k_bits = params.top_k as u32;
        let m_bits = params.min_p.to_bits();
        for _ in 0..verify_k {
            let row_seed = params.seed ^ offset;
            offset = offset.wrapping_add(SEED_STEP_MIX);
            let sb = row_seed.to_ne_bytes();
            dst[2 * row] = u32::from_ne_bytes([sb[0], sb[1], sb[2], sb[3]]);
            dst[2 * row + 1] = u32::from_ne_bytes([sb[4], sb[5], sb[6], sb[7]]);
            dst[off_temps + row] = t_bits;
            dst[off_top_ps + row] = p_bits;
            dst[off_top_ks + row] = k_bits;
            dst[off_min_ps + row] = m_bits;
            row += 1;
        }
    }
    Ok(StagedParamOffsets {
        seeds: 0,
        temps: off_temps * 4,
        top_ps: off_top_ps * 4,
        top_ks: off_top_ks * 4,
        min_ps: off_min_ps * 4,
        total_u32s,
    })
}

pub(super) fn upload_staged_row_params<'a>(
    sb: &'a SamplerBuffers,
    sampling: &[SamplingParams],
    seq_seeds: &[u64],
    verify_k: usize,
    stream: OnecatStream,
) -> Result<(&'a DeviceBuffer, StagedParamOffsets)> {
    let d_params = sb
        .d_spec_params
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 d_spec_params"))?;
    let h_lock = sb
        .h_rank0
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rank 0 h_rank0"))?;
    let mut h = h_lock
        .lock()
        .map_err(|_| anyhow::anyhow!("SamplerBuffers h_rank0 lock poisoned"))?;
    let slot = h.param_slot;
    h.param_slot ^= 1;
    let offsets = pack_staged_row_params(sampling, seq_seeds, verify_k, &mut h.params_u32[slot])?;
    d_params.copy_from_host_slice(&h.params_u32[slot][..offsets.total_u32s], stream)?;
    Ok((d_params, offsets))
}

struct Rank0SpecBufs<'a> {
    params: &'a DeviceBuffer,
    offsets: StagedParamOffsets,
    host: &'a Mutex<Rank0HostBufs>,
    out_tokens: &'a DeviceBuffer,
    out_lp: &'a DeviceBuffer,
    out_tlp_v: &'a DeviceBuffer,
    out_tlp_i: &'a DeviceBuffer,
}

fn resolve_rank0_spec_bufs<'a>(
    sb: &'a SamplerBuffers,
    params: &'a DeviceBuffer,
    offsets: StagedParamOffsets,
) -> Result<Rank0SpecBufs<'a>> {
    Ok(Rank0SpecBufs {
        params,
        offsets,
        host: sb
            .h_rank0
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing rank 0 h_rank0"))?,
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
