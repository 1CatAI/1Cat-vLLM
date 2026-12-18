// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Final-Stage Sparse Top-K Sampling, Penalties & Speculative Rejection.

use std::ffi::c_void;
use std::ops::Range;
use std::ptr;
use std::sync::Barrier;

use anyhow::Result;
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{self as ops_spec, OnecatSpecRejectionTopkDesc, OnecatTpMergeSampleDesc};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatSampleDesc, Session, stream_sync};

use crate::engine::sampler::{
    Shortlist, covers_nucleus_for, full_vocab_chunks, match_spec_samples, shortlist_for,
};
use crate::request::TokenLogprobInfo;

use super::stage_sparse_state::{
    B_ACNT, B_MINP, B_TEMP, B_TOPK, B_TOPP, SPARSE_K, SPARSE_PACK_STRIDE, StageSparseState,
    build_step_csr, pinned_d2h, pinned_h2d, with_sparse_state,
};
pub(super) use super::stage_sparse_state::{
    preinit_sparse_state_tls, record_output_tokens_tls, record_prompt_tokens_tls,
    reset_sparse_slots_tls, seed_penalty_slots_tls,
};
use super::stage_step_pack::{
    build_standard_logprobs, build_verify_accepted_logprobs, clamp_masked_verify_counts,
    expand_row_temperatures, pack_pp_bias_csr, pack_pp_bitmask_batch,
};
use super::stage_worker::StageSamplerBufs;
use super::wire::{PpStepWire, pad_slice};

pub(super) type VerifySampleOut = (Vec<i32>, Vec<i32>, Vec<Option<TokenLogprobInfo>>);

fn classify_step_shortlists(step: &PpStepWire, b: usize) -> (Vec<Shortlist>, bool, bool) {
    let mut sl = Vec::with_capacity(b);
    let mut any_full = false;
    let mut any_check = false;
    for s in 0..b {
        let t = step.temperatures.get(s).copied().unwrap_or(0.0);
        let p = step.top_ps.get(s).copied().unwrap_or(1.0);
        let k = step.top_ks.get(s).copied().unwrap_or(-1);
        let m = step.min_ps.get(s).copied().unwrap_or(0.0);
        let mode = shortlist_for(t, p, k, m);
        any_full |= mode == Shortlist::Full;
        any_check |= mode == Shortlist::CheckNucleus;
        sl.push(mode);
    }
    (sl, any_full, any_check)
}

fn uncovered_step_rows(
    packed: &[f32],
    step: &PpStepWire,
    shortlists: &[Shortlist],
    rows_per_seq: usize,
) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    let rows = shortlists.len() * rows_per_seq;
    for (s, &mode) in shortlists.iter().enumerate() {
        if mode != Shortlist::CheckNucleus {
            continue;
        }
        let temp = step.temperatures.get(s).copied().unwrap_or(0.0);
        let top_p = step.top_ps.get(s).copied().unwrap_or(1.0);
        let min_p = step.min_ps.get(s).copied().unwrap_or(0.0);
        let start = s * rows_per_seq;
        for row in start..start + rows_per_seq {
            if covers_nucleus_for(packed, rows, row, temp, top_p, min_p) {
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
pub(super) fn run_verify6_sparse_rejection(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    tp_barrier: &Barrier,
    runner: &DeepseekV41Rank,
    step: &PpStepWire,
    verify_k: usize,
    vocab_size: i32,
    stream: onecat_ops::OnecatStream,
) -> Result<VerifySampleOut> {
    let b = step.input.num_seqs as usize;
    let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
    let sharded = runner.lm_head_is_sharded();
    let has_pen = step.has_penalties();
    let want_lp = step.requests_logprobs();
    let max_top_lp = step.max_top_logprobs();
    let total_verify = b * vk;
    if total_verify == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let temps = pad_slice(&step.temperatures, b, 0.0);
    let (shortlists, any_full, any_check) = classify_step_shortlists(step, b);
    let pure_bounded = !any_full && !any_check;
    let bias_csr = pack_pp_bias_csr(&step.logit_bias, b);
    let packed_masks = pack_pp_bitmask_batch(&step.token_mask_bitmasks, b, vk, vocab_size as usize);
    with_sparse_state(|guard| {
        let csr = build_step_csr(guard, step, b);
        let st = StageSparseState::ensure(
            guard,
            sess,
            world_size,
            b,
            total_verify,
            csr.1.len(),
            bias_csr.ids.len(),
            packed_masks.num_masked_rows,
            packed_masks.bitmask_words,
            Some(tp_barrier),
            Some(stream),
        )?;
        pinned_h2d(
            st.d_draft_tokens,
            &mut st.h_draft_tokens,
            &step.input.token_ids[..total_verify],
            stream,
        )?;
        let gathered = st.run_penalties_and_topk_gather(
            rank,
            world_size,
            tp_comm,
            runner.logits_ptr(),
            sharded,
            step,
            &temps,
            &csr,
            &bias_csr,
            &packed_masks,
            total_verify,
            vk as i32,
            vocab_size,
            !any_full,
            stream,
        )?;
        let tp_size = if sharded { world_size as i32 } else { 1 };
        let emit_lp = rank == 0 && want_lp && total_verify > 0;
        let top_n = total_verify * max_top_lp;

        if pure_bounded {
            if sharded || rank == 0 {
                st.upload_filter_params(step, b, stream)?;
                ops_spec::spec_rejection_sample_topk(
                    &OnecatSpecRejectionTopkDesc {
                        gathered_packed: gathered,
                        draft_tokens: st.d_draft_tokens as *const i32,
                        temperatures: st.d_seq[B_TEMP] as *const f32,
                        top_ps: st.d_seq[B_TOPP] as *const f32,
                        top_ks: st.d_seq[B_TOPK] as *const i32,
                        min_ps: st.d_seq[B_MINP] as *const f32,
                        out_accepted_counts: st.d_seq[B_ACNT] as *mut i32,
                        out_accepted_tokens: st.d_acc_tokens as *mut i32,
                        out_accepted_logprobs: if emit_lp {
                            st.d_out_logprobs as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        tp_size,
                        num_seqs: b as i32,
                        verify_k: vk as i32,
                        k: SPARSE_K as i32,
                        draft_row_stride: vk as i32,
                        draft_col_offset: 1,
                        ..OnecatSpecRejectionTopkDesc::default()
                    },
                    stream,
                )?;
            }
            if !sharded && world_size > 1 {
                let c = tp_comm.ok_or_else(|| {
                    anyhow::anyhow!("TP > 1 requires Comm for verify6 rejection broadcast")
                })?;
                ops_comm::broadcast(
                    c,
                    DeviceMutPtr::from_raw(st.d_seq[B_ACNT]),
                    b * 4,
                    0,
                    stream,
                )?;
                ops_comm::broadcast(
                    c,
                    DeviceMutPtr::from_raw(st.d_acc_tokens),
                    total_verify * 4,
                    0,
                    stream,
                )?;
            }
            if emit_lp && max_top_lp > 0 {
                let row_temps = expand_row_temperatures(&temps, vk);
                pinned_h2d(st.d_spec_row_temps, &mut st.h_row_temps, &row_temps, stream)?;
                let row_seeds: Vec<_> = step
                    .seeds
                    .iter()
                    .flat_map(|&seed| std::iter::repeat_n(seed, vk))
                    .collect();
                pinned_h2d(st.d_seeds, &mut st.h_seeds, &row_seeds, stream)?;
                ops_spec::tp_merge_topk_and_sample(
                    &OnecatTpMergeSampleDesc {
                        gathered_packed: gathered,
                        temperatures: st.d_spec_row_temps as *const f32,
                        out_token_ids: st.d_spec_scratch_tokens as *mut i32,
                        out_top_logprob_vals: st.d_out_top_lp_vals as *mut f32,
                        out_top_logprob_ids: st.d_out_top_lp_ids as *mut i32,
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        tp_size,
                        num_rows: total_verify as i32,
                        k: SPARSE_K as i32,
                        top_logprobs_n: max_top_lp as i32,
                        ..OnecatTpMergeSampleDesc::default()
                    },
                    stream,
                )?;
                pinned_d2h(
                    &mut st.h_top_vals,
                    st.d_out_top_lp_vals as *const c_void,
                    top_n,
                    stream,
                )?;
                pinned_d2h(
                    &mut st.h_top_ids,
                    st.d_out_top_lp_ids as *const c_void,
                    top_n,
                    stream,
                )?;
            }
            pinned_d2h(
                &mut st.h_counts,
                st.d_seq[B_ACNT] as *const c_void,
                b,
                stream,
            )?;
            pinned_d2h(
                &mut st.h_tokens,
                st.d_acc_tokens as *const c_void,
                total_verify,
                stream,
            )?;
            if emit_lp {
                pinned_d2h(
                    &mut st.h_lp_vals,
                    st.d_out_logprobs as *const c_void,
                    total_verify,
                    stream,
                )?;
            }
            stream_sync(stream)?;
            let mut counts = st.h_counts[..b].to_vec();
            let tokens = st.h_tokens[..total_verify].to_vec();
            if packed_masks.num_masked_rows > 0 {
                clamp_masked_verify_counts(step, &mut counts);
            }
            if has_pen {
                st.hist
                    .record_verify_accepts(&step.input.state_slots, &counts, &tokens, vk);
            }
            let logprobs = if emit_lp {
                let top_vals = if max_top_lp > 0 {
                    &st.h_top_vals[..top_n]
                } else {
                    &[]
                };
                let top_ids = if max_top_lp > 0 {
                    &st.h_top_ids[..top_n]
                } else {
                    &[]
                };
                build_verify_accepted_logprobs(
                    step,
                    b,
                    vk,
                    &counts,
                    &st.h_lp_vals[..total_verify],
                    top_vals,
                    top_ids,
                    max_top_lp,
                )
            } else {
                Vec::new()
            };
            return Ok((counts, tokens, logprobs));
        }

        // Exact full-vocabulary (and certified nucleus-shortlist) speculative verification:
        // DSpark-5 proposes deterministic tokens, so independent target draws per position
        // matched against drafts preserve the exact full-vocabulary target distribution.
        let full_rows: Vec<Range<usize>> = if any_full {
            std::iter::once(0..total_verify).collect()
        } else if sharded || rank == 0 {
            let ranks = if sharded { world_size } else { 1 };
            let n_packed = ranks * total_verify * SPARSE_PACK_STRIDE;
            pinned_d2h(
                &mut st.h_gathered_packed,
                gathered as *const c_void,
                n_packed,
                stream,
            )?;
            stream_sync(stream)?;
            uncovered_step_rows(&st.h_gathered_packed[..n_packed], step, &shortlists, vk)
        } else {
            Vec::new()
        };

        if rank == 0 {
            st.upload_verify_row_params(step, b, vk, stream)?;
            if !any_full && full_rows.first() != Some(&(0..total_verify)) {
                ops_spec::tp_merge_topk_and_sample(
                    &OnecatTpMergeSampleDesc {
                        gathered_packed: gathered,
                        temperatures: st.d_spec_row_temps as *const f32,
                        top_ps: st.d_spec_row_top_ps as *const f32,
                        top_ks: st.d_spec_row_top_ks as *const i32,
                        min_ps: st.d_spec_row_min_ps as *const f32,
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        out_token_ids: st.d_spec_scratch_tokens as *mut i32,
                        out_token_logprobs: if emit_lp {
                            st.d_out_logprobs as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_vals as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_ids as *mut i32
                        } else {
                            ptr::null_mut()
                        },
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        tp_size,
                        num_rows: total_verify as i32,
                        k: SPARSE_K as i32,
                        ..OnecatTpMergeSampleDesc::default()
                    },
                    stream,
                )?;
            }
        }

        let chunk_cap = runner
            .lm_head_max_full_logit_rows()
            .max(1)
            .min(total_verify.max(1));
        for (row_start, chunk_rows) in full_vocab_chunks(&full_rows, chunk_cap) {
            let chunk_logits =
                runner.gather_full_logits_range(tp_comm, row_start, chunk_rows, stream)?;
            if rank == 0 {
                let off4 = row_start * 4;
                let off8 = row_start * 8;
                let off_tlp = row_start * max_top_lp * 4;
                ops_spec::sample_tokens(
                    &OnecatSampleDesc {
                        logits: chunk_logits,
                        temperatures: DevicePtr::from_raw(st.d_spec_row_temps)
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        top_ps: DevicePtr::from_raw(st.d_spec_row_top_ps)
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        top_ks: DevicePtr::from_raw(st.d_spec_row_top_ks)
                            .byte_add(off4)
                            .as_typed_ptr::<i32>(),
                        min_ps: DevicePtr::from_raw(st.d_spec_row_min_ps)
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        seeds: DevicePtr::from_raw(st.d_seeds)
                            .byte_add(off8)
                            .as_typed_ptr::<u64>(),
                        step_offset: step.step_offset,
                        out_token_ids: DeviceMutPtr::from_raw(st.d_spec_scratch_tokens)
                            .byte_add(off4)
                            .as_typed_mut_ptr::<i32>(),
                        out_token_logprobs: if emit_lp {
                            DeviceMutPtr::from_raw(st.d_out_logprobs)
                                .byte_add(off4)
                                .as_typed_mut_ptr::<f32>()
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            DeviceMutPtr::from_raw(st.d_out_top_lp_vals)
                                .byte_add(off_tlp)
                                .as_typed_mut_ptr::<f32>()
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            DeviceMutPtr::from_raw(st.d_out_top_lp_ids)
                                .byte_add(off_tlp)
                                .as_typed_mut_ptr::<i32>()
                        } else {
                            ptr::null_mut()
                        },
                        batch_size: chunk_rows as i32,
                        vocab_size,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }

        if world_size > 1 {
            let c = tp_comm.ok_or_else(|| {
                anyhow::anyhow!("TP > 1 requires Comm for full-vocab verify sample broadcast")
            })?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_raw(st.d_spec_scratch_tokens),
                total_verify * 4,
                0,
                stream,
            )?;
        }
        pinned_d2h(
            &mut st.h_tokens,
            st.d_spec_scratch_tokens as *const c_void,
            total_verify,
            stream,
        )?;
        if emit_lp {
            pinned_d2h(
                &mut st.h_lp_vals,
                st.d_out_logprobs as *const c_void,
                total_verify,
                stream,
            )?;
            if max_top_lp > 0 {
                pinned_d2h(
                    &mut st.h_top_vals,
                    st.d_out_top_lp_vals as *const c_void,
                    top_n,
                    stream,
                )?;
                pinned_d2h(
                    &mut st.h_top_ids,
                    st.d_out_top_lp_ids as *const c_void,
                    top_n,
                    stream,
                )?;
            }
        }
        stream_sync(stream)?;

        let draft_k = vk.saturating_sub(1);
        let mut compact_drafts = Vec::with_capacity(b * draft_k);
        for s in 0..b {
            compact_drafts.extend_from_slice(&step.input.token_ids[s * vk + 1..(s + 1) * vk]);
        }
        let (mut counts, tokens) =
            match_spec_samples(&compact_drafts, &st.h_tokens[..total_verify], b, vk);
        if packed_masks.num_masked_rows > 0 {
            clamp_masked_verify_counts(step, &mut counts);
        }
        if has_pen {
            st.hist
                .record_verify_accepts(&step.input.state_slots, &counts, &tokens, vk);
        }
        let logprobs = if emit_lp {
            let top_vals = if max_top_lp > 0 {
                &st.h_top_vals[..top_n]
            } else {
                &[]
            };
            let top_ids = if max_top_lp > 0 {
                &st.h_top_ids[..top_n]
            } else {
                &[]
            };
            build_verify_accepted_logprobs(
                step,
                b,
                vk,
                &counts,
                &st.h_lp_vals[..total_verify],
                top_vals,
                top_ids,
                max_top_lp,
            )
        } else {
            Vec::new()
        };
        Ok((counts, tokens, logprobs))
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_standard_sample(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    tp_barrier: &Barrier,
    runner: &mut DeepseekV41Rank,
    sb: &StageSamplerBufs,
    step: &PpStepWire,
    vocab_size: i32,
    need_all_ranks: bool,
    stream: onecat_ops::OnecatStream,
) -> Result<Vec<Option<TokenLogprobInfo>>> {
    let b = step.input.num_seqs as usize;
    let b_i32 = step.input.num_seqs;
    let sharded = runner.lm_head_is_sharded();

    let want_lp = step.requests_logprobs();
    let max_top_lp = step.max_top_logprobs();
    let (shortlists, any_full, any_check) = classify_step_shortlists(step, b);
    let temps = pad_slice(&step.temperatures, b, 0.0);

    let bias_csr = pack_pp_bias_csr(&step.logit_bias, b);
    let packed_masks = pack_pp_bitmask_batch(&step.token_mask_bitmasks, b, 1, vocab_size as usize);
    with_sparse_state(|guard| -> Result<Vec<Option<TokenLogprobInfo>>> {
        let csr = build_step_csr(guard, step, b);
        let st = StageSparseState::ensure(
            guard,
            sess,
            world_size,
            b,
            b,
            csr.1.len(),
            bias_csr.ids.len(),
            packed_masks.num_masked_rows,
            packed_masks.bitmask_words,
            Some(tp_barrier),
            Some(stream),
        )?;
        let gathered = st.run_penalties_and_topk_gather(
            rank,
            world_size,
            tp_comm,
            runner.logits_ptr(),
            sharded,
            step,
            &temps,
            &csr,
            &bias_csr,
            &packed_masks,
            b,
            1,
            vocab_size,
            !any_full,
            stream,
        )?;
        let full_rows: Vec<Range<usize>> = if any_full {
            std::iter::once(0..b).collect()
        } else if any_check && (sharded || rank == 0) {
            let ranks = if sharded { world_size } else { 1 };
            let n_packed = ranks * b * SPARSE_PACK_STRIDE;
            pinned_d2h(
                &mut st.h_gathered_packed,
                gathered as *const c_void,
                n_packed,
                stream,
            )?;
            stream_sync(stream)?;
            uncovered_step_rows(&st.h_gathered_packed[..n_packed], step, &shortlists, 1)
        } else {
            Vec::new()
        };
        let all_sparse = !any_full && full_rows.is_empty();
        let emit_lp = rank == 0 && want_lp && b > 0;
        if rank == 0 || (need_all_ranks && sharded && all_sparse) {
            st.upload_filter_params(step, b, stream)?;
            if any_full {
                pinned_h2d(st.d_seq[B_TEMP], &mut st.h_temps, &temps, stream)?;
            }
            if !any_full && full_rows.first() != Some(&(0..b)) {
                ops_spec::tp_merge_topk_and_sample(
                    &OnecatTpMergeSampleDesc {
                        gathered_packed: gathered,
                        temperatures: st.d_seq[B_TEMP] as *const f32,
                        top_ps: st.d_seq[B_TOPP] as *const f32,
                        top_ks: st.d_seq[B_TOPK] as *const i32,
                        min_ps: st.d_seq[B_MINP] as *const f32,
                        out_token_ids: sb.d_out_tokens.as_mut_ptr() as *mut i32,
                        out_token_logprobs: if emit_lp {
                            st.d_out_logprobs as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_vals as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_ids as *mut i32
                        } else {
                            ptr::null_mut()
                        },
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        tp_size: if sharded { world_size as i32 } else { 1 },
                        num_rows: b_i32,
                        k: SPARSE_K as i32,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..OnecatTpMergeSampleDesc::default()
                    },
                    stream,
                )?;
            }
        }
        let chunk_cap = runner.lm_head_max_full_logit_rows().max(1).min(b.max(1));
        for (row_start, chunk_rows) in full_vocab_chunks(&full_rows, chunk_cap) {
            let chunk_logits =
                runner.gather_full_logits_range(tp_comm, row_start, chunk_rows, stream)?;
            if rank == 0 {
                let off4 = row_start * 4;
                let off8 = row_start * 8;
                let off_tlp = row_start * max_top_lp * 4;
                ops_spec::sample_tokens(
                    &OnecatSampleDesc {
                        logits: chunk_logits,
                        temperatures: DevicePtr::from_raw(st.d_seq[B_TEMP])
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        top_ps: DevicePtr::from_raw(st.d_seq[B_TOPP])
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        top_ks: DevicePtr::from_raw(st.d_seq[B_TOPK])
                            .byte_add(off4)
                            .as_typed_ptr::<i32>(),
                        min_ps: DevicePtr::from_raw(st.d_seq[B_MINP])
                            .byte_add(off4)
                            .as_typed_ptr::<f32>(),
                        out_token_ids: DeviceMutPtr::from_buf_offset(&sb.d_out_tokens, off4)
                            .as_typed_mut_ptr::<i32>(),
                        out_token_logprobs: if emit_lp {
                            DeviceMutPtr::from_raw(st.d_out_logprobs)
                                .byte_add(off4)
                                .as_typed_mut_ptr::<f32>()
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            DeviceMutPtr::from_raw(st.d_out_top_lp_vals)
                                .byte_add(off_tlp)
                                .as_typed_mut_ptr::<f32>()
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            DeviceMutPtr::from_raw(st.d_out_top_lp_ids)
                                .byte_add(off_tlp)
                                .as_typed_mut_ptr::<i32>()
                        } else {
                            ptr::null_mut()
                        },
                        seeds: DevicePtr::from_raw(st.d_seeds)
                            .byte_add(off8)
                            .as_typed_ptr::<u64>(),
                        step_offset: step.step_offset,
                        batch_size: chunk_rows as i32,
                        vocab_size,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }
        if need_all_ranks && (!all_sparse || !sharded) && world_size > 1 {
            let c = tp_comm.ok_or_else(|| {
                anyhow::anyhow!("TP > 1 requires Comm for sparse sample broadcast")
            })?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_buf(&sb.d_out_tokens),
                b * 4,
                0,
                stream,
            )?;
        }
        if emit_lp {
            pinned_d2h(
                &mut st.h_lp_vals,
                st.d_out_logprobs as *const c_void,
                b,
                stream,
            )?;
            let top_n = b * max_top_lp;
            if max_top_lp > 0 {
                pinned_d2h(
                    &mut st.h_top_vals,
                    st.d_out_top_lp_vals as *const c_void,
                    top_n,
                    stream,
                )?;
                pinned_d2h(
                    &mut st.h_top_ids,
                    st.d_out_top_lp_ids as *const c_void,
                    top_n,
                    stream,
                )?;
            }
            stream_sync(stream)?;
            let top_vals = if max_top_lp > 0 {
                &st.h_top_vals[..top_n]
            } else {
                &[]
            };
            let top_ids = if max_top_lp > 0 {
                &st.h_top_ids[..top_n]
            } else {
                &[]
            };
            return Ok(build_standard_logprobs(
                step,
                b,
                &st.h_lp_vals[..b],
                top_vals,
                top_ids,
                max_top_lp,
            ));
        }
        Ok(Vec::new())
    })
}
