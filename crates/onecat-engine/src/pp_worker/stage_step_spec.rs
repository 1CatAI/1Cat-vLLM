// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Final-Stage Sparse Top-K Sampling, Penalties & Speculative Rejection.

use std::ffi::c_void;
use std::ptr;
use std::sync::Barrier;

use anyhow::Result;
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{self as ops_spec, OnecatSpecRejectionTopkDesc, OnecatTpMergeSampleDesc};
use onecat_ops::{Comm, DeviceMutPtr, OnecatSampleDesc, Session, stream_sync};

use crate::request::TokenLogprobInfo;

use super::stage_sparse_state::{
    B_ACNT, B_MINP, B_TEMP, B_TOPK, B_TOPP, SPARSE_K, StageSparseState, build_step_csr, pinned_d2h,
    pinned_h2d, with_sparse_state,
};
pub(super) use super::stage_sparse_state::{
    preinit_sparse_state_tls, record_output_tokens_tls, record_prompt_tokens_tls,
    reset_sparse_slots_tls,
};
use super::stage_step_pack::{
    build_standard_logprobs, build_verify_accepted_logprobs, clamp_masked_verify_counts,
    expand_row_temperatures, pack_pp_bias_csr, pack_pp_bitmask_batch,
};
use super::stage_worker::StageSamplerBufs;
use super::wire::{PpStepWire, pad_slice};

pub(super) type VerifySampleOut = (Vec<i32>, Vec<i32>, Vec<Option<TokenLogprobInfo>>);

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
    let temps = pad_slice(&step.temperatures, b, 0.0);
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
            true,
            stream,
        )?;
        let tp_size = if sharded { world_size as i32 } else { 1 };
        let emit_lp = rank == 0 && want_lp && total_verify > 0;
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
        let top_n = total_verify * max_top_lp;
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
    let use_sparse = step.top_ks.iter().all(|&tk| tk <= SPARSE_K as i32);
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
            use_sparse,
            stream,
        )?;
        let full_logits = if use_sparse {
            ptr::null()
        } else {
            runner.gather_full_logits(tp_comm, b_i32, stream)?
        };
        let emit_lp = rank == 0 && want_lp && b > 0;
        if rank == 0 || (need_all_ranks && sharded && use_sparse) {
            st.upload_filter_params(step, b, stream)?;
            if use_sparse {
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
            } else {
                pinned_h2d(st.d_seq[B_TEMP], &mut st.h_temps, &temps, stream)?;
                ops_spec::sample_tokens(
                    &OnecatSampleDesc {
                        logits: full_logits,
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
                        batch_size: b_i32,
                        vocab_size,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }
        if need_all_ranks && (!use_sparse || !sharded) && world_size > 1 {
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
