// SPDX-License-Identifier: Apache-2.0
use super::super::rank_worker_init::{ActiveRankState, RankCtx};
use super::super::submit::build_ngram_seed_step;
use super::super::types::StepDispatch;
use anyhow::Result;
use onecat_ops::OnecatStream;
use onecat_plan::SpecAccelPolicy;

pub(super) fn run_mtp_prefill_sync(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    step: &StepDispatch,
    sampled_tokens: &[i32],
    stream: OnecatStream,
) -> Result<()> {
    if !step.ngram_prefix_seeds.is_empty()
        && st
            .runner
            .accel_profile()
            .is_some_and(|a| a.spec.policy == SpecAccelPolicy::NgramLookup && a.spec.active)
    {
        let seed_step = build_ngram_seed_step(&step.ngram_prefix_seeds);
        if seed_step.num_seqs > 0 {
            st.runner
                .mtp_prefill_sync(&ctx.sess, ctx.comm.as_ref(), &seed_step, &[], stream)?;
        }
    }
    st.runner
        .draft_prefix_sync(&step.input, &step.restore_gdn_copies, true, stream)?;
    st.runner.mtp_prefill_sync(
        &ctx.sess,
        ctx.comm.as_ref(),
        &step.input,
        sampled_tokens,
        stream,
    )?;
    st.runner
        .draft_prefix_sync(&step.input, &step.save_gdn_copies, false, stream)
}
