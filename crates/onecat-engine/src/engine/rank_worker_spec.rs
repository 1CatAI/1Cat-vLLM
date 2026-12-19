// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Speculative CUDA Graph capture helpers for the rank worker.
//
// Split out of `rank_worker` / `rank_worker_init` to keep both under the 800 LOC
// anti-monolith cap. Owns the Stage 2 (wide verification) capture path: suffix-drafted
// rounds verify up to `SPEC_VERIFY_K_CEIL` draft tokens with verify+sync graphs only —
// the DFlash2 draft graph is never launched for host-proposed rounds (`upload_external_drafts`
// replaces it), so a width beyond the model drafter's step count never runs the draft forward.

use std::collections::HashSet;
use std::sync::atomic::Ordering;

use anyhow::Result;
use onecat_models::blocks::GraphBucketPolicy;
use onecat_models::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, ModelRunner, spec_graph_key,
};
use onecat_ops::{GraphCache, OnecatStream, stream_sync};
use onecat_plan::SPEC_VERIFY_K_CEIL;
use tracing::warn;

use super::rank_worker_init::{
    ActiveRankState, RankCtx, capture_mtp_bucket_lockstep, capture_mtp_phase,
};

/// Resolves the sorted-descending discrete draft widths (`1..=max_k`) eligible for CUDA Graph
/// capture. Track A (`spec_dynamic == false`) captures ONLY `[max_k]`; Track B (`spec_dynamic ==
/// true`) captures every legal width advertised by `ModelRunner::spec_capture_widths()`.
pub(super) fn resolve_spec_capture_widths(
    max_k: usize,
    spec_dynamic: bool,
    runner_widths: Vec<usize>,
) -> Vec<usize> {
    if max_k == 0 {
        return Vec::new();
    }
    if !spec_dynamic {
        return vec![max_k];
    }
    let mut widths: Vec<usize> = runner_widths
        .into_iter()
        .filter(|&k| (1..=max_k).contains(&k))
        .collect();
    if widths.is_empty() {
        widths.push(max_k);
    }
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    widths
}

/// A wide suffix tier is captured only where its verify width keeps the round's total tokens
/// within the model drafter's own verify budget (`mtp_max_b * (max_k + 1)`): every M-generic
/// decode/verify kernel then runs at token counts the K <= max_k rounds already exercise, and
/// larger batches (which the GDN slot window cannot fit at the wide width anyway) stay narrow.
pub(super) fn wide_tier_fits_verify_budget(
    bucket: usize,
    k: usize,
    mtp_max_b: usize,
    max_k: usize,
) -> bool {
    bucket * (k + 1) <= mtp_max_b.max(1) * (max_k + 1)
}

/// Captures ONLY the verify+sync graphs of a wide suffix round (Stage 2). The DFlash2 draft
/// graph is deliberately not captured: `upload_external_drafts` replaces the draft launch for
/// host-proposed rounds, so a width beyond the model drafter's step count never runs the
/// draft forward. Mirrors `capture_mtp_bucket_lockstep`'s barrier/abort protocol.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_mtp_suffix_verify_sync(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    k: usize,
    max_k: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let (sess, comm, bar, abort) = (
        &ctx.sess,
        ctx.comm.as_ref(),
        &ctx.graph_barrier,
        &ctx.mtp_graph_abort,
    );
    let b = bucket;
    runner.set_mtp_capture_width(k);
    let verify_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k),
        stream,
        |r| {
            r.prepare_mtp_verify_capture(sess, b, stream)?;
            r.forward_mtp_verify_prepared(sess, comm, b, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_verify_prepared(sess, comm, b, stream),
    );
    let sync_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k),
        stream,
        |r| {
            r.prepare_mtp_sync_capture(sess, b, stream)?;
            r.forward_mtp_sync_prepared(sess, comm, b, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_sync_prepared(sess, comm, b, stream),
    );
    runner.set_mtp_capture_width(max_k);

    let aborted = ctx.mtp_graph_abort.load(Ordering::Acquire);
    ctx.graph_barrier.wait();
    if ctx.rank == 0 {
        ctx.mtp_graph_abort.store(false, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    if let Err(e) = verify_res.and(sync_res) {
        warn!(
            rank = ctx.rank,
            bucket,
            k,
            error = %e,
            "wide-suffix CUDA Graph capture failed for tier; skipping tier"
        );
        return Ok(false);
    }
    if aborted {
        return Ok(false);
    }
    Ok(true)
}

/// Boot-time Stage 2 pass: captures the verify+sync graphs of the widest suffix round
/// (k = SPEC_VERIFY_K_CEIL) on the eager buckets, Track B only (Track A stays pure fixed-K)
/// and only for spec engines that accept host-proposed drafts. Returns the captured wide
/// widths; a tier that fails capture is simply absent from `captured_spec_ks`, so those
/// buckets fall back to the model widths (and to eager execution) exactly as before.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_wide_suffix_tiers(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    mtp_max_b: usize,
    all_mtp: &[usize],
    max_k: usize,
    stream: OnecatStream,
    mtp_aborted: bool,
    captured_mtp_tiers: &mut HashSet<(usize, usize)>,
    failed_mtp_tiers: &mut HashSet<(usize, usize)>,
    captured_spec_ks: &mut [(usize, Vec<usize>)],
) -> Result<Vec<usize>> {
    let mut suffix_capture_ks: Vec<usize> = Vec::new();
    if ctx.plan.enable_cudagraph
        && ctx.plan.spec_dynamic
        && runner.has_mtp()
        && !mtp_aborted
        && runner.accepts_external_drafts()
        && SPEC_VERIFY_K_CEIL >= 1
    {
        let wide_k = SPEC_VERIFY_K_CEIL;
        let eager_suffix =
            GraphBucketPolicy::priority_eager_with_lazy(mtp_max_b).select_eager_buckets(all_mtp);
        for &bucket in eager_suffix
            .iter()
            .filter(|&&b| wide_tier_fits_verify_budget(b, wide_k, mtp_max_b, max_k))
        {
            let ok = capture_mtp_suffix_verify_sync(
                ctx,
                runner,
                graph_cache,
                bucket,
                wide_k,
                max_k,
                stream,
            )?;
            if ok {
                captured_mtp_tiers.insert((bucket, wide_k));
                if let Some(entry) = captured_spec_ks.iter_mut().find(|(b, _)| *b == bucket)
                    && !entry.1.contains(&wide_k)
                {
                    entry.1.push(wide_k);
                    entry.1.sort_unstable_by(|a, b| b.cmp(a));
                }
            } else {
                failed_mtp_tiers.insert((bucket, wide_k));
            }
        }
        if captured_mtp_tiers.iter().any(|&(_, k)| k == wide_k) {
            suffix_capture_ks.push(wide_k);
        }
    }
    Ok(suffix_capture_ks)
}

/// Lazily captures the spec tier a round needs and reports the effective bucket when every
/// required graph is captured (Hard Zero-Eager Invariant). Wide suffix tiers (`k_wide`)
/// carry verify+sync graphs only; model-drafted rounds keep the draft+verify+sync lockstep.
pub(super) fn ensure_spec_graphs(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    k: usize,
    is_ext: bool,
    bucket: Option<usize>,
    max_k: usize,
    stream: OnecatStream,
) -> Result<Option<usize>> {
    let k_wide = is_ext
        && k <= SPEC_VERIFY_K_CEIL
        && !st.spec_capture_widths.contains(&k)
        && bucket.is_some_and(|b| {
            wide_tier_fits_verify_budget(b, k, ctx.spec_batch_limit.load(Ordering::Acquire), max_k)
        });
    let k_graph_eligible = ((1..=max_k).contains(&k)
        && bucket.map_or_else(
            || st.spec_capture_widths.contains(&k),
            |b| {
                if ctx.plan.spec_dynamic {
                    st.runner.spec_capture_widths_for_bucket(b).contains(&k)
                } else {
                    k == max_k
                }
            },
        ))
        || (k_wide && st.suffix_capture_ks.contains(&k));
    if k_graph_eligible
        && let Some(bucket) = bucket
        && ctx.plan.enable_cudagraph
        && !st.captured_mtp_tiers.contains(&(bucket, k))
        && !st.failed_mtp_tiers.contains(&(bucket, k))
    {
        let ok = if k_wide {
            capture_mtp_suffix_verify_sync(
                ctx,
                st.runner.as_mut(),
                &st.graph_cache,
                bucket,
                k,
                max_k,
                stream,
            )?
        } else {
            capture_mtp_bucket_lockstep(
                ctx,
                st.runner.as_mut(),
                &st.graph_cache,
                bucket,
                k,
                max_k,
                false,
                stream,
            )?
        };
        if ok {
            st.captured_mtp_tiers.insert((bucket, k));
        } else {
            st.failed_mtp_tiers.insert((bucket, k));
        }
    }
    Ok(bucket.filter(|&bucket| {
        k_graph_eligible
            && st.captured_mtp_tiers.contains(&(bucket, k))
            && (is_ext
                || st
                    .graph_cache
                    .has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, bucket, k, max_k)))
            && st
                .graph_cache
                .has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, k, max_k))
            && st
                .graph_cache
                .has(spec_graph_key(MTP_SYNC_GRAPH_BASE, bucket, k, max_k))
    }))
}

#[cfg(test)]
mod tests {
    use super::resolve_spec_capture_widths;

    #[test]
    fn wide_tiers_stay_within_the_drafter_verify_token_budget() {
        use super::wide_tier_fits_verify_budget as fits;
        // DFlash2-7 at batch limit 4 verifies at most 4 * 8 = 32 tokens per round.
        assert!(fits(1, 15, 4, 7) && fits(2, 15, 4, 7));
        assert!(!fits(4, 15, 4, 7));
        assert!(fits(4, 7, 4, 7));
    }

    #[test]
    fn resolve_spec_capture_widths_respects_track_a_and_sanitizes_track_b() {
        assert!(resolve_spec_capture_widths(0, true, vec![7, 3, 1]).is_empty());
        assert_eq!(
            resolve_spec_capture_widths(7, false, vec![7, 3, 1]),
            vec![7]
        );
        assert_eq!(
            resolve_spec_capture_widths(7, true, vec![1, 7, 3, 3, 0, 9]),
            vec![7, 3, 1]
        );
        assert_eq!(resolve_spec_capture_widths(4, true, vec![]), vec![4]);
    }
}
