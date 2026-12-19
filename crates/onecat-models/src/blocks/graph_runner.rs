// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Bucketed CUDA Graph Runner (`BucketedGraphRunner`).
//
// Consolidates priority eager bucket capture (`[1, 2, 4]`), deterministic TP-lockstep lazy
// on-demand capture for larger buckets (`[8, 16, 32, 64]`), barrier sync, and bucket replay.

use std::sync::Barrier;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{GraphCache, OnecatStream, Session};
use tracing::warn;

/// High-frequency latency-critical buckets captured eagerly at boot to cut startup capture >60%.
/// Only those a caller also lists as candidates: decode lists skip 3, speculative rounds have it.
pub const DEFAULT_PRIORITY_BUCKETS: [usize; 4] = [1, 2, 3, 4];

/// Deterministic capture/replay decision returned by `GraphBucketPolicy::decide_capture`.
/// Every TP rank reaches the exact same decision when given identical `(bucket, already_captured)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BucketDecision {
    /// Bucket is already cached in `GraphCache`; replay immediately.
    ReplayCached,
    /// Bucket is not yet cached and lazy on-demand capture is permitted; capture in lockstep then replay.
    LazyCaptureThenReplay,
    /// Bucket cannot be captured lazily (disabled or exceeds `max_bucket`); run eager fallback.
    EagerFallback,
}

/// Capture policy for `BucketedGraphRunner`.
#[derive(Debug, Clone)]
pub struct GraphBucketPolicy {
    pub eager_buckets: Vec<usize>,
    pub allow_lazy_capture: bool,
    pub max_bucket: usize,
}

impl GraphBucketPolicy {
    /// Priority-eager `[1, 2, 3, 4]` at boot with deterministic lazy on-demand capture up to `max_bucket`.
    pub fn priority_eager_with_lazy(max_bucket: usize) -> Self {
        let eager_buckets = DEFAULT_PRIORITY_BUCKETS
            .into_iter()
            .filter(|&b| b <= max_bucket)
            .collect();
        Self {
            eager_buckets,
            allow_lazy_capture: true,
            max_bucket,
        }
    }

    pub fn fixed_eager(buckets: &[usize]) -> Self {
        let mut sorted: Vec<usize> = buckets.iter().copied().filter(|&b| b > 0).collect();
        sorted.sort_unstable();
        sorted.dedup();
        let max_bucket = sorted.last().copied().unwrap_or(0);
        Self {
            eager_buckets: sorted,
            allow_lazy_capture: false,
            max_bucket,
        }
    }

    /// Selects the sorted subset of `candidate_buckets` that should be captured eagerly at boot.
    pub fn select_eager_buckets(&self, candidate_buckets: &[usize]) -> Vec<usize> {
        let mut out: Vec<usize> = candidate_buckets
            .iter()
            .copied()
            .filter(|&b| {
                b > 0
                    && (self.max_bucket == 0 || b <= self.max_bucket)
                    && self.eager_buckets.contains(&b)
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Deterministically maps a runtime batch size `needed` to the smallest valid bucket in `allowed_buckets`.
    #[inline]
    pub fn resolve_bucket(&self, needed: usize, allowed_buckets: &[usize]) -> Option<usize> {
        if needed == 0 {
            return None;
        }
        allowed_buckets
            .iter()
            .copied()
            .filter(|&cap| cap >= needed && (self.max_bucket == 0 || cap <= self.max_bucket))
            .min()
    }

    #[inline]
    pub fn can_capture_eager(&self, bucket: usize) -> bool {
        bucket > 0
            && (self.max_bucket == 0 || bucket <= self.max_bucket)
            && self.eager_buckets.contains(&bucket)
    }

    #[inline]
    pub fn can_capture_lazy(&self, bucket: usize) -> bool {
        self.allow_lazy_capture && bucket > 0 && (self.max_bucket == 0 || bucket <= self.max_bucket)
    }

    /// Pure deterministic capture decision for `(bucket, already_captured)` (TP-lockstep safe).
    #[inline]
    pub fn decide_capture(&self, bucket: usize, already_captured: bool) -> BucketDecision {
        if already_captured {
            BucketDecision::ReplayCached
        } else if self.can_capture_lazy(bucket) {
            BucketDecision::LazyCaptureThenReplay
        } else {
            BucketDecision::EagerFallback
        }
    }
}

/// Manages a family of bucketed CUDA Graphs backed by a `GraphCache`.
pub struct BucketedGraphRunner {
    cache: GraphCache,
    key_base: u64,
    captured_buckets: Vec<usize>,
    policy: GraphBucketPolicy,
}

impl BucketedGraphRunner {
    pub fn new(sess: &Session, key_base: u64, policy: GraphBucketPolicy) -> Result<Self> {
        Ok(Self {
            cache: GraphCache::new(sess)?,
            key_base,
            captured_buckets: Vec::new(),
            policy,
        })
    }

    #[inline]
    pub fn key_for(&self, bucket: usize) -> u64 {
        self.key_base + bucket as u64
    }

    #[inline]
    pub fn has_bucket(&self, bucket: usize) -> bool {
        self.cache.has(self.key_for(bucket))
    }

    #[inline]
    pub fn captured_buckets(&self) -> &[usize] {
        &self.captured_buckets
    }

    #[inline]
    pub fn policy(&self) -> &GraphBucketPolicy {
        &self.policy
    }

    #[inline]
    pub fn decide_bucket(&self, bucket: usize) -> BucketDecision {
        self.policy.decide_capture(bucket, self.has_bucket(bucket))
    }

    #[inline]
    pub fn should_capture_on_warmup(&self, bucket: usize) -> bool {
        !self.has_bucket(bucket)
            && (self.policy.can_capture_eager(bucket) || self.policy.can_capture_lazy(bucket))
    }

    /// Finds the smallest already-captured bucket `>= needed` (or `None` if none fits).
    #[inline]
    pub fn select_bucket(&self, needed: usize) -> Option<usize> {
        self.captured_buckets
            .iter()
            .copied()
            .find(|&cap| cap >= needed)
    }

    /// Selects the smallest captured bucket where `bucket * multiplier >= needed`.
    #[inline]
    pub fn select_scaled_bucket(&self, needed: usize, multiplier: usize) -> Option<usize> {
        self.captured_buckets
            .iter()
            .copied()
            .find(|&b| b.saturating_mul(multiplier) >= needed)
    }

    #[inline]
    pub fn launch_bucket(&self, bucket: usize, stream: OnecatStream) -> Result<()> {
        self.cache.launch(self.key_for(bucket), stream)?;
        Ok(())
    }

    #[inline]
    pub fn begin_capture(&self, stream: OnecatStream) -> Result<()> {
        self.cache.begin_capture(stream)?;
        Ok(())
    }

    #[inline]
    pub fn end_capture_bucket(&self, bucket: usize, stream: OnecatStream) -> Result<()> {
        self.cache.end_capture(self.key_for(bucket), stream)?;
        Ok(())
    }

    #[inline]
    pub fn record_captured_bucket(&mut self, bucket: usize) {
        if !self.captured_buckets.contains(&bucket) {
            self.captured_buckets.push(bucket);
            self.captured_buckets.sort_unstable();
        }
    }

    /// Captures a single `bucket` (without warmup; caller must ensure prior warmup & sync).
    pub fn capture_bucket_only<F>(
        &mut self,
        bucket: usize,
        stream: OnecatStream,
        mut record_fn: F,
    ) -> Result<()>
    where
        F: FnMut(OnecatStream) -> Result<()>,
    {
        let key = self.key_for(bucket);
        self.cache.begin_capture(stream)?;
        let res = record_fn(stream);
        match res {
            Ok(()) => {
                self.cache.end_capture(key, stream)?;
                self.record_captured_bucket(bucket);
                Ok(())
            }
            Err(err) => {
                let _ = self.cache.end_capture(key, stream);
                Err(err)
            }
        }
    }

    /// Captures `buckets` in lockstep with optional `tp_barrier`: prepare -> warmup -> sync -> capture.
    /// Stops gracefully on first capture failure (warning and returning captured subset).
    #[allow(clippy::too_many_arguments)]
    pub fn capture_buckets_lockstep<P, F>(
        &mut self,
        rank: usize,
        label: &str,
        buckets: &[usize],
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
        mut prepare_fn: P,
        mut run_fn: F,
    ) -> Result<Vec<usize>>
    where
        P: FnMut(usize, OnecatStream) -> Result<()>,
        F: FnMut(usize, OnecatStream) -> Result<()>,
    {
        let mut newly_captured = Vec::new();
        for &b in buckets {
            if b == 0 || (self.policy.max_bucket > 0 && b > self.policy.max_bucket) {
                continue;
            }
            prepare_fn(b, stream)?;
            run_fn(b, stream)?;
            ops_mem::stream_sync(stream)?;
            if let Some(bar) = tp_barrier {
                bar.wait();
            }

            let cap_res = self.capture_bucket_only(b, stream, |s| run_fn(b, s));
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            if let Err(e) = cap_res {
                warn!(
                    rank,
                    bucket = b,
                    label,
                    error = %e,
                    "CUDA Graph capture failed; using eager fallback for remaining buckets"
                );
                break;
            }
            newly_captured.push(b);
        }
        Ok(newly_captured)
    }

    /// Ensures `bucket` is captured lazily (if permitted by policy and not yet present), then launches it.
    /// Returns `Ok(true)` if launched via graph, `Ok(false)` if lazy capture is disabled or unavailable.
    pub fn ensure_lazy_and_launch<F>(
        &mut self,
        bucket: usize,
        stream: OnecatStream,
        mut record_fn: F,
    ) -> Result<bool>
    where
        F: FnMut(OnecatStream) -> Result<()>,
    {
        match self.decide_bucket(bucket) {
            BucketDecision::ReplayCached => {}
            BucketDecision::LazyCaptureThenReplay => {
                ops_mem::stream_sync(stream)?;
                self.capture_bucket_only(bucket, stream, &mut record_fn)?;
            }
            BucketDecision::EagerFallback => return Ok(false),
        }
        self.launch_bucket(bucket, stream)?;
        Ok(true)
    }

    /// TP-lockstep lazy on-demand capture (prepare -> warmup -> barrier -> capture -> barrier -> launch).
    pub fn ensure_lazy_lockstep_and_launch<P, F>(
        &mut self,
        bucket: usize,
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
        mut prepare_fn: P,
        mut record_fn: F,
    ) -> Result<bool>
    where
        P: FnMut(usize, OnecatStream) -> Result<()>,
        F: FnMut(OnecatStream) -> Result<()>,
    {
        match self.decide_bucket(bucket) {
            BucketDecision::ReplayCached => {}
            BucketDecision::LazyCaptureThenReplay => {
                prepare_fn(bucket, stream)?;
                record_fn(stream)?;
                ops_mem::stream_sync(stream)?;
                if let Some(bar) = tp_barrier {
                    bar.wait();
                }
                let cap_res = self.capture_bucket_only(bucket, stream, &mut record_fn);
                if let Some(bar) = tp_barrier {
                    bar.wait();
                }
                cap_res?;
            }
            BucketDecision::EagerFallback => return Ok(false),
        }
        self.launch_bucket(bucket, stream)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_eager_policy_captures_only_1_2_4_at_boot_and_lazy_captures_larger_buckets() {
        assert_eq!(DEFAULT_PRIORITY_BUCKETS, [1, 2, 3, 4]);

        let all_decode = [1, 2, 4, 8, 16, 32, 64];
        let policy = GraphBucketPolicy::priority_eager_with_lazy(64);
        assert_eq!(policy.select_eager_buckets(&all_decode), vec![1, 2, 4]);
        // Speculative rounds list 3, so three sequences do not pay for four.
        let all_mtp = [1, 2, 3, 4, 8, 16, 32, 64];
        assert_eq!(policy.select_eager_buckets(&all_mtp), vec![1, 2, 3, 4]);
        assert_eq!(policy.resolve_bucket(3, &all_mtp), Some(3));

        // Small max_bucket clamps priority eager set cleanly.
        let small = GraphBucketPolicy::priority_eager_with_lazy(2);
        assert_eq!(small.select_eager_buckets(&all_decode), vec![1, 2]);
        assert_eq!(
            small.decide_capture(4, false),
            BucketDecision::EagerFallback
        );

        // Runtime bucket resolution picks smallest bucket >= needed.
        assert_eq!(policy.resolve_bucket(0, &all_decode), None);
        assert_eq!(policy.resolve_bucket(1, &all_decode), Some(1));
        assert_eq!(policy.resolve_bucket(3, &all_decode), Some(4));
        assert_eq!(policy.resolve_bucket(5, &all_decode), Some(8));
        assert_eq!(policy.resolve_bucket(33, &all_decode), Some(64));
        assert_eq!(policy.resolve_bucket(65, &all_decode), None);

        // Deterministic TP-lockstep decisions across 4 ranks for cached vs lazy vs overflow.
        let mut captured_per_rank = [
            vec![1usize, 2, 4],
            vec![1, 2, 4],
            vec![1, 2, 4],
            vec![1, 2, 4],
        ];
        for &batch_size in &[1usize, 3, 5, 8, 12, 32, 65] {
            let bucket = policy.resolve_bucket(batch_size, &all_decode);
            let decisions: Vec<BucketDecision> = captured_per_rank
                .iter()
                .map(|caps| match bucket {
                    Some(b) => policy.decide_capture(b, caps.contains(&b)),
                    None => BucketDecision::EagerFallback,
                })
                .collect();
            assert!(
                decisions.windows(2).all(|w| w[0] == w[1]),
                "TP ranks diverged for batch_size={batch_size}: {decisions:?}"
            );
            if let Some(b) = bucket
                && decisions[0] == BucketDecision::LazyCaptureThenReplay
            {
                for caps in &mut captured_per_rank {
                    caps.push(b);
                    caps.sort_unstable();
                }
            }
        }
        for caps in &captured_per_rank {
            assert_eq!(caps, &vec![1, 2, 4, 8, 16, 32]);
        }
    }

    #[test]
    fn fixed_eager_policy_disables_lazy_capture() {
        let fixed = GraphBucketPolicy::fixed_eager(&[8, 2, 4, 2, 0]);
        assert_eq!(fixed.eager_buckets, vec![2, 4, 8]);
        assert_eq!(fixed.max_bucket, 8);
        assert!(!fixed.allow_lazy_capture);
        assert_eq!(fixed.decide_capture(4, true), BucketDecision::ReplayCached);
        assert_eq!(
            fixed.decide_capture(8, false),
            BucketDecision::EagerFallback
        );
        assert!(fixed.can_capture_eager(8));
        assert!(!fixed.can_capture_lazy(8));
    }
}
