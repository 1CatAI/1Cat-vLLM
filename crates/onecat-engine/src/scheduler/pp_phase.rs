// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — PP4 Agent-Coalesced Prefill-First Scheduler & Uncached Aging-SRPT.
//
// Maximizes multi-node PP4 x TP4 (384-expert MXFP4 MoE) cluster throughput in Agent workloads:
// 1. Small-Prefill Coalescing while Decode is active: holds sub-chunk (`< 4096` total uncached
//    tokens) prefills without interrupting DSpark-5 Decode until EITHER accumulated uncached
//    prefill tokens reach `>= 4096` (full high-MFU MoE/TensorCore batch) OR the oldest pending
//    small prefill has waited `>= 1500 ms` (1.5s bounded wait). Zero wait when no decoders run.
// 2. Uninterrupted Full-Chunk Prefill-First Burst: once Prefill begins (either a large prompt
//    `>= 4096` uncached tokens or a coalesced small batch), streams full `configured` (`4096`-tok)
//    4-stage pipelined chunks straight to completion (~10K-13K tok/s) with ZERO mid-prefill
//    pipeline drain bubbles, then immediately returns to pure FULL-graph DSpark-5 Decode.
// 3. Uncached-Token Aging-SRPT (`8s` half-life): orders prefillers inside a burst by remaining
//    uncached tokens so short/warm follow-ups emit Token 1 ahead of cold long prompts.

use std::time::{Duration, Instant};

use super::ActiveSequence;

/// Minimum accumulated uncached prefill tokens to immediately interrupt active PP4 Decode
/// (matches the full 4096-tok 384-expert MoE TensorCore chunk for ~10K+ tok/s efficiency).
const PP_COALESCE_TOKEN_THRESHOLD: usize = 4096;
/// Maximum time a small prefill (`< PP_COALESCE_TOKEN_THRESHOLD`) waits during active PP4 Decode
/// before flushing all accumulated small prefills together in one coalesced Prefill burst.
const PP_COALESCE_MAX_WAIT: Duration = Duration::from_millis(1500);
/// Aging half-life (seconds) for Uncached-Token Aging-SRPT.
const SRPT_AGING_HALF_LIFE_S: f64 = 8.0;

#[derive(Debug, Default)]
pub(super) struct PpPrefillCoalescer {
    /// True once a Prefill burst has started; stays true until every pending prefiller completes
    /// (`clear_burst` when `any_prefilling == false`), guaranteeing zero mid-prefill drains.
    in_prefill_burst: bool,
}

impl PpPrefillCoalescer {
    pub(super) fn reset(&mut self) {
        self.in_prefill_burst = false;
    }

    pub(super) fn clear_burst(&mut self) {
        self.in_prefill_burst = false;
    }

    /// Always keeps the full `configured` prefill chunk (`4096` tok) so PP4 MoE prefill runs at
    /// peak TensorCore/4-stage-pipeline utilization (~10K-13K tok/s).
    #[inline]
    pub(super) fn prefill_budget(&self, configured: usize) -> usize {
        configured
    }

    /// Decides whether active PP4 Decode should continue (coalescing small incoming prefills) or
    /// yield immediately to a full-chunk Prefill-First burst.
    ///
    /// Returns `true` when Decode should run this step (small prefills are still coalescing),
    /// and `false` when Prefill should take over and drain to completion.
    pub(super) fn should_coalesce_in_decode(
        &mut self,
        running: &[ActiveSequence],
        configured_chunk: usize,
        now: Instant,
    ) -> bool {
        if self.in_prefill_burst {
            return false;
        }
        let threshold = configured_chunk.clamp(1024, PP_COALESCE_TOKEN_THRESHOLD);
        let mut total_uncached = 0usize;
        let mut oldest_wait = Duration::ZERO;
        for seq in running {
            if !seq.is_prefilling() {
                continue;
            }
            let rem = seq
                .req
                .prompt_tokens
                .len()
                .saturating_sub(seq.prompt_processed);
            total_uncached = total_uncached.saturating_add(rem);
            let waited = now.saturating_duration_since(seq.admitted_at);
            if waited > oldest_wait {
                oldest_wait = waited;
            }
        }
        if total_uncached == 0 {
            return true;
        }
        if total_uncached >= threshold || oldest_wait >= PP_COALESCE_MAX_WAIT {
            self.in_prefill_burst = true;
            return false;
        }
        true
    }

    /// Marks that a Prefill step was dispatched (e.g., when `!mixed` or `!decoders_fit()`).
    pub(super) fn enter_prefill_burst(&mut self) {
        self.in_prefill_burst = true;
    }
}

/// Computes Aging-SRPT priority score (lower = higher priority) on remaining uncached tokens.
#[inline]
pub(super) fn aging_srpt_score(remaining_uncached: usize, age_secs: f64) -> f64 {
    let clamped_age = if age_secs.is_finite() && age_secs > 0.0 {
        age_secs
    } else {
        0.0
    };
    let decay = 2.0_f64.powf((clamped_age / SRPT_AGING_HALF_LIFE_S).min(20.0));
    (remaining_uncached.max(1) as f64) / decay
}

/// Returns indices of prefilling sequences in scheduling priority order:
/// - Preserves FIFO order when `preserve_fifo` is true (single-node PP=1 or symmetric tail-pack).
/// - Otherwise orders by Uncached-Token Aging-SRPT so warm-cache / short deltas finish ahead of
///   cold long prompts with zero starvation.
pub(super) fn order_prefill_indices(
    running: &[ActiveSequence],
    now: Instant,
    preserve_fifo: bool,
) -> Vec<usize> {
    let mut indices: Vec<usize> = running
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| s.is_prefilling().then_some(idx))
        .collect();
    if preserve_fifo || indices.len() <= 1 {
        return indices;
    }
    indices.sort_by(|&a, &b| {
        let sa = &running[a];
        let sb = &running[b];
        let rem_a = sa
            .req
            .prompt_tokens
            .len()
            .saturating_sub(sa.prompt_processed);
        let rem_b = sb
            .req
            .prompt_tokens
            .len()
            .saturating_sub(sb.prompt_processed);
        let age_a = now.saturating_duration_since(sa.admitted_at).as_secs_f64();
        let age_b = now.saturating_duration_since(sb.admitted_at).as_secs_f64();
        aging_srpt_score(rem_a, age_a)
            .total_cmp(&aging_srpt_score(rem_b, age_b))
            .then_with(|| a.cmp(&b))
    });
    indices
}

#[cfg(test)]
mod tests {
    use tokio::sync::mpsc;

    use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

    use super::*;

    fn make_seq(
        id: u64,
        prompt_len: usize,
        processed: usize,
        admitted_at: Instant,
    ) -> ActiveSequence {
        let (tx, _rx) = mpsc::unbounded_channel();
        ActiveSequence {
            req: GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: vec![42; prompt_len],
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams::default(),
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            },
            gdn_slot: id as i32,
            mtp_slot: -1,
            needs_gdn_reset: false,
            needs_ngram_prefix_seed: false,
            pending_gdn_restore: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            prompt_processed: processed,
            initial_uncached_tokens: prompt_len.saturating_sub(processed),
            admitted_at,
            kv_len: processed,
            mtp_ready: false,
            generated_tokens: Vec::new(),
            all_tokens: vec![42; prompt_len],
            penalty_counts: Default::default(),
        }
    }

    #[test]
    fn small_prefills_coalesce_during_decode_until_4096_tokens_or_1500ms_deadline() {
        let now = Instant::now();
        let mut c = PpPrefillCoalescer::default();
        assert_eq!(c.prefill_budget(4096), 4096);

        // 1 active decoder + 2 fresh small prefills (800 + 800 = 1600 < 4096, waited 200ms < 1500ms):
        // MUST stay in Decode (coalesce small prefills without interrupting Decode!).
        let t_recent = now.checked_sub(Duration::from_millis(200)).unwrap_or(now);
        let running = vec![
            make_seq(1, 1024, 1024, t_recent),
            make_seq(2, 800, 0, t_recent),
            make_seq(3, 800, 0, t_recent),
        ];
        assert!(c.should_coalesce_in_decode(&running, 4096, now));

        // Once accumulated uncached tokens hit 4096 (add 2500-tok prefill), flush IMMEDIATELY!
        let mut running_full = running;
        running_full.push(make_seq(4, 2500, 0, now));
        assert!(!c.should_coalesce_in_decode(&running_full, 4096, now));

        // Once inside a Prefill burst, stay uninterrupted in Prefill even as remaining drops < 4096!
        let tail_only = vec![
            make_seq(1, 1024, 1024, t_recent),
            make_seq(4, 2500, 2000, now),
        ];
        assert!(!c.should_coalesce_in_decode(&tail_only, 4096, now));

        // After all prefills complete, clear_burst re-arms small-prefill coalescing.
        c.clear_burst();
        let t_old = now.checked_sub(Duration::from_millis(1600)).unwrap_or(now);
        let one_old_small = vec![make_seq(1, 1024, 1024, t_old), make_seq(5, 300, 0, t_old)];
        assert!(!c.should_coalesce_in_decode(&one_old_small, 4096, now));
    }

    #[test]
    fn large_cold_prompt_triggers_prefill_first_burst_with_zero_wait() {
        let now = Instant::now();
        let mut c = PpPrefillCoalescer::default();
        let running = vec![make_seq(1, 2048, 2048, now), make_seq(2, 32768, 0, now)];
        assert!(!c.should_coalesce_in_decode(&running, 4096, now));
    }

    #[test]
    fn aging_srpt_prioritizes_warm_2k5_over_cold_167k_without_starvation() {
        assert!(aging_srpt_score(2_500, 0.0) < aging_srpt_score(167_000, 0.0));
        assert!(aging_srpt_score(167_000, 56.0) < aging_srpt_score(2_500, 0.0));
    }
}
