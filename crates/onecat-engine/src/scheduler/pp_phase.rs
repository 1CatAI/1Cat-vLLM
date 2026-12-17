// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — SGLang-Aligned PP4 Coalesced Bounded-Quantum Scheduler & Aging-SRPT.
//
// Balances peak multi-node PP4 x TP4 (384-expert MXFP4 MoE) throughput with bounded interactive
// Decode inter-token latency (ITL) under mixed cold/hot Agent workloads:
// 1. Small-Prefill Coalescing while Decode is active: holds sub-chunk (`< 4096` total uncached
//    tokens) prefills without interrupting DSpark-5 Decode until EITHER accumulated uncached
//    prefill tokens reach `>= 4096` (full high-MFU MoE/TensorCore batch) OR the oldest pending
//    small prefill has waited `>= 1500 ms` (1.5s bounded wait). Zero wait when no decoders run.
// 2. Bounded Full-Chunk Prefill Quantum + Adaptive Decode Yield:
//    - Solo Prefill (`!mixed`) and `<= 32K` (8-chunk) mixed prompts stream full `4096`-tok 4-stage
//      pipelined chunks straight to completion with ZERO mid-prefill drain bubbles (~10K-13K tok/s).
//    - Ultra-long cold prefill storms (`> 32K` tokens / `> 2.5s`) with active decoders yield
//      cleanly to an adaptive pure FULL-graph DSpark-5 Decode quantum (`4..8` rounds ≈ 10-18 tokens
//      per active user in 0.35-0.75s) every `<= 8` chunks or `<= 2500 ms` (and opportunistically at
//      zero extra drain cost on `produces_output` once `>= 4` chunks or `>= 1500 ms`), eliminating
//      60-second Decode freezes while retaining ~80%+ peak Prefill throughput.
// 3. Uncached-Token Aging-SRPT (`8s` half-life): orders prefillers inside a burst by remaining
//    uncached tokens so warm-cache / short follow-ups emit Token 1 ahead of cold long prompts.

use std::time::{Duration, Instant};

use super::ActiveSequence;

/// Minimum accumulated uncached prefill tokens to immediately interrupt active PP4 Decode
/// (matches the full 4096-tok 384-expert MoE TensorCore chunk for ~10K+ tok/s efficiency).
const PP_COALESCE_TOKEN_THRESHOLD: usize = 4096;
/// Maximum time a small prefill (`< PP_COALESCE_TOKEN_THRESHOLD`) waits during active PP4 Decode
/// before flushing all accumulated small prefills together in one coalesced Prefill burst.
const PP_COALESCE_MAX_WAIT: Duration = Duration::from_millis(1500);
/// Maximum uninterrupted 4096-tok Prefill chunks in a single mixed-load burst (`8 * 4096 = 32,768`
/// tokens ≈ 2.2-2.5s at peak PP4 speed, so <= 32K prompts still complete with zero extra drains).
const PP_PREFILL_MAX_BURST_CHUNKS: usize = 8;
/// Wall-clock anti-starvation ceiling on a mixed-load Prefill burst so active decoders never stall
/// past ~2.5s even if Prefill throughput dips under heavy context length or host Engram I/O.
const PP_PREFILL_MAX_BURST_TIME: Duration = Duration::from_millis(2500);
/// Minimum chunks executed before wall-clock yield triggers (keeps 4-stage pipeline productive).
const PP_PREFILL_MIN_CHUNKS_BEFORE_TIME_YIELD: usize = 2;
/// Opportunistic zero-bubble yield threshold when a chunk already emitted Token 1 (`produces_output`,
/// which inherently drained the 4-stage pipeline to return logits to Stage 0).
const PP_PREFILL_OPPORTUNISTIC_YIELD_CHUNKS: usize = 4;
const PP_PREFILL_OPPORTUNISTIC_YIELD_TIME: Duration = Duration::from_millis(1500);
/// Aging half-life (seconds) for Uncached-Token Aging-SRPT.
const SRPT_AGING_HALF_LIFE_S: f64 = 8.0;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum PpPhase {
    /// Running pure FULL-graph DSpark-5 Decode while coalescing small incoming prefills.
    #[default]
    DecodeCoalescing,
    /// Streaming full 4096-tok pipelined Prefill chunks until completion or bounded-quantum yield.
    PrefillBurst { started_at: Instant, chunks: usize },
    /// Dedicated Decode yield quantum between long Prefill bursts when mixed decoders are active.
    DecodeYield {
        rounds_done: usize,
        target_rounds: usize,
    },
}

/// Scales the Decode yield quantum (`4..8` DSpark-5 rounds ≈ 10-18 tokens/user in ~0.35-0.75s)
/// proportionally to the number of active decoding sequences (SGLang batch-fair scheduling).
#[inline]
pub(super) fn adaptive_decode_yield_rounds(active_decoders: usize) -> usize {
    match active_decoders {
        0 => 0,
        1..=2 => 4,
        3..=8 => 6,
        _ => 8,
    }
}

#[derive(Debug, Default)]
pub(super) struct PpPrefillCoalescer {
    phase: PpPhase,
}

impl PpPrefillCoalescer {
    pub(super) fn reset(&mut self) {
        self.phase = PpPhase::DecodeCoalescing;
    }

    pub(super) fn clear_burst(&mut self) {
        self.phase = PpPhase::DecodeCoalescing;
    }

    /// Always keeps the full `configured` prefill chunk (`4096` tok) so PP4 MoE prefill runs at
    /// peak TensorCore/4-stage-pipeline utilization (~10K-13K tok/s).
    #[inline]
    pub(super) fn prefill_budget(&self, configured: usize) -> usize {
        configured
    }

    /// Decides whether active PP4 Decode should run this step (either coalescing small incoming
    /// prefills or servicing a bounded `DecodeYield` quantum) vs dispatching a Prefill chunk.
    ///
    /// Returns `true` when Decode should run this step, and `false` when Prefill should run.
    pub(super) fn should_coalesce_in_decode(
        &mut self,
        running: &[ActiveSequence],
        configured_chunk: usize,
        now: Instant,
    ) -> bool {
        match self.phase {
            PpPhase::DecodeYield {
                rounds_done,
                target_rounds,
            } => {
                let has_decoders = running.iter().any(|s| !s.is_prefilling());
                if has_decoders && rounds_done < target_rounds {
                    return true;
                }
                self.phase = PpPhase::PrefillBurst {
                    started_at: now,
                    chunks: 0,
                };
                false
            }
            PpPhase::PrefillBurst { started_at, chunks } => {
                // Defensive check: if wall-clock expired before next chunk while decoders wait.
                let active_decoders = running.iter().filter(|s| !s.is_prefilling()).count();
                let elapsed = now.saturating_duration_since(started_at);
                if active_decoders > 0
                    && (chunks >= PP_PREFILL_MAX_BURST_CHUNKS
                        || (chunks >= PP_PREFILL_MIN_CHUNKS_BEFORE_TIME_YIELD
                            && elapsed >= PP_PREFILL_MAX_BURST_TIME))
                {
                    let target_rounds = adaptive_decode_yield_rounds(active_decoders);
                    self.phase = PpPhase::DecodeYield {
                        rounds_done: 0,
                        target_rounds,
                    };
                    return true;
                }
                false
            }
            PpPhase::DecodeCoalescing => {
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
                    self.phase = PpPhase::PrefillBurst {
                        started_at: now,
                        chunks: 0,
                    };
                    return false;
                }
                true
            }
        }
    }

    /// Records a dispatched Prefill chunk and transitions to `DecodeYield` if mixed decoders are
    /// active and the bounded Prefill quantum (or opportunistic `produces_output` drain point)
    /// has been reached.
    pub(super) fn note_prefill_step(
        &mut self,
        mixed: bool,
        produces_output: bool,
        active_decoders: usize,
        now: Instant,
    ) {
        let (started_at, chunks) = match self.phase {
            PpPhase::PrefillBurst { started_at, chunks } => (started_at, chunks.saturating_add(1)),
            _ => (now, 1),
        };
        let elapsed = now.saturating_duration_since(started_at);
        let eff_decoders = if active_decoders > 0 {
            active_decoders
        } else if mixed && produces_output {
            // A prefiller just emitted Token 1 and is transitioning into Decode on commit.
            1
        } else {
            0
        };
        let hit_hard_quantum = chunks >= PP_PREFILL_MAX_BURST_CHUNKS
            || (chunks >= PP_PREFILL_MIN_CHUNKS_BEFORE_TIME_YIELD
                && elapsed >= PP_PREFILL_MAX_BURST_TIME);
        let hit_zero_bubble_yield = produces_output
            && (chunks >= PP_PREFILL_OPPORTUNISTIC_YIELD_CHUNKS
                || (chunks >= PP_PREFILL_MIN_CHUNKS_BEFORE_TIME_YIELD
                    && elapsed >= PP_PREFILL_OPPORTUNISTIC_YIELD_TIME));
        if mixed && eff_decoders > 0 && (hit_hard_quantum || hit_zero_bubble_yield) {
            self.phase = PpPhase::DecodeYield {
                rounds_done: 0,
                target_rounds: adaptive_decode_yield_rounds(eff_decoders),
            };
        } else {
            self.phase = PpPhase::PrefillBurst { started_at, chunks };
        }
    }

    /// Advances the `DecodeYield` round counter after one yielded Decode step completes.
    pub(super) fn note_decode_yield_step(&mut self, now: Instant) {
        if let PpPhase::DecodeYield {
            rounds_done,
            target_rounds,
        } = self.phase
        {
            let next = rounds_done.saturating_add(1);
            if next >= target_rounds {
                self.phase = PpPhase::PrefillBurst {
                    started_at: now,
                    chunks: 0,
                };
            } else {
                self.phase = PpPhase::DecodeYield {
                    rounds_done: next,
                    target_rounds,
                };
            }
        }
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
            restored_prefix_hash: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            split_checkpoints: Vec::new(),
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

    #[test]
    fn bounded_prefill_quantum_yields_to_active_decoders_without_breaking_32k_burst() {
        let t0 = Instant::now();
        let mut c = PpPrefillCoalescer::default();
        // 10 active decoders + 1 ultra-long 195K cold prompt (exact production incident shape).
        let mut running: Vec<ActiveSequence> =
            (1..=10).map(|id| make_seq(id, 4096, 4096, t0)).collect();
        running.push(make_seq(99, 195_890, 0, t0));

        // Enters PrefillBurst immediately on >= 4096 cold prompt.
        assert!(!c.should_coalesce_in_decode(&running, 4096, t0));

        // First 7 full 4096-tok chunks (28,672 tokens, < 2.5s) stay uninterrupted in Prefill!
        for step in 1..8 {
            c.note_prefill_step(true, false, 10, t0 + Duration::from_millis(step * 250));
            assert!(
                !c.should_coalesce_in_decode(
                    &running,
                    4096,
                    t0 + Duration::from_millis(step * 250)
                ),
                "chunk {step} (< 8) must remain uninterrupted in Prefill"
            );
        }

        // Chunk 8 (32,768 tokens) triggers adaptive DecodeYield (8 rounds for 10 active decoders)!
        let t8 = t0 + Duration::from_millis(2000);
        c.note_prefill_step(true, false, 10, t8);
        for r in 0..8 {
            assert!(
                c.should_coalesce_in_decode(&running, 4096, t8),
                "yield round {r}/8 must schedule Decode"
            );
            c.note_decode_yield_step(t8);
        }

        // Immediately after 8 Decode rounds, resumes PrefillBurst cleanly!
        assert!(!c.should_coalesce_in_decode(&running, 4096, t8));

        // Opportunistic zero-bubble yield on `produces_output` once >= 4 chunks ran.
        for step in 1..4 {
            c.note_prefill_step(true, false, 2, t8 + Duration::from_millis(step * 200));
            assert!(!c.should_coalesce_in_decode(
                &running,
                4096,
                t8 + Duration::from_millis(step * 200)
            ));
        }
        c.note_prefill_step(true, true, 2, t8 + Duration::from_millis(800));
        // 2 decoders -> 4 yield rounds!
        for _ in 0..4 {
            assert!(c.should_coalesce_in_decode(&running, 4096, t8 + Duration::from_millis(800)));
            c.note_decode_yield_step(t8 + Duration::from_millis(800));
        }
        assert!(!c.should_coalesce_in_decode(&running, 4096, t8 + Duration::from_millis(800)));

        // Wall-clock cap (>= 2 chunks and >= 2500ms) yields even if slow chunks haven't hit 8!
        c.note_prefill_step(true, false, 5, t8 + Duration::from_millis(1200));
        assert!(!c.should_coalesce_in_decode(&running, 4096, t8 + Duration::from_millis(1200)));
        c.note_prefill_step(true, false, 5, t8 + Duration::from_millis(3600));
        assert!(c.should_coalesce_in_decode(&running, 4096, t8 + Duration::from_millis(3600)));
    }
}
