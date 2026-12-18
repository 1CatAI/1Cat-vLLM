// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for Unified StepBudgetController, AdmissionWatermark,
// SchedulePolicy (LPM vs FCFS), Aging-SRPT, PP4 Bounded-Quantum Coalescer, and ITL Telemetry.

use std::time::{Duration, Instant};

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

fn test_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_seq(id: u64, prompt_len: usize, processed: usize, admitted_at: Instant) -> ActiveSequence {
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
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        gdn_slot: id as i32,
        mtp_slot: -1,
        needs_gdn_reset: false,
        needs_engram_seed: false,
        needs_penalty_seed: false,
        needs_ngram_prefix_seed: false,
        pending_gdn_restore: None,
        restored_prefix_hash: None,
        checkpoint_targets: Vec::new(),
        periodic_checkpoints: Vec::new(),
        split_checkpoints: Vec::new(),
        prompt_processed: processed,
        initial_uncached_tokens: prompt_len.saturating_sub(processed),
        admitted_at,
        arrival_cycle: 0,
        last_token_at: None,
        kv_len: processed,
        mtp_ready: false,
        generated_tokens: Vec::new(),
        all_tokens: vec![42; prompt_len],
        penalty_counts: Default::default(),
        last_logprob: None,
    }
}

fn make_req(id: u64, prompt: Vec<i32>, max_tokens: usize) -> GenerateRequest {
    let (tx, _rx) = mpsc::unbounded_channel();
    GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx,
    }
}

/// Builds a request carrying an explicit scheduler `priority`; the caller must keep the
/// returned receiver alive so `admit_waiting()` does not treat the closed channel as cancelled.
fn make_priority_req(
    id: u64,
    priority: i32,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[test]
fn isolated_prompts_keep_their_budget_and_mixed_steps_respect_the_cap() {
    let mut policy = StepBudgetController::default();
    assert_eq!(policy.prefill_budget(1024, true), 512);
    policy.seconds_per_token = Some(0.00018);
    assert_eq!(policy.prefill_budget(2048, true), 1024);
    assert_eq!(policy.prefill_budget(300, true), 300);
    // 256-aligned tiling avoids the 2x cliff at 2^k boundaries (0.200 / 0.00021 = 952 -> 768).
    policy.seconds_per_token = Some(0.00021);
    assert_eq!(policy.prefill_budget(4096, true), 768);
    policy.seconds_per_token = Some(0.01);
    assert_eq!(policy.prefill_budget(1024, true), 512);
    assert_eq!(policy.prefill_budget(32, true), 32);
    assert_eq!(policy.prefill_budget(1024, false), 1024);
}

#[test]
fn full_width_prefill_observation_replaces_small_warmup_seed() {
    let kv = PagedKvPool::new(512, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 4096, 8192, false, 0, 0, vec![63]);
    sched.observe_prefill(512, 0.148);
    assert_eq!(sched.policy.prefill_budget(4096, true), 512);
    sched.observe_prefill(4096, 0.718);
    assert_eq!(sched.policy.prefill_budget(4096, true), 1024);
    sched.observe_prefill(256, 0.070);
    assert!(sched.policy.prefill_budget(4096, true) >= 768);
}

#[test]
fn pp_mode_keeps_full_chunk_budget_and_runs_uninterrupted_prefill_burst() {
    let mut policy = StepBudgetController::default();
    policy.set_pp_stages(4);
    assert_eq!(policy.prefill_budget(4096, false), 4096);
    assert_eq!(policy.prefill_budget(4096, true), 4096);

    let now = Instant::now();
    policy.after_prefill(true, false, 1, now);
    assert!(!policy.decode_due(&[], 4096, now));
    policy.after_prefill(true, true, 1, now);
    assert!(!policy.decode_due(&[], 4096, now));

    policy.clear_prefill_turn();
    assert!(policy.decode_due(&[], 4096, now));
}

#[test]
fn small_prefills_coalesce_during_decode_until_4096_tokens_or_1500ms_deadline() {
    let now = Instant::now();
    let mut c = StepBudgetController::default();
    c.set_pp_stages(4);
    assert_eq!(c.prefill_budget(4096, true), 4096);

    let t_recent = now.checked_sub(Duration::from_millis(200)).unwrap_or(now);
    let running = vec![
        make_seq(1, 1024, 1024, t_recent),
        make_seq(2, 800, 0, t_recent),
        make_seq(3, 800, 0, t_recent),
    ];
    assert!(c.decode_due(&running, 4096, now));

    let mut running_full = running;
    running_full.push(make_seq(4, 2500, 0, now));
    assert!(!c.decode_due(&running_full, 4096, now));

    let tail_only = vec![
        make_seq(1, 1024, 1024, t_recent),
        make_seq(4, 2500, 2000, now),
    ];
    assert!(!c.decode_due(&tail_only, 4096, now));

    c.clear_prefill_turn();
    let t_old = now.checked_sub(Duration::from_millis(1600)).unwrap_or(now);
    let one_old_small = vec![make_seq(1, 1024, 1024, t_old), make_seq(5, 300, 0, t_old)];
    assert!(!c.decode_due(&one_old_small, 4096, now));
}

#[test]
fn large_cold_prompt_triggers_prefill_first_burst_with_zero_wait() {
    let now = Instant::now();
    let mut c = StepBudgetController::default();
    c.set_pp_stages(4);
    let running = vec![make_seq(1, 2048, 2048, now), make_seq(2, 32768, 0, now)];
    assert!(!c.decode_due(&running, 4096, now));
}

#[test]
fn aging_srpt_prioritizes_warm_2k5_over_cold_167k_without_starvation() {
    assert!(aging_srpt_score(2_500, 0.0) < aging_srpt_score(167_000, 0.0));
    assert!(aging_srpt_score(167_000, 56.0) < aging_srpt_score(2_500, 0.0));
}

#[test]
fn bounded_prefill_quantum_yields_to_active_decoders_without_breaking_32k_burst() {
    let t0 = Instant::now();
    let mut c = StepBudgetController::default();
    c.set_pp_stages(4);
    let mut running: Vec<ActiveSequence> =
        (1..=10).map(|id| make_seq(id, 4096, 4096, t0)).collect();
    running.push(make_seq(99, 195_890, 0, t0));

    assert!(!c.decode_due(&running, 4096, t0));

    for step in 1..8 {
        c.after_prefill(true, false, 10, t0 + Duration::from_millis(step * 250));
        assert!(
            !c.decode_due(&running, 4096, t0 + Duration::from_millis(step * 250)),
            "chunk {step} (< 8) must remain uninterrupted in Prefill"
        );
    }

    let t8 = t0 + Duration::from_millis(2000);
    c.after_prefill(true, false, 10, t8);
    assert_eq!(c.current_phase(&running), SchedulerPhase::DecodeYield);
    for r in 0..8 {
        assert!(
            c.decode_due(&running, 4096, t8),
            "yield round {r}/8 must schedule Decode"
        );
        c.after_decode_yield_at(t8);
    }

    assert!(!c.decode_due(&running, 4096, t8));
    assert_eq!(c.current_phase(&running), SchedulerPhase::PrefillBurst);

    for step in 1..4 {
        c.after_prefill(true, false, 2, t8 + Duration::from_millis(step * 200));
        assert!(!c.decode_due(&running, 4096, t8 + Duration::from_millis(step * 200)));
    }
    c.after_prefill(true, true, 2, t8 + Duration::from_millis(800));
    for _ in 0..4 {
        assert!(c.decode_due(&running, 4096, t8 + Duration::from_millis(800)));
        c.after_decode_yield_at(t8 + Duration::from_millis(800));
    }
    assert!(!c.decode_due(&running, 4096, t8 + Duration::from_millis(800)));

    c.after_prefill(true, false, 5, t8 + Duration::from_millis(1200));
    assert!(!c.decode_due(&running, 4096, t8 + Duration::from_millis(1200)));
    c.after_prefill(true, false, 5, t8 + Duration::from_millis(3600));
    assert!(c.decode_due(&running, 4096, t8 + Duration::from_millis(3600)));
}

#[test]
fn pp_prefill_tail_reserve_packs_eight_concurrent_16k_tails_together() {
    let kv = PagedKvPool::new(16384, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
    sched.policy.set_pp_stages(4);
    let mut _rxs = Vec::new();
    for i in 0..8i32 {
        let mut prompt = vec![100 + i; 16384];
        prompt[0] = 1000 + i;
        let (tx, rx) = mpsc::unbounded_channel();
        _rxs.push(rx);
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: (i + 1) as u64,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 16,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        });
    }
    let mut output_steps = 0usize;
    let mut body_steps = 0usize;
    for _ in 0..40 {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        let any_out = step.seqs.iter().any(|s| s.produces_output);
        if any_out {
            output_steps += 1;
            assert_eq!(
                step.seqs.iter().filter(|s| s.produces_output).count(),
                8,
                "all 8 concurrent 16K prompts must finish in one packed 4096-tok tail step"
            );
            assert_eq!(step.input.num_tokens, 4096);
            break;
        } else {
            body_steps += 1;
            assert_eq!(step.input.num_tokens, 4096);
            for meta in &step.seqs {
                if let Some(seq) = sched.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                    seq.prompt_processed += meta.chunk_tokens;
                }
            }
        }
    }
    assert_eq!(body_steps, 31);
    assert_eq!(output_steps, 1);
}

#[test]
fn pp_prefill_tail_reserve_never_starves_high_concurrency_or_staggered_arrivals() {
    let kv = PagedKvPool::new(32768, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
    sched.policy.set_pp_stages(4);
    let mut _rxs = Vec::new();
    for i in 0..20i32 {
        let mut prompt = vec![200 + i; 16384];
        prompt[0] = 2000 + i;
        let (tx, rx) = mpsc::unbounded_channel();
        _rxs.push(rx);
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: (i + 1) as u64,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 16,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        });
    }
    let mut first_out_step = None;
    for step_idx in 1..=8usize {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        if step.seqs.iter().any(|s| s.produces_output) {
            first_out_step = Some(step_idx);
            break;
        }
        for meta in &step.seqs {
            if let Some(seq) = sched.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                seq.prompt_processed += meta.chunk_tokens;
            }
        }
    }
    assert_eq!(first_out_step, Some(4));

    let kv2 = PagedKvPool::new(32768, 16, false);
    let mut sched2 = ContinuousScheduler::new(kv2, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
    sched2.policy.set_pp_stages(4);
    let mut _rxs2 = Vec::new();
    let mut next_id = 1u64;
    let enqueue_one = |s: &mut ContinuousScheduler, rxs: &mut Vec<_>, id: u64| {
        let mut prompt = vec![300 + (id as i32); 16384];
        prompt[0] = 3000 + (id as i32);
        let (tx, rx) = mpsc::unbounded_channel();
        rxs.push(rx);
        s.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 16,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        });
    };
    for _ in 0..3 {
        enqueue_one(&mut sched2, &mut _rxs2, next_id);
        next_id += 1;
    }
    let mut released_at = None;
    for step_idx in 1..=45usize {
        if step_idx % 6 == 0 && sched2.running.len() < 8 {
            enqueue_one(&mut sched2, &mut _rxs2, next_id);
            next_id += 1;
        }
        let Some(ScheduledWork::Standard(step)) = sched2.schedule_next() else {
            break;
        };
        if step.seqs.iter().any(|s| s.produces_output) {
            released_at = Some(step_idx);
            break;
        }
        for meta in &step.seqs {
            if let Some(seq) = sched2.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                seq.prompt_processed += meta.chunk_tokens;
            }
        }
    }
    assert!(released_at.is_some_and(|s| s <= 42));
}

#[test]
fn supports_spec_request_accepts_top_k_gt_64_without_batch_split() {
    let (tx, _rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: vec![1, 2, 3],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.7,
            top_k: 128,
            top_p: 0.95,
            min_p: 0.05,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx,
    };
    assert!(ContinuousScheduler::supports_spec_request(&req));
}

#[test]
fn schedule_policy_fcfs_preserves_arrival_order_while_lpm_prioritizes_prefix_hits() {
    let tok = test_tokenizer();
    let shared_prefix: Vec<i32> = (1..=32).collect();
    let mut warm_prompt = shared_prefix.clone();
    warm_prompt.extend([50, 51, 52, 53]);
    let cold_prompt: Vec<i32> = (10..=45).collect();

    // Seed prefix cache with `shared_prefix` then test LPM vs FCFS on concurrency=1.
    for (policy, expected_first_id) in [(SchedulePolicy::Lpm, 3u64), (SchedulePolicy::Fcfs, 2u64)] {
        let kv = PagedKvPool::new(256, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 8, 1, 1024, 2048, true, 0, 0, vec![63])
            .with_schedule_policy(policy);
        let (tx0, _rx0) = mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: warm_prompt.clone(),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx: tx0,
        });
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            sched.commit_step(&step, &[7], &tok);
        }

        // Enqueue cold prompt (id=2) BEFORE warm-prefix prompt (id=3).
        let (tx2, _rx2) = mpsc::unbounded_channel();
        let (tx3, _rx3) = mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 2,
            prompt_tokens: cold_prompt.clone(),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx: tx2,
        });
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 3,
            prompt_tokens: warm_prompt.clone(),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 2,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx: tx3,
        });
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("expected scheduled step");
        };
        assert_eq!(
            step.seqs[0].seq_id, expected_first_id,
            "policy {:?} should admit seq {expected_first_id} first",
            policy
        );
    }
}

#[test]
fn admission_watermark_reserves_kv_headroom_for_active_decoders() {
    let tok = test_tokenizer();
    // 64 blocks * 16 tokens = 1024 tokens.
    // Seq 1 uses 56 blocks (896 tokens) -> 8 free blocks remain while Seq 1 decodes.
    // Candidate Seq 2 needs 6 blocks (96 tokens).
    // With conservativeness = 0.0: 8 > 6 -> admitted!
    // With conservativeness = 2.0: watermark reserves min(1 * 2.0 * 2, 64/8) = 4 blocks,
    // leaving 8 - 4 = 4 <= 6 -> held back to protect Seq 1 from KV OOM preemption!
    for (cons, expect_admitted) in [(0.0f32, true), (2.0f32, false)] {
        let kv = PagedKvPool::new(64, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 8, 4, 2048, 2048, false, 0, 0, vec![63])
            .with_schedule_conservativeness(cons);
        let (tx1, _rx1) = mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: vec![5; 896],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 32,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx: tx1,
        });
        let Some(ScheduledWork::Standard(step1)) = sched.schedule_next() else {
            panic!("expected seq 1 prefill");
        };
        sched.commit_step(&step1, &[7], &tok);
        assert_eq!(sched.running_count(), 1);
        assert!(!sched.running[0].is_prefilling());

        let (tx2, _rx2) = mpsc::unbounded_channel();
        sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id: 2,
            prompt_tokens: vec![6; 96],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 8,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx: tx2,
        });
        let _ = sched.schedule_next();
        assert_eq!(
            sched.running_count() == 2,
            expect_admitted,
            "conservativeness={cons} admission mismatch (running={}, waiting={})",
            sched.running_count(),
            sched.waiting_count()
        );
    }
}

#[test]
fn scheduler_telemetry_tracks_phase_shares_itl_and_preemptions() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(128, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 1024, 2048, false, 0, 0, vec![63]);
    let (tx, _rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: vec![5; 32],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx,
    });
    // Prefill step + 3 decode steps.
    let mut steps = 0usize;
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let is_decode = step.input.is_pure_decode;
        sched.commit_step(&step, &[7], &tok);
        sched.observe_step_timing(is_decode, if is_decode { 20_000 } else { 40_000 });
        steps += 1;
    }
    assert_eq!(steps, 4);
    let snap = sched.scheduler_telemetry();
    assert_eq!(snap.policy, "lpm");
    assert_eq!(snap.phase, "idle");
    assert_eq!(snap.prefill_time_us, 40_000);
    assert_eq!(snap.decode_time_us, 60_000);
    assert!((snap.prefill_time_share_pct - 40.0).abs() < 1e-6);
    assert!((snap.decode_time_share_pct - 60.0).abs() < 1e-6);
    assert_eq!(snap.itl_samples, 3);
    assert!(snap.itl_p50_ms >= 0.0 && snap.itl_max_ms >= snap.itl_p50_ms);
    let _ = make_req(99, vec![1; 4], 1);
}

#[test]
fn schedule_policy_priority_admits_smaller_priority_value_first() {
    let kv = PagedKvPool::new(256, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 1024, 2048, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority);
    // Enqueue low-precedence (priority=5) first, then high-precedence (priority=1).
    let (req1, _rx1) = make_priority_req(1, 5, vec![7; 8], 4);
    sched.enqueue(req1);
    let (req2, _rx2) = make_priority_req(2, 1, vec![7; 8], 4);
    sched.enqueue(req2);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected scheduled step");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(
        step.seqs[0].seq_id, 2,
        "priority=1 must be admitted before the earlier-enqueued priority=5 request"
    );
}

#[test]
fn schedule_policy_priority_keeps_first_come_first_served_within_equal_priority() {
    let kv = PagedKvPool::new(256, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 1024, 2048, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority);
    // Equal priority degrades to arrival order (enqueued_at_cycle tie-break).
    let (req1, _rx1) = make_priority_req(1, 3, vec![7; 8], 4);
    sched.enqueue(req1);
    let (req2, _rx2) = make_priority_req(2, 3, vec![7; 8], 4);
    sched.enqueue(req2);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected scheduled step");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(
        step.seqs[0].seq_id, 1,
        "equal priority must preserve arrival order (seq 1 enqueued first)"
    );
}

#[test]
fn order_prefill_indices_by_priority_sorts_by_priority_then_arrival() {
    let t0 = Instant::now();
    // Seq 30 arrived first overall (arrival_cycle 0) but carries priority=5; seq 20/40
    // (priority=1) arrived later with higher arrival cycles.
    let mut s10 = make_seq(10, 32, 0, t0 + Duration::from_secs(2));
    s10.req.priority = 5;
    s10.arrival_cycle = 2;
    let mut s20 = make_seq(20, 32, 0, t0 + Duration::from_secs(1));
    s20.req.priority = 1;
    s20.arrival_cycle = 1;
    let mut s30 = make_seq(30, 32, 0, t0);
    s30.req.priority = 5;
    s30.arrival_cycle = 0;
    let mut s40 = make_seq(40, 32, 0, t0 + Duration::from_secs(3));
    s40.req.priority = 1;
    s40.arrival_cycle = 3;
    // Seq 50 already finished prefilling and must be excluded from the ordering.
    let running = vec![s10, s20, s30, s40, make_seq(50, 32, 32, t0)];
    assert_eq!(
        order_prefill_indices_by_priority(&running),
        vec![1, 3, 2, 0],
        "smaller priority values prefill first; equal priority keeps arrival order (seq 20 before 40, seq 30 before 10)"
    );
}

#[test]
fn schedule_policy_lpm_ignores_request_priority_field() {
    let kv = PagedKvPool::new(256, 16, false);
    // Default LPM policy: the per-request `priority` field must have zero effect.
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 1024, 2048, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Lpm);
    let (req1, _rx1) = make_priority_req(1, 5, vec![7; 8], 4);
    sched.enqueue(req1);
    let (req2, _rx2) = make_priority_req(2, 1, vec![7; 8], 4);
    sched.enqueue(req2);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected scheduled step");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(
        step.seqs[0].seq_id, 1,
        "lpm must admit by FIFO despite the lower priority number on seq 2"
    );
}

#[test]
fn schedule_policy_priority_preempts_largest_priority_value_victim() {
    let tok = test_tokenizer();
    // 3 blocks * 4 tokens = 12 slots. Seq 1 (priority=7) prefills and starts decoding;
    // seq 2 (priority=0) is admitted later so it is the most recently added sequence.
    // Both decode steps each need 1 extra block, but only 1 is free -> KV pressure forces
    // a preemption. The priority victim is the largest priority value (seq 1), NOT the
    // newest sequence (seq 2), and seq 1 must keep priority=7 when requeued.
    let kv = PagedKvPool::new(3, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 64, false, 0, 0, vec![127])
        .with_schedule_policy(SchedulePolicy::Priority);
    let (tx1, _rx1) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: vec![1, 2, 3, 4],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 8,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 7,
        cancel: CancellationToken::new(),
        tx: tx1,
    });
    let Some(ScheduledWork::Standard(step1)) = sched.schedule_next() else {
        panic!("expected seq 1 prefill");
    };
    assert_eq!(step1.seqs[0].seq_id, 1);
    sched.commit_step(&step1, &[10], &tok);
    assert_eq!(sched.running_count(), 1);

    let (tx2, _rx2) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 2,
        prompt_tokens: vec![5, 6, 7, 8],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 8,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx: tx2,
    });
    let Some(ScheduledWork::Standard(step2)) = sched.schedule_next() else {
        panic!("expected seq 2 prefill");
    };
    assert_eq!(step2.seqs[0].seq_id, 2);
    sched.commit_step(&step2, &[20], &tok);

    let Some(ScheduledWork::Standard(decode)) = sched.schedule_next() else {
        panic!("expected decode step after preemption");
    };
    assert_eq!(decode.seqs.len(), 1);
    assert_eq!(
        decode.seqs[0].seq_id, 2,
        "KV-pressure preemption must sacrifice the largest priority value (seq 1), not the newest sequence"
    );
    assert_eq!(sched.waiting_count(), 1);
    assert_eq!(sched.waiting[0].req.id, 1);
    assert_eq!(
        sched.waiting[0].req.priority, 7,
        "preempted sequence must retain its original priority when requeued"
    );
}
