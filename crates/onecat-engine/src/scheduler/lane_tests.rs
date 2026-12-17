// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for Same-GPU Mini-PD `WaitingForLane` Prefill Lane Scheduler.

use onecat_kv::PagedKvPool;
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use onecat_vision::RgbImage;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::engine::LoraAdapter;
use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenOutput, VisionImageInput,
};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const GIB: u64 = 1024 * 1024 * 1024;

fn lane_plan() -> PrefillLanePlan {
    PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true)
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
) -> (
    GenerateRequest,
    CancellationToken,
    mpsc::UnboundedReceiver<TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                max_tokens: 4,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: cancel.clone(),
            tx,
        },
        cancel,
        rx,
    )
}

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

#[test]
fn long_prompt_offloads_short_prompt_stays_on_main_path() {
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    let (short_req, _, _rx_s) = make_req(1, vec![1; 512]);
    let (long_req, _, _rx_l) = make_req(2, vec![2; 2048]);
    sched.enqueue(short_req);
    sched.enqueue(long_req);

    assert_eq!(sched.try_admit_to_lane(), 1);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(sched.waiting_count(), 1);
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected main path prefill for short prompt");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(step.seqs[0].seq_id, 1);
    assert_eq!(step.input.num_tokens, 512);
}

#[test]
fn aging_srpt_finishes_first_job_continuously_across_dynamic_full_and_restricted_tiers() {
    let kv = PagedKvPool::new(1024, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    let ids = [10u64, 20, 30];
    let mut keep = Vec::new();
    for id in ids {
        let (req, _, rx) = make_req(id, (0..4096).map(|i| i % 50).collect());
        sched.enqueue(req);
        keep.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 3);
    // Aging-SRPT finishes job 10 continuously (Full 2048 -> Restricted 1024 -> DecodeHeavy 1023 ->
    // promotes to running!) before starting job 20 (Full 2048), eliminating RR lockstep TTFT bloat.
    let expected = [
        (PrefillLaneTier::Full, 10u64, 2048i32, 2048usize, false),
        (PrefillLaneTier::Restricted, 10, 1024, 3072, false),
        (PrefillLaneTier::RestrictedDecodeHeavy, 10, 1023, 4095, true),
        (PrefillLaneTier::Full, 20, 2048, 2048, false),
    ];
    for (tier, exp_id, exp_len, exp_next, exp_done) in expected {
        let task = sched.next_lane_chunk(tier).unwrap();
        assert_eq!(task.req_id, exp_id);
        assert_eq!(task.input.step.num_tokens, exp_len);
        assert!(task.input.step.logit_token_indices.is_empty());
        assert_eq!(task.next_computed_tokens, exp_next);
        assert_eq!(
            sched.complete_lane_chunk(task.req_id, task.next_computed_tokens),
            exp_done
        );
    }
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.lane_active_jobs(), 2);
}

#[test]
fn exact_handoff_at_prompt_len_minus_one_and_mtp_shifted_tokens_alignment() {
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 3, 4, vec![63])
        .with_prefill_lane(lane_plan());
    let prompt: Vec<i32> = (0..2500).map(|i| i % 60).collect();
    let (req, _, _rx) = make_req(7, prompt.clone());
    sched.enqueue(req);
    assert_eq!(sched.try_admit_to_lane(), 1);

    let t1 = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(t1.input.step.num_tokens, 2048);
    assert_eq!(t1.input.step.mtp_shifted_tokens, prompt[1..2049]);
    assert_eq!(t1.input.step.mtp_seq_slots, vec![0]);
    assert_eq!(t1.input.step.mtp_produces_output, vec![false]);
    assert!(!sched.complete_lane_chunk(7, t1.next_computed_tokens));

    let t2 = sched.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
    assert_eq!(t2.input.step.num_tokens, 451); // 2499 - 2048
    assert_eq!(t2.next_computed_tokens, 2499);
    assert_eq!(t2.input.step.mtp_shifted_tokens, prompt[2049..2500]);
    assert!(sched.complete_lane_chunk(7, t2.next_computed_tokens));
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 1);

    // Main Path executes ONLY the final 1 token [2499..2500) with logits + MTP draft_0.
    let ScheduledWork::Standard(handoff) = sched.schedule_next().unwrap() else {
        panic!("expected final 1-token handoff prefill step");
    };
    assert_eq!(handoff.input.num_tokens, 1);
    assert_eq!(handoff.input.positions, vec![2499]);
    assert_eq!(handoff.input.token_ids, vec![prompt[2499]]);
    assert_eq!(handoff.input.seq_lens, vec![2500]);
    assert_eq!(handoff.input.mtp_produces_output, vec![true]);
    assert_eq!(sched.lane_metrics(), (0, 2, 2499, 0));
}

#[test]
fn prefix_cache_hit_preserves_restore_gdn_copies_on_chunk_zero_only() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 8)
        .with_prefill_lane(lane_plan());

    // Turn 1: 34-token prompt (bs=16 => replay boundary at 32) saves GDN snapshot at 32.
    let prefix: Vec<i32> = (0..32).map(|i| i % 50).collect();
    let mut p1 = prefix.clone();
    p1.extend_from_slice(&[40, 41]);
    let (r1, _, _rx1) = make_req(1, p1);
    sched.enqueue(r1);
    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected short prefill chunk 1");
    };
    assert_eq!(s1.input.num_tokens, 32);
    assert_eq!(s1.save_gdn_copies.len(), 1);
    let saved_slot = s1.save_gdn_copies[0].1;
    sched.commit_step(&s1, &[0], &tok);
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected short prefill chunk 2");
    };
    assert_eq!(s2.input.num_tokens, 2);
    sched.commit_step(&s2, &[63], &tok);

    // Turn 2: long prompt sharing 32-token prefix offloads to lane with restore on chunk 0 only.
    let mut long_prompt = prefix;
    long_prompt.extend((0..3000).map(|i| (i + 7) % 50));
    let (r2, _, _rx2) = make_req(2, long_prompt);
    sched.enqueue(r2);
    assert_eq!(sched.try_admit_to_lane(), 1);

    let c0 = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(c0.input.step.positions[0], 32);
    assert!(c0.input.step.reset_state_slots.is_empty());
    assert_eq!(c0.input.restore_gdn_copies.len(), 1);
    assert_eq!(c0.input.restore_gdn_copies[0].0, saved_slot);
    assert!(!sched.complete_lane_chunk(2, c0.next_computed_tokens));

    let c1 = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert!(c1.input.restore_gdn_copies.is_empty());
    assert!(c1.input.step.reset_state_slots.is_empty());
    assert!(sched.complete_lane_chunk(2, c1.next_computed_tokens));
}

#[test]
fn mid_flight_cancellation_frees_kv_blocks_and_queues_released_gdn_slots() {
    let kv = PagedKvPool::new(512, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    let free_before = sched.kv_blocks_free();
    let (req, cancel, _rx) = make_req(9, vec![5; 3000]);
    sched.enqueue(req);
    assert_eq!(sched.try_admit_to_lane(), 1);
    assert!(sched.kv_blocks_free() < free_before);

    let c0 = sched.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
    let gdn_slot = c0.input.step.state_slots[0];
    cancel.cancel();
    assert_eq!(sched.cancel_idle_lane_jobs(), 0); // still in-flight
    assert!(!sched.complete_lane_chunk(9, c0.next_computed_tokens));

    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), free_before);
    assert_eq!(sched.lane_metrics().3, 1);
    assert!(sched.take_released_gdn_slots().contains(&gdn_slot));
}

#[test]
fn vision_and_lora_prompts_bypass_prefill_lane_and_stay_on_main_path() {
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());

    let (mut vis_req, _, _rx_v) = make_req(11, vec![3; 2200]);
    let img = RgbImage::solid(64, 64, [10, 20, 30]).unwrap();
    vis_req
        .vision_images
        .push(VisionImageInput::new(img, 0xCAFE, 4, 4));
    let (mut lora_req, _, _rx_l) = make_req(12, vec![4; 2200]);
    lora_req.lora_adapter = Some(LoraAdapter::for_test(0, 1));
    sched.enqueue(vis_req);
    sched.enqueue(lora_req);

    assert_eq!(sched.try_admit_to_lane(), 0);
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.waiting_count(), 2);
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected vision/lora requests on Main Path");
    };
    assert!(!step.seqs.is_empty());
}

#[test]
fn simultaneous_multi_long_burst_stays_on_main_path_unless_short_prompt_present() {
    let kv = PagedKvPool::new(2048, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    let mut keep = Vec::new();
    for id in 1..=4u64 {
        let (req, _, rx) = make_req(id, vec![7; 4096]);
        sched.enqueue(req);
        keep.push(rx);
    }
    // 4 simultaneous long prompts with idle Main Path & 0 short prompts -> stay on 80-SM Main Path!
    assert_eq!(sched.try_admit_to_lane(), 0);
    assert_eq!(sched.lane_active_jobs(), 0);

    // Adding a single short prompt immediately re-enables Mini-PD offload so the short prompt
    // experiences zero head-of-line blocking!
    let (short_req, _, rx_s) = make_req(99, vec![1; 128]);
    sched.enqueue(short_req);
    keep.push(rx_s);
    assert!(sched.try_admit_to_lane() >= 1);
    assert!(sched.lane_active_jobs() >= 1);
}

#[test]
fn prefill_lane_balances_penultimate_chunk_to_avoid_tiny_global_bss_tail() {
    let kv = PagedKvPool::new(2048, 16, false);
    let mut plan = lane_plan();
    plan.chunk_restricted = 512;
    plan.chunk_full = 1024;
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(plan);
    // 4100 tokens -> target_lane_tokens = 4099; naive 512-token slicing would leave a 3-token tail
    // (<= 128) that could collide with Main Path decode-only global BSS kernels.
    let (req, _, _rx) = make_req(77, vec![9; 4100]);
    sched.enqueue(req);
    assert_eq!(sched.try_admit_to_lane(), 1);
    assert!(sched.has_pending_lane_work());

    let mut chunk_lens = Vec::new();
    while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Restricted) {
        chunk_lens.push(task.input.step.num_tokens as usize);
        let promoted = sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        if promoted {
            break;
        }
    }
    assert_eq!(chunk_lens.iter().sum::<usize>(), 4099);
    assert!(
        chunk_lens.iter().all(|&len| (129..=512).contains(&len)),
        "every Prefill Lane chunk must stay in [129, 512], got {chunk_lens:?}"
    );
    assert!(!sched.has_pending_lane_work());
}

#[test]
fn hybrid_lane_saves_gdn_checkpoint_at_replay_boundary_and_hits_on_repeat_and_tail_edit() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(4096, 16, true);
    let mut plan = lane_plan();
    plan.chunk_restricted = 512;
    plan.chunk_full = 2048;
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 16)
        .with_prefill_lane(plan);

    // Every exact QA boundary length >= 2048 must offload to Prefill Lane on turn 1, save a GDN
    // checkpoint at `((len - 1) / 16) * 16`, keep every lane chunk >= 129, and hit that exact
    // block-aligned `cached_tokens` on turn 2 (and on tail-only edits after the replay boundary).
    let cases: &[(usize, usize)] = &[
        (2048, 2032),
        (2049, 2048),
        (2063, 2048),
        (2064, 2048),
        (4096, 4080),
        (4097, 4096),
    ];
    let mut next_id = 100u64;
    for &(len, expected_cached) in cases {
        let seed_tok = ((next_id % 40) + 1) as i32;
        let mut prompt: Vec<i32> = (0..len)
            .map(|i| ((i + seed_tok as usize) % 50) as i32)
            .collect();
        prompt[0] = seed_tok;

        // Turn 1: cold prompt offloads to Prefill Lane and saves its replay-boundary GDN snapshot.
        let id1 = next_id;
        next_id += 1;
        let (r1, _, mut rx1) = make_req(id1, prompt.clone());
        sched.enqueue(r1);
        assert_eq!(
            sched.try_admit_to_lane(),
            1,
            "len={len} must offload to lane"
        );
        let mut saved_total = 0usize;
        let mut last_end = 0usize;
        while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Restricted) {
            assert!(
                task.input.step.num_tokens as usize >= 129,
                "len={len} lane chunk {} < 129",
                task.input.step.num_tokens
            );
            saved_total += task.input.save_gdn_copies.len();
            last_end = task.next_computed_tokens;
            if sched.complete_lane_chunk(task.req_id, task.next_computed_tokens) {
                break;
            }
        }
        assert_eq!(
            last_end, expected_cached,
            "len={len} must stop at replay boundary"
        );
        assert_eq!(
            saved_total, 1,
            "len={len} must save 1 GDN checkpoint on lane"
        );
        let ScheduledWork::Standard(handoff) = sched.schedule_next().unwrap() else {
            panic!("expected main-path tail handoff for len={len}");
        };
        assert_eq!(handoff.input.num_tokens as usize, len - expected_cached);
        sched.commit_step(&handoff, &[63], &tok);
        let out1 = rx1.try_recv().unwrap();
        assert_eq!(out1.cached_tokens, 0);

        // Turn 2: exact repeat hits `expected_cached` tokens directly on Main Path.
        let id2 = next_id;
        next_id += 1;
        let (r2, _, mut rx2) = make_req(id2, prompt.clone());
        sched.enqueue(r2);
        assert_eq!(
            sched.try_admit_to_lane(),
            0,
            "cache-hit repeat must skip lane"
        );
        let ScheduledWork::Standard(hit_step) = sched.schedule_next().unwrap() else {
            panic!("expected main-path cached replay step for len={len}");
        };
        assert_eq!(hit_step.restore_gdn_copies.len(), 1);
        assert_eq!(hit_step.input.num_tokens as usize, len - expected_cached);
        sched.commit_step(&hit_step, &[63], &tok);
        let out2 = rx2.try_recv().unwrap();
        assert_eq!(
            out2.cached_tokens, expected_cached,
            "len={len} exact repeat hit"
        );

        // Turn 3: edit only the final tail token (>= expected_cached) -> still hits `expected_cached`,
        // recomputes the edited tail cleanly without leaking turn 1/2 tail state.
        let mut tail_edited = prompt.clone();
        tail_edited[len - 1] = (tail_edited[len - 1] + 1) % 50;
        let id3 = next_id;
        next_id += 1;
        let (r3, _, mut rx3) = make_req(id3, tail_edited.clone());
        sched.enqueue(r3);
        let ScheduledWork::Standard(tail_step) = sched.schedule_next().unwrap() else {
            panic!("expected main-path tail-edit replay for len={len}");
        };
        assert_eq!(
            tail_step.input.token_ids[tail_step.input.token_ids.len() - 1],
            tail_edited[len - 1]
        );
        sched.commit_step(&tail_step, &[63], &tok);
        let out3 = rx3.try_recv().unwrap();
        assert_eq!(
            out3.cached_tokens, expected_cached,
            "len={len} tail edit hit"
        );
    }
}

#[test]
fn lane_mid_flight_cancel_recycles_in_flight_gdn_checkpoint_slot() {
    let kv = PagedKvPool::new(2048, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 4)
        .with_prefill_lane(lane_plan());
    let prompt: Vec<i32> = (0..2048).map(|i| i % 50).collect();
    let (req, cancel, _rx) = make_req(501, prompt.clone());
    sched.enqueue(req);
    assert_eq!(sched.try_admit_to_lane(), 1);

    // Full-tier chunk `[0..2032)` plans a GDN save into one of the 4 prefix slots.
    let task = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(task.next_computed_tokens, 2032);
    assert_eq!(task.input.save_gdn_copies.len(), 1);

    // Cancel while the lane chunk is in flight: completion must recycle the GDN snapshot slot
    // and NOT publish a checkpoint for the aborted request.
    cancel.cancel();
    assert!(!sched.complete_lane_chunk(501, task.next_computed_tokens));
    assert_eq!(sched.lane_active_jobs(), 0);
    let hc = sched.hybrid_cache.as_ref().unwrap();
    assert_eq!(
        hc.len(),
        0,
        "cancelled lane chunk must not commit GDN checkpoint"
    );
    assert_eq!(
        hc.free_gdn_slots(),
        4,
        "cancelled lane chunk must recycle its allocated GDN snapshot slot"
    );
}

#[test]
fn staggered_eight_long_prompts_coalesce_onto_main_path_within_one_chunk() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(4096, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 8192, true, 3, 8, vec![63])
        .with_hybrid_prefix_cache(17, 16)
        .with_prefill_lane(lane_plan());

    let make_long = |id: u64| {
        let prompt: Vec<i32> = (0..4096)
            .map(|i| ((i + (id as usize) * 7) % 50) as i32)
            .collect();
        make_req(id, prompt)
    };
    let mut keep = Vec::new();

    // Prompts 1..=3 arrive staggered 1-by-1: Mini-PD admits #1 (in-flight) and #2, #3 (idle).
    let (r1, _, rx1) = make_long(1);
    keep.push(rx1);
    sched.enqueue(r1);
    assert_eq!(sched.try_admit_to_lane(), 1);
    let c1 = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(c1.req_id, 1);
    assert_eq!(c1.input.step.num_tokens, 2048);
    let slot1 = c1.input.step.state_slots[0];

    for id in 2..=3u64 {
        let (r, _, rx) = make_long(id);
        keep.push(rx);
        sched.enqueue(r);
        assert_eq!(sched.try_admit_to_lane(), 1);
    }
    assert_eq!(sched.lane_active_jobs(), 3);
    assert_eq!(sched.running_count(), 0);

    // Prompts 4..=8 arrive: try_admit_to_lane detects the >= 4 long burst, immediately coalesces
    // idle lane jobs #2 & #3 into running (preserving needs_gdn_reset & slots), and returns 0.
    for id in 4..=8u64 {
        let (r, _, rx) = make_long(id);
        keep.push(rx);
        sched.enqueue(r);
    }
    assert_eq!(sched.try_admit_to_lane(), 0);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(sched.running_count(), 2);
    assert_eq!(sched.waiting_count(), 5);
    assert!(sched.running.iter().all(|s| {
        s.prompt_processed == 0 && s.needs_gdn_reset && s.gdn_slot >= 0 && s.mtp_slot >= 0
    }));

    // Completing #1's single in-flight chunk promotes #1 immediately onto Main Path at 2048 tokens
    // (< 4080 target_lane_tokens) with zero wasted compute.
    assert!(sched.complete_lane_chunk(1, c1.next_computed_tokens));
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 3);

    // Next Main Path steps admit #4..=#8 and continue #1 from position 2048 without resetting slot1.
    let mut saw_seq1_resume = false;
    for step_idx in 0..8 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected Main Path prefill step");
        };
        if step_idx == 0 {
            assert_eq!(sched.running_count(), 8);
            assert_eq!(sched.waiting_count(), 0);
        }
        if !step.input.is_pure_decode
            && let Some(pos_in_step) = step.seqs.iter().position(|m| m.seq_id == 1)
        {
            let tok_start = step.input.query_start_loc[pos_in_step] as usize;
            assert_eq!(step.input.positions[tok_start], 2048);
            assert!(!step.input.reset_state_slots.contains(&slot1));
            saw_seq1_resume = true;
            break;
        }
        let dummy_sampled = vec![5i32; step.seqs.len()];
        sched.commit_step(&step, &dummy_sampled, &tok);
    }
    assert!(
        saw_seq1_resume,
        "promoted job #1 must resume cleanly on Main Path at position 2048"
    );
}

#[test]
fn mixed_long_and_short_or_active_decoder_preserves_mini_pd_offload() {
    let tok = dummy_tokenizer();
    let mut keep = Vec::new();

    // Case A: waiting short prompt keeps Mini-PD offload active even with >= 4 long prompts.
    let kv_a = PagedKvPool::new(4096, 16, false);
    let mut sched_a = ContinuousScheduler::new(kv_a, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    for id in 1..=3u64 {
        let (r, _, rx) = make_req(id, vec![(id as i32) + 1; 4096]);
        keep.push(rx);
        sched_a.enqueue(r);
        assert_eq!(sched_a.try_admit_to_lane(), 1);
    }
    let c1 = sched_a.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    let (short_r, _, rx_s) = make_req(90, vec![1; 128]);
    let (long4, _, rx_l4) = make_req(4, vec![5; 4096]);
    keep.push(rx_s);
    keep.push(rx_l4);
    sched_a.enqueue(short_r);
    sched_a.enqueue(long4);
    assert_eq!(sched_a.try_admit_to_lane(), 1);
    assert_eq!(sched_a.lane_active_jobs(), 4);
    assert_eq!(sched_a.running_count(), 0);
    assert!(!sched_a.complete_lane_chunk(c1.req_id, c1.next_computed_tokens));
    assert_eq!(sched_a.lane_active_jobs(), 4);

    // Case B: active decode sequence in running keeps Mini-PD offload active for >= 4 long prompts.
    let kv_b = PagedKvPool::new(4096, 16, false);
    let mut sched_b = ContinuousScheduler::new(kv_b, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan());
    let (dec_r, _, rx_d) = make_req(100, vec![2; 64]);
    keep.push(rx_d);
    sched_b.enqueue(dec_r);
    let ScheduledWork::Standard(prefill_d) = sched_b.schedule_next().unwrap() else {
        panic!("expected short prefill");
    };
    sched_b.commit_step(&prefill_d, &[5], &tok);
    assert_eq!(sched_b.running_count(), 1);
    assert!(!sched_b.running[0].is_prefilling());

    for id in 101..=104u64 {
        let (r, _, rx) = make_req(id, vec![(id % 40) as i32; 4096]);
        keep.push(rx);
        sched_b.enqueue(r);
    }
    assert!(sched_b.try_admit_to_lane() >= 1);
    assert!(sched_b.lane_active_jobs() >= 1);
    let task = sched_b
        .next_lane_chunk(PrefillLaneTier::Restricted)
        .unwrap();
    assert!(!sched_b.complete_lane_chunk(task.req_id, task.next_computed_tokens));
}

#[test]
fn shared_prefix_split_near_replay_boundary_skips_tiny_tail_lane_chunk() {
    let kv = PagedKvPool::new(2048, 16, true);
    let mut plan = lane_plan();
    plan.chunk_full = 2048;
    plan.chunk_restricted = 512;
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 8)
        .with_prefill_lane(plan);

    // Case 1 (Full tier): Prompt A (len=2064 => target_lane_tokens=2048) shares 2000 tokens with
    // Prompt B (len=2016 < min_prompt_tokens). The split at 2000 leaves a 48-token (< 129) tail
    // before 2048, so next_lane_chunk MUST skip 2000 and run [0..2048) cleanly in 1 chunk.
    let prompt_a: Vec<i32> = (0..2064).map(|i| i % 50).collect();
    let mut prompt_b = prompt_a[..2000].to_vec();
    prompt_b.extend(std::iter::repeat_n(55i32, 16));
    let (ra, _, _rxa) = make_req(1, prompt_a);
    let (rb, _, _rxb) = make_req(2, prompt_b);
    sched.enqueue(ra);
    assert_eq!(sched.try_admit_to_lane(), 1);
    sched.enqueue(rb);
    let _ = sched.schedule_next().unwrap(); // admits B and injects split target 2000 into A
    assert!(
        sched.lane.jobs[0].checkpoint_targets.contains(&2000),
        "expected shared split boundary 2000 in lane checkpoint_targets"
    );
    let full_chunk = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(full_chunk.input.step.num_tokens, 2048);
    assert_eq!(full_chunk.next_computed_tokens, 2048);
    assert!(sched.complete_lane_chunk(1, full_chunk.next_computed_tokens));

    // Case 2 (Restricted tier, chunk=512): same 2000-token split near 2048 keeps every chunk >= 129.
    let kv2 = PagedKvPool::new(2048, 16, true);
    let mut plan2 = lane_plan();
    plan2.chunk_full = 2048;
    plan2.chunk_restricted = 512;
    let mut sched2 = ContinuousScheduler::new(kv2, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 8)
        .with_prefill_lane(plan2);
    let prompt_c: Vec<i32> = (0..2064).map(|i| (i + 13) % 50).collect();
    let mut prompt_d = prompt_c[..2000].to_vec();
    prompt_d.extend(std::iter::repeat_n(56i32, 16));
    let (rc, _, _rxc) = make_req(3, prompt_c);
    let (rd, _, _rxd) = make_req(4, prompt_d);
    sched2.enqueue(rc);
    assert_eq!(sched2.try_admit_to_lane(), 1);
    sched2.enqueue(rd);
    let _ = sched2.schedule_next().unwrap();
    assert!(sched2.lane.jobs[0].checkpoint_targets.contains(&2000));

    let mut chunk_lens = Vec::new();
    while let Some(task) = sched2.next_lane_chunk(PrefillLaneTier::Restricted) {
        chunk_lens.push(task.input.step.num_tokens as usize);
        if sched2.complete_lane_chunk(task.req_id, task.next_computed_tokens) {
            break;
        }
    }
    assert_eq!(chunk_lens.iter().sum::<usize>(), 2048);
    assert!(
        chunk_lens.iter().all(|&len| (129..=512).contains(&len)),
        "every restricted lane chunk must stay in [129, 512], got {chunk_lens:?}"
    );
}

#[test]
fn rsi0065_tight_kv_two_long_prompts_with_lane_serialize_cleanly_and_allow_short_prompt() {
    let tok = dummy_tokenizer();
    // Mirrors RSI-0065 (5667 blocks, 2 x 4096-block prompts) scaled 1:100 -> 56 blocks * 16 = 896
    // tokens, two 640-token (40-block) prompts + one 32-token (2-block) short prompt.
    let kv = PagedKvPool::new(56, 16, true);
    let mut plan = lane_plan();
    plan.min_prompt_tokens = 256;
    plan.chunk_full = 256;
    plan.chunk_restricted = 256;
    let mut sched = ContinuousScheduler::new(kv, 16, 16, 128, 1024, true, 0, 0, vec![63])
        .with_prefill_lane(plan);

    let p1: Vec<i32> = (0..640).map(|i| (i % 40) + 1).collect();
    let p2: Vec<i32> = (0..640).map(|i| ((i + 17) % 40) + 1).collect();
    let p_short: Vec<i32> = (0..32).map(|i| (i % 20) + 2).collect();
    let (mut r1, _, mut rx1) = make_req(1, p1);
    let (mut r2, _, mut rx2) = make_req(2, p2);
    let (mut rs, _, mut rxs) = make_req(3, p_short);
    r1.sampling.max_tokens = 4;
    r2.sampling.max_tokens = 4;
    rs.sampling.max_tokens = 2;

    sched.enqueue(r1);
    sched.enqueue(r2);
    sched.enqueue(rs);

    // Req 1 offloads to Prefill Lane (40 blocks pre-allocated, 16 free). Req 2 needs 40 > 16 so it
    // must wait cleanly instead of admitting into `running` and failing with 0-token Length.
    // Meanwhile short Req 3 (2 < 16) still admits on Main Path concurrently!
    assert_eq!(sched.try_admit_to_lane(), 1);
    assert_eq!(sched.lane_active_jobs(), 1);

    let mut steps = 0usize;
    while sched.has_work() || sched.has_active_lane_jobs() {
        steps += 1;
        assert!(steps <= 128, "scheduler stalled under RSI-0065 tight KV");
        let _ = sched.try_admit_to_lane();
        if let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
            sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        }
        if let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            let n = step.seqs.len();
            sched.commit_step(&step, &vec![5; n], &tok);
        }
    }

    let drain = |rx: &mut tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>| {
        let mut outs = Vec::new();
        while let Ok(o) = rx.try_recv() {
            outs.push(o);
        }
        outs
    };
    let o1 = drain(&mut rx1);
    let o2 = drain(&mut rx2);
    let os = drain(&mut rxs);
    assert_eq!(o1.len(), 4, "req 1 must deliver all 4 tokens");
    assert_eq!(
        o2.len(),
        4,
        "req 2 must deliver all 4 tokens (never 0-token empty)"
    );
    assert_eq!(os.len(), 2, "short req 3 must deliver all 2 tokens");
    assert!(o1.iter().all(|o| o.token_id >= 0));
    assert!(o2.iter().all(|o| o.token_id >= 0));
    assert_eq!(sched.kv_blocks_free(), 56);
}

#[test]
fn lane_admission_prioritizes_warm_cached_followup_by_uncached_tokens() {
    let kv = PagedKvPool::new(512, 16, true);
    let mut plan = lane_plan();
    plan.min_prompt_tokens = 128;
    plan.max_concurrent_jobs = 1;
    let mut sched =
        ContinuousScheduler::new(kv, 8, 8, 256, 4096, true, 0, 0, vec![2]).with_prefill_lane(plan);
    let tok = dummy_tokenizer();

    // Seed RadixCache with a 512-token shared prefix via req 1.
    let shared_prefix: Vec<i32> = (100..612).collect();
    let (mut seed_req, _c0, _rx0) = make_req(1, shared_prefix.clone());
    seed_req.sampling.max_tokens = 1;
    sched.enqueue(seed_req);
    while sched.has_work() || sched.has_active_lane_jobs() {
        let _ = sched.try_admit_to_lane();
        if let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
            sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        }
        if let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            let n = step.seqs.len();
            sched.commit_step(&step, &vec![2; n], &tok);
        }
    }

    // Queue cold req 2 (400 uncached tokens) BEFORE warm req 3 (672 total, 512 cached = 160 uncached).
    let (cold_req, _c_cold, _rx_cold) = make_req(2, (5000..5400).collect());
    let mut warm_prompt = shared_prefix;
    warm_prompt.extend(7000..7160);
    let (warm_req, _c_warm, _rx_warm) = make_req(3, warm_prompt);
    sched.enqueue(cold_req);
    sched.enqueue(warm_req);

    // Aging-SRPT scores by uncached tokens (160 < 400), so warm follow-up req 3 admits first!
    assert_eq!(sched.try_admit_to_lane(), 1);
    let task = sched
        .next_lane_chunk(PrefillLaneTier::Restricted)
        .expect("lane chunk");
    assert_eq!(
        task.req_id, 3,
        "warm cached follow-up (160 uncached) must outrank cold 400-tok prompt"
    );
}
