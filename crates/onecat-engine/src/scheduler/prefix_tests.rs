// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for LPM admission, sparse GDN checkpoints, preemption & cancellation.

use std::sync::Arc;

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::{ContinuousScheduler, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenMaskProvider,
};

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    mask: Option<Arc<dyn TokenMaskProvider>>,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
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
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: mask,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[test]
fn gdn_hybrid_prefix_cache_save_hit_evict_and_metrics() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(16, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, 4);

    let prompt1: Vec<i32> = (1..=10).collect();
    let (req1, _rx1) = make_req(1, prompt1.clone(), 1, None);
    sched.enqueue(req1);

    let ScheduledWork::Standard(step1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill step 1");
    };
    assert_eq!(step1.input.num_tokens, 8);
    assert!(step1.restore_gdn_copies.is_empty());
    assert_eq!(step1.save_gdn_copies.len(), 1);
    let (src_slot, saved_prefix_slot) = step1.save_gdn_copies[0];
    assert_eq!((src_slot, saved_prefix_slot), (0, 9));
    assert!(!step1.seqs[0].produces_output);
    sched.commit_step(&step1, &[0], &tok);

    let ScheduledWork::Standard(step2) = sched.schedule_next().unwrap() else {
        panic!("expected prefill step 2");
    };
    assert_eq!(step2.input.num_tokens, 2);
    assert!(step2.save_gdn_copies.is_empty());
    assert!(step2.seqs[0].produces_output);
    sched.commit_step(&step2, &[5], &tok);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(
        (
            sched.prefix_cache_lookups(),
            sched.prefix_cache_hits(),
            sched.prefix_cache_hit_tokens()
        ),
        (1, 0, 0)
    );

    let mut prompt2: Vec<i32> = (1..=8).collect();
    prompt2.extend_from_slice(&[20, 21, 22]);
    let (req2, _rx2) = make_req(2, prompt2, 1, None);
    sched.enqueue(req2);

    let ScheduledWork::Standard(hit_step) = sched.schedule_next().unwrap() else {
        panic!("expected prefix-hit prefill step");
    };
    assert_eq!(hit_step.input.num_tokens, 3);
    assert_eq!(hit_step.input.positions, vec![8, 9, 10]);
    assert!(hit_step.input.reset_state_slots.is_empty());
    assert_eq!(hit_step.restore_gdn_copies.len(), 1);
    assert_eq!(hit_step.restore_gdn_copies[0].0, saved_prefix_slot);
    assert_eq!(
        (
            sched.prefix_cache_lookups(),
            sched.prefix_cache_hits(),
            sched.prefix_cache_hit_tokens(),
            sched.prefix_cache_total_prompt_tokens()
        ),
        (2, 1, 8, 21)
    );
    sched.commit_step(&hit_step, &[6], &tok);

    let filler: Vec<i32> = (100..164).collect();
    let (req3, _rx3) = make_req(3, filler, 1, None);
    sched.enqueue(req3);
    while let Some(ScheduledWork::Standard(s)) = sched.schedule_next() {
        let n = s.seqs.len();
        sched.commit_step(&s, &vec![7; n], &tok);
    }
    let (req4, _rx4) = make_req(4, prompt1, 1, None);
    sched.enqueue(req4);
    let ScheduledWork::Standard(miss_step) = sched.schedule_next().unwrap() else {
        panic!("expected miss prefill step");
    };
    assert_eq!(miss_step.input.num_tokens, 8);
    assert!(miss_step.restore_gdn_copies.is_empty());
    assert_eq!(miss_step.input.reset_state_slots.len(), 1);
}

#[test]
fn sparse_checkpoint_decouples_long_prefill_and_captures_shared_split() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(64, 4, true);
    // prefill_chunk=16, block_size=4: cold 40-token prompt should NOT save at 16 or 32!
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 16, 128, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, 8);

    let p1: Vec<i32> = (1..=40).collect(); // replay boundary = 36
    let (r1, _rx1) = make_req(1, p1, 1, None);
    sched.enqueue(r1);

    // Chunk 1: [0..16) full prefill_chunk, ZERO GDN checkpoint save!
    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 1");
    };
    assert_eq!(s1.input.num_tokens, 16);
    assert!(s1.save_gdn_copies.is_empty());
    sched.commit_step(&s1, &[0], &tok);

    // Chunk 2: [16..32) full prefill_chunk, ZERO GDN checkpoint save!
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 2");
    };
    assert_eq!(s2.input.num_tokens, 16);
    assert!(s2.save_gdn_copies.is_empty());
    sched.commit_step(&s2, &[0], &tok);

    // Chunk 3: [32..36) lands cleanly on end-of-prompt replay boundary 36 -> SAVES 1 GDN slot!
    let ScheduledWork::Standard(s3) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 3");
    };
    assert_eq!(s3.input.num_tokens, 4);
    assert_eq!(s3.save_gdn_copies.len(), 1);
    sched.commit_step(&s3, &[0], &tok);

    // Chunk 4: [36..40) produces first output token.
    let ScheduledWork::Standard(s4) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 4");
    };
    assert_eq!(s4.input.num_tokens, 4);
    assert!(s4.seqs[0].produces_output);
    sched.commit_step(&s4, &[5], &tok);

    // Prompt 2 shares first 12 tokens [1..=12] + diverges with [200..208] (len=20, replay=16).
    // RadixTree detects split boundary at 12 -> saves BOTH split(12) and replay(16)!
    let mut p2: Vec<i32> = (1..=12).collect();
    p2.extend(200..208);
    let (r2, _rx2) = make_req(2, p2, 1, None);
    sched.enqueue(r2);

    let ScheduledWork::Standard(sp1) = sched.schedule_next().unwrap() else {
        panic!("expected split chunk 1");
    };
    assert_eq!(sp1.input.num_tokens, 12);
    assert_eq!(sp1.save_gdn_copies.len(), 1);
    sched.commit_step(&sp1, &[0], &tok);

    let ScheduledWork::Standard(sp2) = sched.schedule_next().unwrap() else {
        panic!("expected replay chunk 2");
    };
    assert_eq!(sp2.input.num_tokens, 4);
    assert_eq!(sp2.save_gdn_copies.len(), 1);
    sched.commit_step(&sp2, &[0], &tok);

    let ScheduledWork::Standard(sp3) = sched.schedule_next().unwrap() else {
        panic!("expected output chunk 3");
    };
    assert_eq!(sp3.input.num_tokens, 4);
    assert!(sp3.seqs[0].produces_output);
    sched.commit_step(&sp3, &[6], &tok);

    // Prompt 3 shares [1..=12] + new 3 tokens (len=15, replay=12 already cached).
    let mut p3: Vec<i32> = (1..=12).collect();
    p3.extend(300..303);
    let (r3, _rx3) = make_req(3, p3, 1, None);
    sched.enqueue(r3);
    let ScheduledWork::Standard(hit) = sched.schedule_next().unwrap() else {
        panic!("expected hit step");
    };
    assert_eq!(hit.input.num_tokens, 3);
    assert_eq!(hit.input.positions, vec![12, 13, 14]);
    assert_eq!(hit.restore_gdn_copies.len(), 1);
    assert_eq!(sched.prefix_cache_hit_tokens(), 12);
    sched.commit_step(&hit, &[7], &tok);
}

#[test]
fn lpm_admission_priority_and_anti_starvation_keep_pure_phases() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(64, 4, true);
    // max_concurrency=1, anti-starvation threshold=2 bypasses!
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 64, 128, true, 0, 0, vec![63])
        .with_lpm_max_wait_steps(2);

    // Warm RadixCache with 12-token prefix [1..=12] + tail [13].
    let (seed_req, _srx) = make_req(10, (1..=13).collect(), 1, None);
    sched.enqueue(seed_req);
    let ScheduledWork::Standard(s0) = sched.schedule_next().unwrap() else {
        panic!("expected seed prefill");
    };
    assert!(!s0.input.is_pure_decode);
    sched.commit_step(&s0, &[5], &tok);

    // Enqueue 4 waiting requests:
    //   req 1: uncached (0 matched blocks) - arrived FIRST!
    //   req 2: shares 1 block (4 tokens)
    //   req 3: shares 3 blocks (12 tokens) - LONGEST match!
    //   req 4: shares 2 blocks (8 tokens)
    let (r1, _rx1) = make_req(1, vec![90, 91, 92, 93, 94], 1, None);
    let (r2, _rx2) = make_req(2, vec![1, 2, 3, 4, 80, 81], 1, None);
    let (r3, _rx3) = make_req(3, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 70], 1, None);
    let (r4, _rx4) = make_req(4, vec![1, 2, 3, 4, 5, 6, 7, 8, 60, 61], 1, None);
    sched.enqueue(r1);
    sched.enqueue(r2);
    sched.enqueue(r3);
    sched.enqueue(r4);

    // Admission 1: req 3 (longest 3-block match) admitted first; req 1 wait_steps=1.
    let ScheduledWork::Standard(a1) = sched.schedule_next().unwrap() else {
        panic!("expected a1");
    };
    assert_eq!(a1.seqs[0].seq_id, 3);
    assert_eq!(a1.input.num_tokens, 1); // 12 cached tokens skipped!
    sched.commit_step(&a1, &[5], &tok);

    // Admission 2: req 4 (2-block match) admitted second; req 1 wait_steps=2 (>= max_wait_steps)!
    let ScheduledWork::Standard(a2) = sched.schedule_next().unwrap() else {
        panic!("expected a2");
    };
    assert_eq!(a2.seqs[0].seq_id, 4);
    sched.commit_step(&a2, &[5], &tok);

    // Admission 3: req 1 reached anti-starvation threshold (2) -> admitted AHEAD of cached req 2!
    let ScheduledWork::Standard(a3) = sched.schedule_next().unwrap() else {
        panic!("expected a3");
    };
    assert_eq!(a3.seqs[0].seq_id, 1);
    sched.commit_step(&a3, &[5], &tok);

    // Admission 4: remaining req 2 admitted last.
    let ScheduledWork::Standard(a4) = sched.schedule_next().unwrap() else {
        panic!("expected a4");
    };
    assert_eq!(a4.seqs[0].seq_id, 2);
    sched.commit_step(&a4, &[5], &tok);
}

#[test]
fn kv_oom_preemption_cancellation_and_async_fast_commit() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(3, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 16, 64, false, 0, 0, vec![63]);

    let (r1, mut rx1) = make_req(1, vec![1, 2, 3, 4], 2, None);
    let (r2, mut rx2) = make_req(2, vec![5, 6, 7, 8], 2, None);
    let cancel2 = r2.cancel.clone();
    sched.enqueue(r1);
    sched.enqueue(r2);

    // Fast async commit path + deferred flush matches sync output deterministically!
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    assert!(!p.needs_sync_detok());
    assert_eq!(p.seqs.len(), 2);
    let (pstats, deferred) = sched.commit_step_fast(&p, &[10, 11]);
    assert_eq!(pstats.prefill_tokens, 8);
    assert_eq!(deferred.len(), 2);

    // Decode step 1: aggregate extra blocks = 2 > free_blocks(1) -> preempts newest (seq 2)!
    let ScheduledWork::Standard(d1) = sched.schedule_next().unwrap() else {
        panic!("expected decode after preemption");
    };
    assert!(d1.input.is_pure_decode);
    assert_eq!(d1.seqs.len(), 1);
    assert_eq!(d1.seqs[0].seq_id, 1);
    assert_eq!(sched.waiting_count(), 1);

    // Flush step 0's deferred emissions AFTER seq 2 was preempted -> seq 2 STILL receives token 11!
    sched.flush_emissions(deferred, &tok);
    let out1_a = rx1.try_recv().unwrap();
    let out2_a = rx2.try_recv().unwrap();
    assert_eq!((out1_a.token_id, out1_a.finish_reason), (10, None));
    assert_eq!((out2_a.token_id, out2_a.finish_reason), (11, None));

    // Finish seq 1 via fast commit -> frees KV blocks immediately, then flush delivers Length!
    let (dstats, d1_deferred) = sched.commit_step_fast(&d1, &[12]);
    assert_eq!((dstats.decode_tokens, dstats.finished_seqs), (1, 1));
    assert_eq!(sched.running_count(), 0);
    sched.flush_emissions(d1_deferred, &tok);
    let out1_b = rx1.try_recv().unwrap();
    assert_eq!(
        (out1_b.token_id, out1_b.finish_reason),
        (12, Some(FinishReason::Length))
    );

    // Cancel preempted seq 2 mid-flight while waiting -> evicted cleanly with zero leaked slots!
    cancel2.cancel();
    assert!(sched.schedule_next().is_none());
    assert_eq!(sched.waiting_count(), 0);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), 3);
}

#[test]
fn constrained_request_runs_mtp_round_with_spec_masks() {
    struct AllowAllSpec;
    impl TokenMaskProvider for AllowAllSpec {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            Some(vec![1u8; vocab_size])
        }

        fn spec_verify_bitmasks(
            &self,
            _prefix: &str,
            draft_tokens: &[i32],
            vocab_size: usize,
        ) -> Option<Vec<Option<Vec<u32>>>> {
            let words = vocab_size.div_ceil(32);
            Some(vec![Some(vec![u32::MAX; words]); draft_tokens.len() + 1])
        }
    }
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(32, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 32, 128, false, 4, 4, vec![63]);
    let (req1, _rx1) = make_req(1, vec![1, 2, 3], 6, Some(Arc::new(AllowAllSpec)));
    sched.enqueue(req1);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    assert!(p.seqs[0].token_mask.is_some());
    assert!(p.needs_sync_detok());
    sched.commit_step(&p, &[4], &tok);

    // Constrained sequences MUST NOT fall back to 1-token decode when MTP is active!
    let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
        panic!("expected MtpRound for constrained sequence");
    };
    assert!(mtp.round.materialize_logits);
    assert!(!mtp.all_pure_greedy);
    assert!(mtp.has_stop_strings);
    assert_eq!(mtp.token_masks.len(), 1);
    let (_, prefix) = mtp.token_masks[0].as_ref().unwrap();
    assert_eq!(prefix, "t4");
}

#[test]
fn jump_forward_batches_forced_tokens_and_preserves_pure_phase_and_mtp() {
    struct ForcedPrefixMask;
    impl TokenMaskProvider for ForcedPrefixMask {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            Some(vec![1u8; vocab_size])
        }

        fn forced_tokens(&self, prefix: &str, _vocab_size: usize) -> Vec<i32> {
            if prefix == "t4" {
                vec![10, 11, 12]
            } else {
                Vec::new()
            }
        }

        fn spec_verify_bitmasks(
            &self,
            _prefix: &str,
            draft_tokens: &[i32],
            vocab_size: usize,
        ) -> Option<Vec<Option<Vec<u32>>>> {
            let words = vocab_size.div_ceil(32);
            Some(vec![Some(vec![u32::MAX; words]); draft_tokens.len() + 1])
        }
    }

    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(32, 4, false);
    let mut sched =
        ContinuousScheduler::new(kv, 32, 4, 32, 128, false, 2, 4, vec![63]).with_vocab_size(64);
    let (req1, mut rx1) = make_req(1, vec![1, 2, 3], 8, Some(Arc::new(ForcedPrefixMask)));
    sched.enqueue(req1);

    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p, &[4], &tok);

    // Jump-Forward emits 3 deterministic tokens in 1 batched multi-token forward pass!
    let ScheduledWork::Standard(jf) = sched.schedule_next().unwrap() else {
        panic!("expected Jump-Forward Standard step");
    };
    assert!(!jf.input.is_pure_decode);
    assert_eq!(jf.input.num_tokens, 3);
    assert_eq!(jf.input.token_ids, vec![4, 10, 11]);
    assert_eq!(jf.input.positions, vec![3, 4, 5]);
    assert_eq!(jf.input.mtp_shifted_tokens, vec![10, 11, 0]);
    assert_eq!(jf.input.mtp_produces_output, vec![true]);
    assert_eq!(jf.seqs[0].jump_forward_tokens, vec![10, 11, 12]);
    assert!(jf.needs_sync_detok());
    let forced_last_bits = jf.seqs[0]
        .token_mask
        .as_ref()
        .unwrap()
        .allowed_token_bitmask("", 64)
        .unwrap();
    assert_eq!(forced_last_bits, vec![1u32 << 12, 0]);

    let stats = sched.commit_step(&jf, &[12], &tok);
    assert_eq!(stats.prefill_tokens, 0);
    assert_eq!(stats.decode_tokens, 3);

    let mut emitted = Vec::new();
    while let Ok(out) = rx1.try_recv() {
        emitted.push((out.token_id, out.finish_reason));
    }
    assert_eq!(emitted, vec![(4, None), (10, None), (11, None), (12, None)]);

    // After Jump-Forward finishes, MTP state stays synchronized and schedules MtpRound immediately!
    let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
        panic!("expected MtpRound after Jump-Forward");
    };
    assert_eq!(mtp.round.base_kv_lens, vec![6]);
    assert_eq!(mtp.round.last_accepted_tokens, vec![12]);
}

#[test]
fn jump_forward_respects_max_tokens_and_prefill_slices_mrope_positions() {
    struct AlwaysFourForced;
    impl TokenMaskProvider for AlwaysFourForced {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            Some(vec![1u8; vocab_size])
        }

        fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
            vec![10, 11, 12, 13]
        }
    }

    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(32, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 32, 128, false, 0, 0, vec![63]);

    // Mixed prefill batch: text-only seq 1 + 3D M-RoPE multimodal seq 2.
    let (r1, _rx1) = make_req(1, vec![1, 2], 1, None);
    let (mut r2, _rx2) = make_req(2, vec![4, 5, 6], 1, None);
    r2.mrope_positions = Some(vec![[0, 0, 0], [1, 0, 1], [2, 2, 2]]);
    sched.enqueue(r1);
    sched.enqueue(r2);

    let ScheduledWork::Standard(mm_step) = sched.schedule_next().unwrap() else {
        panic!("expected mixed prefill");
    };
    assert_eq!(
        mm_step.input.mrope_positions,
        Some(vec![[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 1], [2, 2, 2],])
    );
    sched.commit_step(&mm_step, &[7, 8], &tok);

    // Jump-Forward truncates 4 forced tokens down to remaining max_tokens=2 and finishes cleanly.
    let (r3, mut rx3) = make_req(3, vec![1, 2], 3, Some(Arc::new(AlwaysFourForced)));
    sched.enqueue(r3);
    let ScheduledWork::Standard(p3) = sched.schedule_next().unwrap() else {
        panic!("expected prefill 3");
    };
    assert!(p3.input.mrope_positions.is_none());
    sched.commit_step(&p3, &[5], &tok);

    let ScheduledWork::Standard(jf3) = sched.schedule_next().unwrap() else {
        panic!("expected truncated Jump-Forward step");
    };
    assert_eq!(jf3.seqs[0].jump_forward_tokens, vec![10, 11]);
    let st3 = sched.commit_step(&jf3, &[11], &tok);
    assert_eq!((st3.decode_tokens, st3.finished_seqs), (2, 1));
    assert_eq!(sched.running_count(), 0);
    let mut got = Vec::new();
    while let Ok(out) = rx3.try_recv() {
        got.push((out.token_id, out.finish_reason));
    }
    assert_eq!(
        got,
        vec![(5, None), (10, None), (11, Some(FinishReason::Length))]
    );
}

#[test]
fn hicache_l1_to_l2_offload_l2_hit_admission_prefetch_and_radix_digest() {
    let tok = dummy_tokenizer();
    let bpb = 4096usize;
    let kv = PagedKvPool::new(6, 4, true);
    // prefill_chunk=16 so a 24-token filler streams in 2 chunks (4+2=6 blocks) and evicts all 3 L1 blocks.
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 16, 128, true, 0, 0, vec![63])
        .with_hicache(64 * bpb, bpb)
        .with_lpm_max_wait_steps(8);

    // 1. Seed Prompt A (13 tokens -> 3 full blocks [0..12) committed to L1).
    let prompt_a: Vec<i32> = (1..=13).collect();
    let (ra, _rxa) = make_req(10, prompt_a, 1, None);
    sched.enqueue(ra);
    let ScheduledWork::Standard(sa) = sched.schedule_next().unwrap() else {
        panic!("expected seed A prefill");
    };
    sched.commit_step(&sa, &[5], &tok);
    let digest_after_a = sched.radix_digest(8);
    assert_eq!(digest_after_a.len(), 3);

    // 2. Run 24-token filler (6 blocks = entire L1) -> evicts all 3 of Prompt A's blocks to L2!
    let filler: Vec<i32> = (200..224).collect();
    let (rf, _rxf) = make_req(11, filler, 1, None);
    sched.enqueue(rf);
    let mut total_evicted = 0usize;
    while let Some(ScheduledWork::Standard(sf)) = sched.schedule_next() {
        total_evicted += sf.hicache_evict_ops.len();
        assert!(sf.hicache_prefetch_ops.is_empty());
        let n = sf.seqs.len();
        sched.commit_step(&sf, &vec![6; n], &tok);
    }
    assert_eq!(total_evicted, 3);
    assert!(sched.l2_cached_blocks() >= 3);

    // Radix digest MUST expose BOTH current L1 blocks AND evicted L2 warm blocks!
    let digest_l1_l2 = sched.radix_digest(16);
    for h in &digest_after_a {
        assert!(digest_l1_l2.contains(h));
    }

    // 3. Enqueue 3 requests: cold (arrived 1st), L2-warm (arrived 2nd), L1-hot (arrived 3rd).
    let (r_cold, _rx_c) = make_req(1, vec![500, 501, 502, 503, 504], 1, None);
    let mut p_l2: Vec<i32> = (1..=12).collect();
    p_l2.push(70);
    let (r_l2, _rx_l2) = make_req(2, p_l2, 1, None);
    let mut p_l1: Vec<i32> = (200..212).collect();
    p_l1.push(80);
    let (r_l1, _rx_l1) = make_req(3, p_l1, 1, None);
    sched.enqueue(r_cold);
    sched.enqueue(r_l2);
    sched.enqueue(r_l1);

    // Admission 1: L1-hot req 3 wins over L2-warm and cold!
    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected L1-hot prefill");
    };
    assert_eq!(s1.seqs[0].seq_id, 3);
    assert_eq!(s1.input.num_tokens, 1);
    assert!(s1.hicache_prefetch_ops.is_empty());
    sched.commit_step(&s1, &[7], &tok);

    // Admission 2: L2-warm req 2 beats cold req 1 and emits 3 DMA prefetch ops!
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected L2-warm prefill");
    };
    assert_eq!(s2.seqs[0].seq_id, 2);
    assert_eq!(s2.input.num_tokens, 1);
    assert_eq!(s2.input.positions, vec![12]);
    assert_eq!(s2.hicache_prefetch_ops.len(), 3);
    sched.commit_step(&s2, &[8], &tok);

    // Admission 3: cold req 1 runs last.
    let ScheduledWork::Standard(s3) = sched.schedule_next().unwrap() else {
        panic!("expected cold prefill");
    };
    assert_eq!(s3.seqs[0].seq_id, 1);
    assert_eq!(s3.input.num_tokens, 5);
    sched.commit_step(&s3, &[9], &tok);

    let hm = sched.hicache_metrics();
    assert!(hm.l2_evict_writes >= 3);
    assert_eq!(hm.l2_prefetch_hits, 3);
    assert!(hm.l2_bytes_used >= 3 * bpb);
}

#[test]
fn hicache_hybrid_gdn_l2_evict_and_prefetch_restores_gdn_slot() {
    let tok = dummy_tokenizer();
    let bpb = 4096usize;
    let kv = PagedKvPool::new(6, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 16, 128, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, 4)
        .with_hicache(32 * bpb, bpb);

    // 1. Seed Prompt A (10 tokens -> GDN checkpoint saved at pos 8).
    let prompt_a: Vec<i32> = (1..=10).collect();
    let (r1, _rx1) = make_req(1, prompt_a, 1, None);
    sched.enqueue(r1);
    while let Some(ScheduledWork::Standard(s)) = sched.schedule_next() {
        let n = s.seqs.len();
        sched.commit_step(&s, &vec![5; n], &tok);
    }

    // 2. Evict Prompt A via 24-token filler -> GDN checkpoint slot attaches to L2 evict op!
    let filler: Vec<i32> = (300..324).collect();
    let (r2, _rx2) = make_req(2, filler, 1, None);
    sched.enqueue(r2);
    let mut saw_gdn_evict = false;
    while let Some(ScheduledWork::Standard(s)) = sched.schedule_next() {
        if s.hicache_evict_ops
            .iter()
            .any(|op| op.gdn_snapshot_slot.is_some())
        {
            saw_gdn_evict = true;
        }
        let n = s.seqs.len();
        sched.commit_step(&s, &vec![6; n], &tok);
    }
    assert!(saw_gdn_evict);

    // 3. Follow-up prompt sharing [1..=8] hits L2 KV + L2 GDN snapshot and restores both!
    let mut prompt_a2: Vec<i32> = (1..=8).collect();
    prompt_a2.extend_from_slice(&[30, 31]);
    let (r3, _rx3) = make_req(3, prompt_a2, 1, None);
    sched.enqueue(r3);
    let ScheduledWork::Standard(hit) = sched.schedule_next().unwrap() else {
        panic!("expected L2 hybrid hit step");
    };
    assert_eq!(hit.input.num_tokens, 2);
    assert_eq!(hit.input.positions, vec![8, 9]);
    assert!(hit.input.reset_state_slots.is_empty());
    assert_eq!(hit.restore_gdn_copies.len(), 1);
    assert_eq!(hit.hicache_prefetch_ops.len(), 2);
    assert!(
        hit.hicache_prefetch_ops
            .iter()
            .any(|op| op.dst_gdn_snapshot_slot.is_some())
    );
    sched.commit_step(&hit, &[7], &tok);
}

#[test]
fn tight_kv_c2_prefill_never_livelocks_scheduler() {
    let tok = dummy_tokenizer();
    // 31 blocks * 16 tok/block = 496 tokens total: C=2 x 256-token prompts (32 blocks combined)
    // cannot prefill simultaneously, so seq 2 must yield back to waiting while seq 1 decodes.
    let kv = PagedKvPool::new(31, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 32, 2, 512, 1024, true, 0, 0, vec![63]);
    let p1: Vec<i32> = (1..=256).map(|i| (i % 50) + 1).collect();
    let p2: Vec<i32> = (101..=356).map(|i| (i % 50) + 1).collect();
    let (r1, mut rx1) = make_req(1, p1, 4, None);
    let (r2, mut rx2) = make_req(2, p2, 4, None);
    sched.enqueue(r1);
    sched.enqueue(r2);

    let mut steps = 0usize;
    while !sched.waiting.is_empty() || !sched.running.is_empty() {
        steps += 1;
        assert!(steps <= 32, "scheduler livelocked under tight KV pressure");
        let work = sched
            .schedule_next()
            .expect("must make forward progress while requests are pending");
        let ScheduledWork::Standard(step) = work else {
            panic!("expected standard step");
        };
        let n = step.seqs.len();
        sched.commit_step(&step, &vec![5; n], &tok);
    }

    let mut c1 = 0usize;
    while rx1.try_recv().is_ok() {
        c1 += 1;
    }
    let mut c2 = 0usize;
    while rx2.try_recv().is_ok() {
        c2 += 1;
    }
    assert_eq!(c1, 4);
    assert_eq!(c2, 4);
}

#[test]
fn sole_running_sequence_kv_exhaustion_finishes_cleanly() {
    let tok = dummy_tokenizer();
    // 2 blocks of 4 tokens (8 KV slots total): a 4-token prompt prefills block 0, decodes 4 more
    // tokens filling block 1, then decode step 5 needs block 2 (> total_blocks=2) and MUST
    // finish cleanly with FinishReason::Length instead of stalling forever.
    let kv = PagedKvPool::new(2, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 16, 64, false, 0, 0, vec![63]);
    let (r1, mut rx1) = make_req(1, vec![1, 2, 3, 4], 10, None);
    sched.enqueue(r1);

    let mut steps = 0usize;
    let mut final_reason = None;
    while sched.has_work() {
        steps += 1;
        assert!(steps <= 16, "sole running seq stalled on KV exhaustion");
        if let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            sched.commit_step(&step, &[10], &tok);
        }
        while let Ok(out) = rx1.try_recv() {
            if out.finish_reason.is_some() {
                final_reason = out.finish_reason;
            }
        }
    }
    assert_eq!(final_reason, Some(FinishReason::Length));
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), 2);
}

#[test]
fn adapter_slot_reuse_does_not_reuse_a_previous_generations_kv() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(32, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, 4);
    for (idx, (generation, hit)) in [
        (0, false),
        (1, false),
        (1, true),
        (2, false),
        (2, true),
        (0, true),
    ]
    .into_iter()
    .enumerate()
    {
        let (mut req, _rx) = make_req(idx as u64 + 1, (1..=10).collect(), 1, None);
        if generation != 0 {
            req.lora_adapter = Some(crate::engine::LoraAdapter::for_test(0, generation));
        }
        sched.enqueue(req);
        let before = sched.prefix_cache_hit_tokens();
        while let Some(work) = sched.schedule_next() {
            let ScheduledWork::Standard(step) = work else {
                panic!("expected standard prefill");
            };
            if generation == 0 {
                assert!(step.input.lora_adapter_ids.is_empty());
            } else {
                assert_eq!(step.input.lora_adapter_ids, [0]);
            }
            sched.commit_step(&step, &[5], &tok);
        }
        assert_eq!(
            sched.prefix_cache_hit_tokens() - before,
            if hit { 8 } else { 0 },
            "request {idx}"
        );
    }
}
