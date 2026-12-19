// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Scheduler-level tests for suffix-drafted speculative rounds.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use onecat_kv::PagedKvPool;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledMtpRound, ScheduledWork};

const EOS: i32 = 127;
const K: usize = 7;

fn tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..128u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn request(
    id: u64,
    prompt: Vec<i32>,
    temperature: f32,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature,
            max_tokens: 64,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

/// The prompt quotes a 31-token "file" (tokens 40..=70) the model is about to copy.
fn copy_prompt() -> Vec<i32> {
    let mut p = vec![1, 2, 3];
    p.extend(40..=70);
    p.extend([5, 6]);
    p
}

fn scheduler(enabled: bool) -> (ContinuousScheduler, Arc<AtomicBool>) {
    let flag = Arc::new(AtomicBool::new(enabled));
    let kv = PagedKvPool::new(64, 16, true);
    let sched = ContinuousScheduler::new(kv, 64, 4, 256, 512, true, K, 4, vec![EOS])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false)
        .with_suffix_drafts(Arc::clone(&flag), true);
    (sched, flag)
}

fn next_round(sched: &mut ContinuousScheduler) -> ScheduledMtpRound {
    match sched.schedule_next() {
        Some(ScheduledWork::MtpRound(round)) => round,
        _ => panic!("expected a speculative round"),
    }
}

/// Prefills, samples token 40 (start of the quoted file) and commits one fully accepted model
/// round emitting 41..=48, so the output now repeats 9 file tokens.
fn copy_nine_tokens(sched: &mut ContinuousScheduler, tok: &Tokenizer) {
    let Some(ScheduledWork::Standard(prefill)) = sched.schedule_next() else {
        panic!("expected prefill");
    };
    sched.commit_step(&prefill, &[40], tok);
    let round = next_round(sched);
    assert!(
        !round.suffix_round,
        "one copied token is not a strong match"
    );
    assert!(round.round.external_drafts.is_empty());
    let verify: Vec<i32> = (41..=48).collect();
    let drafts = verify[..K].to_vec();
    let _ = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), tok);
}

#[test]
fn copying_a_quoted_span_schedules_a_full_width_suffix_round() {
    let tok = tokenizer();
    let (mut sched, _flag) = scheduler(true);
    let (req, _rx) = request(1, copy_prompt(), 0.0);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);

    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    assert_eq!(round.round.mtp_steps as usize, K);
    assert!(!round.round.materialize_logits);
    assert_eq!(round.round.external_drafts, (49..=55).collect::<Vec<i32>>());

    // Workers verified the suffix drafts: counted as suffix acceptance.
    let verify: Vec<i32> = (49..=56).collect();
    let drafts = round.round.external_drafts.clone();
    let (stats, _) = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), &tok);
    assert_eq!(stats.suffix_rounds, 1);
    assert_eq!(stats.suffix_draft_proposed, K);
    assert_eq!(stats.suffix_draft_accepted, K);
    assert_eq!(
        stats.mtp_draft_accepted, K,
        "suffix rounds still count in the totals"
    );
}

#[test]
fn drafts_the_workers_did_not_use_are_not_counted_as_suffix_rounds() {
    let tok = tokenizer();
    let (mut sched, _flag) = scheduler(true);
    let (req, _rx) = request(1, copy_prompt(), 0.0);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);

    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    // A runner that ignored the host drafts returns its own; acceptance is still exact.
    let own = vec![0; K];
    let verify: Vec<i32> = (49..=56).collect();
    let (stats, _) = sched.commit_mtp_round(&round, &own, &verify, Some(1), &tok);
    assert_eq!(stats.suffix_rounds, 0);
    assert_eq!(stats.mtp_rounds, 1);
    assert_eq!(stats.mtp_draft_accepted, 0);
}

/// Stage 2 (wide verification): with the wide tier captured, a suffix round verifies
/// 1 + SPEC_VERIFY_K_CEIL tokens once the copy runs verbatim (the previous suffix round
/// accepted every draft), and drops back to the drafter depth after any rejection.
#[test]
fn a_captured_wide_tier_goes_wide_only_while_the_copy_runs_verbatim() {
    let tok = tokenizer();
    let flag = Arc::new(AtomicBool::new(true));
    let kv = PagedKvPool::new(64, 16, true);
    let wide = vec![15, 7, 3, 1];
    let mut sched = ContinuousScheduler::new(kv, 64, 4, 256, 512, true, K, 4, vec![EOS])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false)
        .with_suffix_drafts(Arc::clone(&flag), true)
        .with_captured_spec_ks(vec![
            (1, wide.clone()),
            (2, wide.clone()),
            (4, wide.clone()),
        ]);
    let (req, _rx) = request(1, copy_prompt(), 0.0);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);

    // No verbatim streak yet: the first suffix round stays at the drafter depth.
    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    assert_eq!(round.round.mtp_steps as usize, K);
    assert_eq!(round.round.external_drafts, (49..=55).collect::<Vec<i32>>());
    let verify: Vec<i32> = (49..=56).collect();
    let drafts = round.round.external_drafts.clone();
    let _ = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), &tok);

    // Every draft accepted: the next round goes wide. The quoted file ends at 70, then the
    // prompt continues with 5, so the 15-token draft is 57..=70 followed by 5.
    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    assert_eq!(round.round.mtp_steps as usize, 15);
    assert!(!round.round.materialize_logits);
    let mut want: Vec<i32> = (57..=70).collect();
    want.push(5);
    assert_eq!(round.round.external_drafts, want);

    // The model diverges after 3 drafts: the next suffix round is back at the drafter depth.
    let drafts = round.round.external_drafts.clone();
    let mut verify: Vec<i32> = drafts[..3].to_vec();
    verify.extend(std::iter::repeat_n(99, 16 - 3));
    let (stats, _) = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), &tok);
    assert_eq!(stats.suffix_draft_proposed, 15);
    assert_eq!(stats.suffix_draft_accepted, 3);
    if let Some(ScheduledWork::MtpRound(next)) = sched.schedule_next() {
        assert!(next.round.mtp_steps as usize <= K);
    }
}

/// Stage 2 (wide verification): when the GDN slot window cannot hold a wide round, the
/// suffix round falls back to the widest captured width that fits instead of the drafter.
#[test]
fn a_wide_tier_that_does_not_fit_the_gdn_window_falls_back_to_the_drafter_width() {
    let tok = tokenizer();
    let flag = Arc::new(AtomicBool::new(true));
    let kv = PagedKvPool::new(64, 16, true);
    let wide = vec![15, 7, 3, 1];
    // 12 GDN slots: 1 held by the running sequence leaves 11 (< 16 for k=15, >= 8 for k=7).
    let mut sched = ContinuousScheduler::new(kv, 12, 4, 256, 512, true, K, 4, vec![EOS])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false)
        .with_suffix_drafts(Arc::clone(&flag), true)
        .with_captured_spec_ks(vec![(1, wide.clone()), (4, wide)]);
    let (req, _rx) = request(1, copy_prompt(), 0.0);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);

    // A fully accepted drafter-width suffix round makes the copy verbatim (wide-eligible).
    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    assert_eq!(round.round.mtp_steps as usize, K);
    let verify: Vec<i32> = (49..=56).collect();
    let drafts = round.round.external_drafts.clone();
    let _ = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), &tok);

    // Wide-eligible, but 16 candidate slots do not fit the 11 free ones: K stays at 7.
    let round = next_round(&mut sched);
    assert!(round.suffix_round);
    assert_eq!(round.round.mtp_steps as usize, K);
    assert_eq!(round.round.external_drafts, (57..=63).collect::<Vec<i32>>());
}

#[test]
fn the_switch_takes_effect_on_the_next_round() {
    let tok = tokenizer();
    let (mut sched, flag) = scheduler(false);
    let (req, _rx) = request(1, copy_prompt(), 0.0);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);
    let round = next_round(&mut sched);
    assert!(!round.suffix_round && round.round.external_drafts.is_empty());
    // Turning the switch on at runtime takes effect on the next round.
    flag.store(true, Ordering::Relaxed);
    let verify: Vec<i32> = (49..=56).collect();
    let drafts = verify[..K].to_vec();
    let _ = sched.commit_mtp_round(&round, &drafts, &verify, Some(1), &tok);
    assert!(next_round(&mut sched).suffix_round);
}

/// The second round of a request that copies its prompt, under the given sampling parameters.
fn round_while_copying(set: impl Fn(&mut SamplingParams)) -> ScheduledMtpRound {
    let tok = tokenizer();
    let (mut sched, _flag) = scheduler(true);
    let (mut req, _rx) = request(2, copy_prompt(), 1.0);
    set(&mut req.sampling);
    sched.enqueue(req);
    copy_nine_tokens(&mut sched, &tok);
    next_round(&mut sched)
}

#[test]
fn sampled_requests_take_suffix_drafts_while_their_best_tokens_are_enough() {
    let round = round_while_copying(|s| s.top_k = 20);
    assert!(round.suffix_round);
    assert_eq!(round.round.external_drafts, (49..=55).collect::<Vec<i32>>());
    assert!(round.round.materialize_logits && round.round.sampled_topk_only);

    type Change = fn(&mut SamplingParams);
    let needs_full_logits: [Change; 4] = [
        |s| s.top_k = -1,
        |s| s.top_k = 64,
        |s| (s.top_k, s.repetition_penalty) = (20, 1.1),
        |s| (s.top_k, s.logprobs) = (20, true),
    ];
    for change in needs_full_logits {
        let round = round_while_copying(change);
        assert!(!round.suffix_round && round.round.external_drafts.is_empty());
    }
}
