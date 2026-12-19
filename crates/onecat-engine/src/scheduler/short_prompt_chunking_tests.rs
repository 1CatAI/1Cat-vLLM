// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for the prefill chunk cap of short prompts (`short_prompt_chunking`).

use std::collections::BTreeMap;

use onecat_kv::PagedKvPool;
use onecat_plan::{SchedulerPolicyConfig, ShortPromptChunking};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const BLOCK_SIZE: usize = 4;
const PREFILL_CHUNK: usize = 16;
const SHORT_CHUNK: usize = 5;
const THRESHOLD: usize = 20;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(id: u64, prompt: Vec<i32>) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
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
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn capped(enabled: bool) -> Option<ShortPromptChunking> {
    enabled
        .then(|| ShortPromptChunking::from_flags(Some(SHORT_CHUNK), Some(THRESHOLD)).unwrap())
        .flatten()
}

fn scheduler(short: Option<ShortPromptChunking>) -> ContinuousScheduler {
    let kv = PagedKvPool::new(256, BLOCK_SIZE, false);
    ContinuousScheduler::new(kv, 8, 4, PREFILL_CHUNK, 256, false, 0, 0, vec![63])
        .with_scheduler_policy_config(&policy(short))
}

fn policy(short: Option<ShortPromptChunking>) -> SchedulerPolicyConfig {
    SchedulerPolicyConfig {
        short_prompt_chunking: short,
        ..SchedulerPolicyConfig::default()
    }
}

/// Runs every prefill step to the end and returns the chunk lengths of each sequence, in order.
fn run_prefill(sched: &mut ContinuousScheduler, tok: &Tokenizer) -> BTreeMap<u64, Vec<usize>> {
    let mut chunks: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let step_tokens: usize = step.seqs.iter().map(|s| s.chunk_tokens).sum();
        assert!(step_tokens <= PREFILL_CHUNK, "step budget exceeded");
        for seq in &step.seqs {
            chunks.entry(seq.seq_id).or_default().push(seq.chunk_tokens);
        }
        let sampled = vec![5; step.seqs.len()];
        sched.commit_step(&step, &sampled, tok);
    }
    chunks
}

fn prompt(len: usize) -> Vec<i32> {
    (0..len).map(|i| (i % 50) as i32 + 1).collect()
}

fn chunks_of_one_prompt(short: Option<ShortPromptChunking>, len: usize) -> Vec<usize> {
    let tok = dummy_tokenizer();
    let mut sched = scheduler(short);
    let (req, _rx) = make_req(1, prompt(len));
    sched.enqueue(req);
    run_prefill(&mut sched, &tok).remove(&1).unwrap()
}

#[test]
fn short_prompt_runs_in_small_chunks_and_long_prompt_in_full_chunks() {
    // 18 tokens <= 20: chunks of at most 5. 40 tokens > 20: chunks of 16.
    assert_eq!(chunks_of_one_prompt(capped(true), 18), vec![5, 5, 5, 3]);
    assert_eq!(chunks_of_one_prompt(capped(true), 40), vec![16, 16, 8]);
}

#[test]
fn mixed_short_and_long_prompts_each_keep_their_own_limit() {
    let tok = dummy_tokenizer();
    let mut sched = scheduler(capped(true));
    let (short_req, _short_rx) = make_req(1, prompt(18));
    let (long_req, _long_rx) = make_req(2, prompt(40));
    sched.enqueue(short_req);
    sched.enqueue(long_req);
    let chunks = run_prefill(&mut sched, &tok);

    // The short prompt takes 5 of each 16-token step; the long prompt fills the rest, so its
    // chunks go far above the short limit, and none exceeds the full chunk.
    assert_eq!(chunks[&1], vec![5, 5, 5, 3]);
    assert_eq!(chunks[&2], vec![11, 11, 11, 7]);
    assert!(chunks[&1].iter().all(|&c| c <= SHORT_CHUNK));
    assert!(chunks[&2].iter().all(|&c| c <= PREFILL_CHUNK));
}

#[test]
fn prompt_of_exactly_the_threshold_is_short_and_one_more_is_long() {
    assert_eq!(
        chunks_of_one_prompt(capped(true), THRESHOLD),
        vec![5, 5, 5, 5]
    );
    assert_eq!(
        chunks_of_one_prompt(capped(true), THRESHOLD + 1),
        vec![16, 5]
    );
}

#[test]
fn without_the_setting_every_prompt_uses_the_full_chunk() {
    assert_eq!(chunks_of_one_prompt(capped(false), 18), vec![16, 2]);
    assert_eq!(chunks_of_one_prompt(capped(false), 40), vec![16, 16, 8]);
}

/// A prefix-cache hit does not shorten the prompt: the rule counts every prompt token. Checkpoint
/// targets (shared split and replay boundary) still end a chunk, short prompt or long.
#[test]
fn prefix_cache_hit_keeps_a_long_prompt_long_and_checkpoint_targets_hold() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(256, BLOCK_SIZE, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, PREFILL_CHUNK, 256, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, 8)
        .with_scheduler_policy_config(&policy(capped(true)));

    // Cold long prompt (40 > 20): stops at the replay boundary 36 and saves there.
    let p1: Vec<i32> = (1..=40).collect();
    let (r1, _rx1) = make_req(1, p1.clone());
    sched.enqueue(r1);
    assert_eq!(run_prefill(&mut sched, &tok)[&1], vec![16, 16, 4, 4]);

    // Short prompt (20 <= 20) sharing the first 12 tokens: chunks of at most 5 stop on the split
    // (12) and the replay boundary (16), and both save a checkpoint.
    let mut p2: Vec<i32> = (1..=12).collect();
    p2.extend(200..208);
    let (r2, _rx2) = make_req(2, p2);
    sched.enqueue(r2);
    let mut saved_at: Vec<usize> = Vec::new();
    let mut short_chunks = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        short_chunks.push(step.input.num_tokens as usize);
        saved_at.extend(step.pending_gdn_saves.iter().map(|save| save.1));
        sched.commit_step(&step, &[5], &tok);
    }
    assert!(
        short_chunks.iter().all(|&c| c <= SHORT_CHUNK),
        "{short_chunks:?}"
    );
    assert_eq!(saved_at, vec![12, 16]);

    // Long prompt (48 > 20) with 36 cached tokens: only 12 are uncached, fewer than the threshold,
    // yet it stays long. Its replay boundary 44 ends the first chunk at 8, not at the short limit 5.
    let mut p3 = p1[..36].to_vec();
    p3.extend(300..312);
    let (r3, _rx3) = make_req(3, p3);
    sched.enqueue(r3);
    let mut long_chunks = Vec::new();
    let mut first_position = None;
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        first_position.get_or_insert(step.input.positions[0]);
        long_chunks.push(step.input.num_tokens as usize);
        sched.commit_step(&step, &[5], &tok);
    }
    assert_eq!(first_position, Some(36));
    assert_eq!(long_chunks, vec![8, 4]);
}

fn pipeline_scheduler(short: Option<ShortPromptChunking>, stages: usize) -> ContinuousScheduler {
    scheduler(short).with_pp_stages(stages)
}

fn chunks_of_prompts(
    sched: &mut ContinuousScheduler,
    lengths: &[usize],
) -> BTreeMap<u64, Vec<usize>> {
    let tok = dummy_tokenizer();
    let mut receivers = Vec::new();
    for (id, &len) in (1..).zip(lengths) {
        let (req, rx) = make_req(id, prompt(len));
        receivers.push(rx);
        sched.enqueue(req);
    }
    run_prefill(sched, &tok)
}

#[test]
fn with_four_pipeline_stages_short_prompts_stay_capped_and_long_ones_stay_uncapped() {
    let mut sched = pipeline_scheduler(capped(true), 4);
    let chunks = chunks_of_prompts(&mut sched, &[18, 40]);
    assert_eq!(chunks[&1], vec![5, 5, 5, 3]);
    // The long prompt keeps what the step budget and tail hold leave, every piece above the cap.
    assert_eq!(chunks[&2], vec![11, 11, 10, 8]);
    assert!(chunks[&1].iter().all(|&c| c <= SHORT_CHUNK));
    assert!(chunks[&2].iter().all(|&c| c > SHORT_CHUNK));
}

/// Two prompts at the threshold are both "long" for the tail hold (#1914: more uncached tokens
/// than the step budget), so with four stages each parks a tail of 8 tokens while its body runs
/// and takes the tail last. The cap must still hold on the body and on the released tail.
#[test]
fn the_cap_holds_while_the_pipeline_tail_hold_parks_and_releases_tails() {
    let lengths = [THRESHOLD, THRESHOLD];
    let mut uncapped_one_stage = pipeline_scheduler(capped(false), 1);
    let mut uncapped_four_stages = pipeline_scheduler(capped(false), 4);
    // Without the cap the hold is visible: the second prompt starts with a short 4-token piece.
    assert_eq!(
        chunks_of_prompts(&mut uncapped_one_stage, &lengths)[&2],
        vec![12, 8]
    );
    assert_eq!(
        chunks_of_prompts(&mut uncapped_four_stages, &lengths)[&2],
        vec![4, 8, 8]
    );

    let mut one_stage = pipeline_scheduler(capped(true), 1);
    let mut four_stages = pipeline_scheduler(capped(true), 4);
    let flat = chunks_of_prompts(&mut one_stage, &lengths);
    let held = chunks_of_prompts(&mut four_stages, &lengths);
    assert_eq!(flat[&1], vec![5, 5, 5, 5]);
    // The hold reshapes the steps (body 5 + 5 + 2, then the 8-token tail in 5 + 3) ...
    assert_eq!(held[&1], vec![5, 5, 2, 5, 3]);
    assert_eq!(held[&2], vec![5, 5, 2, 5, 3]);
    // ... and no chunk exceeds the cap or loses tokens.
    for chunks in held.values() {
        assert!(chunks.iter().all(|&c| c <= SHORT_CHUNK), "{chunks:?}");
        assert_eq!(chunks.iter().sum::<usize>(), THRESHOLD);
    }
}
