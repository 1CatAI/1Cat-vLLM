// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0036: N-gram lookup drafter prompt history seeding
// and cross-request slot isolation across prefix cache hits.

use onecat_kv::PagedKvPool;
use onecat_models::blocks::NgramLookupDrafter;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, NGRAM_PREFIX_SEED_WINDOW, ScheduledWork};
use crate::engine::build_ngram_seed_step;
use crate::engine::sampler::derive_seq_seed;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const EOS_TOK: i32 = 255;

fn ngram_test_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..256u32).map(|i| format!("\"t{i}\":{i}")).collect();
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
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[derive(Debug, PartialEq, Eq)]
struct RunOutcome {
    cached_tokens: usize,
    output_tokens: Vec<i32>,
    rounds: usize,
    total_accepted: usize,
    round_drafts: Vec<Vec<i32>>,
    seed_chunks_emitted: usize,
    max_seed_len: usize,
}

/// Runs one greedy request end-to-end through `ContinuousScheduler` + `build_ngram_seed_step` +
/// real `NgramLookupDrafter` against a deterministic target continuation `target_out`.
fn run_ngram_request(
    sched: &mut ContinuousScheduler,
    drafter: &mut NgramLookupDrafter,
    req_id: u64,
    prompt: Vec<i32>,
    target_out: &[i32],
    tok: &Tokenizer,
) -> RunOutcome {
    let (req, mut rx) = make_req(req_id, prompt, target_out.len());
    sched.enqueue(req);

    let mut produced = 0usize;
    let mut rounds = 0usize;
    let mut total_accepted = 0usize;
    let mut round_drafts = Vec::new();
    let mut seed_chunks_emitted = 0usize;
    let mut max_seed_len = 0usize;

    while let Some(work) = sched.schedule_next() {
        match work {
            ScheduledWork::Standard(step) => {
                let sampled = if step.seqs[0].produces_output {
                    let t = target_out[produced];
                    produced += 1;
                    vec![t]
                } else {
                    vec![0]
                };
                if !step.input.is_pure_decode {
                    if !step.ngram_prefix_seeds.is_empty() {
                        seed_chunks_emitted += 1;
                        for (_, toks) in &step.ngram_prefix_seeds {
                            max_seed_len = max_seed_len.max(toks.len());
                        }
                        let seed_step = build_ngram_seed_step(&step.ngram_prefix_seeds);
                        drafter.observe_prefill(&seed_step, &[]);
                    }
                    drafter.observe_prefill(&step.input, &sampled);
                }
                sched.commit_step(&step, &sampled, tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                let k = mtp.round.mtp_steps as usize;
                let drafts = drafter.draft_batch(&mtp.round);
                round_drafts.push(drafts.clone());
                let mut verify = Vec::with_capacity(k + 1);
                for off in 0..=k {
                    let idx = (produced + off).min(target_out.len() - 1);
                    verify.push(target_out[idx]);
                }
                let mut accepted = 0usize;
                while accepted < k && drafts[accepted] == verify[accepted] {
                    accepted += 1;
                }
                produced = (produced + accepted + 1).min(target_out.len());
                let (stats, maybe_sync) = sched.commit_mtp_round(&mtp, &drafts, &verify, None, tok);
                rounds += stats.mtp_rounds;
                total_accepted += stats.mtp_accepted_tokens;
                if let Some(sync) = maybe_sync {
                    drafter.observe_sync(&sync);
                }
            }
        }
    }

    let mut output_tokens = Vec::new();
    let mut cached_tokens = 0usize;
    while let Ok(out) = rx.try_recv() {
        cached_tokens = out.cached_tokens;
        if out.token_id >= 0 {
            output_tokens.push(out.token_id);
        }
    }

    RunOutcome {
        cached_tokens,
        output_tokens,
        rounds,
        total_accepted,
        round_drafts,
        seed_chunks_emitted,
        max_seed_len,
    }
}

/// Builds a realistic prompt with structured code/tool blocks embedded early (`[256..1024)`),
/// followed by unique filler, so N-gram lookup can ONLY match the 96-token continuation if
/// the cached prefix `[0..2048)` was restored into the drafter.
fn build_structured_prompt(len: usize) -> (Vec<i32>, Vec<i32>) {
    let mut prompt: Vec<i32> = (0..len).map(|i| ((i * 7 + 3) % 120 + 1) as i32).collect();
    // Embed a distinctive 96-token code/tool pattern inside `[300..396)` (well before 2048).
    let pattern: Vec<i32> = (0..96).map(|i| 130 + ((i * 5 + 1) % 110)).collect();
    prompt[300..396].copy_from_slice(&pattern);
    // Anchor the final 3 tokens of the prompt before `pattern[0]` so suffix n-grams trigger
    // immediately from early in the prompt, while the final 1 token alone carries no match.
    prompt[297] = 241;
    prompt[298] = 242;
    prompt[299] = 243;
    prompt[len - 3] = 241;
    prompt[len - 2] = 242;
    prompt[len - 1] = 243;
    (prompt, pattern)
}

#[test]
fn rsi0036_warm_2048_of_2049_hit_matches_cold_ngram_drafts_and_rounds() {
    let tok = ngram_test_tokenizer();
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 16384, true, 4, 8, vec![EOS_TOK])
        .with_ngram_prefix_seed(true);
    let mut drafter = NgramLookupDrafter::new(4, 8, 32);

    let (prompt, target_out) = build_structured_prompt(2049);

    // Cold run on slot 0: no prefix cache hit, no seed needed.
    let cold = run_ngram_request(
        &mut sched,
        &mut drafter,
        1,
        prompt.clone(),
        &target_out,
        &tok,
    );
    assert_eq!(cold.cached_tokens, 0);
    assert_eq!(cold.seed_chunks_emitted, 0);
    assert_eq!(cold.output_tokens, target_out);
    assert!(
        cold.rounds <= 22,
        "cold run should achieve high prompt-lookup acceptance, got {} rounds",
        cold.rounds
    );

    // Repeat 10 times across all 8 FIFO MTP slots (including wrap-around back to slot 0!):
    // EVERY warm 2048/2049 hit must match cold output, round count, and exact per-round drafts.
    for wave in 2..=11u64 {
        let warm = run_ngram_request(
            &mut sched,
            &mut drafter,
            wave,
            prompt.clone(),
            &target_out,
            &tok,
        );
        assert_eq!(warm.cached_tokens, 2048, "wave {wave} cached_tokens");
        assert_eq!(warm.seed_chunks_emitted, 1, "wave {wave} seed emission");
        assert_eq!(warm.max_seed_len, 2048, "wave {wave} seeded full prefix");
        assert_eq!(warm.output_tokens, cold.output_tokens, "wave {wave} tokens");
        assert_eq!(
            warm.rounds, cold.rounds,
            "wave {wave} rounds must match cold"
        );
        assert_eq!(warm.total_accepted, cold.total_accepted);
        assert_eq!(warm.round_drafts, cold.round_drafts, "wave {wave} drafts");
    }
}

#[test]
fn rsi0036_remaining_tail_lengths_1_2_8_16_and_multichunk_warm_hit_match_cold() {
    let tok = ngram_test_tokenizer();

    // Verify 1, 2, 8, 16 uncached tail tokens (2049, 2050, 2056, 2064 with 2048 cached, and
    // 2048 with 2032 cached) all produce bit-identical drafts & rounds vs cold runs.
    for &(len, expected_cached) in &[
        (2048usize, 2032usize),
        (2049, 2048),
        (2050, 2048),
        (2056, 2048),
        (2064, 2048),
    ] {
        let (prompt, target_out) = build_structured_prompt(len);
        let kv = PagedKvPool::new(512, 16, true);
        let mut sched = ContinuousScheduler::new(kv, 16, 4, 4096, 16384, true, 4, 4, vec![EOS_TOK])
            .with_ngram_prefix_seed(true);
        let mut drafter = NgramLookupDrafter::new(4, 4, 16);

        let cold = run_ngram_request(
            &mut sched,
            &mut drafter,
            1,
            prompt.clone(),
            &target_out,
            &tok,
        );
        let warm = run_ngram_request(&mut sched, &mut drafter, 2, prompt, &target_out, &tok);
        assert_eq!(warm.cached_tokens, expected_cached, "len={len}");
        assert_eq!(warm.seed_chunks_emitted, 1, "len={len}");
        assert_eq!(warm.rounds, cold.rounds, "len={len} rounds");
        assert_eq!(warm.round_drafts, cold.round_drafts, "len={len} drafts");
    }

    // Multi-chunk warm hit: 2048 cached + 2952 uncached across 3 chunks (`prefill_chunk=1024`).
    // Seed must be emitted ONCE on chunk 1 only, yet still match a cold run identically.
    let (long_p, target_out) = build_structured_prompt(5000);
    let seed_prefix = long_p[..2049].to_vec();
    let kv_cold = PagedKvPool::new(1024, 16, true);
    let mut sched_cold =
        ContinuousScheduler::new(kv_cold, 16, 4, 1024, 16384, true, 4, 4, vec![EOS_TOK])
            .with_ngram_prefix_seed(true);
    let mut drafter_cold = NgramLookupDrafter::new(4, 4, 16);
    let cold = run_ngram_request(
        &mut sched_cold,
        &mut drafter_cold,
        1,
        long_p.clone(),
        &target_out,
        &tok,
    );

    let kv_warm = PagedKvPool::new(1024, 16, true);
    let mut sched_warm =
        ContinuousScheduler::new(kv_warm, 16, 4, 1024, 16384, true, 4, 4, vec![EOS_TOK])
            .with_ngram_prefix_seed(true);
    let mut drafter_warm = NgramLookupDrafter::new(4, 4, 16);
    // Prime RadixCache with first 2048 tokens via a shorter 2049-token request.
    let _ = run_ngram_request(
        &mut sched_warm,
        &mut drafter_warm,
        1,
        seed_prefix,
        &[10, 11],
        &tok,
    );
    let warm = run_ngram_request(
        &mut sched_warm,
        &mut drafter_warm,
        2,
        long_p,
        &target_out,
        &tok,
    );
    assert_eq!(warm.cached_tokens, 2048);
    assert_eq!(warm.seed_chunks_emitted, 1);
    assert_eq!(warm.max_seed_len, 2048);
    assert_eq!(warm.rounds, cold.rounds);
    assert_eq!(warm.round_drafts, cold.round_drafts);
}

#[test]
fn rsi0036_slot_reuse_isolates_alternating_sessions_and_same_prefix_different_suffix() {
    let tok = ngram_test_tokenizer();
    let kv = PagedKvPool::new(512, 16, true);
    // `mtp_max_batch = 1` forces EVERY request to reuse slot 0 immediately.
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 4096, 16384, true, 4, 1, vec![EOS_TOK])
        .with_ngram_prefix_seed(true);
    let mut drafter = NgramLookupDrafter::new(4, 1, 8);

    // Shared 2048-token prefix with NO occurrence of sentinel `[245, 246]`.
    let shared_prefix: Vec<i32> = (0..2048).map(|i| (i % 100) + 1).collect();

    // Session A: `shared_prefix + [245, 246]` generates unique secret output `[247, 248, 249, 250]`.
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend_from_slice(&[245, 246]);
    let out_a = vec![247, 248, 249, 250, 251, 252];
    let _ = run_ngram_request(&mut sched, &mut drafter, 1, prompt_a, &out_a, &tok);

    // Session A2 (immediately reusing slot 0 with NO intervening cold request!): hits `shared_prefix`
    // (2048 cached) + ends with `[245, 246]` and samples `247` first. If slot 0 had NOT been reset
    // before seeding, `[245, 246, 247]` would match Session A's old output `[248, 249, 250, 251]`.
    let mut prompt_a2 = shared_prefix.clone();
    prompt_a2.extend_from_slice(&[245, 246]);
    let out_a2 = vec![247, 11, 12, 13, 14, 15];
    let res_a2 = run_ngram_request(&mut sched, &mut drafter, 2, prompt_a2, &out_a2, &tok);
    assert_eq!(res_a2.cached_tokens, 2048);
    assert_eq!(res_a2.seed_chunks_emitted, 1);
    assert_eq!(
        res_a2.round_drafts[0],
        vec![247, 247, 247, 247],
        "stale Session A output leaked into reused slot 0"
    );

    // Session B: independent cold prompt ending with `[188, 189]` -> `[191, 192, 193, 194]`.
    let mut prompt_b: Vec<i32> = (0..62).map(|i| (i % 35) + 150).collect();
    prompt_b.extend_from_slice(&[188, 189]);
    let out_b = vec![191, 192, 193, 194, 195];
    let _ = run_ngram_request(&mut sched, &mut drafter, 3, prompt_b, &out_b, &tok);

    // Session C: hits `shared_prefix` (2048 cached) + different suffix `[188, 189]` -> samples `191`.
    // Must reset slot 0 (wiping Session B's history) so `[188, 189, 191]` NEVER drafts `192..195`.
    let mut prompt_c = shared_prefix;
    prompt_c.extend_from_slice(&[188, 189]);
    let out_c = vec![191, 21, 22, 23, 24, 25];
    let res_c = run_ngram_request(&mut sched, &mut drafter, 4, prompt_c, &out_c, &tok);
    assert_eq!(res_c.cached_tokens, 2048);
    assert_eq!(res_c.seed_chunks_emitted, 1);
    assert_eq!(
        res_c.round_drafts[0],
        vec![191, 191, 191, 191],
        "stale Session B history leaked into reused slot 0"
    );
}

#[test]
fn rsi0036_long_prompt_over_16k_window_clamps_seed_and_matches_cold() {
    let tok = ngram_test_tokenizer();
    let len = 20_000usize;
    let mut prompt: Vec<i32> = (0..len).map(|i| ((i * 11 + 5) % 120 + 1) as i32).collect();
    // Place the matching pattern inside the last 16,384 tokens (at offset 6000 > 20000 - 16384).
    let pattern: Vec<i32> = (0..32).map(|i| 140 + (i % 90)).collect();
    prompt[6000..6032].copy_from_slice(&pattern);
    prompt[5997..6000].copy_from_slice(&[241, 242, 243]);
    prompt[len - 3..len].copy_from_slice(&[241, 242, 243]);

    let kv = PagedKvPool::new(2048, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 4096, 32768, true, 4, 4, vec![EOS_TOK])
        .with_ngram_prefix_seed(true);
    let mut drafter = NgramLookupDrafter::new(4, 4, 16);

    let cold = run_ngram_request(&mut sched, &mut drafter, 1, prompt.clone(), &pattern, &tok);
    let warm = run_ngram_request(&mut sched, &mut drafter, 2, prompt, &pattern, &tok);
    assert_eq!(warm.cached_tokens, 19_984);
    assert_eq!(warm.seed_chunks_emitted, 1);
    assert_eq!(warm.max_seed_len, NGRAM_PREFIX_SEED_WINDOW);
    assert_eq!(warm.rounds, cold.rounds);
    assert_eq!(warm.round_drafts, cold.round_drafts);
}

#[test]
fn rsi0036_non_ngram_drafters_emit_zero_prefix_seeds() {
    let tok = ngram_test_tokenizer();
    let kv = PagedKvPool::new(512, 16, true);
    // Default `uses_ngram_prefix_seed == false` (DFlash2 / MTP / DSpark path).
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 4096, 16384, true, 4, 4, vec![EOS_TOK]);
    let (prompt, _) = build_structured_prompt(2049);

    let (r1, _rx1) = make_req(1, prompt.clone(), 1);
    sched.enqueue(r1);
    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected cold prefill");
    };
    assert!(s1.ngram_prefix_seeds.is_empty());
    sched.commit_step(&s1, &[10], &tok);

    let (r2, _rx2) = make_req(2, prompt, 1);
    sched.enqueue(r2);
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected warm prefill");
    };
    assert_eq!(s2.input.num_tokens, 1);
    assert!(
        s2.ngram_prefix_seeds.is_empty(),
        "non-ngram drafters must not allocate ngram_prefix_seeds"
    );
}

#[test]
fn rsi0036_prefill_lane_promotion_seeds_ngram_history_on_main_handoff() {
    use onecat_plan::{PrefillLanePlan, PrefillLaneTier};

    let tok = ngram_test_tokenizer();
    let (prompt, target_out) = build_structured_prompt(2049);
    let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * 1024 * 1024 * 1024, 4, true, 8, true);

    // Cold baseline on Main Path.
    let kv_cold = PagedKvPool::new(512, 16, true);
    let mut sched_cold =
        ContinuousScheduler::new(kv_cold, 16, 4, 4096, 16384, true, 4, 4, vec![EOS_TOK])
            .with_ngram_prefix_seed(true);
    let mut drafter_cold = NgramLookupDrafter::new(4, 4, 16);
    let cold = run_ngram_request(
        &mut sched_cold,
        &mut drafter_cold,
        1,
        prompt.clone(),
        &target_out,
        &tok,
    );

    // Prefill Lane executes [0..2048) without calling Main Path drafter; on promotion to Main
    // Path for the final 1 token, `needs_ngram_prefix_seed` must seed `[0..2048)` cleanly.
    let kv_lane = PagedKvPool::new(512, 16, true);
    let mut sched_lane =
        ContinuousScheduler::new(kv_lane, 16, 4, 4096, 16384, true, 4, 4, vec![EOS_TOK])
            .with_prefill_lane(plan)
            .with_ngram_prefix_seed(true);
    let mut drafter_lane = NgramLookupDrafter::new(4, 4, 16);
    let (req, mut rx) = make_req(2, prompt, target_out.len());
    sched_lane.enqueue(req);
    assert_eq!(sched_lane.try_admit_to_lane(), 1);
    let task = sched_lane.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(task.next_computed_tokens, 2048);
    assert!(sched_lane.complete_lane_chunk(task.req_id, task.next_computed_tokens));

    // Finish handoff step + speculative rounds on Main Path.
    let mut produced = 0usize;
    let mut rounds = 0usize;
    let mut round_drafts = Vec::new();
    let mut seed_chunks = 0usize;
    while let Some(work) = sched_lane.schedule_next() {
        match work {
            ScheduledWork::Standard(step) => {
                let sampled = if step.seqs[0].produces_output {
                    let t = target_out[produced];
                    produced += 1;
                    vec![t]
                } else {
                    vec![0]
                };
                if !step.input.is_pure_decode {
                    if !step.ngram_prefix_seeds.is_empty() {
                        seed_chunks += 1;
                        let seed_step = build_ngram_seed_step(&step.ngram_prefix_seeds);
                        drafter_lane.observe_prefill(&seed_step, &[]);
                    }
                    drafter_lane.observe_prefill(&step.input, &sampled);
                }
                sched_lane.commit_step(&step, &sampled, &tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                let k = mtp.round.mtp_steps as usize;
                let drafts = drafter_lane.draft_batch(&mtp.round);
                round_drafts.push(drafts.clone());
                let verify: Vec<i32> = (0..=k)
                    .map(|off| target_out[(produced + off).min(target_out.len() - 1)])
                    .collect();
                let mut acc = 0usize;
                while acc < k && drafts[acc] == verify[acc] {
                    acc += 1;
                }
                produced = (produced + acc + 1).min(target_out.len());
                let (st, sync) = sched_lane.commit_mtp_round(&mtp, &drafts, &verify, None, &tok);
                rounds += st.mtp_rounds;
                if let Some(s) = sync {
                    drafter_lane.observe_sync(&s);
                }
            }
        }
    }
    let mut lane_out = Vec::new();
    while let Ok(o) = rx.try_recv() {
        if o.token_id >= 0 {
            lane_out.push(o.token_id);
        }
    }
    assert_eq!(seed_chunks, 1);
    assert_eq!(lane_out, cold.output_tokens);
    assert_eq!(rounds, cold.rounds);
    assert_eq!(round_drafts, cold.round_drafts);
}

fn make_sibling_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    seed: u64,
    prefix_leader_id: Option<u64>,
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
                temperature: 1.4,
                seed,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[derive(Debug, PartialEq, Eq)]
struct MultiCandidateOutcome {
    cached_tokens: Vec<usize>,
    outputs: Vec<Vec<i32>>,
    round1_drafts: Vec<Vec<i32>>,
    round1_seeds: Vec<u64>,
    seeded_slots: usize,
    seed_lens: Vec<usize>,
}

/// Runs one `n`-candidate sibling wave (`prefix_leader_id` on choices `1..n`) through
/// `ContinuousScheduler` + `build_ngram_seed_step` + `NgramLookupDrafter` with a draft-coupled
/// rejection verifier mirroring `spec_rejection_sample_topk` (stale leaked drafts flip token 1).
#[allow(clippy::too_many_arguments)]
fn run_n_wave(
    sched: &mut ContinuousScheduler,
    drafter: &mut NgramLookupDrafter,
    base_id: u64,
    prompt: &[i32],
    n: usize,
    base_seed: u64,
    max_tokens: usize,
    tok: &Tokenizer,
) -> MultiCandidateOutcome {
    let mut rxs = Vec::with_capacity(n);
    for c in 0..n {
        let id = base_id + c as u64;
        let choice_seed = base_seed + c as u64;
        let leader = (c > 0).then_some(base_id);
        let (req, rx) = make_sibling_req(id, prompt.to_vec(), max_tokens, choice_seed, leader);
        sched.enqueue(req);
        rxs.push(rx);
    }

    let mut produced = vec![0usize; n];
    let mut round1_drafts = vec![Vec::new(); n];
    let mut round1_seeds = vec![0u64; n];
    let mut seeded_slots = 0usize;
    let mut seed_lens = Vec::new();

    while let Some(work) = sched.schedule_next() {
        match work {
            ScheduledWork::Standard(step) => {
                let mut sampled = Vec::with_capacity(step.seqs.len());
                for meta in &step.seqs {
                    let c = (meta.seq_id - base_id) as usize;
                    if meta.produces_output {
                        let step_idx = produced[c];
                        let choice_seed = base_seed + c as u64;
                        assert_eq!(meta.seed, derive_seq_seed(choice_seed, step_idx as u64));
                        // Choices 0/2 share t0=210 and choices 1/3 share t0=211 (mirroring
                        // RSI-0043's shared first token across choices) so stale slot history
                        // immediately matches `[tail, t0]` if any slot fails to reset.
                        let t = if step_idx == 0 {
                            210 + (c % 2) as i32
                        } else {
                            240 + c as i32
                        };
                        produced[c] += 1;
                        sampled.push(t);
                    } else {
                        sampled.push(0);
                    }
                }
                if !step.input.is_pure_decode {
                    if !step.ngram_prefix_seeds.is_empty() {
                        seeded_slots += step.ngram_prefix_seeds.len();
                        for (_, toks) in &step.ngram_prefix_seeds {
                            seed_lens.push(toks.len());
                        }
                        let seed_step = build_ngram_seed_step(&step.ngram_prefix_seeds);
                        drafter.observe_prefill(&seed_step, &[]);
                    }
                    drafter.observe_prefill(&step.input, &sampled);
                }
                sched.commit_step(&step, &sampled, tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                let k = mtp.round.mtp_steps as usize;
                let k1 = k + 1;
                let b = mtp.seq_ids.len();
                let drafts = drafter.draft_batch(&mtp.round);
                let mut verify = vec![0i32; b * k1];
                let counts = vec![1i32; b];
                for row in 0..b {
                    let c = (mtp.seq_ids[row] - base_id) as usize;
                    let step_idx = produced[c];
                    let choice_seed = base_seed + c as u64;
                    assert_eq!(
                        mtp.seeds[row],
                        derive_seq_seed(choice_seed, step_idx as u64)
                    );
                    let row_drafts = &drafts[row * k..(row + 1) * k];
                    let t0 = 210 + (c % 2) as i32;
                    if step_idx == 1 {
                        round1_drafts[c] = row_drafts.to_vec();
                        round1_seeds[c] = mtp.seeds[row];
                    }
                    // Draft-coupled rejection check: clean fallback draft `t0` yields A (`220+c`),
                    // while any leaked prior-wave/sibling draft flips output to B (`230+c`).
                    let tok_out = if step_idx == 1 {
                        if row_drafts[0] == t0 {
                            220 + c as i32
                        } else {
                            230 + c as i32
                        }
                    } else {
                        225 + c as i32
                    };
                    verify[row * k1] = tok_out;
                    produced[c] += 1;
                }
                let (_, maybe_sync) = sched.commit_mtp_round_with_counts(
                    &mtp,
                    &drafts,
                    &verify,
                    Some(&counts),
                    None,
                    None,
                    tok,
                );
                if let Some(sync) = maybe_sync {
                    drafter.observe_sync(&sync);
                }
            }
        }
    }

    let mut cached_tokens = Vec::with_capacity(n);
    let mut outputs = Vec::with_capacity(n);
    for mut rx in rxs {
        let mut cached = 0usize;
        let mut toks = Vec::new();
        while let Ok(out) = rx.try_recv() {
            cached = out.cached_tokens;
            if out.token_id >= 0 {
                toks.push(out.token_id);
            }
        }
        cached_tokens.push(cached);
        outputs.push(toks);
    }

    MultiCandidateOutcome {
        cached_tokens,
        outputs,
        round1_drafts,
        round1_seeds,
        seeded_slots,
        seed_lens,
    }
}

#[test]
fn rsi0043_multi_candidate_forks_reset_and_seed_ngram_slots_across_waves() {
    let tok = ngram_test_tokenizer();
    // 2063 tokens with block_size=16 => 2048 cached prefix + 15 uncached tail (same split geometry
    // as RSI-0043's 16335 / 16320 / 15). Prompt stays in `1..=120`, disjoint from outputs `210..`.
    let prompt: Vec<i32> = (0i32..2063).map(|i| (i * 13 + 7) % 120 + 1).collect();

    // Case 1: n=4 with max_concurrency=4 (all 4 sibling slots recycled across repeated waves).
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 4096, 16384, true, 4, 4, vec![EOS_TOK])
        .with_ngram_prefix_seed(true);
    let mut drafter = NgramLookupDrafter::new(4, 4, 16);

    let cold = run_n_wave(&mut sched, &mut drafter, 1, &prompt, 4, 200, 4, &tok);
    assert_eq!(cold.cached_tokens, vec![0, 2048, 2048, 2048]);
    assert_eq!(cold.seeded_slots, 3);
    assert_eq!(cold.seed_lens, vec![2048, 2048, 2048]);
    for c in 0..4usize {
        let ci = c as i32;
        let t0 = 210 + (c % 2) as i32;
        assert_eq!(cold.round1_drafts[c], vec![t0; 4]);
        assert_eq!(cold.outputs[c], vec![t0, 220 + ci, 225 + ci, 240 + ci]);
    }

    // Warm waves 1..=4 wrap around all 4 FIFO MTP slots: every choice must reset & seed cleanly.
    for wave in 1..=4u64 {
        let warm = run_n_wave(
            &mut sched,
            &mut drafter,
            1 + wave * 10,
            &prompt,
            4,
            200,
            4,
            &tok,
        );
        assert_eq!(warm.cached_tokens, vec![2048; 4], "wave {wave} cache hits");
        assert_eq!(warm.seeded_slots, 4, "wave {wave} must seed all 4 slots");
        assert_eq!(warm.seed_lens, vec![2048; 4], "wave {wave} seed lengths");
        assert_eq!(warm.round1_drafts, cold.round1_drafts, "wave {wave} drafts");
        assert_eq!(warm.round1_seeds, cold.round1_seeds, "wave {wave} seeds");
        assert_eq!(warm.outputs, cold.outputs, "wave {wave} outputs");
    }

    // Intervening unrelated 4-token zero-hit request must not alter the next warm n=4 wave.
    let filler = vec![190, 191, 192, 193];
    let _ = run_ngram_request(&mut sched, &mut drafter, 90, filler, &[195, 196], &tok);
    let after = run_n_wave(&mut sched, &mut drafter, 100, &prompt, 4, 200, 4, &tok);
    assert_eq!(after.cached_tokens, vec![2048; 4]);
    assert_eq!(after.seeded_slots, 4);
    assert_eq!(after.round1_drafts, cold.round1_drafts);
    assert_eq!(after.outputs, cold.outputs);

    // Case 2: n=4 exceeding max_concurrency=2 forces mid-request slot recycling from choices 0..1
    // into choices 2..3 (sharing t0=210/211): every fork must reset & seed cleanly to match Case 1.
    let kv_c2 = PagedKvPool::new(512, 16, true);
    let mut sched_c2 =
        ContinuousScheduler::new(kv_c2, 32, 2, 4096, 16384, true, 4, 2, vec![EOS_TOK])
            .with_ngram_prefix_seed(true);
    let mut drafter_c2 = NgramLookupDrafter::new(4, 2, 8);

    let cold_c2 = run_n_wave(&mut sched_c2, &mut drafter_c2, 1, &prompt, 4, 200, 4, &tok);
    assert_eq!(cold_c2.cached_tokens, vec![0, 2048, 2048, 2048]);
    assert_eq!(cold_c2.seeded_slots, 3);
    assert_eq!(cold_c2.round1_drafts, cold.round1_drafts);
    assert_eq!(cold_c2.outputs, cold.outputs);

    let warm_c2 = run_n_wave(&mut sched_c2, &mut drafter_c2, 20, &prompt, 4, 200, 4, &tok);
    assert_eq!(warm_c2.cached_tokens, vec![2048; 4]);
    assert_eq!(warm_c2.seeded_slots, 4);
    assert_eq!(warm_c2.round1_drafts, cold.round1_drafts);
    assert_eq!(warm_c2.outputs, cold.outputs);
}
