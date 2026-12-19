// SPDX-License-Identifier: Apache-2.0 — 1Cat-vLLM 2.0.0: unit tests for the Single-Node TP async overlap coordinator loop & Sleep/Wake.

use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::thread;

use onecat_plan::ModelFamily;
use onecat_weights::LoadTimings;
use tokio::sync::mpsc as tokio_mpsc;

use super::super::types::{ControlCmd, RankInitReport, SleepState};
use super::*;
use crate::engine::EngineStats;
use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};

fn dummy_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn test_sched_cfg() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 4,
        max_concurrency: 4,
        prefill_chunk: 32,
        max_context: 128,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 2,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

pub(in crate::engine) fn mock_wake_report(rank: usize) -> RankInitReport {
    RankInitReport {
        accel: None,
        rank,
        timings: LoadTimings::default(),
        graph_s: 0.01,
        captured_buckets: vec![1, 2, 4],
        lazy_buckets: vec![1, 2, 4, 8, 16, 32, 64],
        mtp_steps: 2,
        mtp_max_batch: 4,
        mtp_captured_buckets: vec![1, 2, 4],
        mtp_lazy_buckets: vec![1, 2, 4, 8],
        captured_spec_ks: vec![(1, vec![2]), (2, vec![2]), (4, vec![2]), (8, vec![2])],
        usable_kv_blocks: 64,
        usable_gdn_slots: 32,
        num_gdn_prefix_slots: 0,
        gdn_prefix_slot_start: 33,
        graph_max_kv_len: 128,
        kv_host_bytes_per_block: 0,
        gdn_host_bytes_per_slot: 0,
        supports_embeddings: true,
        accepts_external_drafts: false,
        has_vision_tower: false,
    }
}

fn push_test_req(
    shared: &SharedState,
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    {
        let mut q = shared.incoming.lock();
        q.push(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens,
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
            cancel: CancellationToken::new(),
            tx,
        });
        shared.has_incoming.store(true, Ordering::Release);
    }
    shared.wake.notify_one();
    rx
}

fn collect_tokens(
    rx: &mut tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    expected: usize,
) -> Vec<(i32, Option<FinishReason>)> {
    let mut received = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while received.len() < expected && Instant::now() < deadline {
        if let Ok(tok_out) = rx.try_recv() {
            received.push((tok_out.token_id, tok_out.finish_reason));
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    received
}

#[test]
fn async_overlap_coordinator_tp2_standard_and_mtp_deterministic_output() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = test_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);

    // Spawn 2 mock TP rank workers validating strict FIFO command/result alignment.
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        workers.push(thread::spawn(move || {
            let mut step_num = 0i32;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Adapter(_)
                    | WorkerCmd::CreatePrefillLane { .. }
                    | WorkerCmd::SetMainRestrictedPartition(_)
                    | WorkerCmd::DrainPrimary => unreachable!(),
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Sleep => {
                        if done_tx
                            .send(Ok(WorkerResult::Slept {
                                freed_vram_bytes: 0,
                                remaining_vram_bytes: 0,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::Wake => {
                        step_num = 0;
                        if done_tx
                            .send(Ok(WorkerResult::Woken(Box::new(mock_wake_report(rank)))))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::Step(step) => {
                        step_num += 1;
                        let n = step.input.num_seqs as usize;
                        let out = if rank == 0 {
                            vec![10 + step_num; n]
                        } else {
                            Vec::new()
                        };
                        if done_tx
                            .send(Ok(WorkerResult::Tokens {
                                tokens: out,
                                logprobs: None,
                                lookahead_launched: false,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::ContinueLookahead { .. } => {
                        if done_tx
                            .send(Ok(WorkerResult::Tokens {
                                tokens: Vec::new(),
                                logprobs: None,
                                lookahead_launched: false,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::MtpRound(dispatch) => {
                        let b = dispatch.round.num_seqs as usize;
                        assert_eq!(dispatch.round.mtp_steps, 2);
                        let (drafts, verify) = if rank == 0 {
                            // Exact match on both draft slots -> 3 accepted tokens [20, 21, 22]
                            (
                                (0..b).flat_map(|_| [20, 21]).collect(),
                                (0..b).flat_map(|_| [20, 21, 22]).collect(),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        if done_tx
                            .send(Ok(WorkerResult::MtpRound {
                                drafts,
                                verify,
                                accepted_counts: None,
                                logprobs: None,
                                gpu_timing: None,
                                sync_launched_in_round: false,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::MtpSync { .. } => {
                        if done_tx.send(Ok(WorkerResult::Synced)).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::EmbedChunk { .. } => {
                        if done_tx.send(Ok(WorkerResult::EmbedHidden(None))).is_err() {
                            break;
                        }
                    }
                }
            }
        }));
    }

    let coord_shared = Arc::clone(&shared);
    let coord_tok = Arc::clone(&tok);
    let coord_txs = worker_txs.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            coord_tok,
            coord_txs,
            worker_done_rxs,
            vec![1, 2, 4],
            vec![1, 2, 4],
            2,
            128,
            None,
        );
    });

    // Submit request expecting 6 tokens total: 1 prefill (11) + MtpRound #1 (20,21,22) + pipelined MtpSync #1 + MtpRound #2 (20,21 -> Length), exercising full TP2 overlap!
    let mut rx = push_test_req(&shared, 1, vec![1, 2, 3, 4, 5], 6);
    let received = collect_tokens(&mut rx, 6);
    assert_eq!(
        received,
        vec![
            (11, None),
            (20, None),
            (21, None),
            (22, None),
            (20, None),
            (21, Some(FinishReason::Length)),
        ]
    );

    // Clean shutdown with zero hangs.
    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
    let st = shared.stats.read().clone();
    assert_eq!(st.total_prompt_tokens, 5);
    // Prefill emits token #1 (counted in prompt/TTFT); 2 MTP decode rounds deliver 3 + 2 = 5 tokens.
    assert_eq!(st.total_completion_tokens, 5);
    assert_eq!(st.mtp_rounds, 2);
    assert_eq!(st.mtp_accepted_tokens, 5);
}

#[test]
fn sleep_drains_rejects_and_wake_resumes_exact_generation() {
    const FREED_PER_RANK: u64 = 24 * 1024 * 1024 * 1024;
    const REM_PER_RANK: u64 = 256 * 1024 * 1024;

    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = test_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);

    let rank_loaded = [
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicBool::new(true)),
    ];
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for (rank, loaded_flag) in rank_loaded.iter().enumerate() {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        let loaded = Arc::clone(loaded_flag);
        workers.push(thread::spawn(move || {
            let mut step_num = 0i32;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Adapter(_)
                    | WorkerCmd::CreatePrefillLane { .. }
                    | WorkerCmd::SetMainRestrictedPartition(_)
                    | WorkerCmd::DrainPrimary => unreachable!(),
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Sleep => {
                        loaded.store(false, Ordering::SeqCst);
                        let _ = done_tx.send(Ok(WorkerResult::Slept {
                            freed_vram_bytes: FREED_PER_RANK,
                            remaining_vram_bytes: REM_PER_RANK,
                        }));
                    }
                    WorkerCmd::Wake => {
                        step_num = 0;
                        loaded.store(true, Ordering::SeqCst);
                        let _ =
                            done_tx.send(Ok(WorkerResult::Woken(Box::new(mock_wake_report(rank)))));
                    }
                    WorkerCmd::Step(step) => {
                        if !loaded.load(Ordering::Acquire) {
                            let _ = done_tx.send(Err(anyhow::anyhow!("rank {rank} is sleeping")));
                            continue;
                        }
                        step_num += 1;
                        let n = step.input.num_seqs as usize;
                        let out = if rank == 0 {
                            vec![10 + step_num; n]
                        } else {
                            Vec::new()
                        };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: out,
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::ContinueLookahead { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: Vec::new(),
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::MtpRound(dispatch) => {
                        if !loaded.load(Ordering::Acquire) {
                            let _ = done_tx.send(Err(anyhow::anyhow!("rank {rank} is sleeping")));
                            continue;
                        }
                        let b = dispatch.round.num_seqs as usize;
                        let (drafts, verify) = if rank == 0 {
                            (
                                (0..b).flat_map(|_| [20, 21]).collect(),
                                (0..b).flat_map(|_| [20, 21, 22]).collect(),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        let _ = done_tx.send(Ok(WorkerResult::MtpRound {
                            drafts,
                            verify,
                            accepted_counts: None,
                            logprobs: None,
                            gpu_timing: None,
                            sync_launched_in_round: false,
                        }));
                    }
                    WorkerCmd::MtpSync { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    WorkerCmd::EmbedChunk { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::EmbedHidden(None)));
                    }
                }
            }
        }));
    }

    let coord_shared = Arc::clone(&shared);
    let coord_tok = Arc::clone(&tok);
    let coord_txs = worker_txs.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            coord_tok,
            coord_txs,
            worker_done_rxs,
            vec![1, 2, 4, 8],
            vec![1, 2, 4, 8],
            2,
            128,
            None,
        );
    });

    let expected = vec![
        (11, None),
        (20, None),
        (21, None),
        (22, None),
        (20, None),
        (21, Some(FinishReason::Length)),
    ];

    // 1. Pre-sleep request completes deterministically.
    let mut rx1 = push_test_req(&shared, 1, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx1, 6), expected);

    // 2. Enter sleep: drains cleanly, releases VRAM across both TP ranks, updates SleepState.
    let (sleep_tx, sleep_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Sleep {
            drain_timeout: Duration::from_secs(5),
            reply_tx: sleep_tx,
        })
        .unwrap();
    let sleep_rep = sleep_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(sleep_rep.sleeping);
    assert!((sleep_rep.freed_vram_mb - 49152.0).abs() < 1e-6);
    assert!((sleep_rep.remaining_vram_mb - 512.0).abs() < 1e-6);
    assert!(shared.sleeping.load(Ordering::Acquire));
    assert_eq!(
        *shared.sleep_state.read(),
        SleepState::Sleeping {
            freed_vram_bytes: FREED_PER_RANK * 2,
        }
    );
    assert!(!rank_loaded[0].load(Ordering::Acquire));
    assert!(!rank_loaded[1].load(Ordering::Acquire));

    // 3. Requests submitted while sleeping are immediately rejected (channel dropped).
    let mut rx_rejected = push_test_req(&shared, 2, vec![7, 8, 9], 4);
    let reject_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match rx_rejected.try_recv() {
            Err(tokio_mpsc::error::TryRecvError::Disconnected) => break,
            Err(tokio_mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < reject_deadline,
                    "sleeping coordinator did not reject incoming request"
                );
                thread::sleep(Duration::from_millis(1));
            }
            Ok(tok) => panic!("sleeping engine unexpectedly generated token: {tok:?}"),
        }
    }

    // 4. Wake reloads both TP ranks, rebuilds fresh scheduler, and clears SleepState.
    let (wake_tx, wake_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Wake { reply_tx: wake_tx })
        .unwrap();
    let wake_rep = wake_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(!wake_rep.sleeping);
    assert!(!shared.sleeping.load(Ordering::Acquire));
    assert_eq!(*shared.sleep_state.read(), SleepState::Awake);
    assert!(rank_loaded[0].load(Ordering::Acquire));
    assert!(rank_loaded[1].load(Ordering::Acquire));

    // 5. Post-wake generation resumes with exact identical token output.
    let mut rx_after = push_test_req(&shared, 3, vec![1, 2, 3, 4, 5], 6);
    assert_eq!(collect_tokens(&mut rx_after, 6), expected);

    // Clean shutdown.
    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
}

fn deterministic_model_step(prev_tok: i32, pos: i32) -> i32 {
    if prev_tok == 5 && pos == 4 {
        20
    } else if prev_tok == 20 && pos == 5 {
        21
    } else if prev_tok == 21 && pos == 6 {
        63 // EOS mid-block while lookahead Step N+1 at pos=7 is in flight!
    } else if prev_tok == 63 {
        55 // Speculative post-EOS token that MUST be rolled back/discarded!
    } else {
        ((prev_tok + pos) % 50) + 1
    }
}

type TokenStreamOut = Vec<(i32, Option<FinishReason>)>;

fn run_overlap_v2_scenario(enable_lookahead: bool) -> (TokenStreamOut, TokenStreamOut, usize) {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    assert!(shared.radix_digest_hashes.read().is_empty());
    shared.radix_digest_hashes.write().push(0x1CA7_2100);
    assert_eq!(shared.radix_digest_hashes.read().as_slice(), &[0x1CA7_2100]);
    shared.radix_digest_hashes.write().clear();

    let tok = dummy_tokenizer();
    let sched_cfg = test_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 0, 0, 0, 0);
    let cont_calls = Arc::new(AtomicUsize::new(0));

    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        let calls = Arc::clone(&cont_calls);
        workers.push(thread::spawn(move || {
            let mut pending_la: Option<(Vec<i32>, Vec<i32>)> = None;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Adapter(_)
                    | WorkerCmd::CreatePrefillLane { .. }
                    | WorkerCmd::SetMainRestrictedPartition(_)
                    | WorkerCmd::DrainPrimary => unreachable!(),
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(step) => {
                        let n = step.input.num_seqs as usize;
                        let mut sampled = Vec::with_capacity(n);
                        let mut cur_pos = Vec::with_capacity(n);
                        for s in 0..n {
                            let idx = if step.input.is_pure_decode {
                                s
                            } else if let Some(&li) = step.input.logit_token_indices.get(s) {
                                li as usize
                            } else {
                                (step.input.query_start_loc[s + 1] - 1) as usize
                            };
                            let t = step.input.token_ids[idx];
                            let p = step.input.positions[idx];
                            sampled.push(deterministic_model_step(t, p));
                            cur_pos.push(p);
                        }
                        let launched = if enable_lookahead && step.lookahead.is_some() {
                            let next_pos: Vec<i32> = cur_pos.iter().map(|&p| p + 1).collect();
                            let next_out: Vec<i32> = sampled
                                .iter()
                                .zip(&next_pos)
                                .map(|(&t, &p)| deterministic_model_step(t, p))
                                .collect();
                            pending_la = Some((next_out, next_pos));
                            true
                        } else {
                            false
                        };
                        let tokens = if rank == 0 { sampled } else { Vec::new() };
                        if done_tx
                            .send(Ok(WorkerResult::Tokens {
                                tokens,
                                logprobs: None,
                                lookahead_launched: launched,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::ContinueLookahead { next_lookahead, .. } => {
                        if rank == 0 {
                            calls.fetch_add(1, Ordering::Relaxed);
                        }
                        let (cur_out, cur_pos) = pending_la.take().unwrap();
                        let launched = if next_lookahead.is_some() {
                            let next_pos: Vec<i32> = cur_pos.iter().map(|&p| p + 1).collect();
                            let next_out: Vec<i32> = cur_out
                                .iter()
                                .zip(&next_pos)
                                .map(|(&t, &p)| deterministic_model_step(t, p))
                                .collect();
                            pending_la = Some((next_out, next_pos));
                            true
                        } else {
                            false
                        };
                        let tokens = if rank == 0 { cur_out } else { Vec::new() };
                        if done_tx
                            .send(Ok(WorkerResult::Tokens {
                                tokens,
                                logprobs: None,
                                lookahead_launched: launched,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }));
    }

    // Queue both requests BEFORE starting coordinator so they batch together cleanly.
    let mut rx_a = push_test_req(&shared, 1, vec![1, 2, 3, 4, 5], 9);
    let mut rx_b = push_test_req(&shared, 2, vec![7, 8, 9, 10, 11], 9);

    let coord_shared = Arc::clone(&shared);
    let coord_txs = worker_txs.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            tok,
            coord_txs,
            worker_done_rxs,
            vec![1, 2, 4],
            Vec::new(),
            0,
            128,
            None,
        );
    });

    let out_a = collect_tokens(&mut rx_a, 3);
    let out_b = collect_tokens(&mut rx_b, 9);
    // Ensure Seq A's channel closed cleanly with zero leaked speculative post-EOS tokens.
    assert!(matches!(
        rx_a.try_recv(),
        Err(tokio_mpsc::error::TryRecvError::Disconnected)
    ));

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
    (out_a, out_b, cont_calls.load(Ordering::Relaxed))
}

#[test]
fn overlap_v2_lookahead_and_eos_rollback_bit_exact_with_sync_mode() {
    let (sync_a, sync_b, sync_cont) = run_overlap_v2_scenario(false);
    let (ov_a, ov_b, ov_cont) = run_overlap_v2_scenario(true);

    assert_eq!(sync_cont, 0);
    assert!(
        ov_cont >= 4,
        "expected OverlapScheduler v2 lookahead chaining, got {ov_cont}"
    );
    assert_eq!(
        sync_a,
        vec![(20, None), (21, None), (63, Some(FinishReason::Stop))]
    );
    assert_eq!(
        ov_a, sync_a,
        "EOS rollback in OverlapScheduler v2 must be 100% bit-exact"
    );
    assert_eq!(
        ov_b, sync_b,
        "Surviving sequence across EOS + block boundary must be bit-exact"
    );
    assert_eq!(ov_b.len(), 9);
    assert_eq!(ov_b.last().map(|x| x.1), Some(Some(FinishReason::Length)));
}

#[test]
fn intersect_captured_spec_ks_intersects_across_ranks_and_sorts() {
    use super::super::types::intersect_captured_spec_ks;

    let mut r0 = mock_wake_report(0);
    let mut r1 = mock_wake_report(1);
    r0.mtp_steps = 7;
    r1.mtp_steps = 7;
    r0.captured_spec_ks = vec![(4, vec![1, 7, 3]), (1, vec![7, 3, 1]), (8, vec![7, 3])];
    r1.captured_spec_ks = vec![(1, vec![3, 7]), (4, vec![7, 3, 1])];
    assert_eq!(
        intersect_captured_spec_ks(&[r0, r1], 7),
        vec![(1, vec![7, 3]), (4, vec![7, 3, 1])]
    );
}

#[test]
fn mtp_sync_and_next_round_pipeline_without_blocking_and_publish_queue_wait() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = test_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);

    let pipelined_ok = Arc::new(AtomicBool::new(false));
    let pipelined_flag = Arc::clone(&pipelined_ok);
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();

    let worker = thread::spawn(move || {
        let mut holding_sync = false;
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => {
                    if holding_sync {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    break;
                }
                WorkerCmd::Step(step) => {
                    if holding_sync {
                        pipelined_flag.store(true, Ordering::Release);
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                        holding_sync = false;
                    }
                    let n = step.input.num_seqs as usize;
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: vec![11; n],
                        logprobs: None,
                        lookahead_launched: false,
                    }));
                }
                WorkerCmd::MtpRound(dispatch) => {
                    if holding_sync {
                        // Received next MtpRound BEFORE replying to MtpSync -> true overlap!
                        pipelined_flag.store(true, Ordering::Release);
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                        holding_sync = false;
                    }
                    let b = dispatch.round.num_seqs as usize;
                    let _ = done_tx.send(Ok(WorkerResult::MtpRound {
                        drafts: (0..b).flat_map(|_| [20, 21]).collect(),
                        verify: (0..b).flat_map(|_| [20, 21, 22]).collect(),
                        accepted_counts: None,
                        logprobs: None,
                        gpu_timing: None,
                        sync_launched_in_round: false,
                    }));
                }
                WorkerCmd::MtpSync { .. } => {
                    // Hold Synced ack briefly until next MtpRound arrives in the command queue.
                    holding_sync = true;
                }
                _ => break,
            }
        }
    });

    let coord_shared = Arc::clone(&shared);
    let coord_txs = vec![cmd_tx.clone()];
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            tok,
            coord_txs,
            vec![done_rx],
            vec![1, 2, 4],
            vec![1, 2, 4],
            2,
            128,
            None,
        );
    });

    let mut rx = push_test_req(&shared, 1, vec![1, 2, 3, 4], 6);
    let out = collect_tokens(&mut rx, 6);
    assert_eq!(out.len(), 6);
    assert!(
        pipelined_ok.load(Ordering::Acquire),
        "next MtpRound must dispatch immediately after MtpSync before Synced ack"
    );

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();

    let st = shared.stats.read().clone();
    assert!(st.last_queue_wait_ms >= 0.0 && st.last_queue_wait_ms.is_finite());
    assert!(st.avg_queue_wait_ms >= 0.0 && st.avg_queue_wait_ms.is_finite());
}
