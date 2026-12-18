// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0041: Prefill Lane GPU step & active-job visibility in
// `EngineStats` (`gpu_step_in_flight`, `gpu_step_tokens`, `prefill_lane_step_tokens`,
// `running_reqs`) across LaneOnly, DualDisjoint overlap, cancel, and error fallback.

use std::sync::atomic::AtomicBool;
use std::thread;

use onecat_plan::{ModelFamily, PrefillLanePlan, PrefillLaneTier};
use tokio::sync::mpsc as tokio_mpsc;

use super::super::lane_worker::{LaneAck, LaneCmd};
use super::*;
use crate::engine::EngineStats;
use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};

const GIB: u64 = 1024 * 1024 * 1024;

fn dummy_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn test_lane_plan(tp_size: usize) -> PrefillLanePlan {
    PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, tp_size, tp_size > 1, 8, true)
}

fn test_sched_cfg(tp_size: usize, plan: PrefillLanePlan) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 8,
        prefill_chunk: 2048,
        max_context: 16_384,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: false,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: Some(plan),
        scheduler_policy: Default::default(),
    }
}

fn push_req(
    shared: &SharedState,
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> (
    CancellationToken,
    tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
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
            priority: 0,
            cancel: cancel.clone(),
            tx,
        });
        shared.has_incoming.store(true, Ordering::Release);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
    }
    shared.wake.notify_one();
    (cancel, rx)
}

fn wait_stats(shared: &SharedState, pred: impl Fn(&EngineStats) -> bool) -> EngineStats {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = shared.snapshot_stats();
        if pred(&st) {
            return st;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for EngineStats condition; last={st:?}"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn recv_outputs(
    rx: &mut tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    expected: usize,
) -> Vec<(i32, Option<FinishReason>)> {
    let mut out = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while out.len() < expected && Instant::now() < deadline {
        if let Ok(tok) = rx.try_recv() {
            out.push((tok.token_id, tok.finish_reason));
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    out
}

type MainStepSignal = (usize, usize, bool);
type MainGatePair = (std_mpsc::Receiver<MainStepSignal>, std_mpsc::Sender<()>);

struct MockMainWorkers {
    txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    rxs: Vec<std_mpsc::Receiver<Result<WorkerResult>>>,
    handles: Vec<thread::JoinHandle<()>>,
    gate: Option<MainGatePair>,
}

fn spawn_mock_main_workers(
    world_size: usize,
    pause_rank0: Option<Arc<AtomicBool>>,
) -> MockMainWorkers {
    let mut txs = Vec::with_capacity(world_size);
    let mut rxs = Vec::with_capacity(world_size);
    let mut handles = Vec::with_capacity(world_size);

    let (gate_pair, mut worker_gate) = if let Some(flag) = pause_rank0 {
        let (ent_tx, ent_rx) = std_mpsc::channel::<MainStepSignal>();
        let (rel_tx, rel_rx) = std_mpsc::channel::<()>();
        (Some((ent_rx, rel_tx)), Some((flag, ent_tx, rel_rx)))
    } else {
        (None, None)
    };

    for rank in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        let gate = if rank == 0 { worker_gate.take() } else { None };
        handles.push(thread::spawn(move || {
            let mut step_idx = 0usize;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::DrainPrimary | WorkerCmd::MtpSync { .. } => {
                        if done_tx.send(Ok(WorkerResult::Synced)).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::Step(step) => {
                        step_idx += 1;
                        if let Some((ref flag, ref ent_tx, ref rel_rx)) = gate
                            && flag.load(Ordering::Acquire)
                        {
                            let _ = ent_tx.send((
                                step_idx,
                                step.input.num_tokens as usize,
                                step.input.is_pure_decode,
                            ));
                            if rel_rx.recv().is_err() {
                                break;
                            }
                        }
                        let n = step.input.num_seqs as usize;
                        let tokens = if rank == 0 {
                            vec![10 + (step_idx as i32 % 40); n]
                        } else {
                            Vec::new()
                        };
                        if done_tx
                            .send(Ok(WorkerResult::Tokens {
                                tokens,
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
                    _ => unreachable!("unexpected WorkerCmd in lane stats test"),
                }
            }
        }));
    }
    MockMainWorkers {
        txs,
        rxs,
        handles,
        gate: gate_pair,
    }
}

type LaneChunkSignal = (usize, usize, PrefillLaneTier);

struct MockLaneGates {
    entered_rx: std_mpsc::Receiver<LaneChunkSignal>,
    release_txs: Vec<std_mpsc::Sender<bool>>,
    pause_enabled: Arc<AtomicBool>,
}

fn spawn_mock_lane_pool(
    plan: PrefillLanePlan,
    world_size: usize,
) -> (LaneWorkerPool, MockLaneGates) {
    let pause_enabled = Arc::new(AtomicBool::new(true));
    let (entered_tx, entered_rx) = std_mpsc::channel::<LaneChunkSignal>();
    let mut cmd_txs = Vec::with_capacity(world_size);
    let mut ack_rxs = Vec::with_capacity(world_size);
    let mut release_txs = Vec::with_capacity(world_size);
    let mut handles = Vec::with_capacity(world_size);

    for rank in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<LaneCmd>();
        let (ack_tx, ack_rx) = std_mpsc::channel::<LaneAck>();
        let (rel_tx, rel_rx) = std_mpsc::channel::<bool>();
        let ent_tx = entered_tx.clone();
        let pause = Arc::clone(&pause_enabled);

        cmd_txs.push(cmd_tx);
        ack_rxs.push(ack_rx);
        release_txs.push(rel_tx);
        handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                let ack = match cmd {
                    LaneCmd::ExecuteChunk { chunk, tier } => {
                        let ok = if pause.load(Ordering::Acquire) {
                            let _ = ent_tx.send((rank, chunk.step.num_tokens as usize, tier));
                            rel_rx.recv().unwrap_or(false)
                        } else {
                            true
                        };
                        if ok {
                            LaneAck::Ok
                        } else {
                            LaneAck::Err(anyhow::anyhow!("injected mock lane error on rank {rank}"))
                        }
                    }
                    LaneCmd::Suspend => LaneAck::Ok,
                    LaneCmd::Shutdown => break,
                    _ => LaneAck::Err(anyhow::anyhow!("unexpected LaneCmd in test")),
                };
                if ack_tx.send(ack).is_err() {
                    break;
                }
            }
        }));
    }

    let pool = LaneWorkerPool::from_test_channels(plan, cmd_txs, ack_rxs, handles);
    (
        pool,
        MockLaneGates {
            entered_rx,
            release_txs,
            pause_enabled,
        },
    )
}

fn wait_all_lane_ranks(
    gates: &MockLaneGates,
    world_size: usize,
) -> Vec<(usize, usize, PrefillLaneTier)> {
    let mut got = Vec::with_capacity(world_size);
    for _ in 0..world_size {
        got.push(
            gates
                .entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("timed out waiting for mock lane chunk"),
        );
    }
    got
}

fn release_all_lane_ranks(gates: &MockLaneGates, ok: bool) {
    for tx in &gates.release_txs {
        let _ = tx.send(ok);
    }
}

fn shutdown_coord(
    shared: &SharedState,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    coord: thread::JoinHandle<()>,
    workers: Vec<thread::JoinHandle<()>>,
) {
    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
}

#[test]
fn rsi0041_two_stream_lane_only_exposes_gpu_step_and_running_then_zeroes() {
    let world_size = 2;
    let plan = test_lane_plan(world_size);
    let sched_cfg = test_sched_cfg(world_size, plan.clone());
    let total_blocks = 1024usize;
    let sched = sched_cfg.build(total_blocks, 32, 0, 33, 0, 0, 0, 0);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();

    let MockMainWorkers {
        txs: worker_txs,
        rxs: worker_done_rxs,
        handles: workers,
        ..
    } = spawn_mock_main_workers(world_size, None);
    let (lane_pool, lane_gates) = spawn_mock_lane_pool(plan, world_size);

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
            Vec::new(),
            0,
            16_384,
            Some(lane_pool),
        );
    });

    // Submit 2 concurrent long prompts (exact RSI-0041 2-stream LaneOnly regime; 6144 tokens
    // ensures both chunk 1 and chunk 2 are deterministically full 2048-token chunks regardless
    // of whether stream 1 or stream 2 wins the second lane dispatch).
    let (_, mut rx1) = push_req(&shared, 1, vec![5; 6144], 1);
    let (_, mut rx2) = push_req(&shared, 2, vec![6; 6144], 1);

    // Chunk 1 paused mid-execution across both TP ranks (`Full` tier, 2048 tokens).
    let sig1 = wait_all_lane_ranks(&lane_gates, world_size);
    assert!(
        sig1.iter()
            .all(|&(_, t, tier)| t == 2048 && tier == PrefillLaneTier::Full)
    );

    let st1 = wait_stats(&shared, |s| s.running_reqs == 2 && s.gpu_step_in_flight);
    assert!(st1.gpu_step_in_flight);
    assert_eq!(st1.gpu_step_tokens, 2048);
    assert_eq!(st1.prefill_lane_step_tokens, 2048);
    assert_eq!(st1.running_reqs, 2);
    assert_eq!(st1.prefill_lane_active_jobs, 2);
    assert_eq!(st1.waiting_reqs, 0);
    assert!(st1.kv_blocks_free < total_blocks);

    // Release chunk 1 -> chunk 2 (second stream) immediately enters with updated lane counters.
    release_all_lane_ranks(&lane_gates, true);
    let sig2 = wait_all_lane_ranks(&lane_gates, world_size);
    assert!(
        sig2.iter()
            .all(|&(_, t, tier)| t == 2048 && tier == PrefillLaneTier::Full)
    );
    let st2 = wait_stats(&shared, |s| s.prefill_lane_chunks_completed >= 1);
    assert!(st2.gpu_step_in_flight);
    assert_eq!(st2.gpu_step_tokens, 2048);
    assert_eq!(st2.prefill_lane_step_tokens, 2048);
    assert_eq!(st2.running_reqs, 2);
    assert_eq!(st2.prefill_lane_tokens_prefilled, 2048);
    assert!(st2.last_prefill_tps > 0.0);

    // Unpause lane so remaining chunks complete and hand off to Main Path.
    lane_gates.pause_enabled.store(false, Ordering::Release);
    release_all_lane_ranks(&lane_gates, true);

    assert_eq!(recv_outputs(&mut rx1, 1)[0].1, Some(FinishReason::Length));
    assert_eq!(recv_outputs(&mut rx2, 1)[0].1, Some(FinishReason::Length));

    let idle = wait_stats(&shared, |s| {
        s.running_reqs == 0 && !s.gpu_step_in_flight && s.kv_blocks_free == total_blocks
    });
    assert!(!idle.gpu_step_in_flight);
    assert_eq!(idle.gpu_step_tokens, 0);
    assert_eq!(idle.prefill_lane_step_tokens, 0);
    assert_eq!(idle.running_reqs, 0);
    assert_eq!(idle.prefill_lane_active_jobs, 0);
    assert_eq!(idle.waiting_reqs, 0);
    assert_eq!(idle.kv_blocks_free, total_blocks);

    shutdown_coord(&shared, &worker_txs, coord, workers);
}

#[test]
fn rsi0041_overlapped_main_decode_and_lane_chunk_combines_tokens_without_false_zero() {
    let world_size = 1;
    let plan = test_lane_plan(world_size);
    let sched_cfg = test_sched_cfg(world_size, plan.clone());
    let total_blocks = 1024usize;
    let sched = sched_cfg.build(total_blocks, 32, 0, 33, 0, 0, 0, 0);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();

    let main_pause = Arc::new(AtomicBool::new(true));
    let MockMainWorkers {
        txs: worker_txs,
        rxs: worker_done_rxs,
        handles: workers,
        gate: main_gate,
    } = spawn_mock_main_workers(world_size, Some(Arc::clone(&main_pause)));
    let (main_ent_rx, main_rel_tx) = main_gate.unwrap();
    let (lane_pool, lane_gates) = spawn_mock_lane_pool(plan, world_size);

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
            Vec::new(),
            0,
            16_384,
            Some(lane_pool),
        );
    });

    // 1. Short request enters Main Path prefill (`Step #1`, 32 tokens) and pauses.
    let (_, mut rx_short) = push_req(&shared, 1, vec![3; 32], 2);
    let (step1, toks1, is_dec1) = main_ent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!((step1, toks1, is_dec1), (1, 32, false));

    // 2. Enqueue long request while Step #1 is paused, then release Step #1 so coordinator drains
    //    both, launches Restricted lane chunk (1024 tokens), AND launches Main decode Step #2 (1 tok).
    let (_, mut rx_long) = push_req(&shared, 2, vec![4; 4096], 1);
    main_rel_tx.send(()).unwrap();

    let lane_sig = wait_all_lane_ranks(&lane_gates, world_size);
    assert_eq!(lane_sig, vec![(0, 1024, PrefillLaneTier::Restricted)]);
    let (step2, toks2, is_dec2) = main_ent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!((step2, toks2, is_dec2), (2, 1, true));

    // Both Main Path (1 decode token) and Prefill Lane (1024 restricted tokens) are in-flight!
    let both = wait_stats(&shared, |s| {
        s.gpu_step_tokens == 1025 && s.running_reqs == 2
    });
    assert!(both.gpu_step_in_flight);
    assert_eq!(both.gpu_step_tokens, 1025);
    assert_eq!(both.prefill_lane_step_tokens, 1024);
    assert_eq!(both.running_reqs, 2);
    assert_eq!(both.prefill_lane_active_jobs, 1);

    // 3. Finish Main Path request completely while Prefill Lane chunk stays paused:
    //    `gpu_step_in_flight` MUST remain `true` with `gpu_step_tokens == 1024` (no false zero!).
    main_pause.store(false, Ordering::Release);
    main_rel_tx.send(()).unwrap();
    assert_eq!(recv_outputs(&mut rx_short, 2).len(), 2);

    let lane_only = wait_stats(&shared, |s| {
        s.running_reqs == 1 && s.gpu_step_tokens == 1024
    });
    assert!(lane_only.gpu_step_in_flight);
    assert_eq!(lane_only.gpu_step_tokens, 1024);
    assert_eq!(lane_only.prefill_lane_step_tokens, 1024);
    assert_eq!(lane_only.prefill_lane_active_jobs, 1);

    // 4. Release Prefill Lane to finish cleanly and verify full zeroing.
    lane_gates.pause_enabled.store(false, Ordering::Release);
    release_all_lane_ranks(&lane_gates, true);
    assert_eq!(
        recv_outputs(&mut rx_long, 1)[0].1,
        Some(FinishReason::Length)
    );

    let idle = wait_stats(&shared, |s| {
        s.running_reqs == 0 && !s.gpu_step_in_flight && s.kv_blocks_free == total_blocks
    });
    assert_eq!(idle.gpu_step_tokens, 0);
    assert_eq!(idle.prefill_lane_step_tokens, 0);
    assert_eq!(idle.prefill_lane_active_jobs, 0);

    shutdown_coord(&shared, &worker_txs, coord, workers);
}

#[test]
fn rsi0041_lane_cancel_and_error_fallback_zero_step_gauges_cleanly() {
    let world_size = 1;
    let total_blocks = 1024usize;
    let tok = dummy_tokenizer();

    // Subcase A: Cancel mid-chunk -> immediate abort & clean zeroing of all GPU/lane gauges.
    {
        let plan = test_lane_plan(world_size);
        let sched_cfg = test_sched_cfg(world_size, plan.clone());
        let sched = sched_cfg.build(total_blocks, 32, 0, 33, 0, 0, 0, 0);
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let MockMainWorkers {
            txs: worker_txs,
            rxs: worker_done_rxs,
            handles: workers,
            ..
        } = spawn_mock_main_workers(world_size, None);
        let (lane_pool, lane_gates) = spawn_mock_lane_pool(plan, world_size);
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
                Vec::new(),
                0,
                16_384,
                Some(lane_pool),
            );
        });

        let (cancel, _rx) = push_req(&shared, 1, vec![7; 4096], 1);
        let _ = wait_all_lane_ranks(&lane_gates, world_size);
        let active = wait_stats(&shared, |s| s.gpu_step_in_flight && s.running_reqs == 1);
        assert_eq!(active.prefill_lane_step_tokens, 2048);

        cancel.cancel();
        release_all_lane_ranks(&lane_gates, true);

        let idle = wait_stats(&shared, |s| {
            s.running_reqs == 0 && !s.gpu_step_in_flight && s.kv_blocks_free == total_blocks
        });
        assert!(!idle.gpu_step_in_flight);
        assert_eq!(idle.gpu_step_tokens, 0);
        assert_eq!(idle.prefill_lane_step_tokens, 0);
        assert_eq!(idle.prefill_lane_active_jobs, 0);

        shutdown_coord(&shared, &worker_txs, coord, workers);
    }

    // Subcase B: Lane worker error -> clears `lane_step_tokens`, falls back to Main Path, completes.
    {
        let plan = test_lane_plan(world_size);
        let sched_cfg = test_sched_cfg(world_size, plan.clone());
        let sched = sched_cfg.build(total_blocks, 32, 0, 33, 0, 0, 0, 0);
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let MockMainWorkers {
            txs: worker_txs,
            rxs: worker_done_rxs,
            handles: workers,
            ..
        } = spawn_mock_main_workers(world_size, None);
        let (lane_pool, lane_gates) = spawn_mock_lane_pool(plan, world_size);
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
                Vec::new(),
                0,
                16_384,
                Some(lane_pool),
            );
        });

        let (_, mut rx) = push_req(&shared, 2, vec![8; 4096], 1);
        let _ = wait_all_lane_ranks(&lane_gates, world_size);
        let active = wait_stats(&shared, |s| s.gpu_step_in_flight && s.running_reqs == 1);
        assert_eq!(active.prefill_lane_step_tokens, 2048);

        // Inject LaneAck::Err -> must clear lane_step_tokens, disable lane, requeue to Main Path.
        release_all_lane_ranks(&lane_gates, false);
        assert_eq!(recv_outputs(&mut rx, 1)[0].1, Some(FinishReason::Length));

        let idle = wait_stats(&shared, |s| {
            s.running_reqs == 0 && !s.gpu_step_in_flight && s.kv_blocks_free == total_blocks
        });
        assert!(!idle.prefill_lane_enabled);
        assert_eq!(idle.gpu_step_tokens, 0);
        assert_eq!(idle.prefill_lane_step_tokens, 0);
        assert_eq!(idle.prefill_lane_active_jobs, 0);

        shutdown_coord(&shared, &worker_txs, coord, workers);
    }
}

#[test]
fn rsi0041_waiting_only_without_gpu_dispatch_reports_not_in_flight() {
    let shared = SharedState::new(EngineStats {
        waiting_reqs: 2,
        ..EngineStats::default()
    });
    shared.incoming_reqs.store(3, Ordering::Release);
    let snap = shared.snapshot_stats();
    assert!(!snap.gpu_step_in_flight);
    assert_eq!(snap.gpu_step_tokens, 0);
    assert_eq!(snap.prefill_lane_step_tokens, 0);
    assert_eq!(snap.waiting_reqs, 5);
    assert_eq!(snap.running_reqs, 0);
}
