// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Deterministic RSI-0011 lifecycle & fatal worker fault tests:
// fatal worker/scheduler exit immediately marks engine dead, terminates all in-flight/waiting
// requests without fabricating FinishReason::Stop, clears running/waiting/KV stats, and fast-rejects
// all subsequent submissions & control commands while preserving normal EOS and sleep/wake.

use std::sync::atomic::AtomicBool;
use std::thread;

use onecat_plan::ModelFamily;
use tokio::sync::mpsc as tokio_mpsc;

use super::super::submit::enqueue_if_accepting;
use super::super::types::ControlCmd;
use super::*;
use crate::engine::EngineStats;
use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};

fn lifecycle_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn lifecycle_sched_cfg(tp_size: usize, max_concurrency: usize) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 4,
        max_concurrency,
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
        tp_size,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

fn make_req(
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> (
    GenerateRequest,
    tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    (
        GenerateRequest {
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
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn drain_to_eof(
    rx: &mut tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    timeout: Duration,
) -> Vec<(i32, Option<FinishReason>)> {
    let deadline = Instant::now() + timeout;
    let mut out = Vec::new();
    loop {
        match rx.try_recv() {
            Ok(tok) => out.push((tok.token_id, tok.finish_reason)),
            Err(tokio_mpsc::error::TryRecvError::Disconnected) => return out,
            Err(tokio_mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for channel EOF after fatal worker error"
                );
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

#[test]
fn rsi_0011_rank0_fatal_error_terminates_inflight_and_waiting_without_fake_stop_and_rejects_new() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = lifecycle_tokenizer();
    // max_concurrency=1 so req #1 runs while req #2 waits in scheduler.waiting!
    let sched_cfg = lifecycle_sched_cfg(1, 1);
    let sched = sched_cfg.build(32, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();

    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
    let worker = thread::spawn(move || {
        let mut step_num = 0usize;
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Step(step) => {
                    step_num += 1;
                    if step_num == 1 {
                        // Prefill emits 1 partial token (no finish_reason).
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: vec![11; step.input.num_seqs as usize],
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    } else {
                        // Decode step fails fatally (simulating CUDA 719)!
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "CUDA error 719: unspecified launch failure"
                        )));
                        // Keep worker alive waiting on cmd_rx just like real ranks after 719.
                    }
                }
                _ => break,
            }
        }
    });

    // Enqueue req #1 (will produce 1 partial token then hit fatal error) and req #2 (0 tokens, waiting).
    let (req1, mut rx1) = make_req(1, vec![1, 2, 3, 4], 8);
    let (req2, mut rx2) = make_req(2, vec![5, 6, 7, 8], 8);
    assert!(enqueue_if_accepting(&shared, req1));
    assert!(enqueue_if_accepting(&shared, req2));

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
            Vec::new(),
            0,
            128,
            None,
        );
    });

    // Both in-flight (partial token) and waiting (0 tokens) MUST reach channel EOF quickly
    // with ZERO fabricated FinishReason::Stop or FinishReason::Length!
    let out1 = drain_to_eof(&mut rx1, Duration::from_secs(2));
    assert_eq!(out1, vec![(11, None)]);
    let out2 = drain_to_eof(&mut rx2, Duration::from_secs(2));
    assert!(out2.is_empty());

    coord
        .join()
        .expect("coordinator must exit promptly after fatal worker error");
    assert!(shared.coordinator_exited.load(Ordering::Acquire));

    // Stats must NOT remain stuck at running_reqs > 0 or leaked KV blocks!
    let st = shared.stats.read().clone();
    assert_eq!(st.running_reqs, 0);
    assert_eq!(st.waiting_reqs, 0);
    assert_eq!(st.kv_blocks_free, total_blocks);
    assert_eq!(shared.gpu_step_tokens.load(Ordering::Acquire), 0);
    assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 0);

    // New inference submissions MUST fail fast and NEVER enqueue into shared.incoming!
    let (late_req, mut late_rx) = make_req(3, vec![9, 10, 11], 4);
    assert!(!enqueue_if_accepting(&shared, late_req));
    assert!(shared.incoming.lock().is_empty());
    assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 0);
    assert!(drain_to_eof(&mut late_rx, Duration::from_millis(200)).is_empty());

    // Control commands (Sleep/Wake) MUST fail fast as well.
    let (sleep_tx, _sleep_rx) = std_mpsc::channel();
    assert!(
        shared
            .push_control_cmd(ControlCmd::Sleep {
                drain_timeout: Duration::from_secs(1),
                reply_tx: sleep_tx,
            })
            .is_err()
    );

    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();
}

#[test]
fn rsi_0011_tp2_rank1_ack_failure_exits_without_hanging_and_clears_stats() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = lifecycle_tokenizer();
    let sched_cfg = lifecycle_sched_cfg(2, 4);
    let sched = sched_cfg.build(32, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();

    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        workers.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(step) => {
                        if rank == 0 {
                            let _ = done_tx.send(Ok(WorkerResult::Tokens {
                                tokens: vec![12; step.input.num_seqs as usize],
                                logprobs: None,
                                lookahead_launched: false,
                            }));
                        } else {
                            // Rank 1 fails fatally during StandardTail ack drain!
                            let _ = done_tx.send(Err(anyhow::anyhow!("rank 1 fatal CUDA error")));
                        }
                    }
                    _ => break,
                }
            }
        }));
    }

    let (req1, mut rx1) = make_req(10, vec![1, 2, 3, 4], 8);
    assert!(enqueue_if_accepting(&shared, req1));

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

    let out1 = drain_to_eof(&mut rx1, Duration::from_secs(2));
    assert!(out1.iter().all(|(_, fr)| fr.is_none()));
    coord
        .join()
        .expect("TP2 coordinator must exit cleanly without blocking on peer acks");
    assert!(shared.coordinator_exited.load(Ordering::Acquire));

    let st = shared.stats.read().clone();
    assert_eq!(st.running_reqs, 0);
    assert_eq!(st.waiting_reqs, 0);
    assert_eq!(st.kv_blocks_free, total_blocks);

    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
}

#[test]
fn rsi_0011_mtp_round_fatal_error_aborts_cleanly_while_healthy_eos_succeeds() {
    let tok = lifecycle_tokenizer();

    // Part A: Healthy short request with legitimate EOS still completes with FinishReason::Stop.
    {
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let sched_cfg = lifecycle_sched_cfg(1, 2);
        let sched = sched_cfg.build(32, 16, 0, 17, 0, 0, 0, 0);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        let worker = thread::spawn(move || {
            let mut n = 0usize;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(_) => {
                        n += 1;
                        let tok_id = if n == 1 { 7 } else { 63 };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: vec![tok_id],
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    _ => break,
                }
            }
        });
        let (req, mut rx) = make_req(1, vec![1, 2, 3], 8);
        assert!(enqueue_if_accepting(&shared, req));
        let coord_shared = Arc::clone(&shared);
        let coord_tok = Arc::clone(&tok);
        let coord_txs = vec![cmd_tx.clone()];
        let coord = thread::spawn(move || {
            coordinator_loop(
                sched,
                sched_cfg,
                coord_shared,
                coord_tok,
                coord_txs,
                vec![done_rx],
                vec![1, 2],
                Vec::new(),
                0,
                128,
                None,
            );
        });
        let out = drain_to_eof(&mut rx, Duration::from_secs(2));
        assert_eq!(out, vec![(7, None), (63, Some(FinishReason::Stop))]);
        assert!(!shared.coordinator_exited.load(Ordering::Acquire));

        shared.shutdown.store(true, Ordering::SeqCst);
        shared.wake.notify_all();
        coord.join().unwrap();
        let _ = cmd_tx.send(WorkerCmd::Shutdown);
        worker.join().unwrap();
    }

    // Part B: MTP round fatal error terminates in-flight request without fake Stop.
    {
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let sched_cfg = lifecycle_sched_cfg(1, 2);
        let sched = sched_cfg.build(32, 16, 0, 17, 2, 2, 0, 0);
        let saw_mtp_err = Arc::new(AtomicBool::new(false));
        let saw_clone = Arc::clone(&saw_mtp_err);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        let worker = thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(_) => {
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: vec![15],
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::MtpRound(_) => {
                        saw_clone.store(true, Ordering::Release);
                        let _ = done_tx.send(Err(anyhow::anyhow!("MTP CUDA fatal error")));
                    }
                    _ => break,
                }
            }
        });
        let (req, mut rx) = make_req(2, vec![1, 2, 3, 4], 8);
        assert!(enqueue_if_accepting(&shared, req));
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
                vec![1, 2],
                vec![1, 2],
                2,
                128,
                None,
            );
        });
        let out = drain_to_eof(&mut rx, Duration::from_secs(2));
        assert_eq!(out, vec![(15, None)]);
        coord.join().unwrap();
        assert!(saw_mtp_err.load(Ordering::Acquire));
        assert!(shared.coordinator_exited.load(Ordering::Acquire));
        assert_eq!(shared.stats.read().running_reqs, 0);
        let _ = cmd_tx.send(WorkerCmd::Shutdown);
        worker.join().unwrap();
    }
}
