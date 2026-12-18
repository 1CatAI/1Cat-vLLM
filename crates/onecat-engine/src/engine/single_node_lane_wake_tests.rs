// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for immediate `LaneOnly` coordinator wakeups (zero 2 ms poll bubble).

use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::thread;

use onecat_models::{PrefillLaneChunkInput, StepInput};
use onecat_plan::{ModelFamily, PrefillLanePlan, PrefillLaneTier};
use tokio::sync::mpsc as tokio_mpsc;

use super::super::lane_worker::{LaneAck, LaneCmd, notify_lane_rank_done};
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

fn dummy_lane_chunk() -> PrefillLaneChunkInput {
    PrefillLaneChunkInput {
        step: StepInput {
            token_ids: vec![1, 2],
            positions: vec![0, 1],
            slot_mapping: vec![0, 1],
            block_table: vec![0],
            max_blocks_per_seq: 1,
            seq_lens: vec![2],
            query_start_loc: vec![0, 2],
            state_slots: vec![0],
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            num_seqs: 1,
            num_tokens: 2,
            max_q_len: 2,
            max_kv_len: 2,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        },
        restore_gdn_copies: Vec::new(),
        save_gdn_copies: Vec::new(),
    }
}

#[test]
fn lane_chunk_completion_wakes_condvar_immediately_on_final_tp_rank() {
    let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 2, true, 8, true);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let wake_target = Arc::new(OnceLock::new());
    let pending_ranks = Arc::new(AtomicUsize::new(0));

    let mut cmd_txs = Vec::new();
    let mut ack_rxs = Vec::new();
    let mut handles = Vec::new();
    let mut release_txs = Vec::new();
    for _rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<LaneCmd>();
        let (ack_tx, ack_rx) = std_mpsc::channel::<LaneAck>();
        let (rel_tx, rel_rx) = std_mpsc::channel::<()>();
        let wt = Arc::clone(&wake_target);
        let pr = Arc::clone(&pending_ranks);
        handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    LaneCmd::ExecuteChunk { .. } => {
                        if rel_rx.recv().is_err() {
                            break;
                        }
                        let _ = ack_tx.send(LaneAck::Ok);
                        notify_lane_rank_done(&pr, &wt);
                    }
                    LaneCmd::Shutdown => break,
                    _ => {
                        let _ = ack_tx.send(LaneAck::Ok);
                    }
                }
            }
        }));
        cmd_txs.push(cmd_tx);
        ack_rxs.push(ack_rx);
        release_txs.push(rel_tx);
    }

    let mut pool = LaneWorkerPool::from_test_channels_with_wake(
        plan,
        cmd_txs,
        ack_rxs,
        handles,
        wake_target,
        pending_ranks,
    );
    pool.attach_wake(Arc::clone(&shared));
    pool.dispatch_chunk(1, 2, dummy_lane_chunk(), PrefillLaneTier::Full)
        .unwrap();
    assert!(!pool.has_ready_chunk());

    // Release rank 0 first -> pool must NOT yet report ready; releasing rank 1 shortly after
    // MUST wake `shared.wake.wait_for(..., 500ms)` immediately (well under 100 ms).
    let rel0 = release_txs[0].clone();
    let rel1 = release_txs[1].clone();
    let releaser = thread::spawn(move || {
        let _ = rel0.send(());
        thread::sleep(Duration::from_millis(2));
        let _ = rel1.send(());
    });

    let t0 = Instant::now();
    {
        let mut inc = shared.incoming.lock();
        while !pool.has_ready_chunk() {
            let res = shared.wake.wait_for(&mut inc, Duration::from_millis(500));
            assert!(
                !res.timed_out(),
                "timed out waiting for immediate lane condvar wakeup"
            );
        }
    }
    let elapsed = t0.elapsed();
    releaser.join().unwrap();
    assert!(
        elapsed < Duration::from_millis(100),
        "lane wakeup took {elapsed:?}, expected immediate condvar notify"
    );
    assert!(pool.try_poll_done().unwrap().is_some());
    pool.shutdown();
}

#[test]
fn coordinator_lane_only_two_stream_completes_without_poll_bubble() {
    let world_size = 2;
    let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, world_size, true, 8, true);
    let sched_cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 8,
        prefill_chunk: 2048,
        max_context: 32_768,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: false,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: world_size,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: Some(plan.clone()),
        scheduler_policy: Default::default(),
    };
    let sched = sched_cfg.build(2048, 32, 0, 33, 0, 0, 0, 0);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();

    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for rank in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        workers.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::DrainPrimary => {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    WorkerCmd::Step(step) => {
                        let tokens = if rank == 0 {
                            vec![11; step.input.num_seqs as usize]
                        } else {
                            Vec::new()
                        };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens,
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    _ => {}
                }
            }
        }));
    }

    let wake_target = Arc::new(OnceLock::new());
    let pending_ranks = Arc::new(AtomicUsize::new(0));
    let mut l_txs = Vec::new();
    let mut l_rxs = Vec::new();
    let mut l_handles = Vec::new();
    for _ in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<LaneCmd>();
        let (ack_tx, ack_rx) = std_mpsc::channel::<LaneAck>();
        let wt = Arc::clone(&wake_target);
        let pr = Arc::clone(&pending_ranks);
        l_handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                let is_chunk = matches!(cmd, LaneCmd::ExecuteChunk { .. });
                if matches!(cmd, LaneCmd::Shutdown) {
                    break;
                }
                let ok = ack_tx.send(LaneAck::Ok).is_ok();
                if is_chunk {
                    notify_lane_rank_done(&pr, &wt);
                }
                if !ok {
                    break;
                }
            }
        }));
        l_txs.push(cmd_tx);
        l_rxs.push(ack_rx);
    }
    let lane_pool = LaneWorkerPool::from_test_channels_with_wake(
        plan,
        l_txs,
        l_rxs,
        l_handles,
        wake_target,
        pending_ranks,
    );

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
            vec![1, 2],
            Vec::new(),
            0,
            32_768,
            Some(lane_pool),
        );
    });

    // Submit 2 concurrent 12K prompts (12 lane chunks) and verify fast end-to-end completion.
    let mut rxs = Vec::new();
    {
        let mut q = shared.incoming.lock();
        for id in 1..=2u64 {
            let (tx, rx) = tokio_mpsc::unbounded_channel();
            q.push(GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: vec![5; 12_288],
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
                priority: 0,
                cancel: CancellationToken::new(),
                tx,
            });
            rxs.push(rx);
        }
        shared.has_incoming.store(true, Ordering::Release);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
    }
    shared.wake.notify_one();

    let deadline = Instant::now() + Duration::from_secs(5);
    for rx in &mut rxs {
        let out = loop {
            if let Ok(tok_out) = rx.try_recv() {
                break tok_out;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for lane output"
            );
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(out.finish_reason, Some(FinishReason::Length));
    }

    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    coord.join().unwrap();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        w.join().unwrap();
    }
}

/// Regression test for `RSI-0084`: when a short prompt arrives in `Phase B` while a cancelable
/// multi-chunk long prefill (`num_tokens >= CANCEL_PACER_MIN_TOKENS`) is in-flight on GPU,
/// `pump_lane!` MUST NOT demote the in-flight sequence out of `scheduler.running` (which would
/// make `all_step_seqs_cancelled()` trip `cancel_gate`, abort the step, free KV blocks, and leave
/// the orphaned `LaneJob` livelocked in `lane.jobs`).
#[test]
fn rsi0084_inflight_prefill_not_demoted_or_aborted_in_phase_b() {
    let world_size = 2;
    let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, world_size, true, 8, true);
    plan.min_prompt_tokens = 1024;
    plan.chunk_full = 2048;
    plan.chunk_restricted = 512;
    let sched_cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 8,
        prefill_chunk: 1024,
        max_context: 16_384,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: false,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: world_size,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: Some(plan.clone()),
        scheduler_policy: Default::default(),
    };
    // Exact scaled ratio of 4x131K in 40,866 blocks: 4x4096 = 1024 blocks + 256 headroom.
    let sched = sched_cfg.build(1280, 32, 0, 33, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();

    let (step2_started_tx, step2_started_rx) = std_mpsc::channel::<()>();
    let (step1_rank1_release_tx, step1_rank1_release_rx) = std_mpsc::channel::<()>();
    let aborts = Arc::new(AtomicUsize::new(0));
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    let mut step2_started_tx = Some(step2_started_tx);
    let mut step1_rank1_release_rx = Some(step1_rank1_release_rx);

    for rank in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        let aborts_c = Arc::clone(&aborts);
        let started_tx = if rank == 0 {
            step2_started_tx.take()
        } else {
            None
        };
        let release_rx = if rank == 1 {
            step1_rank1_release_rx.take()
        } else {
            None
        };
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        workers.push(thread::spawn(move || {
            let mut step_num = 0usize;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::DrainPrimary => {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    WorkerCmd::Step(step) => {
                        step_num += 1;
                        if rank == 1
                            && step_num == 1
                            && let Some(ref rx) = release_rx
                        {
                            let _ = rx.recv();
                        }
                        if rank == 0
                            && step_num == 2
                            && let Some(ref tx) = started_tx
                        {
                            let _ = tx.send(());
                        }
                        let mut aborted = false;
                        if step_num == 2 {
                            let gate = step
                                .cancel_gate
                                .as_ref()
                                .expect("Step 2 cancelable prefill must arm cancel_gate");
                            for cp in 0..8usize {
                                thread::sleep(Duration::from_millis(3));
                                if gate.checkpoint_lockstep(rank, cp) {
                                    aborted = true;
                                    break;
                                }
                            }
                        }
                        if aborted {
                            aborts_c.fetch_add(1, Ordering::AcqRel);
                            let _ = done_tx.send(Ok(WorkerResult::Aborted));
                        } else {
                            let tokens = if rank == 0 {
                                vec![11; step.input.num_seqs as usize]
                            } else {
                                Vec::new()
                            };
                            let _ = done_tx.send(Ok(WorkerResult::Tokens {
                                tokens,
                                logprobs: None,
                                lookahead_launched: false,
                            }));
                        }
                    }
                    _ => {}
                }
            }
        }));
    }

    let wake_target = Arc::new(OnceLock::new());
    let pending_ranks = Arc::new(AtomicUsize::new(0));
    let lane_chunks = Arc::new(AtomicUsize::new(0));
    let mut l_txs = Vec::new();
    let mut l_rxs = Vec::new();
    let mut l_handles = Vec::new();
    for rank in 0..world_size {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<LaneCmd>();
        let (ack_tx, ack_rx) = std_mpsc::channel::<LaneAck>();
        let wt = Arc::clone(&wake_target);
        let pr = Arc::clone(&pending_ranks);
        let lc = Arc::clone(&lane_chunks);
        l_handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                let is_chunk = matches!(cmd, LaneCmd::ExecuteChunk { .. });
                if matches!(cmd, LaneCmd::Shutdown) {
                    break;
                }
                if is_chunk && rank == 0 {
                    lc.fetch_add(1, Ordering::AcqRel);
                }
                let ok = ack_tx.send(LaneAck::Ok).is_ok();
                if is_chunk {
                    notify_lane_rank_done(&pr, &wt);
                }
                if !ok {
                    break;
                }
            }
        }));
        l_txs.push(cmd_tx);
        l_rxs.push(ack_rx);
    }
    let lane_pool = LaneWorkerPool::from_test_channels_with_wake(
        plan,
        l_txs,
        l_rxs,
        l_handles,
        wake_target,
        pending_ranks,
    );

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
            16_384,
            Some(lane_pool),
        );
    });

    let push_req = |id: u64, prompt_len: usize, max_tokens: usize| {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let req = GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: vec![(id as i32 % 40) + 1; prompt_len],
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
        };
        (req, rx)
    };

    // Submit a 4-way long burst so all 4 coalesce on Main Path initially.
    let mut rxs = Vec::new();
    {
        let mut q = shared.incoming.lock();
        for id in 1..=4u64 {
            let (req, rx) = push_req(id, 4096, 4);
            q.push(req);
            rxs.push((id, 4usize, rx));
        }
        shared.has_incoming.store(true, Ordering::Release);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
    }
    shared.wake.notify_one();

    // Wait until Step 2 (1024-token cancelable prefill chunk of seq 1) is dispatched while
    // coordinator is parked at Phase B's `drain_pending_acks`, then enqueue short prompt #99
    // and release Rank 1's Step 1 ack so Phase B deterministically sees `has_waiting_short_prompt`.
    step2_started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("timed out waiting for Step 2 dispatch");
    {
        let (short_req, short_rx) = push_req(99, 32, 2);
        let mut q = shared.incoming.lock();
        q.push(short_req);
        shared.has_incoming.store(true, Ordering::Release);
        shared.incoming_reqs.store(q.len(), Ordering::Release);
        rxs.push((99, 2usize, short_rx));
    }
    shared.wake.notify_one();
    step1_rank1_release_tx.send(()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    for (id, expected_toks, mut rx) in rxs {
        let mut count = 0usize;
        let mut last_finish = None;
        loop {
            match rx.try_recv() {
                Ok(tok_out) => {
                    count += 1;
                    last_finish = tok_out.finish_reason;
                }
                Err(tokio_mpsc::error::TryRecvError::Disconnected) => break,
                Err(tokio_mpsc::error::TryRecvError::Empty) => {
                    assert!(
                        Instant::now() < deadline,
                        "req {id} hung after {count}/{expected_toks} tokens (RSI-0084 regression)"
                    );
                    thread::sleep(Duration::from_millis(1));
                }
            }
        }
        assert_eq!(count, expected_toks, "req {id} token count mismatch");
        assert_eq!(last_finish, Some(FinishReason::Length));
    }

    assert_eq!(
        aborts.load(Ordering::Acquire),
        0,
        "live in-flight prefill must never be falsely aborted in Phase B"
    );
    assert!(
        lane_chunks.load(Ordering::Acquire) > 0,
        "step-boundary demotion onto Prefill Lane should still run cleanly"
    );

    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    coord.join().unwrap();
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
