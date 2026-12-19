// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Regression tests for P0-09 (Sleep pending-ack drain & CoordinatorExitGuard)
// and P0-01 (GPU hidden-state ControlCmd::Embed isolation & unsupported error mapping).

use std::thread;

use onecat_models::blocks::PoolingStrategy;
use onecat_plan::ModelFamily;
use tokio::sync::mpsc as tokio_mpsc;

use super::super::types::ControlCmd;
use super::*;
use crate::engine::EngineStats;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

fn dummy_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn control_test_sched_cfg() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 4,
        max_concurrency: 4,
        prefill_chunk: 4,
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

#[test]
fn sleep_drains_delayed_rank1_pending_acks_without_result_collision() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = control_test_sched_cfg();
    let sched = sched_cfg.build(32, 16, 0, 17, 0, 0, 0, 0);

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
                        // Rank 1 lags behind rank 0 so `PendingAck::StandardTail` is still
                        // unread in the channel when Sleep arrives!
                        if rank == 1 {
                            thread::sleep(Duration::from_millis(25));
                        }
                        let tokens = if rank == 0 {
                            vec![63; step.input.num_seqs as usize]
                        } else {
                            Vec::new()
                        };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens,
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::Sleep => {
                        let _ = done_tx.send(Ok(WorkerResult::Slept {
                            freed_vram_bytes: 1024 * 1024,
                            remaining_vram_bytes: 64 * 1024,
                        }));
                    }
                    _ => break,
                }
            }
        }));
    }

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

    // Submit a 1-token EOS request and immediately queue Sleep while rank 1 is still lagging.
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    {
        let mut q = shared.incoming.lock();
        q.push(GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: vec![1, 2, 3],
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
        shared.has_incoming.store(true, Ordering::Release);
    }
    shared.wake.notify_one();

    let (sleep_tx, sleep_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Sleep {
            drain_timeout: Duration::from_secs(5),
            reply_tx: sleep_tx,
        })
        .unwrap();

    let rep = sleep_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("sleep must not hang or collide with delayed rank-1 ack")
        .expect("sleep must succeed after draining rank-1 pending ack");
    assert!(rep.sleeping);
    let _ = rx.try_recv();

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

#[test]
fn coordinator_exit_guard_drains_queued_controls_and_rejects_post_exit_commands() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = control_test_sched_cfg();
    let sched = sched_cfg.build(16, 8, 0, 9, 0, 0, 0, 0);

    let (sleep_tx, sleep_rx) = std_mpsc::channel();
    let (wake_tx, wake_rx) = std_mpsc::channel();
    let (embed_tx, embed_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Sleep {
            drain_timeout: Duration::from_secs(5),
            reply_tx: sleep_tx,
        })
        .unwrap();
    shared
        .push_control_cmd(ControlCmd::Wake { reply_tx: wake_tx })
        .unwrap();
    shared
        .push_control_cmd(ControlCmd::Embed {
            token_seqs: vec![vec![1, 2]],
            pooling: PoolingStrategy::Mean,
            dimensions: None,
            reply_tx: embed_tx,
        })
        .unwrap();

    // Empty worker_done_rxs triggers immediate coordinator exit -> CoordinatorExitGuard::drop!
    coordinator_loop(
        sched,
        sched_cfg,
        Arc::clone(&shared),
        tok,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        0,
        128,
        None,
    );

    assert!(
        sleep_rx
            .recv_timeout(Duration::from_secs(1))
            .unwrap()
            .is_err()
    );
    assert!(
        wake_rx
            .recv_timeout(Duration::from_secs(1))
            .unwrap()
            .is_err()
    );
    assert!(
        embed_rx
            .recv_timeout(Duration::from_secs(1))
            .unwrap()
            .is_err()
    );

    // Any control pushed AFTER coordinator exit must fail immediately without queueing.
    let (late_tx, _late_rx) = std_mpsc::channel();
    assert!(
        shared
            .push_control_cmd(ControlCmd::Wake { reply_tx: late_tx })
            .is_err()
    );
}

#[test]
fn control_embed_runs_chunked_gpu_hidden_pooling_frees_kv_and_maps_unsupported() {
    for supported in [true, false] {
        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let tok = dummy_tokenizer();
        let sched_cfg = control_test_sched_cfg(); // prefill_chunk=4, hidden_size=4
        let sched = sched_cfg.build(32, 8, 0, 9, 0, 0, 0, 0);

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
                        WorkerCmd::EmbedChunk { step, .. } => {
                            let res = if !supported {
                                WorkerResult::EmbedHidden(None)
                            } else if rank == 0 {
                                // Emit deterministic per-token hidden vectors [3.0, 4.0, 0.0, 0.0]
                                let mut h = Vec::with_capacity(step.num_tokens as usize * 4);
                                for _ in 0..step.num_tokens {
                                    h.extend_from_slice(&[3.0f32, 4.0, 0.0, 0.0]);
                                }
                                WorkerResult::EmbedHidden(Some(h))
                            } else {
                                WorkerResult::EmbedHidden(Some(Vec::new()))
                            };
                            let _ = done_tx.send(Ok(res));
                        }
                        _ => break,
                    }
                }
            }));
        }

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

        let (embed_tx, embed_rx) = std_mpsc::channel();
        // 6 tokens > prefill_chunk(4) exercises multi-chunk hidden accumulation + temp KV cleanup!
        shared
            .push_control_cmd(ControlCmd::Embed {
                token_seqs: vec![vec![1, 2, 3, 4, 5, 6]],
                pooling: PoolingStrategy::Mean,
                dimensions: Some(2),
                reply_tx: embed_tx,
            })
            .unwrap();

        let reply = embed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        if supported {
            let embs = reply.expect("supported runner must return pooled GPU embedding");
            assert_eq!(embs.len(), 1);
            assert_eq!(embs[0].1, 6);
            assert_eq!(embs[0].0.len(), 2);
            // Mean([3, 4, 0, 0]) truncated to dim 2 then L2-normalized => [0.6, 0.8]
            assert!((embs[0].0[0] - 0.6).abs() < 1e-5);
            assert!((embs[0].0[1] - 0.8).abs() < 1e-5);
        } else {
            let err = reply.expect_err("unsupported runner must return Err");
            assert!(
                err.to_string().starts_with("embeddings_unsupported:"),
                "unexpected error prefix: {err}"
            );
        }

        shared.shutdown.store(true, Ordering::SeqCst);
        shared.wake.notify_all();
        coord.join().unwrap();
        for tx in &worker_txs {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        for w in workers {
            w.join().unwrap();
        }
        // Temporary KV blocks must be 100% freed after embedding extraction!
        let st = shared.stats.read().clone();
        assert_eq!(st.kv_blocks_free, st.kv_blocks_total);
    }
}

#[test]
fn p0_4_scheduler_rebuild_requires_gdn_host_offload_before_enabling_hicache() {
    let mut cfg = control_test_sched_cfg();
    cfg.hicache_cpu_gb = 1.0;
    cfg.tp_size = 1;

    // 1. Pure-attention model (has_gdn = false) with kv_host > 0, gdn_host = 0 -> HiCache ON.
    cfg.has_gdn = false;
    let sched_attn = cfg.build(16, 8, 0, 9, 0, 0, 4096, 0);
    assert!(sched_attn.hicache_metrics().l2_max_bytes > 0);

    // 2. Hybrid GDN model WITHOUT GDN host offload (gdn_host == 0) -> HiCache MUST stay OFF!
    cfg.has_gdn = true;
    let sched_hybrid_no_gdn = cfg.build(16, 8, 4, 9, 0, 0, 4096, 0);
    assert_eq!(sched_hybrid_no_gdn.hicache_metrics().l2_max_bytes, 0);

    // 3. Hybrid GDN model WITH GDN host offload (gdn_host > 0) -> HiCache ON.
    let sched_hybrid_ok = cfg.build(16, 8, 4, 9, 0, 0, 4096, 65536);
    assert!(sched_hybrid_ok.hicache_metrics().l2_max_bytes > 0);
}

#[test]
fn p0_5_coordinator_loop_rejects_unadmittable_waiting_without_spinning() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let sched_cfg = control_test_sched_cfg();
    // 0 usable GDN slots makes any enqueued request un-admittable while engine is idle!
    let sched = sched_cfg.build(16, 0, 0, 0, 0, 0, 0, 0);

    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
    let worker = thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            if matches!(cmd, WorkerCmd::Shutdown) {
                break;
            }
            let _ = done_tx.send(Ok(WorkerResult::Synced));
        }
    });

    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    {
        let mut q = shared.incoming.lock();
        q.push(GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: vec![1, 2, 3, 4],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 4,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        });
        shared.has_incoming.store(true, Ordering::Release);
    }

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

    let deadline = Instant::now() + Duration::from_secs(2);
    let out = loop {
        if let Ok(tok_out) = rx.try_recv() {
            break tok_out;
        }
        assert!(
            Instant::now() < deadline,
            "coordinator spun instead of rejecting un-admittable waiting request"
        );
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(out.token_id, -1);
    assert_eq!(
        out.finish_reason,
        Some(crate::request::FinishReason::CapacityExceeded)
    );

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();
}

#[test]
fn p0_8_overlap_lookahead_eos_requeues_released_gdn_slots_to_next_step() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = dummy_tokenizer();
    let mut sched_cfg = control_test_sched_cfg();
    sched_cfg.prefill_chunk = 32;
    sched_cfg.tp_size = 1;
    let sched = sched_cfg.build(64, 16, 0, 17, 0, 0, 0, 0);

    let seen_released = Arc::new(parking_lot::Mutex::new(Vec::<i32>::new()));
    let seen_clone = Arc::clone(&seen_released);
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
    let worker = thread::spawn(move || {
        let mut pending_la: Option<(Vec<i32>, Vec<i32>)> = None;
        let step_fn = |prev: i32, pos: i32| -> i32 {
            if prev == 5 && pos == 4 {
                20
            } else if prev == 20 && pos == 5 {
                21
            } else if prev == 21 && pos == 6 {
                63 // EOS for seq A mid-block while lookahead is in flight!
            } else {
                ((prev + pos) % 50) + 1
            }
        };
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Step(step) => {
                    seen_clone
                        .lock()
                        .extend_from_slice(&step.released_gdn_slots);
                    let n = step.input.num_seqs as usize;
                    let mut sampled = Vec::with_capacity(n);
                    let mut cur_pos = Vec::with_capacity(n);
                    for s in 0..n {
                        let idx = if step.input.is_pure_decode {
                            s
                        } else {
                            step.input.logit_token_indices[s] as usize
                        };
                        let t = step.input.token_ids[idx];
                        let p = step.input.positions[idx];
                        sampled.push(step_fn(t, p));
                        cur_pos.push(p);
                    }
                    let launched = if step.lookahead.is_some() {
                        let next_pos: Vec<i32> = cur_pos.iter().map(|&p| p + 1).collect();
                        let next_out: Vec<i32> = sampled
                            .iter()
                            .zip(&next_pos)
                            .map(|(&t, &p)| step_fn(t, p))
                            .collect();
                        pending_la = Some((next_out, next_pos));
                        true
                    } else {
                        false
                    };
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: sampled,
                        logprobs: None,
                        lookahead_launched: launched,
                    }));
                }
                WorkerCmd::ContinueLookahead { next_lookahead, .. } => {
                    let (cur_out, cur_pos) = pending_la.take().unwrap();
                    let launched = if next_lookahead.is_some() {
                        let next_pos: Vec<i32> = cur_pos.iter().map(|&p| p + 1).collect();
                        let next_out: Vec<i32> = cur_out
                            .iter()
                            .zip(&next_pos)
                            .map(|(&t, &p)| step_fn(t, p))
                            .collect();
                        pending_la = Some((next_out, next_pos));
                        true
                    } else {
                        false
                    };
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: cur_out,
                        logprobs: None,
                        lookahead_launched: launched,
                    }));
                }
                _ => break,
            }
        }
    });

    // Queue Seq A (slot 0, hits EOS during lookahead) and Seq B (slot 1, continues for 9 tokens).
    let (tx_a, mut rx_a) = tokio_mpsc::unbounded_channel();
    let (tx_b, mut rx_b) = tokio_mpsc::unbounded_channel();
    {
        let mut q = shared.incoming.lock();
        for (id, prompt, tx) in [
            (1, vec![1, 2, 3, 4, 5], tx_a),
            (2, vec![7, 8, 9, 10, 11], tx_b),
        ] {
            q.push(GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: prompt,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 9,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                priority: 0,
                cancel: CancellationToken::new(),
                tx,
            });
        }
        shared.has_incoming.store(true, Ordering::Release);
    }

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

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut b_count = 0usize;
    while b_count < 9 && Instant::now() < deadline {
        while rx_a.try_recv().is_ok() {}
        if rx_b.try_recv().is_ok() {
            b_count += 1;
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    assert_eq!(b_count, 9);

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();

    // Seq A's GDN slot (0) MUST have been delivered to the worker on a subsequent WorkerCmd::Step!
    assert!(
        seen_released.lock().contains(&0),
        "released GDN slot 0 from lookahead EOS must be requeued to the next WorkerCmd::Step"
    );
}
