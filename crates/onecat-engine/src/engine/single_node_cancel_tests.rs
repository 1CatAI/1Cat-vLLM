// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for cooperative mid-prefill abort & live in-flight status visibility.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use onecat_plan::ModelFamily;
use tokio::sync::mpsc as tokio_mpsc;

use super::*;
use crate::engine::EngineStats;
use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};

fn test_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn large_prefill_cfg(tp_size: usize) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 4,
        prefill_chunk: 640,
        max_context: 2048,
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

fn push_cancelable_req(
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
        shared.incoming_reqs.store(q.len(), Ordering::Release);
        shared.has_incoming.store(true, Ordering::Release);
    }
    shared.wake.notify_one();
    (cancel, rx)
}

#[test]
fn commit_aborted_step_reclaims_uncommitted_kv_and_preserves_prior_chunks() {
    let cfg = large_prefill_cfg(1);
    let mut sched = cfg.build(128, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();
    assert_eq!(sched.kv_blocks_free(), total_blocks);

    // 1. Abort on Chunk 1 (0 prior chunks): ZERO blocks committed to RadixCache, 100% KV reclaimed.
    let prompt_a: Vec<i32> = (0..1400).map(|i| i % 60).collect();
    let (tx_a, _rx_a) = tokio_mpsc::unbounded_channel();
    let cancel_a = CancellationToken::new();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt_a.clone(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: cancel_a.clone(),
        tx: tx_a,
    });
    let Some(ScheduledWork::Standard(chunk1_aborted)) = sched.schedule_next() else {
        panic!("expected chunk 1 prefill");
    };
    assert_eq!(chunk1_aborted.input.num_tokens, 640);
    assert!(sched.kv_blocks_free() < total_blocks);
    cancel_a.cancel();
    let aborted = sched.commit_aborted_step(&chunk1_aborted);
    assert_eq!(aborted, vec![1]);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), total_blocks);

    // Replaying prompt_a after chunk 1 abort must NOT get a corrupt prefix hit (0 cached tokens).
    let (tx_b, _rx_b) = tokio_mpsc::unbounded_channel();
    let cancel_b = CancellationToken::new();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 2,
        prompt_tokens: prompt_a.clone(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: cancel_b.clone(),
        tx: tx_b,
    });
    let Some(ScheduledWork::Standard(chunk1_ok)) = sched.schedule_next() else {
        panic!("expected chunk 1 replay");
    };
    assert_eq!(chunk1_ok.input.num_tokens, 640);
    assert_eq!(sched.prefix_cache_hit_tokens(), 0);

    // Commit Chunk 1 cleanly -> 640 tokens (40 blocks) are now valid in RadixCache.
    let (cs, _) = sched.commit_step_fast(&chunk1_ok, &[1]);
    assert_eq!(cs.prefill_tokens, 640);

    // Schedule Chunk 2 (tokens 640..1280) and ABORT it mid-layer!
    let Some(ScheduledWork::Standard(chunk2_aborted)) = sched.schedule_next() else {
        panic!("expected chunk 2 prefill");
    };
    assert_eq!(chunk2_aborted.input.num_tokens, 640);
    cancel_b.cancel();
    let aborted2 = sched.commit_aborted_step(&chunk2_aborted);
    assert_eq!(aborted2, vec![2]);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), total_blocks);

    // Replaying prompt_a now MUST hit ONLY the 640 committed tokens from Chunk 1 (never 1280)!
    let (tx_c, _rx_c) = tokio_mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 3,
        prompt_tokens: prompt_a,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx: tx_c,
    });
    let Some(ScheduledWork::Standard(chunk_after_hit)) = sched.schedule_next() else {
        panic!("expected chunk after prefix hit");
    };
    assert_eq!(sched.prefix_cache_hit_tokens(), 640);
    assert_eq!(chunk_after_hit.input.num_tokens, 640);
}

#[test]
fn coordinator_publishes_inflight_prefill_state_and_aborts_tp2_in_lockstep() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = test_tokenizer();
    let sched_cfg = large_prefill_cfg(2);
    let sched = sched_cfg.build(128, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();

    let step_entered = Arc::new(AtomicBool::new(false));
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();

    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        let entered = Arc::clone(&step_entered);
        workers.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Step(step) => {
                        if let Some(ref gate) = step.cancel_gate {
                            if rank == 0 {
                                entered.store(true, Ordering::Release);
                            }
                            let mut aborted = false;
                            for layer in 0..40usize {
                                if gate.checkpoint_lockstep(rank, layer) {
                                    aborted = true;
                                    break;
                                }
                                thread::sleep(Duration::from_millis(5));
                            }
                            let reply = if aborted {
                                WorkerResult::Aborted
                            } else {
                                WorkerResult::Tokens {
                                    tokens: if rank == 0 {
                                        vec![7; step.input.num_seqs as usize]
                                    } else {
                                        Vec::new()
                                    },
                                    logprobs: None,
                                    lookahead_launched: false,
                                }
                            };
                            if done_tx.send(Ok(reply)).is_err() {
                                break;
                            }
                        } else {
                            let reply = WorkerResult::Tokens {
                                tokens: if rank == 0 {
                                    vec![42; step.input.num_seqs as usize]
                                } else {
                                    Vec::new()
                                },
                                logprobs: None,
                                lookahead_launched: false,
                            };
                            if done_tx.send(Ok(reply)).is_err() {
                                break;
                            }
                        }
                    }
                    WorkerCmd::Shutdown => break,
                    _ => unreachable!(),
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
            vec![],
            0,
            2048,
            None,
        );
    });

    // 1. Submit a 1400-token long prompt (first chunk = 640 >= CANCEL_PACER_MIN_TOKENS).
    let long_prompt: Vec<i32> = (0..1400).map(|i| i % 60).collect();
    let (long_cancel, _long_rx) = push_cancelable_req(&shared, 100, long_prompt, 8);

    // Wait until mock workers are actively inside the prefill layer loop.
    let deadline = Instant::now() + Duration::from_secs(3);
    while !step_entered.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(step_entered.load(Ordering::Acquire));

    // 2. Verify live visibility WHILE the 640-token prefill step is STILL in flight on GPU!
    let mut mid_stats = shared.stats.read().clone();
    mid_stats.gpu_step_tokens = shared.gpu_step_tokens.load(Ordering::Acquire);
    mid_stats.gpu_step_in_flight = mid_stats.gpu_step_tokens > 0;
    assert_eq!(
        mid_stats.running_reqs, 1,
        "running_reqs must be 1 mid-prefill"
    );
    assert!(
        mid_stats.kv_blocks_free < total_blocks,
        "kv_blocks_free must reflect allocated prefill blocks mid-step"
    );
    assert!(mid_stats.gpu_step_in_flight);
    assert_eq!(mid_stats.gpu_step_tokens, 640);

    // 3. Queue a short request BEFORE cancelling -> `incoming_reqs` reflects it immediately.
    let (_short_cancel, mut short_rx) = push_cancelable_req(&shared, 101, vec![1, 2, 3, 4], 1);
    assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 1);

    // 4. Cancel the long prompt -> mock TP2 workers abort in lockstep within ~5 ms!
    let t_cancel = Instant::now();
    long_cancel.cancel();

    let short_out = loop {
        if let Ok(tok_out) = short_rx.try_recv() {
            break tok_out;
        }
        assert!(
            t_cancel.elapsed() < Duration::from_secs(2),
            "short request timed out waiting for aborted prefill"
        );
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(short_out.token_id, 42);
    assert_eq!(short_out.finish_reason, Some(FinishReason::Length));

    // 5. After short request completes, verify idle stats: 0 running, 0 waiting, 100% KV free,
    //    gpu_step_tokens == 0, AND total_prompt_tokens counts ONLY the 4-token short request (not 640!).
    let settle_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let st = shared.stats.read().clone();
        if st.running_reqs == 0 && st.waiting_reqs == 0 && st.kv_blocks_free == total_blocks {
            assert_eq!(st.total_prompt_tokens, 4);
            assert_eq!(shared.gpu_step_tokens.load(Ordering::Acquire), 0);
            assert_eq!(shared.incoming_reqs.load(Ordering::Acquire), 0);
            break;
        }
        assert!(
            Instant::now() < settle_deadline,
            "stats did not settle idle"
        );
        thread::sleep(Duration::from_millis(2));
    }

    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    for tx in worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    coord.join().expect("coordinator join");
    for w in workers {
        w.join().expect("worker join");
    }
}

#[test]
fn rsi_0028_immediate_same_prefix_and_modified_suffix_retry_adopts_chunk_with_isolation() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = test_tokenizer();
    let sched_cfg = large_prefill_cfg(1);
    let sched = sched_cfg.build(256, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();

    let step_entered = Arc::new(AtomicBool::new(false));
    let aborted_steps = Arc::new(AtomicUsize::new(0));
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();

    let entered_c = Arc::clone(&step_entered);
    let aborted_c = Arc::clone(&aborted_steps);
    let worker = thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Step(step) => {
                    if let Some(ref gate) = step.cancel_gate {
                        entered_c.store(true, Ordering::Release);
                        let mut aborted = false;
                        for layer in 0..35usize {
                            if gate.checkpoint_lockstep(0, layer) {
                                aborted = true;
                                break;
                            }
                            thread::sleep(Duration::from_millis(2));
                        }
                        if aborted {
                            aborted_c.fetch_add(1, Ordering::Relaxed);
                            let _ = done_tx.send(Ok(WorkerResult::Aborted));
                            continue;
                        }
                    }
                    // Echo the last prompt token of each sequence so modified suffixes return distinct answers!
                    let tokens: Vec<i32> = step
                        .input
                        .logit_token_indices
                        .iter()
                        .map(|&idx| step.input.token_ids[idx as usize])
                        .collect();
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
                WorkerCmd::Shutdown => break,
                _ => unreachable!(),
            }
        }
    });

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
            vec![1, 2, 4],
            vec![],
            0,
            2048,
            None,
        );
    });

    // Req 1: 1400-token prompt ending with token 11.
    let mut prompt_1: Vec<i32> = (0..1400).map(|i| (i % 50) + 1).collect();
    prompt_1[1399] = 11;
    let (cancel_1, mut rx_1) = push_cancelable_req(&shared, 1, prompt_1.clone(), 1);

    let deadline = Instant::now() + Duration::from_secs(3);
    while !step_entered.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(step_entered.load(Ordering::Acquire));

    // Cancel Req 1 mid-Chunk 1 and resend same 640-token prefix with a MODIFIED suffix (ends with 29) 5 ms later!
    cancel_1.cancel();
    thread::sleep(Duration::from_millis(5));
    let mut prompt_2 = prompt_1;
    prompt_2[900] = 55;
    prompt_2[1399] = 29;
    let (_cancel_2, mut rx_2) = push_cancelable_req(&shared, 2, prompt_2, 1);

    let out_2 = loop {
        if let Ok(tok_out) = rx_2.try_recv() {
            break tok_out;
        }
        assert!(
            Instant::now() < deadline,
            "adopted retry timed out waiting for completion"
        );
        thread::sleep(Duration::from_millis(1));
    };

    // Chunk 1 MUST have been adopted (0 aborts), Req 2 gets exact 640 cached tokens and its NEW suffix token 29!
    assert_eq!(aborted_steps.load(Ordering::Relaxed), 0);
    assert_eq!(out_2.token_id, 29);
    assert_eq!(out_2.cached_tokens, 640);
    assert_eq!(out_2.finish_reason, Some(FinishReason::Length));
    // Cancelled Req 1 receives ZERO stray tokens!
    assert!(rx_1.try_recv().is_err());

    let settle = Instant::now() + Duration::from_secs(2);
    loop {
        let st = shared.stats.read().clone();
        if st.running_reqs == 0 && st.waiting_reqs == 0 && st.kv_blocks_free == total_blocks {
            assert_eq!(st.prefix_cache_hit_tokens, 640);
            break;
        }
        assert!(Instant::now() < settle, "stats did not settle idle");
        thread::sleep(Duration::from_millis(2));
    }

    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    coord.join().expect("coordinator join");
    worker.join().expect("worker join");
}

#[test]
fn rsi_0028_unrelated_short_with_shared_header_abandon_and_double_cancel_all_abort() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = test_tokenizer();
    let sched_cfg = large_prefill_cfg(1);
    let sched = sched_cfg.build(256, 8, 0, 9, 0, 0, 0, 0);
    let total_blocks = sched.kv_blocks_total();

    let step_entered = Arc::new(AtomicUsize::new(0));
    let aborted_steps = Arc::new(AtomicUsize::new(0));
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();

    let entered_c = Arc::clone(&step_entered);
    let aborted_c = Arc::clone(&aborted_steps);
    let worker = thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::Step(step) => {
                    if let Some(ref gate) = step.cancel_gate {
                        entered_c.fetch_add(1, Ordering::Release);
                        let mut aborted = false;
                        for layer in 0..80usize {
                            if gate.checkpoint_lockstep(0, layer) {
                                aborted = true;
                                break;
                            }
                            thread::sleep(Duration::from_millis(3));
                        }
                        if aborted {
                            aborted_c.fetch_add(1, Ordering::Relaxed);
                            let _ = done_tx.send(Ok(WorkerResult::Aborted));
                            continue;
                        }
                    }
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: vec![42; step.input.num_seqs as usize],
                        logprobs: None,
                        lookahead_launched: false,
                    }));
                }
                WorkerCmd::Shutdown => break,
                _ => unreachable!(),
            }
        }
    });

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
            vec![1, 2, 4],
            vec![],
            0,
            2048,
            None,
        );
    });

    let wait_entered = |target: usize| {
        let dl = Instant::now() + Duration::from_secs(3);
        while step_entered.load(Ordering::Acquire) < target && Instant::now() < dl {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(step_entered.load(Ordering::Acquire) >= target);
    };
    let wait_aborts = |target: usize| {
        let dl = Instant::now() + Duration::from_secs(3);
        while aborted_steps.load(Ordering::Acquire) < target && Instant::now() < dl {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(aborted_steps.load(Ordering::Acquire), target);
    };

    // Case A: Unrelated short prompt sharing a 32-token system header triggers IMMEDIATE abort!
    let long_a: Vec<i32> = (0..1400).map(|i| (i % 50) + 1).collect();
    let (cancel_a, _rx_a) = push_cancelable_req(&shared, 10, long_a.clone(), 4);
    wait_entered(1);
    cancel_a.cancel();
    let mut short_shared_header = long_a[..32].to_vec();
    short_shared_header.extend_from_slice(&[55, 56, 57, 58]);
    let (_cancel_s, mut rx_s) = push_cancelable_req(&shared, 11, short_shared_header, 1);
    let dl = Instant::now() + Duration::from_secs(2);
    let s_out = loop {
        if let Ok(tok_out) = rx_s.try_recv() {
            break tok_out;
        }
        assert!(Instant::now() < dl, "short request waited too long");
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(s_out.token_id, 42);
    assert_eq!(s_out.cached_tokens, 0);
    wait_aborts(1);

    // Case B: Pure client abandon (no resend) aborts after reconnect grace and frees 100% KV!
    let long_b: Vec<i32> = (0..1400).map(|i| ((i + 7) % 50) + 1).collect();
    let (cancel_b, _rx_b) = push_cancelable_req(&shared, 12, long_b, 4);
    wait_entered(2);
    cancel_b.cancel();
    wait_aborts(2);

    // Case C: Double cancel (Req 13 cancelled -> Req 14 identical retry adopts -> Req 14 ALSO cancelled) aborts!
    let long_c: Vec<i32> = (0..1400).map(|i| ((i + 13) % 50) + 1).collect();
    let (cancel_c1, _rx_c1) = push_cancelable_req(&shared, 13, long_c.clone(), 4);
    wait_entered(3);
    cancel_c1.cancel();
    thread::sleep(Duration::from_millis(5));
    let (cancel_c2, _rx_c2) = push_cancelable_req(&shared, 14, long_c, 4);
    thread::sleep(Duration::from_millis(10));
    cancel_c2.cancel();
    wait_aborts(3);

    let settle = Instant::now() + Duration::from_secs(2);
    loop {
        let st = shared.stats.read().clone();
        if st.running_reqs == 0 && st.waiting_reqs == 0 && st.kv_blocks_free == total_blocks {
            assert_eq!(st.prefix_cache_hit_tokens, 0);
            break;
        }
        assert!(Instant::now() < settle, "stats did not settle idle");
        thread::sleep(Duration::from_millis(2));
    }

    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    coord.join().expect("coordinator join");
    worker.join().expect("worker join");
}

#[test]
fn rsi_0028_hybrid_gdn_adoption_requires_planned_checkpoint() {
    let mut cfg = large_prefill_cfg(1);
    cfg.has_gdn = true;
    let mut sched = cfg.build(256, 8, 4, 9, 0, 0, 0, 0);

    let prompt: Vec<i32> = (0..1400).map(|i| (i % 50) + 1).collect();
    let (tx1, _rx1) = tokio_mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt.clone(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx: tx1,
    });
    let ScheduledWork::Standard(mut step) = sched.schedule_next().unwrap() else {
        panic!("expected hybrid prefill step");
    };
    let (tx2, _rx2) = tokio_mpsc::unbounded_channel();
    let retry = GenerateRequest {
        lora_adapter: None,
        id: 2,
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
        priority: 0,
        cancel: CancellationToken::new(),
        tx: tx2,
    };

    // With no planned GDN checkpoint on this chunk, hybrid model MUST NOT adopt (has_reusable == false).
    step.pending_gdn_saves.clear();
    let (reusable, adopter, unrelated) =
        sched.classify_inflight_prefill_waiters(&step, std::slice::from_ref(&retry));
    assert_eq!((reusable, adopter, unrelated), (false, false, true));

    // With a planned GDN checkpoint at the chunk end, identical retry adopts cleanly.
    let end_len = step.input.seq_lens[0] as usize;
    step.pending_gdn_saves.push((
        1,
        end_len,
        9,
        0xDEAD_BEEF,
        onecat_kv::CheckpointTier::Endpoint,
    ));
    let (reusable2, adopter2, unrelated2) =
        sched.classify_inflight_prefill_waiters(&step, std::slice::from_ref(&retry));
    assert_eq!((reusable2, adopter2, unrelated2), (true, true, false));
}
