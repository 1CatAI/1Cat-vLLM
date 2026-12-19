// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for predictive MTP wake pacing, block-table recycling, and sync elision.

use std::sync::atomic::AtomicUsize;
use std::thread;

use onecat_models::MtpRoundInput;
use onecat_plan::ModelFamily;
use parking_lot::Mutex;
use tokio::sync::mpsc as tokio_mpsc;

use crate::request::{CancellationToken, FinishReason, GenerateRequest, SamplingParams};

use super::super::single_node::coordinator_loop;
use super::super::types::EngineStats;
use super::*;

fn test_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

fn test_mtp_sched_cfg() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 4,
        max_concurrency: 4,
        prefill_chunk: 64,
        max_context: 128,
        vocab_size: 64,
        hidden_size: 8,
        allow_prefix_reuse_base: false,
        has_gdn: false,
        model_family: ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 1,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

fn push_greedy_req(
    shared: &SharedState,
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    let mut inc = shared.incoming.lock();
    inc.push(GenerateRequest {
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
    shared.incoming_reqs.store(inc.len(), Ordering::Release);
    shared.wake.notify_all();
    rx
}

fn collect_n(
    rx: &mut tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    n: usize,
) -> Vec<(i32, Option<FinishReason>)> {
    let mut out = Vec::with_capacity(n);
    let deadline = Instant::now() + Duration::from_secs(5);
    while out.len() < n && Instant::now() < deadline {
        if let Ok(t) = rx.try_recv() {
            out.push((t.token_id, t.finish_reason));
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    out
}

#[test]
fn round_wake_pacer_learns_snaps_and_wakes_immediately_on_early_arrival() {
    let mut pacer = RoundWakePacer::default();
    pacer.observe(7_000.0);
    pacer.observe(7_000.0);
    assert!(pacer.samples == 2 && (pacer.ema_us - 7_000.0).abs() < 1e-6);
    pacer.observe(14_000.0);
    assert!((pacer.ema_us - 14_000.0).abs() < 1e-6);

    let (tx, rx) = std_mpsc::channel::<i32>();
    let sender = thread::spawn(move || {
        thread::sleep(Duration::from_millis(2));
        let _ = tx.send(99);
    });
    let t0 = Instant::now();
    assert_eq!(pacer.recv_paced(&rx, 0, false).unwrap(), 99);
    assert!(t0.elapsed() < Duration::from_millis(10));
    sender.join().unwrap();

    pacer.reset();
    assert_eq!(pacer.samples, 0);
}

#[test]
fn mtp_round_dispatch_drop_recycles_large_block_table_once_last_arc_drops() {
    let pool: BtRecyclePool = Arc::new(Mutex::new(Vec::new()));
    let disp = Arc::new(MtpRoundDispatch {
        round: MtpRoundInput {
            num_seqs: 1,
            mtp_steps: 4,
            last_accepted_tokens: vec![1],
            base_kv_lens: vec![131_072],
            verify_slot_mapping: vec![0; 5],
            block_table: vec![7i32; 8_192],
            max_blocks_per_seq: 8_192,
            max_kv_len: 131_077,
            state_slots: vec![0],
            out_state_slots: vec![1; 5],
            mtp_seq_slots: vec![0],
            materialize_logits: false,
            sampled_topk_only: false,
            rope_pos_deltas: Vec::new(),
            external_drafts: Vec::new(),
            draft_sampling: Vec::new(),
        },
        bucket: Some(1),
        sampling: Vec::new(),
        penalty_csr: None,
        token_masks: Vec::new(),
        all_pure_greedy: true,
        seeds: Vec::new(),
        released_gdn_slots: Vec::new(),
        hicache_evict_ops: Vec::new(),
        hicache_prefetch_ops: Vec::new(),
        use_restricted_stream: false,
        record_gpu_timing: false,
        prev_sync: None,
        bt_recycle: Some(Arc::clone(&pool)),
    });
    let clone = Arc::clone(&disp);
    drop(disp);
    assert!(pool.lock().is_empty());
    drop(clone);
    let q = pool.lock();
    assert_eq!(q.len(), 1);
    assert!(q[0].is_empty() && q[0].capacity() >= 8_192);
}

#[test]
fn overlapped_mtp_sync_elides_sync_cmd_and_piggybacks_on_next_round() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = test_tokenizer();
    let sched_cfg = test_mtp_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);
    let sync_cmds = Arc::new(AtomicUsize::new(0));
    let piggybacked = Arc::new(AtomicUsize::new(0));
    let sync_cmds_w = Arc::clone(&sync_cmds);
    let piggybacked_w = Arc::clone(&piggybacked);
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();

    let worker = thread::spawn(move || {
        let mut pacer = WorkerCmdPacer::new(false);
        while let Ok(cmd) = pacer.recv(&cmd_rx) {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Step(step) => {
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: vec![11; step.input.num_seqs as usize],
                        logprobs: None,
                        lookahead_launched: false,
                    }));
                }
                WorkerCmd::MtpRound(dispatch) => {
                    if let Some(ref ps) = dispatch.prev_sync {
                        assert_eq!(ps.accept_indices, vec![2]);
                        assert_eq!(ps.mtp_seq_slots, vec![0]);
                        piggybacked_w.fetch_add(1, Ordering::AcqRel);
                    }
                    let b = dispatch.round.num_seqs as usize;
                    drop(dispatch);
                    let _ = done_tx.send(Ok(WorkerResult::MtpRound {
                        drafts: (0..b).flat_map(|_| [20, 21]).collect(),
                        verify: (0..b).flat_map(|_| [20, 21, 22]).collect(),
                        accepted_counts: None,
                        logprobs: None,
                        gpu_timing: None,
                        sync_launched_in_round: true,
                    }));
                }
                WorkerCmd::MtpSync { .. } => {
                    sync_cmds_w.fetch_add(1, Ordering::AcqRel);
                    let _ = done_tx.send(Ok(WorkerResult::Synced));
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

    let mut rx = push_greedy_req(&shared, 1, vec![1, 2, 3, 4], 6);
    assert_eq!(
        collect_n(&mut rx, 6),
        vec![
            (11, None),
            (20, None),
            (21, None),
            (22, None),
            (20, None),
            (21, Some(FinishReason::Length)),
        ]
    );
    assert_eq!(sync_cmds.load(Ordering::Acquire), 0);
    assert_eq!(piggybacked.load(Ordering::Acquire), 1);

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();
}

#[test]
fn deferred_mtp_sync_flushes_before_standard_prefill_on_mid_decode_arrival() {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let tok = test_tokenizer();
    let sched_cfg = test_mtp_sched_cfg();
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, 0, 0);
    let cmd_log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let rx2_slot = Arc::new(Mutex::new(None));
    let cmd_log_w = Arc::clone(&cmd_log);
    let rx2_slot_w = Arc::clone(&rx2_slot);
    let shared_w = Arc::clone(&shared);
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();

    let worker = thread::spawn(move || {
        let mut mtp_rounds = 0usize;
        let mut pacer = WorkerCmdPacer::new(false);
        while let Ok(cmd) = pacer.recv(&cmd_rx) {
            match cmd {
                WorkerCmd::Shutdown => break,
                WorkerCmd::Step(step) => {
                    cmd_log_w.lock().push("Step");
                    let _ = done_tx.send(Ok(WorkerResult::Tokens {
                        tokens: vec![11; step.input.num_seqs as usize],
                        logprobs: None,
                        lookahead_launched: false,
                    }));
                }
                WorkerCmd::MtpRound(dispatch) => {
                    cmd_log_w.lock().push("MtpRound");
                    assert!(dispatch.prev_sync.is_none());
                    let b = dispatch.round.num_seqs as usize;
                    drop(dispatch);
                    mtp_rounds += 1;
                    if mtp_rounds == 1 {
                        // Inject req 2 strictly before replying so Phase A admits it into Standard prefill.
                        let rx2 = push_greedy_req(&shared_w, 2, vec![5, 6, 7, 8], 4);
                        *rx2_slot_w.lock() = Some(rx2);
                    }
                    let _ = done_tx.send(Ok(WorkerResult::MtpRound {
                        drafts: (0..b).flat_map(|_| [20, 21]).collect(),
                        verify: (0..b).flat_map(|_| [20, 21, 22]).collect(),
                        accepted_counts: None,
                        logprobs: None,
                        gpu_timing: None,
                        sync_launched_in_round: true,
                    }));
                }
                WorkerCmd::MtpSync { .. } => {
                    cmd_log_w.lock().push("MtpSync");
                    let _ = done_tx.send(Ok(WorkerResult::Synced));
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

    let mut rx1 = push_greedy_req(&shared, 1, vec![1, 2, 3, 4], 6);
    assert_eq!(collect_n(&mut rx1, 6).len(), 6);
    let mut rx2 = rx2_slot.lock().take().unwrap();
    assert_eq!(
        collect_n(&mut rx2, 4),
        vec![
            (11, None),
            (20, None),
            (21, None),
            (22, Some(FinishReason::Length)),
        ]
    );
    assert_eq!(
        cmd_log.lock().as_slice(),
        &["Step", "MtpRound", "MtpSync", "Step", "MtpRound"]
    );

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    coord.join().unwrap();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    worker.join().unwrap();
}

#[test]
fn intersect_captured_spec_ks_keeps_the_wide_suffix_tier_only_when_every_rank_has_it() {
    use super::super::types::intersect_captured_spec_ks;

    let mut r0 = super::super::single_node::tests::mock_wake_report(0);
    let mut r1 = super::super::single_node::tests::mock_wake_report(1);
    r0.captured_spec_ks = vec![(1, vec![15, 7, 3]), (2, vec![15, 7]), (4, vec![16, 7])];
    r1.captured_spec_ks = vec![(1, vec![15, 7, 3]), (2, vec![7]), (4, vec![16, 7])];
    // 15 (the Stage 2 ceiling) survives where both ranks captured it; 16 exceeds the ceiling.
    assert_eq!(
        intersect_captured_spec_ks(&[r0, r1], 7),
        vec![(1, vec![15, 7, 3]), (2, vec![7]), (4, vec![7])]
    );
}
