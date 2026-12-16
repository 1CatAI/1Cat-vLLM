// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 1A+ref integration gate (legacy vs candidate).
//
// Narrow integration harness (NOT a new inference framework): it reuses the
// engine's own StepInput / ModelRunner / GraphCache path to feed the SAME fixed
// continuation to the legacy loop-blend and the batched reference blend, and
// asserts bitwise parity plus the 1A batching/fallback boundary.
//
// Gated on ONECAT_INKLING_TEST_PACK pointing at a 1cat-v2 pack dir, e.g.
//   ONECAT_INKLING_TEST_PACK=/mnt/shared/v100-llm-models/1cat-v2-packs/inkling2-mini-nvfp4-tp2
// Skipped (Ok) when unset, like the DeepSeek hardware tests. Captures are also
// written under ONECAT_INKLING_TEST_OUT (default: temp dir) for the release report.
//
// Blend mode is read inside Inkling2Rank::new, so the two arms are compared by
// running each arm in a FRESH child test process (no in-process env mutation —
// onecat-models is hygiene-forbidden from `unsafe`):
//   arm "legacy": ONECAT_INKLING2_BATCH_ALL_MESSAGES=0 + LOOP_BLEND_MODE=legacy
//   arm "ref":    ONECAT_INKLING2_BATCH_ALL_MESSAGES=1 + LOOP_BLEND_MODE=ref
// Each child runs a TP=2 session pair, executes the eager continuation (incl.
// the T=16 batched / T=17 fallback boundaries) plus a captured bucket-1
// pure-decode CUDA Graph replayed with varied seq_lens / physical page IDs, and
// writes per-step logits / hidden / greedy-ID captures to files. The parent
// process compares the captures bitwise and asserts the 1A branch state.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DevicePtr, GraphCache, Session, probe_all_devices};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, OnecwHeader, WeightArena};

use crate::blocks::read_fp16_hidden_f32;
use crate::{ModelRunner, StepInput};

use super::Inkling2Rank;
use super::attn_res::should_batch_pass_messages;
use super::loop_blend_mode::LoopBlendMode;

#[path = "integration_tests_captures.rs"]
mod captures;
use captures::{dump_arm_captures, parse_manifest, read_bin, spawn_arm_child};

/// KV block size assumed by the fixed continuation (EngineConfig default).
const BLOCK_SIZE: i32 = 16;
/// CUDA Graph key for the bucket-1 pure-decode graph captured by this harness.
const DECODE_GRAPH_KEY: u64 = 0x40001;
/// Child-mode marker: the child test runs only when this is set to "1".
const ARM_MARKER_ENV: &str = "ONECAT_INKLING_TEST_ARM";
/// Arm name used for capture-file naming (set by the parent per child).
const ARM_NAME_ENV: &str = "ONECAT_INKLING_TEST_ARM_NAME";

/// One captured step result for parity comparison.
#[derive(Default, Clone)]
struct StepCapture {
    num_tokens: i32,
    /// FP16 logits bits `[num_rows, vocab_local]` (sharded head) or
    /// `[num_rows, vocab_size]` (unsharded head, rank 0 only; empty elsewhere).
    logits_u16: Vec<u16>,
    /// Final hidden state bits (`f32::to_bits` of the FP16 readback)
    /// `[num_tokens, hidden_size]`; rank 0 only.
    hidden_bits: Vec<u32>,
    /// Greedy token IDs for this step (rank 0; replicated when the head is sharded).
    greedy_ids: Vec<i32>,
    /// True when the step ran through a launched CUDA Graph (replay phase only).
    via_graph: bool,
}

/// Per-rank result of one arm (legacy or ref).
struct ArmCapture {
    rank: usize,
    /// Blend mode resolved by `Inkling2Rank::new` from the process env.
    blend_mode: LoopBlendMode,
    /// Observed `d_pass_messages_f32` cap (0 = per-visit fallback only).
    pass_messages_cap: i32,
    /// Loop core layer count (`core_end - core_start`).
    num_core_layers: usize,
    /// Bank stacks available for batched mixing (`d_bank.len() / block_stride`).
    bank_stacks: usize,
    /// Eager-phase captures (fixed continuation).
    eager: Vec<StepCapture>,
    /// Graph-phase captures (bucket-1 decode replays).
    graph: Vec<StepCapture>,
}

fn pack_root() -> Option<PathBuf> {
    std::env::var("ONECAT_INKLING_TEST_PACK")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn capture_out_dir() -> PathBuf {
    std::env::var("ONECAT_INKLING_TEST_OUT")
        .ok()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("onecat-inkling-parity-{}", std::process::id()))
        })
}

/// Builds one self-consistent single-sequence step. `slot_mapping` is derived
/// from `positions` + `block_table` exactly like the engine's KV pool layout
/// (slot = block * BLOCK_SIZE + offset), so every logical position maps to a
/// physical slot written by an earlier (or this) step.
fn make_step(
    tokens: &[i32],
    pos_start: i32,
    seq_len: i32,
    block_table: Vec<i32>,
    state_slot: i32,
    reset: bool,
    is_pure_decode: bool,
) -> StepInput {
    let n = tokens.len();
    let positions: Vec<i32> = (pos_start..(pos_start + n as i32)).collect();
    let slot_mapping: Vec<i32> = positions
        .iter()
        .map(|&p| {
            let blk = block_table[(p / BLOCK_SIZE) as usize];
            blk * BLOCK_SIZE + p % BLOCK_SIZE
        })
        .collect();
    let max_bps = block_table.len() as i32;
    StepInput {
        token_ids: tokens.to_vec(),
        positions,
        slot_mapping,
        block_table,
        max_blocks_per_seq: max_bps,
        seq_lens: vec![seq_len],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![state_slot],
        reset_state_slots: if reset { vec![state_slot] } else { Vec::new() },
        logit_token_indices: vec![(n - 1) as i32],
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: if is_pure_decode { 1 } else { n as i32 },
        max_kv_len: seq_len,
        is_pure_decode,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

/// The fixed continuation fed to BOTH arms. Sequence lengths and physical page
/// IDs are deliberately varied so a graph replay that silently reused stale
/// metadata would diverge. num_tokens=16 exercises the 1A batched path (cap=16);
/// a 17-token step exercises the per-visit fallback.
fn fixed_continuation() -> Vec<StepInput> {
    let mut steps: Vec<StepInput> = Vec::new();
    // Seq A on state slot 0 / page 0: prefill 8, decode 1, prefill chunk 6, decode 1.
    steps.push(make_step(
        &(1000..1008).collect::<Vec<i32>>(),
        0,
        8,
        vec![0],
        0,
        true,
        false,
    ));
    steps.push(make_step(&[1008], 8, 9, vec![0], 0, false, true));
    steps.push(make_step(
        &(1009..1015).collect::<Vec<i32>>(),
        9,
        15,
        vec![0],
        0,
        false,
        false,
    ));
    steps.push(make_step(&[1015], 15, 16, vec![0], 0, false, true));
    // Seq B (T=16, 1A batched boundary): fresh sequence on state slot 1 / page 1.
    steps.push(make_step(
        &(2000..2016).collect::<Vec<i32>>(),
        0,
        16,
        vec![1],
        1,
        true,
        false,
    ));
    // Seq C (T=17, 1A fallback boundary): fresh sequence on state slot 2 / pages 2-3.
    steps.push(make_step(
        &(3000..3017).collect::<Vec<i32>>(),
        0,
        17,
        vec![2, 3],
        2,
        true,
        false,
    ));
    steps
}

/// Bucket-1 decode replays: continuation of Seq A (state slot 0, now 16 tokens
/// on page 0). seq_lens (17/18/19) and the fresh physical page 4 vary between
/// replays; every KV slot read was written earlier in the same arm.
fn graph_replay_steps() -> Vec<StepInput> {
    let mut steps: Vec<StepInput> = Vec::new();
    for (i, &(pos, seq_len)) in [(16, 17), (17, 18), (18, 19)].iter().enumerate() {
        steps.push(make_step(
            &[4000 + i as i32],
            pos,
            seq_len,
            vec![0, 4],
            0,
            false,
            true,
        ));
    }
    steps
}

/// Runs the full phase sequence for one rank under the current process env and
/// captures per-step logits / hidden / greedy IDs.
#[allow(clippy::too_many_arguments)]
fn run_arm(
    sess: &Session,
    comm: &Comm,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    pack_path: &Path,
    rank: usize,
    tp: usize,
    barrier: &Barrier,
    load_opts: &LoadOptions,
) -> Result<ArmCapture> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    eprintln!(
        "[arm rank{rank}] loading weights from {}",
        pack_path.display()
    );
    let arena = WeightArena::load_rank(sess, Some(comm), pack_path, rank, tp, load_opts)?;
    let mut runner = Inkling2Rank::new(sess, arena, model_cfg, plan, rank)?;
    eprintln!(
        "[arm rank{rank}] rank ready blend={:?} hidden={} vocab={}",
        runner.loop_blend_mode, runner.hidden_size, runner.vocab_size
    );

    // Observe the rank-level branch state selected by the arm env.
    let stack = runner.attn_res_stack.as_ref();
    let pass_messages_cap = stack.map_or(0, |s| s.pass_messages_max_tokens);
    let bank_stacks = stack.map_or(0, |s| s.d_bank.len() / s.block_stride_bytes.max(1));
    let num_core_layers = runner
        .loop_cfg
        .as_ref()
        .map_or(0, |lc| lc.core_end.saturating_sub(lc.core_start));
    let blend_mode = runner.loop_blend_mode;

    // Logits row width: local shard when vocab-sharded, full padded vocab otherwise.
    let logits_rows = if runner.lm_head.is_sharded() {
        runner.lm_head.vocab_local as usize
    } else {
        runner.vocab_size as usize
    };
    // Device buffer for greedy IDs (greedy_argmax_prepared writes DEVICE memory).
    let d_greedy = sess.alloc_buffer(16 * std::mem::size_of::<i32>())?;

    // ---- eager phase -------------------------------------------------------
    let mut eager = Vec::new();
    for (idx, step) in fixed_continuation().into_iter().enumerate() {
        eprintln!(
            "[arm rank{rank}] eager {idx} tokens={} seqs={}",
            step.num_tokens, step.num_seqs
        );
        runner.prepare_step(sess, &step, stream)?;
        let ptr = runner.forward_prepared(
            sess,
            Some(comm),
            step.forward_dims(),
            Some(&step.logit_token_indices),
            stream,
        )?;
        let mut cap = StepCapture {
            num_tokens: step.num_tokens,
            ..Default::default()
        };
        if !ptr.is_null() {
            cap.logits_u16 = ops_mem::read_device_vec(
                DevicePtr::from_raw(ptr),
                step.num_seqs as usize * logits_rows,
                stream,
            )?;
        }
        // Sharded-vocab greedy is a TP COLLECTIVE (all_gather of the per-rank
        // top-1 vals/ids). Every rank must enter it or the collective spins
        // forever; only rank0 needs the host copy.
        runner.greedy_argmax_prepared(
            Some(comm),
            step.num_seqs,
            d_greedy.as_mut_ptr() as *mut i32,
            stream,
        )?;
        if rank == 0 {
            let hidden = read_fp16_hidden_f32(
                &runner.d_hidden,
                step.num_tokens as usize,
                runner.hidden_size as usize,
                rank,
                stream,
            )?;
            cap.hidden_bits = hidden.iter().map(|&v| v.to_bits()).collect();
            let mut ids = vec![0i32; step.num_seqs as usize];
            d_greedy.copy_to_host_slice(&mut ids, stream)?;
            ops_mem::stream_sync(stream)?;
            cap.greedy_ids = ids;
        }
        eager.push(cap);
    }

    // ---- graph phase: bucket-1 pure-decode CUDA Graph -----------------------
    let graphs = GraphCache::new(sess)?;
    let dims = runner.prepare_graph_capture(sess, 1, stream)?;
    // Warmup (eager) so capture sees initialized kernels; lockstep across ranks.
    runner.forward_prepared(sess, Some(comm), dims, None, stream)?;
    ops_mem::stream_sync(stream)?;
    barrier.wait();
    graphs.begin_capture(stream)?;
    runner.forward_prepared(sess, Some(comm), dims, None, stream)?;
    graphs.end_capture(DECODE_GRAPH_KEY, stream)?;
    barrier.wait();
    assert!(
        graphs.has(DECODE_GRAPH_KEY),
        "decode graph key must exist after capture"
    );

    let mut graph = Vec::new();
    for (idx, step) in graph_replay_steps().into_iter().enumerate() {
        eprintln!(
            "[arm rank{rank}] graph replay {idx} tokens={}",
            step.num_tokens
        );
        runner.prepare_graph_replay(sess, &step, 1, stream)?;
        graphs.launch(DECODE_GRAPH_KEY, stream)?;
        ops_mem::stream_sync(stream)?;
        let mut cap = StepCapture {
            num_tokens: step.num_tokens,
            via_graph: true,
            ..Default::default()
        };
        let ptr = runner.logits_ptr();
        if !ptr.is_null() {
            cap.logits_u16 = ops_mem::read_device_vec(
                DevicePtr::from_raw(ptr),
                step.num_seqs as usize * logits_rows,
                stream,
            )?;
        }
        // Same TP collective as the eager path: both ranks participate.
        runner.greedy_argmax_prepared(
            Some(comm),
            step.num_seqs,
            d_greedy.as_mut_ptr() as *mut i32,
            stream,
        )?;
        if rank == 0 {
            let mut ids = vec![0i32; step.num_seqs as usize];
            d_greedy.copy_to_host_slice(&mut ids, stream)?;
            ops_mem::stream_sync(stream)?;
            cap.greedy_ids = ids;
        }
        graph.push(cap);
    }

    Ok(ArmCapture {
        rank,
        blend_mode,
        pass_messages_cap,
        num_core_layers,
        bank_stacks,
        eager,
        graph,
    })
}

/// Runs one arm across all TP ranks (fresh sessions/comms; VRAM fully released
/// when the child process exits) and collects per-rank captures in rank order.
#[allow(clippy::too_many_arguments)]
fn run_tp_arm(
    tp: usize,
    pack_path: &Path,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    barrier: &Arc<Barrier>,
    load_opts: &LoadOptions,
) -> Result<Vec<ArmCapture>> {
    let mut sessions = Vec::with_capacity(tp);
    for dev in 0..tp {
        sessions.push(Session::new(dev as i32)?);
    }
    let mut comms = Comm::create_local_p2p(&sessions)?;

    std::thread::scope(|s| -> Result<Vec<ArmCapture>> {
        let mut handles = Vec::with_capacity(tp);
        for rank in 0..tp {
            let sess = sessions.remove(0);
            let comm = comms.remove(0);
            let model_cfg = model_cfg.clone();
            let plan = plan.clone();
            let barrier = Arc::clone(barrier);
            let pack_path = pack_path.to_path_buf();
            let load_opts = LoadOptions {
                loader_threads: load_opts.loader_threads,
                ring_slots: load_opts.ring_slots,
                chunk_bytes: load_opts.chunk_bytes,
                repack_qpn2: load_opts.repack_qpn2,
                strict_plan: load_opts.strict_plan,
            };
            handles.push(s.spawn(move || -> Result<ArmCapture> {
                run_arm(
                    &sess, &comm, &model_cfg, &plan, &pack_path, rank, tp, &barrier, &load_opts,
                )
            }));
        }
        let mut caps = Vec::with_capacity(tp);
        for h in handles {
            caps.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("rank thread panicked"))??,
            );
        }
        Ok(caps)
    })
}

#[cfg(test)]
mod inkling_integration_tests {
    use super::*;

    /// Child arm: runs the fixed continuation + graph replays under the arm env
    /// inherited from the parent process and writes captures to files. Skipped
    /// unless ONECAT_INKLING_TEST_ARM=1 (so normal `cargo test` never runs it
    /// in-process).
    #[test]
    fn arm_captures_under_env() -> Result<()> {
        if std::env::var(ARM_MARKER_ENV).ok().as_deref() != Some("1") {
            return Ok(());
        }
        let Some(root) = pack_root() else {
            anyhow::bail!("arm child: ONECAT_INKLING_TEST_PACK not set");
        };
        let arm_name = std::env::var(ARM_NAME_ENV).unwrap_or_else(|_| "arm".to_string());
        let mut file = std::fs::File::open(root.join("rank0.1cw"))?;
        let header = OnecwHeader::read_from(&mut file)?;
        let tp = header.tp_size as usize;
        WeightArena::validate_pack(&root, tp, header.pp_size as usize, header.reserved as usize)?;

        let cfg = EngineConfig {
            model_path: root.clone(),
            pack_dir: root.clone(),
            tp_size: tp,
            pp_size: header.pp_size as usize,
            pp_stage: header.reserved as usize,
            max_context: 1024,
            max_concurrency: 16,
            prefill_chunk: 2048,
            // Deterministic parity harness: no DSpark/N-gram drafts.
            mtp_steps: 0,
            ..EngineConfig::default()
        };
        let hw = probe_all_devices()?;
        let model_cfg = ModelConfig::from_engine_config(&cfg)?;
        let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model_cfg)?;
        let barrier = Arc::new(Barrier::new(tp));
        let load_opts = LoadOptions {
            loader_threads: 4,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024,
            // Production-default in-arena NVFP4_RAW -> QPN2 repack (a no-op for
            // already-packed tensors); identical for both arms.
            repack_qpn2: true,
            strict_plan: false,
        };

        let caps = run_tp_arm(tp, &root, &model_cfg, &plan, &barrier, &load_opts)?;
        let out_dir = capture_out_dir();
        dump_arm_captures(&out_dir, &arm_name, &caps)?;

        for arm in &caps {
            println!(
                "[inkling-arm:{arm_name}] rank={} blend={:?} pass_messages_cap={} num_core={} bank_stacks={} eager={} graph={}",
                arm.rank,
                arm.blend_mode,
                arm.pass_messages_cap,
                arm.num_core_layers,
                arm.bank_stacks,
                arm.eager.len(),
                arm.graph.len(),
            );
            if arm.rank == 0 {
                for (i, s) in arm.eager.iter().enumerate() {
                    println!(
                        "[inkling-arm:{arm_name}] eager step {i}: T={} logits_elems={} greedy={:?}",
                        s.num_tokens,
                        s.logits_u16.len(),
                        s.greedy_ids
                    );
                }
                for (i, s) in arm.graph.iter().enumerate() {
                    println!(
                        "[inkling-arm:{arm_name}] graph replay {i}: T={} logits_elems={} greedy={:?}",
                        s.num_tokens,
                        s.logits_u16.len(),
                        s.greedy_ids
                    );
                }
            }
        }
        Ok(())
    }

    /// Parent gate: run both arms as fresh child processes and compare the
    /// on-disk captures bitwise, asserting the 1A branch state and boundary.
    #[test]
    fn legacy_vs_ref_fixed_continuation_parity() -> Result<()> {
        let Some(root) = pack_root() else {
            eprintln!("[inkling-integration] skipping: ONECAT_INKLING_TEST_PACK not set");
            return Ok(());
        };
        if !root.join("rank0.1cw").is_file() {
            eprintln!(
                "[inkling-integration] skipping: no rank0.1cw at {}",
                root.display()
            );
            return Ok(());
        }
        let out_dir = capture_out_dir();
        std::fs::create_dir_all(&out_dir)?;

        // Arm 1: legacy (per-visit messages + per-stream reference blend).
        spawn_arm_child(&out_dir, "legacy", &root, false, "legacy")?;
        // Arm 2: 1A+ref (batched all_messages + batched reference blend).
        spawn_arm_child(&out_dir, "ref", &root, true, "ref")?;

        // ---- branch-state assertions from the children's manifests ----------
        for arm in ["legacy", "ref"] {
            for rank in 0..2 {
                let path = out_dir.join(format!("{arm}_rank{rank}_manifest.txt"));
                let h = parse_manifest(&path)?;
                if arm == "legacy" {
                    assert_eq!(
                        h.blend, "Legacy",
                        "legacy arm rank {} must resolve to Legacy blend",
                        h.rank
                    );
                    assert_eq!(
                        h.pass_messages_cap, 0,
                        "legacy arm rank {} must disable batched pass messages",
                        h.rank
                    );
                } else {
                    assert_eq!(
                        h.blend, "Reference",
                        "ref arm rank {} must resolve to Reference blend",
                        h.rank
                    );
                    assert!(
                        h.pass_messages_cap > 0,
                        "ref arm rank {} must allocate batched pass messages",
                        h.rank
                    );
                    // 1A boundary predicate at the rank's observed geometry:
                    // T=16 batches, T=17 falls back to the per-visit path.
                    assert!(
                        should_batch_pass_messages(
                            h.pass_messages_cap,
                            16,
                            h.num_core_layers,
                            h.bank_stacks
                        ),
                        "rank {}: T=16 must take the 1A batched branch (cap={})",
                        h.rank,
                        h.pass_messages_cap
                    );
                    assert!(
                        !should_batch_pass_messages(
                            h.pass_messages_cap,
                            17,
                            h.num_core_layers,
                            h.bank_stacks
                        ),
                        "rank {}: T=17 must fall back to per-visit messages (cap={})",
                        h.rank,
                        h.pass_messages_cap
                    );
                }
            }
        }

        // ---- bitwise capture comparison across arms --------------------------
        for rank in 0..2 {
            let lg = parse_manifest(&out_dir.join(format!("legacy_rank{rank}_manifest.txt")))?;
            let rf = parse_manifest(&out_dir.join(format!("ref_rank{rank}_manifest.txt")))?;
            assert_eq!(
                lg.eager_steps, rf.eager_steps,
                "rank {rank}: eager step count"
            );
            assert_eq!(
                lg.graph_steps, rf.graph_steps,
                "rank {rank}: graph step count"
            );
            anyhow::ensure!(
                lg.eager_steps > 0 && lg.graph_steps > 0,
                "rank {rank}: children must produce captures"
            );
            for (phase, count) in [("eager", lg.eager_steps), ("graph", lg.graph_steps)] {
                for i in 0..count {
                    let tag = format!("{phase}{i}");
                    let lg_logits = read_bin::<u16>(
                        &out_dir.join(format!("legacy_rank{rank}_{tag}_logits.bin")),
                    )?;
                    let rf_logits =
                        read_bin::<u16>(&out_dir.join(format!("ref_rank{rank}_{tag}_logits.bin")))?;
                    anyhow::ensure!(
                        !lg_logits.is_empty() || rank != 0,
                        "rank {rank} {tag}: rank0 logits must be captured"
                    );
                    assert_eq!(
                        lg_logits, rf_logits,
                        "rank {rank} {tag}: legacy vs ref logits differ bitwise"
                    );
                    let lg_greedy = read_bin::<i32>(
                        &out_dir.join(format!("legacy_rank{rank}_{tag}_greedy.bin")),
                    )?;
                    let rf_greedy =
                        read_bin::<i32>(&out_dir.join(format!("ref_rank{rank}_{tag}_greedy.bin")))?;
                    assert_eq!(lg_greedy, rf_greedy, "rank {rank} {tag}: greedy IDs differ");
                    let lg_hidden = out_dir.join(format!("legacy_rank{rank}_{tag}_hidden.bin"));
                    let rf_hidden = out_dir.join(format!("ref_rank{rank}_{tag}_hidden.bin"));
                    if lg_hidden.is_file() || rf_hidden.is_file() {
                        let lg_bits = read_bin::<u32>(&lg_hidden)?;
                        let rf_bits = read_bin::<u32>(&rf_hidden)?;
                        assert_eq!(lg_bits, rf_bits, "rank {rank} {tag}: hidden differ bitwise");
                    }
                }
            }
        }

        println!(
            "[inkling-integration] parity OK: pack={} out_dir={}",
            root.display(),
            out_dir.display()
        );
        Ok(())
    }
}
