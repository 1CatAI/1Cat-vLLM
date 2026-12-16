// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 integration gate tests: the child arm runner plus
// the parent bitwise-parity gates (legacy-vs-ref fixed continuation, and the
// matched eager control for the CUDA Graph replay). Test-only; the
// `inkling_integration_tests` submodule of `integration_tests`, split out to
// respect the 800-LOC monolith cap.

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

    let caps = run_tp_arm(
        tp,
        &root,
        &model_cfg,
        &plan,
        &barrier,
        &load_opts,
        ReplayMode::from_env(),
    )?;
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
    spawn_arm_child(
        &out_dir,
        "legacy",
        &root,
        false,
        "legacy",
        ReplayMode::Graph,
    )?;
    // Arm 2: 1A+ref (batched all_messages + batched reference blend).
    spawn_arm_child(&out_dir, "ref", &root, true, "ref", ReplayMode::Graph)?;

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
                let lg_logits =
                    read_bin::<u16>(&out_dir.join(format!("legacy_rank{rank}_{tag}_logits.bin")))?;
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
                let lg_greedy =
                    read_bin::<i32>(&out_dir.join(format!("legacy_rank{rank}_{tag}_greedy.bin")))?;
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

/// Step 4 gate: matched eager control for the CUDA Graph replay.
///
/// Runs two fresh child processes under the SAME arm (1A+ref) and the SAME
/// pack. Both start from identical initial KV-cache / block-slot-table state
/// (fresh session per child, deterministic greedy argmax, no RNG). The
/// "eagerctl" child executes the bucket-1 decode continuation steps through
/// the eager forward path; the "graphpass" child executes the identical steps
/// through CUDA Graph capture + replay. The graph capture warmup only touches
/// the dummy block / dummy state slot, so both passes reach the same real KV
/// state at the first decode step. Asserts BIT-EXACT greedy token IDs across
/// EVERY replayed decode step (not just the final output), plus a sanity
/// check that the shared eager prefix (fixed continuation) matches.
#[test]
fn graph_replay_matches_eager_control() -> Result<()> {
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

    // Both passes use the same arm (1A+ref) so the ONLY variable under test
    // is graph-replay vs eager execution of the decode steps.
    spawn_arm_child(&out_dir, "eagerctl", &root, true, "ref", ReplayMode::Eager)?;
    spawn_arm_child(&out_dir, "graphpass", &root, true, "ref", ReplayMode::Graph)?;

    for rank in 0..2 {
        let ec = parse_manifest(&out_dir.join(format!("eagerctl_rank{rank}_manifest.txt")))?;
        let gp = parse_manifest(&out_dir.join(format!("graphpass_rank{rank}_manifest.txt")))?;
        anyhow::ensure!(
            ec.eager_steps > 0 && ec.graph_steps > 0 && gp.eager_steps > 0 && gp.graph_steps > 0,
            "rank {rank}: both children must produce eager + graph captures"
        );
        // Sanity: the shared eager prefix (fixed continuation) is
        // deterministic and identical across the two passes.
        for i in 0..ec.eager_steps {
            let tag = format!("eager{i}");
            let ec_greedy =
                read_bin::<i32>(&out_dir.join(format!("eagerctl_rank{rank}_{tag}_greedy.bin")))?;
            let gp_greedy =
                read_bin::<i32>(&out_dir.join(format!("graphpass_rank{rank}_{tag}_greedy.bin")))?;
            assert_eq!(
                ec_greedy, gp_greedy,
                "rank {rank} {tag}: eager-prefix greedy IDs differ between passes"
            );
        }
        // GATE: bit-exact token IDs across EVERY replayed decode step.
        for i in 0..ec.graph_steps {
            let tag = format!("graph{i}");
            let ec_greedy =
                read_bin::<i32>(&out_dir.join(format!("eagerctl_rank{rank}_{tag}_greedy.bin")))?;
            let gp_greedy =
                read_bin::<i32>(&out_dir.join(format!("graphpass_rank{rank}_{tag}_greedy.bin")))?;
            anyhow::ensure!(
                (!ec_greedy.is_empty() && !gp_greedy.is_empty()) || rank != 0,
                "rank {rank} {tag}: greedy IDs must be captured on rank 0"
            );
            assert_eq!(
                ec_greedy, gp_greedy,
                "rank {rank} {tag}: eager control vs graph replay greedy IDs differ at replay step {i}"
            );
        }
    }

    println!(
        "[inkling-integration] graph-replay eager-control parity OK: pack={} out_dir={}",
        root.display(),
        out_dir.display()
    );
    Ok(())
}
