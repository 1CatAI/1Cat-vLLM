// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Stage Verify6 + DSpark5 hardware benchmark tests.

use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, GraphCache, Session, probe_all_devices};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};

use crate::{ModelRunner, StepInput};

use super::DeepseekV41Rank;

fn run_stage_verify6_and_dspark_bench(stage_name: &str, stage: usize, dspark: bool) -> Result<()> {
    let pack_root = std::env::var("ONECAT_TEST_PACK_DIR")
        .ok()
        .filter(|v| !v.is_empty());
    let Some(pack_root) = pack_root else {
        eprintln!("[{stage_name}] skipping benchmark: ONECAT_TEST_PACK_DIR is not set");
        return Ok(());
    };
    let pack_path = PathBuf::from(pack_root).join(format!("dsv41_stage{stage}"));
    if !pack_path.join("rank0.1cw").is_file() {
        anyhow::bail!(
            "missing DeepSeek stage {stage} pack at {}",
            pack_path.display()
        );
    }
    let dspark_path = dspark.then(|| pack_path.with_file_name("dsv41_dspark"));
    let mut file = std::fs::File::open(pack_path.join("rank0.1cw"))?;
    let header = onecat_weights::OnecwHeader::read_from(&mut file)?;
    assert_eq!(header.reserved as usize, stage);
    let tp = header.tp_size as usize;
    WeightArena::validate_pack(&pack_path, tp, header.pp_size as usize, stage)?;
    if let Some(dir) = &dspark_path {
        WeightArena::validate_pack(dir, tp, 1, 0)?;
    }
    let cfg = EngineConfig {
        model_path: pack_path.clone(),
        pack_dir: pack_path.clone(),
        tp_size: tp,
        pp_size: header.pp_size as usize,
        pp_stage: stage,
        max_context: 16384,
        max_concurrency: 16,
        prefill_chunk: 2048,
        mtp_steps: 5,
        ..EngineConfig::default()
    };

    let hw = probe_all_devices()?;
    let model_cfg = ModelConfig::from_engine_config(&cfg)?;
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model_cfg)?;
    let barrier = Arc::new(Barrier::new(tp));
    let mut sessions = Vec::with_capacity(tp);
    for dev in 0..tp {
        sessions.push(Session::new(dev as i32)?);
    }
    let mut comms = Comm::create_local_p2p(&sessions)?;
    let stage_name = stage_name.to_string();

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(tp);
        for rank in 0..tp {
            let sess = sessions.remove(0);
            let comm = comms.remove(0);
            let model_cfg = model_cfg.clone();
            let plan = plan.clone();
            let barrier = Arc::clone(&barrier);
            let pack_path = pack_path.clone();
            let dspark_path = dspark_path.clone();
            let stage_name = stage_name.clone();
            handles.push(s.spawn(move || -> Result<()> {
                sess.bind_thread()?;
                let stream = sess.compute_stream();
                let load_opts = LoadOptions {
                    loader_threads: 4,
                    ring_slots: 4,
                    chunk_bytes: 16 * 1024 * 1024,
                    repack_qpn2: false,
                    strict_plan: false,
                };
                let arena = WeightArena::load_rank(
                    &sess,
                    Some(&comm),
                    &pack_path,
                    rank,
                    tp,
                    &load_opts,
                )?;
                let mut runner =
                    DeepseekV41Rank::new_with_pp(&sess, arena, &model_cfg, &plan, rank, None)?;
                // Same boundary as the PP worker. This isolated stage has no IB peer.
                runner.set_pp_external_io(true);
                if let Some(dp) = &dspark_path {
                    let loaded = runner.load_dspark(&sess, Some(&comm), dp, 4)?;
                    assert!(loaded, "DSpark5 sidecar must load on Stage 3");
                    let draft_buckets = runner.capture_dspark_draft_graphs(
                        &sess,
                        Some(&comm),
                        &[1, 2, 4, 8],
                        Some(&barrier),
                        stream,
                    )?;
                    assert_eq!(draft_buckets, vec![1, 2, 4, 8]);
                }

                // Capture 6-token verify CUDA Graphs for B in [1, 2, 4, 8] -> [6, 12, 24, 48] toks.
                let graphs = GraphCache::new(&sess)?;
                for &vb in &[1usize, 2, 4, 8] {
                    let dims = runner.prepare_verify_capture(&sess, vb, 6, stream)?;
                    runner.forward_prepared(&sess, Some(&comm), dims, None, stream)?;
                    ops_mem::stream_sync(stream)?;
                    barrier.wait();
                    graphs.begin_capture(stream)?;
                    runner.forward_prepared(&sess, Some(&comm), dims, None, stream)?;
                    graphs.end_capture(1000 + vb as u64, stream)?;
                    runner.end_verify_capture();
                    barrier.wait();
                }

                // Benchmark 6-token verify CUDA Graph (pure GPU latency at ctx=1024).
                let max_b = 8usize;
                let blocks_per_seq = 68usize;
                let mut block_table = vec![0i32; max_b * blocks_per_seq];
                for b_i in 0..max_b {
                    for k in 0..blocks_per_seq {
                        block_table[b_i * blocks_per_seq + k] = (b_i * blocks_per_seq + k) as i32;
                    }
                }
                for &vb in &[1usize, 2, 4, 8] {
                    let total_t = vb * 6;
                    let mut token_ids = Vec::with_capacity(total_t);
                    let mut positions = Vec::with_capacity(total_t);
                    let mut query_start_loc = Vec::with_capacity(vb + 1);
                    let mut seq_lens = Vec::with_capacity(vb);
                    let mut state_slots = Vec::with_capacity(vb);
                    for b_i in 0..vb {
                        query_start_loc.push((b_i * 6) as i32);
                        seq_lens.push(1024 + 6);
                        state_slots.push(b_i as i32);
                        for j in 0..6 {
                            token_ids.push(100 + (b_i * 6 + j) as i32);
                            positions.push(1024 + j as i32);
                        }
                    }
                    query_start_loc.push(total_t as i32);
                    let step = StepInput {
                        token_ids,
                        positions,
                        slot_mapping: Vec::new(),
                        block_table: block_table[..vb * blocks_per_seq].to_vec(),
                        max_blocks_per_seq: blocks_per_seq as i32,
                        seq_lens,
                        query_start_loc,
                        state_slots,
                        reset_state_slots: Vec::new(),
                        logit_token_indices: Vec::new(),
                        num_seqs: vb as i32,
                        num_tokens: total_t as i32,
                        max_q_len: 6,
                        max_kv_len: 1030,
                        is_pure_decode: false,
                        mtp_shifted_tokens: Vec::new(),
                        mtp_seq_slots: Vec::new(),
                        mtp_produces_output: Vec::new(),
                        engram_prefix_seeds: Vec::new(),
                        vision_inputs: Vec::new(),
                        mrope_positions: None,
                        rope_pos_deltas: Vec::new(),
                        lora_adapter_ids: Vec::new(),
                    };
                    runner.prepare_verify_replay(&sess, &step, vb, 6, stream)?;
                    for _ in 0..5 {
                        graphs.launch(1000 + vb as u64, stream)?;
                    }
                    ops_mem::stream_sync(stream)?;
                    barrier.wait();
                    let iters = 30usize;
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        graphs.launch(1000 + vb as u64, stream)?;
                    }
                    ops_mem::stream_sync(stream)?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                    barrier.wait();
                    if rank == 0 {
                        println!(
                            "[{stage_name}] Verify6 Graph B={vb} ({total_t} toks, ctx=1024): {ms:.3} ms/stage"
                        );
                    }
                }

                // Benchmark DSpark5 5-token draft CUDA Graph & check drafted token validity!
                if runner.has_dspark() {
                    // Seed context ring from verify6 aux capture.
                    let ctx_slots = vec![0i32; 6];
                    let ctx_pos = vec![1024, 1025, 1026, 1027, 1028, 1029];
                    runner.dspark_commit_context_kv(&sess, &ctx_slots, &ctx_pos, stream)?;
                    ops_mem::stream_sync(stream)?;

                    for &db in &[1usize, 2, 4, 8] {
                        let anchors = vec![17080i32; db];
                        let a_pos = vec![1030i32; db];
                        let a_slots: Vec<i32> = (0..db as i32).collect();
                        let mut last_drafts = Vec::new();
                        for _ in 0..5 {
                            last_drafts = runner.dspark_draft_5(
                                &sess,
                                Some(&comm),
                                &anchors,
                                &a_pos,
                                &a_slots,
                                stream,
                            )?;
                        }
                        barrier.wait();
                        let iters = 30usize;
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            last_drafts = runner.dspark_draft_5(
                                &sess,
                                Some(&comm),
                                &anchors,
                                &a_pos,
                                &a_slots,
                                stream,
                            )?;
                        }
                        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                        barrier.wait();
                        if rank == 0 {
                            assert_eq!(last_drafts.len(), db * 5);
                            for &tok in &last_drafts {
                                assert!(
                                    (0..129280).contains(&tok),
                                    "DSpark5 produced out-of-vocab token {tok}"
                                );
                            }
                            println!(
                                "[{stage_name}] DSpark5 Draft5 Graph B={db} ({} toks): {ms:.3} ms/draft | sample={:?}",
                                db * 5,
                                &last_drafts[..5]
                            );
                        }
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("rank thread panicked"))??;
        }
        Ok(())
    })
}

#[test]
fn engram_pack_paths_and_parallel_rows_are_isolated() -> Result<()> {
    use super::engram_io::{EngramPreadPool, engram_paths, open_engram_rows};
    use super::types::DSV41_ENGRAM_ROW_BYTES as WIDTH;
    use onecat_plan::model_config::ModelSources;
    use std::fs;

    let root = std::env::temp_dir().join(format!("onecat-engram-{}", std::process::id()));
    let sources = ModelSources {
        model_dir: root.join("model"),
        pack_dir: root.join("pack"),
    };
    fs::create_dir(&root)?;
    fs::create_dir(&sources.model_dir)?;
    fs::create_dir_all(&sources.pack_dir)?;
    for file in ["engram_hash.safetensors", "engram_small.safetensors"] {
        fs::write(sources.model_dir.join(file), [])?;
    }
    let path = sources.pack_dir.join("engram-01.rows");
    let rows = (0u8..32).flat_map(|id| [id; WIDTH]).collect::<Vec<_>>();
    fs::write(&path, rows)?;
    assert_eq!(engram_paths(&sources, 1)?.2, path);
    assert!(engram_paths(&sources, 14).is_err());
    assert!(open_engram_rows(&path, 1, 32).is_err());
    fs::write(
        path.with_extension("json"),
        br#"{"layer":1,"rows":32,"row_bytes":264,"row_bias":11}"#,
    )?;
    let (file, bias) = open_engram_rows(&path, 1, 32)?;
    assert_eq!(bias, 11);
    assert!(open_engram_rows(&path, 14, 32).is_err());
    let pool = EngramPreadPool::new(4)?;
    std::thread::scope(|scope| {
        for offset in 0..8 {
            let (pool, file) = (&pool, &file);
            scope.spawn(move || {
                let ids: Vec<u64> = (offset..offset + 16).rev().collect();
                let mut data = vec![0; WIDTH * ids.len()];
                pool.read_rows(file, &ids, &mut data).unwrap();
                for (chunk, id) in data.as_chunks::<WIDTH>().0.iter().zip(ids) {
                    assert!(chunk.iter().all(|&b| b == id as u8));
                }
            });
        }
    });
    fs::write(&path, [0u8; WIDTH])?;
    assert!(open_engram_rows(&path, 1, 32).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
#[ignore]
fn bench_stage3_dspark5_and_verify6() -> Result<()> {
    run_stage_verify6_and_dspark_bench("Stage3+DSpark5", 3, true)
}

#[test]
#[ignore]
fn bench_stage0_verify6() -> Result<()> {
    run_stage_verify6_and_dspark_bench("Stage0", 0, false)
}
