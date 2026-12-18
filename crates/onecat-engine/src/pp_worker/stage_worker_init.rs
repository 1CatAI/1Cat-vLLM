// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use onecat_models::deepseek_v41::{DSPARK_VERIFY_K, PipelineStageConfig};
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::{Comm, GraphCache, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use super::RankCacheEvictor;
use super::adaptive_verify::{engram_pre_graph_key, verify_capture_shapes, verify_graph_key};
use super::stage_worker::{PinnedI32Buf, StageRankInit, StageSamplerBufs};
use super::wire::VERIFY_BATCH_BUCKETS;

pub(super) fn locate_dspark_dir(pack_dir: &std::path::Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = explicit {
        if dir.join("rank0.1cw").is_file() {
            return Some(dir);
        }
        warn!(
            dir = %dir.display(),
            "ONECAT_DSPARK_DIR does not contain rank0.1cw; falling back to relative DSpark paths"
        );
    }
    let mut dirs = vec![pack_dir.join("dspark"), pack_dir.join("dsv41_dspark")];
    if let Some(parent) = pack_dir.parent() {
        dirs.push(parent.join("dspark"));
        dirs.push(parent.join("dsv41_dspark"));
    }
    dirs.into_iter().find(|d| d.join("rank0.1cw").is_file())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    pp_send_comm: Option<Comm>,
    config: &EngineConfig,
    dspark_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
) -> Result<(DeepseekV41Rank, GraphCache, StageSamplerBufs, StageRankInit)> {
    sess.bind_thread()?;
    let load_opts = LoadOptions {
        loader_threads: config.loader_threads,
        ring_slots: 4,
        chunk_bytes: 16 * 1024 * 1024,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
        expert_offload: crate::engine::expert_offload_config()?,
    };
    let _evictor = RankCacheEvictor::maybe_start(&config.pack_dir, rank, world_size);
    let arena = WeightArena::load_rank(
        sess,
        tp_comm,
        &config.pack_dir,
        rank,
        world_size,
        &load_opts,
    )?;
    drop(_evictor);
    let timings = arena.timings.clone();

    let pp_cfg = PipelineStageConfig {
        pp_recv_comm: None,
        pp_send_comm,
        pp_recv_peer: 0,
        pp_send_peer: 1,
        pp_stage: config.pp_stage,
        pp_size: config.pp_size,
    };
    let mut runner =
        DeepseekV41Rank::new_with_pp(sess, arena, model_cfg, plan, rank, Some(pp_cfg))?;
    // External PP I/O: local stage forward executes inside CUDA Graphs while IB send/recv stays outside!
    runner.set_pp_external_io(true);

    let stream = sess.compute_stream();
    let enable_dspark_cfg = config.mtp_steps > 0;
    if let Some(dspark_dir) = dspark_dir
        && runner.load_dspark(sess, tp_comm, dspark_dir, config.loader_threads)?
    {
        let draft_buckets = runner.capture_dspark_draft_graphs(
            sess,
            tp_comm,
            &VERIFY_BATCH_BUCKETS,
            Some(tp_barrier),
            stream,
        )?;
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage,
                dir = %dspark_dir.display(),
                draft_buckets = ?draft_buckets,
                "DSpark5 speculative drafter ready on final PP stage"
            );
        }
    }

    // Pre-warm NVLink P2P-LL handles & pin Direct-P2P MLA peer pointers in lockstep before any
    // graph capture so both standard decode and verify graphs use zero-AG/zero-A2A P2P paths.
    runner.warmup_comm(sess, tp_comm, stream)?;
    if runner.is_last_stage() {
        super::stage_step_spec::preinit_sparse_state_tls(sess, world_size, model_cfg.vocab_size)?;
    }
    tp_barrier.wait();

    let graph_cache = GraphCache::new(sess)?;
    let max_batch = plan
        .graph_buckets
        .iter()
        .copied()
        .max()
        .unwrap_or(plan.max_concurrency)
        .max(plan.max_concurrency)
        .max(1);
    let max_out_tokens = (max_batch * DSPARK_VERIFY_K).max(64);
    let sampler_bufs = StageSamplerBufs {
        d_out_tokens: sess.alloc_zeroed(max_out_tokens * 4, stream)?,
        h_out_tokens: PinnedI32Buf::new_zeroed(max_out_tokens)?,
    };

    // Capture local stage decode CUDA Graphs in lockstep across local TP4 GPUs.
    let split_engram_li = runner.engram_split_layer_idx();
    let local_layers = {
        let (s, e) = runner.stage_layer_range();
        e.saturating_sub(s)
    };
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let is_pd_prefill = plan.scheduler.pd_role == onecat_plan::PdRole::Prefill;
    if plan.enable_cudagraph && !is_pd_prefill && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let dims = runner.prepare_graph_capture(sess, bucket, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = bucket as u64;
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_engram_li {
                    graph_cache.begin_capture(stream)?;
                    let _ = runner.forward_prepared_layer_range(
                        sess, tp_comm, dims, None, 0, split_li, true, false, None, stream,
                    )?;
                    graph_cache.end_capture(engram_pre_graph_key(gkey), stream)?;
                    graph_cache.begin_capture(stream)?;
                    let _ = runner.forward_prepared_layer_range(
                        sess,
                        tp_comm,
                        dims,
                        None,
                        split_li,
                        local_layers,
                        false,
                        true,
                        None,
                        stream,
                    )?;
                    graph_cache.end_capture(gkey, stream)?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
                    graph_cache.end_capture(gkey, stream)?;
                }
                Ok(())
            })();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage,
                    rank,
                    bucket,
                    error = %e,
                    "CUDA Graph capture failed on PP stage; falling back to eager for remaining buckets"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_buckets.push(bucket);
        }
    }

    // Capture DSpark5 verify CUDA Graphs across all Track A Fixed-K (vk=6) and Track B #1690
    // adaptive shapes (`C=1,2,4,8,16`, micro-batch sizes `1,2,4,8`) in lockstep across all stages.
    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if plan.enable_cudagraph && !is_pd_prefill && enable_dspark_cfg {
        graph_abort.store(false, Ordering::Release);
        tp_barrier.wait();
        for &(vb, vk) in &verify_capture_shapes(config.spec_dynamic) {
            if vb > runner.max_batch_cap() {
                continue;
            }
            let dims = runner.prepare_verify_capture(sess, vb, vk, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = verify_graph_key(vb, vk);
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_engram_li {
                    graph_cache.begin_capture(stream)?;
                    let _ = runner.forward_prepared_layer_range(
                        sess, tp_comm, dims, None, 0, split_li, true, false, None, stream,
                    )?;
                    graph_cache.end_capture(engram_pre_graph_key(gkey), stream)?;
                    graph_cache.begin_capture(stream)?;
                    let _ = runner.forward_prepared_layer_range(
                        sess,
                        tp_comm,
                        dims,
                        None,
                        split_li,
                        local_layers,
                        false,
                        true,
                        None,
                        stream,
                    )?;
                    graph_cache.end_capture(gkey, stream)?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
                    graph_cache.end_capture(gkey, stream)?;
                }
                Ok(())
            })();
            runner.end_verify_capture();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage,
                    rank,
                    verify_batch = vb,
                    verify_k = vk,
                    error = %e,
                    "DSpark5 verify CUDA Graph capture failed; using eager verify"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_verify_shapes.push((vb, vk));
            if vk == DSPARK_VERIFY_K {
                captured_verify_buckets.push(vb);
            }
        }
    }
    let graph_s = t_graph.elapsed().as_secs_f64();

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        let (ring_ptrs, full_ptr, slot_bytes) = runner.pp_recv_ring_ptrs();
        Some((
            ring_ptrs,
            full_ptr,
            slot_bytes,
            runner.pp_recv_bytes_per_token(),
        ))
    } else {
        None
    };

    let pd_kv_view = plan
        .scheduler
        .pd_role
        .is_disaggregated()
        .then(|| runner.pd_stage_kv_view());

    let report = StageRankInit {
        rank,
        timings,
        graph_s,
        captured_buckets,
        captured_verify_buckets,
        captured_verify_shapes,
        has_dspark: runner.has_dspark(),
        has_vision_tower: runner.has_vision_tower(),
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
        pd_kv_view,
    };
    Ok((runner, graph_cache, sampler_bufs, report))
}
