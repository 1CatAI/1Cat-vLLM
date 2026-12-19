// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Rank Worker Initialization, Barrier-Safe Lockstep Graph Capture & L2 HiCache DMA.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_kv::{HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCachePrefetchOp};
use onecat_models::blocks::{GraphBucketPolicy, PagedKvArena};
use onecat_models::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, ModelRunner,
    build_model_runner, spec_graph_key, start_rank_sidecar_prefetch,
};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, Event, GraphCache, OnecatStream, PinnedBuf, Session, Stream, device_query, stream_sync,
};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use super::sampler::SamplerBuffers;
use super::types::{
    OverlapRankState, RankInitReport, hicache_effective_block_bytes, hicache_per_rank_bytes,
};

pub(super) const MTP_GRAPH_BUCKETS: [usize; 10] = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64];
const MAX_RECYCLED_GDN_HOST_BUFS: usize = 32;

/// Persistent per-rank CUDA session, NCCL comm, and synchronization primitives kept across Sleep/Wake.
pub(super) struct RankCtx {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) sess: Session,
    pub(super) comm: Option<Comm>,
    pub(super) config: EngineConfig,
    pub(super) model_cfg: ModelConfig,
    pub(super) plan: SM70ExecutionPlan,
    pub(super) graph_barrier: Arc<Barrier>,
    pub(super) init_failed: Arc<AtomicBool>,
    pub(super) spec_batch_limit: Arc<AtomicUsize>,
    pub(super) graph_abort: Arc<AtomicBool>,
    pub(super) mtp_graph_abort: Arc<AtomicBool>,
}

/// Returns `true` only when an L2 slot previously held a different `block_hash`, so re-evicting
/// the same content-addressed block without a GDN snapshot never deletes its host GDN buffer.
#[inline]
fn should_clear_gdn_buf_on_evict(prev_hash: Option<u64>, new_hash: u64) -> bool {
    prev_hash.is_some_and(|h| h != new_hash)
}

/// Per-rank pinned CPU host slab & dedicated async DMA stream for L2 HiCache KV/GDN offloading.
pub(super) struct RankHiCacheHost {
    kv_slab: PinnedBuf<u8>,
    kv_block_bytes: usize,
    max_slots: usize,
    gdn_slot_bytes: usize,
    slot_hashes: HashMap<usize, u64>,
    gdn_bufs: HashMap<usize, PinnedBuf<u8>>,
    gdn_free_bufs: Vec<PinnedBuf<u8>>,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
}

impl RankHiCacheHost {
    pub(super) fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        plan: &SM70ExecutionPlan,
        has_recurrent_prefix_state: bool,
        runner: &dyn ModelRunner,
    ) -> Result<Option<Self>> {
        if !plan.enable_prefix_cache || plan.hicache_cpu_gb <= 0.0 {
            return Ok(None);
        }
        let kv_block_bytes = runner.kv_host_bytes_per_block();
        let gdn_slot_bytes = runner.gdn_host_bytes_per_slot();
        if has_recurrent_prefix_state && gdn_slot_bytes == 0 {
            return Ok(None);
        }
        let per_rank_bytes = hicache_per_rank_bytes(plan.hicache_cpu_gb, world_size);
        let eff_bpb = hicache_effective_block_bytes(kv_block_bytes, gdn_slot_bytes);
        if per_rank_bytes == 0 || eff_bpb == 0 || per_rank_bytes < eff_bpb {
            return Ok(None);
        }
        let max_slots = per_rank_bytes / eff_bpb;
        let kv_slab_bytes = max_slots
            .checked_mul(kv_block_bytes)
            .context("RankHiCacheHost kv_slab byte size overflow")?;
        let kv_slab = PinnedBuf::zeroed(kv_slab_bytes)?;
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        info!(
            rank,
            max_slots,
            kv_slab_mb = format_args!("{:.1}", kv_slab_bytes as f64 / (1024.0 * 1024.0)),
            gdn_slot_kb = format_args!("{:.1}", gdn_slot_bytes as f64 / 1024.0),
            "allocated L2 pinned CPU host HiCache slab"
        );
        Ok(Some(Self {
            kv_slab,
            kv_block_bytes,
            max_slots,
            gdn_slot_bytes,
            slot_hashes: HashMap::new(),
            gdn_bufs: HashMap::new(),
            gdn_free_bufs: Vec::new(),
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
        }))
    }

    pub(super) fn execute_ops(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if evict_ops.is_empty() && prefetch_ops.is_empty() {
            return Ok(());
        }
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;

        // With `L2HostHiCache` in-flight prefetch pinning, no evict op can reassign an L2 slot
        // currently read by `prefetch_ops`, so running evicts (freeing/offloading L1 blocks)
        // before prefetches (populating L1 blocks) is strictly conflict-free.
        for op in evict_ops {
            if op.l2_slot_id >= self.max_slots {
                bail!(
                    "HiCache evict l2_slot_id {} >= max_slots {}",
                    op.l2_slot_id,
                    self.max_slots
                );
            }
            let prev_hash = self.slot_hashes.get(&op.l2_slot_id).copied();
            if op.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK {
                let dst = self
                    .kv_slab
                    .as_host_mut_ptr()
                    .byte_add(op.l2_slot_id * self.kv_block_bytes);
                runner.evict_kv_block_to_host_async(
                    op.l1_block_id,
                    dst,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            }

            if let Some(gdn_slot) = op.gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let buf = match self.gdn_bufs.entry(op.l2_slot_id) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let fresh = match self.gdn_free_bufs.pop() {
                            Some(b) => b,
                            None => PinnedBuf::zeroed(self.gdn_slot_bytes)?,
                        };
                        v.insert(fresh)
                    }
                };
                runner.evict_gdn_slot_to_host_async(
                    gdn_slot,
                    buf.as_host_mut_ptr(),
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            } else if should_clear_gdn_buf_on_evict(prev_hash, op.block_hash)
                && let Some(old) = self.gdn_bufs.remove(&op.l2_slot_id)
                && self.gdn_free_bufs.len() < MAX_RECYCLED_GDN_HOST_BUFS
            {
                self.gdn_free_bufs.push(old);
            }
            self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
        }

        for op in prefetch_ops {
            if op.l2_slot_id >= self.max_slots {
                bail!(
                    "HiCache prefetch l2_slot_id {} >= max_slots {}",
                    op.l2_slot_id,
                    self.max_slots
                );
            }
            let src = self
                .kv_slab
                .as_host_ptr()
                .byte_add(op.l2_slot_id * self.kv_block_bytes);
            runner.prefetch_kv_block_from_host_async(
                src,
                op.dst_l1_block_id,
                dma_raw,
                &self.dma_done_ev,
            )?;

            if let Some(dst_gdn_slot) = op.dst_gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let buf = self.gdn_bufs.get(&op.l2_slot_id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "HiCache prefetch missing host GDN snapshot for l2_slot_id {}",
                        op.l2_slot_id
                    )
                })?;
                runner.prefetch_gdn_slot_from_host_async(
                    buf.as_host_ptr(),
                    dst_gdn_slot,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            }
        }

        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
    }

    pub(super) fn sync_stream(&self) -> Result<()> {
        self.dma_stream.sync()?;
        Ok(())
    }
}

impl Drop for RankHiCacheHost {
    fn drop(&mut self) {
        let _ = self.dma_stream.sync();
    }
}

/// Per-rank active GPU resources dropped atomically on `WorkerCmd::Sleep` and rebuilt on `Wake`.
/// Field order ensures `GraphCache`, `OverlapRankState`, and `RankHiCacheHost` drop BEFORE
/// `SamplerBuffers` and `ModelRunner`.
pub(super) struct ActiveRankState {
    pub(super) graph_cache: GraphCache,
    pub(super) overlap: OverlapRankState,
    pub(super) hicache_host: Option<RankHiCacheHost>,
    pub(super) sampler_bufs: SamplerBuffers,
    pub(super) runner: Box<dyn ModelRunner>,
    pub(super) captured_decode_buckets: HashSet<usize>,
    pub(super) failed_decode_buckets: HashSet<usize>,
    pub(super) spec_capture_widths: Vec<usize>,
    pub(super) captured_mtp_tiers: HashSet<(usize, usize)>,
    pub(super) failed_mtp_tiers: HashSet<(usize, usize)>,
}

/// Resolves the sorted-descending discrete draft widths (`1..=max_k`) eligible for CUDA Graph
/// capture. Track A (`spec_dynamic == false`) captures ONLY `[max_k]`; Track B (`spec_dynamic ==
/// true`) captures every legal width advertised by `ModelRunner::spec_capture_widths()`.
pub(super) fn resolve_spec_capture_widths(
    max_k: usize,
    spec_dynamic: bool,
    runner_widths: Vec<usize>,
) -> Vec<usize> {
    if max_k == 0 {
        return Vec::new();
    }
    if !spec_dynamic {
        return vec![max_k];
    }
    let mut widths: Vec<usize> = runner_widths
        .into_iter()
        .filter(|&k| (1..=max_k).contains(&k))
        .collect();
    if widths.is_empty() {
        widths.push(max_k);
    }
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    widths
}

pub(super) fn query_used_vram(device_id: i32) -> u64 {
    device_query(device_id)
        .ok()
        .map_or(0, |i| i.total_vram_bytes.saturating_sub(i.free_vram_bytes))
}

/// Captures one decode bucket `bucket` in TP lockstep (warmup -> barrier -> capture -> barrier).
/// Every rank executes all barrier waits unconditionally even on warmup/capture error.
pub(super) fn capture_decode_bucket_lockstep(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    strict_fail: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let prep_res = (|| -> Result<onecat_models::GraphCaptureDims> {
        let dims = runner.prepare_graph_capture(&ctx.sess, bucket, stream)?;
        runner.forward_prepared(&ctx.sess, ctx.comm.as_ref(), dims, None, stream)?;
        stream_sync(stream)?;
        Ok(dims)
    })();
    if prep_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    let cap_res = if !ctx.graph_abort.load(Ordering::Acquire)
        && let Ok(dims) = prep_res
    {
        let res = (|| -> Result<()> {
            graph_cache.begin_capture(stream)?;
            let fwd = runner.forward_prepared(&ctx.sess, ctx.comm.as_ref(), dims, None, stream);
            let end = graph_cache.end_capture(bucket as u64, stream);
            fwd?;
            end?;
            Ok(())
        })();
        if res.is_err() {
            ctx.graph_abort.store(true, Ordering::Release);
        }
        res
    } else {
        prep_res.map(|_| ())
    };
    ctx.graph_barrier.wait();

    let aborted = ctx.graph_abort.load(Ordering::Acquire);
    if let Err(e) = cap_res {
        if strict_fail {
            bail!(
                "CUDA Graph capture failed for bucket B={bucket} on rank {}: {e}",
                ctx.rank
            );
        }
        warn!(rank = ctx.rank, bucket, error = %e, "CUDA Graph capture failed; using eager decode");
        return Ok(false);
    }
    if aborted {
        if strict_fail {
            bail!(
                "CUDA Graph capture aborted on peer rank for bucket B={bucket} (rank {})",
                ctx.rank
            );
        }
        return Ok(false);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn capture_mtp_phase(
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    graph_barrier: &Barrier,
    abort: &AtomicBool,
    graph_key: u64,
    stream: OnecatStream,
    prep: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
    fwd: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
) -> Result<()> {
    let prep_res = if !abort.load(Ordering::Acquire) {
        let res = prep(runner);
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        Ok(())
    };
    graph_barrier.wait();

    let cap_res = if !abort.load(Ordering::Acquire) {
        let res = (|| -> Result<()> {
            graph_cache.begin_capture(stream)?;
            let f = fwd(runner);
            let e = graph_cache.end_capture(graph_key, stream);
            f?;
            e?;
            Ok(())
        })();
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        prep_res
    };
    graph_barrier.wait();
    cap_res
}

/// Captures one MTP Draft + Verify + Sync `(bucket, k)` tier in TP lockstep.
/// Every rank executes all barrier waits unconditionally so an error never deadlocks peers.
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_mtp_bucket_lockstep(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    k: usize,
    max_k: usize,
    strict_fail: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let (sess, comm, bar, abort) = (
        &ctx.sess,
        ctx.comm.as_ref(),
        &ctx.graph_barrier,
        &ctx.mtp_graph_abort,
    );
    let b = bucket;
    runner.set_mtp_capture_width(k);
    let draft_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k),
        stream,
        |r| {
            r.prepare_mtp_draft_capture(sess, b, stream)?;
            r.forward_mtp_draft_prepared(sess, comm, b, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_draft_prepared(sess, comm, b, stream),
    );
    let verify_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k),
        stream,
        |r| {
            r.prepare_mtp_verify_capture(sess, b, stream)?;
            r.forward_mtp_verify_prepared(sess, comm, b, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_verify_prepared(sess, comm, b, stream),
    );
    let sync_res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k),
        stream,
        |r| {
            r.prepare_mtp_sync_capture(sess, b, stream)?;
            r.forward_mtp_sync_prepared(sess, comm, b, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_sync_prepared(sess, comm, b, stream),
    );
    runner.set_mtp_capture_width(max_k);

    let aborted = ctx.mtp_graph_abort.load(Ordering::Acquire);
    ctx.graph_barrier.wait();
    if ctx.rank == 0 {
        ctx.mtp_graph_abort.store(false, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    if let Err(e) = draft_res.and(verify_res).and(sync_res) {
        if strict_fail {
            bail!(
                "MTP CUDA Graph capture failed for B={bucket} k={k} on rank {}: {e}",
                ctx.rank
            );
        }
        warn!(
            rank = ctx.rank,
            bucket,
            k,
            error = %e,
            "MTP CUDA Graph capture failed for tier; skipping tier"
        );
        return Ok(false);
    }
    if aborted {
        if strict_fail {
            bail!(
                "MTP CUDA Graph capture aborted on peer rank for B={bucket} k={k} (rank {})",
                ctx.rank
            );
        }
        return Ok(false);
    }
    Ok(true)
}

/// Barrier-safe rank initialization & eager CUDA Graph capture shared by boot and `Wake`.
/// If any rank fails during weight load or buffer allocation, it sets `ctx.init_failed` and
/// still participates in the post-init barrier so peer ranks abort cleanly without deadlocking.
pub(super) fn rank_worker_init(ctx: &RankCtx) -> Result<(ActiveRankState, RankInitReport)> {
    let init_res = (|| -> Result<_> {
        ctx.sess.bind_thread()?;

        // Start optional rank-local sidecar page-cache warm-up BEFORE WeightArena loading
        // so large host sidecar warm-up overlaps 100% with parallel `.1cw` H2D load.
        start_rank_sidecar_prefetch(&ctx.model_cfg, &ctx.config.pack_dir, ctx.rank);

        let load_opts = LoadOptions {
            loader_threads: ctx.config.loader_threads,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024,
            repack_qpn2: ctx.config.repack_qpn2_on_load,
            strict_plan: ctx.config.strict_plan,
        };

        let arena = WeightArena::load_rank(
            &ctx.sess,
            ctx.comm.as_ref(),
            &ctx.config.pack_dir,
            ctx.rank,
            ctx.world_size,
            &load_opts,
        )?;
        let timings = arena.timings.clone();

        let mut rank_plan = ctx.plan.clone();
        let after_load = device_query(ctx.sess.device_id())?;
        rank_plan.vram = ctx.plan.vram.for_loaded_rank(
            arena.manifest.arena_bytes,
            after_load.free_vram_bytes,
            ctx.plan.block_size,
        );
        let runner = build_model_runner(&ctx.sess, arena, &ctx.model_cfg, &rank_plan, ctx.rank)?;
        // Different ranks may downsize the draft batch differently. Capture exactly the same
        // set of graphs on every rank or a larger rank can deadlock at its next barrier.
        ctx.spec_batch_limit.fetch_min(
            if runner.has_mtp() {
                runner.mtp_max_batch()
            } else {
                0
            },
            Ordering::AcqRel,
        );
        let graph_cache = GraphCache::new(&ctx.sess)?;

        let stream = ctx.sess.compute_stream();
        let max_batch = ctx
            .plan
            .graph_buckets
            .iter()
            .copied()
            .max()
            .unwrap_or(ctx.plan.max_concurrency)
            .max(ctx.plan.max_concurrency)
            .max(1);
        let max_rows =
            max_batch.max(runner.mtp_max_batch().max(16) * (runner.mtp_steps().max(7) + 1));
        let overlap = OverlapRankState::alloc(&ctx.sess, max_batch, stream)?;
        let has_recurrent_prefix_state = ctx
            .model_cfg
            .has_recurrent_prefix_state(runner.num_gdn_prefix_slots());
        let hicache_host = RankHiCacheHost::alloc(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            &ctx.plan,
            has_recurrent_prefix_state,
            runner.as_ref(),
        )?;
        let sampler_bufs = SamplerBuffers::alloc(
            &ctx.sess,
            ctx.rank,
            ctx.world_size,
            max_batch,
            max_rows,
            ctx.model_cfg.vocab_size,
            stream,
        )?;
        Ok((
            timings,
            runner,
            graph_cache,
            overlap,
            hicache_host,
            sampler_bufs,
            max_batch,
        ))
    })();

    if init_res.is_err() {
        ctx.init_failed.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();

    if ctx.init_failed.load(Ordering::Acquire) {
        return match init_res {
            Err(e) => Err(e),
            Ok(_) => bail!(
                "peer rank failed during initialization; aborting rank {} cleanly",
                ctx.rank
            ),
        };
    }

    let (timings, mut runner, graph_cache, overlap, hicache_host, sampler_bufs, max_batch) =
        init_res?;
    let stream = ctx.sess.compute_stream();
    // Eagerly initialize rank-lockstep P2P collective pools (e.g. Qwen4 HcPeerPool) at boot/wake
    // before any concurrent Mini-PD Prefill Lane starts, eliminating runtime cudaMalloc/cudaMemset.
    runner.warmup_comm(&ctx.sess, ctx.comm.as_ref(), stream)?;
    stream_sync(stream)?;

    // 1. Priority Eager capture ONLY [1, 2, 4] at boot; larger buckets capture lazily on first use.
    let before_graph = query_used_vram(ctx.sess.device_id());
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let mut captured_decode_buckets = HashSet::new();
    let mut failed_decode_buckets = HashSet::new();
    let eager_decode = GraphBucketPolicy::priority_eager_with_lazy(max_batch)
        .select_eager_buckets(&ctx.plan.graph_buckets);
    if ctx.plan.enable_cudagraph {
        for bucket in eager_decode {
            let ok = capture_decode_bucket_lockstep(
                ctx,
                runner.as_mut(),
                &graph_cache,
                bucket,
                ctx.config.strict_plan,
                stream,
            )?;
            if !ok {
                failed_decode_buckets.insert(bucket);
                break;
            }
            captured_buckets.push(bucket);
            captured_decode_buckets.insert(bucket);
        }
    }
    let lazy_buckets = if ctx.plan.enable_cudagraph && !ctx.graph_abort.load(Ordering::Acquire) {
        ctx.plan.graph_buckets.clone()
    } else {
        captured_buckets.clone()
    };

    // 2. Priority Eager multi-K MTP capture for [1, 2, 4] at boot; larger buckets capture lazily.
    let mut mtp_captured_buckets = Vec::new();
    let mut captured_mtp_tiers = HashSet::new();
    let mut failed_mtp_tiers = HashSet::new();
    let mut captured_spec_ks: Vec<(usize, Vec<usize>)> = Vec::new();
    let mtp_max_b = ctx.spec_batch_limit.load(Ordering::Acquire);
    let max_k = runner.mtp_steps();
    let spec_capture_widths = if runner.has_mtp() {
        resolve_spec_capture_widths(max_k, ctx.plan.spec_dynamic, runner.spec_capture_widths())
    } else {
        Vec::new()
    };
    let all_mtp: Vec<usize> = MTP_GRAPH_BUCKETS
        .into_iter()
        .filter(|&b| b <= mtp_max_b)
        .collect();
    let mut mtp_aborted = false;
    if ctx.plan.enable_cudagraph && runner.has_mtp() && !spec_capture_widths.is_empty() {
        let eager_mtp =
            GraphBucketPolicy::priority_eager_with_lazy(mtp_max_b).select_eager_buckets(&all_mtp);
        let mut eager_ok = false;
        let widths_for = |r: &dyn ModelRunner, b: usize| {
            let ws = r.spec_capture_widths_for_bucket(b);
            resolve_spec_capture_widths(max_k, ctx.plan.spec_dynamic, ws)
        };
        for &bucket in &eager_mtp {
            let b_widths = widths_for(runner.as_ref(), bucket);
            let primary_k = b_widths.first().copied().unwrap_or(max_k);
            let mut ok_ks = Vec::with_capacity(b_widths.len());
            for &k in &b_widths {
                let ok = capture_mtp_bucket_lockstep(
                    ctx,
                    runner.as_mut(),
                    &graph_cache,
                    bucket,
                    k,
                    max_k,
                    ctx.config.strict_plan,
                    stream,
                )?;
                if ok {
                    captured_mtp_tiers.insert((bucket, k));
                    ok_ks.push(k);
                } else {
                    failed_mtp_tiers.insert((bucket, k));
                    if k == primary_k {
                        mtp_aborted = true;
                        break;
                    }
                }
            }
            if mtp_aborted {
                break;
            }
            if !ok_ks.is_empty() {
                if ok_ks.contains(&primary_k) {
                    mtp_captured_buckets.push(bucket);
                }
                eager_ok = true;
                captured_spec_ks.push((bucket, ok_ks));
            }
        }
        runner.set_mtp_capture_width(max_k);
        if !mtp_aborted && eager_ok {
            for &bucket in &all_mtp {
                if !eager_mtp.contains(&bucket) {
                    let lazy_ks = widths_for(runner.as_ref(), bucket);
                    if !lazy_ks.is_empty() {
                        captured_spec_ks.push((bucket, lazy_ks));
                    }
                }
            }
        }
    }
    let mtp_lazy_buckets = if ctx.plan.enable_cudagraph && runner.has_mtp() && !mtp_aborted {
        all_mtp
    } else {
        mtp_captured_buckets.clone()
    };

    let graph_s = t_graph.elapsed().as_secs_f64();
    let after_graph = device_query(ctx.sess.device_id())?;
    let used = after_graph
        .total_vram_bytes
        .saturating_sub(after_graph.free_vram_bytes);
    info!(
        rank = ctx.rank,
        usable_blocks = runner.usable_kv_blocks(),
        graph_growth_bytes = used.saturating_sub(before_graph),
        free_bytes = after_graph.free_vram_bytes,
        spec_batch_limit = mtp_max_b,
        "measured resident capacity after eager graph capture"
    );
    let report = RankInitReport {
        accel: runner.accel_profile().cloned(),
        rank: ctx.rank,
        timings,
        graph_s,
        captured_buckets,
        lazy_buckets,
        mtp_steps: runner.mtp_steps(),
        mtp_max_batch: mtp_max_b,
        mtp_captured_buckets,
        mtp_lazy_buckets,
        captured_spec_ks,
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_gdn_prefix_slots: runner.num_gdn_prefix_slots(),
        gdn_prefix_slot_start: runner.gdn_prefix_slot_start(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        kv_host_bytes_per_block: runner.kv_host_bytes_per_block(),
        gdn_host_bytes_per_slot: runner.gdn_host_bytes_per_slot(),
        supports_embeddings: runner.supports_embeddings(),
        has_vision_tower: runner.has_vision_tower(),
    };
    let state = ActiveRankState {
        graph_cache,
        overlap,
        hicache_host,
        sampler_bufs,
        runner,
        captured_decode_buckets,
        failed_decode_buckets,
        spec_capture_widths,
        captured_mtp_tiers,
        failed_mtp_tiers,
    };
    Ok((state, report))
}

#[cfg(test)]
mod tests {
    use super::{resolve_spec_capture_widths, should_clear_gdn_buf_on_evict};

    #[test]
    fn gdn_host_buf_cleared_only_when_l2_slot_reassigned_to_different_hash() {
        assert!(!should_clear_gdn_buf_on_evict(None, 0xAAAA));
        assert!(!should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xAAAA));
        assert!(should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xBBBB));
    }

    #[test]
    fn resolve_spec_capture_widths_respects_track_a_and_sanitizes_track_b() {
        assert!(resolve_spec_capture_widths(0, true, vec![7, 3, 1]).is_empty());
        assert_eq!(
            resolve_spec_capture_widths(7, false, vec![7, 3, 1]),
            vec![7]
        );
        assert_eq!(
            resolve_spec_capture_widths(7, true, vec![1, 7, 3, 3, 0, 9]),
            vec![7, 3, 1]
        );
        assert_eq!(resolve_spec_capture_widths(4, true, vec![]), vec![4]);
    }
}
