// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Single-Process Multi-Thread TP1/TP2/TP4 Engine with Fixed-Bucket CUDA Graphs
// and Full MTP k=1..4 Speculative Decoding.

mod lane_boot;
mod lane_worker;
mod lora;
mod pp_loop;
mod rank_worker;
mod rank_worker_init;
pub(crate) mod sampler;
mod submit;
pub use lora::LoraAdapter;
mod single_node;
mod single_node_control;
mod single_node_dispatch;
pub mod telemetry;
mod types;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_models::PoolingStrategy;
use onecat_ops::{Comm, Session, SmPartition, probe_all_devices, verify_abi_version};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{info, warn};

use crate::pp_worker::{PpClusterGeometry, PpCoordinator};
use crate::request::{
    CancellationToken, GenerateRequest, GenerationHandle, SamplingParams, TokenMaskProvider,
    VisionImageInput,
};
use crate::scheduler::ContinuousScheduler;
use crate::scheduler::hybrid_checkpoint::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;

use self::pp_loop::pp_coordinator_loop;
use self::rank_worker::rank_worker_main;
use self::single_node::coordinator_loop;
pub use self::telemetry::{
    RadixDigestInfo, ResidentKvSummary, SpecGpuTimingSample, SpecGpuTimingSummary, SpecRoundSample,
    SpecSteadySummary, SpecTelemetryStats, StartupBreakdown,
};
use self::telemetry::{build_single_node_startup, print_ready_and_kv_banner};
use self::types::{
    ControlCmd, RankInitReport, SchedulerRebuildConfig, SharedState, WorkerCmd, WorkerResult,
    intersect_captured_spec_ks, update_stats,
};
pub use self::types::{EngineStats, SleepReport, SleepState, WakeReport};

#[cfg(test)]
pub(crate) use self::submit::build_ngram_seed_step;

const DEFAULT_SLEEP_DRAIN_TIMEOUT: Duration = Duration::from_secs(60);
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Own TP threads during all fallible boot operations. On failure the CUDA resources
/// must be released before the caller can retry or the process starts unloading CUDA.
#[derive(Default)]
struct StartingRanks {
    txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    handles: Vec<JoinHandle<()>>,
}
fn stop_ranks(txs: &[std_mpsc::Sender<WorkerCmd>], handles: &mut Vec<JoinHandle<()>>) {
    for tx in txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for worker in handles.drain(..) {
        let _ = worker.join();
    }
}
impl Drop for StartingRanks {
    fn drop(&mut self) {
        stop_ranks(&self.txs, &mut self.handles);
    }
}

pub struct OnecatEngine {
    loras: lora::Registry,
    config: EngineConfig,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    startup: StartupBreakdown,
    tokenizer: Arc<Tokenizer>,
    eos_token_ids: Vec<i32>,
    shared: Arc<SharedState>,
    coordinator: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    worker_txs: Vec<std_mpsc::Sender<WorkerCmd>>,
}

impl OnecatEngine {
    /// Boots the single-process multi-thread TP1/TP2/TP4 engine:
    /// probe -> plan -> sessions -> NVLink P2P comm -> parallel .1cw load -> CUDA graph capture.
    pub fn start(config: EngineConfig) -> Result<Self> {
        let t_total = Instant::now();
        let t_boot = Instant::now();

        let abi = verify_abi_version()?;
        if config.pp_size <= 1 {
            onecat_ops::ensure_eager_cuda_module_loading();
        }
        let hw_infos = probe_all_devices()?;
        let model_cfg = ModelConfig::from_engine_config(&config)?;
        let mut plan = SM70ExecutionPlan::resolve(&config, &hw_infos, &model_cfg)?;
        if plan.prefill_lane.enabled {
            let all_supported = plan.devices.iter().all(|&dev| {
                SmPartition::supported(dev)
                    .map(|s| s.supported)
                    .unwrap_or(false)
            });
            plan.prefill_lane.apply_driver_support(all_supported);
        }
        plan.print_manifest();
        info!(abi_version = abi, "verified lib1cat_sm70.so ABI");

        let tok_path = {
            let primary = config.model_path.join("tokenizer.json");
            let packed = config.pack_dir.join("tokenizer.json");
            if primary.is_file() {
                primary
            } else if packed.is_file() {
                packed
            } else {
                primary
            }
        };
        if let Some(msg) = onecat_weights::detect_stale_gguf_tokenizer_pack(&config.pack_dir) {
            warn!("{msg}");
        }
        let tokenizer = Arc::new(
            Tokenizer::from_file(&tok_path)
                .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", tok_path.display()))?,
        );

        let mut eos_token_ids = model_cfg.eos_token_ids.clone();
        for &id in model_cfg.family.extra_eos_token_ids() {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        // Multi-node Pipeline-Parallel path (PP > 1, Stage 0 coordinator).
        if config.pp_size > 1 {
            let (
                pp_coord,
                mut startup,
                PpClusterGeometry {
                    usable_kv_blocks,
                    usable_gdn_slots,
                    num_prefix_slots,
                    captured_buckets,
                    graph_max_kv_len,
                },
            ) = PpCoordinator::start(&config, &model_cfg, &plan)?;
            plan.reconcile_context(&config, usable_kv_blocks)?;
            startup.kv_resident = ResidentKvSummary::from_post_load(
                &plan,
                usable_kv_blocks,
                0,
                vec![usable_kv_blocks],
                usable_gdn_slots,
                num_prefix_slots,
            );
            print_ready_and_kv_banner(&startup, &config, &model_cfg, &plan);

            let shared = Arc::new(SharedState::new(EngineStats {
                ready_secs: startup.total_ready_s,
                kv_blocks_free: usable_kv_blocks,
                kv_blocks_total: usable_kv_blocks,
                mtp_steps: startup.mtp_steps,
                ..EngineStats::default()
            }));

            // Enable bit-exact RadixAttention prefix caching with dedicated Window-Ring + C2
            // prefix tail snapshot slots (`[usable_gdn_slots + 1 .. + num_prefix_slots)`).
            let has_recurrent_prefix_state = model_cfg.has_recurrent_prefix_state(num_prefix_slots);
            let allow_prefix_reuse = plan.enable_prefix_cache
                && (model_cfg.num_gdn_layers() == 0
                    || (has_recurrent_prefix_state && num_prefix_slots > 0));
            plan.enable_prefix_cache = allow_prefix_reuse;
            let kv_pool = PagedKvPool::new(usable_kv_blocks, plan.block_size, allow_prefix_reuse)
                .with_dcp_size(plan.dcp_size);
            let mut scheduler = ContinuousScheduler::new(
                kv_pool,
                usable_gdn_slots,
                plan.max_concurrency,
                plan.prefill_chunk,
                plan.max_context,
                allow_prefix_reuse,
                0,
                0,
                eos_token_ids.clone(),
            )
            .with_vocab_size(model_cfg.vocab_size)
            .with_model_family(model_cfg.family)
            .with_pp_stages(plan.pp_size)
            .with_spec_dynamic(plan.spec_dynamic);
            if allow_prefix_reuse && has_recurrent_prefix_state && num_prefix_slots > 0 {
                let policy = SparseCheckpointPolicy::sparse_default()
                    .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
                scheduler = scheduler
                    .with_hybrid_prefix_cache((usable_gdn_slots + 1) as i32, num_prefix_slots)
                    .with_sparse_checkpoint_policy(policy);
            }

            let coord_shared = Arc::clone(&shared);
            let coord_tok = Arc::clone(&tokenizer);
            let pp_mtp_steps = startup.mtp_steps;
            let coordinator = thread::Builder::new()
                .name("onecat-pp-scheduler".to_string())
                .spawn(move || {
                    pp_coordinator_loop(
                        scheduler,
                        coord_shared,
                        coord_tok,
                        pp_coord,
                        captured_buckets,
                        graph_max_kv_len,
                        pp_mtp_steps,
                    );
                })
                .context("failed to spawn PP scheduler coordinator thread")?;

            return Ok(Self {
                loras: Default::default(),
                config,
                model_cfg,
                plan,
                startup,
                tokenizer,
                eos_token_ids,
                shared,
                coordinator: Some(coordinator),
                workers: Vec::new(),
                worker_txs: Vec::new(),
            });
        }

        let devices = plan.devices.clone();
        let world_size = devices.len();
        onecat_weights::WeightArena::validate_pack(&config.pack_dir, world_size, 1, 0)?;
        let mut sessions: Vec<Session> = if world_size > 1 {
            let results: Vec<Result<Session>> = thread::scope(|s| {
                let handles: Vec<_> = devices
                    .iter()
                    .copied()
                    .map(|dev_id| s.spawn(move || Ok(Session::new(dev_id)?)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(anyhow::anyhow!("Session::new thread panicked"))
                        })
                    })
                    .collect()
            });
            results.into_iter().collect::<Result<Vec<_>>>()?
        } else {
            devices
                .iter()
                .map(|&dev_id| Ok(Session::new(dev_id)?))
                .collect::<Result<Vec<_>>>()?
        };

        let mut comms: Vec<Option<Comm>> = if world_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };
        let boot_s = t_boot.elapsed().as_secs_f64();

        let graph_barrier = Arc::new(Barrier::new(world_size));
        let init_failed = Arc::new(AtomicBool::new(false));
        let spec_batch_limit = Arc::new(AtomicUsize::new(usize::MAX));
        let graph_abort = Arc::new(AtomicBool::new(false));
        let mtp_graph_abort = Arc::new(AtomicBool::new(false));
        let (init_tx, init_rx) = std_mpsc::channel::<Result<RankInitReport>>();
        let mut starting = StartingRanks::default();
        let mut worker_done_rxs = Vec::with_capacity(world_size);
        // On a spawn error the guard unlocks before StartingRanks drops. No partial
        // group may enter a collective or wait at a full-world barrier.
        let launch = Arc::new(parking_lot::Mutex::new(false));
        let mut ready = launch.lock();

        // Spawn 1 dedicated OS thread per GPU rank
        for rank in 0..world_size {
            let sess = sessions.remove(0);
            let comm = comms.remove(0);
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
            let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
            starting.txs.push(cmd_tx);
            let launch_gate = Arc::clone(&launch);
            worker_done_rxs.push(done_rx);

            let cfg_clone = config.clone();
            let model_cfg_clone = model_cfg.clone();
            let plan_clone = plan.clone();
            let barrier_clone = Arc::clone(&graph_barrier);
            let init_failed_clone = Arc::clone(&init_failed);
            let limit_clone = Arc::clone(&spec_batch_limit);
            let abort_clone = Arc::clone(&graph_abort);
            let mtp_abort_clone = Arc::clone(&mtp_graph_abort);
            let init_tx_clone = init_tx.clone();

            let handle = thread::Builder::new()
                .name(format!("onecat-rank-{rank}"))
                .spawn(move || {
                    if !*launch_gate.lock() {
                        return;
                    }
                    rank_worker_main(
                        rank,
                        world_size,
                        sess,
                        comm,
                        cfg_clone,
                        model_cfg_clone,
                        plan_clone,
                        barrier_clone,
                        init_failed_clone,
                        limit_clone,
                        abort_clone,
                        mtp_abort_clone,
                        init_tx_clone,
                        cmd_rx,
                        done_tx,
                    );
                })
                .with_context(|| format!("failed to spawn rank {rank} OS worker thread"))?;
            starting.handles.push(handle);
        }
        *ready = true;
        drop(ready);
        drop(init_tx);

        // Wait for all ranks to finish .1cw loading + CUDA graph capture
        let mut reports = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let rep = init_rx
                .recv()
                .context("rank worker channel closed unexpectedly during startup")??;
            reports.push(rep);
        }
        reports.sort_by_key(|r| r.rank);
        let total_ready_s = t_total.elapsed().as_secs_f64();
        let lazy_buckets = reports[0].lazy_buckets.clone();
        let active_mtp_steps = reports.iter().map(|r| r.mtp_steps).min().unwrap_or(0);
        if let Some(accel) = &reports[0].accel {
            plan.accel = accel.clone();
        }
        plan.accel.spec_draft_steps = active_mtp_steps;
        plan.mtp_steps = active_mtp_steps;
        let active_mtp_max_batch = reports.iter().map(|r| r.mtp_max_batch).min().unwrap_or(0);
        let mtp_lazy_buckets = if active_mtp_steps > 0 {
            reports[0].mtp_lazy_buckets.clone()
        } else {
            Vec::new()
        };
        let captured_spec_ks = intersect_captured_spec_ks(&reports, active_mtp_steps);
        let (limiting_rank, usable_kv_blocks) = reports
            .iter()
            .min_by_key(|r| r.usable_kv_blocks)
            .map(|r| (r.rank, r.usable_kv_blocks))
            .unwrap_or((0, plan.vram.num_kv_blocks));
        plan.reconcile_context(&config, usable_kv_blocks)?;
        let usable_gdn_slots = reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(plan.max_concurrency);
        let num_gdn_prefix_slots = reports
            .iter()
            .map(|r| r.num_gdn_prefix_slots)
            .min()
            .unwrap_or(0);
        let gdn_prefix_slot_start = reports
            .first()
            .map_or((usable_gdn_slots + 1) as i32, |r| r.gdn_prefix_slot_start);
        let graph_max_kv_len = reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(0);
        let kv_host_bytes_per_block = reports
            .iter()
            .map(|r| r.kv_host_bytes_per_block)
            .min()
            .unwrap_or(0);
        let gdn_host_bytes_per_slot = reports
            .iter()
            .map(|r| r.gdn_host_bytes_per_slot)
            .min()
            .unwrap_or(0);
        let _supports_embeddings = reports.iter().all(|r| r.supports_embeddings);

        let startup = build_single_node_startup(
            &reports,
            &plan,
            boot_s,
            total_ready_s,
            active_mtp_steps,
            usable_kv_blocks,
            limiting_rank,
            usable_gdn_slots,
            num_gdn_prefix_slots,
        );
        print_ready_and_kv_banner(&startup, &config, &model_cfg, &plan);

        let lane_pool = lane_boot::try_boot_prefill_lane(&mut plan, &devices, &starting.txs);
        let shared = Arc::new(SharedState::new(EngineStats {
            ready_secs: total_ready_s,
            kv_blocks_free: usable_kv_blocks,
            kv_blocks_total: usable_kv_blocks,
            mtp_steps: active_mtp_steps,
            prefill_lane_enabled: plan.prefill_lane.enabled,
            ..EngineStats::default()
        }));

        // Enable bit-exact RadixAttention prefix caching for pure-attention, DeepSeek-V4.1
        // (KV + C2/Engram), and hybrid GDN/SConv models (Qwen3.5/3.8 Dense, Qwen4-MoE, Inkling-2)
        // when dedicated recurrent prefix-snapshot slots are available.
        let has_recurrent_prefix_state = model_cfg.has_recurrent_prefix_state(num_gdn_prefix_slots);
        let uses_ngram_drafter =
            plan.accel.spec.policy == SpecAccelPolicy::NgramLookup && plan.accel.spec.active;
        let sched_cfg = SchedulerRebuildConfig {
            block_size: plan.block_size,
            max_concurrency: plan.max_concurrency,
            prefill_chunk: plan.prefill_chunk,
            max_context: plan.max_context,
            vocab_size: model_cfg.vocab_size,
            hidden_size: model_cfg.hidden_size,
            allow_prefix_reuse_base: plan.enable_prefix_cache,
            has_gdn: has_recurrent_prefix_state,
            model_family: model_cfg.family,
            hicache_cpu_gb: plan.hicache_cpu_gb,
            spec_dynamic: plan.spec_dynamic,
            uses_ngram_drafter,
            tp_size: world_size,
            dcp_size: plan.dcp_size,
            eos_token_ids: eos_token_ids.clone(),
            prefill_lane: plan.prefill_lane.enabled.then(|| plan.prefill_lane.clone()),
        };
        let scheduler = sched_cfg
            .build(
                usable_kv_blocks,
                usable_gdn_slots,
                num_gdn_prefix_slots,
                gdn_prefix_slot_start,
                active_mtp_steps,
                active_mtp_max_batch,
                kv_host_bytes_per_block,
                gdn_host_bytes_per_slot,
            )
            .with_captured_spec_ks(captured_spec_ks);

        let coord_shared = Arc::clone(&shared);
        let coord_tok = Arc::clone(&tokenizer);
        plan.enable_prefix_cache = scheduler.prefix_reuse_enabled();
        plan.spec_dynamic = scheduler.dynamic_spec_enabled();
        let coord_txs = starting.txs.clone();

        let coordinator = thread::Builder::new()
            .name("onecat-scheduler".to_string())
            .spawn(move || {
                coordinator_loop(
                    scheduler,
                    sched_cfg,
                    coord_shared,
                    coord_tok,
                    coord_txs,
                    worker_done_rxs,
                    lazy_buckets,
                    mtp_lazy_buckets,
                    active_mtp_steps,
                    graph_max_kv_len,
                    lane_pool,
                );
            })
            .context("failed to spawn scheduler coordinator thread")?;

        Ok(Self {
            loras: Default::default(),
            config,
            model_cfg,
            plan,
            startup,
            tokenizer,
            eos_token_ids,
            shared,
            coordinator: Some(coordinator),
            workers: std::mem::take(&mut starting.handles),
            worker_txs: std::mem::take(&mut starting.txs),
        })
    }

    pub fn encode_raw(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    pub fn vocab_pieces(&self) -> Vec<String> {
        let vs = self.model_cfg.vocab_size;
        let mut pieces = Vec::with_capacity(vs);
        for id in 0..vs {
            pieces.push(
                self.tokenizer
                    .decode(&[id as u32], false)
                    .unwrap_or_default(),
            );
        }
        pieces
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let formatted = self.model_cfg.family.format_prompt(text);
        let enc = self
            .tokenizer
            .encode(formatted.as_ref(), false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, token_ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter(|&&t| t >= 0)
            .map(|&t| t as u32)
            .collect();
        self.tokenizer
            .decode(&ids, true)
            .map_err(|e| anyhow::anyhow!("tokenizer decode failed: {e}"))
    }

    /// Decodes token IDs without stripping special tokens (matches OpenAI/vLLM `top_logprobs` labels).
    pub fn decode_raw(&self, token_ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter(|&&t| t >= 0)
            .map(|&t| t as u32)
            .collect();
        self.tokenizer
            .decode(&ids, false)
            .map_err(|e| anyhow::anyhow!("tokenizer raw decode failed: {e}"))
    }

    /// Decodes one token ID into `(raw_label, raw_content_bytes)` for OpenAI Chat `logprobs`,
    /// preserving split-UTF-8 byte fragments and returning `None` bytes for special tokens.
    pub fn decode_token_with_raw_bytes(&self, token_id: i32) -> (String, Option<Vec<u8>>) {
        if token_id < 0 {
            return (String::new(), None);
        }
        crate::scheduler::decode_token_with_raw_bytes(&self.tokenizer, token_id as u32)
    }

    pub fn stats(&self) -> EngineStats {
        self.shared.snapshot_stats()
    }

    pub fn set_spec_gpu_timing(&self, enabled: bool) {
        self.shared
            .spec_gpu_timing_enabled
            .store(enabled, Ordering::Release);
        if !enabled {
            self.shared.spec_gpu_samples.lock().clear();
        }
    }

    pub fn drain_spec_gpu_timing_samples(&self) -> Vec<SpecGpuTimingSample> {
        std::mem::take(&mut *self.shared.spec_gpu_samples.lock())
    }

    pub fn drain_spec_round_samples(&self) -> Vec<SpecRoundSample> {
        std::mem::take(&mut *self.shared.spec_round_samples.lock())
    }

    pub fn startup(&self) -> &StartupBreakdown {
        &self.startup
    }

    pub fn plan(&self) -> &SM70ExecutionPlan {
        &self.plan
    }

    pub fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn served_name(&self) -> String {
        self.config.effective_served_name()
    }

    /// Returns a lightweight digest of this worker's KV / RadixCache / L2 HiCache block state.
    pub fn radix_digest_info(&self) -> RadixDigestInfo {
        let st = self.stats();
        let l1_blocks = st.kv_blocks_total.saturating_sub(st.kv_blocks_free);
        let hot_hashes = self.shared.radix_digest_hashes.read().clone();
        RadixDigestInfo {
            worker_id: self.served_name(),
            block_size: self.plan.block_size,
            hash_kind: "token_chain_v1".to_string(),
            l1_blocks,
            l2_blocks: st.hicache_l2_blocks,
            hot_hashes,
        }
    }

    /// Computes real GPU last-layer hidden-state L2-normalized embeddings for pre-tokenized
    /// sequences, returning `(embedding, tokens)` per input with optional Matryoshka `dimensions`
    /// truncation. Returns an `embeddings_unsupported:` error if the loaded model runner or
    /// execution mode does not support native hidden-state embeddings.
    pub fn embed_token_sequences(
        &self,
        token_seqs: &[Vec<i32>],
        dimensions: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>> {
        if self.config.pp_size > 1 {
            bail!(
                "embeddings_unsupported: pipeline-parallel mode (pp_size={}) does not support native GPU hidden-state embeddings",
                self.config.pp_size
            );
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if self.is_sleeping() {
            bail!("engine is currently sleeping (GPU weights released)");
        }
        let hidden_size = self.model_cfg.hidden_size.max(1);
        if let Some(dim) = dimensions
            && (dim == 0 || dim > hidden_size)
        {
            bail!("dimensions must be in 1..={hidden_size} (got {dim})");
        }
        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared.push_control_cmd(ControlCmd::Embed {
            token_seqs: token_seqs.to_vec(),
            pooling: PoolingStrategy::Mean,
            dimensions,
            reply_tx,
        })?;
        reply_rx
            .recv()
            .context("scheduler coordinator stopped while computing embeddings")?
    }

    /// Tokenizes `inputs` and computes L2-normalized embeddings, returning `(embedding, prompt_tokens)`
    /// per input with optional Matryoshka `dimensions` truncation.
    pub fn embed_texts(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>> {
        let mut token_seqs = Vec::with_capacity(inputs.len());
        for text in inputs {
            token_seqs.push(self.encode_raw(text)?);
        }
        self.embed_token_sequences(&token_seqs, dimensions)
    }

    pub fn is_sleeping(&self) -> bool {
        self.shared.sleeping.load(Ordering::Acquire)
    }

    pub fn is_alive(&self) -> bool {
        !self.shared.coordinator_exited.load(Ordering::Acquire)
            && !self.shared.shutdown.load(Ordering::Acquire)
    }

    pub fn sleep_state(&self) -> SleepState {
        *self.shared.sleep_state.read()
    }

    /// Rejects new incoming submissions immediately, drains active in-flight requests cleanly,
    /// and releases GPU weights, KV cache, and CUDA Graphs across all TP ranks in lockstep.
    pub fn sleep(&self) -> Result<SleepReport> {
        self.sleep_with_timeout(DEFAULT_SLEEP_DRAIN_TIMEOUT)
    }

    pub fn sleep_with_timeout(&self, drain_timeout: Duration) -> Result<SleepReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        if !self.loras.is_empty() {
            bail!("lora_in_use: unload adapters before sleep");
        }
        if self.config.pp_size > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if let SleepState::Sleeping { freed_vram_bytes } = *self.shared.sleep_state.read() {
            let rem = self
                .shared
                .last_remaining_vram_bytes
                .load(Ordering::Acquire);
            return Ok(SleepReport {
                sleeping: true,
                freed_vram_mb: freed_vram_bytes as f64 / BYTES_PER_MIB,
                remaining_vram_mb: rem as f64 / BYTES_PER_MIB,
            });
        }

        self.shared.sleeping.store(true, Ordering::SeqCst);
        let (reply_tx, reply_rx) = std_mpsc::channel();
        if let Err(e) = self.shared.push_control_cmd(ControlCmd::Sleep {
            drain_timeout,
            reply_tx,
        }) {
            self.shared.sleeping.store(false, Ordering::SeqCst);
            return Err(e);
        }

        match reply_rx.recv() {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(e)) => {
                self.shared.sleeping.store(false, Ordering::SeqCst);
                Err(e)
            }
            Err(_) => {
                self.shared.sleeping.store(false, Ordering::SeqCst);
                bail!("scheduler coordinator stopped while entering sleep")
            }
        }
    }

    /// Reloads `.1cw` weights from NVMe pack dir, rebuilds model runners and priority CUDA Graphs
    /// across all TP ranks in lockstep, and resumes serving.
    pub fn wake(&self) -> Result<WakeReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        if self.config.pp_size > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if matches!(*self.shared.sleep_state.read(), SleepState::Awake)
            && !self.shared.sleeping.load(Ordering::Acquire)
        {
            return Ok(WakeReport {
                sleeping: false,
                wake_s: 0.0,
            });
        }

        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::Wake { reply_tx })?;

        reply_rx
            .recv()
            .context("scheduler coordinator stopped while waking from sleep")?
    }

    pub fn shutdown(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::SeqCst) {
            return;
        }
        self.shared.wake.notify_all();
        if let Some(coord) = self.coordinator.take() {
            let _ = coord.join();
        }
        stop_ranks(&self.worker_txs, &mut self.workers);
    }
}

impl Drop for OnecatEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Derives HuggingFace `mrope_position_deltas = max_coord + 1 - seq_len` from prompt 3D M-RoPE
/// coordinates for backward-compatible callers of `submit_multimodal_mrope`.
fn derive_mrope_position_delta(positions: &[[i32; 3]]) -> i32 {
    if positions.is_empty() {
        return 0;
    }
    let max_coord = positions
        .iter()
        .flat_map(|p| p.iter().copied())
        .max()
        .unwrap_or(0);
    max_coord + 1 - positions.len() as i32
}
