// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Clap CLI Argument Definitions (`onecat` subcommands).

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use onecat_plan::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, DEFAULT_SCHEDULE_CONSERVATIVENESS,
    EXPERT_OFFLOAD_FRACTION_ENV, EXPERT_OFFLOAD_PROFILE_ENV, ExpertOffloadSettings,
    HybridCheckpointLevelKind, PdRole, RadixEvictionPolicyKind, SchedulePolicyKind,
    SchedulerPolicyConfig,
};

/// Routed-expert host offload (GGUF packs), shared across `plan`, `bench`, and `serve`.
#[derive(Args, Debug, Clone, Default)]
pub(crate) struct ExpertOffloadArgs {
    /// Share of each layer's routed experts kept in pinned host memory and read by the GPU over
    /// PCIe instead of from VRAM (GGUF packs; e.g. 0.32; 0 = all experts on the GPU).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) expert_offload_fraction: f32,
    /// JSON routing profile (per layer, one count per expert): the most routed experts stay on
    /// the GPU. Default: the lowest expert ids stay.
    #[arg(long)]
    pub(crate) expert_offload_profile: Option<PathBuf>,
    /// With an offload: KV cache (GiB per rank) kept free when spare device slots for the
    /// offloaded experts are sized from VRAM left after the load (default 1.5), or `off` to read
    /// offloaded experts in place over PCIe only (no device slot cache).
    #[arg(long)]
    pub(crate) expert_cache_min_kv_gib: Option<String>,
}

impl ExpertOffloadArgs {
    /// Hands the flags to the planner and the rank loaders (`ONECAT_EXPERT_OFFLOAD_FRACTION` /
    /// `_PROFILE`); without flags, variables already in the environment stay in force.
    pub(crate) fn export(&self) -> anyhow::Result<()> {
        if let Some(v) = &self.expert_cache_min_kv_gib {
            onecat_plan::parse_expert_cache_min_kv(Some(v))?;
            // SAFETY: as below: set while parsing the command line, before any other thread.
            unsafe { std::env::set_var(onecat_plan::EXPERT_CACHE_MIN_KV_ENV, v) };
        }
        if self.expert_offload_fraction == 0.0 && self.expert_offload_profile.is_none() {
            return Ok(());
        }
        let fraction = self.expert_offload_fraction.to_string();
        let profile = self.expert_offload_profile.clone();
        ExpertOffloadSettings::parse(Some(&fraction), profile.clone())?;
        // SAFETY: set once while parsing the command line, before any engine, rank or CUDA
        // thread reads the environment (as `ensure_eager_cuda_module_loading` does).
        unsafe {
            std::env::set_var(EXPERT_OFFLOAD_FRACTION_ENV, &fraction);
            if let Some(p) = &profile {
                std::env::set_var(EXPERT_OFFLOAD_PROFILE_ENV, p);
            }
        }
        Ok(())
    }
}

/// SGLang-aligned scheduler & unified prefix-cache CLI knobs shared across `plan`, `bench`, and `serve`.
#[derive(Args, Debug, Clone)]
pub(crate) struct SchedulerCliArgs {
    /// Waiting-queue scheduling policy: `lpm` (Longest Prefix Match, default) or `fcfs`.
    #[arg(long, default_value = "lpm")]
    pub(crate) schedule_policy: String,
    /// Prefix state-checkpoint eviction policy: `state_cost` (FlashStates, default) or `lru`.
    #[arg(long, default_value = "state_cost")]
    pub(crate) radix_eviction_policy: String,
    /// Multi-turn hybrid checkpoint retention level: `minimal`, `fork_endpoint` (default), or `chunked`.
    #[arg(long, default_value = "fork_endpoint")]
    pub(crate) hybrid_checkpoints_level: String,
    /// Admission KV watermark conservativeness multiplier in [0.0, 4.0] (default: 1.0).
    #[arg(long, default_value_t = DEFAULT_SCHEDULE_CONSERVATIVENESS)]
    pub(crate) schedule_conservativeness: f32,
    /// Share of post-headroom free VRAM allocated to hybrid/SWA prefix state snapshots in [0.05, 0.55] (default: 0.50).
    #[arg(long, default_value_t = DEFAULT_PREFIX_STATE_VRAM_RATIO)]
    pub(crate) prefix_state_vram_ratio: f32,
    /// Disaggregated Prefill/Decode cluster role: `colocated` (default), `prefill`, or `decode`.
    #[arg(long, default_value = "colocated")]
    pub(crate) pd_role: String,
}

impl SchedulerCliArgs {
    pub(crate) fn into_policy_config(self) -> anyhow::Result<SchedulerPolicyConfig> {
        let cfg = SchedulerPolicyConfig {
            schedule_policy: SchedulePolicyKind::parse_str(&self.schedule_policy)?,
            radix_eviction_policy: RadixEvictionPolicyKind::parse_str(&self.radix_eviction_policy)?,
            hybrid_checkpoints_level: HybridCheckpointLevelKind::parse_str(
                &self.hybrid_checkpoints_level,
            )?,
            schedule_conservativeness: self.schedule_conservativeness,
            prefix_state_vram_ratio: self.prefix_state_vram_ratio,
            pd_role: PdRole::parse_str(&self.pd_role)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "onecat",
    version,
    about = "1CatRT — Pure Rust + AOT CUDA SM70 (Tesla V100) Inference Engine"
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Subcommand, Debug)]
pub(crate) enum CacheAction {
    /// List cached `.1cw` weight packs with rank counts and disk usage.
    Ls {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Remove all cached `.1cw` weight packs.
    Clear {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
}

/// Prefix construction strategy across `--prefill-lens` tiers in `onecat bench`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BenchPrefixMode {
    /// Distinct per-tier, per-stream prefixes so each tier measures cold prefill without prior KV reuse.
    Cold,
    /// Shared per-stream prefix across tiers to explicitly benchmark RadixCache prefix hits.
    Warm,
}

impl BenchPrefixMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Warm => "warm",
        }
    }
}

#[derive(Subcommand, Debug)]
pub(crate) enum Commands {
    /// Probe all V100 GPUs, verify C ABI, SM clocks, ECC, and NVLink full-mesh topology.
    Doctor {
        #[arg(long, default_value_t = 1200)]
        min_sm_clock: i32,
        /// Emit machine-readable JSON diagnostics (for 1Cat Studio & automation).
        #[arg(long)]
        json: bool,
    },

    /// Resolve and print the deterministic 10-line SM70ExecutionPlan without loading weights.
    Plan {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        /// Tensor parallel size (default: auto-detected from .1cw pack, --devices, or visible SM70 GPUs).
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        /// Maximum concurrent active sequences (default: VRAM-aware auto, up to 64).
        #[arg(long)]
        max_concurrency: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        /// Optional minimum SM clock threshold in MHz (omitted: warn only, never refuse idle P8 GPUs).
        #[arg(long)]
        min_sm_clock: Option<i32>,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// L2 pinned CPU RAM HiCache capacity in GiB (0 disables L2 offload).
        #[arg(long, default_value_t = 0.0)]
        hicache_gb: f32,
        /// Disable adaptive dynamic speculative width (force fixed-K draft steps).
        #[arg(long)]
        no_spec_dynamic: bool,
        #[arg(long)]
        no_strict: bool,
        /// Emit machine-readable JSON execution plan (for 1Cat Studio preflight).
        #[arg(long)]
        json: bool,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
        #[command(flatten)]
        offload: ExpertOffloadArgs,
    },

    /// Generate the DeepSeek-V4.1 Engram sidecar set (engram_hash / engram_small safetensors
    /// and per-layer `engram-XX.rows` + `.json`) from a HuggingFace checkpoint (#1887), or with
    /// `--from-gguf` from a GGUF backbone + Engram .gguf (the json then points at its IQ4_NL rows).
    Engram {
        #[arg(long, required_unless_present = "from_gguf")]
        model: Option<PathBuf>,
        /// GGUF backbone (single file or shard 1); needs `--engram`.
        #[arg(long, conflicts_with = "model", requires = "engram")]
        from_gguf: Option<PathBuf>,
        /// Engram .gguf holding `blk.L.engram_embd.weight` (IQ4_NL), read in place at serve time.
        #[arg(long, requires = "from_gguf")]
        engram: Option<PathBuf>,
        /// Tensor-parallel size the GGUF wkv must split over (checked only).
        #[arg(long, default_value_t = 4)]
        tp: usize,
        #[arg(long)]
        out: PathBuf,
        /// Engram layer ids (default: `engram_layer_ids` from the model's config.json).
        #[arg(long, value_delimiter = ',')]
        layers: Vec<usize>,
        /// Skip the rows read-back CRC verification after writing.
        #[arg(long)]
        no_verify: bool,
    },

    /// Pack a HuggingFace Safetensors directory or GGUF file into `.1cw` v1 rank files (pure Rust).
    Pack {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        tp: usize,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        layer_split: Option<String>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        #[arg(long)]
        qpn2: bool,
        #[arg(long)]
        no_dedup_replicated: bool,
        /// DeepSeek-V4.1 GGUF: the Engram table GGUF (default: the one `*Engram*.gguf` beside
        /// the backbone).
        #[arg(long)]
        engram_gguf: Option<PathBuf>,
        /// Refresh only `tokenizer.json` / `tokenizer_config.json` / `pack_meta.json` in an
        /// existing GGUF `.1cw` pack directory without re-packing weights.
        #[arg(long)]
        refresh_tokenizer: bool,
    },

    /// Rebalance existing PP `.1cw` stage directories into a new layer split without HF re-packing.
    RebalancePp {
        #[arg(long, num_args = 1.., value_delimiter = ',', required = true)]
        sources: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        pp_stage: usize,
        #[arg(long)]
        start_layer: usize,
        #[arg(long)]
        end_layer: usize,
        #[arg(long, default_value_t = 4)]
        tp: usize,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        keep_non_layer_from: i32,
    },

    /// Audit compiled SM70 CUDA library via `cuobjdump` for zero local/stack spill & register caps.
    AuditPtx {
        artifact: PathBuf,
        #[arg(long)]
        strict: bool,
        #[arg(long, default_value_t = 128)]
        max_regs: u64,
        #[arg(long, default_value_t = 0)]
        max_lmem: u64,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Run HTTP quality checks or a local bench. Supply --baseline-json to check regressions.
    Verify {
        #[arg(long)]
        binary: Option<PathBuf>,
        #[arg(long)]
        models_root: Option<PathBuf>,
        #[arg(long)]
        packs_root: Option<PathBuf>,
        #[arg(long)]
        base_url: Option<String>,
        /// Optional cold server URL paired with `--base-url` when running `--prefix-contract`.
        #[arg(long, requires = "prefix_contract")]
        cold_base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Bench requires expected_token_prefix and decode_tps, with optional ms_per_round.
        /// HTTP requires prompts with name and tps for math, code, zh and niah.
        #[arg(long)]
        baseline_json: Option<PathBuf>,
        #[arg(long, default_value_t = 3.0)]
        max_regression_pct: f64,
        #[arg(long, default_value_t = 20.0)]
        max_ready_s: f64,
        #[arg(long, default_value_t = 1500)]
        min_sm_mhz: i32,
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long)]
        skip_hw_check: bool,
        /// Forward fixed speculative width to the local bench process.
        #[arg(long, conflicts_with = "base_url")]
        no_spec_dynamic: bool,
        /// Run the normal-path prefix-cache numerical contract (preserving 1008/1072/1136 hits).
        #[arg(long, requires = "base_url")]
        prefix_contract: bool,
        /// Max allowed |Δlogprob| on real-domain cold-vs-warm probes under `--prefix-contract`.
        #[arg(long, default_value_t = 0.02)]
        max_prefix_logprob_delta: f64,
        #[arg(long, alias = "out-json")]
        json_out: Option<PathBuf>,
    },

    /// Inspect or clear the transparent `.1cw` weight pack cache (`~/.cache/1cat/packs`).
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },

    /// Measure startup breakdown, prefill tok/s, decode tok/s, and greedy determinism check.
    Bench {
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        pp_master: Option<String>,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        #[arg(long, value_delimiter = ',', default_values_t = vec![1024usize, 4096, 16384])]
        prefill_lens: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        decode_steps: usize,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Engine resource concurrency cap for KV/GDN/CUDA-graph budgeting (default: max(concurrency, 16); must be >= --concurrency).
        #[arg(long)]
        max_concurrency: Option<usize>,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// L2 pinned CPU RAM HiCache capacity in GiB (0 disables L2 offload).
        #[arg(long, default_value_t = 0.0)]
        hicache_gb: f32,
        /// Disable adaptive dynamic speculative width (force fixed-K for regression benchmarks).
        #[arg(long)]
        no_spec_dynamic: bool,
        #[arg(long)]
        no_cudagraph: bool,
        #[arg(long)]
        no_repack_qpn2: bool,
        #[arg(long)]
        no_strict: bool,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = -1)]
        top_k: i32,
        #[arg(long, default_value_t = 0.0)]
        min_p: f32,
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Prefix strategy across --prefill-lens tiers: `cold` isolates each tier from prior KV cache; `warm` reuses per-stream prefixes to measure cache hits.
        #[arg(long, value_enum, default_value_t = BenchPrefixMode::Cold)]
        prefix_mode: BenchPrefixMode,
        /// Optional low-overhead CUDA Event GPU breakdown timing for speculative draft vs target verify (off by default).
        #[arg(long)]
        spec_gpu_timing: bool,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
        #[command(flatten)]
        offload: ExpertOffloadArgs,
    },

    /// Launch OpenAI/Anthropic/Responses HTTP/SSE serving endpoint (/health, /ready, /v1/*, /metrics).
    Serve {
        #[arg(long)]
        pack_dir: Option<PathBuf>,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        dflash2_dir: Option<PathBuf>,
        #[arg(long)]
        dspark_dir: Option<PathBuf>,
        #[arg(long)]
        embed_from: Option<PathBuf>,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, alias = "served-model-name")]
        served_name: Option<String>,
        /// Tensor parallel size (default: auto-detected from .1cw pack, --devices, or visible SM70 GPUs).
        #[arg(long)]
        tp: Option<usize>,
        #[arg(long, default_value_t = 1)]
        pp: usize,
        #[arg(long, default_value_t = 0)]
        pp_stage: usize,
        #[arg(long)]
        pp_master: Option<String>,
        #[arg(long, value_delimiter = ',')]
        devices: Vec<i32>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 18000)]
        port: u16,
        /// Maximum context length (default: auto-resolved from model config capped by KV VRAM).
        #[arg(long)]
        max_context: Option<usize>,
        /// Maximum concurrent active sequences (default: VRAM-aware auto, up to 64).
        #[arg(long)]
        max_concurrency: Option<usize>,
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        #[arg(long, default_value = "fp16")]
        kv_codec: String,
        #[arg(long, default_value_t = 0.90)]
        gpu_memory_util: f32,
        /// Optional minimum SM clock gate in MHz (omitted: warn on idle P8 GPUs without refusing startup).
        #[arg(long)]
        min_sm_clock: Option<i32>,
        /// Force greedy sampling (temperature=0.0) when clients omit sampling params, ignoring generation_config.json.
        #[arg(long)]
        default_greedy: bool,
        /// Draft width (default 7 with DFlash2, 4 otherwise). Set 0 to opt out.
        #[arg(long)]
        mtp_steps: Option<usize>,
        /// L2 pinned CPU RAM HiCache capacity in GiB (0 disables L2 offload).
        #[arg(long, default_value_t = 0.0)]
        hicache_gb: f32,
        /// Disable adaptive dynamic speculative width (default: enabled for serve).
        #[arg(long)]
        no_spec_dynamic: bool,
        #[arg(long)]
        no_cudagraph: bool,
        #[arg(long)]
        no_repack_qpn2: bool,
        #[arg(long)]
        no_strict: bool,
        /// Optional Bearer / x-api-key authentication secret (skips /health, /ready, /metrics).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional OTLP/HTTP JSON trace endpoint (falls back to OTEL_EXPORTER_OTLP_ENDPOINT at startup).
        #[arg(long)]
        otel_endpoint: Option<String>,
        /// Optional cap when clients omit max_tokens (default: full remaining context).
        #[arg(long)]
        default_max_tokens: Option<usize>,
        /// Comma-separated directory allowlist for `file://` multimodal media reads (disabled if empty).
        #[arg(long, value_delimiter = ',')]
        allowed_local_media_path: Vec<PathBuf>,
        /// Allow fetching remote `http(s)://` media URLs from loopback/private RFC1918 hosts (default: blocked).
        #[arg(long)]
        allow_private_media_urls: bool,
        /// CORS `Access-Control-Allow-Origin` header value (default: `*`; pass `none` to disable).
        #[arg(long)]
        cors_allow_origin: Option<String>,
        /// Maximum HTTP request body size in MiB (default: 32).
        #[arg(long, default_value_t = 32)]
        max_body_mb: usize,
        /// Maximum concurrent in-flight/queued requests before HTTP 429 rejection (default: 256).
        #[arg(long, default_value_t = 256)]
        max_queue_depth: usize,
        /// Per-request generation timeout in seconds before HTTP 504 cancellation (default: 600).
        #[arg(long, default_value_t = 600)]
        request_timeout_s: u64,
        /// Preload one or more LoRA adapters at startup (`NAME=PATH`, repeatable).
        #[arg(long = "lora", value_name = "NAME=PATH")]
        lora: Vec<String>,
        /// Comma-separated Prefill cluster URLs for `--pd-role decode` (e.g. http://127.0.0.1:18000).
        #[arg(long, value_delimiter = ',')]
        pd_prefill: Vec<String>,
        /// Minimum prompt tokens to offload to remote Prefill in `--pd-role decode` mode (default: 0 = all).
        #[arg(long, default_value_t = 0)]
        pd_min_prompt: usize,
        #[command(flatten)]
        scheduler: SchedulerCliArgs,
        #[command(flatten)]
        offload: ExpertOffloadArgs,
    },

    /// Launch SGLang-style Prefix-Aware DP or Disaggregated PD Load Balancer (`--workers` or `--prefill` + `--decode`).
    Router {
        /// Comma-separated list of colocated DP worker base URLs (e.g. http://10.10.3.11:18000,http://10.10.3.12:18000).
        #[arg(long, value_delimiter = ',', required_unless_present_any = ["prefill", "decode"])]
        workers: Vec<String>,
        /// Comma-separated list of Prefill cluster base URLs for disaggregated PD routing.
        #[arg(long, value_delimiter = ',')]
        prefill: Vec<String>,
        /// Comma-separated list of Decode cluster base URLs for disaggregated PD routing.
        #[arg(long, value_delimiter = ',')]
        decode: Vec<String>,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 18000)]
        port: u16,
        /// Optional Bearer / x-api-key authentication secret.
        #[arg(long)]
        api_key: Option<String>,
        /// Optional tokenizer.json or model directory for exact token_chain_v1 radix-digest alignment.
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Background worker /ready health-check interval in seconds (default: 5).
        #[arg(long, default_value_t = 5)]
        health_interval_secs: u64,
        /// Load delta threshold (max_load - min_load) above which least-loaded overrides prefix affinity.
        #[arg(long, default_value_t = 4)]
        balance_threshold: usize,
        /// Maximum HTTP request body size in MiB (default: 32).
        #[arg(long, default_value_t = 32)]
        max_body_mb: usize,
        /// Upstream proxy request timeout in seconds (default: 600).
        #[arg(long, default_value_t = 600)]
        request_timeout_s: u64,
    },
}

/// Parse a `--lora NAME=PATH` CLI specification into `(adapter_name, adapter_dir)`.
pub(crate) fn parse_lora_spec(spec: &str) -> anyhow::Result<(String, PathBuf)> {
    let Some((raw_name, raw_path)) = spec.split_once('=') else {
        anyhow::bail!(
            "invalid --lora specification '{spec}': expected NAME=PATH (e.g. --lora sql=/path/to/lora)"
        );
    };
    let name = raw_name.trim();
    let path = raw_path.trim();
    if name.is_empty() {
        anyhow::bail!("invalid --lora specification '{spec}': adapter name must not be empty");
    }
    if path.is_empty() {
        anyhow::bail!("invalid --lora specification '{spec}': adapter path must not be empty");
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

/// Resolves `--max-concurrency` for `onecat plan` and `onecat serve`.
///
/// - Omitted (`None`): returns `0`, letting `SM70ExecutionPlan::resolve` pick the highest healthy
///   VRAM-aware concurrency (up to 64) without starving context or GDN prefix snapshots.
/// - Explicit (`Some(n)`): validates `n >= 1` and passes `n` verbatim (never silently downgraded).
pub(crate) fn resolve_explicit_or_auto_concurrency(
    max_concurrency: Option<usize>,
) -> anyhow::Result<usize> {
    match max_concurrency {
        None => Ok(0),
        Some(0) => anyhow::bail!(
            "--max-concurrency must be >= 1 (omit --max-concurrency for VRAM-aware auto)"
        ),
        Some(n) => Ok(n),
    }
}

/// Resolves the engine resource concurrency cap for `onecat bench`.
///
/// - When `--max-concurrency <N>` is explicitly passed, requires `N >= concurrency` and uses `N`
///   directly so KV/GDN/CUDA-graph budgeting matches `onecat serve --max-concurrency N`.
/// - When omitted, preserves the backward-compatible `concurrency.max(16)` default.
pub(crate) fn resolve_bench_max_concurrency(
    concurrency: usize,
    max_concurrency: Option<usize>,
) -> anyhow::Result<usize> {
    anyhow::ensure!(
        concurrency > 0,
        "bench requires --concurrency >= 1 (got {concurrency})"
    );
    match max_concurrency {
        Some(cap) => {
            anyhow::ensure!(
                cap >= concurrency,
                "bench --max-concurrency ({cap}) must be >= --concurrency ({concurrency})"
            );
            Ok(cap)
        }
        None => Ok(concurrency.max(16)),
    }
}

/// Validates and resolves `--max-context` for `onecat bench` with exact `onecat serve` parity.
pub(crate) fn resolve_bench_max_context(
    max_context: Option<usize>,
    prefill_lens: &[usize],
    decode_steps: usize,
) -> anyhow::Result<usize> {
    anyhow::ensure!(
        decode_steps >= 2 && !prefill_lens.is_empty() && !prefill_lens.contains(&0),
        "bench requires --decode-steps >= 2 and positive --prefill-lens"
    );
    match max_context {
        None | Some(0) => Ok(0),
        Some(n) => {
            let max_prefill = prefill_lens.iter().copied().max().unwrap_or(0);
            let min_needed = max_prefill.saturating_add(decode_steps);
            anyhow::ensure!(
                n >= min_needed,
                "bench --max-context ({n}) must be >= max --prefill-lens ({max_prefill}) + --decode-steps ({decode_steps}) = {min_needed}"
            );
            Ok(n)
        }
    }
}

#[cfg(test)]
#[path = "cli_args_tests.rs"]
mod tests;
