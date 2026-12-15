// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Clap CLI Argument Definitions (`onecat` subcommands).

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser, Debug)]
#[command(
    name = "onecat",
    version,
    about = "1Cat-vLLM — Pure Rust + CUDA C++ SM70 (Tesla V100) Inference Engine"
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
        #[arg(long, default_value_t = 64)]
        max_concurrency: usize,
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
        #[arg(long, default_value_t = 64)]
        max_concurrency: usize,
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
    },

    /// Launch SGLang-style Prefix-Aware DP Load Balancer unifying multiple 1Cat-vLLM worker nodes.
    Router {
        /// Comma-separated list of worker base URLs (e.g. http://10.10.3.11:18000,http://10.10.3.12:18000).
        #[arg(long, value_delimiter = ',', required = true)]
        workers: Vec<String>,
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
mod tests {
    use super::*;

    #[test]
    fn verify_fixed_width_is_local_only() {
        let args = ["onecat", "verify", "--model", "m", "--no-spec-dynamic"];
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Verify {
                no_spec_dynamic: true,
                ..
            }
        ));
        assert!(
            Cli::try_parse_from(args.into_iter().chain(["--base-url", "http://localhost"]))
                .is_err()
        );
    }

    #[test]
    fn cli_phase1_commercial_defaults_and_flags_parse() {
        let cli = Cli::try_parse_from(["onecat", "serve", "--model", "/models/qwen"]).unwrap();
        match cli.command {
            Commands::Serve {
                hicache_gb,
                no_spec_dynamic,
                otel_endpoint,
                ..
            } => {
                assert_eq!(hicache_gb, 0.0);
                assert!(!no_spec_dynamic);
                assert!(otel_endpoint.is_none());
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "onecat",
            "serve",
            "--model",
            "/models/qwen",
            "--hicache-gb",
            "32.5",
            "--no-spec-dynamic",
            "--otel-endpoint",
            "http://127.0.0.1:4318/v1/traces",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve {
                hicache_gb,
                no_spec_dynamic,
                otel_endpoint,
                ..
            } => {
                assert_eq!(hicache_gb, 32.5);
                assert!(no_spec_dynamic);
                assert_eq!(
                    otel_endpoint.as_deref(),
                    Some("http://127.0.0.1:4318/v1/traces")
                );
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        let bench = Cli::try_parse_from([
            "onecat",
            "bench",
            "--model",
            "/models/qwen",
            "--hicache-gb",
            "16",
            "--no-spec-dynamic",
        ])
        .unwrap();
        match bench.command {
            Commands::Bench {
                hicache_gb,
                no_spec_dynamic,
                ..
            } => {
                assert_eq!(hicache_gb, 16.0);
                assert!(no_spec_dynamic);
            }
            other => panic!("expected Bench, got {other:?}"),
        }

        let router = Cli::try_parse_from([
            "onecat",
            "router",
            "--workers",
            "http://127.0.0.1:18000,http://127.0.0.1:18001",
            "--tokenizer",
            "/models/qwen/tokenizer.json",
        ])
        .unwrap();
        match router.command {
            Commands::Router { tokenizer, .. } => {
                assert_eq!(
                    tokenizer,
                    Some(PathBuf::from("/models/qwen/tokenizer.json"))
                );
            }
            other => panic!("expected Router, got {other:?}"),
        }

        let serve_auto = Cli::try_parse_from([
            "onecat",
            "serve",
            "--model",
            "/models/qwen",
            "--served-model-name",
            "qwen4-alias",
            "--dflash2-dir",
            "/models/dflash2",
            "--allowed-local-media-path",
            "/data/imgs,/tmp/imgs",
        ])
        .unwrap();
        match serve_auto.command {
            Commands::Serve {
                max_context,
                served_name,
                dflash2_dir,
                allowed_local_media_path,
                tp,
                min_sm_clock,
                default_greedy,
                ..
            } => {
                assert_eq!(max_context, None);
                assert_eq!(tp, None);
                assert_eq!(min_sm_clock, None);
                assert!(!default_greedy);
                assert_eq!(served_name.as_deref(), Some("qwen4-alias"));
                assert_eq!(dflash2_dir, Some(PathBuf::from("/models/dflash2")));
                assert_eq!(allowed_local_media_path.len(), 2);
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        let doc = Cli::try_parse_from(["onecat", "doctor", "--json"]).unwrap();
        assert!(matches!(doc.command, Commands::Doctor { json: true, .. }));
        let pl =
            Cli::try_parse_from(["onecat", "plan", "--model", "/models/qwen", "--json"]).unwrap();
        assert!(matches!(
            pl.command,
            Commands::Plan {
                json: true,
                max_context: None,
                ..
            }
        ));
    }

    #[test]
    fn cli_serve_lora_flags_and_spec_parser() {
        let cli = Cli::try_parse_from([
            "onecat",
            "serve",
            "--model",
            "/models/qwen",
            "--lora",
            "sql=/models/loras/sql",
            "--lora",
            "code=/models/loras/code=v2",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve { lora, .. } => {
                assert_eq!(
                    lora,
                    vec![
                        "sql=/models/loras/sql".to_string(),
                        "code=/models/loras/code=v2".to_string()
                    ]
                );
                let parsed: Vec<_> = lora.iter().map(|s| parse_lora_spec(s).unwrap()).collect();
                assert_eq!(
                    parsed,
                    vec![
                        ("sql".to_string(), PathBuf::from("/models/loras/sql")),
                        ("code".to_string(), PathBuf::from("/models/loras/code=v2")),
                    ]
                );
            }
            other => panic!("expected Serve, got {other:?}"),
        }

        assert_eq!(
            parse_lora_spec("  adapter-a = /tmp/lora_a  ").unwrap(),
            ("adapter-a".to_string(), PathBuf::from("/tmp/lora_a"))
        );
        assert!(parse_lora_spec("missing_equals").is_err());
        assert!(parse_lora_spec("=/tmp/lora").is_err());
        assert!(parse_lora_spec("name=").is_err());
        assert!(parse_lora_spec("   =   ").is_err());
        assert!(parse_lora_spec("").is_err());
    }

    #[test]
    fn bench_prefix_mode_defaults_to_cold_and_accepts_warm() {
        let default_bench = Cli::try_parse_from(["onecat", "bench", "--model", "/m"]).unwrap();
        assert!(matches!(
            default_bench.command,
            Commands::Bench {
                prefix_mode: BenchPrefixMode::Cold,
                ..
            }
        ));

        let cold_args = ["onecat", "bench", "--model", "/m", "--prefix-mode", "cold"];
        let cold_bench = Cli::try_parse_from(cold_args).unwrap();
        assert!(matches!(
            cold_bench.command,
            Commands::Bench {
                prefix_mode: BenchPrefixMode::Cold,
                ..
            }
        ));

        let warm_args = ["onecat", "bench", "--model", "/m", "--prefix-mode", "warm"];
        let warm_bench = Cli::try_parse_from(warm_args).unwrap();
        assert!(matches!(
            warm_bench.command,
            Commands::Bench {
                prefix_mode: BenchPrefixMode::Warm,
                ..
            }
        ));

        let bad_args = ["onecat", "bench", "--model", "/m", "--prefix-mode", "hot"];
        assert!(Cli::try_parse_from(bad_args).is_err());

        // RSI-0049: --spec-gpu-timing defaults to false and toggles cleanly when passed.
        assert!(matches!(
            default_bench.command,
            Commands::Bench {
                spec_gpu_timing: false,
                ..
            }
        ));
        let timed_bench =
            Cli::try_parse_from(["onecat", "bench", "--model", "/m", "--spec-gpu-timing"]).unwrap();
        assert!(matches!(
            timed_bench.command,
            Commands::Bench {
                spec_gpu_timing: true,
                ..
            }
        ));
    }

    #[test]
    fn verify_prefix_contract_flags_parse_with_defaults_and_overrides() {
        let default_v = Cli::try_parse_from(["onecat", "verify"]).unwrap();
        assert!(matches!(
            default_v.command,
            Commands::Verify {
                prefix_contract: false,
                cold_base_url: None,
                max_prefix_logprob_delta,
                ..
            } if (max_prefix_logprob_delta - 0.02).abs() < 1e-12
        ));

        let custom_v = Cli::try_parse_from([
            "onecat",
            "verify",
            "--base-url",
            "http://127.0.0.1:29702",
            "--cold-base-url",
            "http://127.0.0.1:29701",
            "--model",
            "m",
            "--prefix-contract",
            "--max-prefix-logprob-delta",
            "0.015",
        ])
        .unwrap();
        assert!(matches!(
            custom_v.command,
            Commands::Verify {
                prefix_contract: true,
                cold_base_url: Some(ref u),
                max_prefix_logprob_delta,
                ..
            } if u == "http://127.0.0.1:29701" && (max_prefix_logprob_delta - 0.015).abs() < 1e-12
        ));
    }
}
