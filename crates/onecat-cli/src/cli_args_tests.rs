// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Clap CLI argument definitions and concurrency/context resolvers.

use std::path::PathBuf;

use clap::Parser;

use super::{
    BenchPrefixMode, Cli, Commands, parse_lora_spec, resolve_bench_max_concurrency,
    resolve_bench_max_context, resolve_explicit_or_auto_concurrency,
};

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
        Cli::try_parse_from(args.into_iter().chain(["--base-url", "http://localhost"])).is_err()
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
            max_concurrency,
            ..
        } => {
            assert_eq!(hicache_gb, 0.0);
            assert!(!no_spec_dynamic);
            assert!(otel_endpoint.is_none());
            assert_eq!(max_concurrency, None);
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
        "--max-concurrency",
        "64",
    ])
    .unwrap();
    match cli.command {
        Commands::Serve {
            hicache_gb,
            no_spec_dynamic,
            otel_endpoint,
            max_concurrency,
            ..
        } => {
            assert_eq!(hicache_gb, 32.5);
            assert!(no_spec_dynamic);
            assert_eq!(
                otel_endpoint.as_deref(),
                Some("http://127.0.0.1:4318/v1/traces")
            );
            assert_eq!(max_concurrency, Some(64));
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
            max_concurrency,
            served_name,
            dflash2_dir,
            allowed_local_media_path,
            tp,
            min_sm_clock,
            default_greedy,
            ..
        } => {
            assert_eq!(max_context, None);
            assert_eq!(max_concurrency, None);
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
    let pl = Cli::try_parse_from(["onecat", "plan", "--model", "/models/qwen", "--json"]).unwrap();
    assert!(matches!(
        pl.command,
        Commands::Plan {
            json: true,
            max_context: None,
            max_concurrency: None,
            ..
        }
    ));
}

#[test]
fn explicit_or_auto_concurrency_respects_overrides_and_rejects_zero() {
    assert_eq!(resolve_explicit_or_auto_concurrency(None).unwrap(), 0);
    assert_eq!(resolve_explicit_or_auto_concurrency(Some(4)).unwrap(), 4);
    assert_eq!(resolve_explicit_or_auto_concurrency(Some(16)).unwrap(), 16);
    assert_eq!(resolve_explicit_or_auto_concurrency(Some(64)).unwrap(), 64);
    assert!(resolve_explicit_or_auto_concurrency(Some(0)).is_err());

    assert_eq!(resolve_bench_max_concurrency(4, None).unwrap(), 16);
    assert_eq!(resolve_bench_max_concurrency(4, Some(4)).unwrap(), 4);
    assert!(resolve_bench_max_concurrency(4, Some(2)).is_err());
    assert_eq!(resolve_bench_max_context(None, &[1024], 128).unwrap(), 0);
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

#[test]
fn sglang_scheduler_flags_parse_and_validate_across_plan_bench_serve() {
    for sub in ["plan", "bench", "serve"] {
        let def = Cli::try_parse_from(["onecat", sub, "--model", "/m"]).unwrap();
        let sched = match def.command {
            Commands::Plan { scheduler, .. }
            | Commands::Bench { scheduler, .. }
            | Commands::Serve { scheduler, .. } => scheduler.into_policy_config().unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(sched.schedule_policy, onecat_plan::SchedulePolicyKind::Lpm);
        assert_eq!(
            sched.radix_eviction_policy,
            onecat_plan::RadixEvictionPolicyKind::StateCost
        );
        assert_eq!(
            sched.hybrid_checkpoints_level,
            onecat_plan::HybridCheckpointLevelKind::ForkEndpoint
        );
        assert!((sched.schedule_conservativeness - 1.0).abs() < 1e-6);
        assert!((sched.prefix_state_vram_ratio - 0.50).abs() < 1e-6);

        let custom = Cli::try_parse_from([
            "onecat",
            sub,
            "--model",
            "/m",
            "--schedule-policy",
            "fcfs",
            "--radix-eviction-policy",
            "lru",
            "--hybrid-checkpoints-level",
            "minimal",
            "--schedule-conservativeness",
            "1.5",
            "--prefix-state-vram-ratio",
            "0.30",
        ])
        .unwrap();
        let sched2 = match custom.command {
            Commands::Plan { scheduler, .. }
            | Commands::Bench { scheduler, .. }
            | Commands::Serve { scheduler, .. } => scheduler.into_policy_config().unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(
            sched2.schedule_policy,
            onecat_plan::SchedulePolicyKind::Fcfs
        );
        assert_eq!(
            sched2.radix_eviction_policy,
            onecat_plan::RadixEvictionPolicyKind::Lru
        );
        assert_eq!(
            sched2.hybrid_checkpoints_level,
            onecat_plan::HybridCheckpointLevelKind::Minimal
        );
        assert!((sched2.schedule_conservativeness - 1.5).abs() < 1e-6);
        assert!((sched2.prefix_state_vram_ratio - 0.30).abs() < 1e-6);
    }

    let bad = Cli::try_parse_from([
        "onecat",
        "serve",
        "--model",
        "/m",
        "--prefix-state-vram-ratio",
        "0.90",
    ])
    .unwrap();
    let Commands::Serve { scheduler, .. } = bad.command else {
        unreachable!()
    };
    assert!(scheduler.into_policy_config().is_err());
}

#[test]
fn pd_disaggregation_serve_and_router_flags_parse_cleanly() {
    let prefill_cli =
        Cli::try_parse_from(["onecat", "serve", "--model", "/m", "--pd-role", "prefill"]).unwrap();
    let Commands::Serve {
        scheduler,
        pd_prefill,
        pd_min_prompt,
        ..
    } = prefill_cli.command
    else {
        unreachable!()
    };
    assert_eq!(
        scheduler.into_policy_config().unwrap().pd_role,
        onecat_plan::PdRole::Prefill
    );
    assert!(pd_prefill.is_empty());
    assert_eq!(pd_min_prompt, 0);

    let decode_cli = Cli::try_parse_from([
        "onecat",
        "serve",
        "--model",
        "/m",
        "--pd-role",
        "decode",
        "--pd-prefill",
        "http://127.0.0.1:18001,http://127.0.0.1:18002",
        "--pd-min-prompt",
        "64",
    ])
    .unwrap();
    let Commands::Serve {
        scheduler,
        pd_prefill,
        pd_min_prompt,
        ..
    } = decode_cli.command
    else {
        unreachable!()
    };
    assert_eq!(
        scheduler.into_policy_config().unwrap().pd_role,
        onecat_plan::PdRole::Decode
    );
    assert_eq!(
        pd_prefill,
        vec![
            "http://127.0.0.1:18001".to_string(),
            "http://127.0.0.1:18002".to_string()
        ]
    );
    assert_eq!(pd_min_prompt, 64);

    let pd_router = Cli::try_parse_from([
        "onecat",
        "router",
        "--prefill",
        "http://127.0.0.1:18001",
        "--decode",
        "http://127.0.0.1:18002",
        "--port",
        "18000",
    ])
    .unwrap();
    let Commands::Router {
        workers,
        prefill,
        decode,
        port,
        ..
    } = pd_router.command
    else {
        unreachable!()
    };
    assert!(workers.is_empty());
    assert_eq!(prefill, vec!["http://127.0.0.1:18001".to_string()]);
    assert_eq!(decode, vec!["http://127.0.0.1:18002".to_string()]);
    assert_eq!(port, 18000);
}

/// Parses `onecat <command> --model m <extra...>` and returns the resolved scheduler policy.
fn scheduler_policy_of(
    command: &str,
    extra: &[&str],
) -> anyhow::Result<onecat_plan::SchedulerPolicyConfig> {
    let args = ["onecat", command, "--model", "m"]
        .into_iter()
        .chain(extra.iter().copied());
    match Cli::try_parse_from(args)?.command {
        Commands::Serve { scheduler, .. }
        | Commands::Plan { scheduler, .. }
        | Commands::Bench { scheduler, .. } => scheduler.into_policy_config(),
        other => panic!("expected a command with scheduler flags, got {other:?}"),
    }
}

#[test]
fn short_prompt_flags_are_off_by_default_and_parse_on_every_scheduler_command() {
    for command in ["serve", "plan", "bench"] {
        let default = scheduler_policy_of(command, &[]).unwrap();
        assert_eq!(default.short_prompt_chunking, None, "{command}");
        let short = scheduler_policy_of(
            command,
            &[
                "--short-prompt-chunk",
                "512",
                "--short-prompt-threshold",
                "12288",
            ],
        )
        .unwrap()
        .short_prompt_chunking
        .unwrap();
        assert_eq!(
            (short.chunk_tokens, short.threshold_tokens),
            (512, 12288),
            "{command}"
        );
    }
}

#[test]
fn invalid_short_prompt_flag_combinations_are_startup_errors() {
    for command in ["serve", "plan", "bench"] {
        let invalid: [&[&str]; 4] = [
            &["--short-prompt-chunk", "512"],
            &["--short-prompt-threshold", "12288"],
            &[
                "--short-prompt-chunk",
                "0",
                "--short-prompt-threshold",
                "100",
            ],
            &[
                "--short-prompt-chunk",
                "512",
                "--short-prompt-threshold",
                "0",
            ],
        ];
        for flags in invalid {
            assert!(
                scheduler_policy_of(command, flags).is_err(),
                "{command} {flags:?}"
            );
        }
    }
}
