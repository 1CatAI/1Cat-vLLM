// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared read-only preflight validation across `onecat plan`, `serve`, and `bench`.
//
// Guarantees that deterministic parameter checks (`.1cw` header TP/PP/stage parity, external
// draft/embed overlay resolution & pre-packed conflict diagnostics, GGUF header inspection without
// packing, and pre-load KV context feasibility) run identically before packing or GPU weight load.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;
use onecat_plan::{CommBackendMode, EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{
    ExternalDraftKind, SourceFormat, WeightArena, synthesize_gguf_config_json,
    validate_onecw_pack_for_plan, validate_overlays_for_source,
};

use crate::cache_cmd::{PackOverlayArgs, resolve_mtp_steps};

/// Read-only preflight input shared across `plan`, `serve`, and `bench`.
pub(crate) struct PreflightInput<'a> {
    pub(crate) model: &'a Path,
    pub(crate) pack_dir: Option<&'a Path>,
    pub(crate) tp: usize,
    pub(crate) pp: usize,
    pub(crate) pp_stage: usize,
    /// `false` for `plan` (no `--pp-stage` CLI flag), `true` for `serve`/`bench`.
    pub(crate) strict_stage: bool,
    pub(crate) overlays: &'a PackOverlayArgs,
}

/// Validated model & overlay metadata resolved without packing or loading GPU weights.
pub(crate) struct PreflightModel {
    pub(crate) effective_model_dir: PathBuf,
    /// Non-empty iff an existing `.1cw` pack is already on disk (`--pack-dir` or `.1cw` `--model`).
    pub(crate) existing_pack_dir: PathBuf,
    pub(crate) model_cfg: ModelConfig,
    pub(crate) external_dflash2: bool,
}

/// Performs deterministic, read-only model/pack/overlay preflight validation.
///
/// Never creates `.1cw` packs, never touches `~/.cache/1cat/packs`, and never allocates GPU memory.
pub(crate) fn preflight_model_and_overlays(input: &PreflightInput<'_>) -> Result<PreflightModel> {
    if !matches!(input.tp, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {})", input.tp);
    }
    if input.pp == 0 {
        bail!("pp_size must be >= 1 (got 0)");
    }

    if let Some(pack_dir) = input.pack_dir {
        if !pack_dir.exists() {
            bail!(
                "--pack-dir '{}' does not exist. Verify the pre-packed .1cw directory path or omit --pack-dir",
                pack_dir.display()
            );
        }
        validate_overlays_for_source(
            input.model,
            Some(pack_dir),
            input.overlays.dflash2_dir.as_deref(),
            input.overlays.dspark_dir.as_deref(),
            input.overlays.embed_from.as_deref(),
            None,
        )?;
        validate_pack_headers(pack_dir, input)?;
        let effective_model_dir =
            if input.model.is_dir() && input.model.join("config.json").is_file() {
                input.model.to_path_buf()
            } else if pack_dir.join("config.json").is_file() {
                pack_dir.to_path_buf()
            } else {
                input.model.to_path_buf()
            };
        let cfg = EngineConfig {
            model_path: effective_model_dir.clone(),
            pack_dir: pack_dir.to_path_buf(),
            ..EngineConfig::default()
        };
        let model_cfg = ModelConfig::from_engine_config(&cfg)?;
        return Ok(PreflightModel {
            effective_model_dir,
            existing_pack_dir: pack_dir.to_path_buf(),
            model_cfg,
            external_dflash2: false,
        });
    }

    let fmt = SourceFormat::detect(input.model)?;
    match fmt {
        SourceFormat::Onecw => {
            let pack_dir = if input.model.is_file() {
                input
                    .model
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf()
            } else {
                input.model.to_path_buf()
            };
            validate_overlays_for_source(
                input.model,
                None,
                input.overlays.dflash2_dir.as_deref(),
                input.overlays.dspark_dir.as_deref(),
                input.overlays.embed_from.as_deref(),
                None,
            )?;
            validate_pack_headers(&pack_dir, input)?;
            let cfg = EngineConfig {
                model_path: pack_dir.clone(),
                pack_dir: pack_dir.clone(),
                ..EngineConfig::default()
            };
            let model_cfg = ModelConfig::from_engine_config(&cfg)?;
            Ok(PreflightModel {
                effective_model_dir: pack_dir.clone(),
                existing_pack_dir: pack_dir,
                model_cfg,
                external_dflash2: false,
            })
        }
        SourceFormat::Safetensors => {
            let model_dir = if input.model.is_file() {
                input
                    .model
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf()
            } else {
                input.model.to_path_buf()
            };
            let cfg = EngineConfig {
                model_path: model_dir.clone(),
                pack_dir: PathBuf::new(),
                ..EngineConfig::default()
            };
            let mut model_cfg = ModelConfig::from_engine_config(&cfg)?;
            let validated = validate_overlays_for_source(
                input.model,
                None,
                input.overlays.dflash2_dir.as_deref(),
                input.overlays.dspark_dir.as_deref(),
                input.overlays.embed_from.as_deref(),
                Some(model_cfg.hidden_size),
            )?;
            let external_dflash2 = apply_validated_overlays(&mut model_cfg, validated);
            Ok(PreflightModel {
                effective_model_dir: model_dir,
                existing_pack_dir: PathBuf::new(),
                model_cfg,
                external_dflash2,
            })
        }
        SourceFormat::Gguf => {
            let cfg_val = synthesize_gguf_config_json(input.model, input.tp)?;
            let mut model_cfg = ModelConfig::from_json_value(&cfg_val)?;
            let validated = validate_overlays_for_source(
                input.model,
                None,
                input.overlays.dflash2_dir.as_deref(),
                input.overlays.dspark_dir.as_deref(),
                input.overlays.embed_from.as_deref(),
                Some(model_cfg.hidden_size),
            )?;
            let external_dflash2 = apply_validated_overlays(&mut model_cfg, validated);
            Ok(PreflightModel {
                effective_model_dir: input.model.to_path_buf(),
                existing_pack_dir: PathBuf::new(),
                model_cfg,
                external_dflash2,
            })
        }
    }
}

/// Resolves an `SM70ExecutionPlan` against preflighted model metadata without packing or loading GPU weights.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn resolve_preflight_plan(
    pre: &PreflightModel,
    cfg: EngineConfig,
    requested_mtp_steps: Option<usize>,
    hw: &[DeviceInfo],
) -> Result<SM70ExecutionPlan> {
    resolve_preflight_plan_with_comm(pre, cfg, requested_mtp_steps, hw, CommBackendMode::Auto)
}

/// Resolves an `SM70ExecutionPlan` with an explicit intra-node communication backend override.
pub(crate) fn resolve_preflight_plan_with_comm(
    pre: &PreflightModel,
    mut cfg: EngineConfig,
    requested_mtp_steps: Option<usize>,
    hw: &[DeviceInfo],
    comm_mode: CommBackendMode,
) -> Result<SM70ExecutionPlan> {
    let default_k = if pre.external_dflash2 {
        7
    } else {
        EngineConfig::default().mtp_steps
    };
    cfg.mtp_steps = resolve_mtp_steps(requested_mtp_steps, &pre.existing_pack_dir, default_k)?;
    cfg.model_path = pre.effective_model_dir.clone();
    cfg.pack_dir = pre.existing_pack_dir.clone();
    SM70ExecutionPlan::resolve_with_comm(
        &cfg,
        hw,
        &pre.model_cfg,
        pre.model_cfg.dcp_enabled,
        comm_mode,
    )
}

fn validate_pack_headers(pack_dir: &Path, input: &PreflightInput<'_>) -> Result<()> {
    if input.strict_stage {
        WeightArena::validate_pack(pack_dir, input.tp, input.pp, input.pp_stage)
    } else {
        validate_onecw_pack_for_plan(pack_dir, input.tp, input.pp)
    }
}

fn apply_validated_overlays(
    model_cfg: &mut ModelConfig,
    validated: onecat_weights::ValidatedOverlays,
) -> bool {
    let mut external_dflash2 = false;
    match validated.draft {
        Some(ExternalDraftKind::DFlash2 { .. }) => {
            model_cfg.has_dflash2 = true;
            external_dflash2 = true;
        }
        Some(ExternalDraftKind::Dmtp { .. }) => {
            model_cfg.mtp_num_hidden_layers = model_cfg.mtp_num_hidden_layers.max(1);
        }
        None => {}
    }
    if validated.has_dspark {
        model_cfg.mtp_num_hidden_layers = model_cfg.mtp_num_hidden_layers.max(1);
    }
    external_dflash2
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use onecat_plan::{KvCodecKind, SpecAccelPolicy};
    use onecat_weights::{
        ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION, OnecwHeader,
    };
    use serde_json::{Value, json};

    use super::*;
    use crate::cache_cmd::resolve_auto_tp;

    const GIB: u64 = 1024 * 1024 * 1024;

    struct TmpGuard(PathBuf);
    impl TmpGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "onecat_cli_preflight_{tag}_{}_{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
        let all_bits = (1u32 << n) - 1;
        (0..n as i32)
            .map(|id| DeviceInfo {
                device_id: id,
                sm_major: 7,
                sm_minor: 0,
                sm_count: 80,
                sm_clock_mhz: 1530,
                mem_clock_mhz: 877,
                total_vram_bytes: 32 * GIB,
                free_vram_bytes: 31 * GIB,
                nvlink_peers_mask: all_bits & !(1u32 << id),
                p2p_peers_mask: all_bits & !(1u32 << id),
                peer_atomic_mask: all_bits & !(1u32 << id),
                can_map_host_memory: true,
                ecc_uncorrected: 0,
                name: "Tesla V100-SXM2-32GB".to_string(),
            })
            .collect()
    }

    fn write_dummy_1cw(path: &Path, rank: u32, tp_size: u32) {
        let hdr = OnecwHeader {
            magic: ONECW_MAGIC,
            version: ONECW_VERSION,
            header_bytes: ONECW_HEADER_BYTES,
            manifest_offset: 80,
            manifest_bytes: 2,
            data_offset: ONECW_DATA_ALIGN,
            data_bytes: 16,
            manifest_fnv64: 0,
            rank,
            world_size: tp_size,
            tp_size,
            pp_size: 1,
            flags: 0,
            reserved: 0,
        };
        let mut buf = vec![0u8; (ONECW_DATA_ALIGN + 16) as usize];
        buf[0..80].copy_from_slice(&hdr.to_bytes());
        buf[80..82].copy_from_slice(b"{}");
        fs::write(path, buf).unwrap();
    }

    fn write_min_st(path: &Path, tensors: &[(&str, Vec<usize>)]) {
        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape) in tensors {
            let elems: usize = shape.iter().product();
            let start = payload.len();
            payload.resize(start + elems * 2, 0u8);
            hdr.insert(
                (*name).to_string(),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&payload).unwrap();
    }

    fn write_qwen25_7b_config(dir: &Path, awq: bool) {
        let mut cfg = json!({
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "vocab_size": 152064,
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_hidden_layers": 28,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": false
        });
        if awq {
            cfg["quantization_config"] = json!({
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": true
            });
        }
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    }

    fn write_qwen35_27b_raw(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "mtp_num_hidden_layers": 1,
                "eos_token_id": [248046, 248044]
            }
        });
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        write_min_st(
            &dir.join("model.safetensors"),
            &[("model.norm.weight", vec![5120])],
        );
    }

    fn write_dflash2_dir(dir: &Path, hidden: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["Qwen3DFlash2ForCausalLM"],
                "hidden_size": hidden,
                "num_hidden_layers": 5,
                "dflash_config": {"target_layer_ids": [5, 19, 33, 47, 61]}
            }))
            .unwrap(),
        )
        .unwrap();
        write_min_st(
            &dir.join("model.safetensors"),
            &[("fc.weight", vec![hidden, hidden])],
        );
    }

    #[test]
    fn rsi0093_repro_matrix_matches_plan_and_serve_preflight() {
        let tmp = TmpGuard::new("matrix");
        let hw4 = full_mesh_v100s(4);

        // Synthetic Qwen2.5-7B TP2 pre-packed directory.
        let tp2_pack = tmp.0.join("Qwen2.5-7B-Instruct_tp2");
        fs::create_dir_all(&tp2_pack).unwrap();
        write_qwen25_7b_config(&tp2_pack, false);
        write_dummy_1cw(&tp2_pack.join("rank0.1cw"), 0, 2);
        write_dummy_1cw(&tp2_pack.join("rank1.1cw"), 1, 2);

        // Synthetic raw HF Qwen2.5-7B-AWQ directory.
        let raw_7b = tmp.0.join("Qwen2.5-7B-Instruct-AWQ");
        fs::create_dir_all(&raw_7b).unwrap();
        write_qwen25_7b_config(&raw_7b, true);
        write_min_st(
            &raw_7b.join("model.safetensors"),
            &[("model.norm.weight", vec![3584])],
        );

        // Synthetic raw HF Qwen3.5-27B + valid matching DFlash2 draft.
        let raw_27b = tmp.0.join("Qwen3.8-27B-QUASAR");
        write_qwen35_27b_raw(&raw_27b);
        let df_27b = tmp.0.join("Qwen3.8-27B-DFlash2");
        write_dflash2_dir(&df_27b, 5120);

        let no_overlays = PackOverlayArgs::default();

        // 1. Positive control: auto-TP on TP2 pack detects TP=2 and succeeds.
        let auto_tp = resolve_auto_tp(None, &[], &tp2_pack, None);
        assert_eq!(auto_tp, 2);
        let pre_ok = preflight_model_and_overlays(&PreflightInput {
            model: &tp2_pack,
            pack_dir: None,
            tp: auto_tp,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &no_overlays,
        })
        .unwrap();
        let plan_ok = resolve_preflight_plan(
            &pre_ok,
            EngineConfig {
                tp_size: auto_tp,
                max_context: 0,
                kv_codec: KvCodecKind::Fp16,
                ..EngineConfig::default()
            },
            None,
            &hw4,
        )
        .unwrap();
        assert_eq!(plan_ok.tp_size, 2);
        let max_runnable_ctx = plan_ok.vram.kv_capacity_tokens;

        // 2. Positive control: raw HF directory plans cleanly without creating packs.
        let pre_raw = preflight_model_and_overlays(&PreflightInput {
            model: &raw_7b,
            pack_dir: None,
            tp: 4,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &no_overlays,
        })
        .unwrap();
        assert!(pre_raw.existing_pack_dir.as_os_str().is_empty());
        let plan_raw = resolve_preflight_plan(
            &pre_raw,
            EngineConfig {
                tp_size: 4,
                max_context: 0,
                ..EngineConfig::default()
            },
            None,
            &hw4,
        )
        .unwrap();
        assert_eq!(plan_raw.tp_size, 4);

        // 3. Negative case `wrongtp`: TP2 pack with `--tp 4` fails before loading weights.
        let wrong_tp_err = preflight_model_and_overlays(&PreflightInput {
            model: &tp2_pack,
            pack_dir: None,
            tp: 4,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &no_overlays,
        })
        .err()
        .expect("wrongtp must fail")
        .to_string();
        assert!(wrong_tp_err.contains("TP=2") && wrong_tp_err.contains("--tp 2"));

        // 4. Negative case `absent`: raw HF with missing `--dflash2-dir` fails with advice.
        let absent_overlays = PackOverlayArgs {
            dflash2_dir: Some(tmp.0.join("no-such-draft")),
            ..PackOverlayArgs::default()
        };
        let absent_err = preflight_model_and_overlays(&PreflightInput {
            model: &raw_7b,
            pack_dir: None,
            tp: 4,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &absent_overlays,
        })
        .err()
        .expect("missing draft dir must fail")
        .to_string();
        assert!(absent_err.contains("--dflash2-dir"));

        // 5. Negative case `excessive`: TP2 pack with `--max-context 1048576` fails in strict mode,
        //    succeeds at exact runnable boundary and under `--no-strict`.
        let excessive_err = resolve_preflight_plan(
            &pre_ok,
            EngineConfig {
                tp_size: 2,
                max_context: 1_048_576,
                strict_plan: true,
                ..EngineConfig::default()
            },
            None,
            &hw4,
        )
        .unwrap_err()
        .to_string();
        assert!(excessive_err.contains("1048576") && excessive_err.contains("--no-strict"));
        assert!(
            resolve_preflight_plan(
                &pre_ok,
                EngineConfig {
                    tp_size: 2,
                    max_context: max_runnable_ctx,
                    strict_plan: true,
                    ..EngineConfig::default()
                },
                None,
                &hw4,
            )
            .is_ok()
        );
        assert!(
            resolve_preflight_plan(
                &pre_ok,
                EngineConfig {
                    tp_size: 2,
                    max_context: 1_048_576,
                    strict_plan: false,
                    ..EngineConfig::default()
                },
                None,
                &hw4,
            )
            .is_ok()
        );

        // 6. Silent-ignore guard: pre-packed `.1cw` + `--dflash2-dir` is explicitly rejected.
        let valid_df_overlay = PackOverlayArgs {
            dflash2_dir: Some(df_27b.clone()),
            ..PackOverlayArgs::default()
        };
        let prepack_df_err = preflight_model_and_overlays(&PreflightInput {
            model: &tp2_pack,
            pack_dir: None,
            tp: 2,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &valid_df_overlay,
        })
        .err()
        .expect("pre-packed .1cw + --dflash2-dir must not silently ignore overlay")
        .to_string();
        assert!(
            prepack_df_err.contains("pre-packed .1cw") && prepack_df_err.contains("--dflash2-dir")
        );

        // 7. Positive control: valid raw HF 27B + matching valid DFlash2 draft resolves DFlash2 k=7.
        let pre_df_ok = preflight_model_and_overlays(&PreflightInput {
            model: &raw_27b,
            pack_dir: None,
            tp: 4,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &valid_df_overlay,
        })
        .unwrap();
        assert!(pre_df_ok.external_dflash2);
        let plan_df_ok = resolve_preflight_plan(
            &pre_df_ok,
            EngineConfig {
                tp_size: 4,
                max_context: 0,
                ..EngineConfig::default()
            },
            None,
            &hw4,
        )
        .unwrap();
        assert_eq!(plan_df_ok.mtp_steps, 7);
        assert_eq!(
            plan_df_ok.accel.spec.policy,
            SpecAccelPolicy::DFlash2Parallel
        );
    }

    #[test]
    fn rsi0093_gguf_preflight_is_read_only_and_validates_overlays() {
        let tmp = TmpGuard::new("gguf");
        let gguf_path = tmp.0.join("tiny_qwen2.gguf");
        let push_s = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_u32_kv = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_s(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes()); // version 3
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor: token_embd.weight
        hdr.extend_from_slice(&6u64.to_le_bytes()); // 6 KV pairs
        push_s(&mut hdr, "general.architecture");
        hdr.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        push_s(&mut hdr, "qwen2");
        push_u32_kv(&mut hdr, "qwen2.block_count", 2);
        push_u32_kv(&mut hdr, "qwen2.embedding_length", 128);
        push_u32_kv(&mut hdr, "qwen2.feed_forward_length", 256);
        push_u32_kv(&mut hdr, "qwen2.attention.head_count", 4);
        push_u32_kv(&mut hdr, "qwen2.attention.head_count_kv", 2);
        // Tensor entry: token_embd.weight, dims=[128, 64] (GGML order -> shape [64, 128]), F16 (type=1), offset=0.
        push_s(&mut hdr, "token_embd.weight");
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&128u64.to_le_bytes());
        hdr.extend_from_slice(&64u64.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let data_off = onecat_weights::align_up(hdr.len() as u64, 32) as usize;
        hdr.resize(data_off + 64 * 128 * 2, 0u8);
        fs::write(&gguf_path, &hdr).unwrap();

        let before_entries = fs::read_dir(&tmp.0).unwrap().count();
        let pre = preflight_model_and_overlays(&PreflightInput {
            model: &gguf_path,
            pack_dir: None,
            tp: 2,
            pp: 1,
            pp_stage: 0,
            strict_stage: false,
            overlays: &PackOverlayArgs::default(),
        })
        .unwrap();
        assert!(pre.existing_pack_dir.as_os_str().is_empty());
        assert_eq!(pre.model_cfg.hidden_size, 128);
        assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), before_entries);

        // Missing draft on GGUF must fail cleanly without creating any files.
        let bad_ov = PackOverlayArgs {
            dflash2_dir: Some(tmp.0.join("missing-gguf-draft")),
            ..PackOverlayArgs::default()
        };
        assert!(
            preflight_model_and_overlays(&PreflightInput {
                model: &gguf_path,
                pack_dir: None,
                tp: 2,
                pp: 1,
                pp_stage: 0,
                strict_stage: false,
                overlays: &bad_ov,
            })
            .is_err()
        );
        assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), before_entries);
    }
}
