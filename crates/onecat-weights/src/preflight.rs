// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared read-only weight-pack & overlay preflight checks for
// `onecat plan`, `onecat serve`, `onecat bench`, and `auto_pack`.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::format::OnecwHeader;
use crate::loader::WeightArena;
use crate::pack_dflash2::{
    DFlash2SourceKind, detect_dflash2_source, detect_dmtp_source, inspect_dflash2_spec,
};
use crate::source::SourceFormat;
use crate::st_reader::RawSafetensorsStore;

/// Classification of an external draft checkpoint validated by `--dflash2-dir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalDraftKind {
    DFlash2 { hidden_size: usize },
    Dmtp { hidden_size: usize },
}

/// Summary of validated external overlays (read-only; never writes pack files or loads GPU weights).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValidatedOverlays {
    pub draft: Option<ExternalDraftKind>,
    pub has_dspark: bool,
    pub has_embed_from: bool,
}

/// Formats an actionable `.1cw` header mismatch error while preserving the canonical diagnostic prefix.
pub fn format_pack_mismatch_error(
    path: &Path,
    actual: &OnecwHeader,
    expected_rank: usize,
    expected_tp: usize,
    expected_pp: usize,
    expected_stage: usize,
) -> String {
    let base = format!(
        "{} has rank {} of {}, TP={}, PP={}, stage={} \
         (expected rank {expected_rank} of {expected_tp}, TP={expected_tp}, PP={expected_pp}, stage={expected_stage})",
        path.display(),
        actual.rank,
        actual.world_size,
        actual.tp_size,
        actual.pp_size,
        actual.reserved
    );
    if actual.tp_size as usize != expected_tp
        && actual.pp_size as usize == expected_pp
        && actual.reserved as usize == expected_stage
    {
        format!(
            "{base}. Pass --tp {} (or omit --tp to auto-detect from the pack), \
             or repack from the original HF/GGUF weights for TP={expected_tp}",
            actual.tp_size
        )
    } else if actual.pp_size as usize != expected_pp || actual.reserved as usize != expected_stage {
        format!(
            "{base}. Pass --tp {} --pp {} --pp-stage {} to match this pack, \
             or repack from the original HF/GGUF weights for TP={expected_tp}, PP={expected_pp}, stage={expected_stage}",
            actual.tp_size, actual.pp_size, actual.reserved
        )
    } else {
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        format!(
            "{base}. Verify shard files in '{}' or repack from the original HF/GGUF weights",
            dir.display()
        )
    }
}

/// Validates an existing `.1cw` pack directory for `onecat plan` (which has no `--pp-stage` flag).
///
/// For `pp == 1`, strictly enforces `stage == 0`. For `pp > 1`, matches the pack's recorded
/// `pp_stage` when `hdr.pp_size == pp` so planning a single PP stage directory succeeds while still
/// rejecting TP or PP mismatches.
pub fn validate_onecw_pack_for_plan(dir: &Path, tp: usize, pp: usize) -> Result<()> {
    let stage = if pp > 1 {
        let rank0 = WeightArena::rank_file_path(dir, 0);
        OnecwHeader::open(&rank0)
            .ok()
            .filter(|(_, h)| h.pp_size as usize == pp)
            .map_or(0, |(_, h)| h.reserved as usize)
    } else {
        0
    };
    WeightArena::validate_pack(dir, tp, pp, stage)
}

/// Validates optional `--dflash2-dir`, `--dspark-dir`, and `--embed-from` overlays read-only.
///
/// Rejects overlays passed on top of already pre-packed `.1cw` directories (or explicit
/// `--pack-dir`) instead of silently ignoring them, and validates that overlay paths for raw
/// HF/GGUF models exist and contain recognizable draft/embedding checkpoints matching
/// `target_hidden_size` when provided.
pub fn validate_overlays_for_source(
    model_path: &Path,
    explicit_pack_dir: Option<&Path>,
    dflash2_dir: Option<&Path>,
    dspark_dir: Option<&Path>,
    embed_from: Option<&Path>,
    target_hidden_size: Option<usize>,
) -> Result<ValidatedOverlays> {
    let mut overlay_flags: Vec<&'static str> = Vec::new();
    if dflash2_dir.is_some() {
        overlay_flags.push("--dflash2-dir");
    }
    if dspark_dir.is_some() {
        overlay_flags.push("--dspark-dir");
    }
    if embed_from.is_some() {
        overlay_flags.push("--embed-from");
    }
    if overlay_flags.is_empty() {
        return Ok(ValidatedOverlays::default());
    }

    if let Some(pack_dir) = explicit_pack_dir {
        let flags = overlay_flags.join(", ");
        bail!(
            "cannot apply {flags} when pre-packed --pack-dir '{}' is explicitly specified \
             (external draft/embed overlays are baked at pack time and are not loaded onto existing .1cw packs). \
             Pass the original HF/GGUF source to --model with {flags} (without --pack-dir), \
             run `onecat pack` to build a new .1cw pack with the overlay, or omit {flags} to use the existing pack as-is",
            pack_dir.display()
        );
    }

    let fmt = SourceFormat::detect(model_path)?;
    if fmt == SourceFormat::Onecw {
        let pack_dir = if model_path.is_file() {
            model_path.parent().unwrap_or_else(|| Path::new("."))
        } else {
            model_path
        };
        let flags = overlay_flags.join(", ");
        bail!(
            "cannot apply {flags} to pre-packed .1cw directory '{}' \
             (external draft/embed overlays are baked at pack time and are not loaded onto existing .1cw packs). \
             Point --model at the original HF Safetensors/GGUF source with {flags}, \
             run `onecat pack` to build a new .1cw pack with the overlay, or omit {flags} to use the existing pack as-is",
            pack_dir.display()
        );
    }

    let draft = if let Some(df) = dflash2_dir {
        Some(validate_external_draft(df, target_hidden_size)?)
    } else {
        None
    };

    let has_dspark = if let Some(ds) = dspark_dir {
        validate_dspark_dir(ds)?;
        true
    } else {
        false
    };

    let has_embed_from = if let Some(ef) = embed_from {
        validate_embed_from(ef)?;
        true
    } else {
        false
    };

    Ok(ValidatedOverlays {
        draft,
        has_dspark,
        has_embed_from,
    })
}

fn validate_external_draft(
    df: &Path,
    target_hidden_size: Option<usize>,
) -> Result<ExternalDraftKind> {
    let canon = fs::canonicalize(df).map_err(|e| {
        anyhow::anyhow!(
            "cannot resolve --dflash2-dir '{}': {e}. \
             Verify the path points to a valid DFlash2 or standalone DMTP/MTP checkpoint directory (or GGUF file), or omit --dflash2-dir",
            df.display()
        )
    })?;

    if let Some(kind) = detect_dflash2_source(&canon).with_context(|| {
        format!(
            "invalid --dflash2-dir '{}': failed to inspect DFlash2 metadata",
            df.display()
        )
    })? {
        let hidden_size = match kind {
            DFlash2SourceKind::Gguf => {
                inspect_dflash2_spec(&canon)
                    .with_context(|| {
                        format!(
                            "invalid DFlash2 GGUF checkpoint in --dflash2-dir '{}'",
                            df.display()
                        )
                    })?
                    .hidden_size
            }
            DFlash2SourceKind::Safetensors => inspect_dflash2_safetensors_hidden(&canon, df)?,
        };
        if let Some(th) = target_hidden_size
            && hidden_size != th
        {
            bail!(
                "--dflash2-dir '{}' has hidden_size={hidden_size} which does not match target model hidden_size={th}. \
                 Provide a DFlash2 draft trained for this base model or omit --dflash2-dir",
                df.display()
            );
        }
        return Ok(ExternalDraftKind::DFlash2 { hidden_size });
    }

    if let Some(dmtp) = detect_dmtp_source(&canon)? {
        if let Some(th) = target_hidden_size
            && dmtp.hidden_size != th
        {
            bail!(
                "--dflash2-dir '{}' (standalone DMTP) has hidden_size={} which does not match target model hidden_size={th}. \
                 Provide a matching draft checkpoint or omit --dflash2-dir",
                df.display(),
                dmtp.hidden_size
            );
        }
        return Ok(ExternalDraftKind::Dmtp {
            hidden_size: dmtp.hidden_size,
        });
    }

    if let Some(hidden_size) = detect_standalone_mtp_hidden_size(&canon) {
        if let Some(th) = target_hidden_size
            && hidden_size != th
        {
            bail!(
                "--dflash2-dir '{}' (standalone MTP) has hidden_size={hidden_size} which does not match target model hidden_size={th}. \
                 Provide a matching draft checkpoint or omit --dflash2-dir",
                df.display()
            );
        }
        return Ok(ExternalDraftKind::Dmtp { hidden_size });
    }

    bail!(
        "--dflash2-dir '{}' is neither a recognized DFlash2 nor standalone DMTP/MTP checkpoint \
         (missing DFlash2 config/weights or MTP layers). \
         Point --dflash2-dir at a valid draft checkpoint directory (or GGUF file), or omit --dflash2-dir",
        df.display()
    )
}

fn inspect_dflash2_safetensors_hidden(canon: &Path, display_path: &Path) -> Result<usize> {
    let store = RawSafetensorsStore::open(canon).with_context(|| {
        format!(
            "invalid --dflash2-dir '{}': failed to open DFlash2 safetensors headers. \
             Ensure the directory contains valid .safetensors weights or omit --dflash2-dir",
            display_path.display()
        )
    })?;
    let fc_key = if store.has("fc.weight") {
        "fc.weight"
    } else if store.has("model.fc.weight") {
        "model.fc.weight"
    } else {
        bail!(
            "invalid --dflash2-dir '{}': DFlash2 safetensors missing 'fc.weight' / 'model.fc.weight'. \
             Point --dflash2-dir at a complete DFlash2 checkpoint or omit --dflash2-dir",
            display_path.display()
        );
    };
    let cfg_hidden = fs::read_to_string(canon.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| {
            let root = v.get("text_config").unwrap_or(&v);
            root.get("hidden_size")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        });
    if let Some(h) = cfg_hidden.filter(|&h| h > 0) {
        return Ok(h);
    }
    store
        .meta(fc_key)
        .and_then(|m| m.shape.first().copied())
        .filter(|&h| h > 0)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid --dflash2-dir '{}': cannot determine DFlash2 hidden_size",
                display_path.display()
            )
        })
}

fn detect_standalone_mtp_hidden_size(dir: &Path) -> Option<usize> {
    if !dir.is_dir() {
        return None;
    }
    let store = RawSafetensorsStore::open(dir).ok()?;
    let prefixes = [
        "",
        "mtp",
        "model.mtp",
        "model",
        "model.language_model.mtp",
        "model.language_model",
    ];
    let join = |p: &str, sub: &str| {
        if p.is_empty() {
            sub.to_string()
        } else {
            format!("{p}.{sub}")
        }
    };
    let found = prefixes.into_iter().find(|&p| {
        store.has(&join(p, "fc_embedding.weight"))
            || store.has(&join(p, "fc.weight"))
            || store.has(&join(p, "pre_fc_norm_embedding.weight"))
    })?;
    let layer_prefix = if found.is_empty() {
        "layers.".to_string()
    } else {
        format!("{found}.layers.")
    };
    let has_layer = store
        .keys()
        .iter()
        .any(|n| n.starts_with(&layer_prefix) && n.ends_with(".self_attn.q_proj.weight"));
    if !has_layer {
        return None;
    }
    let cfg_hidden = fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| {
            let root = v.get("text_config").unwrap_or(&v);
            root.get("hidden_size")
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        });
    if let Some(h) = cfg_hidden.filter(|&h| h > 0) {
        return Some(h);
    }
    [
        "fc_embedding.weight",
        "fc.weight",
        "pre_fc_norm_embedding.weight",
    ]
    .into_iter()
    .find_map(|k| {
        store
            .meta(&join(found, k))
            .and_then(|m| m.shape.first().copied())
    })
    .filter(|&h| h > 0)
}

fn validate_dspark_dir(ds: &Path) -> Result<()> {
    let canon = fs::canonicalize(ds).map_err(|e| {
        anyhow::anyhow!(
            "cannot resolve --dspark-dir '{}': {e}. \
             Verify the path points to a valid DSpark checkpoint directory or omit --dspark-dir",
            ds.display()
        )
    })?;
    if !canon.is_dir() {
        bail!(
            "--dspark-dir '{}' must be a directory containing DSpark weights and config.json (or omit --dspark-dir)",
            ds.display()
        );
    }
    RawSafetensorsStore::open(&canon).with_context(|| {
        format!(
            "--dspark-dir '{}' does not contain readable Safetensors weights. \
             Verify the DSpark checkpoint directory or omit --dspark-dir",
            ds.display()
        )
    })?;
    Ok(())
}

fn validate_embed_from(ef: &Path) -> Result<()> {
    let canon = fs::canonicalize(ef).map_err(|e| {
        anyhow::anyhow!(
            "cannot resolve --embed-from '{}': {e}. \
             Pass a valid .1cw shard or Safetensors model directory, or omit --embed-from",
            ef.display()
        )
    })?;
    if canon.is_file() {
        OnecwHeader::open(&canon).with_context(|| {
            format!(
                "--embed-from '{}' is not a valid .1cw shard file. \
                 Pass a valid .1cw file or Safetensors directory, or omit --embed-from",
                ef.display()
            )
        })?;
        return Ok(());
    }
    if canon.is_dir() {
        RawSafetensorsStore::open(&canon).with_context(|| {
            format!(
                "--embed-from '{}' does not contain readable Safetensors weights. \
                 Pass a valid .1cw shard or Safetensors directory, or omit --embed-from",
                ef.display()
            )
        })?;
        return Ok(());
    }
    bail!(
        "--embed-from '{}' must be a .1cw file or Safetensors directory (or omit --embed-from)",
        ef.display()
    )
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use crate::format::{ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION};

    struct TmpGuard(PathBuf);
    impl TmpGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("onecat_preflight_{tag}_{}_{n}", std::process::id()));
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

    fn write_dummy_1cw(path: &Path, rank: u32, tp_size: u32, pp_size: u32, stage: u32) {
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
            pp_size,
            flags: 0,
            reserved: stage,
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

    fn write_raw_hf(dir: &Path, hidden: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({"hidden_size": hidden})).unwrap(),
        )
        .unwrap();
        write_min_st(
            &dir.join("model.safetensors"),
            &[("model.norm.weight", vec![hidden])],
        );
    }

    fn write_dflash2_dir(dir: &Path, hidden: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["Qwen3DFlash2ForCausalLM"],
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "dflash_config": {"target_layer_ids": [0]}
            }))
            .unwrap(),
        )
        .unwrap();
        write_min_st(
            &dir.join("model.safetensors"),
            &[("fc.weight", vec![hidden, hidden])],
        );
    }

    fn write_dmtp_dir(dir: &Path, hidden: usize, layer_idx: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({"hidden_size": hidden})).unwrap(),
        )
        .unwrap();
        let qk = format!("layers.{layer_idx}.self_attn.q_proj.weight");
        write_min_st(
            &dir.join("model.safetensors"),
            &[
                ("fc_embedding.weight", vec![hidden, hidden]),
                (&qk, vec![hidden, hidden]),
            ],
        );
    }

    #[test]
    fn pack_mismatch_error_gives_actionable_tp_and_pp_guidance() {
        let tmp = TmpGuard::new("tp_hint");
        write_dummy_1cw(&tmp.0.join("rank0.1cw"), 0, 2, 1, 0);
        write_dummy_1cw(&tmp.0.join("rank1.1cw"), 1, 2, 1, 0);
        validate_onecw_pack_for_plan(&tmp.0, 2, 1).unwrap();
        let err = validate_onecw_pack_for_plan(&tmp.0, 4, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("TP=2") && err.contains("expected rank 0 of 4"));
        assert!(err.contains("--tp 2"));

        let pp_dir = tmp.0.join("pp_stage2");
        fs::create_dir_all(&pp_dir).unwrap();
        write_dummy_1cw(&pp_dir.join("rank0.1cw"), 0, 2, 4, 2);
        write_dummy_1cw(&pp_dir.join("rank1.1cw"), 1, 2, 4, 2);
        validate_onecw_pack_for_plan(&pp_dir, 2, 4).unwrap();
        let pp_err = validate_onecw_pack_for_plan(&pp_dir, 2, 1)
            .unwrap_err()
            .to_string();
        assert!(pp_err.contains("--pp 4 --pp-stage 2"));
    }

    #[test]
    fn overlay_preflight_rejects_missing_empty_mismatched_and_prepacked_silent_ignore() {
        let tmp = TmpGuard::new("overlays");
        let raw = tmp.0.join("raw_hf");
        write_raw_hf(&raw, 3584);

        let pack = tmp.0.join("tp2_pack");
        fs::create_dir_all(&pack).unwrap();
        write_dummy_1cw(&pack.join("rank0.1cw"), 0, 2, 1, 0);
        write_dummy_1cw(&pack.join("rank1.1cw"), 1, 2, 1, 0);

        let df_ok = tmp.0.join("df_3584");
        write_dflash2_dir(&df_ok, 3584);
        let df_wrong = tmp.0.join("df_5120");
        write_dflash2_dir(&df_wrong, 5120);
        let dmtp_ok = tmp.0.join("dmtp_3584");
        write_dmtp_dir(&dmtp_ok, 3584, 36);
        let empty = tmp.0.join("empty_dir");
        fs::create_dir_all(&empty).unwrap();

        // 1. Missing --dflash2-dir on raw HF -> rejected with actionable advice.
        let missing_err = validate_overlays_for_source(
            &raw,
            None,
            Some(&tmp.0.join("no-such-draft")),
            None,
            None,
            Some(3584),
        )
        .unwrap_err()
        .to_string();
        assert!(missing_err.contains("--dflash2-dir"));

        // 2. Existing empty dir -> rejected as unrecognized draft.
        let empty_err =
            validate_overlays_for_source(&raw, None, Some(&empty), None, None, Some(3584))
                .unwrap_err()
                .to_string();
        assert!(empty_err.contains("neither a recognized DFlash2"));

        // 3. Hidden-size mismatch -> rejected before packing.
        let mis_err =
            validate_overlays_for_source(&raw, None, Some(&df_wrong), None, None, Some(3584))
                .unwrap_err()
                .to_string();
        assert!(mis_err.contains("hidden_size=5120") && mis_err.contains("3584"));

        // 4. Pre-packed .1cw + --dflash2-dir -> rejected explicitly (never silently ignored).
        let prepack_err =
            validate_overlays_for_source(&pack, None, Some(&df_ok), None, None, Some(3584))
                .unwrap_err()
                .to_string();
        assert!(prepack_err.contains("pre-packed .1cw") && prepack_err.contains("--dflash2-dir"));

        // 5. Explicit --pack-dir + --dflash2-dir -> also rejected explicitly.
        let explicit_err =
            validate_overlays_for_source(&raw, Some(&pack), Some(&df_ok), None, None, Some(3584))
                .unwrap_err()
                .to_string();
        assert!(explicit_err.contains("--pack-dir") && explicit_err.contains("--dflash2-dir"));

        // 6. Positive controls: valid matching DFlash2 & standalone MTP on raw HF pass.
        let ok_df =
            validate_overlays_for_source(&raw, None, Some(&df_ok), None, None, Some(3584)).unwrap();
        assert_eq!(
            ok_df.draft,
            Some(ExternalDraftKind::DFlash2 { hidden_size: 3584 })
        );
        let ok_dmtp =
            validate_overlays_for_source(&raw, None, Some(&dmtp_ok), None, None, Some(3584))
                .unwrap();
        assert_eq!(
            ok_dmtp.draft,
            Some(ExternalDraftKind::Dmtp { hidden_size: 3584 })
        );

        // 7. Plain pre-packed .1cw with no overlays -> passes.
        assert_eq!(
            validate_overlays_for_source(&pack, None, None, None, None, None).unwrap(),
            ValidatedOverlays::default()
        );
    }
}
