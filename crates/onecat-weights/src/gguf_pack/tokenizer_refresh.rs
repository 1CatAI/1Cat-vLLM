// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Fail-closed validation and atomic rollback-safe refresh of GGUF
// tokenizer metadata inside an existing GGUF `.1cw` pack directory.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::format::OnecwHeader;
use crate::gguf::GgufSource;
use crate::onecw_writer::{OnecwFile, TempFileGuard};
use crate::source::{SourceFormat, WeightSource};

use super::extract_gguf_spec;
use super::tokenizer::{GGUF_TOKENIZER_SCHEMA_VERSION, synthesize_from_gguf_source};

/// Refreshes `tokenizer.json`, `tokenizer_config.json`, and `pack_meta.json` inside an existing
/// GGUF `.1cw` pack directory directly from its compatible source GGUF without touching `rank*.1cw`.
///
/// Validates source format, target pack completeness (`pack_meta.json`, `config.json`, all
/// `rank*.1cw` shards), GGUF format ownership, and source-to-pack compatibility BEFORE staging
/// any write. All writes are staged to temporary sibling files and committed atomically with
/// automatic rollback on interrupted commit so target files remain consistent on any failure.
pub fn refresh_gguf_tokenizer_in_pack(gguf_path: &Path, pack_dir: &Path) -> Result<String> {
    refresh_gguf_tokenizer_in_pack_with(gguf_path, pack_dir, |src, dst| fs::rename(src, dst))
}

pub(super) fn refresh_gguf_tokenizer_in_pack_with<F>(
    gguf_path: &Path,
    pack_dir: &Path,
    rename_fn: F,
) -> Result<String>
where
    F: FnMut(&Path, &Path) -> io::Result<()>,
{
    if !pack_dir.is_dir() {
        bail!(
            "pack directory '{}' does not exist; run `onecat pack` without --refresh-tokenizer first",
            pack_dir.display()
        );
    }
    let fmt = SourceFormat::detect(gguf_path)?;
    if fmt != SourceFormat::Gguf {
        bail!(
            "--refresh-tokenizer requires a GGUF source (got {} for '{}')",
            fmt.as_str(),
            gguf_path.display()
        );
    }
    let src = GgufSource::open(gguf_path)?;
    let synth = synthesize_from_gguf_source(&src)?;
    let mut meta = validate_refresh_target(&src, synth.token_count, pack_dir)?;

    let Some(obj) = meta.as_object_mut() else {
        bail!(
            "refusing to refresh tokenizer in '{}': pack_meta.json must be a JSON object",
            pack_dir.display()
        );
    };
    obj.insert(
        "gguf_tokenizer_schema".into(),
        json!(GGUF_TOKENIZER_SCHEMA_VERSION),
    );
    obj.insert("gguf_tokenizer_pre".into(), json!(synth.profile));

    let tok_json_bytes = serde_json::to_vec(&synth.tokenizer_json)?;
    let tok_cfg_bytes = synth
        .tokenizer_config_json
        .as_ref()
        .map(serde_json::to_vec_pretty)
        .transpose()?;
    let meta_bytes = serde_json::to_vec_pretty(&meta)?;

    let mut updates: Vec<(&str, &[u8])> = Vec::with_capacity(3);
    updates.push(("tokenizer.json", &tok_json_bytes));
    if let Some(ref cfg_bytes) = tok_cfg_bytes {
        updates.push(("tokenizer_config.json", cfg_bytes));
    }
    updates.push(("pack_meta.json", &meta_bytes));

    commit_refresh_files_with(pack_dir, &updates, rename_fn)?;
    Ok(synth.profile.to_string())
}

fn validate_refresh_target(src: &GgufSource, token_count: usize, pack_dir: &Path) -> Result<Value> {
    for fname in ["tokenizer.json", "tokenizer_config.json", "pack_meta.json"] {
        let p = pack_dir.join(fname);
        if p.exists() && !p.is_file() {
            bail!(
                "refusing to refresh tokenizer in '{}': '{}' exists but is not a regular file",
                pack_dir.display(),
                p.display()
            );
        }
    }

    let meta_path = pack_dir.join("pack_meta.json");
    if !meta_path.is_file() {
        bail!(
            "refusing to refresh tokenizer in '{}': missing pack_meta.json (not a valid GGUF .1cw pack)",
            pack_dir.display()
        );
    }
    let meta_raw = fs::read(&meta_path)
        .with_context(|| format!("failed to read '{}'", meta_path.display()))?;
    let meta: Value = serde_json::from_slice(&meta_raw).with_context(|| {
        format!(
            "refusing to refresh tokenizer in '{}': corrupt pack_meta.json",
            pack_dir.display()
        )
    })?;
    let meta_obj = meta.as_object().ok_or_else(|| {
        anyhow::anyhow!(
            "refusing to refresh tokenizer in '{}': pack_meta.json must be a JSON object",
            pack_dir.display()
        )
    })?;

    match meta_obj.get("source_format").and_then(Value::as_str) {
        Some("gguf") => {}
        Some(other) => bail!(
            "refusing to refresh tokenizer in '{}': target pack source_format is '{other}', expected 'gguf'",
            pack_dir.display()
        ),
        None => bail!(
            "refusing to refresh tokenizer in '{}': pack_meta.json is missing string field 'source_format'",
            pack_dir.display()
        ),
    }

    let tp_size = meta_obj
        .get("tp_size")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|v| matches!(v, 1 | 2 | 4 | 8))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "refusing to refresh tokenizer in '{}': pack_meta.json has missing or invalid 'tp_size'",
                pack_dir.display()
            )
        })?;
    let pp_size = match meta_obj.get("pp_size") {
        None => 1usize,
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n >= 1)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "refusing to refresh tokenizer in '{}': pack_meta.json has invalid 'pp_size'",
                    pack_dir.display()
                )
            })?,
    };

    let cfg_path = pack_dir.join("config.json");
    if !cfg_path.is_file() {
        bail!(
            "refusing to refresh tokenizer in '{}': missing config.json (not a valid GGUF .1cw pack)",
            pack_dir.display()
        );
    }
    let cfg_raw =
        fs::read(&cfg_path).with_context(|| format!("failed to read '{}'", cfg_path.display()))?;
    let cfg: Value = serde_json::from_slice(&cfg_raw).with_context(|| {
        format!(
            "refusing to refresh tokenizer in '{}': corrupt config.json",
            pack_dir.display()
        )
    })?;
    let cfg_obj = cfg.as_object().ok_or_else(|| {
        anyhow::anyhow!(
            "refusing to refresh tokenizer in '{}': config.json must be a JSON object",
            pack_dir.display()
        )
    })?;
    if let Some(qm) = cfg_obj
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        && !qm.eq_ignore_ascii_case("gguf")
    {
        bail!(
            "refusing to refresh tokenizer in '{}': config.json quant_method is '{qm}', expected 'gguf'",
            pack_dir.display()
        );
    }

    for rank in 0..tp_size {
        let rank_path = pack_dir.join(format!("rank{rank}.1cw"));
        if !rank_path.is_file() {
            bail!(
                "refusing to refresh tokenizer in '{}': missing weight shard '{}'",
                pack_dir.display(),
                rank_path.display()
            );
        }
        let (_, hdr) = OnecwHeader::open(&rank_path).with_context(|| {
            format!(
                "refusing to refresh tokenizer in '{}': invalid .1cw shard '{}'",
                pack_dir.display(),
                rank_path.display()
            )
        })?;
        if hdr.rank != rank as u32 || hdr.tp_size != tp_size as u32 || hdr.pp_size != pp_size as u32
        {
            bail!(
                "refusing to refresh tokenizer in '{}': shard '{}' header (rank={}, tp={}, pp={}) disagrees with pack_meta.json (rank={rank}, tp={tp_size}, pp={pp_size})",
                pack_dir.display(),
                rank_path.display(),
                hdr.rank,
                hdr.tp_size,
                hdr.pp_size
            );
        }
    }
    let rank0 = OnecwFile::open(&pack_dir.join("rank0.1cw")).with_context(|| {
        format!(
            "refusing to refresh tokenizer in '{}': failed to verify rank0.1cw manifest",
            pack_dir.display()
        )
    })?;
    let rank0_arch = rank0.manifest().model_arch.as_str();
    if let Some(meta_arch) = meta_obj.get("model_arch").and_then(Value::as_str)
        && meta_arch != rank0_arch
    {
        bail!(
            "refusing to refresh tokenizer in '{}': pack_meta.json model_arch '{meta_arch}' disagrees with rank0.1cw '{rank0_arch}'",
            pack_dir.display()
        );
    }

    validate_source_compatibility(src, token_count, meta_obj, cfg_obj, &rank0, pack_dir)?;
    Ok(meta)
}

fn validate_source_compatibility(
    src: &GgufSource,
    token_count: usize,
    meta_obj: &Map<String, Value>,
    cfg_obj: &Map<String, Value>,
    rank0: &OnecwFile,
    pack_dir: &Path,
) -> Result<()> {
    let tp_size = rank0.header().tp_size as usize;
    let md = src.metadata();
    let gguf_arch = md.arch().unwrap_or("llama").to_ascii_lowercase();
    if let Some(pack_gguf_arch) = cfg_obj.get("gguf_architecture").and_then(Value::as_str) {
        if !pack_gguf_arch.eq_ignore_ascii_case(&gguf_arch) {
            bail!(
                "refusing to refresh tokenizer in '{}': source GGUF architecture '{gguf_arch}' does not match target pack gguf_architecture '{pack_gguf_arch}'",
                pack_dir.display()
            );
        }
    } else if let Some(pack_mt) = cfg_obj.get("model_type").and_then(Value::as_str) {
        if !pack_mt.eq_ignore_ascii_case(&gguf_arch) {
            bail!(
                "refusing to refresh tokenizer in '{}': config.json lacks 'gguf_architecture' and model_type '{pack_mt}' does not match source GGUF architecture '{gguf_arch}'",
                pack_dir.display()
            );
        }
    } else {
        bail!(
            "refusing to refresh tokenizer in '{}': config.json is missing 'gguf_architecture'",
            pack_dir.display()
        );
    }

    if let Some(expected_shards) = meta_obj.get("gguf_shards").and_then(Value::as_u64)
        && expected_shards != src.shard_count() as u64
    {
        bail!(
            "refusing to refresh tokenizer in '{}': source GGUF has {} shard(s), expected {} from pack_meta.json",
            pack_dir.display(),
            src.shard_count(),
            expected_shards
        );
    }
    if let Some(meta_src) = meta_obj
        .get("source_model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        validate_source_model_identity(src.path(), Path::new(meta_src), pack_dir)?;
    }

    if let Some(cfg_vocab) = cfg_obj.get("vocab_size").and_then(Value::as_u64) {
        if token_count as u64 > cfg_vocab {
            bail!(
                "refusing to refresh tokenizer in '{}': source GGUF has {token_count} tokens > target pack config.json vocab_size {cfg_vocab}",
                pack_dir.display()
            );
        }
        if let Some(emb) = rank0.tensor("embed_tokens.weight")
            && emb.shape.len() == 2
            && u64::try_from(emb.shape[0]).ok() != Some(cfg_vocab)
        {
            bail!(
                "refusing to refresh tokenizer in '{}': rank0.1cw embed_tokens.weight vocab {} disagrees with config.json vocab_size {cfg_vocab}",
                pack_dir.display(),
                emb.shape[0]
            );
        }
    }

    let rank0_arch = rank0.manifest().model_arch.as_str();
    if src.meta("token_embd.weight").is_some() {
        let spec = extract_gguf_spec(src, tp_size).with_context(|| {
            format!(
                "source GGUF '{}' is incompatible with target pack '{}' (tp={tp_size})",
                src.path().display(),
                pack_dir.display()
            )
        })?;
        if spec.hf_arch != rank0_arch {
            bail!(
                "refusing to refresh tokenizer in '{}': source GGUF model_arch '{}' does not match target pack '{rank0_arch}'",
                pack_dir.display(),
                spec.hf_arch
            );
        }
        check_cfg_usize(cfg_obj, "vocab_size", spec.vocab_size, pack_dir)?;
        check_cfg_usize(cfg_obj, "hidden_size", spec.hidden_size, pack_dir)?;
        check_cfg_usize(cfg_obj, "num_hidden_layers", spec.num_layers, pack_dir)?;
        check_cfg_usize(cfg_obj, "num_attention_heads", spec.num_heads, pack_dir)?;
        check_cfg_usize(cfg_obj, "num_key_value_heads", spec.num_kv_heads, pack_dir)?;
        if spec.intermediate_size > 0
            && cfg_obj
                .get("intermediate_size")
                .and_then(Value::as_u64)
                .is_some_and(|v| v > 0)
        {
            check_cfg_usize(
                cfg_obj,
                "intermediate_size",
                spec.intermediate_size,
                pack_dir,
            )?;
        }
        if let Some(pack_experts) = meta_obj.get("num_experts").and_then(Value::as_u64)
            && pack_experts != spec.num_experts as u64
        {
            bail!(
                "refusing to refresh tokenizer in '{}': source GGUF num_experts {} does not match pack_meta.json {pack_experts}",
                pack_dir.display(),
                spec.num_experts
            );
        }
        if let Some(pack_quant) = meta_obj.get("primary_ggml_quant").and_then(Value::as_str)
            && spec.primary_ggml_quant.as_deref() != Some(pack_quant)
        {
            bail!(
                "refusing to refresh tokenizer in '{}': source GGUF quant {:?} does not match pack_meta.json '{pack_quant}'",
                pack_dir.display(),
                spec.primary_ggml_quant
            );
        }
    } else {
        if let Some(h) = md.hidden_size() {
            check_cfg_usize(cfg_obj, "hidden_size", h, pack_dir)?;
        }
        if let Some(l) = md.num_layers() {
            check_cfg_usize(cfg_obj, "num_hidden_layers", l, pack_dir)?;
        }
        if let Some(nh) = md.num_heads() {
            check_cfg_usize(cfg_obj, "num_attention_heads", nh, pack_dir)?;
        }
        if let Some(nkv) = md.num_kv_heads() {
            check_cfg_usize(cfg_obj, "num_key_value_heads", nkv, pack_dir)?;
        }
    }
    Ok(())
}

fn validate_source_model_identity(
    actual_src: &Path,
    meta_src: &Path,
    pack_dir: &Path,
) -> Result<()> {
    if actual_src == meta_src {
        return Ok(());
    }
    let actual_canon = fs::canonicalize(actual_src).ok();
    let meta_canon = fs::canonicalize(meta_src).ok();
    if let (Some(a), Some(m)) = (&actual_canon, &meta_canon) {
        if a == m {
            return Ok(());
        }
        bail!(
            "refusing to refresh tokenizer in '{}': source GGUF '{}' does not match pack_meta.json source_model '{}'",
            pack_dir.display(),
            actual_src.display(),
            meta_src.display()
        );
    }
    if actual_src.file_name() != meta_src.file_name() {
        bail!(
            "refusing to refresh tokenizer in '{}': source GGUF filename '{}' does not match pack_meta.json source_model '{}'",
            pack_dir.display(),
            actual_src.display(),
            meta_src.display()
        );
    }
    Ok(())
}

fn check_cfg_usize(
    cfg_obj: &Map<String, Value>,
    field: &str,
    expected: usize,
    pack_dir: &Path,
) -> Result<()> {
    if let Some(actual) = cfg_obj.get(field).and_then(Value::as_u64)
        && actual != expected as u64
    {
        bail!(
            "refusing to refresh tokenizer in '{}': source GGUF {field}={expected} does not match target pack config.json {field}={actual}",
            pack_dir.display()
        );
    }
    Ok(())
}

struct StagedWrite {
    target: PathBuf,
    guard: TempFileGuard,
    backup: Option<Vec<u8>>,
}

fn unique_refresh_tmp_path(pack_dir: &Path, filename: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    pack_dir.join(format!(
        ".onecat_refresh_{}_{n}.{filename}.tmp",
        std::process::id()
    ))
}

fn write_and_sync_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn restore_file_atomically(
    pack_dir: &Path,
    target: &Path,
    backup: Option<&[u8]>,
) -> io::Result<()> {
    match backup {
        Some(bytes) => {
            let restore_name = target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("rollback");
            let tmp = unique_refresh_tmp_path(pack_dir, restore_name);
            let mut guard = TempFileGuard::new(tmp);
            write_and_sync_file(guard.path(), bytes)?;
            fs::rename(guard.path(), target)?;
            guard.disarm();
            Ok(())
        }
        None => match fs::remove_file(target) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        },
    }
}

fn commit_refresh_files_with<F>(
    pack_dir: &Path,
    updates: &[(&str, &[u8])],
    mut rename_fn: F,
) -> Result<()>
where
    F: FnMut(&Path, &Path) -> io::Result<()>,
{
    let mut staged: Vec<StagedWrite> = Vec::with_capacity(updates.len());
    for &(name, bytes) in updates {
        let target = pack_dir.join(name);
        let backup = if target.is_file() {
            Some(
                fs::read(&target)
                    .with_context(|| format!("failed to snapshot '{}'", target.display()))?,
            )
        } else {
            None
        };
        let tmp_path = unique_refresh_tmp_path(pack_dir, name);
        let guard = TempFileGuard::new(tmp_path);
        write_and_sync_file(guard.path(), bytes).with_context(|| {
            format!("failed to stage refresh payload for '{}'", target.display())
        })?;
        staged.push(StagedWrite {
            target,
            guard,
            backup,
        });
    }

    let mut committed: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::with_capacity(staged.len());
    for mut item in staged {
        if let Err(err) = rename_fn(item.guard.path(), &item.target) {
            let mut rollback_errs = Vec::new();
            for (prev_target, prev_backup) in committed.into_iter().rev() {
                if let Err(rb_err) =
                    restore_file_atomically(pack_dir, &prev_target, prev_backup.as_deref())
                {
                    rollback_errs.push(format!("{}: {rb_err}", prev_target.display()));
                }
            }
            if rollback_errs.is_empty() {
                bail!(
                    "interrupted while committing '{}': {err} (rolled back prior target files cleanly)",
                    item.target.display()
                );
            }
            bail!(
                "interrupted while committing '{}': {err} (rollback errors: {})",
                item.target.display(),
                rollback_errs.join("; ")
            );
        }
        item.guard.disarm();
        committed.push((item.target, item.backup));
    }
    Ok(())
}
