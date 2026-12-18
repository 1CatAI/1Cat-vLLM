// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust `onecat pack` and `onecat cache ls|clear` CLI subcommands.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_weights::{
    Dsv41GgufPackOptions, HfPackOptions, OnecwHeader, PackCache, RebalanceStageRequest,
    SourceFormat, is_deepseek41_gguf, pack_deepseek_v41_gguf_stage,
    pack_gguf_to_onecw_with_dflash2, pack_hf_safetensors_with_options, rebalance_onecw_pp4,
    refresh_gguf_tokenizer_in_pack, resolve_or_prepare_pack_dir_with_options,
};
use serde_json::Value;

/// Optional drafter / embedding overlays for transparent auto-packing in `serve` / `bench` / `plan`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PackOverlayArgs {
    pub(crate) dflash2_dir: Option<PathBuf>,
    pub(crate) dspark_dir: Option<PathBuf>,
    pub(crate) embed_from: Option<PathBuf>,
    pub(crate) prepack_qpn2: bool,
}

/// Auto-detects tensor-parallel size when `--tp` is omitted:
/// 1. Explicit `--devices` length if provided.
/// 2. Existing `.1cw` pack header (`rank0.1cw`) `tp_size` if pointing at a packed directory.
/// 3. Largest power-of-two (`1`, `2`, `4`, `8`) <= visible SM70 GPU count (fallback `1`).
pub(crate) fn resolve_auto_tp(
    explicit_tp: Option<usize>,
    devices: &[i32],
    model: &Path,
    pack_dir: Option<&Path>,
) -> usize {
    if let Some(tp) = explicit_tp {
        return tp;
    }
    if !devices.is_empty() {
        return devices.len();
    }
    for cand in [pack_dir, Some(model)].into_iter().flatten() {
        let rank0 = if cand.is_file() && cand.file_name().is_some_and(|n| n == "rank0.1cw") {
            cand.to_path_buf()
        } else {
            cand.join("rank0.1cw")
        };
        if let Ok(mut f) = File::open(&rank0) {
            let mut hdr_buf = [0u8; 80];
            if f.read_exact(&mut hdr_buf).is_ok()
                && let Ok(hdr) = OnecwHeader::from_bytes(&hdr_buf)
                && matches!(hdr.tp_size, 1 | 2 | 4 | 8)
            {
                return hdr.tp_size as usize;
            }
        }
    }
    if let Ok(gpus) = onecat_ops::probe_all_devices() {
        let sm70 = gpus
            .iter()
            .filter(|g| g.sm_major == 7 && g.sm_minor == 0)
            .count();
        let count = if sm70 > 0 { sm70 } else { gpus.len() };
        for &tp in &[8usize, 4, 2, 1] {
            if count >= tp {
                return tp;
            }
        }
    }
    1
}

/// Only apply the DFlash2 default when the caller omitted the draft width.
pub(crate) fn resolve_mtp_steps(
    requested: Option<usize>,
    pack: &Path,
    fallback: usize,
) -> Result<usize> {
    if let Some(k) = requested {
        anyhow::ensure!(k <= 7, "--mtp-steps must be in 0..=7");
        return Ok(k);
    }
    Ok(if onecat_plan::pack_has_dflash2(pack) {
        7
    } else {
        fallback
    })
}

/// Resolves `(effective_model_dir, pack_dir, effective_served_name)` transparently across
/// `.1cw` packs, raw HuggingFace Safetensors directories, and standalone `.gguf` files.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_model_and_pack(
    model: &Path,
    explicit_pack_dir: Option<&Path>,
    cache_dir: Option<&Path>,
    served_name: Option<String>,
    tp: usize,
    pp: usize,
    pp_stage: usize,
    overlays: PackOverlayArgs,
) -> Result<(PathBuf, PathBuf, Option<String>)> {
    let opts = HfPackOptions {
        tp_size: tp,
        pp_size: pp,
        pp_stage,
        layer_split: None,
        dflash2_dir: overlays.dflash2_dir,
        dspark_dir: overlays.dspark_dir,
        embed_from: overlays.embed_from,
        prepack_qpn2: overlays.prepack_qpn2,
        dedup_replicated: true,
    };
    let resolved_pack =
        resolve_or_prepare_pack_dir_with_options(model, explicit_pack_dir, cache_dir, &opts)?;
    let effective_model_dir = if model.is_dir() && model.join("config.json").is_file() {
        model.to_path_buf()
    } else if resolved_pack.join("config.json").is_file() {
        resolved_pack.clone()
    } else {
        model.to_path_buf()
    };
    let effective_served_name = if served_name.is_some() {
        served_name
    } else if effective_model_dir.as_path() != model {
        model.file_name().and_then(|n| n.to_str()).map(String::from)
    } else {
        None
    };
    Ok((effective_model_dir, resolved_pack, effective_served_name))
}

pub(crate) struct PackCliArgs {
    pub(crate) model: PathBuf,
    pub(crate) out: PathBuf,
    pub(crate) tp: usize,
    pub(crate) pp: usize,
    pub(crate) pp_stage: usize,
    pub(crate) layer_split: Option<String>,
    pub(crate) dflash2_dir: Option<PathBuf>,
    pub(crate) dspark_dir: Option<PathBuf>,
    pub(crate) embed_from: Option<PathBuf>,
    pub(crate) qpn2: bool,
    pub(crate) dedup_replicated: bool,
    pub(crate) engram_gguf: Option<PathBuf>,
    pub(crate) refresh_tokenizer: bool,
}

pub(crate) fn run_pack(args: PackCliArgs) -> Result<()> {
    let fmt = SourceFormat::detect(&args.model)?;
    if args.refresh_tokenizer {
        if fmt != SourceFormat::Gguf {
            bail!(
                "--refresh-tokenizer only applies to GGUF sources (got {})",
                fmt.as_str()
            );
        }
        if args.dflash2_dir.is_some()
            || args.dspark_dir.is_some()
            || args.embed_from.is_some()
            || args.layer_split.is_some()
            || args.pp != 1
            || args.pp_stage != 0
            || args.qpn2
            || args.engram_gguf.is_some()
        {
            bail!(
                "--refresh-tokenizer only refreshes tokenizer metadata in-place and cannot be combined with weight-packing options (--dflash2-dir, --dspark-dir, --embed-from, --layer-split, --pp, --pp-stage, --qpn2)"
            );
        }
        let profile = refresh_gguf_tokenizer_in_pack(&args.model, &args.out)?;
        println!(
            "[onecat pack] REFRESHED GGUF tokenizer (profile={profile}) in {}",
            args.out.display()
        );
        return Ok(());
    }
    let summary = match fmt {
        SourceFormat::Safetensors => pack_hf_safetensors_with_options(
            &args.model,
            &args.out,
            &HfPackOptions {
                tp_size: args.tp,
                pp_size: args.pp,
                pp_stage: args.pp_stage,
                layer_split: args.layer_split,
                dflash2_dir: args.dflash2_dir,
                dspark_dir: args.dspark_dir,
                embed_from: args.embed_from,
                prepack_qpn2: args.qpn2,
                dedup_replicated: args.dedup_replicated,
            },
        )?,
        SourceFormat::Gguf if is_deepseek41_gguf(&args.model) => pack_deepseek_v41_gguf_stage(
            &args.model,
            &args.out,
            &Dsv41GgufPackOptions {
                tp_size: args.tp,
                pp_size: args.pp,
                pp_stage: args.pp_stage,
                layer_split: args.layer_split,
                engram_gguf: args.engram_gguf,
                dspark_dir: args.dspark_dir,
                dedup_replicated: args.dedup_replicated,
                ..Default::default()
            },
        )?,
        SourceFormat::Gguf => pack_gguf_to_onecw_with_dflash2(
            &args.model,
            &args.out,
            args.tp,
            args.pp,
            args.dedup_replicated,
            args.dflash2_dir.as_deref(),
        )?,
        SourceFormat::Onecw => {
            bail!(
                "'{}' is already a .1cw weight pack (no re-packing needed)",
                args.model.display()
            );
        }
    };
    println!("{}", format_pack_done_line(&summary));
    Ok(())
}

pub(crate) fn format_pack_done_line(summary: &onecat_weights::PackSummary) -> String {
    format!(
        "[onecat pack] DONE in {:.2}s | arch={} | tp={} pp={} | disk={:.2} GB | arena={:.2} GB | rep={:.2} GB | mtp={} dflash2={} | out={}",
        summary.elapsed_s,
        summary.model_arch,
        summary.tp_size,
        summary.pp_size,
        summary.total_disk_bytes as f64 / 1e9,
        summary.arena_bytes as f64 / 1e9,
        summary.replicated_bytes as f64 / 1e9,
        summary.has_mtp,
        summary.has_dflash2,
        summary.out_dir.display(),
    )
}

pub(crate) fn run_rebalance_pp(req: RebalanceStageRequest) -> Result<()> {
    let summary = rebalance_onecw_pp4(&req)?;
    for info in &summary.ranks {
        println!(
            "[rebalance] stage={} rank={} layers=[{}..{}) tensors={} data={:.2}GB arena={:.2}GB",
            summary.pp_stage,
            info.rank,
            summary.start_layer,
            summary.end_layer,
            info.num_tensors,
            info.data_bytes as f64 / 1e9,
            info.arena_bytes as f64 / 1e9,
        );
    }
    println!(
        "[rebalance] DONE stage={} in {:.2}s -> {}",
        summary.pp_stage,
        summary.elapsed_s,
        summary.out_dir.display()
    );
    Ok(())
}

pub(crate) fn run_cache_ls(cache_dir: Option<&Path>) -> Result<()> {
    let cache = match cache_dir {
        Some(r) => PackCache::new(r),
        None => PackCache::default_location(),
    };
    let root = cache.root();
    println!("Pack cache root: {}", root.display());
    if !root.is_dir() {
        println!("(empty — directory does not exist yet)");
        return Ok(());
    }

    let mut entries: Vec<(String, u64, usize, String, String)> = Vec::new();
    let mut grand_total = 0u64;
    for p in cache.entries()? {
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let (bytes, ranks) = dir_pack_stats(&p);
        grand_total += bytes;
        let (arch, src) = read_pack_meta_info(&p);
        entries.push((name, bytes, ranks, arch, src));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    if entries.is_empty() {
        println!("(empty)");
        return Ok(());
    }
    println!(
        "{:<34} {:<6} {:<10} {:<30} SOURCE",
        "FINGERPRINT", "RANKS", "SIZE (GB)", "ARCH"
    );
    for (name, bytes, ranks, arch, src) in &entries {
        println!(
            "{:<34} {:<6} {:<10.2} {:<30} {}",
            name,
            ranks,
            *bytes as f64 / 1e9,
            arch,
            src
        );
    }
    println!(
        "\nTotal: {} cached pack(s), {:.2} GB",
        entries.len(),
        grand_total as f64 / 1e9
    );
    Ok(())
}

pub(crate) fn run_cache_clear(cache_dir: Option<&Path>) -> Result<()> {
    let cache = match cache_dir {
        Some(r) => PackCache::new(r),
        None => PackCache::default_location(),
    };
    let root = cache.root();
    if !root.is_dir() {
        println!(
            "Cache directory '{}' does not exist (0 bytes freed).",
            root.display()
        );
        return Ok(());
    }
    let (removed, freed, busy) = cache.clear()?;
    if busy > 0 {
        eprintln!("Skipped {busy} cache entries being packed.");
    }
    println!(
        "Cleared {} cached pack(s) from '{}' ({:.2} GB freed).",
        removed,
        root.display(),
        freed as f64 / 1e9
    );
    Ok(())
}

fn dir_pack_stats(dir: &Path) -> (u64, usize) {
    let mut bytes = 0u64;
    let mut ranks = 0usize;
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Ok(md) = p.metadata() {
                    bytes += md.len();
                }
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("1cw"))
                {
                    ranks += 1;
                }
            }
        }
    }
    (bytes, ranks)
}

fn read_pack_meta_info(dir: &Path) -> (String, String) {
    let val = onecat_plan::ModelConfig::pack_metadata(dir).unwrap_or_default();
    let arch = val
        .get("model_arch")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let src = val
        .get("source_model")
        .and_then(Value::as_str)
        .unwrap_or("-")
        .to_string();
    (arch, src)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use onecat_weights::{OnecwWriter, align_up};
    use serde_json::json;

    use super::*;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "onecat_cli_pack_{tag}_{}_{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_min_gguf(path: &Path, arch: &str, pre: &str) {
        let mut toks = [8u32.to_le_bytes().as_slice(), 2u64.to_le_bytes().as_slice()].concat();
        push_str(&mut toks, "a");
        push_str(&mut toks, "<|im_end|>");
        let merges = [8u32.to_le_bytes().as_slice(), 0u64.to_le_bytes().as_slice()].concat();
        let mut arch_v = Vec::new();
        push_str(&mut arch_v, arch);
        let mut model_v = Vec::new();
        push_str(&mut model_v, "gpt2");
        let mut pre_v = Vec::new();
        push_str(&mut pre_v, pre);
        let mut tpl_v = Vec::new();
        push_str(&mut tpl_v, "{{ messages[0].content }}");
        let kvs: Vec<(&str, u32, Vec<u8>)> = vec![
            ("general.architecture", 8, arch_v),
            ("tokenizer.ggml.model", 8, model_v),
            ("tokenizer.ggml.pre", 8, pre_v),
            ("tokenizer.ggml.tokens", 9, toks),
            ("tokenizer.ggml.merges", 9, merges),
            ("tokenizer.chat_template", 8, tpl_v),
        ];
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, v) in kvs {
            push_str(&mut hdr, k);
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&v);
        }
        hdr.resize(align_up(hdr.len() as u64, 32) as usize, 0);
        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
    }

    fn write_rank0(pack: &Path, arch: &str) {
        let mut w =
            OnecwWriter::create(pack.join("rank0.1cw"), 0, 1, 1, 1, arch, false, false).unwrap();
        let data = vec![0u8; 4 * 8 * 2];
        w.add_tensor(
            "embed_tokens.weight",
            Some(&data),
            "fp16",
            "row_major",
            vec![4, 8],
            data.len() as u64,
            true,
            1.0,
            false,
        )
        .unwrap();
        w.finish_replicated_phase().unwrap();
        w.finish().unwrap();
    }

    fn refresh_args(model: PathBuf, out: PathBuf) -> PackCliArgs {
        PackCliArgs {
            model,
            out,
            tp: 1,
            pp: 1,
            pp_stage: 0,
            layer_split: None,
            dflash2_dir: None,
            dspark_dir: None,
            embed_from: None,
            qpn2: false,
            dedup_replicated: true,
            engram_gguf: None,
            refresh_tokenizer: true,
        }
    }

    #[test]
    fn cli_refresh_tokenizer_rejects_foreign_targets_and_updates_valid_gguf_pack() {
        let tmp = TempDirGuard::new("refresh");
        let gguf = tmp.0.join("qwen2.gguf");
        write_min_gguf(&gguf, "qwen2", "qwen2");

        // 1. Non-GGUF source (safetensors dir) -> rejected.
        let st_src = tmp.0.join("st_src");
        fs::create_dir_all(&st_src).unwrap();
        fs::write(st_src.join("model.safetensors"), b"dummy").unwrap();
        let empty_out = tmp.0.join("empty_out");
        fs::create_dir_all(&empty_out).unwrap();
        assert!(run_pack(refresh_args(st_src, empty_out.clone())).is_err());
        assert_eq!(fs::read_dir(&empty_out).unwrap().count(), 0);

        // 2. Valid GGUF source + empty target dir -> rejected, stays empty.
        assert!(run_pack(refresh_args(gguf.clone(), empty_out.clone())).is_err());
        assert_eq!(fs::read_dir(&empty_out).unwrap().count(), 0);

        // 3. Valid GGUF source + Safetensors .1cw target -> rejected, files untouched.
        let st_pack = tmp.0.join("st_pack");
        fs::create_dir_all(&st_pack).unwrap();
        write_rank0(&st_pack, "Qwen2_5_VLForConditionalGeneration");
        let orig_tok = br#"{"keep":"vlm"}"#;
        fs::write(st_pack.join("tokenizer.json"), orig_tok).unwrap();
        fs::write(
            st_pack.join("config.json"),
            serde_json::to_vec(&json!({"model_type": "qwen2_5_vl", "vocab_size": 4})).unwrap(),
        )
        .unwrap();
        fs::write(
            st_pack.join("pack_meta.json"),
            serde_json::to_vec(&json!({"source_format": "safetensors", "tp_size": 1})).unwrap(),
        )
        .unwrap();
        assert!(run_pack(refresh_args(gguf.clone(), st_pack.clone())).is_err());
        assert_eq!(fs::read(st_pack.join("tokenizer.json")).unwrap(), orig_tok);
        assert!(!st_pack.join("tokenizer_config.json").exists());

        // 4. Valid GGUF source + matching legacy GGUF pack -> refreshes cleanly, preserves weights.
        let gguf_pack = tmp.0.join("gguf_pack");
        fs::create_dir_all(&gguf_pack).unwrap();
        write_rank0(&gguf_pack, "Qwen2ForCausalLM");
        let rank0_before = fs::read(gguf_pack.join("rank0.1cw")).unwrap();
        fs::write(
            gguf_pack.join("config.json"),
            serde_json::to_vec(&json!({
                "gguf_architecture": "qwen2",
                "model_type": "qwen2",
                "vocab_size": 4,
                "hidden_size": 8
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            gguf_pack.join("pack_meta.json"),
            serde_json::to_vec(&json!({
                "source_model": gguf.display().to_string(),
                "source_format": "gguf",
                "model_arch": "Qwen2ForCausalLM",
                "tp_size": 1,
                "pp_size": 1
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(gguf_pack.join("tokenizer.json"), br#"{"legacy":true}"#).unwrap();

        // Incompatible weight-pack option with --refresh-tokenizer must be rejected.
        let mut bad_opts = refresh_args(gguf.clone(), gguf_pack.clone());
        bad_opts.qpn2 = true;
        assert!(run_pack(bad_opts).is_err());
        let tok_after = fs::read(gguf_pack.join("tokenizer.json")).unwrap();
        assert_eq!(tok_after, br#"{"legacy":true}"#);

        run_pack(refresh_args(gguf, gguf_pack.clone())).unwrap();
        assert_eq!(fs::read(gguf_pack.join("rank0.1cw")).unwrap(), rank0_before);
        let refreshed_meta: Value =
            serde_json::from_slice(&fs::read(gguf_pack.join("pack_meta.json")).unwrap()).unwrap();
        assert_eq!(refreshed_meta["gguf_tokenizer_pre"], "qwen2");
        assert_eq!(refreshed_meta["gguf_tokenizer_schema"], 2);
    }

    fn write_minimal_onecw(path: &Path, tensor_names: &[&str]) {
        let tensors: Vec<_> = tensor_names.iter().map(|n| json!({ "name": n })).collect();
        let manifest = serde_json::to_vec(&json!({ "tensors": tensors })).unwrap();
        let manifest_offset: u64 = 80;
        let manifest_bytes: u64 = manifest.len() as u64;
        let data_offset: u64 = (manifest_offset + manifest_bytes).div_ceil(4096) * 4096;
        let mut hdr = [0u8; 80];
        hdr[0..8].copy_from_slice(b"1CW00001");
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
        hdr[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
        hdr[24..32].copy_from_slice(&manifest_bytes.to_le_bytes());
        hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
        let mut out = Vec::with_capacity(80 + manifest.len());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&manifest);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn resolve_mtp_steps_handles_legacy_partial_coexisting_and_explicit_k() {
        let dir = TempDirGuard::new("resolve_mtp_steps");

        // 1. Legacy DFlash2 pack (no pack_meta.json, dflash2.config_meta + dflash2.fc.weight).
        let legacy_df = dir.0.join("legacy_df");
        fs::create_dir_all(&legacy_df).unwrap();
        write_minimal_onecw(
            &legacy_df.join("rank0.1cw"),
            &["dflash2.config_meta", "dflash2.fc.weight"],
        );
        assert_eq!(resolve_mtp_steps(None, &legacy_df, 4).unwrap(), 7);
        assert_eq!(resolve_mtp_steps(Some(7), &legacy_df, 4).unwrap(), 7);
        assert_eq!(resolve_mtp_steps(Some(5), &legacy_df, 4).unwrap(), 5);
        assert_eq!(resolve_mtp_steps(Some(0), &legacy_df, 4).unwrap(), 0);
        assert!(resolve_mtp_steps(Some(8), &legacy_df, 4).is_err());

        // 2. Partial pack_meta.json (`has_mtp: true` only) + dflash2.meta + weight_packed.
        let partial_df = dir.0.join("partial_df");
        fs::create_dir_all(&partial_df).unwrap();
        write_minimal_onecw(
            &partial_df.join("rank0.1cw"),
            &["dflash2.meta", "dflash2.fc.weight_packed", "mtp.fc.weight"],
        );
        fs::write(
            partial_df.join("pack_meta.json"),
            serde_json::to_vec(&json!({ "has_mtp": true })).unwrap(),
        )
        .unwrap();
        assert_eq!(resolve_mtp_steps(None, &partial_df, 4).unwrap(), 7);

        // 3. Legacy MTP-only pack (no pack_meta.json, only mtp.fc_embedding.weight).
        let mtp_only = dir.0.join("mtp_only");
        fs::create_dir_all(&mtp_only).unwrap();
        write_minimal_onecw(&mtp_only.join("rank0.1cw"), &["mtp.fc_embedding.weight"]);
        assert_eq!(resolve_mtp_steps(None, &mtp_only, 4).unwrap(), 4);
        assert_eq!(resolve_mtp_steps(Some(5), &mtp_only, 4).unwrap(), 5);
        assert_eq!(resolve_mtp_steps(Some(0), &mtp_only, 4).unwrap(), 0);
    }

    #[test]
    fn rsi0074_format_pack_done_line_reports_mtp_and_dflash2_independently() {
        let make = |has_mtp, has_dflash2| onecat_weights::PackSummary {
            out_dir: PathBuf::from("/tmp/pack"),
            model_arch: "Qwen4ExpForConditionalGeneration".to_string(),
            tp_size: 4,
            pp_size: 1,
            total_disk_bytes: 120_000_000_000,
            arena_bytes: 30_000_000_000,
            replicated_bytes: 1_000_000_000,
            elapsed_s: 12.34,
            has_mtp,
            has_dflash2,
        };
        assert!(format_pack_done_line(&make(true, false)).contains("| mtp=true dflash2=false |"));
        assert!(format_pack_done_line(&make(false, true)).contains("| mtp=false dflash2=true |"));
        assert!(format_pack_done_line(&make(false, false)).contains("| mtp=false dflash2=false |"));
        assert!(format_pack_done_line(&make(true, true)).contains("| mtp=true dflash2=true |"));
    }
}
