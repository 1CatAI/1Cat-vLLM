// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Build-Time SM70 Silicon Hygiene Audit Gate (`onecat audit-ptx`).
//
// Runs `cuobjdump --dump-resource-usage` and `cuobjdump --list-elf` on compiled SM70
// artifacts (`lib1cat_sm70.so` or `.o` files) and enforces hard Volta silicon invariants:
//   1. Zero local/stack memory spills (`stack + local <= max_lmem`, default 0B).
//   2. Register count within SM70 occupancy ceiling (`regs <= max_regs`, default 128;
//      allowlisted high-tile WMMA/GDN/paged-prefill/skinny-MoE kernels up to 255).
//   3. Target ELF architecture strictly `sm_70` cubin (zero PTX-only JIT or foreign SM arch).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// Explicit allowlist only for verified high-tile WMMA/GDN/MoE kernels that intentionally use
/// >128 registers while keeping zero local/stack spill (`lmem == 0`).
const HIGH_REG_ALLOWLIST_PATTERNS: &[&str] = &[
    "nvfp4_qpn",
    "fp8_qpn",
    "flash_v100",
    "skinny_moe",
    "v41",
    "gdn_chunk",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KernelAuditRow {
    pub(crate) name: String,
    pub(crate) regs: u64,
    pub(crate) stack_bytes: u64,
    pub(crate) local_bytes: u64,
    pub(crate) shared_bytes: u64,
    pub(crate) status: String,
    pub(crate) reason: String,
}

#[derive(Debug, Clone)]
pub(crate) struct AuditPtxArgs {
    pub(crate) artifact: PathBuf,
    pub(crate) strict: bool,
    pub(crate) max_regs: u64,
    pub(crate) max_lmem: u64,
    pub(crate) json_out: Option<PathBuf>,
}

/// Extracts sorted unique SM architecture numbers from `sm_<digits>` occurrences in text.
pub(crate) fn extract_sm_arches(text: &str) -> Vec<String> {
    let mut sms = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if &bytes[i..i + 3] == b"sm_" {
            let start = i + 3;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                sms.insert(text[start..end].to_string());
                i = end;
                continue;
            }
        }
        i += 1;
    }
    sms.into_iter().collect()
}

fn parse_function_header(line: &str) -> Option<&str> {
    let idx = line.find("Function")?;
    let after = &line[idx + "Function".len()..];
    let first = after.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    let rest = after.trim_start();
    // Handle both mangled `Function _Z16foo:` and demangled `Function ns::foo:` headers.
    let name = if let Some(stripped) = rest.trim_end().strip_suffix(':') {
        stripped.trim()
    } else {
        let colon = rest.find(':')?;
        rest[..colon].trim()
    };
    if name.is_empty() { None } else { Some(name) }
}

fn extract_metric(line: &str, key: &str) -> Option<u64> {
    let mut offset = 0usize;
    while let Some(pos) = line[offset..].find(key) {
        let abs = offset + pos;
        let boundary_ok = abs == 0
            || !line.as_bytes()[abs - 1].is_ascii_alphanumeric()
                && line.as_bytes()[abs - 1] != b'_';
        let val_start = abs + key.len();
        if boundary_ok {
            let digits_end = line[val_start..]
                .find(|c: char| !c.is_ascii_digit())
                .map_or(line.len(), |d| val_start + d);
            if digits_end > val_start {
                return line[val_start..digits_end].parse::<u64>().ok();
            }
        }
        offset = val_start;
    }
    None
}

/// Parses `cuobjdump --dump-resource-usage` output into per-kernel audit rows.
pub(crate) fn parse_resource_usage(
    text: &str,
    max_regs: u64,
    max_lmem: u64,
) -> Vec<KernelAuditRow> {
    let mut rows = Vec::new();
    let mut cur_func: Option<String> = None;

    for line in text.lines() {
        if let Some(name) = parse_function_header(line) {
            cur_func = Some(name.to_string());
            continue;
        }
        let Some(ref func_name) = cur_func else {
            continue;
        };
        let Some(regs) = extract_metric(line, "REG:") else {
            continue;
        };
        let stack_bytes = extract_metric(line, "STACK:").unwrap_or(0);
        let local_bytes = extract_metric(line, "LOCAL:").unwrap_or(0);
        let shared_bytes = extract_metric(line, "SHARED:")
            .or_else(|| extract_metric(line, "SMEM:"))
            .unwrap_or(0);
        let spill = stack_bytes.saturating_add(local_bytes);

        let (status, reason) = if spill > max_lmem {
            (
                "FAIL".to_string(),
                format!("local/stack spill {spill}B > {max_lmem}B"),
            )
        } else if regs > max_regs {
            if HIGH_REG_ALLOWLIST_PATTERNS
                .iter()
                .any(|p| func_name.contains(p))
                && regs <= 255
            {
                (
                    "ALLOW".to_string(),
                    format!("allowlisted high-tile WMMA ({regs} regs)"),
                )
            } else {
                ("FAIL".to_string(), format!("regs {regs} > {max_regs}"))
            }
        } else {
            ("PASS".to_string(), String::new())
        };

        rows.push(KernelAuditRow {
            name: func_name.clone(),
            regs,
            stack_bytes,
            local_bytes,
            shared_bytes,
            status,
            reason,
        });
        cur_func = None;
    }
    rows
}

pub(crate) fn format_summary_line(
    artifact: &Path,
    rows: &[KernelAuditRow],
    sms: &[String],
    max_lmem: u64,
    max_regs: u64,
) -> String {
    let fname = artifact
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let fail_count = rows.iter().filter(|r| r.status == "FAIL").count();
    let sms_list = sms
        .iter()
        .map(|s| format!("'{s}'"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "[sm70_ptx_audit] {fname}: kernels={} sms=[{sms_list}] fails={fail_count} (max_lmem={max_lmem}B, max_regs={max_regs})",
        rows.len()
    )
}

pub(crate) fn build_json_report(artifact: &Path, sms: &[String], rows: &[KernelAuditRow]) -> Value {
    let has_sm70 = sms.iter().any(|s| s == "70");
    let fail_count = rows.iter().filter(|r| r.status == "FAIL").count();
    let kernels: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "name": r.name,
                "regs": r.regs,
                "stack_bytes": r.stack_bytes,
                "local_bytes": r.local_bytes,
                "shared_bytes": r.shared_bytes,
                "status": r.status,
                "reason": r.reason,
            })
        })
        .collect();
    json!({
        "artifact": artifact.display().to_string(),
        "sms": sms,
        "has_sm70": has_sm70,
        "total_kernels": rows.len(),
        "fail_count": fail_count,
        "kernels": kernels,
    })
}

pub(crate) fn validate_strict_gates(
    sms: &[String],
    elf_sms: &[String],
    rows: &[KernelAuditRow],
) -> Result<()> {
    let has_sm70 = sms.iter().any(|s| s == "70");
    if !has_sm70 {
        eprintln!("[sm70_ptx_audit] FAIL: sm_70 cubin missing from artifact!");
        bail!("sm_70 cubin missing from artifact");
    }
    let foreign: Vec<&str> = elf_sms
        .iter()
        .filter(|s| s.as_str() != "70")
        .map(String::as_str)
        .collect();
    if !foreign.is_empty() {
        eprintln!(
            "[sm70_ptx_audit] FAIL: non-sm_70 cubin architecture(s) present: {:?}",
            foreign
        );
        bail!("non-sm_70 cubin architecture(s) present: {:?}", foreign);
    }
    if rows.is_empty() {
        eprintln!("[sm70_ptx_audit] FAIL: zero CUDA kernels found in artifact!");
        bail!("zero CUDA kernels found in artifact");
    }
    let fail_count = rows.iter().filter(|r| r.status == "FAIL").count();
    if fail_count > 0 {
        eprintln!("[sm70_ptx_audit] FAIL: {fail_count} kernel(s) violated silicon budget!");
        bail!("{fail_count} kernel(s) violated silicon budget");
    }
    Ok(())
}

fn run_cuobjdump(artifact: &Path) -> Result<(String, Vec<String>, Vec<String>)> {
    let res = Command::new("cuobjdump")
        .arg("--dump-resource-usage")
        .arg(artifact)
        .output()
        .context(
            "failed to execute `cuobjdump --dump-resource-usage` (is CUDA toolkit in PATH?)",
        )?;
    if !res.status.success() {
        let stderr = String::from_utf8_lossy(&res.stderr);
        bail!(
            "cuobjdump failed ({}) on {}: {}",
            res.status,
            artifact.display(),
            stderr.trim()
        );
    }
    let res_stdout = String::from_utf8_lossy(&res.stdout).into_owned();

    let elf_res = Command::new("cuobjdump")
        .arg("--list-elf")
        .arg(artifact)
        .output()
        .context("failed to execute `cuobjdump --list-elf`")?;
    let elf_stdout = String::from_utf8_lossy(&elf_res.stdout).into_owned();

    let elf_sms = extract_sm_arches(&elf_stdout);
    let mut combined = String::with_capacity(elf_stdout.len() + res_stdout.len() + 1);
    combined.push_str(&elf_stdout);
    combined.push('\n');
    combined.push_str(&res_stdout);
    let sms = extract_sm_arches(&combined);
    Ok((res_stdout, sms, elf_sms))
}

pub(crate) fn run_audit_ptx(args: AuditPtxArgs) -> Result<()> {
    if !args.artifact.exists() {
        eprintln!(
            "[sm70_ptx_audit] ERROR: artifact not found: {}",
            args.artifact.display()
        );
        bail!("artifact not found: {}", args.artifact.display());
    }

    let (raw, sms, elf_sms) = run_cuobjdump(&args.artifact)?;
    let rows = parse_resource_usage(&raw, args.max_regs, args.max_lmem);

    println!(
        "{}",
        format_summary_line(&args.artifact, &rows, &sms, args.max_lmem, args.max_regs)
    );
    for r in &rows {
        if r.status != "PASS" {
            println!(
                "  [{}] {}: regs={} stack={}B local={}B smem={}B ({})",
                r.status, r.name, r.regs, r.stack_bytes, r.local_bytes, r.shared_bytes, r.reason
            );
        }
    }

    if let Some(ref json_out) = args.json_out {
        if let Some(parent) = json_out.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let report = build_json_report(&args.artifact, &sms, &rows);
        fs::write(json_out, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("failed writing audit JSON to {}", json_out.display()))?;
    }

    if args.strict {
        validate_strict_gates(&sms, &elf_sms, &rows)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CUOBJDUMP: &str = "\
Fatbin elf code:
================
arch = sm_70
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:16
 Function _Z18rmsnorm_fp16_sm70v:
  REG:48 STACK:0 SHARED:2048 LOCAL:0 CONSTANT[0]:360 TEXTURE:0
 Function _Z24nvfp4_qpn2_gemv_sm70_kernv:
  REG:168 STACK:0 SHARED:16384 LOCAL:0 CONSTANT[0]:420
 Function _Z20gdn_chunk_delta_sm70v:
  REG:200 STACK:0 SMEM:24576 LOCAL:0
 Function _Z22random_high_reg_kernelv:
  REG:144 STACK:0 SHARED:0 LOCAL:0
";

    #[test]
    fn parse_cuobjdump_pass_allowlist_and_reg_violation() {
        let rows = parse_resource_usage(SAMPLE_CUOBJDUMP, 128, 0);
        assert_eq!(rows.len(), 4);

        assert_eq!(rows[0].name, "_Z18rmsnorm_fp16_sm70v");
        assert_eq!(rows[0].regs, 48);
        assert_eq!(rows[0].shared_bytes, 2048);
        assert_eq!(rows[0].status, "PASS");

        assert_eq!(rows[1].name, "_Z24nvfp4_qpn2_gemv_sm70_kernv");
        assert_eq!(rows[1].regs, 168);
        assert_eq!(rows[1].status, "ALLOW");
        assert!(rows[1].reason.contains("allowlisted"));

        assert_eq!(rows[2].name, "_Z20gdn_chunk_delta_sm70v");
        assert_eq!(rows[2].regs, 200);
        assert_eq!(rows[2].shared_bytes, 24576);
        assert_eq!(rows[2].status, "ALLOW");

        assert_eq!(rows[3].name, "_Z22random_high_reg_kernelv");
        assert_eq!(rows[3].regs, 144);
        assert_eq!(rows[3].status, "FAIL");
        assert!(rows[3].reason.contains("regs 144 > 128"));
    }

    #[test]
    fn detects_lmem_and_stack_spill_even_for_allowlisted_kernels() {
        let spill_dump = "\
 Function _Z20flash_v100_paged_kernv:
  REG:128 STACK:5728 SHARED:8192 LOCAL:0
 Function _Z18skinny_moe_fp8_sm70v:
  REG:160 STACK:0 SHARED:4096 LOCAL:64
 Function _Z20v41_mla_attn_overcapv:
  REG:256 STACK:0 SHARED:0 LOCAL:0
";
        let rows = parse_resource_usage(spill_dump, 128, 0);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].status, "FAIL");
        assert_eq!(rows[0].stack_bytes, 5728);
        assert!(rows[0].reason.contains("5728B > 0B"));

        assert_eq!(rows[1].status, "FAIL");
        assert_eq!(rows[1].local_bytes, 64);
        assert!(rows[1].reason.contains("64B > 0B"));

        assert_eq!(rows[2].status, "FAIL");
        assert!(rows[2].reason.contains("regs 256 > 128"));
    }

    #[test]
    fn extracts_sm_arches_and_enforces_sm70_only_strict_gate() {
        let elf_ok = "ELF file    1: lib1cat_sm70.1.sm_70.cubin\nELF file    2: lib1cat_sm70.2.sm_70.cubin\n";
        let sms = extract_sm_arches(elf_ok);
        assert_eq!(sms, vec!["70"]);

        let clean_rows = parse_resource_usage(
            " Function _Z10ok_kernelv:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n",
            128,
            0,
        );
        assert!(validate_strict_gates(&sms, &sms, &clean_rows).is_ok());

        let missing_sm70 = vec!["80".to_string()];
        assert!(validate_strict_gates(&missing_sm70, &missing_sm70, &clean_rows).is_err());

        let mixed_sms = vec!["70".to_string(), "80".to_string()];
        assert!(validate_strict_gates(&mixed_sms, &mixed_sms, &clean_rows).is_err());
        assert!(validate_strict_gates(&sms, &sms, &[]).is_err());
    }

    #[test]
    fn formats_summary_line_and_json_report_matching_contract() {
        let rows = parse_resource_usage(
            " Function _Z4ker1v:\n  REG:64 STACK:0 SHARED:1024 LOCAL:0\n Function _Z9fp8_qpn_kv:\n  REG:160 STACK:0 SHARED:0 LOCAL:0\n",
            128,
            0,
        );
        let sms = vec!["70".to_string()];
        let path = Path::new("/build/cpp/lib1cat_sm70.so");
        let summary = format_summary_line(path, &rows, &sms, 0, 128);
        assert_eq!(
            summary,
            "[sm70_ptx_audit] lib1cat_sm70.so: kernels=2 sms=['70'] fails=0 (max_lmem=0B, max_regs=128)"
        );

        let report = build_json_report(path, &sms, &rows);
        assert_eq!(report["has_sm70"], json!(true));
        assert_eq!(report["total_kernels"], json!(2));
        assert_eq!(report["fail_count"], json!(0));
        assert_eq!(report["kernels"][1]["status"], json!("ALLOW"));
    }
}
