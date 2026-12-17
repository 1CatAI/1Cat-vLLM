// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — SM70 hardware & native backend plugin diagnostics (`onecat doctor`).

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::{
    BackendInfo, DeviceInfo, probe_all_devices, query_backend_info, verify_abi_version,
};
use onecat_plan::backend::{ArchBackend, BackendCapabilities};
use onecat_plan::{CommBackendMode, InterconnectProfile};
use serde_json::{Value, json};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub(crate) fn capability_flag_names(caps: BackendCapabilities) -> Vec<&'static str> {
    const FLAGS: [(u32, &str); 10] = [
        (BackendCapabilities::WMMA_FP16, "wmma_fp16"),
        (BackendCapabilities::NVLINK_P2P_LL, "nvlink_p2p_ll"),
        (BackendCapabilities::FP8_EMULATED, "fp8_emulated"),
        (BackendCapabilities::FP8_NATIVE_TC, "fp8_native_tc"),
        (BackendCapabilities::BF16_NATIVE, "bf16_native"),
        (BackendCapabilities::TMA_WGMMA, "tma_wgmma"),
        (BackendCapabilities::LORA_BGMV, "lora_bgmv"),
        (BackendCapabilities::MOE_GEGLU, "moe_geglu"),
        (BackendCapabilities::GREEN_CTX_LANE, "green_ctx_lane"),
        (BackendCapabilities::KV_TQ4_QSA_D256, "kv_tq4_qsa_d256"),
    ];
    FLAGS
        .iter()
        .filter_map(|&(mask, name)| caps.contains(mask).then_some(name))
        .collect()
}

// Search directories are build hints. Only a unique live mapping identifies the running backend.
fn mapped_backend_library(maps: &str, library: &str) -> Option<PathBuf> {
    let mut paths = maps.lines().filter_map(|line| {
        let start = line.find('/')?;
        let path = Path::new(&line[start..]);
        (path.file_name()? == library).then_some(path)
    });
    let first = paths.next()?;
    paths.all(|path| path == first).then(|| first.to_path_buf())
}

fn resolve_active_backend_lib(backend: &BackendInfo) -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    mapped_backend_library(&maps, &backend.backend_lib)
}

struct DoctorReport {
    cap_flags: Vec<&'static str>,
    warnings: Vec<String>,
    hints: Vec<String>,
    json_payload: Value,
}

fn build_doctor_report(
    abi: u32,
    backend: &BackendInfo,
    resolved_lib: Option<&Path>,
    gpus: &[DeviceInfo],
    min_sm_clock: i32,
) -> DoctorReport {
    let caps = BackendCapabilities::from_backend_info(backend);
    let cap_flags = capability_flag_names(caps);

    let mut warnings = Vec::new();
    let mut hints = Vec::new();
    let mut gpu_items = Vec::with_capacity(gpus.len());
    let mut has_idle_clock = false;
    let mut has_non_sm70 = false;
    let mut v3_plugin_targets: Vec<&'static str> = Vec::new();

    for g in gpus {
        let target_backend = ArchBackend::from_compute_capability(g.sm_major, g.sm_minor);
        if g.sm_major != 7 || g.sm_minor != 0 {
            has_non_sm70 = true;
            if let Some(target) = target_backend {
                let lib = target.backend_lib_name();
                if !v3_plugin_targets.contains(&lib) {
                    v3_plugin_targets.push(lib);
                }
                warnings.push(format!(
                    "GPU {} ({}) is SM{}.{}, expected SM70 (Tesla V100); matching v3.0 backend plugin target: {}",
                    g.device_id, g.name, g.sm_major, g.sm_minor, lib
                ));
            } else {
                warnings.push(format!(
                    "GPU {} ({}) is SM{}.{}, expected SM70 (Tesla V100); no v3.0 backend plugin target defined",
                    g.device_id, g.name, g.sm_major, g.sm_minor
                ));
            }
        }
        if g.sm_clock_mhz > 0 && g.sm_clock_mhz < min_sm_clock {
            has_idle_clock = true;
            warnings.push(format!(
                "GPU {} SM clock {} MHz < {} MHz threshold (normal when GPU is idle in P8 state)",
                g.device_id, g.sm_clock_mhz, min_sm_clock
            ));
        }
        if g.ecc_uncorrected > 0 {
            warnings.push(format!(
                "GPU {} has {} uncorrected ECC errors",
                g.device_id, g.ecc_uncorrected
            ));
            hints.push(format!(
                "GPU {} has uncorrected ECC errors: drain workload and reset/replace GPU before production serving.",
                g.device_id
            ));
        }
        gpu_items.push(json!({
            "device_id": g.device_id,
            "name": g.name,
            "sm_major": g.sm_major,
            "sm_minor": g.sm_minor,
            "sm_count": g.sm_count,
            "sm_clock_mhz": g.sm_clock_mhz,
            "mem_clock_mhz": g.mem_clock_mhz,
            "free_vram_bytes": g.free_vram_bytes,
            "total_vram_bytes": g.total_vram_bytes,
            "free_vram_gib": (g.free_vram_bytes as f64 / GIB * 100.0).round() / 100.0,
            "total_vram_gib": (g.total_vram_bytes as f64 / GIB * 100.0).round() / 100.0,
            "ecc_uncorrected": g.ecc_uncorrected,
            "nvlink_peers_mask": g.nvlink_peers_mask,
            "p2p_peers_mask": g.p2p_peers_mask,
            "peer_atomic_mask": g.peer_atomic_mask,
            "can_map_host_memory": g.can_map_host_memory,
            "target_backend": target_backend.map(ArchBackend::arch_name),
            "target_backend_lib": target_backend.map(ArchBackend::backend_lib_name),
        }));
    }

    let all_ids: Vec<i32> = gpus.iter().map(|g| g.device_id).collect();
    let all_refs: Vec<&DeviceInfo> = gpus.iter().collect();
    let interconnect = InterconnectProfile::resolve(&all_refs, &all_ids, CommBackendMode::Auto)
        .unwrap_or_default();

    if has_idle_clock {
        hints.push(
            "Idle V100 GPUs drop to 135 MHz (P8). For peak low-latency serving, enable persistence and lock boost clocks: sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1380,1530".to_string()
        );
    }
    if has_non_sm70 {
        if v3_plugin_targets.is_empty() {
            hints.push(
                "1Cat-vLLM V2 native AOT kernels target SM70 (Tesla V100). Use CUDA_VISIBLE_DEVICES to select only V100 GPUs on mixed-GPU hosts.".to_string()
            );
        } else {
            hints.push(format!(
                "1Cat-vLLM V2 ships native SM70 ({}) kernels; non-SM70 GPU(s) map to v3.0 backend plugin target(s): {}. Use CUDA_VISIBLE_DEVICES to select only V100 GPUs on mixed-GPU hosts.",
                backend.backend_lib,
                v3_plugin_targets.join(", ")
            ));
        }
    }

    let resolved_path_str = resolved_lib.map(|p| p.display().to_string());
    let json_payload = json!({
        "schema_version": "onecat-doctor/v1",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "abi_version": abi,
        "backend": {
            "arch_name": backend.arch_name,
            "backend_name": backend.backend_lib,
            "abi_version": backend.abi_version,
            "min_sm": backend.min_sm,
            "max_sm": backend.max_sm,
            "caps_mask": backend.caps_mask,
            "capabilities": cap_flags,
            "resolved_library_path": resolved_path_str,
        },
        "healthy": !has_non_sm70 && gpus.iter().all(|g| g.ecc_uncorrected == 0),
        "interconnect": {
            "tier": interconnect.tier.as_str(),
            "comm_backend": interconnect.effective_mode.as_str(),
            "lane_comm_backend": interconnect.lane_mode.as_str(),
            "all_nvlink": interconnect.all_nvlink,
            "all_p2p": interconnect.all_p2p,
            "all_peer_atomic": interconnect.all_peer_atomic,
            "all_host_mapped": interconnect.all_host_mapped,
        },
        "warnings": warnings,
        "hints": hints,
        "gpu_count": gpus.len(),
        "gpus": gpu_items,
    });

    DoctorReport {
        cap_flags,
        warnings,
        hints,
        json_payload,
    }
}

pub(crate) fn run_doctor(min_sm_clock: i32, json_out: bool) -> Result<()> {
    let abi = verify_abi_version()?;
    let backend = query_backend_info()?;
    let resolved_lib = resolve_active_backend_lib(&backend);
    let gpus = probe_all_devices()?;
    if gpus.is_empty() {
        bail!("no CUDA GPUs detected");
    }

    let report = build_doctor_report(abi, &backend, resolved_lib.as_deref(), &gpus, min_sm_clock);

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report.json_payload)?);
        return Ok(());
    }

    println!(
        "=== 1Cat-vLLM {} Hardware & Backend Doctor ===",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "Native Backend      : {} ({})",
        backend.arch_name, backend.backend_lib
    );
    println!(
        "Backend ABI / SM    : {} (OK) | SM{}..=SM{}",
        backend.abi_version, backend.min_sm, backend.max_sm
    );
    println!("Backend Capabilities: [{}]", report.cap_flags.join(", "));
    let lib_display = match resolved_lib.as_ref() {
        Some(p) => p.display().to_string(),
        None => "(active library path unavailable)".to_string(),
    };
    println!("Backend Library Path: {lib_display}");
    println!("Detected GPUs       : {}", gpus.len());
    println!(
        "{:<4} {:<26} {:<6} {:<4} {:<10} {:<10} {:<15} {:<6} {:<10}",
        "ID", "Name", "Arch", "SMs", "SM_MHz", "Mem_MHz", "Free/Tot GiB", "ECC", "NVL_Mask"
    );
    for g in &gpus {
        println!(
            "{:<4} {:<26} SM{}.{:<2} {:<4} {:<10} {:<10} {:>5.2}/{:<8.2} {:<6} 0x{:08x}",
            g.device_id,
            g.name,
            g.sm_major,
            g.sm_minor,
            g.sm_count,
            g.sm_clock_mhz,
            g.mem_clock_mhz,
            g.free_vram_bytes as f64 / GIB,
            g.total_vram_bytes as f64 / GIB,
            g.ecc_uncorrected,
            g.nvlink_peers_mask,
        );
    }
    for w in &report.warnings {
        println!("  [WARN] {w}");
    }
    for h in &report.hints {
        println!("  [HINT] {h}");
    }

    let all_ids: Vec<i32> = gpus.iter().map(|g| g.device_id).collect();
    let all_refs: Vec<&DeviceInfo> = gpus.iter().collect();
    let ic = InterconnectProfile::resolve(&all_refs, &all_ids, CommBackendMode::Auto)
        .unwrap_or_default();
    println!(
        "\nInterconnect Topology: tier={} | default_comm={} | lane_comm={}",
        ic.tier, ic.effective_mode, ic.lane_mode
    );
    println!("Peer Link Matrix (NVL = NVLink P2P, P2P = PCIe Switch P2P, HOST = Host-Mapped):");
    print!("     ");
    for g in &gpus {
        print!(" GPU{:<2}", g.device_id);
    }
    println!();
    for g in &gpus {
        print!("GPU{:<2}", g.device_id);
        for peer in &gpus {
            if g.device_id == peer.device_id {
                print!("   X  ");
            } else {
                let bit = 1u32.checked_shl(peer.device_id as u32).unwrap_or(0);
                if (g.nvlink_peers_mask & bit) != 0 {
                    print!("  NVL ");
                } else if (g.p2p_peers_mask & bit) != 0 {
                    print!("  P2P ");
                } else if g.can_map_host_memory && peer.can_map_host_memory {
                    print!(" HOST ");
                } else {
                    print!("  NO  ");
                }
            }
        }
        println!();
    }

    if report.warnings.is_empty() {
        println!(
            "\n[DOCTOR PASS] All {} GPUs healthy and ready for 1Cat {}.",
            gpus.len(),
            env!("CARGO_PKG_VERSION")
        );
    } else {
        println!(
            "\n[DOCTOR WARN] {} issue(s) detected.",
            report.warnings.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_path_uses_only_unambiguous_live_mappings() {
        let name = "lib1cat_sm70.so";
        let maps = "100-200 r--p 0 00:00 6 /app dir/lib1cat_sm70.so\n200-300 r-xp 0 00:00 6 /app dir/lib1cat_sm70.so\n300-400 r--p 0 00:00 1 /tmp/lib1cat_sm70.so.old";
        assert_eq!(
            mapped_backend_library(maps, name),
            Some(PathBuf::from("/app dir/lib1cat_sm70.so"))
        );
        assert!(mapped_backend_library(maps, "lib1cat_sm80.so").is_none());
        assert!(
            mapped_backend_library(
                &format!("{maps}\n500-600 r-xp 0 00:00 7 /other/{name}"),
                name
            )
            .is_none()
        );
    }

    fn sample_sm70_backend() -> BackendInfo {
        BackendInfo {
            abi_version: onecat_ops::ONECAT_ABI_VERSION,
            min_sm: 70,
            max_sm: 70,
            caps_mask: BackendCapabilities::baseline_for_arch(ArchBackend::Sm70).bits(),
            arch_name: "sm70".to_string(),
            backend_lib: "lib1cat_sm70.so".to_string(),
        }
    }

    fn sample_gpu(id: i32, name: &str, sm_major: i32, sm_minor: i32) -> DeviceInfo {
        DeviceInfo {
            device_id: id,
            sm_major,
            sm_minor,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * 1024 * 1024 * 1024,
            free_vram_bytes: 31 * 1024 * 1024 * 1024,
            nvlink_peers_mask: 0,
            p2p_peers_mask: 0,
            peer_atomic_mask: 0,
            can_map_host_memory: true,
            ecc_uncorrected: 0,
            name: name.to_string(),
        }
    }

    #[test]
    fn capability_flag_names_cover_sm70_and_sm90() {
        let sm70 = capability_flag_names(BackendCapabilities::baseline_for_arch(ArchBackend::Sm70));
        assert_eq!(
            sm70,
            vec![
                "wmma_fp16",
                "nvlink_p2p_ll",
                "fp8_emulated",
                "lora_bgmv",
                "moe_geglu",
            ]
        );
        let sm90 = capability_flag_names(BackendCapabilities::baseline_for_arch(ArchBackend::Sm90));
        assert!(sm90.contains(&"fp8_native_tc"));
        assert!(sm90.contains(&"bf16_native"));
        assert!(sm90.contains(&"tma_wgmma"));
        assert!(!sm90.contains(&"fp8_emulated"));
    }

    #[test]
    fn doctor_report_includes_backend_plugin_and_v3_targets() {
        let backend = sample_sm70_backend();
        let lib_path = Path::new("/usr/local/lib/lib1cat_sm70.so");
        let gpus = vec![
            sample_gpu(0, "Tesla V100-SXM2-32GB", 7, 0),
            sample_gpu(1, "NVIDIA A100-SXM4-80GB", 8, 0),
            sample_gpu(2, "NVIDIA L40S", 8, 9),
            sample_gpu(3, "NVIDIA H100 80GB HBM3", 9, 0),
        ];

        let report = build_doctor_report(
            onecat_ops::ONECAT_ABI_VERSION,
            &backend,
            Some(lib_path),
            &gpus,
            1200,
        );

        assert_eq!(report.json_payload["schema_version"], "onecat-doctor/v1");
        assert_eq!(report.json_payload["backend"]["arch_name"], "sm70");
        assert_eq!(
            report.json_payload["backend"]["backend_name"],
            "lib1cat_sm70.so"
        );
        assert_eq!(report.json_payload["backend"]["min_sm"], 70);
        assert_eq!(report.json_payload["backend"]["max_sm"], 70);
        assert_eq!(
            report.json_payload["backend"]["resolved_library_path"],
            "/usr/local/lib/lib1cat_sm70.so"
        );
        assert_eq!(report.json_payload["healthy"], false);
        assert_eq!(
            report.json_payload["gpus"][1]["target_backend_lib"],
            "lib1cat_sm80.so"
        );
        assert_eq!(
            report.json_payload["gpus"][2]["target_backend_lib"],
            "lib1cat_sm89.so"
        );
        assert_eq!(
            report.json_payload["gpus"][3]["target_backend_lib"],
            "lib1cat_sm90.so"
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("lib1cat_sm80.so"))
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("lib1cat_sm89.so"))
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains("lib1cat_sm90.so"))
        );
    }
}
