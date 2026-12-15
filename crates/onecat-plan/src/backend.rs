// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Multi-Architecture Native Backend Plugin Boundary.

//! Architecture-aware native backend selection, dynamic library resolution, and
//! capability discovery for `lib1cat_<arch>.so` plugins (`sm70`, `sm80`, `sm89`, `sm90`).

use std::fmt;
use std::path::{Path, PathBuf};

use onecat_ops::{BackendInfo, OnecatBackendCaps};
use serde::{Deserialize, Serialize};

/// Supported NVIDIA GPU architecture backend plugins.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchBackend {
    /// NVIDIA Volta (`sm_70`, e.g., V100).
    Sm70,
    /// NVIDIA Ampere (`sm_80` / `sm_86`, e.g., A100 / A10 / RTX 3090).
    Sm80,
    /// NVIDIA Ada Lovelace (`sm_89`, e.g., L40S / RTX 4090).
    Sm89,
    /// NVIDIA Hopper (`sm_90`, e.g., H100 / H200).
    Sm90,
}

impl ArchBackend {
    /// Map a CUDA compute capability `(major, minor)` to its native backend plugin.
    #[inline]
    pub const fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (7, 0) => Some(Self::Sm70),
            (8, 0) | (8, 6) => Some(Self::Sm80),
            (8, 9) => Some(Self::Sm89),
            (9, 0) => Some(Self::Sm90),
            _ => None,
        }
    }

    /// Canonical lowercase architecture identifier (e.g., `"sm70"`).
    #[inline]
    pub const fn arch_name(self) -> &'static str {
        match self {
            Self::Sm70 => "sm70",
            Self::Sm80 => "sm80",
            Self::Sm89 => "sm89",
            Self::Sm90 => "sm90",
        }
    }

    /// Shared library filename for this backend plugin (e.g., `"lib1cat_sm70.so"`).
    #[inline]
    pub const fn backend_lib_name(self) -> &'static str {
        match self {
            Self::Sm70 => "lib1cat_sm70.so",
            Self::Sm80 => "lib1cat_sm80.so",
            Self::Sm89 => "lib1cat_sm89.so",
            Self::Sm90 => "lib1cat_sm90.so",
        }
    }

    /// Minimum SM version supported by this backend (`major * 10 + minor`).
    #[inline]
    pub const fn min_sm(self) -> u32 {
        match self {
            Self::Sm70 => 70,
            Self::Sm80 => 80,
            Self::Sm89 => 89,
            Self::Sm90 => 90,
        }
    }

    /// Maximum SM version supported by this backend (`major * 10 + minor`).
    #[inline]
    pub const fn max_sm(self) -> u32 {
        match self {
            Self::Sm70 => 70,
            Self::Sm80 => 86,
            Self::Sm89 => 89,
            Self::Sm90 => 90,
        }
    }
}

impl fmt::Display for ArchBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.arch_name())
    }
}

/// Typed wrapper over the `OnecatBackendCaps` capability bitmask reported by a backend plugin.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BackendCapabilities {
    bits: u32,
}

impl BackendCapabilities {
    pub const WMMA_FP16: u32 = OnecatBackendCaps::ONECAT_CAP_WMMA_FP16 as u32;
    pub const NVLINK_P2P_LL: u32 = OnecatBackendCaps::ONECAT_CAP_NVLINK_P2P_LL as u32;
    pub const FP8_EMULATED: u32 = OnecatBackendCaps::ONECAT_CAP_FP8_EMULATED as u32;
    pub const FP8_NATIVE_TC: u32 = OnecatBackendCaps::ONECAT_CAP_FP8_NATIVE_TC as u32;
    pub const BF16_NATIVE: u32 = OnecatBackendCaps::ONECAT_CAP_BF16_NATIVE as u32;
    pub const TMA_WGMMA: u32 = OnecatBackendCaps::ONECAT_CAP_TMA_WGMMA as u32;
    pub const LORA_BGMV: u32 = OnecatBackendCaps::ONECAT_CAP_LORA_BGMV as u32;
    pub const MOE_GEGLU: u32 = OnecatBackendCaps::ONECAT_CAP_MOE_GEGLU as u32;
    pub const GREEN_CTX_LANE: u32 = OnecatBackendCaps::ONECAT_CAP_GREEN_CTX_LANE as u32;
    pub const KV_TQ4_QSA_D256: u32 = OnecatBackendCaps::ONECAT_CAP_KV_TQ4_QSA_D256 as u32;

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self { bits }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.bits & mask) == mask
    }

    #[inline]
    pub fn from_backend_info(info: &BackendInfo) -> Self {
        Self {
            bits: info.caps_mask,
        }
    }

    /// Expected baseline capabilities for a given GPU architecture plugin.
    #[inline]
    pub const fn baseline_for_arch(arch: ArchBackend) -> Self {
        let bits = match arch {
            ArchBackend::Sm70 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_EMULATED
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
            ArchBackend::Sm80 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_EMULATED
                    | Self::BF16_NATIVE
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
            ArchBackend::Sm89 => {
                Self::WMMA_FP16
                    | Self::FP8_NATIVE_TC
                    | Self::BF16_NATIVE
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
            ArchBackend::Sm90 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_NATIVE_TC
                    | Self::BF16_NATIVE
                    | Self::TMA_WGMMA
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
        };
        Self { bits }
    }

    #[inline]
    pub const fn has_wmma_fp16(self) -> bool {
        self.contains(Self::WMMA_FP16)
    }

    #[inline]
    pub const fn has_nvlink_p2p_ll(self) -> bool {
        self.contains(Self::NVLINK_P2P_LL)
    }

    #[inline]
    pub const fn has_fp8_emulated(self) -> bool {
        self.contains(Self::FP8_EMULATED)
    }

    #[inline]
    pub const fn has_fp8_native_tc(self) -> bool {
        self.contains(Self::FP8_NATIVE_TC)
    }

    #[inline]
    pub const fn has_bf16_native(self) -> bool {
        self.contains(Self::BF16_NATIVE)
    }

    #[inline]
    pub const fn has_tma_wgmma(self) -> bool {
        self.contains(Self::TMA_WGMMA)
    }

    #[inline]
    pub const fn has_lora_bgmv(self) -> bool {
        self.contains(Self::LORA_BGMV)
    }

    #[inline]
    pub const fn has_moe_geglu(self) -> bool {
        self.contains(Self::MOE_GEGLU)
    }
}

/// Resolve the on-disk shared library path for `arch` using deterministic search priority:
///
/// 1. Caller-provided `search_dirs` (in order)
/// 2. `ONECAT_BACKEND_LIB_DIR` environment variable
/// 3. `ONECAT_SM70_LIB_DIR` environment variable (when `arch == ArchBackend::Sm70`)
/// 4. Directory containing the running executable
pub fn resolve_backend_library(arch: ArchBackend, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    let backend_dir = std::env::var_os("ONECAT_BACKEND_LIB_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let sm70_dir = std::env::var_os("ONECAT_SM70_LIB_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    resolve_backend_library_with_env(
        arch,
        search_dirs,
        backend_dir.as_deref(),
        sm70_dir.as_deref(),
        exe_dir.as_deref(),
    )
}

/// Pure, env-free library resolver used by [`resolve_backend_library`] and unit tests.
pub fn resolve_backend_library_with_env(
    arch: ArchBackend,
    search_dirs: &[PathBuf],
    backend_dir_env: Option<&Path>,
    sm70_dir_env: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Option<PathBuf> {
    let lib_name = arch.backend_lib_name();
    let sm70_dir = sm70_dir_env.filter(|_| arch == ArchBackend::Sm70);
    for dir in search_dirs.iter().map(PathBuf::as_path) {
        let candidate = dir.join(lib_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for dir in [backend_dir_env, sm70_dir, exe_dir].into_iter().flatten() {
        let candidate = dir.join(lib_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let name = format!("onecat_backend_test_{tag}_{}_{nanos}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn compute_capability_mapping() {
        assert_eq!(
            ArchBackend::from_compute_capability(7, 0),
            Some(ArchBackend::Sm70)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 0),
            Some(ArchBackend::Sm80)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 6),
            Some(ArchBackend::Sm80)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 9),
            Some(ArchBackend::Sm89)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(9, 0),
            Some(ArchBackend::Sm90)
        );
        assert_eq!(ArchBackend::from_compute_capability(6, 1), None);
        assert_eq!(ArchBackend::from_compute_capability(7, 5), None);
    }

    #[test]
    fn backend_lib_names_and_ranges() {
        assert_eq!(ArchBackend::Sm70.arch_name(), "sm70");
        assert_eq!(ArchBackend::Sm70.backend_lib_name(), "lib1cat_sm70.so");
        assert_eq!(ArchBackend::Sm70.min_sm(), 70);
        assert_eq!(ArchBackend::Sm70.max_sm(), 70);

        assert_eq!(ArchBackend::Sm80.backend_lib_name(), "lib1cat_sm80.so");
        assert_eq!(ArchBackend::Sm89.backend_lib_name(), "lib1cat_sm89.so");
        assert_eq!(ArchBackend::Sm90.backend_lib_name(), "lib1cat_sm90.so");
    }

    #[test]
    fn backend_capabilities_flags_and_baselines() {
        let sm70 = BackendCapabilities::baseline_for_arch(ArchBackend::Sm70);
        assert!(sm70.has_wmma_fp16());
        assert!(sm70.has_nvlink_p2p_ll());
        assert!(sm70.has_fp8_emulated());
        assert!(sm70.has_lora_bgmv());
        assert!(sm70.has_moe_geglu());
        assert!(!sm70.has_bf16_native());
        assert!(!sm70.has_fp8_native_tc());
        assert!(!sm70.has_tma_wgmma());

        let sm90 = BackendCapabilities::baseline_for_arch(ArchBackend::Sm90);
        assert!(sm90.has_tma_wgmma());
        assert!(sm90.has_fp8_native_tc());
        assert!(sm90.has_bf16_native());
        assert!(!sm90.has_fp8_emulated());

        let info = BackendInfo {
            abi_version: onecat_ops::ONECAT_ABI_VERSION,
            min_sm: 70,
            max_sm: 70,
            caps_mask: sm70.bits(),
            arch_name: "sm70".to_string(),
            backend_lib: "lib1cat_sm70.so".to_string(),
        };
        assert_eq!(BackendCapabilities::from_backend_info(&info), sm70);
    }

    #[test]
    fn resolve_backend_library_search_priority() {
        let dir_search = make_temp_dir("search");
        let dir_backend = make_temp_dir("backend");
        let dir_sm70 = make_temp_dir("sm70");
        let dir_exe = make_temp_dir("exe");
        let search = std::slice::from_ref(&dir_search);

        let lib_exe = dir_exe.join("lib1cat_sm70.so");
        fs::write(&lib_exe, b"exe").expect("write exe lib");

        // Fallback to exe sibling dir when earlier dirs have no library.
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_exe));

        // ONECAT_SM70_LIB_DIR beats exe dir for Sm70, but is ignored for Sm90.
        let lib_sm70 = dir_sm70.join("lib1cat_sm70.so");
        fs::write(&lib_sm70, b"sm70").expect("write sm70 lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_sm70));
        let got_sm90 = resolve_backend_library_with_env(
            ArchBackend::Sm90,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got_sm90, None);

        // ONECAT_BACKEND_LIB_DIR beats ONECAT_SM70_LIB_DIR.
        let lib_backend = dir_backend.join("lib1cat_sm70.so");
        fs::write(&lib_backend, b"backend").expect("write backend lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_backend));

        // Explicit search_dirs beats everything.
        let lib_search = dir_search.join("lib1cat_sm70.so");
        fs::write(&lib_search, b"search").expect("write search lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_search));

        let _ = fs::remove_dir_all(&dir_search);
        let _ = fs::remove_dir_all(&dir_backend);
        let _ = fs::remove_dir_all(&dir_sm70);
        let _ = fs::remove_dir_all(&dir_exe);
    }
}
