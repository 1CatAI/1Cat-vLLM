// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Strongly-typed EngineConfig (strictly <= 25 fields, zero env-var zoo).

use std::path::PathBuf;

use onecat_ops::OnecatKvCodec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCodecKind {
    Fp16,
    Int8PerTokenHead,
    Fp8E4m3,
    Nvfp4Planar,
    Tq4Nc,
}

impl KvCodecKind {
    pub fn to_ffi(self) -> OnecatKvCodec {
        match self {
            Self::Fp16 => OnecatKvCodec::ONECAT_KV_FP16,
            Self::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
            Self::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
            Self::Nvfp4Planar => OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR,
            Self::Tq4Nc => OnecatKvCodec::ONECAT_KV_TQ4_NC,
        }
    }

    pub fn bytes_per_elem_x2(self) -> usize {
        // Numerator over 2 (so FP16 = 4/2 = 2B, INT8/FP8 = 2/2 = 1B, NVFP4/TQ4 = 1/2 = 0.5B).
        match self {
            Self::Fp16 => 4,
            Self::Int8PerTokenHead | Self::Fp8E4m3 => 2,
            Self::Nvfp4Planar | Self::Tq4Nc => 1,
        }
    }

    pub fn has_scales(self) -> bool {
        matches!(
            self,
            Self::Int8PerTokenHead | Self::Fp8E4m3 | Self::Nvfp4Planar | Self::Tq4Nc
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerTokenHead => "int8_per_token_head",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Nvfp4Planar => "nvfp4_planar",
            Self::Tq4Nc => "tq4_nc",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "int8_per_token_head" | "i8" => Ok(Self::Int8PerTokenHead),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "nvfp4" | "nvfp4_planar" | "fp4" => Ok(Self::Nvfp4Planar),
            "tq4" | "tq4_nc" | "turboquant_4bit_nc" => Ok(Self::Tq4Nc),
            other => {
                anyhow::bail!(
                    "unsupported kv_codec '{other}' (expected fp16, int8, fp8, nvfp4, tq4_nc)"
                )
            }
        }
    }
}

fn default_true() -> bool {
    true
}

/// Opt-in host page-cache residency policy for the RAM-mapped Qwen4 PLE table (#1932).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleResidencyPolicy {
    /// Pin the single shared file-backed PLE mmap in RAM via `mlock(2)` on rank 0.
    #[serde(default)]
    pub pin: bool,
    /// Periodically probe `mincore(2)` residency and trigger yielding background re-warm
    /// whenever resident percentage drops below this threshold (`1..=99`).
    #[serde(default)]
    pub rewarm_threshold_pct: Option<u8>,
}

impl PleResidencyPolicy {
    pub fn validate(&self) -> anyhow::Result<()> {
        if let Some(pct) = self.rewarm_threshold_pct
            && !(1..=99).contains(&pct)
        {
            anyhow::bail!("--ple-rewarm threshold must be in 1..=99 (got {pct})");
        }
        Ok(())
    }
}

/// Strongly-typed 1Cat 2.0 Engine Configuration (25 fields; strictly <= 25).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub pack_dir: PathBuf,
    pub served_name: Option<String>,
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub pp_master: Option<String>,
    pub devices: Vec<i32>,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub gpu_memory_util: f32,
    pub strict_plan: bool,
    pub enable_cudagraph: bool,
    pub enable_prefix_cache: bool,
    pub min_sm_clock_mhz: i32,
    pub host: String,
    pub port: u16,
    pub loader_threads: usize,
    pub repack_qpn2_on_load: bool,
    /// Speculative draft steps (0 disables; 1..=7 supports MTP4, DSpark5, DFlash2-7).
    pub mtp_steps: usize,
    /// L2 pinned CPU RAM HiCache capacity in GiB (`0.0` disables L2 offload).
    #[serde(default)]
    pub hicache_cpu_gb: f32,
    /// Adaptive Speculative Decoding (dynamically adjusts active draft width `k` in `2..=mtp_steps`;
    /// `false` forces fixed `mtp_steps` for historical regression benchmarks).
    #[serde(default = "default_true")]
    pub spec_dynamic: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            pack_dir: PathBuf::new(),
            served_name: None,
            tp_size: 4,
            pp_size: 1,
            pp_stage: 0,
            pp_master: None,
            devices: Vec::new(),
            max_context: 32768,
            max_concurrency: 64,
            prefill_chunk: 4096,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            gpu_memory_util: 0.90,
            strict_plan: true,
            enable_cudagraph: true,
            enable_prefix_cache: true,
            min_sm_clock_mhz: 1200,
            host: "0.0.0.0".to_string(),
            port: 18000,
            loader_threads: 2,
            repack_qpn2_on_load: true,
            mtp_steps: 4,
            hicache_cpu_gb: 0.0,
            spec_dynamic: true,
        }
    }
}

impl EngineConfig {
    pub fn world_size(&self) -> usize {
        self.tp_size * self.pp_size
    }

    pub fn resolved_devices(&self) -> Vec<i32> {
        if self.devices.is_empty() {
            // Each pipeline stage node owns `tp_size` local GPUs (multi-node PPxTP).
            (0..self.tp_size as i32).collect()
        } else {
            self.devices.clone()
        }
    }

    pub fn effective_served_name(&self) -> String {
        if let Some(ref name) = self.served_name {
            return name.clone();
        }
        self.model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("1cat-model")
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_codec_parsing_and_geometry_invariants() {
        assert_eq!(KvCodecKind::parse_str("fp16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(KvCodecKind::parse_str("F16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(
            KvCodecKind::parse_str("int8").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            KvCodecKind::parse_str("int8_per_token_head").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(KvCodecKind::parse_str("fp8").unwrap(), KvCodecKind::Fp8E4m3);
        assert_eq!(
            KvCodecKind::parse_str("nvfp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert_eq!(
            KvCodecKind::parse_str("fp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert!(KvCodecKind::parse_str("int2").is_err());

        assert_eq!(KvCodecKind::Fp16.bytes_per_elem_x2(), 4);
        assert!(!KvCodecKind::Fp16.has_scales());
        assert_eq!(KvCodecKind::Int8PerTokenHead.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Int8PerTokenHead.has_scales());
        assert_eq!(KvCodecKind::Fp8E4m3.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Fp8E4m3.has_scales());
        assert_eq!(KvCodecKind::Nvfp4Planar.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Nvfp4Planar.has_scales());
        assert_eq!(
            KvCodecKind::parse_str("tq4_nc").unwrap(),
            KvCodecKind::Tq4Nc
        );
        assert_eq!(KvCodecKind::parse_str("tq4").unwrap(), KvCodecKind::Tq4Nc);
        assert_eq!(KvCodecKind::Tq4Nc.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Tq4Nc.has_scales());
        assert_eq!(KvCodecKind::Tq4Nc.to_ffi(), OnecatKvCodec::ONECAT_KV_TQ4_NC);

        assert_eq!(KvCodecKind::Fp16.to_ffi(), OnecatKvCodec::ONECAT_KV_FP16);
        assert_eq!(
            KvCodecKind::Int8PerTokenHead.to_ffi(),
            OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
        );
        assert_eq!(
            KvCodecKind::Fp8E4m3.to_ffi(),
            OnecatKvCodec::ONECAT_KV_FP8_E4M3
        );
        assert_eq!(
            KvCodecKind::Nvfp4Planar.to_ffi(),
            OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR
        );
    }

    #[test]
    fn engine_config_defaults_and_topology_helpers() {
        let mut cfg = EngineConfig::default();
        assert_eq!(cfg.tp_size, 4);
        assert_eq!(cfg.pp_size, 1);
        assert_eq!(cfg.prefill_chunk, 4096);
        assert!(cfg.enable_prefix_cache);
        assert_eq!(cfg.hicache_cpu_gb, 0.0);
        assert!(cfg.spec_dynamic);
        assert_eq!(cfg.world_size(), 4);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);
        assert_eq!(cfg.effective_served_name(), "1cat-model");

        cfg.pp_size = 4;
        assert_eq!(cfg.world_size(), 16);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);

        cfg.devices = vec![2, 3];
        assert_eq!(cfg.resolved_devices(), vec![2, 3]);

        cfg.model_path = PathBuf::from("/mnt/models/Qwen4-35B-A3B-FP8");
        assert_eq!(cfg.effective_served_name(), "Qwen4-35B-A3B-FP8");
        cfg.served_name = Some("custom-qwen4".to_string());
        assert_eq!(cfg.effective_served_name(), "custom-qwen4");
    }
}
