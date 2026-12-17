// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unified Interconnect Topology & Communication HAL Planner.
//
// Deterministically classifies multi-GPU interconnect fabrics into 5 ordered tiers:
//   1. `SingleGpu`      (TP=1 no-op)
//   2. `NvlinkFullMesh` (SXM2 NVLink full-mesh -> 1-RTT P2P-LL + DirectPush)
//   3. `PcieSwitchP2p`  (PCIe Switch P2P -> 1-RTT LL decode + Pairwise Butterfly >256 KiB)
//   4. `PcieHostMapped` (No P2P / cross-socket -> zero-copy pinned host-mapped PCIe LL)
//   5. `NcclOnly`       (Fallback -> single-process dlopen NCCL)
//
// Also resolves the Safe Mini-PD Prefill Lane communication mode: all three pure-SM70
// device-comm tiers (`NvlinkP2p`, `PcieP2p`, `HostMapped`) safely unlock Same-GPU Mini-PD
// Green Contexts, while external `Nccl` communicators are primary-context bound and cleanly
// keep Main on full-GPU execution.

use std::fmt;

use anyhow::{Result, bail};
use onecat_ops::{DeviceInfo, OnecatCommMode};
use serde::{Deserialize, Serialize};

/// Probed physical interconnect tier across the selected local TP device set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterconnectTier {
    #[default]
    SingleGpu,
    NvlinkFullMesh,
    PcieSwitchP2p,
    PcieHostMapped,
    NcclOnly,
}

impl InterconnectTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleGpu => "single_gpu",
            Self::NvlinkFullMesh => "nvlink_full_mesh",
            Self::PcieSwitchP2p => "pcie_switch_p2p",
            Self::PcieHostMapped => "pcie_host_mapped",
            Self::NcclOnly => "nccl_only",
        }
    }
}

impl fmt::Display for InterconnectTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// User-selectable or resolved intra-node TP communication backend mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommBackendMode {
    #[default]
    Auto,
    NvlinkP2p,
    PcieP2p,
    HostMapped,
    Nccl,
}

impl CommBackendMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NvlinkP2p => "nvlink",
            Self::PcieP2p => "pcie_p2p",
            Self::HostMapped => "host_mapped",
            Self::Nccl => "nccl",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "nvlink" | "nvlink-p2p" | "nvlink_p2p" => Ok(Self::NvlinkP2p),
            "pcie" | "pcie-p2p" | "pcie_p2p" | "pcie-switch" => Ok(Self::PcieP2p),
            "host" | "host-mapped" | "host_mapped" | "pcie-ll" | "shm" => Ok(Self::HostMapped),
            "nccl" => Ok(Self::Nccl),
            other => bail!(
                "unsupported --comm-backend '{other}' (expected auto, nvlink, pcie-p2p, host-mapped, nccl)"
            ),
        }
    }

    pub const fn to_ffi(self) -> OnecatCommMode {
        match self {
            Self::Auto => OnecatCommMode::ONECAT_COMM_MODE_AUTO,
            Self::NvlinkP2p => OnecatCommMode::ONECAT_COMM_MODE_NVLINK_P2P,
            Self::PcieP2p => OnecatCommMode::ONECAT_COMM_MODE_PCIE_P2P,
            Self::HostMapped => OnecatCommMode::ONECAT_COMM_MODE_HOST_MAPPED,
            Self::Nccl => OnecatCommMode::ONECAT_COMM_MODE_NCCL,
        }
    }
}

impl fmt::Display for CommBackendMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic interconnect probe & resolved Main/Lane communication backend profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterconnectProfile {
    pub tier: InterconnectTier,
    pub requested_mode: CommBackendMode,
    pub effective_mode: CommBackendMode,
    pub lane_mode: CommBackendMode,
    pub all_nvlink: bool,
    pub all_p2p: bool,
    pub all_peer_atomic: bool,
    pub all_host_mapped: bool,
}

impl Default for InterconnectProfile {
    fn default() -> Self {
        Self {
            tier: InterconnectTier::SingleGpu,
            requested_mode: CommBackendMode::Auto,
            effective_mode: CommBackendMode::Auto,
            lane_mode: CommBackendMode::Auto,
            all_nvlink: true,
            all_p2p: true,
            all_peer_atomic: true,
            all_host_mapped: true,
        }
    }
}

impl InterconnectProfile {
    /// Classifies the physical interconnect across `selected_hw` for `selected_ids`.
    pub fn detect_tier(
        selected_hw: &[&DeviceInfo],
        selected_ids: &[i32],
    ) -> (InterconnectTier, bool, bool, bool, bool) {
        if selected_ids.len() <= 1 {
            let hm = selected_hw.first().is_none_or(|g| g.can_map_host_memory);
            return (InterconnectTier::SingleGpu, true, true, true, hm);
        }
        if selected_hw.len() < selected_ids.len() {
            return (InterconnectTier::NcclOnly, false, false, false, false);
        }

        let mut all_nvlink = true;
        let mut all_p2p = true;
        let mut all_peer_atomic = true;
        let mut all_host_mapped = true;

        for info in selected_hw {
            if !info.can_map_host_memory {
                all_host_mapped = false;
            }
            for &peer_id in selected_ids {
                if peer_id == info.device_id {
                    continue;
                }
                let bit = 1u32.checked_shl(peer_id as u32).unwrap_or(0);
                let nvl = (info.nvlink_peers_mask & bit) != 0;
                let p2p = ((info.p2p_peers_mask | info.nvlink_peers_mask) & bit) != 0;
                let atomic = (info.peer_atomic_mask & bit) != 0;
                if !nvl {
                    all_nvlink = false;
                }
                if !p2p {
                    all_p2p = false;
                }
                if !atomic {
                    all_peer_atomic = false;
                }
            }
        }

        let tier = if all_nvlink {
            InterconnectTier::NvlinkFullMesh
        } else if all_p2p {
            InterconnectTier::PcieSwitchP2p
        } else if all_host_mapped {
            InterconnectTier::PcieHostMapped
        } else {
            InterconnectTier::NcclOnly
        };
        (tier, all_nvlink, all_p2p, all_peer_atomic, all_host_mapped)
    }

    /// Resolves Main and Mini-PD Lane communication backend modes from hardware + override.
    pub fn resolve(
        selected_hw: &[&DeviceInfo],
        selected_ids: &[i32],
        requested_mode: CommBackendMode,
    ) -> Result<Self> {
        let (tier, all_nvlink, all_p2p, all_peer_atomic, all_host_mapped) =
            Self::detect_tier(selected_hw, selected_ids);

        if selected_ids.len() <= 1 {
            return Ok(Self {
                tier,
                requested_mode,
                effective_mode: CommBackendMode::Auto,
                lane_mode: CommBackendMode::Auto,
                all_nvlink,
                all_p2p,
                all_peer_atomic,
                all_host_mapped,
            });
        }

        let effective_mode = match requested_mode {
            CommBackendMode::Auto => match tier {
                InterconnectTier::NvlinkFullMesh => CommBackendMode::NvlinkP2p,
                InterconnectTier::PcieSwitchP2p => CommBackendMode::PcieP2p,
                InterconnectTier::PcieHostMapped => CommBackendMode::HostMapped,
                InterconnectTier::NcclOnly | InterconnectTier::SingleGpu => CommBackendMode::Nccl,
            },
            CommBackendMode::NvlinkP2p => {
                if !all_nvlink {
                    bail!(
                        "requested --comm-backend nvlink, but full-mesh NVLink is unavailable across devices {:?} (detected tier: {})",
                        selected_ids,
                        tier
                    );
                }
                CommBackendMode::NvlinkP2p
            }
            CommBackendMode::PcieP2p => {
                if !all_p2p {
                    bail!(
                        "requested --comm-backend pcie-p2p, but full-mesh PCIe P2P is unavailable across devices {:?} (detected tier: {})",
                        selected_ids,
                        tier
                    );
                }
                CommBackendMode::PcieP2p
            }
            CommBackendMode::HostMapped => {
                if !all_host_mapped {
                    bail!(
                        "requested --comm-backend host-mapped, but zero-copy mapped host memory is unsupported on devices {:?}",
                        selected_ids
                    );
                }
                CommBackendMode::HostMapped
            }
            CommBackendMode::Nccl => CommBackendMode::Nccl,
        };

        // External `libnccl.so.2` communicators are bound to the primary CUDA context initialized
        // in `ncclCommInitRank` and cannot execute safely on `cuGreenCtxStreamCreate` Green Context
        // streams; all three pure-SM70 device-comm modes safely unlock Same-GPU Mini-PD.
        let lane_mode = effective_mode;

        Ok(Self {
            tier,
            requested_mode,
            effective_mode,
            lane_mode,
            all_nvlink,
            all_p2p,
            all_peer_atomic,
            all_host_mapped,
        })
    }

    /// Returns `true` when the resolved Main & Lane communicators support concurrent Same-GPU Mini-PD.
    #[inline]
    pub const fn lane_comm_supported(&self, tp_size: usize) -> bool {
        tp_size <= 1
            || matches!(
                self.effective_mode,
                CommBackendMode::NvlinkP2p | CommBackendMode::PcieP2p | CommBackendMode::HostMapped
            )
    }

    /// Returns `true` when the Lane communicator allocates its staging buffers in GPU VRAM.
    /// In `HostMapped` mode, staging lives in pinned host RAM (saving 96 MiB GPU VRAM/rank).
    #[inline]
    pub const fn lane_uses_gpu_staging(&self, tp_size: usize) -> bool {
        tp_size > 1
            && matches!(
                self.lane_mode,
                CommBackendMode::NvlinkP2p | CommBackendMode::PcieP2p
            )
    }

    /// Returns `true` when 1-RTT P2P-LL mailbox collectives are active (NVLink or PCIe Switch P2P).
    #[inline]
    pub const fn has_p2p_ll(&self) -> bool {
        matches!(
            self.effective_mode,
            CommBackendMode::NvlinkP2p | CommBackendMode::PcieP2p
        )
    }

    /// Returns `true` when pure-device SM70 collectives (no host sync) are active.
    #[inline]
    pub const fn has_device_comm(&self) -> bool {
        matches!(
            self.effective_mode,
            CommBackendMode::NvlinkP2p | CommBackendMode::PcieP2p | CommBackendMode::HostMapped
        )
    }

    /// Returns `true` when true NVLink full-mesh mode is active (not overridden to PCIe/Host/NCCL).
    #[inline]
    pub const fn is_nvlink_active(&self) -> bool {
        matches!(self.tier, InterconnectTier::SingleGpu)
            || matches!(self.effective_mode, CommBackendMode::NvlinkP2p)
    }

    #[inline]
    pub const fn main_comm_ffi(&self) -> OnecatCommMode {
        self.effective_mode.to_ffi()
    }

    #[inline]
    pub const fn lane_comm_ffi(&self) -> OnecatCommMode {
        self.lane_mode.to_ffi()
    }

    pub const fn kernel_comm_label(&self, tp_size: usize) -> &'static str {
        if tp_size <= 1 {
            return "single_gpu_noop";
        }
        match self.effective_mode {
            CommBackendMode::NvlinkP2p => "nvlink_p2p_fused_ar_rmsnorm",
            CommBackendMode::PcieP2p => "pcie_switch_pairwise_butterfly_ll",
            CommBackendMode::HostMapped => "pcie_host_mapped_ll_sm70",
            CommBackendMode::Nccl => "nccl_single_process_dlopen",
            CommBackendMode::Auto => "auto_device_comm",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_gpu(id: i32, nvl: u32, p2p: u32, atomic: u32, host_map: bool) -> DeviceInfo {
        DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * 1024 * 1024 * 1024,
            free_vram_bytes: 31 * 1024 * 1024 * 1024,
            nvlink_peers_mask: nvl,
            p2p_peers_mask: p2p,
            peer_atomic_mask: atomic,
            can_map_host_memory: host_map,
            ecc_uncorrected: 0,
            name: "Tesla V100".to_string(),
        }
    }

    #[test]
    fn resolves_all_four_interconnect_tiers_and_lane_modes() {
        let ids = [0, 1, 2, 3];
        let all = 0b1111u32;

        // Tier 1: NVLink Full Mesh
        let nvl_gpus: Vec<_> = ids
            .iter()
            .map(|&i| mk_gpu(i, all & !(1 << i), all & !(1 << i), all & !(1 << i), true))
            .collect();
        let nvl_refs: Vec<_> = nvl_gpus.iter().collect();
        let p = InterconnectProfile::resolve(&nvl_refs, &ids, CommBackendMode::Auto).unwrap();
        assert_eq!(p.tier, InterconnectTier::NvlinkFullMesh);
        assert_eq!(p.effective_mode, CommBackendMode::NvlinkP2p);
        assert_eq!(p.lane_mode, CommBackendMode::NvlinkP2p);
        assert!(p.lane_comm_supported(4));
        assert!(p.lane_uses_gpu_staging(4));
        assert!(p.has_p2p_ll());

        // Tier 2: PCIe Switch P2P (no NVLink, no native peer atomics, full P2P)
        let pcie_gpus: Vec<_> = ids
            .iter()
            .map(|&i| mk_gpu(i, 0, all & !(1 << i), 0, true))
            .collect();
        let pcie_refs: Vec<_> = pcie_gpus.iter().collect();
        let p = InterconnectProfile::resolve(&pcie_refs, &ids, CommBackendMode::Auto).unwrap();
        assert_eq!(p.tier, InterconnectTier::PcieSwitchP2p);
        assert_eq!(p.effective_mode, CommBackendMode::PcieP2p);
        assert_eq!(p.lane_mode, CommBackendMode::PcieP2p);
        assert!(p.lane_comm_supported(4));
        assert!(p.lane_uses_gpu_staging(4));
        assert!(p.has_p2p_ll());
        assert!(!p.is_nvlink_active());
        assert!(
            InterconnectProfile::resolve(&pcie_refs, &ids, CommBackendMode::NvlinkP2p).is_err()
        );

        // Tier 3: PCIe Host-Mapped (no P2P, can_map_host_memory = true)
        let hm_gpus: Vec<_> = ids.iter().map(|&i| mk_gpu(i, 0, 0, 0, true)).collect();
        let hm_refs: Vec<_> = hm_gpus.iter().collect();
        let p = InterconnectProfile::resolve(&hm_refs, &ids, CommBackendMode::Auto).unwrap();
        assert_eq!(p.tier, InterconnectTier::PcieHostMapped);
        assert_eq!(p.effective_mode, CommBackendMode::HostMapped);
        assert_eq!(p.lane_mode, CommBackendMode::HostMapped);
        assert!(p.lane_comm_supported(4));
        assert!(!p.lane_uses_gpu_staging(4));
        assert!(!p.has_p2p_ll());
        assert!(p.has_device_comm());
        assert!(InterconnectProfile::resolve(&hm_refs, &ids, CommBackendMode::PcieP2p).is_err());

        // Explicit NCCL override disables Green Context Mini-PD cleanly (primary-context bound)
        let p_nccl = InterconnectProfile::resolve(&nvl_refs, &ids, CommBackendMode::Nccl).unwrap();
        assert_eq!(p_nccl.effective_mode, CommBackendMode::Nccl);
        assert_eq!(p_nccl.lane_mode, CommBackendMode::Nccl);
        assert!(!p_nccl.lane_comm_supported(4));
        assert!(!p_nccl.lane_uses_gpu_staging(4));

        // Tier 4: NCCL-only (no P2P, no host map) -> Mini-PD disabled cleanly
        let nccl_gpus: Vec<_> = ids.iter().map(|&i| mk_gpu(i, 0, 0, 0, false)).collect();
        let nccl_refs: Vec<_> = nccl_gpus.iter().collect();
        let p = InterconnectProfile::resolve(&nccl_refs, &ids, CommBackendMode::Auto).unwrap();
        assert_eq!(p.tier, InterconnectTier::NcclOnly);
        assert_eq!(p.effective_mode, CommBackendMode::Nccl);
        assert_eq!(p.lane_mode, CommBackendMode::Nccl);
        assert!(!p.lane_comm_supported(4));
    }

    #[test]
    fn parses_comm_backend_cli_aliases() {
        assert_eq!(
            CommBackendMode::parse_str("auto").unwrap(),
            CommBackendMode::Auto
        );
        assert_eq!(
            CommBackendMode::parse_str("nvlink").unwrap(),
            CommBackendMode::NvlinkP2p
        );
        assert_eq!(
            CommBackendMode::parse_str("pcie-p2p").unwrap(),
            CommBackendMode::PcieP2p
        );
        assert_eq!(
            CommBackendMode::parse_str("host-mapped").unwrap(),
            CommBackendMode::HostMapped
        );
        assert_eq!(
            CommBackendMode::parse_str("nccl").unwrap(),
            CommBackendMode::Nccl
        );
        assert!(CommBackendMode::parse_str("infiniband").is_err());
    }
}
