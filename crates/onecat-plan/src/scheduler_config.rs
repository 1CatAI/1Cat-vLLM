// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Strongly-Typed SGLang-Aligned Scheduler & Prefix-Cache Policy Configuration.
//
// Keeps `EngineConfig` within its strict <= 25-field structural ceiling while exposing first-class
// typed scheduling, eviction, hybrid-checkpoint, admission-watermark, and state-VRAM ratio knobs.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Waiting-queue request ordering strategy (SGLang `--schedule-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulePolicyKind {
    /// Longest Prefix Match (L1 > L2 warm > cold, shorter-uncached tie-breaker, anti-starvation).
    #[default]
    Lpm,
    /// Strict First-Come First-Served queue ordering (skips RadixTree LPM reordering).
    Fcfs,
    /// Per-request integer `priority` ordering (lower value = higher precedence, arrival-order
    /// tie-break); ignored by `lpm` / `fcfs`.
    Priority,
}

impl SchedulePolicyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lpm => "lpm",
            Self::Fcfs => "fcfs",
            Self::Priority => "priority",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lpm" | "longest_prefix_match" => Ok(Self::Lpm),
            "fcfs" | "fifo" => Ok(Self::Fcfs),
            "priority" => Ok(Self::Priority),
            other => {
                bail!("invalid --schedule-policy '{other}' (expected 'lpm', 'fcfs', or 'priority')")
            }
        }
    }
}

/// State-checkpoint eviction strategy in `UnifiedRadixCache` / `HybridPrefixCache`
/// (SGLang `--radix-eviction-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RadixEvictionPolicyKind {
    /// FlashStates GreedyDual-Size + Aging (`state_cost`): protects long endpoints and shared forks.
    #[default]
    StateCost,
    /// Pure Least-Recently-Used within each checkpoint tier.
    Lru,
}

impl RadixEvictionPolicyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StateCost => "state_cost",
            Self::Lru => "lru",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "state_cost" | "state-cost" | "flashstates" => Ok(Self::StateCost),
            "lru" => Ok(Self::Lru),
            other => {
                bail!("invalid --radix-eviction-policy '{other}' (expected 'state_cost' or 'lru')")
            }
        }
    }
}

/// Multi-turn recurrent/SWA checkpoint retention granularity
/// (SGLang `--hybrid-cache-checkpoints-level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridCheckpointLevelKind {
    /// Retain terminal endpoints only; aggressively demote linear-parent turns (`level 1`).
    Minimal,
    /// Retain shared forks + terminal endpoints + bounded periodic safety net (`level 2`, default).
    #[default]
    ForkEndpoint,
    /// Retain dense periodic checkpoints without automatic linear-parent demotion (`level 3`).
    Chunked,
}

impl HybridCheckpointLevelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::ForkEndpoint => "fork_endpoint",
            Self::Chunked => "chunked",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "minimal" | "1" | "level1" => Ok(Self::Minimal),
            "fork_endpoint" | "fork-endpoint" | "2" | "level2" => Ok(Self::ForkEndpoint),
            "chunked" | "3" | "level3" => Ok(Self::Chunked),
            other => bail!(
                "invalid --hybrid-checkpoints-level '{other}' (expected 'minimal', 'fork_endpoint', or 'chunked')"
            ),
        }
    }
}

/// Default share of post-headroom free VRAM allocated to hybrid/SWA prefix state snapshots (50%).
/// On DeepSeek-V4.1 PP4 V100-32GB, 50% scales cleanly to the 2,048-slot tier (~2.8–3.2 GiB/GPU)
/// while retaining ~12M–19M tokens of INT8+DCP KV cache.
pub const DEFAULT_PREFIX_STATE_VRAM_RATIO: f32 = 0.50;
pub const MIN_PREFIX_STATE_VRAM_RATIO: f32 = 0.05;
pub const MAX_PREFIX_STATE_VRAM_RATIO: f32 = 0.55;

/// Default SGLang admission conservativeness multiplier (`1.0`).
pub const DEFAULT_SCHEDULE_CONSERVATIVENESS: f32 = 1.0;
pub const MAX_SCHEDULE_CONSERVATIVENESS: f32 = 4.0;

/// Disaggregated Prefill-Decode cluster execution role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdRole {
    /// Standard colocated serving (runs both prefill and decode locally).
    #[default]
    Colocated,
    /// Dedicated Prefill cluster (computes prompts, produces first token + drafts, exports KV over IB).
    Prefill,
    /// Dedicated Decode cluster (imports delta KV over IB, runs pure uninterrupted Decode/SpecDecode).
    Decode,
}

impl PdRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Colocated => "colocated",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "colocated" | "both" | "default" | "none" => Ok(Self::Colocated),
            "prefill" | "p" => Ok(Self::Prefill),
            "decode" | "d" => Ok(Self::Decode),
            other => {
                bail!("invalid --pd-role '{other}' (expected 'colocated', 'prefill', or 'decode')")
            }
        }
    }

    #[inline]
    pub fn is_disaggregated(self) -> bool {
        !matches!(self, Self::Colocated)
    }
}

/// Strongly-typed SGLang-aligned scheduler & unified prefix-cache configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SchedulerPolicyConfig {
    #[serde(default)]
    pub schedule_policy: SchedulePolicyKind,
    #[serde(default)]
    pub radix_eviction_policy: RadixEvictionPolicyKind,
    #[serde(default)]
    pub hybrid_checkpoints_level: HybridCheckpointLevelKind,
    #[serde(default = "default_schedule_conservativeness")]
    pub schedule_conservativeness: f32,
    #[serde(default = "default_prefix_state_vram_ratio")]
    pub prefix_state_vram_ratio: f32,
    #[serde(default)]
    pub pd_role: PdRole,
}

fn default_schedule_conservativeness() -> f32 {
    DEFAULT_SCHEDULE_CONSERVATIVENESS
}

fn default_prefix_state_vram_ratio() -> f32 {
    DEFAULT_PREFIX_STATE_VRAM_RATIO
}

impl Default for SchedulerPolicyConfig {
    fn default() -> Self {
        Self {
            schedule_policy: SchedulePolicyKind::Lpm,
            radix_eviction_policy: RadixEvictionPolicyKind::StateCost,
            hybrid_checkpoints_level: HybridCheckpointLevelKind::ForkEndpoint,
            schedule_conservativeness: DEFAULT_SCHEDULE_CONSERVATIVENESS,
            prefix_state_vram_ratio: DEFAULT_PREFIX_STATE_VRAM_RATIO,
            pd_role: PdRole::Colocated,
        }
    }
}

impl SchedulerPolicyConfig {
    /// Validates numeric bounds before planning or engine startup.
    pub fn validate(&self) -> Result<()> {
        if !self.schedule_conservativeness.is_finite()
            || !(0.0..=MAX_SCHEDULE_CONSERVATIVENESS).contains(&self.schedule_conservativeness)
        {
            bail!(
                "--schedule-conservativeness must be in [0.0, {MAX_SCHEDULE_CONSERVATIVENESS}] (got {})",
                self.schedule_conservativeness
            );
        }
        if !self.prefix_state_vram_ratio.is_finite()
            || !(MIN_PREFIX_STATE_VRAM_RATIO..=MAX_PREFIX_STATE_VRAM_RATIO)
                .contains(&self.prefix_state_vram_ratio)
        {
            bail!(
                "--prefix-state-vram-ratio must be in [{MIN_PREFIX_STATE_VRAM_RATIO}, {MAX_PREFIX_STATE_VRAM_RATIO}] (got {})",
                self.prefix_state_vram_ratio
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_parsers_match_sglang_contracts() {
        let cfg = SchedulerPolicyConfig::default();
        assert_eq!(cfg.schedule_policy, SchedulePolicyKind::Lpm);
        assert_eq!(
            cfg.radix_eviction_policy,
            RadixEvictionPolicyKind::StateCost
        );
        assert_eq!(
            cfg.hybrid_checkpoints_level,
            HybridCheckpointLevelKind::ForkEndpoint
        );
        assert!((cfg.schedule_conservativeness - 1.0).abs() < 1e-6);
        assert!((cfg.prefix_state_vram_ratio - 0.50).abs() < 1e-6);
        assert!(cfg.validate().is_ok());

        assert_eq!(
            SchedulePolicyKind::parse_str("LPM").unwrap(),
            SchedulePolicyKind::Lpm
        );
        assert_eq!(
            SchedulePolicyKind::parse_str("fcfs").unwrap(),
            SchedulePolicyKind::Fcfs
        );
        assert_eq!(
            SchedulePolicyKind::parse_str("priority").unwrap(),
            SchedulePolicyKind::Priority
        );
        assert_eq!(SchedulePolicyKind::Priority.as_str(), "priority");
        assert!(SchedulePolicyKind::parse_str("random").is_err());

        assert_eq!(
            RadixEvictionPolicyKind::parse_str("state_cost").unwrap(),
            RadixEvictionPolicyKind::StateCost
        );
        assert_eq!(
            RadixEvictionPolicyKind::parse_str("lru").unwrap(),
            RadixEvictionPolicyKind::Lru
        );
        assert!(RadixEvictionPolicyKind::parse_str("lfu").is_err());

        assert_eq!(
            HybridCheckpointLevelKind::parse_str("minimal").unwrap(),
            HybridCheckpointLevelKind::Minimal
        );
        assert_eq!(
            HybridCheckpointLevelKind::parse_str("fork_endpoint").unwrap(),
            HybridCheckpointLevelKind::ForkEndpoint
        );
        assert_eq!(
            HybridCheckpointLevelKind::parse_str("chunked").unwrap(),
            HybridCheckpointLevelKind::Chunked
        );
        assert!(HybridCheckpointLevelKind::parse_str("invalid").is_err());

        assert_eq!(cfg.pd_role, PdRole::Colocated);
        assert!(!PdRole::Colocated.is_disaggregated());
        assert!(PdRole::Prefill.is_disaggregated());
        assert!(PdRole::Decode.is_disaggregated());
        assert_eq!(PdRole::parse_str("prefill").unwrap(), PdRole::Prefill);
        assert_eq!(PdRole::parse_str("decode").unwrap(), PdRole::Decode);
        assert_eq!(PdRole::parse_str("colocated").unwrap(), PdRole::Colocated);
        assert!(PdRole::parse_str("unknown").is_err());
    }

    #[test]
    fn validate_rejects_out_of_range_and_non_finite_knobs() {
        for bad in [-0.1, 4.1, f32::NAN, f32::INFINITY] {
            let cfg = SchedulerPolicyConfig {
                schedule_conservativeness: bad,
                ..SchedulerPolicyConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for conservativeness={bad}"
            );
        }
        for bad in [0.0, 0.04, 0.56, f32::NAN, f32::INFINITY] {
            let cfg = SchedulerPolicyConfig {
                prefix_state_vram_ratio: bad,
                ..SchedulerPolicyConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for vram_ratio={bad}"
            );
        }
        let edge = SchedulerPolicyConfig {
            schedule_conservativeness: 0.0,
            prefix_state_vram_ratio: 0.55,
            ..SchedulerPolicyConfig::default()
        };
        assert!(edge.validate().is_ok());
    }
}
