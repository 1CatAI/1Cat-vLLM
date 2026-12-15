// SPDX-License-Identifier: Apache-2.0
//! Planning estimates, resident rank budgets and final usable pages are separate quantities.

use std::fmt;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{EngineConfig, SM70ExecutionPlan};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramBudget {
    pub total_vram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub estimated_weights_bytes: u64,
    pub activation_workspace_bytes: u64,
    pub gdn_state_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_block_bytes: u64,
    pub num_kv_blocks: usize,
    pub kv_capacity_tokens: usize,
}

impl VramBudget {
    /// After loading the arena, count its bytes exactly once. Keep the pre-load limit even
    /// if other processes released memory, and never spend bytes a concurrent user took.
    pub fn for_loaded_rank(&self, arena: u64, free_after_load: u64, block_size: usize) -> Self {
        let usable = self
            .usable_vram_bytes
            .min(free_after_load.saturating_add(arena));
        let weights = arena.max(self.estimated_weights_bytes);
        let available = usable
            .saturating_sub(weights)
            .saturating_sub(self.activation_workspace_bytes)
            .saturating_sub(self.gdn_state_bytes);
        let bytes = available.min(self.kv_cache_bytes);
        let blocks = bytes.checked_div(self.kv_block_bytes).unwrap_or(0) as usize;
        Self {
            usable_vram_bytes: usable,
            estimated_weights_bytes: weights,
            kv_cache_bytes: blocks as u64 * self.kv_block_bytes,
            num_kv_blocks: blocks,
            kv_capacity_tokens: blocks.saturating_sub(1).saturating_mul(block_size),
            ..self.clone()
        }
    }

    /// Scratch or a sidecar must never turn an exhausted budget into a minimum-sized allocation.
    pub fn require_blocks(blocks: usize, minimum: usize) -> Result<usize> {
        if blocks < minimum {
            bail!(
                "insufficient VRAM after rank weights, state and workspace: {blocks} KV blocks available, need at least {minimum} including graph padding. Reduce concurrency, prefill chunk or draft width"
            );
        }
        Ok(blocks)
    }
}

impl SM70ExecutionPlan {
    /// Called only after every participating rank has reported its usable (non-padding) pages.
    pub fn reconcile_context(&mut self, config: &EngineConfig, usable_blocks: usize) -> Result<()> {
        let capacity = usable_blocks.saturating_mul(self.block_size);
        if capacity == 0 || (config.strict_plan && config.max_context > capacity) {
            bail!(
                "requested max_context={} exceeds usable GPU KV capacity of {capacity} tokens ({usable_blocks} blocks x {} tokens on the limiting rank). Lower --max-context, use auto or reduce concurrency",
                config.max_context,
                self.block_size
            );
        }
        if self.max_context > capacity {
            warn!(
                planned = self.max_context,
                capacity, usable_blocks, "limiting context to actual GPU KV capacity"
            );
            self.max_context = capacity;
        }
        Ok(())
    }

    /// Crisp 11-line deterministic execution plan manifest + audited Acceleration Matrix.
    pub fn manifest_string(&self) -> String {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let buckets_str = if self.graph_buckets.is_empty() {
            "disabled".to_string()
        } else {
            self.graph_buckets
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let spec_str = if self.accel.spec.active && self.accel.spec_draft_steps > 0 {
            let k = self.mtp_steps.max(self.accel.spec_draft_steps);
            let method = self
                .accel
                .spec
                .policy
                .method()
                .unwrap_or(self.accel.spec.policy.as_str());
            let mode = if self.spec_dynamic && k > 1 {
                "dynamic"
            } else {
                "fixed"
            };
            format!("{method} (k={k}, {mode})")
        } else {
            "off".to_string()
        };
        let dcp_str = if self.dcp_size > 1 {
            format!(" DCP={}", self.dcp_size)
        } else {
            String::new()
        };
        let (v, k) = (&self.vram, &self.kernels);
        let (kv_gib, tot_gib, use_gib, w_gib, sc_gib, gdn_gib) = (
            v.kv_cache_bytes as f64 / gib,
            v.total_vram_bytes as f64 / gib,
            v.usable_vram_bytes as f64 / gib,
            v.estimated_weights_bytes as f64 / gib,
            v.activation_workspace_bytes as f64 / gib,
            v.gdn_state_bytes as f64 / gib,
        );
        let ver = env!("CARGO_PKG_VERSION");
        format!(
            "=== 1Cat-vLLM {ver} SM70 Execution Plan ===\n\
             [1] Model      : {} ({}, quant={})\n\
             [2] Hardware   : {}x {} ({}, min_sm_clk={} MHz, nvlink_mesh={})\n\
             [3] Parallel   : TP={} PP={}{dcp_str} devices={:?}\n\
             [4] GEMM       : {}\n\
             [5] Attention  : {} | SSM: {}\n\
             [6] MoE        : {} | Comm: {}\n\
             [7] KV Codec   : {} (block={}, pre-load est {} blocks = {} tokens, {kv_gib:.2} GiB)\n\
             [8] VRAM/Rank  : total={tot_gib:.2} GiB usable={use_gib:.2} GiB weights~={w_gib:.2} GiB scratch={sc_gib:.2} GiB gdn={gdn_gib:.2} GiB\n\
             [9] Runtime    : max_ctx={} max_conc={} prefill_chunk={} prefix_cache={}\n\
             [10] Graphs    : buckets=[{buckets_str}] | Spec: {spec_str} | Sampler: {}\n\
             [11] Mini-PD   : {}\n\
             {}",
            self.architecture,
            self.model_family.as_str(),
            self.quant_scheme.as_str(),
            self.devices.len(),
            self.gpu_name,
            self.sm_version,
            self.min_observed_sm_clock_mhz,
            self.nvlink_full_mesh,
            self.tp_size,
            self.pp_size,
            self.devices,
            k.gemm,
            k.attention,
            k.ssm,
            k.moe,
            k.comm,
            k.kv_codec,
            self.block_size,
            v.num_kv_blocks,
            v.kv_capacity_tokens,
            self.max_context,
            self.max_concurrency,
            self.prefill_chunk,
            self.enable_prefix_cache,
            k.sampler,
            self.prefill_lane.summary_line(),
            self.accel.format_matrix(),
        )
    }

    /// Formats the execution plan summary including the full SM70 Acceleration Matrix.
    pub fn format_summary(&self) -> String {
        self.manifest_string()
    }

    pub fn format_10_line_summary(&self) -> String {
        self.manifest_string()
    }

    pub fn print_manifest(&self) {
        println!("{}", self.manifest_string());
    }
}

impl fmt::Display for SM70ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.manifest_string())
    }
}
