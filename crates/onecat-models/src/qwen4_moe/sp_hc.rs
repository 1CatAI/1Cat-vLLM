// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Rank-invariant TP=4 SP-HC eligibility helpers.

/// Minimum row count owned by any rank in TP=4 SP-HC sharding (owned by rank 3).
/// Used for collective eligibility checks so all 4 ranks always enter or skip SP-HC together.
#[inline]
pub(super) fn tp4_sp_hc_min_rows(num_tokens: usize) -> usize {
    let sp_lt = num_tokens.div_ceil(4);
    num_tokens.saturating_sub(3 * sp_lt)
}

/// Rank-invariant TP=4 SP-HC geometry and scratch-buffer bounds check (shared by Qwen4-35B
/// `H=2048, LORA=256`, Flash-Next 48L `H=2560, LORA=320`, and standalone HC-MTP models).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tp4_sp_hc_dims_eligible(
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    max_step_tokens: usize,
    (d_hidden_bytes, d_hyper_bytes, d_hc_gate_logits_bytes): (usize, usize, usize),
) -> bool {
    if hidden_size <= 0
        || (hidden_size % 8) != 0
        || hc_count != 4
        || hc_lowrank <= 0
        || hc_count.checked_mul(hidden_size) != Some(hyper_dim)
        || num_tokens < 128
    {
        return false;
    }
    let nt = num_tokens as usize;
    let sp_lt = nt.div_ceil(4);
    let h_bytes = (hidden_size as usize) * 2;
    let hyper_bytes = (hyper_dim as usize) * 2;
    4 * sp_lt <= max_step_tokens
        && sp_lt * h_bytes <= 16 * 1024 * 1024
        && 4 * sp_lt * h_bytes <= d_hidden_bytes
        && sp_lt * hyper_bytes <= d_hc_gate_logits_bytes
        && (!mtp_needs_hyper || 4 * sp_lt * hyper_bytes <= d_hyper_bytes)
        && tp4_sp_hc_min_rows(nt) >= 32
}

#[cfg(test)]
#[path = "sp_hc_tests.rs"]
mod tests;
