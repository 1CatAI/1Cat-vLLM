// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 loop-controller blend mode selection (Sub-step 1B, ref only).
//
// Two execution modes, selected once at model construction with zero configuration:
//   - `legacy`: per-stream pair_norm/gemm/blend_norm reference path (fail-safe default).
//   - `ref`: batched multi-stream reference pair_norm/blend_norm wrapped around
//     the existing per-stream `gemm_fp16` down / gain-forget GEMMs.
//
// `ref` reuses only pre-existing C ABI entry points
// (`onecat_loop_controller_pair_norm`, `onecat_gemm_fp16`,
// `onecat_loop_controller_blend_norm`), so the patch is ABI-neutral. It is
// bitwise-identical to `legacy` and faster in the original measured
// configurations (pre-rebase; see PR #1898), so under `Auto` it is enabled
// per replica from the least free-VRAM headroom across the plan's TP devices
// plus a safety margin. Selection is fail-closed at every step: a failed
// headroom query, unsupported geometry, or an OOM during the reference group
// allocation all resolve to `legacy` (the last one frees the partial group
// first); unrelated CUDA/device failures propagate. `Legacy` / `Reference`
// plan selections are deterministic injection points for release-gate and
// test replays — not runtime env-var knobs. The barrier-free tiled Option Y/X
// experiments live on the research branch only.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, OnecatError, OnecatStatus, Session};
use onecat_plan::LoopBlendSelection;
use tracing::warn;

/// Loop-controller blend execution mode (Sub-step 1B, ref only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoopBlendMode {
    Legacy,
    Reference,
}

/// Why the effective blend mode differs from what was requested/auto-selected.
/// Reported per rank at model construction (diagnostics taxonomy for the
/// PR #1898 review response).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoopBlendFallbackReason {
    /// Loop geometry unsupported (hidden size / gate rank): fail-closed to
    /// `Legacy` before any headroom query or allocation.
    UnsupportedGeometry,
    /// The free-VRAM query failed on at least one TP device: fail-closed to
    /// `Legacy` (an unknown headroom can never enable the batched path).
    HeadroomQueryFailed,
    /// Insufficient headroom: the least-TP free VRAM does not cover the
    /// reference scratch delta plus the safety margin.
    InsufficientHeadroom,
    /// A `Reference` group allocation failed with an OOM-class error: the
    /// partial group was freed and the whole group retried with `Legacy`.
    AllocationOutOfMemory,
}

/// Replica-wide blend-mode decision for `Inkling2Rank::new`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LoopBlendDecision {
    pub(super) mode: LoopBlendMode,
    pub(super) fallback: Option<LoopBlendFallbackReason>,
    /// Free VRAM at the decision point (minimum across the plan's TP devices),
    /// `None` when no query was needed or the query failed. Reported as a
    /// decision-time value, not post-startup headroom.
    pub(super) min_free_vram_bytes: Option<u64>,
}

/// Scratch-buffer byte plan for the selected loop-blend mode. Legacy keeps the
/// original `2*H` pair / `4*H` gf single-stream layout; the reference path sizes
/// the same layouts for three streams (Inkling-2 loop blend uses 3 attention
/// streams + 1 MLP stream, so three streams is the maximum issued). Each mode
/// addresses only its own layout; a fallback never reads the other mode's buffers.
pub(super) struct LoopBlendBufferPlan {
    pub(super) pair_bytes: usize,
    pub(super) mid_streams: usize,
    pub(super) gf_bytes: usize,
}

pub(super) fn loop_blend_buffer_plan(
    has_loop: bool,
    mode: LoopBlendMode,
    hidden_buf_bytes: usize,
) -> LoopBlendBufferPlan {
    match (has_loop, mode) {
        (false, _) => LoopBlendBufferPlan {
            pair_bytes: 0,
            mid_streams: 0,
            gf_bytes: 0,
        },
        (true, LoopBlendMode::Legacy) => LoopBlendBufferPlan {
            pair_bytes: 2 * hidden_buf_bytes,
            mid_streams: 1,
            gf_bytes: 4 * hidden_buf_bytes,
        },
        (true, LoopBlendMode::Reference) => LoopBlendBufferPlan {
            pair_bytes: 6 * hidden_buf_bytes,
            mid_streams: 3,
            gf_bytes: 12 * hidden_buf_bytes,
        },
    }
}

/// Minimum free-VRAM headroom (bytes) that must remain *above* the batched
/// reference blend's extra scratch before `ref` is auto-enabled. The margin
/// covers CUDA Graph capture slack and allocator fragmentation on tight
/// devices; `ref` never shrinks KV capacity (its scratch is served outside
/// the KV arena), so the margin only guards the scratch allocation itself.
const REFERENCE_HEADROOM_MARGIN_BYTES: u64 = 256 * 1024 * 1024;

/// Extra device-memory bytes the `Reference` blend plan needs over `Legacy`:
/// pair buffer `6*hb` vs `2*hb`, gain/forget `12*hb` vs `4*hb`, and the
/// mid scratch `3` streams vs `1` (`max_step_tokens * gate_rank * 2` bytes
/// per stream).
pub(super) fn reference_scratch_delta_bytes(
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
) -> usize {
    hidden_buf_bytes
        .saturating_mul(12)
        .saturating_add(max_step_tokens.saturating_mul(gate_rank).saturating_mul(4))
}

/// Headroom gate: `ref` is auto-enabled only when the queried free VRAM
/// covers the extra scratch plus the safety margin. `None` (device query
/// failed) fails closed to `legacy`, mirroring the fail-safe mode philosophy:
/// an unknown state can never enable the batched path.
fn headroom_supports_reference(free_vram_bytes: Option<u64>, delta_bytes: usize) -> bool {
    match free_vram_bytes {
        Some(free) => free.saturating_sub(delta_bytes as u64) >= REFERENCE_HEADROOM_MARGIN_BYTES,
        None => false,
    }
}

/// Pure headroom decision (no FFI): maps the least-TP free VRAM at the
/// decision point to a mode plus a diagnostics reason.
fn decide_from_headroom(
    min_free_vram_bytes: Option<u64>,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
) -> (LoopBlendMode, Option<LoopBlendFallbackReason>) {
    match min_free_vram_bytes {
        None => (
            LoopBlendMode::Legacy,
            Some(LoopBlendFallbackReason::HeadroomQueryFailed),
        ),
        Some(free) => {
            let delta = reference_scratch_delta_bytes(hidden_buf_bytes, max_step_tokens, gate_rank);
            if headroom_supports_reference(Some(free), delta) {
                (LoopBlendMode::Reference, None)
            } else {
                (
                    LoopBlendMode::Legacy,
                    Some(LoopBlendFallbackReason::InsufficientHeadroom),
                )
            }
        }
    }
}

/// Query the free VRAM of every TP device and keep the minimum, so one mode
/// serves the whole replica (all ranks read the same plan and agree). Any
/// single-device query failure yields `None` — fail closed, never partially
/// informed.
pub(super) fn query_min_free_vram(devices: &[i32]) -> Option<u64> {
    let mut min: Option<u64> = None;
    for &device_id in devices {
        let info = onecat_ops::device_query(device_id).ok()?;
        min = Some(min.map_or(info.free_vram_bytes, |m: u64| m.min(info.free_vram_bytes)));
    }
    min
}

/// Replica-wide blend-mode resolution performed before scratch allocation:
///
/// 1. No loop config → `Legacy` (the blend path is unused; no query runs).
/// 2. Unsupported geometry → fail-closed `Legacy`, even for an injected
///    `Reference` (the headroom query is skipped entirely — it cannot change
///    the outcome).
/// 3. Injected `Legacy` / `Reference` plan selections are honored as-is
///    (release-gate / test replay hook; deterministic planner input, not an
///    env-var knob).
/// 4. `Auto` (production default) → query the least free VRAM across the
///    plan's TP devices and decide with the margin gate.
pub(super) fn resolve_replica_loop_blend_mode(
    selection: LoopBlendSelection,
    devices: &[i32],
    has_loop: bool,
    hidden_size: i32,
    gate_rank: usize,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
) -> LoopBlendDecision {
    if !has_loop {
        return LoopBlendDecision {
            mode: LoopBlendMode::Legacy,
            fallback: None,
            min_free_vram_bytes: None,
        };
    }
    if !reference_loop_geometry_supported(hidden_size, gate_rank) {
        return LoopBlendDecision {
            mode: LoopBlendMode::Legacy,
            fallback: Some(LoopBlendFallbackReason::UnsupportedGeometry),
            min_free_vram_bytes: None,
        };
    }
    match selection {
        LoopBlendSelection::Legacy => LoopBlendDecision {
            mode: LoopBlendMode::Legacy,
            fallback: None,
            min_free_vram_bytes: None,
        },
        LoopBlendSelection::Reference => LoopBlendDecision {
            mode: LoopBlendMode::Reference,
            fallback: None,
            min_free_vram_bytes: None,
        },
        LoopBlendSelection::Auto => {
            let min_free = query_min_free_vram(devices);
            let (mode, fallback) =
                decide_from_headroom(min_free, hidden_buf_bytes, max_step_tokens, gate_rank);
            LoopBlendDecision {
                mode,
                fallback,
                min_free_vram_bytes: min_free,
            }
        }
    }
}

/// Classify an allocation error for fallback decisions. Only OOM-class errors
/// may trigger the `Legacy` retry; unrelated CUDA/device failures propagate.
/// The typed `OnecatStatus::ONECAT_ERR_OOM` is the primary signal; CUDA OOM
/// message text in the error detail is a secondary signal for robustness.
pub(super) fn is_oom_alloc_error(err: &OnecatError) -> bool {
    match err {
        OnecatError::Abi { status, detail } => {
            matches!(status, OnecatStatus::ONECAT_ERR_OOM) || oom_detail_is_oom(detail)
        }
        _ => false,
    }
}

fn oom_detail_is_oom(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("alloc_failed")
        || lower.contains("memoryallocation")
}

/// The allocated loop-blend scratch group: the effective mode (after any
/// allocation-time fallback), the three buffers, total scratch bytes, and the
/// fallback reason for per-rank logging.
pub(super) struct LoopBlendGroup<B> {
    pub(super) mode: LoopBlendMode,
    pub(super) pair: B,
    pub(super) mid: B,
    pub(super) gf: B,
    pub(super) scratch_bytes: usize,
    pub(super) fallback: Option<LoopBlendFallbackReason>,
}

fn loop_blend_group_scratch_bytes(
    mode: LoopBlendMode,
    has_loop: bool,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
) -> usize {
    let plan = loop_blend_buffer_plan(has_loop, mode, hidden_buf_bytes);
    let mid_bytes = if has_loop {
        max_step_tokens
            .saturating_mul(gate_rank)
            .saturating_mul(plan.mid_streams)
            .saturating_mul(2)
    } else {
        0
    };
    plan.pair_bytes
        .saturating_add(mid_bytes)
        .saturating_add(plan.gf_bytes)
}

fn try_loop_blend_group<B, E>(
    mode: LoopBlendMode,
    has_loop: bool,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
    alloc: &mut impl FnMut(usize) -> Result<B, E>,
) -> Result<[B; 3], E> {
    let plan = loop_blend_buffer_plan(has_loop, mode, hidden_buf_bytes);
    let mid_bytes = if has_loop {
        max_step_tokens
            .saturating_mul(gate_rank)
            .saturating_mul(plan.mid_streams)
            .saturating_mul(2)
    } else {
        0
    };
    // On error, any partially allocated buffers are dropped here (DeviceBuffer
    // frees VRAM on Drop) before the caller decides on a retry, so a fallback
    // never holds both layouts' memory at once.
    let pair = alloc(plan.pair_bytes)?;
    let mid = alloc(mid_bytes)?;
    let gf = alloc(plan.gf_bytes)?;
    Ok([pair, mid, gf])
}

/// Allocate the loop-blend scratch group for the selected mode as a unit. If
/// any buffer fails with an OOM-class error while `Reference` is selected, the
/// partial group is already freed (dropped inside the failed attempt) and the
/// whole group is retried with the validated `Legacy` layout; unrelated errors
/// — and OOM under the already-minimal `Legacy` layout — propagate. The buffer
/// type `B` and error type `E` are generic so unit tests can inject allocator
/// failures (e.g. "first Reference buffer succeeds, second fails") without a
/// CUDA session.
pub(super) fn alloc_loop_blend_group<B, E>(
    mode: LoopBlendMode,
    has_loop: bool,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
    mut alloc: impl FnMut(usize) -> Result<B, E>,
    is_oom: impl Fn(&E) -> bool,
) -> Result<LoopBlendGroup<B>, E> {
    match try_loop_blend_group(
        mode,
        has_loop,
        hidden_buf_bytes,
        max_step_tokens,
        gate_rank,
        &mut alloc,
    ) {
        Ok([pair, mid, gf]) => Ok(LoopBlendGroup {
            mode,
            pair,
            mid,
            gf,
            scratch_bytes: loop_blend_group_scratch_bytes(
                mode,
                has_loop,
                hidden_buf_bytes,
                max_step_tokens,
                gate_rank,
            ),
            fallback: None,
        }),
        Err(err) if matches!(mode, LoopBlendMode::Reference) && is_oom(&err) => {
            let [pair, mid, gf] = try_loop_blend_group(
                LoopBlendMode::Legacy,
                has_loop,
                hidden_buf_bytes,
                max_step_tokens,
                gate_rank,
                &mut alloc,
            )?;
            Ok(LoopBlendGroup {
                mode: LoopBlendMode::Legacy,
                pair,
                mid,
                gf,
                scratch_bytes: loop_blend_group_scratch_bytes(
                    LoopBlendMode::Legacy,
                    has_loop,
                    hidden_buf_bytes,
                    max_step_tokens,
                    gate_rank,
                ),
                fallback: Some(LoopBlendFallbackReason::AllocationOutOfMemory),
            })
        }
        Err(err) => Err(err),
    }
}

/// The configured loop-blend scratch: effective mode, the three buffers, total
/// scratch bytes, and the diagnostics (fallback reason + decision-time free
/// VRAM) reported per rank.
pub(super) struct LoopBlendScratch {
    pub(super) mode: LoopBlendMode,
    pub(super) pair: DeviceBuffer,
    pub(super) mid: DeviceBuffer,
    pub(super) gf: DeviceBuffer,
    pub(super) scratch_bytes: usize,
    pub(super) fallback: Option<LoopBlendFallbackReason>,
    pub(super) min_free_vram_bytes: Option<u64>,
}

/// Inputs for [`configure_loop_blend_scratch`], grouped to keep the signature
/// small: every value comes from the plan or the resolved model geometry.
pub(super) struct LoopBlendScratchConfig<'a> {
    pub(super) selection: LoopBlendSelection,
    pub(super) devices: &'a [i32],
    pub(super) has_loop: bool,
    pub(super) hidden_size: i32,
    pub(super) gate_rank: usize,
    pub(super) hidden_buf_bytes: usize,
    pub(super) max_step_tokens: usize,
    pub(super) rank: usize,
}

/// Resolve the replica-wide loop-blend mode and allocate its scratch group.
///
/// Selection is fail-closed (unsupported geometry or a failed headroom query
/// resolve to `legacy` before any allocation); the group allocation retries the
/// validated `legacy` layout when a `Reference` buffer fails with an OOM-class
/// error (partials freed first); unrelated CUDA/device failures propagate. The
/// per-rank fallback reason is logged here. Each mode allocates only its own
/// buffer layout (a fallback never reads the other mode's buffers), and `ref`
/// reuses existing C ABI entry points, so this is ABI-neutral.
pub(super) fn configure_loop_blend_scratch(
    cfg: &LoopBlendScratchConfig<'_>,
    sess: &Session,
) -> Result<LoopBlendScratch> {
    let decision = resolve_replica_loop_blend_mode(
        cfg.selection,
        cfg.devices,
        cfg.has_loop,
        cfg.hidden_size,
        cfg.gate_rank,
        cfg.hidden_buf_bytes,
        cfg.max_step_tokens,
    );
    let group = alloc_loop_blend_group(
        decision.mode,
        cfg.has_loop,
        cfg.hidden_buf_bytes,
        cfg.max_step_tokens,
        cfg.gate_rank,
        |nbytes| sess.alloc_buffer(nbytes),
        is_oom_alloc_error,
    )?;
    let fallback = group.fallback.or(decision.fallback);
    if let Some(reason) = fallback {
        warn!(
            rank = cfg.rank,
            reason = ?reason,
            resolved_mode = ?group.mode,
            decision_free_vram_bytes = ?decision.min_free_vram_bytes,
            "Inkling2 loop-blend resolved to the fail-safe legacy path"
        );
    }
    Ok(LoopBlendScratch {
        mode: group.mode,
        pair: group.pair,
        mid: group.mid,
        gf: group.gf,
        scratch_bytes: group.scratch_bytes,
        fallback,
        min_free_vram_bytes: decision.min_free_vram_bytes,
    })
}

/// A loop blend can only run batched-reference when the hidden size is a positive
/// multiple of 8 (the pair/blend kernels' RMS reduction width) and the gate rank
/// is positive. Inkling-2 loop blend always issues at most three streams, which
/// the reference buffer plan already covers.
pub(super) fn reference_loop_geometry_supported(hidden_size: i32, gate_rank: usize) -> bool {
    hidden_size > 0 && (hidden_size % 8) == 0 && gate_rank > 0
}

#[cfg(test)]
#[path = "loop_blend_mode_tests.rs"]
mod tests;
