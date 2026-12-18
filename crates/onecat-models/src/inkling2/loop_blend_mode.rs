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
// bitwise-identical to `legacy` and strictly faster, so it is auto-enabled
// whenever the queried VRAM headroom covers its extra scratch plus a safety
// margin; a failed headroom query fails closed to `legacy`. The barrier-free
// tiled Option Y/X experiments live on the research branch only.

/// Loop-controller blend execution mode (Sub-step 1B, ref only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoopBlendMode {
    Legacy,
    Reference,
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

/// Zero-config blend-mode request: `Reference` when the VRAM headroom covers
/// the extra scratch plus margin, else `Legacy`. The fail-closed geometry
/// gate is re-applied in `effective_loop_blend_mode` before scratch
/// allocation, so an unsupported geometry can never select `ref`.
pub(super) fn resolve_loop_blend_mode_auto(
    free_vram_bytes: Option<u64>,
    hidden_buf_bytes: usize,
    max_step_tokens: usize,
    gate_rank: usize,
) -> LoopBlendMode {
    let delta = reference_scratch_delta_bytes(hidden_buf_bytes, max_step_tokens, gate_rank);
    if headroom_supports_reference(free_vram_bytes, delta) {
        LoopBlendMode::Reference
    } else {
        LoopBlendMode::Legacy
    }
}

/// Fail-closed mode selection performed before scratch buffer allocation. The
/// batched reference path is only selected for a validated loop geometry: a loop
/// config must be present and the hidden size / gate rank must be usable. Any
/// other geometry (or an explicit `legacy` request) resolves to `Legacy`.
pub(super) fn effective_loop_blend_mode(
    has_loop: bool,
    requested: LoopBlendMode,
    hidden_size: i32,
    gate_rank: usize,
) -> LoopBlendMode {
    if !has_loop {
        return LoopBlendMode::Legacy;
    }
    if matches!(requested, LoopBlendMode::Reference)
        && reference_loop_geometry_supported(hidden_size, gate_rank)
    {
        LoopBlendMode::Reference
    } else {
        LoopBlendMode::Legacy
    }
}

/// A loop blend can only run batched-reference when the hidden size is a positive
/// multiple of 8 (the pair/blend kernels' RMS reduction width) and the gate rank
/// is positive. Inkling-2 loop blend always issues at most three streams, which
/// the reference buffer plan already covers.
pub(super) fn reference_loop_geometry_supported(hidden_size: i32, gate_rank: usize) -> bool {
    hidden_size > 0 && (hidden_size % 8) == 0 && gate_rank > 0
}

#[cfg(test)]
mod loop_blend_mode_tests {
    use super::*;

    #[test]
    fn reference_scratch_delta_matches_plan_difference() {
        let hb = 2304 * 16 * 2;
        let max_step_tokens = 16usize;
        let gate_rank = 64usize;
        let legacy = loop_blend_buffer_plan(true, LoopBlendMode::Legacy, hb);
        let reference = loop_blend_buffer_plan(true, LoopBlendMode::Reference, hb);
        let mid_bytes = |streams: usize| max_step_tokens * gate_rank * streams * 2;
        let legacy_total = legacy.pair_bytes + mid_bytes(legacy.mid_streams) + legacy.gf_bytes;
        let reference_total =
            reference.pair_bytes + mid_bytes(reference.mid_streams) + reference.gf_bytes;
        assert_eq!(
            reference_scratch_delta_bytes(hb, max_step_tokens, gate_rank),
            reference_total - legacy_total
        );
    }

    #[test]
    fn headroom_gate_enables_reference_only_with_margin_and_fails_closed() {
        let delta = reference_scratch_delta_bytes(2304 * 16 * 2, 16, 64);
        let margin = REFERENCE_HEADROOM_MARGIN_BYTES;
        // Comfortable headroom -> enabled.
        assert!(headroom_supports_reference(
            Some(delta as u64 + margin),
            delta
        ));
        assert!(headroom_supports_reference(
            Some(4 * 1024 * 1024 * 1024),
            delta
        ));
        // Exactly at the margin boundary -> enabled; one byte short -> legacy.
        assert!(!headroom_supports_reference(
            Some(delta as u64 + margin - 1),
            delta
        ));
        // No headroom at all -> legacy.
        assert!(!headroom_supports_reference(Some(0), delta));
        // Failed device query -> fail closed to legacy.
        assert!(!headroom_supports_reference(None, delta));
    }

    #[test]
    fn auto_mode_request_follows_headroom() {
        let hb = 2304 * 16 * 2;
        assert_eq!(
            resolve_loop_blend_mode_auto(None, hb, 16, 64),
            LoopBlendMode::Legacy
        );
        assert_eq!(
            resolve_loop_blend_mode_auto(Some(64 * 1024 * 1024), hb, 16, 64),
            LoopBlendMode::Legacy
        );
        assert_eq!(
            resolve_loop_blend_mode_auto(Some(1024 * 1024 * 1024), hb, 16, 64),
            LoopBlendMode::Reference
        );
    }

    #[test]
    fn reference_geometry_gate_and_fail_closed_downgrade() {
        assert!(reference_loop_geometry_supported(2304, 64));
        assert!(reference_loop_geometry_supported(8, 8));
        assert!(!reference_loop_geometry_supported(2301, 64));
        assert!(!reference_loop_geometry_supported(0, 64));
        assert!(!reference_loop_geometry_supported(2304, 0));

        assert_eq!(
            effective_loop_blend_mode(true, LoopBlendMode::Reference, 2304, 64),
            LoopBlendMode::Reference
        );
        // Unsupported geometry downgrades to Legacy before allocation.
        assert_eq!(
            effective_loop_blend_mode(true, LoopBlendMode::Reference, 2301, 64),
            LoopBlendMode::Legacy
        );
        assert_eq!(
            effective_loop_blend_mode(true, LoopBlendMode::Reference, 2304, 0),
            LoopBlendMode::Legacy
        );
        assert_eq!(
            effective_loop_blend_mode(false, LoopBlendMode::Reference, 2304, 64),
            LoopBlendMode::Legacy
        );
        assert_eq!(
            effective_loop_blend_mode(true, LoopBlendMode::Legacy, 2304, 64),
            LoopBlendMode::Legacy
        );
    }

    #[test]
    fn buffer_plan_matches_mode_layouts() {
        let hb = 2304 * 16 * 2;
        let legacy = loop_blend_buffer_plan(true, LoopBlendMode::Legacy, hb);
        assert_eq!(
            (legacy.pair_bytes, legacy.mid_streams, legacy.gf_bytes),
            (2 * hb, 1, 4 * hb)
        );
        let refp = loop_blend_buffer_plan(true, LoopBlendMode::Reference, hb);
        assert_eq!(
            (refp.pair_bytes, refp.mid_streams, refp.gf_bytes),
            (6 * hb, 3, 12 * hb)
        );
        let none = loop_blend_buffer_plan(false, LoopBlendMode::Reference, hb);
        assert_eq!(
            (none.pair_bytes, none.mid_streams, none.gf_bytes),
            (0, 0, 0)
        );
    }
}
