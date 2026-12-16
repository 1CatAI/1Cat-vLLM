// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 loop-controller blend mode selection (Sub-step 1B, ref only).
//
// Two execution modes, selected once at model construction via
// `ONECAT_INKLING2_LOOP_BLEND_MODE`:
//   - `legacy` (default): per-stream pair_norm/gemm/blend_norm reference path.
//   - `ref`: batched multi-stream reference pair_norm/blend_norm wrapped around
//     the existing per-stream `gemm_fp16` down / gain-forget GEMMs.
//
// `ref` reuses only pre-existing C ABI entry points
// (`onecat_loop_controller_pair_norm`, `onecat_gemm_fp16`,
// `onecat_loop_controller_blend_norm`), so the patch is ABI-neutral. The
// barrier-free tiled Option Y/X experiments live on the research branch only.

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

fn parse_loop_blend_mode(raw: &str) -> LoopBlendMode {
    match raw.to_ascii_lowercase().as_str() {
        "ref" | "reference" | "batched" => LoopBlendMode::Reference,
        // Everything else (including "legacy", empty, and unknown values) is the
        // fail-safe legacy reference path, so a bad value can never enable an
        // unvalidated mode.
        _ => LoopBlendMode::Legacy,
    }
}

/// Read the requested mode from the environment. Only the *requested* mode is
/// logged here; the effective/resolved mode (after geometry gating) is logged on
/// every rank in `Inkling2Rank::new`.
pub(super) fn resolve_loop_blend_mode() -> LoopBlendMode {
    let raw = std::env::var("ONECAT_INKLING2_LOOP_BLEND_MODE").unwrap_or_default();
    parse_loop_blend_mode(&raw)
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
    fn loop_blend_mode_env_parsing_is_case_insensitive_and_fail_safe() {
        assert_eq!(parse_loop_blend_mode(""), LoopBlendMode::Legacy);
        assert_eq!(parse_loop_blend_mode("legacy"), LoopBlendMode::Legacy);
        assert_eq!(parse_loop_blend_mode("unknown"), LoopBlendMode::Legacy);
        assert_eq!(parse_loop_blend_mode("ref"), LoopBlendMode::Reference);
        assert_eq!(parse_loop_blend_mode("REFERENCE"), LoopBlendMode::Reference);
        assert_eq!(parse_loop_blend_mode("batched"), LoopBlendMode::Reference);
        // Removed experimental modes must never silently enable a tiled path.
        for raw in ["y", "tiled", "option_y", "x", "blend_norm"] {
            assert_eq!(parse_loop_blend_mode(raw), LoopBlendMode::Legacy);
        }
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
