// SPDX-License-Identifier: Apache-2.0
// Unit tests for Inkling-2 loop-blend selection, headroom gating, the OOM
// classifier, and allocator-injection fallback (PR #1898 review response).

use super::*;
use std::collections::VecDeque;

const HB: usize = 2304 * 16 * 2;
const MST: usize = 16;
const RANK: usize = 64;

#[test]
fn reference_scratch_delta_matches_plan_difference() {
    let legacy = loop_blend_buffer_plan(true, LoopBlendMode::Legacy, HB);
    let reference = loop_blend_buffer_plan(true, LoopBlendMode::Reference, HB);
    let mid_bytes = |streams: usize| MST * RANK * streams * 2;
    let legacy_total = legacy.pair_bytes + mid_bytes(legacy.mid_streams) + legacy.gf_bytes;
    let reference_total =
        reference.pair_bytes + mid_bytes(reference.mid_streams) + reference.gf_bytes;
    assert_eq!(
        reference_scratch_delta_bytes(HB, MST, RANK),
        reference_total - legacy_total
    );
}

#[test]
fn headroom_gate_enables_reference_only_with_margin_and_fails_closed() {
    let delta = reference_scratch_delta_bytes(HB, MST, RANK);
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
fn headroom_decision_reports_reasons() {
    let delta = reference_scratch_delta_bytes(HB, MST, RANK) as u64;
    let margin = REFERENCE_HEADROOM_MARGIN_BYTES;
    assert_eq!(
        decide_from_headroom(None, HB, MST, RANK),
        (
            LoopBlendMode::Legacy,
            Some(LoopBlendFallbackReason::HeadroomQueryFailed)
        )
    );
    assert_eq!(
        decide_from_headroom(Some(delta + margin), HB, MST, RANK),
        (LoopBlendMode::Reference, None)
    );
    assert_eq!(
        decide_from_headroom(Some(delta + margin - 1), HB, MST, RANK),
        (
            LoopBlendMode::Legacy,
            Some(LoopBlendFallbackReason::InsufficientHeadroom)
        )
    );
    assert_eq!(
        decide_from_headroom(Some(0), HB, MST, RANK),
        (
            LoopBlendMode::Legacy,
            Some(LoopBlendFallbackReason::InsufficientHeadroom)
        )
    );
}

#[test]
fn resolver_gates_run_without_queries_and_downgrade_injections() {
    // No loop: Legacy, no reason, no query (Auto must not touch FFI here).
    let d = resolve_replica_loop_blend_mode(
        LoopBlendSelection::Auto,
        &[0, 1],
        false,
        2304,
        RANK,
        HB,
        MST,
    );
    assert_eq!(d.mode, LoopBlendMode::Legacy);
    assert_eq!(d.fallback, None);
    assert_eq!(d.min_free_vram_bytes, None);

    // Unsupported geometry: fail-closed downgrade even for an injected
    // Reference, and no headroom query (it cannot change the outcome).
    let d = resolve_replica_loop_blend_mode(
        LoopBlendSelection::Reference,
        &[0, 1],
        true,
        2301,
        RANK,
        HB,
        MST,
    );
    assert_eq!(d.mode, LoopBlendMode::Legacy);
    assert_eq!(
        d.fallback,
        Some(LoopBlendFallbackReason::UnsupportedGeometry)
    );
    let d =
        resolve_replica_loop_blend_mode(LoopBlendSelection::Auto, &[0, 1], true, 2304, 0, HB, MST);
    assert_eq!(
        d.fallback,
        Some(LoopBlendFallbackReason::UnsupportedGeometry)
    );

    // Injected selections on valid geometry: honored without a query.
    let d = resolve_replica_loop_blend_mode(
        LoopBlendSelection::Legacy,
        &[0, 1],
        true,
        2304,
        RANK,
        HB,
        MST,
    );
    assert_eq!(
        (d.mode, d.fallback, d.min_free_vram_bytes),
        (LoopBlendMode::Legacy, None, None)
    );
    let d = resolve_replica_loop_blend_mode(
        LoopBlendSelection::Reference,
        &[0, 1],
        true,
        2304,
        RANK,
        HB,
        MST,
    );
    assert_eq!(
        (d.mode, d.fallback, d.min_free_vram_bytes),
        (LoopBlendMode::Reference, None, None)
    );
}

#[test]
fn oom_classifier_recognizes_typed_status_and_cuda_messages() {
    assert!(is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_OOM,
        detail: "cudaErrorMemoryAllocation".to_string(),
    }));
    // Typed OOM status wins even with an unrecognizable detail.
    assert!(is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_OOM,
        detail: "opaque".to_string(),
    }));
    // Message-text fallback for non-OOM statuses carrying CUDA OOM text.
    assert!(is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_CUDA,
        detail: "CUDA error: out of memory".to_string(),
    }));
    assert!(is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_CUDA,
        detail: "CUBLAS_STATUS_ALLOC_FAILED".to_string(),
    }));
    // Unrelated failures never classify as OOM.
    assert!(!is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_INVALID_ARG,
        detail: "invalid argument".to_string(),
    }));
    assert!(!is_oom_alloc_error(&OnecatError::Abi {
        status: OnecatStatus::ONECAT_ERR_CUDA,
        detail: "no error detail".to_string(),
    }));
    assert!(!is_oom_alloc_error(&OnecatError::InvalidArg(
        "x".to_string()
    )));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockErr {
    Oom,
    Other,
}

struct MockAlloc {
    results: VecDeque<Result<(), MockErr>>,
    calls: Vec<usize>,
}

impl MockAlloc {
    fn alloc(&mut self, nbytes: usize) -> Result<(), MockErr> {
        self.calls.push(nbytes);
        match self.results.pop_front() {
            Some(r) => r,
            // Exhausted queue: succeed (happy-path tail).
            None => Ok(()),
        }
    }
}

fn mock_is_oom(e: &MockErr) -> bool {
    matches!(e, MockErr::Oom)
}

#[test]
fn reference_group_oom_frees_partials_and_retries_whole_group_as_legacy() {
    let ref_plan = loop_blend_buffer_plan(true, LoopBlendMode::Reference, HB);
    let legacy_plan = loop_blend_buffer_plan(true, LoopBlendMode::Legacy, HB);
    let mid_ref = MST * RANK * ref_plan.mid_streams * 2;
    let mid_legacy = MST * RANK * legacy_plan.mid_streams * 2;
    let mut m = MockAlloc {
        // Reference pair succeeds, reference mid OOMs; legacy retry succeeds.
        results: [Ok(()), Err(MockErr::Oom), Ok(()), Ok(()), Ok(())].into(),
        calls: Vec::new(),
    };
    let g: LoopBlendGroup<()> = alloc_loop_blend_group(
        LoopBlendMode::Reference,
        true,
        HB,
        MST,
        RANK,
        |n| m.alloc(n),
        mock_is_oom,
    )
    .expect("legacy retry must succeed");
    assert_eq!(g.mode, LoopBlendMode::Legacy);
    assert_eq!(
        g.fallback,
        Some(LoopBlendFallbackReason::AllocationOutOfMemory)
    );
    // Exactly the reference pair+mid, then the full legacy group — no
    // mixed-layout reads, no partial legacy allocation.
    assert_eq!(
        m.calls,
        vec![
            ref_plan.pair_bytes,
            mid_ref,
            legacy_plan.pair_bytes,
            mid_legacy,
            legacy_plan.gf_bytes
        ]
    );
    assert_eq!(
        g.scratch_bytes,
        legacy_plan.pair_bytes + mid_legacy + legacy_plan.gf_bytes
    );
}

#[test]
fn non_oom_alloc_errors_propagate_without_retry() {
    let mut m = MockAlloc {
        results: [Ok(()), Err(MockErr::Other)].into(),
        calls: Vec::new(),
    };
    let r: Result<LoopBlendGroup<()>, MockErr> = alloc_loop_blend_group(
        LoopBlendMode::Reference,
        true,
        HB,
        MST,
        RANK,
        |n| m.alloc(n),
        mock_is_oom,
    );
    assert!(matches!(r, Err(MockErr::Other)));
    // No legacy retry for unrelated failures.
    assert_eq!(m.calls.len(), 2);
}

#[test]
fn legacy_oom_propagates_no_fallback_below_legacy() {
    let mut m = MockAlloc {
        results: [Err(MockErr::Oom)].into(),
        calls: Vec::new(),
    };
    let r: Result<LoopBlendGroup<()>, MockErr> = alloc_loop_blend_group(
        LoopBlendMode::Legacy,
        true,
        HB,
        MST,
        RANK,
        |n| m.alloc(n),
        mock_is_oom,
    );
    // Legacy is the minimal validated layout: an OOM there is a real
    // startup failure and must propagate.
    assert!(matches!(r, Err(MockErr::Oom)));
    assert_eq!(m.calls.len(), 1);
}

#[test]
fn reference_happy_path_keeps_reference_mode_and_scratch_accounting() {
    let ref_plan = loop_blend_buffer_plan(true, LoopBlendMode::Reference, HB);
    let mid_ref = MST * RANK * ref_plan.mid_streams * 2;
    let mut m = MockAlloc {
        results: VecDeque::new(), // all succeed
        calls: Vec::new(),
    };
    let g: LoopBlendGroup<()> = alloc_loop_blend_group(
        LoopBlendMode::Reference,
        true,
        HB,
        MST,
        RANK,
        |n| m.alloc(n),
        mock_is_oom,
    )
    .expect("happy path succeeds");
    assert_eq!(g.mode, LoopBlendMode::Reference);
    assert_eq!(g.fallback, None);
    assert_eq!(m.calls.len(), 3);
    assert_eq!(
        g.scratch_bytes,
        ref_plan.pair_bytes + mid_ref + ref_plan.gf_bytes
    );
}

#[test]
fn no_loop_group_allocates_nothing() {
    let mut m = MockAlloc {
        results: VecDeque::new(),
        calls: Vec::new(),
    };
    let g: LoopBlendGroup<()> = alloc_loop_blend_group(
        LoopBlendMode::Legacy,
        false,
        HB,
        MST,
        RANK,
        |n| m.alloc(n),
        mock_is_oom,
    )
    .expect("zero-size group succeeds");
    assert_eq!(m.calls, vec![0, 0, 0]);
    assert_eq!(g.scratch_bytes, 0);
    assert_eq!(g.fallback, None);
}

#[test]
fn buffer_plan_matches_mode_layouts() {
    let legacy = loop_blend_buffer_plan(true, LoopBlendMode::Legacy, HB);
    assert_eq!(
        (legacy.pair_bytes, legacy.mid_streams, legacy.gf_bytes),
        (2 * HB, 1, 4 * HB)
    );
    let refp = loop_blend_buffer_plan(true, LoopBlendMode::Reference, HB);
    assert_eq!(
        (refp.pair_bytes, refp.mid_streams, refp.gf_bytes),
        (6 * HB, 3, 12 * HB)
    );
    let none = loop_blend_buffer_plan(false, LoopBlendMode::Reference, HB);
    assert_eq!(
        (none.pair_bytes, none.mid_streams, none.gf_bytes),
        (0, 0, 0)
    );
}

#[test]
fn reference_geometry_gate_is_strict() {
    assert!(reference_loop_geometry_supported(2304, 64));
    assert!(reference_loop_geometry_supported(8, 8));
    assert!(!reference_loop_geometry_supported(2301, 64));
    assert!(!reference_loop_geometry_supported(0, 64));
    assert!(!reference_loop_geometry_supported(2304, 0));
}
