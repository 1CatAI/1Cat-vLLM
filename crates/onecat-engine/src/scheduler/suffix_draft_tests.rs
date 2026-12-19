// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Unit tests for the model-free suffix drafter.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// `n` distinct, non-repeating token ids starting at `base`.
fn span(base: i32, n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| base + i).collect()
}

fn on() -> SuffixDrafter {
    SuffixDrafter::new(Arc::new(AtomicBool::new(true)), true)
}

#[test]
fn drafts_the_continuation_of_a_span_copied_from_the_prompt() {
    let file = span(1000, 200);
    let mut prompt = span(10, 50);
    prompt.extend_from_slice(&file);
    prompt.extend(span(500, 30));
    let mut d = on();
    assert!(d.active());
    // The model starts re-emitting the file: after 10 copied tokens the next 7 are predictable.
    let out = file[..10].to_vec();
    assert_eq!(d.draft(1, &prompt, &out, 7), Some(file[10..17].to_vec()));
}

#[test]
fn a_match_shorter_than_the_minimum_never_drafts() {
    let file = span(1000, 200);
    let mut prompt = span(10, 50);
    prompt.extend_from_slice(&file);
    let mut d = on();
    // Only 5 matching tokens (< MIN_MATCH = 6) after an unrelated token.
    let mut out = vec![7];
    out.extend_from_slice(&file[20..25]);
    assert_eq!(d.draft(1, &prompt, &out, 7), None);
    out.push(file[25]);
    assert_eq!(d.draft(1, &prompt, &out, 7), Some(file[26..33].to_vec()));
}

#[test]
fn needs_a_full_width_continuation() {
    // The output repeats a 6-token block once: the only earlier occurrence leaves exactly 6
    // tokens of continuation (the repeat itself), enough for k = 6 but not k = 7.
    let block = span(1000, 6);
    let mut out = block.clone();
    out.extend_from_slice(&block);
    let mut d = on();
    assert_eq!(d.draft(1, &[1, 2, 3], &out, 7), None);
    assert_eq!(d.draft(1, &[1, 2, 3], &out, 6), Some(block.clone()));
}

#[test]
fn prefers_the_longest_matching_context() {
    // Two copies of the same 6 tokens; only the second is preceded by the emitted context.
    let common = span(2000, 6);
    let mut prompt = span(10, 10);
    prompt.extend_from_slice(&common);
    prompt.extend(span(3000, 10));
    prompt.extend(span(400, 8));
    prompt.extend_from_slice(&common);
    prompt.extend(span(4000, 10));
    let mut d = on();
    let mut out = span(400, 8);
    out.extend_from_slice(&common);
    assert_eq!(d.draft(1, &prompt, &out, 7), Some(span(4000, 7)));
}

#[test]
fn drafts_from_the_sequence_own_earlier_output() {
    let block = span(5000, 40);
    let mut out = block.clone();
    out.extend(span(9000, 5));
    out.extend_from_slice(&block[..12]);
    let mut d = on();
    assert_eq!(
        d.draft(1, &[1, 2, 3], &out, 7),
        Some(block[12..19].to_vec())
    );
}

#[test]
fn finished_outputs_feed_other_requests_through_the_corpus() {
    let answer = span(7000, 300);
    let mut d = on();
    let _ = d.draft(1, &span(10, 20), &answer, 7);
    d.retain_live(&HashSet::from([2u64]));
    // A different request with an unrelated prompt starts producing the same answer.
    assert_eq!(
        d.draft(2, &span(90, 20), &answer[..30], 7),
        Some(answer[30..37].to_vec())
    );
}

#[test]
fn draft_widest_falls_back_to_the_widest_width_with_a_full_continuation() {
    let first = span(7000, 40);
    let mut d = on();
    let _ = d.draft(1, &span(10, 20), &first, 7);
    d.retain_live(&HashSet::new());
    // Only 10 corpus tokens follow the match before the separator: 15 is too wide, 7 fits.
    assert_eq!(d.draft_widest(2, &span(90, 20), &first[..30], &[15]), None);
    assert_eq!(
        d.draft_widest(2, &span(90, 20), &first[..30], &[15, 7, 3]),
        Some(first[30..37].to_vec())
    );
    assert_eq!(d.draft_widest(2, &span(90, 20), &first[..30], &[]), None);
}

#[test]
fn corpus_continuations_never_cross_into_the_next_request() {
    let first = span(7000, 40);
    let mut d = on();
    let _ = d.draft(1, &span(10, 20), &first, 7);
    d.retain_live(&HashSet::new());
    // Matching the end of `first` leaves no continuation before the separator.
    assert_eq!(d.draft(2, &span(90, 20), &first[30..], 7), None);
}

#[test]
fn a_missed_round_hands_the_next_rounds_to_the_model_drafter() {
    let file = span(1000, 200);
    let mut d = on();
    let out = file[..20].to_vec();
    assert!(d.draft(1, &file, &out, 7).is_some());
    d.observe(1, 2, 7);
    assert_eq!(d.draft(1, &file, &out, 7), None);
    assert_eq!(d.draft(1, &file, &out, 7), None);
    assert!(d.draft(1, &file, &out, 7).is_some());
    // A good round (>= half accepted) keeps drafting.
    d.observe(1, 4, 7);
    assert!(d.draft(1, &file, &out, 7).is_some());
}

#[test]
fn long_prompts_are_indexed_a_bounded_amount_per_call() {
    let file = span(100_000, 200);
    let mut prompt = span(10, 20_000);
    prompt.extend_from_slice(&file);
    let mut d = on();
    let out = file[..20].to_vec();
    let mut calls = 0;
    while d.draft(1, &prompt, &out, 7).is_none() {
        calls += 1;
        assert!(calls < 10, "prompt never fully indexed");
    }
    assert!(
        calls >= 3,
        "a 20K prompt should take several calls, took {calls}"
    );
}

#[test]
fn inactive_unless_enabled_and_supported() {
    let flag = Arc::new(AtomicBool::new(false));
    let mut d = SuffixDrafter::new(Arc::clone(&flag), true);
    assert!(!d.active());
    flag.store(true, Ordering::Relaxed);
    assert!(d.active());
    let _ = d.draft(1, &span(1, 50), &span(1, 10), 7);
    flag.store(false, Ordering::Relaxed);
    assert!(!d.active());
    assert!(d.seqs.is_empty(), "turning it off frees the histories");
    let mut unsupported = SuffixDrafter::new(Arc::new(AtomicBool::new(true)), false);
    assert!(!unsupported.active());
}
