// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Conservative Exact-Cycle Verbatim Repetition Loop Guard.

use std::sync::OnceLock;

const MIN_GENERATED_TOKENS: usize = 512;
const CHECK_STRIDE: usize = 32;
const MAX_PERIOD: usize = 256;
const MIN_REPEATED_SPAN: usize = 512;
const MIN_CYCLE_REPEATS: usize = 16;

/// Runtime opt-out switch (`ONECAT_LOOP_GUARD=0` disables the verbatim repetition circuit breaker).
#[inline]
pub(super) fn loop_guard_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("ONECAT_LOOP_GUARD")
            .ok()
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    })
}

/// Amortized O(1) entry point invoked on every staged token: scans the tail only once every
/// `CHECK_STRIDE` tokens once `tokens.len() >= MIN_GENERATED_TOKENS`.
#[inline]
pub(super) fn check_verbatim_loop(tokens: &[i32]) -> Option<(usize, usize)> {
    let n = tokens.len();
    if n < MIN_GENERATED_TOKENS || !n.is_multiple_of(CHECK_STRIDE) || !loop_guard_enabled() {
        return None;
    }
    detect_verbatim_loop(tokens)
}

/// Detects an exact consecutive repeating cycle at the tail of `tokens`, returning
/// `Some((period_tokens, consecutive_repeats))` ONLY when:
/// - `period in 1..=256`,
/// - `consecutive_repeats >= 16` (for `period >= 4`), and
/// - `period * consecutive_repeats >= 512` total identical repeating tokens.
///
/// Strictly conservative by construction: normal numbered lists, prose, code, and structured
/// outputs never emit 16+ identical consecutive copies spanning >= 512 tokens.
pub(super) fn detect_verbatim_loop(tokens: &[i32]) -> Option<(usize, usize)> {
    let n = tokens.len();
    if n < MIN_REPEATED_SPAN {
        return None;
    }
    let last = tokens[n - 1];
    for period in 1..=MAX_PERIOD {
        let min_repeats = if period <= 3 {
            MIN_REPEATED_SPAN.div_ceil(period)
        } else {
            MIN_CYCLE_REPEATS.max(MIN_REPEATED_SPAN.div_ceil(period))
        };
        if period * min_repeats > n {
            continue;
        }
        // Fast 3-point tail reject skips >99.9% of non-repeating sequences in O(1).
        if tokens[n - 1 - period] != last
            || tokens[n - 1 - 2 * period] != last
            || tokens[n - 1 - 3 * period] != last
        {
            continue;
        }
        let pat = &tokens[n - period..n];
        let mut matched = 1usize;
        while (matched + 1) * period <= n
            && tokens[n - (matched + 1) * period..n - matched * period] == *pat
        {
            matched += 1;
        }
        if matched >= min_repeats {
            return Some((period, matched));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_verbatim_multi_line_and_single_token_loops() {
        // 38-token block repeated 16 times (608 tokens) -> detected cleanly.
        let mut toks: Vec<i32> = (1000..1040).collect();
        let block: Vec<i32> = (10..48).collect();
        for _ in 0..16 {
            toks.extend_from_slice(&block);
        }
        assert_eq!(detect_verbatim_loop(&toks), Some((38, 16)));

        // Single token repeated 512 times -> detected cleanly.
        let single = vec![42; 512];
        assert_eq!(detect_verbatim_loop(&single), Some((1, 512)));
    }

    #[test]
    fn ignores_normal_code_short_repeats_and_incrementing_lists() {
        // Below minimum span (< 512 tokens) -> never triggers.
        let short = vec![7; 511];
        assert_eq!(detect_verbatim_loop(&short), None);

        // 15 copies of a 40-token block (below 16 repeats) -> never triggers.
        let mut below_repeats = Vec::new();
        let block: Vec<i32> = (100..140).collect();
        for _ in 0..15 {
            below_repeats.extend_from_slice(&block);
        }
        assert_eq!(detect_verbatim_loop(&below_repeats), None);

        // Incrementing numbered list (1..100) with shared boilerplate -> never triggers.
        let mut numbered = Vec::new();
        for idx in 0..100 {
            numbered.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, idx]);
        }
        assert_eq!(detect_verbatim_loop(&numbered), None);

        // Non-repeating sequence of 2048 distinct tokens -> never triggers.
        let distinct: Vec<i32> = (0..2048).collect();
        assert_eq!(detect_verbatim_loop(&distinct), None);
    }
}
