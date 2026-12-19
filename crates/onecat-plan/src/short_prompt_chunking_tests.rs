// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for the short-prompt chunk setting.

use super::ShortPromptChunking;

#[test]
fn flags_absent_mean_off() {
    assert_eq!(ShortPromptChunking::from_flags(None, None).unwrap(), None);
}

#[test]
fn flags_set_together_build_the_setting() {
    let short = ShortPromptChunking::from_flags(Some(512), Some(12288))
        .unwrap()
        .unwrap();
    assert_eq!(short.chunk_tokens, 512);
    assert_eq!(short.threshold_tokens, 12288);
}

#[test]
fn only_one_flag_is_an_error() {
    assert!(ShortPromptChunking::from_flags(Some(512), None).is_err());
    assert!(ShortPromptChunking::from_flags(None, Some(12288)).is_err());
}

#[test]
fn zero_values_are_an_error() {
    assert!(ShortPromptChunking::from_flags(Some(0), Some(12288)).is_err());
    assert!(ShortPromptChunking::from_flags(Some(512), Some(0)).is_err());
}

#[test]
fn chunk_larger_than_the_prefill_chunk_is_an_error() {
    let short = ShortPromptChunking::from_flags(Some(2048), Some(100))
        .unwrap()
        .unwrap();
    assert!(short.validate(1024).is_err());
    assert!(short.validate(2048).is_ok());
}

#[test]
fn threshold_length_is_short_and_one_more_is_long() {
    let short = ShortPromptChunking::from_flags(Some(512), Some(1000))
        .unwrap()
        .unwrap();
    assert_eq!(short.chunk_limit(1, 4096), 512);
    assert_eq!(short.chunk_limit(1000, 4096), 512);
    assert_eq!(short.chunk_limit(1001, 4096), 4096);
}
