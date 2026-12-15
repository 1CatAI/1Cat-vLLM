// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for deterministic `logit_bias` validation & deduplication (RSI-0027).

use super::*;

#[test]
fn test_rsi0027_validate_rejects_conflicting_normalized_logit_bias_keys() {
    let cases: &[(&[(&str, f32)], &str)] = &[
        (&[("32", 100.0), ("032", -100.0)], "32"),
        (&[("32", -100.0), ("032", 100.0)], "32"),
        (&[("32", 50.0), ("032", 50.0)], "32"),
        (&[("32", 0.0), ("032", 100.0)], "32"),
        (&[("0", 10.0), ("00", -10.0)], "0"),
        (&[("007", 1.0), ("7", -1.0)], "7"),
    ];
    for &(pairs, expected_id) in cases {
        let mut first_err: Option<String> = None;
        for _ in 0..32 {
            let map: HashMap<String, f32> =
                pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect();
            let err = validate_sampling_input(&SamplingValidationInput {
                logit_bias: Some(&map),
                ..Default::default()
            })
            .unwrap_err();
            assert!(
                err.contains("duplicate entries") && err.contains(expected_id),
                "unexpected error for {pairs:?}: {err}"
            );
            if let Some(ref prev) = first_err {
                assert_eq!(
                    prev, &err,
                    "error message must be deterministic across HashMap seeds"
                );
            } else {
                first_err = Some(err);
            }
        }
    }
}

#[test]
fn test_rsi0027_validate_rejects_invalid_and_negative_logit_bias_keys() {
    let invalid_keys = [
        ("A", 100.0),
        ("-1", 100.0),
        ("-0", 10.0),
        ("+32", 10.0),
        (" 32", 10.0),
        ("32 ", 10.0),
        ("", 10.0),
        ("32.5", 10.0),
        ("2147483648", 10.0),
        ("99999999999999999999", 10.0),
        ("32", f32::NAN),
        ("32", f32::INFINITY),
        ("32", f32::NEG_INFINITY),
    ];
    for (k, v) in invalid_keys {
        let mut map = HashMap::new();
        map.insert(k.to_string(), v);
        let res = validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&map),
            ..Default::default()
        });
        assert!(res.is_err(), "expected rejection for ({k:?}, {v})");
    }
}

#[test]
fn test_rsi0027_validate_and_build_preserve_normal_and_single_padded_keys() {
    // Normal positive, negative, single leading-zero padded key, and multi-token sorted biases.
    let single_pos: HashMap<String, f32> = [("32".to_string(), 100.0)].into_iter().collect();
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&single_pos),
            ..Default::default()
        })
        .is_ok()
    );
    let p_pos = build_sampling_params(SamplingInput {
        max_tokens: 4,
        logit_bias: Some(&single_pos),
        ..Default::default()
    });
    assert_eq!(p_pos.logit_bias, vec![(32, 100.0)]);

    let single_padded: HashMap<String, f32> = [("032".to_string(), -100.0)].into_iter().collect();
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&single_padded),
            ..Default::default()
        })
        .is_ok()
    );
    let p_pad = build_sampling_params(SamplingInput {
        max_tokens: 4,
        logit_bias: Some(&single_padded),
        ..Default::default()
    });
    assert_eq!(p_pad.logit_bias, vec![(32, -100.0)]);

    let multi: HashMap<String, f32> = [
        ("39".to_string(), 250.0),
        ("0".to_string(), -150.0),
        ("32".to_string(), 0.0),
        ("33".to_string(), 12.5),
    ]
    .into_iter()
    .collect();
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&multi),
            ..Default::default()
        })
        .is_ok()
    );
    let p_multi = build_sampling_params(SamplingInput {
        max_tokens: 4,
        logit_bias: Some(&multi),
        ..Default::default()
    });
    assert_eq!(
        p_multi.logit_bias,
        vec![(0, -100.0), (33, 12.5), (39, 100.0)]
    );
}

#[test]
fn test_rsi0027_build_sampling_params_dedups_deterministically_if_validation_bypassed() {
    for _ in 0..32 {
        for reverse in [false, true] {
            let mut map = HashMap::new();
            if reverse {
                map.insert("032".to_string(), -100.0);
                map.insert("32".to_string(), 100.0);
            } else {
                map.insert("32".to_string(), 100.0);
                map.insert("032".to_string(), -100.0);
            }
            let params = build_sampling_params(SamplingInput {
                max_tokens: 4,
                logit_bias: Some(&map),
                ..Default::default()
            });
            // Canonical unpadded key "32" sorts after "032" and deterministically wins with one entry.
            assert_eq!(params.logit_bias, vec![(32, 100.0)]);
        }
    }
}
