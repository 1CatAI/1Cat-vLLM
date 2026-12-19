// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Foreign Engram key-bridge and token-history unit tests.

use std::path::PathBuf;

use anyhow::{Context, Result};

use super::bridge::{DualTokenizerKeyBridge, FOREIGN_ENGRAM_ROLLING_WINDOW, QwenHist};

#[test]
fn foreign_engram_rust_matches_python_golden_vectors_bit_for_bit() -> Result<()> {
    // Local artifacts: set all three to run the parity check against the reference vectors.
    let path = |key: &str| std::env::var_os(key).map(PathBuf::from);
    let (Some(golden_path), Some(qwen_tok), Some(engram_dir)) = (
        path("ONECAT_TEST_ENGRAM_GOLDEN"),
        path("ONECAT_TEST_ENGRAM_QWEN_TOKENIZER"),
        path("ONECAT_TEST_ENGRAM_DIR"),
    ) else {
        eprintln!("[foreign_engram] skipping golden parity test (ONECAT_TEST_ENGRAM_* not set)");
        return Ok(());
    };

    let bridge = DualTokenizerKeyBridge::load(&qwen_tok, &engram_dir)?;
    let raw = std::fs::read_to_string(&golden_path)?;
    let doc: serde_json::Value = serde_json::from_str(&raw)?;
    let cases = doc["cases"].as_array().context("missing cases array")?;
    assert!(!cases.is_empty());

    for case in cases {
        let q_ids: Vec<i32> = case["qwen_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let (got_l1, got_l14) = bridge.qwen_ids_to_dual_rows(&q_ids);
        let exp_l1: Vec<u64> = case["layer1_rows"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()))
            .collect();
        let exp_l14: Vec<u64> = case["layer14_rows"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()))
            .collect();
        assert_eq!(got_l1, exp_l1, "Layer 1 mismatch for {:?}", case["text"]);
        assert_eq!(got_l14, exp_l14, "Layer 14 mismatch for {:?}", case["text"]);
    }
    Ok(())
}

#[test]
fn foreign_engram_qwen_hist_rolling_window_and_copy_semantics() {
    let mut h = QwenHist::default();
    for i in 0..30i32 {
        h.push(100 + i);
    }
    assert_eq!(h.len as usize, FOREIGN_ENGRAM_ROLLING_WINDOW);
    assert_eq!(h.as_slice()[0], 106);
    assert_eq!(h.as_slice()[23], 129);
    let snap = h;
    h.push(999);
    assert_eq!(h.as_slice()[23], 999);
    // Rollback restores exact pre-verify state
    h = snap;
    assert_eq!(h.as_slice()[23], 129);
    h.clear();
    assert_eq!(h.len, 0);
}
