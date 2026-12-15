// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for `pack_qwen4_aux::run_ordered_pipeline` panic safety.

use super::*;

#[test]
fn test_run_ordered_pipeline_worker_panic_does_not_deadlock() {
    let mut consumed = Vec::new();
    let res = run_ordered_pipeline(
        16,
        4,
        4,
        |idx| {
            if idx == 2 {
                panic!("simulated worker panic at idx=2");
            }
            Ok(idx * 10)
        },
        |idx, val| {
            consumed.push((idx, val));
            Ok(())
        },
    );
    assert!(
        res.is_err(),
        "panicking worker must terminate pipeline cleanly with Err"
    );
}
