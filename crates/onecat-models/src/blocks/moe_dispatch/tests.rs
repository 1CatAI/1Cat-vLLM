// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for polymorphic MoE expert dispatch block.

use onecat_ops::{DevicePtr, OnecatQuantLayout};

use super::{MoeExpertDims, MoeExperts, infer_fp8_block_size, infer_wna16_dims_and_group};

#[test]
fn infer_fp8_block_size_handles_qwen4_and_flashnext() {
    assert_eq!(infer_fp8_block_size(256, 2), 128);
    assert_eq!(infer_fp8_block_size(2048, 16), 128);
    assert_eq!(infer_fp8_block_size(320, 3), 128);
    assert_eq!(infer_fp8_block_size(160, 2), 128);
    assert_eq!(infer_fp8_block_size(2560, 20), 128);
    assert_eq!(infer_fp8_block_size(256, 4), 64);
}

#[test]
fn infer_wna16_dims_handles_logical_and_packed_shapes() {
    let (e, h, i, gs) = infer_wna16_dims_and_group(
        &[8, 256, 2048],
        8 * 256 * 1024,
        0,
        &[8, 16, 256],
        &[8, 1, 2048],
        OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN,
        4,
    )
    .unwrap();
    assert_eq!((e, h, i, gs), (8, 2048, 128, 128));
    let (e2, h2, i2, gs2) = infer_wna16_dims_and_group(
        &[8, 256, 1024],
        8 * 256 * 1024,
        0,
        &[8, 256, 16],
        &[8, 2048, 1],
        OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        4,
    )
    .unwrap();
    assert_eq!((e2, h2, i2, gs2), (8, 2048, 128, 128));
    // Per-channel W8A16 (ng13=1, ng2=1) -> group_size = -1.
    let (e3, h3, i3, gs3) = infer_wna16_dims_and_group(
        &[4, 128, 512],
        4 * 128 * 512,
        0,
        &[4, 1, 128],
        &[4, 1, 512],
        OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN,
        8,
    )
    .unwrap();
    assert_eq!((e3, h3, i3, gs3), (4, 512, 64, -1));
}

#[test]
fn moe_experts_dims_and_format_names() {
    let bf16 = MoeExperts::Bf16 {
        w13_weight: DevicePtr::null(),
        w2_weight: DevicePtr::null(),
        num_experts: 64,
        hidden_size: 2048,
        inter_size: 128,
    };
    assert_eq!(bf16.format_name(), "bf16");
    assert_eq!(
        bf16.dims(),
        MoeExpertDims {
            num_experts: 64,
            hidden_size: 2048,
            inter_size: 128
        }
    );
}
