# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression and contract tests for Round-5 fixes & optimizations (#1652, #1132)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_qsa_folded8_keeps_cublas_partition():
    qsa_src = (REPO_ROOT / "vllm/models/qwen4_exp/nvidia/ops/qsa.py").read_text(
        encoding="utf-8"
    )
    assert "if q_already_folded8 or _use_sm70_qsa_indexer_cublas(" in qsa_src
    assert "if q_already_folded8 or _qsa_indexer_cublas_work_supported(" in qsa_src


def test_flash_v100_d128_register_pv_acc_and_launch_bounds_contract():
    for rel in (
        "flash-attention-v100/kernel/fused_mha_forward.cu",
        "flash-attention-v100/kernel/fused_mha_forward_paged.cu",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "(D == 128) ? 1 : 2" in src
        assert "constexpr bool REG_PV_ACC" in src
        assert "(D == 128) &&" in src
        assert "__CUDA_ARCH__ == 700" in src
        assert "float row_scale[BLOCK_M];" in src
