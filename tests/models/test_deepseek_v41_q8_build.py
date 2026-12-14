# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The generated v41q8 source: build.py's rewrite of the QPN8 kernels (CPU).

v41q8.so is built from a copy of csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu in
which the block scale is read once per 32 K values instead of once per 128
(benchmarks/deepseek_v41/v41k/build.py). The rewrite is textual, so a change to
the kernels can leave the copy with a path that still takes one scale per 128
K values. These tests run the rewrite on the source as it is:

- it applies (build.py's own counts hold, so the libraries can be built);
- no scale-group index of the original is left in the copy;
- the block-scale hoist (one scale per warp when K == SplitK * 128) is off in
  the copy, where a warp's span holds four scales.

Scope: text only, no compiler and no GPU. The numeric check of the built
library is benchmarks/deepseek_v41/q8_check.py.

    python tests/models/test_deepseek_v41_q8_build.py   # or pytest
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "benchmarks/deepseek_v41/v41k/build.py"
QPN8 = ROOT / "csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu"


def _rewritten():
    spec = importlib.util.spec_from_file_location("v41k_build", BUILD)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rewrite_qpn8(QPN8.read_text(encoding="utf-8"))


def test_rewrite_applies_and_leaves_no_128k_scale_index():
    body = _rewritten()
    assert "group >> 3" not in body
    assert "group_begin >> 3" not in body
    assert body.count("group >> 1") == 7
    assert body.count("group_begin >> 1") == 1


def test_block_scale_hoist_is_off_in_the_copy():
    body = _rewritten()
    declaration = body[body.index("const bool hoist_block =") :].split(";", 1)[0]
    assert declaration.split("=", 1)[1].strip() == "false"
    # The row-group hoist of the signed-INT8 path is not part of V4.1's FP8
    # kernels and stays as it is.
    assert body.count("k == SplitK * 128") == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
