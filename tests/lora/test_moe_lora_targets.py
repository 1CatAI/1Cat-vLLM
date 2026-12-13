# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.layer import lora_targets_experts


@pytest.mark.parametrize(
    ("target_modules", "expected"),
    [
        (None, True),
        ([], True),
        (["experts"], True),
        (["mlp.experts", "q_proj"], True),
        (["q_proj", "o_proj", "gate_proj", "down_proj", "lm_head"], False),
    ],
)
def test_lora_targets_experts(target_modules, expected):
    lora_config = SimpleNamespace(target_modules=target_modules)
    assert lora_targets_experts(lora_config) is expected


def test_lora_disabled():
    assert lora_targets_experts(None) is False
