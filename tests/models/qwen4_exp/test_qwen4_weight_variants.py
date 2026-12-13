# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Qwen4Exp weight-variant adapter loading, fix-ups and buffer guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm.config.weight_variants import ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE
from vllm.models.qwen4_exp.nvidia.weight_variants import (
    Qwen4ExpWeightVariantManager,
    _Derived,
    _Merge,
    load_adapter,
)


def _write_adapter(
    tmp_path: Path,
    name: str,
    tensors: dict[str, torch.Tensor],
    *,
    r: int = 4,
    alpha: int = 8,
) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"peft_type": "LORA", "r": r, "lora_alpha": alpha, "bias": "none"}
    (d / ADAPTER_CONFIG_FILE).write_text(json.dumps(cfg))
    save_file(tensors, str(d / ADAPTER_WEIGHTS_FILE))
    return d


def test_load_adapter_maps_decoder_layers_and_rejects_bad_keys(tmp_path: Path) -> None:
    a = torch.randn(4, 16, dtype=torch.float16)
    b = torch.randn(32, 4, dtype=torch.float16)
    prefix = "base_model.model.language_model.layers.3.self_attn.q_proj"
    good = _write_adapter(
        tmp_path,
        "good",
        {
            f"{prefix}.lora_A.weight": a,
            f"{prefix}.lora_B.weight": b,
        },
        r=4,
        alpha=12,
    )
    pairs, scale = load_adapter(str(good))
    assert scale == pytest.approx(3.0)
    assert set(pairs.keys()) == {(3, "self_attn.q_proj")}
    assert torch.equal(pairs[(3, "self_attn.q_proj")]["A"], a)
    assert torch.equal(pairs[(3, "self_attn.q_proj")]["B"], b)

    # Reject MTP targets.
    mtp = _write_adapter(
        tmp_path,
        "mtp",
        {
            "base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.mtp.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
    )
    with pytest.raises(ValueError, match="unsupported target"):
        load_adapter(str(mtp))

    # Reject visual targets.
    vis = _write_adapter(
        tmp_path,
        "vis",
        {
            "base_model.model.visual.layers.0.q_proj.lora_A.weight": a,
            "base_model.model.visual.layers.0.q_proj.lora_B.weight": b,
        },
    )
    with pytest.raises(ValueError, match="unsupported target"):
        load_adapter(str(vis))

    # Reject non-layer targets (e.g. lm_head).
    lm = _write_adapter(
        tmp_path,
        "lm",
        {
            "base_model.model.lm_head.lora_A.weight": a,
            "base_model.model.lm_head.lora_B.weight": b,
        },
    )
    with pytest.raises(ValueError, match="cannot map"):
        load_adapter(str(lm))

    # Reject unpaired A/B.
    unpaired = _write_adapter(
        tmp_path,
        "unpaired",
        {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a},
    )
    with pytest.raises(ValueError, match="lacks lora_A or lora_B"):
        load_adapter(str(unpaired))

    # Reject inconsistent inner rank.
    bad_shape = _write_adapter(
        tmp_path,
        "bad_shape",
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
                32, 8, dtype=torch.float16
            ),
        },
    )
    with pytest.raises(ValueError, match="inconsistent LoRA shapes"):
        load_adapter(str(bad_shape))


def test_merge_unmerge_round_trip_is_bit_exact() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 64, dtype=torch.float16)
    base = w.clone()
    b = (torch.randn(64, 8, dtype=torch.float16) * 0.25).contiguous()
    a = (torch.randn(8, 64, dtype=torch.float16) * 0.25).contiguous()

    merge = _Merge("test.w", w, b, a)
    merge.record_fixups()
    assert torch.equal(w.view(torch.int16), base.view(torch.int16))

    for _ in range(3):
        merge.merge()
        assert not torch.equal(w.view(torch.int16), base.view(torch.int16))
        merge.unmerge()
        assert torch.equal(w.view(torch.int16), base.view(torch.int16))


def test_derived_updates_all_aliases_and_matches() -> None:
    src = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    t1 = torch.zeros_like(src)
    t2 = torch.zeros_like(src)
    d = _Derived("pair", lambda: (src * 2,), ((t1, t2),))
    assert not d.matches()
    d.apply()
    assert d.matches()
    assert torch.equal(t1, src * 2)
    assert torch.equal(t2, src * 2)


def test_check_buffers_rejects_unknown_derived_state() -> None:
    mod = torch.nn.Module()
    mod.register_buffer("_sm70_qwen4_out_qpn8_codes", torch.zeros(4, dtype=torch.uint8))
    Qwen4ExpWeightVariantManager._check_buffers("out", "layers.0.o_proj", mod)

    mod.register_buffer("_unexpected_cache", torch.zeros(4))
    with pytest.raises(RuntimeError, match="unhandled derived buffers"):
        Qwen4ExpWeightVariantManager._check_buffers("out", "layers.0.o_proj", mod)

    mod2 = torch.nn.Module()
    mod2.private_copy = torch.zeros(4)
    with pytest.raises(RuntimeError, match="unhandled tensor attributes"):
        Qwen4ExpWeightVariantManager._check_buffers("down", "layers.0.down_proj", mod2)
