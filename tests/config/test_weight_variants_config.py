# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for --weight-variants configuration, CLI parsing and admission."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm.config.model import ModelConfig
from vllm.config.vllm import VllmConfig
from vllm.config.weight_variants import (
    ADAPTER_CONFIG_FILE,
    ADAPTER_WEIGHTS_FILE,
    load_adapter_config,
    lora_scale,
    parse_weight_variant_items,
    validate_weight_variants,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _make_adapter(tmp_path: Path, name: str = "adapter", **overrides) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "bias": "none",
        **overrides,
    }
    (d / ADAPTER_CONFIG_FILE).write_text(json.dumps(cfg))
    (d / ADAPTER_WEIGHTS_FILE).write_bytes(b"")
    return d


def test_parse_weight_variant_items_formats_and_duplicates() -> None:
    parsed = parse_weight_variant_items(
        [
            "a=/tmp/a",
            '{"b": "/tmp/b", "c": "/tmp/c"}',
            "  ",
        ]
    )
    assert list(parsed.items()) == [
        ("a", "/tmp/a"),
        ("b", "/tmp/b"),
        ("c", "/tmp/c"),
    ]

    with pytest.raises(ValueError, match="more than once"):
        parse_weight_variant_items(["a=/tmp/1", "a=/tmp/2"])

    with pytest.raises(ValueError, match="more than once"):
        parse_weight_variant_items(['{"a": "/tmp/1", "a": "/tmp/2"}'])

    with pytest.raises(ValueError, match="neither a JSON object"):
        parse_weight_variant_items(["not-a-pair"])


def test_load_adapter_config_validation(tmp_path: Path) -> None:
    good = _make_adapter(tmp_path, "good", r=16, lora_alpha=32)
    cfg = load_adapter_config(str(good))
    assert lora_scale(cfg) == pytest.approx(2.0)

    rs = _make_adapter(tmp_path, "rs", r=16, lora_alpha=32, use_rslora=True)
    assert lora_scale(load_adapter_config(str(rs))) == pytest.approx(32 / math.sqrt(16))

    missing_weights = _make_adapter(tmp_path, "noweights")
    (missing_weights / ADAPTER_WEIGHTS_FILE).unlink()
    with pytest.raises(ValueError, match=ADAPTER_WEIGHTS_FILE):
        load_adapter_config(str(missing_weights))

    for bad_name, kw in [
        ("dora", {"use_dora": True}),
        ("bias", {"bias": "lora_only"}),
        ("rank_pattern", {"rank_pattern": {"q_proj": 8}}),
        ("alpha_pattern", {"alpha_pattern": {"q_proj": 16}}),
        ("modules_to_save", {"modules_to_save": ["lm_head"]}),
        ("fan_in_fan_out", {"fan_in_fan_out": True}),
        ("lora_bias", {"lora_bias": True}),
        ("target_parameters", {"target_parameters": ["gate_up_proj"]}),
        ("adalora", {"peft_type": "ADALORA"}),
    ]:
        bad = _make_adapter(tmp_path, bad_name, **kw)
        with pytest.raises(ValueError, match="only plain LoRA"):
            load_adapter_config(str(bad))

    zero_r = _make_adapter(tmp_path, "zero_r", r=0)
    with pytest.raises(ValueError, match="positive"):
        load_adapter_config(str(zero_r))


def test_validate_weight_variants_names_and_collisions(tmp_path: Path) -> None:
    a = _make_adapter(tmp_path, "a")
    b = _make_adapter(tmp_path, "b")
    validated = validate_weight_variants(
        {"v1": str(a), "v2": str(b)},
        reserved_names=["base-model", "/models/base"],
    )
    assert list(validated.keys()) == ["v1", "v2"]

    with pytest.raises(ValueError, match="collides"):
        validate_weight_variants({"base-model": str(a)}, reserved_names=["base-model"])

    for bad_name in ("", "   ", " v1", "v1 "):
        with pytest.raises(ValueError, match="invalid weight variant name"):
            validate_weight_variants({bad_name: str(a)}, reserved_names=[])


def test_cli_parses_weight_variants() -> None:
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)

    ns = parser.parse_args(
        [
            "--model",
            "dummy",
            "--weight-variants",
            "v1=/tmp/a",
            '{"v2": "/tmp/b"}',
            "--weight-variant-turn-steps",
            "16",
        ]
    )
    assert list(ns.weight_variants.items()) == [("v1", "/tmp/a"), ("v2", "/tmp/b")]
    assert ns.weight_variant_turn_steps == 16

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--model",
                "dummy",
                "--weight-variants",
                "v1=/tmp/a",
                "--weight-variants",
                "v1=/tmp/b",
            ]
        )


def test_verify_weight_variant_support_and_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok_cfg = SimpleNamespace(architecture="Qwen4ExpForConditionalGeneration")
    ModelConfig._verify_weight_variant_support(ok_cfg)

    bad_cfg = SimpleNamespace(architecture="LlamaForCausalLM")
    with pytest.raises(ValueError, match="not supported for LlamaForCausalLM"):
        ModelConfig._verify_weight_variant_support(bad_cfg)

    fake_cuda = SimpleNamespace(is_cuda=lambda: True)
    monkeypatch.setattr("vllm.platforms.current_platform", fake_cuda)

    def _vllm_cfg(**kw):
        defaults = dict(
            lora_config=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            use_v2_model_runner=True,
        )
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    # Supported combination passes.
    VllmConfig._verify_weight_variants_compat(_vllm_cfg())

    with pytest.raises(ValueError, match="--enable-lora"):
        VllmConfig._verify_weight_variants_compat(_vllm_cfg(lora_config=object()))

    with pytest.raises(ValueError, match="pipeline parallelism"):
        VllmConfig._verify_weight_variants_compat(
            _vllm_cfg(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
        )

    with pytest.raises(ValueError, match="Model Runner V1"):
        VllmConfig._verify_weight_variants_compat(_vllm_cfg(use_v2_model_runner=False))

    monkeypatch.setattr(
        "vllm.platforms.current_platform", SimpleNamespace(is_cuda=lambda: False)
    )
    with pytest.raises(ValueError, match="non-CUDA"):
        VllmConfig._verify_weight_variants_compat(_vllm_cfg())
