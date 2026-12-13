# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parsing and validation of ``ModelConfig.weight_variants``.

A weight variant is a plain PEFT LoRA adapter served under its own model name.
Requests whose ``model`` is the variant name run with the adapter merged into
the model weights; every other request runs on the base weights. The runtime
pieces live in :mod:`vllm.v1.weight_variants`; the merge itself is owned by the
model (see ``VerifyAndUpdateConfig.weight_variant_manager``).

This module is import-light (no torch) so configuration and the CLI can use it.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from typing import Any

ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"weight variant {key!r} is given more than once")
        result[key] = value
    return result


def parse_weight_variant_items(values: Iterable[str]) -> dict[str, str]:
    """Parse ``--weight-variants`` values.

    Each value is either a JSON object ``{"name": "/adapter/dir", ...}`` or a
    ``name=/adapter/dir`` item. Items are merged in order; a name given twice is
    an error rather than a silent override.
    """
    variants: dict[str, str] = {}
    for raw in values:
        text = raw.strip()
        if not text:
            continue
        if text.startswith("{"):
            data = json.loads(text, object_pairs_hook=_no_duplicate_keys)
            if not isinstance(data, dict):
                raise ValueError("--weight-variants JSON must be an object")
            items = list(data.items())
        else:
            name, sep, path = text.partition("=")
            if not sep:
                raise ValueError(
                    f"--weight-variants item {raw!r} is neither a JSON object "
                    "nor name=/path/to/adapter"
                )
            items = [(name.strip(), path.strip())]
        for name, path in items:
            if name in variants:
                raise ValueError(f"weight variant {name!r} is given more than once")
            variants[name] = path
    return variants


def lora_scale(adapter_config: Mapping[str, Any]) -> float:
    """The PEFT scaling applied to ``B @ A`` (``alpha / r``, or rsLoRA)."""
    rank = int(adapter_config["r"])
    alpha = float(adapter_config["lora_alpha"])
    return alpha / (math.sqrt(rank) if adapter_config.get("use_rslora") else rank)


def load_adapter_config(path: str) -> dict[str, Any]:
    """Read and check the PEFT config of an adapter directory.

    Only plain LoRA on dense linear weights can be merged exactly into the
    served weights; everything else is rejected here, at startup.
    """
    config_path = os.path.join(path, ADAPTER_CONFIG_FILE)
    if not os.path.isfile(config_path):
        raise ValueError(f"{path}: {ADAPTER_CONFIG_FILE} not found")
    if not os.path.isfile(os.path.join(path, ADAPTER_WEIGHTS_FILE)):
        raise ValueError(f"{path}: {ADAPTER_WEIGHTS_FILE} not found")
    with open(config_path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path}: expected a JSON object")
    unsupported = []
    if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
        unsupported.append(f"peft_type={cfg.get('peft_type')}")
    for key in ("use_dora", "fan_in_fan_out", "lora_bias"):
        if cfg.get(key):
            unsupported.append(key)
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save"):
        if cfg.get(key):
            unsupported.append(key)
    if cfg.get("target_parameters"):
        unsupported.append("target_parameters")
    if cfg.get("bias", "none") != "none":
        unsupported.append(f"bias={cfg.get('bias')}")
    if unsupported:
        raise ValueError(
            f"{path}: only plain LoRA adapters are supported "
            f"(unsupported: {', '.join(unsupported)})"
        )
    try:
        rank = int(cfg["r"])
        float(cfg["lora_alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}: adapter config needs integer r and lora_alpha"
        ) from exc
    if rank <= 0:
        raise ValueError(f"{path}: adapter rank must be positive, got {rank}")
    return cfg


def validate_weight_variants(
    variants: Mapping[str, str],
    reserved_names: Iterable[str],
) -> dict[str, str]:
    """Check names and adapter directories; return a plain ordered dict.

    The order defines the variant ids (``1..N``; 0 is the base weights).
    ``reserved_names`` are the served model names and the model path, which
    must keep meaning the base weights.
    """
    if not isinstance(variants, Mapping):
        raise ValueError(
            "weight_variants must map variant names to adapter directories, "
            f"got {type(variants).__name__}"
        )
    reserved = {name for name in reserved_names if name}
    result: dict[str, str] = {}
    for name, path in variants.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(f"invalid weight variant name {name!r}")
        if name in reserved:
            raise ValueError(
                f"weight variant {name!r} collides with a served model name; "
                "variant names are added to the served names automatically"
            )
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"weight variant {name!r} needs an adapter directory")
        path = os.path.expanduser(path.strip())
        load_adapter_config(path)
        result[name] = path
    return result
