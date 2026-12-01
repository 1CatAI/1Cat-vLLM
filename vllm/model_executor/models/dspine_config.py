# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normalize Tencent DSpine draft checkpoints onto the DFlash2 selector contract.

DSpine (https://arxiv.org/abs/2609.36173) drafts a block in parallel and scores
adjacent candidate transitions with an exact last-write refinement. Its
transition lattice has the DFlash2 selector layout, so the checkpoint is served
by the existing DFlash2 selector engine. The engine is chosen from
``dflash_config.selector_top_k`` before the draft model is built, so the
checkpoint's own settings are translated here, at config time.
"""

from collections.abc import Mapping
from typing import Any

DSPINE_ARCHITECTURE = "DSpineDraftModel"


def is_dspine_config(config: Any) -> bool:
    return DSPINE_ARCHITECTURE in (getattr(config, "architectures", None) or [])


def normalize_dspine_config(config: Any) -> None:
    """Validate a DSpine checkpoint config and fill the DFlash2 selector keys.

    Idempotent. Raises ValueError for DSpine variants whose bridge semantics
    the implementation does not reproduce (non-causal or terminal bridges,
    non-independent writes, other second-pass modes).
    """
    draft = getattr(config, "dflash_config", None)
    if not isinstance(draft, Mapping):
        raise ValueError("DSpine checkpoints must declare dflash_config.")
    draft = dict(draft)
    if draft.get("dspine_normalized"):
        return
    bridge = draft.get("selected_prefix_code_bridge")
    if not isinstance(bridge, Mapping):
        raise ValueError("DSpine requires dflash_config.selected_prefix_code_bridge.")
    num_layers = int(config.num_hidden_layers)
    expected = {
        "draft_block_causal": True,
        "selected_prefix_terminal": False,
        "selected_prefix_feature_writes": True,
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_layers": list(range(1, num_layers + 1)),
    }
    mismatched = sorted(k for k, v in expected.items() if draft.get(k) != v)
    if (
        getattr(config, "is_causal", True) is False
        or mismatched
        or draft.get("selected_prefix_feature_next_token_rows", False)
        or draft.get("selected_prefix_feature_reliability") is not None
    ):
        raise ValueError(
            "DSpine requires causal, independent writes at every draft layer; "
            f"unsupported settings: {mismatched or 'is_causal/next_token_rows'}."
        )
    second = getattr(config, "code_bridge_second_pass", None) or {}
    refine = draft.get("selected_prefix_last_write_refine") or {}
    if (
        second.get("mode") != "serial_table"
        or second.get("first_exact") != num_layers - 1
        or refine.get("kind") != "exact_sender"
        or second.get("head_topk") != refine.get("head_topk")
    ):
        raise ValueError(
            "DSpine requires serial exact-sender last-write refinement with a "
            "matching head_topk."
        )
    block_size = int(draft.get("block_size", getattr(config, "block_size", 0)) or 0)
    if block_size < 2:
        raise ValueError("DSpine requires a trained block_size of at least 2.")
    top_k = int(second["head_topk"])
    draft.update(
        # The trained block; served blocks may be narrower (see qwen3_dspine).
        block_size=block_size,
        # Selects the DFlash2 selector engine and sizes its lattice.
        selector_top_k=top_k,
        transition_top_k=top_k,
        transfer_dim=int(bridge["code_size"]),
        message_dim=int(bridge["rank"]),
        transfer_space_eps=float(bridge.get("eps", 1e-6)),
        causal=True,
        sample_from_anchor=False,
        dspine_normalized=True,
    )
    config.dflash_config = draft
