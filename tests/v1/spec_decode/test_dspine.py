# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for the DSpine draft served by the DFlash2 selector engine.

The reference math is the upstream vLLM implementation (vllm-project/vllm#67094)
in FP32. The 1Cat port keeps an FP32 residual stream with BF16 rounding points;
rounding is disabled here so the comparison isolates the algebra, including the
unit-RMS shortcut used to pass the final pre-injection state through FP16.
"""

import copy
import math
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

import vllm.model_executor.models.qwen3_dspine as dspine
from vllm.model_executor.models.dspine_config import (
    is_dspine_config,
    normalize_dspine_config,
)
from vllm.transformers_utils.configs.eagle import EAGLEConfig
from vllm.v1.worker.gpu.spec_decode.dflash2 import uses_dflash_selector_engine

# Trimmed from tencent/Qwen3.8-27B-DSpine-b16 config.json (revision 260a6c2).
TENCENT_CONFIG = {
    "architectures": ["DSpineDraftModel"],
    "block_size": 16,
    "is_causal": True,
    "num_hidden_layers": 5,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "code_bridge_second_pass": {
        "first_exact": 4,
        "head_topk": 16,
        "mode": "serial_table",
    },
    "dflash_config": {
        "draft_block_causal": True,
        "mask_token_id": 127,
        "selected_prefix_code_bridge": {
            "code_size": 1024,
            "eps": 1e-06,
            "kappa": 10.0,
            "rank": 512,
        },
        "selected_prefix_decode_mode": "serial",
        "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_writes": True,
        "selected_prefix_last_write_refine": {
            "head_topk": 16,
            "kind": "exact_sender",
            "version": 1,
            "weight": 1.0,
        },
        "selected_prefix_terminal": False,
        "target_layer_ids": [1, 16, 31, 46, 61],
    },
}


def _config(**overrides):
    raw = copy.deepcopy(TENCENT_CONFIG)
    for key, value in overrides.items():
        if key.startswith("dflash_config."):
            raw["dflash_config"][key.split(".", 1)[1]] = value
        else:
            raw[key] = value
    config = Qwen3Config(**{k: v for k, v in raw.items() if k != "dflash_config"})
    config.dflash_config = raw["dflash_config"]
    return config


def test_normalize_maps_checkpoint_settings():
    config = _config()
    assert is_dspine_config(config)
    normalize_dspine_config(config)
    draft = config.dflash_config
    assert draft["block_size"] == 16
    assert draft["selector_top_k"] == draft["transition_top_k"] == 16
    assert draft["transfer_dim"] == 1024
    assert draft["message_dim"] == 512
    assert draft["causal"] is True
    assert draft["sample_from_anchor"] is False
    before = dict(draft)
    normalize_dspine_config(config)
    assert config.dflash_config == before


@pytest.mark.parametrize(
    "override",
    [
        {"is_causal": False},
        {"dflash_config.selected_prefix_terminal": True},
        {"dflash_config.selected_prefix_feature_write_mode": "shared"},
        {"dflash_config.selected_prefix_feature_layers": [1, 2, 3]},
        {"code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "x"}},
        {
            "code_bridge_second_pass": {
                "first_exact": 3,
                "head_topk": 16,
                "mode": "serial_table",
            }
        },
    ],
)
def test_normalize_rejects_unsupported_variants(override):
    with pytest.raises(ValueError):
        normalize_dspine_config(_config(**override))


def test_eagle_config_keeps_architecture_and_selects_selector_engine():
    eagle = EAGLEConfig(_config(), method="dflash", model_type="eagle")
    assert eagle.architectures == ["DSpineDraftModel"]
    assert eagle.model.dflash_config["selector_top_k"] == 16
    vllm_config = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(
            method="dflash",
            draft_model_config=types.SimpleNamespace(hf_config=eagle.model),
        )
    )
    assert uses_dflash_selector_engine(vllm_config)


def _bridge_weights(num_layers=5, hidden=8, transfer=4, message=3, vocab=6):
    prefix = "selected_prefix_bridge."
    one = torch.tensor(1)
    return [
        ("layers.0.input_layernorm.weight", torch.ones(hidden)),
        ("draft_block_causal_version", one),
        ("last_write_refine_version", one),
        (prefix + "independent_write_version", one),
        (prefix + "terminal_disabled_version", one),
        (prefix + "out.weight", torch.zeros(transfer, message)),
        (prefix + "codebook", torch.randn(vocab, transfer)),
        (prefix + "read_weight", torch.randn(transfer, hidden)),
        (prefix + "early_read_weights", torch.randn(num_layers - 1, transfer, hidden)),
        (prefix + "feature_write_weights", torch.randn(num_layers, hidden, message)),
        (prefix + "gate.weight", torch.randn(message, transfer)),
        (prefix + "gate.bias", torch.randn(message)),
        (prefix + "predecessor_gate.weight", torch.randn(message, transfer)),
        (prefix + "prev.weight", torch.randn(message, transfer)),
    ]


def test_bridge_weight_mapping():
    weights = _bridge_weights()
    mapped = dict(dspine.map_dspine_bridge_weights(weights, 5))
    source = dict(weights)
    stack = source["selected_prefix_bridge.early_read_weights"]
    for i in range(4):
        assert torch.equal(mapped[f"injection.readouts.{i}.weight"], stack[i])
    assert torch.equal(
        mapped["injection.readouts.4.weight"],
        source["selected_prefix_bridge.read_weight"],
    )
    writes = source["selected_prefix_bridge.feature_write_weights"]
    for i in range(5):
        assert torch.equal(mapped[f"injection.writes.{i}.weight"], writes[i])
    assert "transfer_codebook" in mapped
    assert "injection.gate_bias" in mapped
    assert "layers.0.input_layernorm.weight" in mapped
    assert not any("version" in name or "out.weight" in name for name in mapped)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda w: w.__setitem__("last_write_refine_version", torch.tensor(2)),
        lambda w: w.__setitem__("selected_prefix_bridge.out.weight", torch.ones(4, 3)),
        lambda w: w.pop("selected_prefix_bridge.terminal_disabled_version"),
        lambda w: w.__setitem__("selected_prefix_bridge.mystery", torch.ones(1)),
    ],
)
def test_bridge_weight_mapping_rejects_bad_checkpoints(mutate):
    weights = dict(_bridge_weights())
    mutate(weights)
    with pytest.raises(ValueError):
        dspine.map_dspine_bridge_weights(list(weights.items()), 5)


# ---- numerical equivalence against the upstream FP32 reference ----


class _Linear(nn.Linear):
    def __init__(
        self,
        i,
        o,
        bias=False,
        params_dtype=None,
        quant_config=None,
        prefix="",
        return_bias=False,
    ):
        super().__init__(i, o, bias=False, dtype=params_dtype)


def _reference_rms(states):
    return (
        states.float()
        .square()
        .mean(-1, keepdim=True)
        .clamp_min(torch.finfo(torch.float32).tiny)
        .sqrt()
    )


class _Reference:
    """Upstream AdjacentCausalInjection / _score_transitions in FP32."""

    def __init__(self, inj):
        self.inj = inj
        self.d = inj.transfer_dim
        self.eps = inj.eps

    def project(self, i, h):
        n = h.float() / (_reference_rms(h) + self.eps)
        p = F.linear(n, self.inj.readouts[i].weight)
        return math.sqrt(self.d) * p / (p.norm(dim=-1, keepdim=True) + self.eps)

    def write(self, i, rs, rf, pf):
        inj = self.inj
        gate = torch.sigmoid(
            F.linear(rf, inj.receiver_gate.weight)
            + F.linear(pf, inj.predecessor_gate.weight)
            + inj.gate_bias
        )
        update = F.linear(gate * F.linear(pf, inj.message.weight), inj.writes[i].weight)
        return rs.float() + _reference_rms(rs) * update

    def inject(self, i, x, anchor):
        b = x.reshape(-1, self.inj.block_size, self.inj.hidden_size)
        f = self.project(i, b)
        pred = torch.cat((anchor[:, None, :], f[:, 1:-1]), dim=1)
        succ = self.write(i, b[:, 1:], f[:, 1:], pred)
        return torch.cat((b[:, :1], succ), dim=1).reshape_as(x)

    def scores(self, norm_w, norm_eps, head_w, codebook, cand, final_pre, anchors):
        k = cand.shape[-1]
        last = self.inj.num_layers - 1
        pred_ids = torch.cat((anchors[:, None, None].expand(-1, 1, k), cand[:, :-1]), 1)
        rf = self.project(last, final_pre)
        exact = codebook[pred_ids].float() * math.sqrt(self.d)
        refined = self.write(last, final_pre[:, :, None, :], rf[:, :, None, :], exact)
        normed = (
            refined
            / (refined.square().mean(-1, keepdim=True) + norm_eps).sqrt()
            * norm_w
        )
        return torch.einsum("bnkh,bnjh->bnkj", normed, head_w[cand].float())


@pytest.fixture
def fp32_injection(monkeypatch):
    monkeypatch.setattr(dspine, "ReplicatedLinear", _Linear)
    monkeypatch.setattr(dspine, "_bf16_round", lambda x: x)
    torch.manual_seed(0)
    inj = dspine.AdjacentCausalInjection(
        hidden_size=64,
        transfer_dim=16,
        message_dim=8,
        num_layers=3,
        block_size=8,
        params_dtype=torch.float32,
        eps=1e-6,
        prefix="injection",
    )
    for p in inj.parameters():
        p.data.normal_(0, 0.2)
    return inj


def test_injection_matches_reference(fp32_injection):
    ref = _Reference(fp32_injection)
    states = torch.randn(3 * 8, 64) * 300  # large residual stream magnitude
    anchors = torch.randn(3, 16)
    expected = ref.inject(1, states, anchors)
    actual = fp32_injection(1, states, anchors)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-3)


def _scorer(inj, head_w, codebook, norm_w, tp=None):
    lm = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=head_w, tp_size=1),
        model=types.SimpleNamespace(
            config=types.SimpleNamespace(hidden_size=inj.hidden_size),
            injection=inj,
            transfer_codebook=codebook,
            norm=types.SimpleNamespace(weight=norm_w, variance_epsilon=1e-6),
        ),
    )
    if tp is not None:
        start, end = tp
        lm.lm_head = types.SimpleNamespace(
            weight=head_w[start:end],
            tp_size=2,
            shard_indices=types.SimpleNamespace(
                org_vocab_start_index=start, org_vocab_end_index=end
            ),
        )
    return dspine._TransitionScorer(lm, top_k=4)


def test_transition_scores_match_reference_from_unit_rms_state(
    fp32_injection, monkeypatch
):
    torch.manual_seed(1)
    vocab, k, reqs, steps = 50, 4, 3, 7
    codebook = torch.randn(vocab, 16) * 0.05
    head_w = torch.randn(vocab, 64)
    norm_w = torch.rand(64) + 0.5
    cand = torch.randint(0, vocab, (reqs, steps, k))
    anchors = torch.randint(0, vocab, (reqs,))
    final_pre = torch.randn(reqs, steps, 64) * 300
    expected = _Reference(fp32_injection).scores(
        norm_w, 1e-6, head_w, codebook, cand, final_pre, anchors
    )

    unit = final_pre / dspine._rms(final_pre)
    hidden = torch.cat((torch.zeros_like(unit), unit), dim=-1)
    fp32_injection._refine_weights = None
    actual = _scorer(fp32_injection, head_w, codebook, norm_w)(
        cand, None, hidden, anchors
    )
    assert actual.shape == (reqs, steps, k, k)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-3)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))

    # TP2 vocabulary shards sum (all-reduce) to the unsharded scores.
    monkeypatch.setattr(dspine, "tensor_model_parallel_all_reduce", lambda t: t)
    half = vocab // 2
    shards = [
        _scorer(fp32_injection, head_w, codebook, norm_w, tp=bounds)(
            cand, None, hidden, anchors
        )
        for bounds in ((0, half), (half, vocab))
    ]
    torch.testing.assert_close(shards[0] + shards[1], actual)
