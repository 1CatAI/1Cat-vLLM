# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight variants for Qwen4Exp on CUDA: merge LoRA adapters in place.

Before a step whose variant differs from the resident one, each worker merges
the LoRA delta into the dense FP16 weights of its tensor-parallel shard
(``W += s * B @ A``) and re-derives the SM70 buffers computed from those
weights at load time (row-group INT8 QPN8 codes/scales of the GDN/QSA input
and output projections, the packed shared-expert gate/up planes). All fused
kernels and captured CUDA graphs keep reading the same addresses, so base
steps run the original code and variant steps run at the same speed.

Switching back subtracts the same delta and applies a sparse fix-up list
recorded at startup, which restores the base weights bit-exactly; a checksum
verifies every restore and falls back to a host copy if it differs. Startup
compares sampled live shards with the checkpoint under the assumed sharding,
then runs one merge/unmerge round trip per variant; any mismatch fails
startup.

Covered targets: attention ``q/k/v/o_proj``, GDN ``in_proj_qkv``/``in_proj_z``/
``out_proj`` and the shared expert ``gate/up/down_proj`` of the decoder layers.
Routed experts, MTP, vision and ``lm_head`` targets are rejected.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import Any

import torch

from vllm.config.weight_variants import (
    ADAPTER_WEIGHTS_FILE,
    load_adapter_config,
    lora_scale,
)
from vllm.logger import init_logger
from vllm.v1.weight_variants import variant_name

logger = init_logger(__name__)

_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")

AdapterPairs = dict[tuple[int, str], dict[str, torch.Tensor]]


def load_adapter(path: str) -> tuple[AdapterPairs, float]:
    """Load a PEFT LoRA adapter as ``{(layer, module): {"A", "B"}}`` and its scale."""
    from safetensors.torch import load_file

    cfg = load_adapter_config(path)
    scale = lora_scale(cfg)
    state = load_file(os.path.join(path, ADAPTER_WEIGHTS_FILE), device="cpu")
    pairs: AdapterPairs = {}
    for key, tensor in state.items():
        if key.endswith(".lora_A.weight"):
            kind, module = "A", key[: -len(".lora_A.weight")]
        elif key.endswith(".lora_B.weight"):
            kind, module = "B", key[: -len(".lora_B.weight")]
        else:
            raise ValueError(f"{path}: unexpected tensor {key}")
        if ".mtp" in module or "visual" in module:
            raise ValueError(f"{path}: unsupported target {module}")
        match = _LAYER_KEY.search(module)
        if match is None:
            raise ValueError(f"{path}: cannot map {key} to a decoder layer")
        pairs.setdefault((int(match.group(1)), match.group(2)), {})[kind] = tensor
    for (layer, module), ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"{path}: layers.{layer}.{module} lacks lora_A or lora_B")
        a, b = ab["A"], ab["B"]
        if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(
                f"{path}: layers.{layer}.{module} has inconsistent LoRA shapes "
                f"A{tuple(a.shape)} B{tuple(b.shape)}"
            )
    return pairs, scale


class _Merge:
    """``w += b @ a`` on a row block of a dense FP16 weight (b is pre-scaled)."""

    __slots__ = ("name", "w", "b", "a", "fix_idx", "fix_val")

    def __init__(self, name: str, w: torch.Tensor, b: torch.Tensor, a: torch.Tensor):
        self.name = name
        self.w = w
        self.b = b
        self.a = a
        self.fix_idx: torch.Tensor | None = None
        self.fix_val: torch.Tensor | None = None

    def merge(self) -> None:
        self.w.addmm_(self.b, self.a)

    def unmerge(self) -> None:
        self.w.addmm_(self.b, self.a, alpha=-1.0)
        if self.fix_idx is not None and self.fix_idx.numel():
            self.w.view(-1).index_put_((self.fix_idx,), self.fix_val)

    def record_fixups(self) -> None:
        """Remember the elements a merge/unmerge round trip does not restore."""
        w = self.w
        saved = w.clone()
        try:
            self.merge()
            self.w.addmm_(self.b, self.a, alpha=-1.0)
            bad = (w.view(torch.int16) != saved.view(torch.int16)).view(-1)
            idx = bad.nonzero().view(-1)
            self.fix_idx = idx
            self.fix_val = saved.view(-1)[idx].clone()
        finally:
            w.copy_(saved)


def _decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpDecoderLayer

    best: list[torch.nn.Module] = []
    for name, module in model.named_modules():
        if not name.endswith("layers") or "mtp" in name:
            continue
        if not isinstance(module, torch.nn.ModuleList):
            continue
        layers = [m for m in module if isinstance(m, Qwen4ExpDecoderLayer)]
        if len(layers) > len(best):
            best = layers
    return best


def _row_qpn8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.sm70_online_qpn8 import (
        prepare_row_group_int8_qpn8_weight,
    )

    return prepare_row_group_int8_qpn8_weight(weight)


class _Derived:
    """A buffer group recomputed from dense weights after they change."""

    __slots__ = ("name", "compute", "outputs")

    def __init__(
        self,
        name: str,
        compute: Callable[[], tuple[torch.Tensor, ...]],
        outputs: tuple[tuple[torch.Tensor, ...], ...],
    ):
        self.name = name
        self.compute = compute
        # Each result of ``compute`` is copied into every tensor of its group.
        self.outputs = outputs

    def apply(self) -> None:
        results = self.compute()
        for result, targets in zip(results, self.outputs):
            for target in targets:
                target.copy_(result)

    def matches(self) -> bool:
        results = self.compute()
        return all(
            all(
                target.shape == result.shape
                and target.dtype == result.dtype
                and torch.equal(target, result)
                for target in targets
            )
            for result, targets in zip(results, self.outputs)
        )


# Buffers a projection may carry; anything else is an unknown derived copy
# of the weight that a merge would leave stale, so startup refuses it.
_ALLOWED_BUFFERS = {
    "qkvz": {"_sm70_qwen38_gdn_packed"},
    "ba": {"_sm70_qwen38_gdn_packed"},
    "qkv": {"_sm70_qwen38_qsa_packed"},
    "idx": {"_sm70_qwen38_qsa_packed"},
    "out": {"_sm70_qwen4_out_qpn8_codes", "_sm70_qwen4_out_qpn8_scales"},
    "gate_up": {"_sm70_mtp_shared_packed"},
    "down": set(),
}


class Qwen4ExpWeightVariantManager:
    """Merges the configured adapters into one TP rank's Qwen4Exp weights."""

    def __init__(self, model: torch.nn.Module, vllm_config: Any, device: torch.device):
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        self.model = model
        self.vllm_config = vllm_config
        self.device = device
        self.spec: dict[str, str] = dict(vllm_config.model_config.weight_variants)
        self.names = list(self.spec)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.current = 0
        self.layers: dict[int, torch.nn.Module] = {}
        self.merges: dict[int, list[_Merge]] = {}
        self.derived: list[_Derived] = []
        self.weights: dict[str, torch.Tensor] = {}  # every dense weight a merge touches
        self.base_sums: dict[str, torch.Tensor] = {}
        self.host_backup: dict[str, torch.Tensor] = {}
        self.switches = 0
        self.switch_ms = 0.0

    def _name(self, variant_id: int) -> str:
        return variant_name(self.names, variant_id)

    # ----------------------------------------------------------------- build
    def build(self) -> None:
        start = time.perf_counter()
        layers = _decoder_layers(self.model)
        if not layers:
            raise RuntimeError("no Qwen4Exp decoder layers found in the loaded model")
        if not layers[0].attn_hyper_connection.hc_norm.weight.is_cuda:
            raise RuntimeError("decoder weights are not on CUDA")
        self.layers = {int(layer.layer_idx): layer for layer in layers}
        self._register_derived()
        self._selftest_checkpoint()
        for name, w in self.weights.items():
            self.base_sums[name] = self._checksum(w)
            self.host_backup[name] = w.detach().to("cpu", copy=True)
        for variant_id, name in enumerate(self.names, start=1):
            self.merges[variant_id] = self._build_variant(name, self.spec[name])
        # One full round trip per variant must give back the base weights and
        # every derived buffer bit for bit before the server takes traffic.
        for variant_id in self.merges:
            self.set_variant(variant_id)
            self.set_variant(0, verify=False)
            bad = self._mismatched_weights()
            if bad:
                raise RuntimeError(
                    f"round trip of {self._name(variant_id)} changed {bad[:3]}"
                )
        stale = [d.name for d in self.derived if not d.matches()]
        if stale:
            raise RuntimeError(
                f"derived buffers differ after the round trip: {stale[:3]}"
            )
        self.switches, self.switch_ms = 0, 0.0
        torch.accelerator.synchronize()
        fixes = {
            self._name(v): sum(
                int(m.fix_idx.numel()) for m in merges if m.fix_idx is not None
            )
            for v, merges in self.merges.items()
        }
        logger.info(
            "Weight variants ready on rank %d in %.1fs: %s; %d dense weights, "
            "%d derived buffer groups, exact-unmerge fix-ups %s.",
            self.tp_rank,
            time.perf_counter() - start,
            {self._name(v): len(m) for v, m in self.merges.items()},
            len(self.weights),
            len(self.derived),
            fixes,
        )

    def _track(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        if weight.dtype != torch.float16 or not weight.is_cuda:
            raise RuntimeError(f"{name}: expected a CUDA FP16 weight")
        if not weight.is_contiguous():
            raise RuntimeError(f"{name}: weight is not contiguous")
        self.weights[name] = weight
        return weight

    @staticmethod
    def _check_buffers(kind: str, name: str, module: torch.nn.Module) -> None:
        present = {k for k, v in module._buffers.items() if v is not None}
        unknown = present - _ALLOWED_BUFFERS[kind]
        if unknown:
            raise RuntimeError(f"{name}: unhandled derived buffers {sorted(unknown)}")
        loose = [
            k
            for k, v in vars(module).items()
            if isinstance(v, torch.Tensor) and not k.startswith("_parameters")
        ]
        if loose:
            raise RuntimeError(f"{name}: unhandled tensor attributes {loose}")

    def _register_derived(self) -> None:
        try:
            from vllm import _sm70_flashnext_prefill_ops as fnp

            fn_ops = fnp.has_sm70_flashnext_prefill_ops()
        except ImportError:
            fnp, fn_ops = None, False

        def shares(packed: torch.Tensor | None, weight: torch.Tensor) -> bool:
            return packed is not None and packed.data_ptr() == weight.data_ptr()

        for lid, layer in sorted(self.layers.items()):
            tag = f"layers.{lid}"
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                qkvz, ba, out = la.in_proj_qkvz, la.in_proj_ba, la.out_proj
                # Side-projection fusion (GGUF dmv13) keeps its own packed copy.
                if getattr(
                    la, "input_projection_override", None
                ) is not None or hasattr(qkvz, "sm70_side_projection"):
                    raise RuntimeError(f"{tag}: fused side projection is not supported")
                self._check_buffers("qkvz", f"{tag}.in_proj_qkvz", qkvz)
                self._check_buffers("ba", f"{tag}.in_proj_ba", ba)
                w = self._track(f"{tag}.in_proj_qkvz", qkvz.weight)
                codes = getattr(qkvz, "_sm70_qwen38_gdn_packed", None)
                scales = getattr(ba, "_sm70_qwen38_gdn_packed", None)
                if codes is not None:
                    if codes.dtype != torch.uint8 or scales is None:
                        raise RuntimeError(f"{tag}: unsupported GDN decode packing")
                    self.derived.append(
                        _Derived(
                            f"{tag}.gdn_qpn8",
                            lambda w=w: _row_qpn8(w),
                            ((codes,), (scales,)),
                        )
                    )
                self._register_out(f"{tag}.out_proj", layer, out)
            elif layer.layer_type == "full_attention":
                sa = layer.self_attn
                qkv = sa.qkv_proj
                idx = getattr(getattr(sa, "indexer", None), "index_qk_proj", None)
                if hasattr(qkv, "sm70_side_projection"):
                    raise RuntimeError(f"{tag}: fused side projection is not supported")
                self._check_buffers("qkv", f"{tag}.qkv_proj", qkv)
                w = self._track(f"{tag}.qkv_proj", qkv.weight)
                if fn_ops and idx is not None:
                    key = (
                        w.device.index or 0,
                        int(w.data_ptr()),
                        int(idx.weight.data_ptr()),
                    )
                    packed = fnp._PACKED_QSA_4224.get(key)
                    if packed is not None and not shares(packed, w):
                        raise RuntimeError(
                            f"{tag}: QSA prefill packing is a separate copy"
                        )
                codes = getattr(qkv, "_sm70_qwen38_qsa_packed", None)
                if codes is not None:
                    if idx is None:
                        raise RuntimeError(f"{tag}: QSA packing without an indexer")
                    self._check_buffers("idx", f"{tag}.index_qk_proj", idx)
                    scales = getattr(idx, "_sm70_qwen38_qsa_packed", None)
                    if codes.dtype != torch.uint8 or scales is None:
                        raise RuntimeError(f"{tag}: unsupported QSA decode packing")
                    iw = idx.weight
                    self.derived.append(
                        _Derived(
                            f"{tag}.qsa_qpn8",
                            lambda w=w, iw=iw: _row_qpn8(torch.cat((w, iw), dim=0)),
                            ((codes,), (scales,)),
                        )
                    )
                self._register_out(f"{tag}.o_proj", layer, sa.o_proj)
            else:
                raise RuntimeError(f"{tag}: unknown layer type {layer.layer_type}")

            shared = getattr(layer.mlp, "shared_expert", None)
            if shared is not None:
                gu, down = shared.gate_up_proj, shared.down_proj
                self._check_buffers("gate_up", f"{tag}.shared.gate_up_proj", gu)
                self._check_buffers("down", f"{tag}.shared.down_proj", down)
                gw = self._track(f"{tag}.shared.gate_up_proj", gu.weight)
                self._track(f"{tag}.shared.down_proj", down.weight)
                gate_w = getattr(getattr(shared, "expert_gate", None), "weight", None)
                if fn_ops and gate_w is not None:
                    # The prefill kernel looks up [gate_up; expert_gate] by pointer
                    # and builds a private copy when the startup prepack is missing.
                    key = (
                        gw.device.index or 0,
                        int(gw.data_ptr()),
                        int(gate_w.data_ptr()),
                    )
                    if not shares(fnp._PACKED_SHARED_GATE_UP.get(key), gw):
                        raise RuntimeError(
                            f"{tag}: shared gate/up prefill packing is not in place"
                        )
                packed = getattr(gu, "_sm70_mtp_shared_packed", None)
                if packed is not None:
                    tiles, k_groups = gw.shape[0] // 32, gw.shape[1] // 16

                    def _pack(gw=gw, tiles=tiles, k_groups=k_groups):
                        return (
                            gw.reshape(tiles, 32, k_groups, 2, 8)
                            .permute(0, 2, 3, 1, 4)
                            .contiguous(),
                        )

                    self.derived.append(
                        _Derived(f"{tag}.shared_packed", _pack, ((packed,),))
                    )

        bad = [d.name for d in self.derived if not d.matches()]
        if bad:
            raise RuntimeError(
                f"derived buffers do not reproduce from base weights: {bad[:5]}"
            )

    def _register_out(
        self, name: str, layer: torch.nn.Module, out: torch.nn.Module
    ) -> None:
        self._check_buffers("out", name, out)
        w = self._track(name, out.weight)
        codes = getattr(out, "_sm70_qwen4_out_qpn8_codes", None)
        scales = getattr(out, "_sm70_qwen4_out_qpn8_scales", None)
        if codes is None and scales is None:
            return
        if codes is None or scales is None:
            raise RuntimeError(f"{name}: partial QPN8 output buffers")
        code_targets, scale_targets = [codes], [scales]
        hcx = getattr(layer.mlp_hyper_connection, "_hcx_oproj", None)
        if hcx is not None:
            if hcx[0] is not out:
                raise RuntimeError(f"{name}: HCX plane belongs to another projection")
            for plane, own in ((hcx[2], codes), (hcx[4], scales)):
                if plane.data_ptr() != own.data_ptr():
                    (code_targets if own is codes else scale_targets).append(plane)
        self.derived.append(
            _Derived(
                f"{name}.qpn8",
                lambda w=w: _row_qpn8(w),
                (tuple(code_targets), tuple(scale_targets)),
            )
        )

    # --------------------------------------------------------- adapter → merges
    def _build_variant(self, name: str, path: str) -> list[_Merge]:
        pairs, scale = load_adapter(path)
        r, tp = self.tp_rank, self.tp_size
        used: set[tuple[int, str]] = set()
        merges: list[_Merge] = []

        def factors(lid: int, module: str, a_cols: slice | None = None):
            key = (lid, module)
            if key not in pairs:
                return None
            used.add(key)
            a = pairs[key]["A"].float()
            b = pairs[key]["B"].float() * scale
            if a_cols is not None:
                a = a[:, a_cols]
            return a, b

        def add(tag: str, w: torch.Tensor, b_rows: torch.Tensor, a: torch.Tensor):
            if b_rows.shape[0] != w.shape[0] or a.shape[1] != w.shape[1]:
                raise RuntimeError(
                    f"{name}:{tag}: LoRA shape {tuple(b_rows.shape)}x{tuple(a.shape)} "
                    f"does not fit weight {tuple(w.shape)}"
                )
            merges.append(
                _Merge(
                    tag,
                    w,
                    b_rows.to(device=self.device, dtype=torch.float16).contiguous(),
                    a.to(device=self.device, dtype=torch.float16).contiguous(),
                )
            )

        def row_parallel(lid, module, tag, weight):
            cols = weight.shape[1]
            f = factors(lid, module, slice(r * cols, (r + 1) * cols))
            if f is not None:
                add(tag, weight, f[1], f[0])

        for lid, layer in sorted(self.layers.items()):
            tag = f"layers.{lid}"
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                w = la.in_proj_qkvz.weight
                kd, vd = la.key_dim // tp, la.value_dim // tp
                if w.shape[0] != 2 * kd + 2 * vd:
                    raise RuntimeError(
                        f"{tag}: unexpected in_proj_qkvz rows {w.shape[0]}"
                    )
                f = factors(lid, "linear_attn.in_proj_qkv")
                if f is not None:
                    a, b = f
                    key_dim = la.key_dim
                    rows = torch.cat(
                        (
                            b[r * kd : (r + 1) * kd],
                            b[key_dim + r * kd : key_dim + (r + 1) * kd],
                            b[2 * key_dim + r * vd : 2 * key_dim + (r + 1) * vd],
                        )
                    )
                    add(f"{tag}.in_proj_qkv", w[: 2 * kd + vd], rows, a)
                f = factors(lid, "linear_attn.in_proj_z")
                if f is not None:
                    a, b = f
                    add(
                        f"{tag}.in_proj_z",
                        w[2 * kd + vd :],
                        b[r * vd : (r + 1) * vd],
                        a,
                    )
                row_parallel(
                    lid, "linear_attn.out_proj", f"{tag}.out_proj", la.out_proj.weight
                )
            else:
                sa = layer.self_attn
                qkv = sa.qkv_proj
                w = qkv.weight
                q_rows = qkv.num_heads * qkv.head_size
                k_rows = qkv.num_kv_heads * qkv.head_size
                v_rows = qkv.num_kv_heads * getattr(qkv, "v_head_size", qkv.head_size)
                if w.shape[0] != q_rows + k_rows + v_rows:
                    raise RuntimeError(f"{tag}: unexpected qkv_proj rows {w.shape[0]}")
                kv_shard = r // qkv.num_kv_head_replicas
                spans = (
                    ("self_attn.q_proj", 0, q_rows, r * q_rows),
                    ("self_attn.k_proj", q_rows, k_rows, kv_shard * k_rows),
                    ("self_attn.v_proj", q_rows + k_rows, v_rows, kv_shard * v_rows),
                )
                for module, offset, rows, src in spans:
                    f = factors(lid, module)
                    if f is not None:
                        a, b = f
                        add(
                            f"{tag}.{module}",
                            w[offset : offset + rows],
                            b[src : src + rows],
                            a,
                        )
                row_parallel(lid, "self_attn.o_proj", f"{tag}.o_proj", sa.o_proj.weight)

            shared = getattr(layer.mlp, "shared_expert", None)
            if shared is not None:
                gw = shared.gate_up_proj.weight
                inter = gw.shape[0] // 2
                for i, module in enumerate(
                    ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")
                ):
                    f = factors(lid, module)
                    if f is not None:
                        a, b = f
                        add(
                            f"{tag}.{module}",
                            gw[i * inter : (i + 1) * inter],
                            b[r * inter : (r + 1) * inter],
                            a,
                        )
                row_parallel(
                    lid,
                    "mlp.shared_expert.down_proj",
                    f"{tag}.shared.down_proj",
                    shared.down_proj.weight,
                )

        unused = sorted(set(pairs) - used)
        if unused:
            raise RuntimeError(
                f"{name}: adapter targets not mapped to served weights: "
                + ", ".join(f"layers.{lid}.{m}" for lid, m in unused[:8])
            )
        for merge in merges:
            merge.record_fixups()
        logger.info(
            "Weight variant %s loaded from %s on rank %d: %d merges, scale %.3f.",
            name,
            path,
            r,
            len(merges),
            scale,
        )
        return merges

    # ------------------------------------------------------------- self-test
    def _selftest_layers(self) -> list[int]:
        """The first linear-attention, first full-attention and last layer."""
        chosen: list[int] = []
        for kind in ("linear_attention", "full_attention"):
            lid = next(
                (
                    i
                    for i, layer in sorted(self.layers.items())
                    if layer.layer_type == kind
                ),
                None,
            )
            if lid is not None:
                chosen.append(lid)
        chosen.append(max(self.layers))
        return sorted(set(chosen))

    def _selftest_checkpoint(self) -> None:
        """Compare served dense weights with the checkpoint, using the same
        row/column mapping the adapter will use. Guards against a layout the
        mapping does not know about (row permutations, fused tensors)."""
        model_dir = self.vllm_config.model_config.model
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            logger.warning("Weight variant self-test skipped: no %s", index_path)
            return
        from safetensors import safe_open

        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        r, tp = self.tp_rank, self.tp_size
        handles: dict[str, Any] = {}

        def load(lid: int, module: str) -> torch.Tensor | None:
            key = next(
                (
                    k
                    for k in (
                        f"model.language_model.layers.{lid}.{module}.weight",
                        f"model.layers.{lid}.{module}.weight",
                    )
                    if k in weight_map
                ),
                None,
            )
            if key is None:
                return None
            fname = weight_map[key]
            if fname not in handles:
                handles[fname] = safe_open(os.path.join(model_dir, fname), "pt")
            return handles[fname].get_tensor(key).to(self.device, torch.float16)

        checked = 0
        for lid in self._selftest_layers():
            layer = self.layers[lid]
            expected: list[tuple[str, torch.Tensor, torch.Tensor]] = []
            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                kd, vd, key_dim = la.key_dim // tp, la.value_dim // tp, la.key_dim
                qkv = load(lid, "linear_attn.in_proj_qkv")
                z = load(lid, "linear_attn.in_proj_z")
                out = load(lid, "linear_attn.out_proj")
                if qkv is not None and z is not None:
                    ref = torch.cat(
                        (
                            qkv[r * kd : (r + 1) * kd],
                            qkv[key_dim + r * kd : key_dim + (r + 1) * kd],
                            qkv[2 * key_dim + r * vd : 2 * key_dim + (r + 1) * vd],
                            z[r * vd : (r + 1) * vd],
                        )
                    )
                    expected.append(("in_proj_qkvz", la.in_proj_qkvz.weight, ref))
                if out is not None:
                    cols = la.out_proj.weight.shape[1]
                    expected.append(
                        (
                            "out_proj",
                            la.out_proj.weight,
                            out[:, r * cols : (r + 1) * cols],
                        )
                    )
            else:
                qkvp = layer.self_attn.qkv_proj
                q_rows = qkvp.num_heads * qkvp.head_size
                k_rows = qkvp.num_kv_heads * qkvp.head_size
                kv_shard = r // qkvp.num_kv_head_replicas
                q, k, v = (
                    load(lid, f"self_attn.{m}") for m in ("q_proj", "k_proj", "v_proj")
                )
                o = load(lid, "self_attn.o_proj")
                if q is not None and k is not None and v is not None:
                    v_rows = qkvp.weight.shape[0] - q_rows - k_rows
                    ref = torch.cat(
                        (
                            q[r * q_rows : (r + 1) * q_rows],
                            k[kv_shard * k_rows : (kv_shard + 1) * k_rows],
                            v[kv_shard * v_rows : (kv_shard + 1) * v_rows],
                        )
                    )
                    expected.append(("qkv_proj", qkvp.weight, ref))
                if o is not None:
                    o_proj = layer.self_attn.o_proj.weight
                    cols = o_proj.shape[1]
                    expected.append(("o_proj", o_proj, o[:, r * cols : (r + 1) * cols]))
            shared = getattr(layer.mlp, "shared_expert", None)
            if shared is not None:
                inter = shared.gate_up_proj.weight.shape[0] // 2
                g = load(lid, "mlp.shared_expert.gate_proj")
                u = load(lid, "mlp.shared_expert.up_proj")
                d = load(lid, "mlp.shared_expert.down_proj")
                if g is not None and u is not None:
                    ref = torch.cat(
                        (g[r * inter : (r + 1) * inter], u[r * inter : (r + 1) * inter])
                    )
                    expected.append(("shared.gate_up", shared.gate_up_proj.weight, ref))
                if d is not None:
                    expected.append(
                        (
                            "shared.down",
                            shared.down_proj.weight,
                            d[:, r * inter : (r + 1) * inter],
                        )
                    )
            for what, live, ref in expected:
                if live.shape != ref.shape or not torch.equal(live, ref.contiguous()):
                    raise RuntimeError(
                        f"self-test: layers.{lid}.{what} on rank {r} differs from the "
                        f"checkpoint under the assumed sharding (shape "
                        f"{tuple(live.shape)} vs {tuple(ref.shape)})"
                    )
                checked += 1
        logger.info(
            "Weight variant self-test passed on rank %d (%d tensors).", r, checked
        )

    # --------------------------------------------------------------- runtime
    @staticmethod
    def _checksum(w: torch.Tensor) -> torch.Tensor:
        # 64-bit sums of int16 lanes are slow on V100; summing int32 pairs reads
        # the same bits at a fifth of the cost.
        flat = w.view(-1)
        try:
            return flat.view(torch.int32).sum(dtype=torch.int64)
        except RuntimeError:
            return flat.view(torch.int16).sum(dtype=torch.int64)

    def _mismatched_weights(self) -> list[str]:
        names = list(self.weights)
        got = torch.stack([self._checksum(self.weights[n]) for n in names]).cpu()
        want = torch.stack([self.base_sums[n] for n in names]).cpu()
        return [n for n, g, w in zip(names, got.tolist(), want.tolist()) if g != w]

    def _verify_base(self) -> None:
        bad = self._mismatched_weights()
        if not bad:
            return
        logger.error(
            "Weight variant restore mismatch on rank %d for %d weights (e.g. %s); "
            "reloading them from the host copy.",
            self.tp_rank,
            len(bad),
            bad[:3],
        )
        for name in bad:
            self.weights[name].copy_(self.host_backup[name])

    def set_variant(self, variant: int | None, verify: bool = True) -> None:
        if variant is None or variant == self.current:
            return
        if variant != 0 and variant not in self.merges:
            logger.error("Unknown weight variant %d; using base weights.", variant)
            variant = 0
            if self.current == 0:
                return
        start = time.perf_counter()
        with torch.inference_mode():
            if self.current != 0:
                for merge in self.merges[self.current]:
                    merge.unmerge()
                if verify:
                    self._verify_base()
            if variant != 0:
                for merge in self.merges[variant]:
                    merge.merge()
            for derived in self.derived:
                derived.apply()
        previous = self.current
        self.current = variant
        self.switches += 1
        elapsed_ms = (time.perf_counter() - start) * 1e3
        self.switch_ms += elapsed_ms
        if self.tp_rank == 0:
            logger.debug(
                "Weight variant switch %s -> %s: %.1f ms host time (#%d, avg %.1f ms).",
                self._name(previous),
                self._name(variant),
                elapsed_ms,
                self.switches,
                self.switch_ms / self.switches,
            )


def create_weight_variant_manager(
    model: torch.nn.Module, vllm_config: Any, device: torch.device
) -> Qwen4ExpWeightVariantManager | None:
    """Factory declared in ``MODELS_CONFIG_MAP`` for Qwen4Exp; raises on failure."""
    from vllm.model_executor.layers.ple_offload_layer import is_offload_process

    if is_offload_process():
        # The PLE offload helper process holds no decoder weights.
        return None
    if device.type != "cuda":
        raise RuntimeError(f"weight variants need a CUDA device, got {device}")
    manager = Qwen4ExpWeightVariantManager(model, vllm_config, device)
    with torch.inference_mode():
        manager.build()
    return manager
