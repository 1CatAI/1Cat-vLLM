# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 (exllamav3 trellis-coded) checkpoints.

Routed MoE experts stored as EXL3 run on kernels that decode the trellis inside
the matmul; the weights are never dequantized to memory. Supported: the mcg and
mul1 codebooks (one per checkpoint), K = 2 to 5 bits (per layer, read from the
checkpoint; K = 5 in the "sm80" tile order only), and both tile orders
exllamav3 can write ("sm80", its default, and "colmajor"). The kernels are built
for compute capability 7.0. Under expert parallelism each rank decodes the
experts it owns and the MoE runner all-reduces the partial sums.

Every other linear layer is expected unquantized. The few dense EXL3 tensors a
converter may emit besides the experts (an MTP head, for example) are
dequantized to FP16 while loading, see ``Exl3Config.dequantize_dense``.

EXL3 tensor format, per linear (in_features k, out_features n, y = x @ W):
  trellis  int16 [k/16, n/16, 16K]  one 16x16 tile per cell, K bits per weight
  suh      fp16  [k]                input sign/scale vector
  svh      fp16  [n]                output sign/scale vector
  mcg/mul1 int32 scalar marker      codebook (no marker: 3inst)
Tile decode: a tile is a tail-biting stream of 256K bits stored as uint16 pairs
half-swapped (MSB-first as big-endian u32). Position p's state is the 16 bits
ending at bit (p + 1) K, its value codebook(state), and it holds tile element
perm[p] (element = row * 16 + col). W = had_l(had_r(T) ...) with blockwise
128-point Sylvester Hadamards: W = H T H * suh[:, None] * svh[None, :] in the
order of ``exl3_reconstruct``.
"""

import json
import math
import os
from collections.abc import Iterable, Iterator
from functools import cache
from typing import Any

import regex as re
import torch

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config_or_none
from vllm.config.kernel import Exl3KernelConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

logger = init_logger(__name__)

MCG_MULT = 0xCBAC1FED
MUL1_MULT = 0x83DCD12D
MCG_MARKER = MCG_MULT - (1 << 32)  # the .mcg tensor: the multiplier as int32
MUL1_MARKER = MUL1_MULT - (1 << 32)  # the .mul1 tensor, likewise
COLMAJOR_MARKER = 0x70C0  # the .tile_order tensor of a colmajor tensor
HAD_DIM = 128
TILE_ORDERS = ("sm80", "colmajor")
CODEBOOK_IDS = {"mcg": 0, "mul1": 1}  # the kernels' codebook argument
SUPPORTED_EXPERT_BITS = (2, 3, 4, 5)

_EXPERT_KEY = re.compile(r"\.experts\.\d+\.")
# A routed-expert MoE module, as the checkpoint names it minus its root:
# "layers.<i>.mlp.experts".
_EXPERT_MODULE = re.compile(r"(?:^|\.)(layers\.\d+\.mlp\.experts)(?:\.|$)")


def normalize_tile_order(tile_order: str) -> str:
    """Tile order name; a platform prefix ("<arch>_colmajor") is accepted."""
    name = (
        tile_order.rpartition("_")[2] if tile_order.endswith("colmajor") else tile_order
    )
    if name not in TILE_ORDERS:
        raise ValueError(f"Unknown EXL3 tile order {tile_order!r}")
    return name


# ---------------------------------------------------------------------------
# Reference decoder (pure torch). Used to dequantize dense EXL3 tensors at load
# time and as the oracle for the kernel tests.
# ---------------------------------------------------------------------------


@cache
def tile_perm(tile_order: str) -> torch.Tensor:
    """Position -> tile element (row * 16 + col) for a tile order."""
    if normalize_tile_order(tile_order) == "colmajor":
        return torch.tensor([(p % 16) * 16 + p // 16 for p in range(256)])
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        for j, c in enumerate((t // 4, t // 4 + 8)):
            for i, r in enumerate((r0, r0 + 1, r0 + 8, r0 + 9)):
                perm[t * 8 + j * 4 + i] = r * 16 + c
    return torch.tensor(perm)


def _trellis_states(trellis: torch.Tensor, K: int) -> torch.Tensor:
    """int16 [..., 16K] -> int64 states [..., 256]."""
    w = trellis.to(torch.int64) & 0xFFFF
    w = w.view(*w.shape[:-1], 8 * K, 2).flip(-1).reshape(*w.shape[:-1], 16 * K)
    shifts = torch.arange(15, -1, -1, device=w.device)
    bits = ((w.unsqueeze(-1) >> shifts) & 1).reshape(*w.shape[:-1], 256 * K)
    ends = (torch.arange(256, device=w.device) + 1) * K
    idx = (ends.unsqueeze(1) - 16 + torch.arange(16, device=w.device)) % (256 * K)
    weights = 1 << torch.arange(15, -1, -1, device=w.device)
    return (bits[..., idx] * weights).sum(-1)


def _halves_sum(x: torch.Tensor) -> torch.Tensor:
    lo = (x & 0xFFFF).to(torch.int16).view(torch.float16).float()
    hi = ((x >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()
    return (lo + hi).to(torch.float16)


def _decode_states(states: torch.Tensor, codebook: str) -> torch.Tensor:
    if codebook == "3inst":
        x = (states * 89226354 + 64248484) & 0xFFFFFFFF
        return _halves_sum((x & 0x8FFF8FFF) ^ 0x3B603B60)
    if codebook == "mcg":
        x = (states * MCG_MULT) & 0xFFFFFFFF
        return _halves_sum((x & 0x8FFF8FFF) ^ 0x3B603B60)
    if codebook == "mul1":
        x = (states * MUL1_MULT) & 0xFFFFFFFF
        s = 0x6400 + sum((x >> (8 * i)) & 0xFF for i in range(4))
        h = (s & 0xFFFF).to(torch.int16).view(torch.float16).float()
        k_inv = torch.tensor(0x1EEE, dtype=torch.int16).view(torch.float16).float()
        k_bias = torch.tensor(0xC931 - 0x10000, dtype=torch.int16).view(torch.float16)
        return (h * k_inv.item() + k_bias.float().item()).to(torch.float16)
    raise ValueError(f"Unknown EXL3 codebook {codebook!r}")


def exl3_decode_tiles(
    trellis: torch.Tensor, codebook: str, tile_order: str, chunk_tiles: int = 4096
) -> torch.Tensor:
    """int16 [k/16, n/16, 16K] -> fp16 [k, n] in the trellis (rotated) basis.

    Tiles are decoded chunk_tiles at a time: the intermediate state tensors
    take ~70 KB per tile, so a whole layer at once would need gigabytes."""
    tk, tn, words = trellis.shape
    K = words // 16
    flat = trellis.reshape(tk * tn, words)
    perm = tile_perm(tile_order).to(trellis.device)
    tiles = torch.empty(tk * tn, 256, dtype=torch.float16, device=trellis.device)
    for start in range(0, tk * tn, chunk_tiles):
        part = flat[start : start + chunk_tiles]
        tiles[start : start + part.shape[0], perm] = _decode_states(
            _trellis_states(part, K), codebook
        )
    return tiles.view(tk, tn, 16, 16).permute(0, 2, 1, 3).reshape(tk * 16, tn * 16)


@cache
def _hadamard(device: torch.device) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < HAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(HAD_DIM)).float().to(device)


def exl3_reconstruct(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook: str,
    tile_order: str,
) -> torch.Tensor:
    """Full fp32 weight W [in_features, out_features] (y = x @ W)."""
    t = exl3_decode_tiles(trellis, codebook, tile_order).float()
    k, n = t.shape
    h = _hadamard(t.device)
    t = (h @ t.view(k // HAD_DIM, HAD_DIM, n)).view(k, n) * suh.float().unsqueeze(1)
    t = (t.view(k, n // HAD_DIM, HAD_DIM) @ h).view(k, n)
    return t * svh.float().unsqueeze(0)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _read_safetensors_metadata(model_name: str) -> dict[str, dict]:
    """``__metadata__`` of every safetensors file of a local checkpoint."""
    found: dict[str, dict] = {}
    if not os.path.isdir(model_name):
        return found
    for fn in sorted(os.listdir(model_name)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(model_name, fn), "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        meta = header.get("__metadata__")
        if meta:
            found[fn] = meta
    return found


def _read_safetensors_shapes(model_name: str, revision: str | None) -> dict:
    """Tensor name -> shape from the checkpoint's safetensors headers."""
    shapes: dict[str, list[int]] = {}
    if os.path.isdir(model_name):
        for fn in sorted(os.listdir(model_name)):
            if not fn.endswith(".safetensors"):
                continue
            with open(os.path.join(model_name, fn), "rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            for key, info in header.items():
                if key != "__metadata__":
                    shapes[key] = info["shape"]
        return shapes
    from huggingface_hub import get_safetensors_metadata

    metadata = get_safetensors_metadata(model_name, revision=revision)
    for file_meta in metadata.files_metadata.values():
        for key, info in file_meta.tensors.items():
            shapes[key] = info.shape
    return shapes


def _expert_module(prefix: str) -> str | None:
    """The "layers.<i>.mlp.experts" a module or tensor name belongs to, or
    None (the roots differ between checkpoint and model: "model.",
    "model.language_model.", ...). An MTP head's experts carry the same
    module name but no EXL3 tensors, see Exl3Config.get_quant_method."""
    found = _EXPERT_MODULE.search(prefix)
    return found.group(1) if found else None


class Exl3Config(QuantizationConfig):
    """Config for EXL3 checkpoints (``quant_method: exl3``)."""

    def __init__(
        self, bits: float = 2, codebook: str = "mul1", tile_order: str = "sm80"
    ):
        super().__init__()
        self.bits = bits
        self.codebook = codebook
        self.tile_order = normalize_tile_order(tile_order)
        # Routed-expert bit width per checkpoint MoE module
        # ("layers.<i>.mlp.experts"), filled from the safetensors headers by
        # maybe_update_config.
        self.expert_bits: dict[str, int] = {}
        # N-gram embedding table ("exl3_ngram_trellis"): bit width and number
        # of checkpoint shards, filled by maybe_update_config (None = absent).
        self.ngram_bits: int | None = None
        self.ngram_codebook: str | None = None
        self.ngram_shards: int = 0

    def __repr__(self) -> str:
        return (
            f"Exl3Config(bits={self.bits}, codebook={self.codebook}, "
            f"tile_order={self.tile_order})"
        )

    @classmethod
    def get_name(cls):
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Config":
        return cls(
            bits=config.get("bits", 2),
            codebook=config.get("codebook", "mul1"),
            tile_order=config.get("tile_order", "sm80"),
        )

    def maybe_update_config(self, model_name: str, hf_config=None, revision=None):
        shapes = _read_safetensors_shapes(model_name, revision)
        bits: dict[str, set[int]] = {}
        for key, shape in shapes.items():
            if not key.endswith(".trellis") or not _EXPERT_KEY.search(key):
                continue
            module = _expert_module(key)
            if module is None:
                raise ValueError(f"EXL3: expert trellis outside a MoE module: {key}")
            bits.setdefault(module, set()).add(shape[-1] // 16)
        mixed = {k: sorted(v) for k, v in bits.items() if len(v) > 1}
        if mixed:
            raise ValueError(
                f"EXL3: experts of one MoE layer use mixed bit widths: {mixed}"
            )
        self.expert_bits = {k: next(iter(v)) for k, v in bits.items()}
        expert_keys = [k for k in shapes if _EXPERT_KEY.search(k)]
        n_trellis = sum(k.endswith(".trellis") for k in expert_keys)
        n_mcg = sum(k.endswith(".mcg") for k in expert_keys)
        n_mul1 = sum(k.endswith(".mul1") for k in expert_keys)
        if n_trellis and (
            n_mcg + n_mul1 != n_trellis
            or (n_mcg and n_mul1)
            or any(k.endswith((".su", ".sv")) for k in expert_keys)
        ):
            raise ValueError(
                "EXL3 routed experts must use one codebook (mcg or mul1) with "
                "unpacked sign vectors (suh/svh); this checkpoint has "
                f"{n_mcg} mcg and {n_mul1} mul1 markers for {n_trellis} trellises"
            )
        if n_trellis:
            self.codebook = "mcg" if n_mcg else "mul1"
        for key, bits in self.expert_bits.items():
            if bits == 5 and self.tile_order == "colmajor":
                raise ValueError(
                    f"EXL3: K = 5 experts need the sm80 tile order (layer {key})"
                )
        for meta in _read_safetensors_metadata(model_name).values():
            if meta.get("format") != "exl3_ngram_trellis":
                continue
            if self.ngram_bits is not None:
                raise ValueError("EXL3: more than one n-gram trellis table")
            self.ngram_bits = int(meta["K"])
            self.ngram_codebook = meta["codebook"]
            if self.ngram_codebook != "mul1":
                raise ValueError(
                    f"EXL3 n-gram table: unsupported codebook "
                    f"{self.ngram_codebook!r} (only mul1)"
                )
            self.ngram_shards = sum(
                1
                for key in shapes
                if ".ple.ple_embedding.ngram_embedding.shard_" in key
                and key.endswith(".trellis")
            )
        if self.ngram_bits is not None and self.ngram_shards == 0:
            raise ValueError("EXL3 n-gram table: no shard_N.trellis tensors found")

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            # An MTP draft head built from the same checkpoint repeats the
            # "layers.0.mlp.experts" name without EXL3 tensors (its experts
            # are stored FP16): only a module the checkpoint quantized gets
            # the trellis method, everything else stays unquantized.
            if "mtp" in prefix.split("."):
                return None
            key = _expert_module(prefix)
            if key not in self.expert_bits:
                raise ValueError(f"EXL3: no routed-expert tensors found for {prefix}")
            return Exl3MoEMethod(
                layer.moe_config,
                self.expert_bits[key],
                self.tile_order == "colmajor",
                self.codebook,
            )
        return None

    def dequantize_dense(
        self, weights: Iterable[tuple], device: str | torch.device = "cuda"
    ) -> Iterator[tuple]:
        """Pass a model's weight iterator through, replacing each dense EXL3
        linear (trellis/suh/svh + codebook marker) by its FP16 ``.weight`` in
        checkpoint orientation (out_features, in_features). Routed expert
        markers are normalized to the MoE parameter name, and packed expert
        weights and PLE n-gram rings retain their on-disk representation."""
        parts: dict[str, dict[str, torch.Tensor]] = {}
        suffixes = (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".tile_order")
        for item in weights:
            name = item[0]
            if _EXPERT_KEY.search(name):
                if name.endswith((".mcg", ".mul1")):
                    item = (name.rsplit(".", 1)[0] + ".cb", *item[1:])
            elif name.endswith(suffixes) and ".ngram_embedding." not in name:
                prefix, _, kind = name.rpartition(".")
                parts.setdefault(prefix, {})[kind] = item[1]
                continue
            yield item
        n = 0
        for prefix, p in parts.items():
            if not {"trellis", "suh", "svh"} <= p.keys():
                raise ValueError(f"EXL3 tensor {prefix} is incomplete: {sorted(p)}")
            codebook = "mcg" if "mcg" in p else "mul1" if "mul1" in p else "3inst"
            w = exl3_reconstruct(
                p["trellis"].to(device),
                p["suh"].to(device),
                p["svh"].to(device),
                codebook,
                self.tile_order,
            )
            parts[prefix].clear()
            yield prefix + ".weight", w.T.contiguous().half().cpu()
            n += 1
        if n:
            logger.info(
                "EXL3: dequantized %d dense linear layers to FP16 at load time.", n
            )


# ---------------------------------------------------------------------------
# Routed experts
# ---------------------------------------------------------------------------


_DECODE_WS_MAX_TOKENS = 64
_DECODE_WS_CACHE: dict[
    tuple[int, int, int, int, int, int], dict[str, torch.Tensor]
] = {}


def _get_exl3_decode_ws(
    device: torch.device,
    max_s: int,
    H: int,
    inter: int,
    max_g: int,
    max_ksplit_w13: int,
    max_ksplit_w2: int,
) -> dict[str, torch.Tensor] | None:
    """Reuse decode scratch buffers across layers and CUDA graphs."""
    key = (
        device.index or 0,
        max_s,
        H,
        inter,
        max_g,
        max_ksplit_w13 * 16 + max_ksplit_w2,
    )
    ws = _DECODE_WS_CACHE.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # buf_a holds xg and xu, then yd after their last use.
        buf_a_bytes = max(2 * max_s * H * 2, max_ksplit_w2 * max_s * H * 4)
        # buf_b holds (yg, yu) [2*ksplit_w13*S*inter fp32] OR hd [S*inter fp16]
        buf_b_bytes = max(2 * max_ksplit_w13 * max_s * inter * 4, max_s * inter * 2)
        ws = {
            "buf_a": torch.empty(buf_a_bytes, dtype=torch.uint8, device=device),
            "buf_b": torch.empty(buf_b_bytes, dtype=torch.uint8, device=device),
            "hd": torch.empty((max_s, inter), dtype=torch.float16, device=device),
            "gexp": torch.empty((max_g,), dtype=torch.int32, device=device),
            "rows": torch.empty((max_g, 8), dtype=torch.int32, device=device),
        }
        _DECODE_WS_CACHE[key] = ws
    return ws


def exl3_group_slots(
    topk_ids: torch.Tensor,
    num_experts: int,
    group_m: int = 8,
    gexp_buf: torch.Tensor | None = None,
    rows_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically group slots (s = token * topk + j) by expert, up to
    ``group_m`` (8, 16, or 32) per group, without host syncs (CUDA-graph safe)."""
    flat = topk_ids.reshape(-1)
    S = flat.numel()
    G = S // group_m + min(num_experts, S)
    if (
        flat.is_cuda
        and num_experts <= 1024
        and hasattr(torch.ops._C, "exl3_moe_group_out")
    ):
        gexp = (
            gexp_buf[:G]
            if gexp_buf is not None and gexp_buf.numel() >= G
            else torch.empty((G,), dtype=torch.int32, device=flat.device)
        )
        rows = (
            rows_buf[:G, :group_m]
            if rows_buf is not None
            and rows_buf.shape[0] >= G
            and rows_buf.shape[1] == group_m
            else torch.empty((G, group_m), dtype=torch.int32, device=flat.device)
        )
        ops.exl3_moe_group_out(
            gexp, rows, flat.to(torch.int32).contiguous(), num_experts
        )
        return gexp, rows
    ids = flat.long()
    es, order = torch.sort(ids, stable=True)
    pos = torch.arange(S, device=ids.device)
    first = torch.ones(S, dtype=torch.bool, device=ids.device)
    first[1:] = es[1:] != es[:-1]
    start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), 0).values
    in_run = pos - start
    gid = torch.cumsum((in_run % group_m == 0).long(), 0) - 1
    rows = torch.full((G * group_m,), -1, dtype=torch.int32, device=ids.device)
    rows[gid * group_m + in_run % group_m] = order.int()
    gexp = torch.full((G,), -1, dtype=torch.int32, device=ids.device)
    gexp[gid] = es.int()
    return gexp, rows.view(G, group_m)


def exl3_strip_major_(trellis: torch.Tensor) -> torch.Tensor:
    """Reorder trellis tiles in place from [.., k/16, n/16, W] to the strip-major
    order the SM70 MoE kernels read: [.., n/32, k/16, 2, W], so the two 16-column
    tiles a warp needs per k step are contiguous and a strip streams along k.
    A pure permutation of whole tiles; done per leading index to avoid a second
    copy of the expert weights."""
    *lead, a, b, w = trellis.shape
    if b % 2:
        raise ValueError("EXL3 strip-major order needs an even number of column tiles")
    flat = trellis.reshape(-1, a, b, w)
    for i in range(flat.shape[0]):
        flat[i].view(-1).copy_(
            flat[i].view(a, b // 2, 2, w).permute(1, 0, 2, 3).reshape(-1)
        )
    return trellis


def exl3_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_trellis: torch.Tensor,
    w13_suh: torch.Tensor,
    w13_svh: torch.Tensor,
    w2_trellis: torch.Tensor,
    w2_suh: torch.Tensor,
    w2_svh: torch.Tensor,
    colmajor: bool,
    codebook: int,
    policy: Exl3KernelConfig,
) -> torch.Tensor:
    """Routed experts: x [T, H] fp16, topk_ids [T, topk] int32, topk_weights
    [T, topk] fp32 -> this rank's partial output [T, H] fp32. Weights are laid
    out as in Exl3MoEMethod, trellis tensors in strip-major order
    (``exl3_strip_major_``)."""
    T, H = x.shape
    topk = topk_ids.shape[1]
    S = T * topk
    E = w2_trellis.shape[0]
    inter = w2_trellis.shape[1] * 16
    f16 = dict(dtype=torch.float16, device=x.device)
    f32 = dict(dtype=torch.float32, device=x.device)

    ksplit_w13 = 2 if policy.split_k_max_tokens >= T and H % 128 == 0 else 1
    ksplit_w2 = 1

    # Reuse a compact persistent scratch buffer during decode / CUDA Graph capture
    # to avoid duplicating intermediates across 48 layers and captured batch sizes.
    ws = None
    if T <= _DECODE_WS_MAX_TOKENS and x.is_cuda:
        max_s = _DECODE_WS_MAX_TOKENS * topk
        max_g = max_s // 8 + min(E, max_s)
        ws = _get_exl3_decode_ws(x.device, max_s, H, inter, max_g, 2, 1)
    if ws is not None:
        ba = ws["buf_a"]
        bb = ws["buf_b"]
        xg = ba[: S * H * 2].view(torch.float16).view(S, H)
        xu = ba[S * H * 2 : 2 * S * H * 2].view(torch.float16).view(S, H)
        ops.exl3_moe_pre_out(xg, xu, x, topk_ids, w13_suh[0], w13_suh[1])
        if policy.group_min_tokens <= T:
            gexp, rows = exl3_group_slots(
                topk_ids, E, 8, gexp_buf=ws["gexp"], rows_buf=ws["rows"]
            )
        else:
            gexp, rows = topk_ids.reshape(-1), None
        y13_rows = S * ksplit_w13
        yg = bb[: y13_rows * inter * 4].view(torch.float32).view(y13_rows, inter)
        yu = (
            bb[y13_rows * inter * 4 : 2 * y13_rows * inter * 4]
            .view(torch.float32)
            .view(y13_rows, inter)
        )
        ops.exl3_moe_gemv_out(
            yg,
            yu,
            xg,
            xu,
            w13_trellis[0],
            w13_trellis[1],
            gexp,
            rows,
            colmajor,
            codebook,
        )
        # xg/xu in buf_a are now dead; keep hd separate so yd can safely reuse buf_a.
        hd = ws["hd"][:S]
        ops.exl3_moe_mid_out(
            hd, yg, yu, topk_ids, w13_svh[0], w13_svh[1], w2_suh, 0.0, ksplit_w13
        )
        y2_rows = S * ksplit_w2
        yd = ba[: y2_rows * H * 4].view(torch.float32).view(y2_rows, H)
        ops.exl3_moe_gemv_out(
            yd, None, hd, None, w2_trellis, None, gexp, rows, colmajor, codebook
        )
        out = torch.empty(T, H, **f32)
        ops.exl3_moe_post_out(out, yd, topk_ids, topk_weights, w2_svh, ksplit_w2)
        return out

    # Eager prefill path: select multi-tile group size M=64 / M=32 / M=16 / M=8
    if (
        policy.m64_min_tokens is not None
        and policy.m64_min_tokens <= T
        and not colmajor
    ):
        group_m = 64
    elif policy.m32_min_tokens is not None and policy.m32_min_tokens <= T:
        group_m = 32
    elif policy.m16_min_tokens <= T:
        group_m = 16
    elif policy.group_min_tokens <= T:
        group_m = 8
    else:
        group_m = 0

    xg, xu = torch.empty(S, H, **f16), torch.empty(S, H, **f16)
    ops.exl3_moe_pre_out(xg, xu, x, topk_ids, w13_suh[0], w13_suh[1])
    if group_m > 0:
        gexp, rows = exl3_group_slots(topk_ids, E, group_m)
    else:
        gexp, rows = topk_ids.reshape(-1), None
    yg, yu = torch.empty(S, inter, **f32), torch.empty(S, inter, **f32)
    ops.exl3_moe_gemv_out(
        yg, yu, xg, xu, w13_trellis[0], w13_trellis[1], gexp, rows, colmajor, codebook
    )
    del xg, xu
    hd = torch.empty(S, inter, **f16)
    ops.exl3_moe_mid_out(hd, yg, yu, topk_ids, w13_svh[0], w13_svh[1], w2_suh)
    del yg, yu
    yd = torch.empty(S, H, **f32)
    ops.exl3_moe_gemv_out(
        yd, None, hd, None, w2_trellis, None, gexp, rows, colmajor, codebook
    )
    del hd
    out = torch.empty(T, H, **f32)
    ops.exl3_moe_post_out(out, yd, topk_ids, topk_weights, w2_svh)
    del yd
    return out


class Exl3MoEMethod(FusedMoEMethodBase):
    """Routed experts decoded from the EXL3 trellis inside the expert matmuls.

    Per layer the experts are stacked (inter = this rank's intermediate slice):
      w13_trellis [2, E, H/16, inter/16, 16K]  gate (0) and up (1)
      w13_suh     [2, E, H],  w13_svh [2, E, inter]
      w2_trellis  [E, inter/16, H/16, 16K],  w2_suh [E, inter],  w2_svh [E, H]
    Tensor parallelism slices the intermediate dimension at 128-column
    boundaries, which keeps the Hadamard blocks rank-local.
    """

    MAX_GRID_Y = 65535

    def __init__(
        self,
        moe: FusedMoEConfig,
        bits: int,
        colmajor: bool,
        codebook: str = "mul1",
    ):
        super().__init__(moe)
        engine = get_current_vllm_config_or_none()
        self.policy = (
            engine.kernel_config.exl3 if engine else None
        ) or Exl3KernelConfig()
        if bits not in SUPPORTED_EXPERT_BITS:
            raise ValueError(f"EXL3 MoE supports K = 2, 3, 4 or 5 bits, got {bits}")
        if colmajor and bits == 5:
            raise ValueError("EXL3 MoE: K = 5 needs the sm80 tile order")
        if codebook not in CODEBOOK_IDS:
            raise ValueError(f"EXL3 MoE: unknown codebook {codebook!r}")
        self.bits = bits
        self.colmajor = colmajor
        self.codebook = codebook
        self.codebook_id = CODEBOOK_IDS[codebook]
        self._marker = MCG_MARKER if codebook == "mcg" else MUL1_MARKER
        # Filled by create_weights: how this rank maps global expert ids to
        # its local slots (None when every expert is local).
        self._local_expert_ids: torch.Tensor | None = None
        self._num_global_experts = 0

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if not (
            ops.exl3_moe_available() and current_platform.is_device_capability(70)
        ):
            raise RuntimeError(
                "EXL3 MoE kernels are not built for this GPU (compute capability 7.0)."
            )
        E, H, inter = num_experts, hidden_size, intermediate_size_per_partition
        # The kernels read one 128-wide Hadamard block per warp step, so the
        # per-rank intermediate size must stay a whole number of blocks: the
        # intermediate dimension cannot be split below 128 by tensor parallelism.
        if H % 128 or inter % 128 or (inter // 16) % 4:
            raise ValueError(
                f"EXL3 MoE needs hidden and per-rank intermediate sizes divisible "
                f"by 128 with the intermediate a multiple of 64, got {H} and {inter}"
            )
        K, rank = self.bits, layer.tp_rank
        # Expert tensors reach this method through FusedMoE.weight_loader,
        # which maps the checkpoint's global expert id to this rank's local
        # slot first and skips the experts other ranks own (expert parallel).
        self._loaded: dict[str, set[int]] = {
            shard: set() for shard in ("w1", "w3", "w2")
        }

        def register(name, shape, dtype, tp_dim, gate_up):
            param = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype), requires_grad=False
            )
            set_weight_attrs(param, extra_weight_attrs)
            set_weight_attrs(
                param,
                {
                    "packed_expert_loader": self.load_expert,
                    "exl3_tp_dim": tp_dim,
                    "exl3_gate_up": gate_up,
                },
            )
            layer.register_parameter(name, param)

        register(
            "w13_trellis", (2, E, H // 16, inter // 16, 16 * K), torch.int16, 1, True
        )
        register("w13_suh", (2, E, H), torch.float16, None, True)
        register("w13_svh", (2, E, inter), torch.float16, 0, True)
        register("w13_cb", (2, E), torch.int32, None, True)
        register("w2_trellis", (E, inter // 16, H // 16, 16 * K), torch.int16, 0, False)
        register("w2_suh", (E, inter), torch.float16, 0, False)
        register("w2_svh", (E, H), torch.float16, None, False)
        register("w2_cb", (E,), torch.int32, None, False)
        layer.exl3_num_experts = E
        self._tp_rank = rank

    def load_expert(self, layer, param, loaded, shard, expert):
        """packed_expert_loader hook: one checkpoint tensor of one local expert."""
        tp_dim = getattr(param, "exl3_tp_dim", None)
        gate_up = getattr(param, "exl3_gate_up", False)
        dst = param.data[0 if shard == "w1" else 1] if gate_up else param.data
        dst = dst[expert]
        if tp_dim is not None:
            unit = dst.shape[tp_dim]
            loaded = loaded.narrow(tp_dim, self._tp_rank * unit, unit)
        if dst.shape != loaded.shape or dst.dtype != loaded.dtype:
            raise ValueError(
                f"EXL3 expert {expert} {shard} {tuple(param.shape)}: checkpoint "
                f"tensor {tuple(loaded.shape)} {loaded.dtype} != expected "
                f"{tuple(dst.shape)} {dst.dtype}"
            )
        dst.copy_(loaded)
        self._loaded[shard].add(expert)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # With a quantization config, vLLM does not check for parameters the
        # checkpoint never filled; an absent tensor would stay uninitialized.
        E = layer.exl3_num_experts
        for shard in ("w1", "w3", "w2"):
            got = self._loaded[shard]
            if got != set(range(E)):
                raise ValueError(
                    f"EXL3: {E - len(got)} local experts lack {shard} tensors"
                )
        if not (
            bool((layer.w13_cb == self._marker).all())
            and bool((layer.w2_cb == self._marker).all())
        ):
            raise ValueError(
                f"EXL3 MoE expects the {self.codebook} codebook marker on every expert"
            )
        del layer.w13_cb
        del layer.w2_cb
        del self._loaded
        # This rank's slot for every global expert id, -1 where another rank
        # owns the expert. Same layout the kernels read: gate and up share it.
        # Under expert parallelism the router hands out global expert ids;
        # expert_map[global] is this rank's local slot, -1 where another rank
        # owns the expert (the kernels skip those slots).
        self._local_expert_ids = getattr(layer, "expert_map", None)
        if self._local_expert_ids is not None:
            self._local_expert_ids = self._local_expert_ids.to(torch.int32)
        exl3_strip_major_(layer.w13_trellis.data)
        exl3_strip_major_(layer.w2_trellis.data)
        logger.info_once(
            "EXL3 routed experts: %s, K=%d, %s tile order, %d local experts, "
            "decoded in the matmul.",
            self.codebook,
            self.bits,
            "colmajor" if self.colmajor else "sm80",
            E,
        )

    def maybe_make_prepare_finalize(self, routing_tables=None):
        # This method owns permutation, both expert matmuls and the reduction.
        return None

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    def _forward(self, layer, x, topk_ids, topk_weights) -> torch.Tensor:
        return exl3_moe_forward(
            x,
            topk_ids,
            topk_weights,
            layer.w13_trellis,
            layer.w13_suh,
            layer.w13_svh,
            layer.w2_trellis,
            layer.w2_suh,
            layer.w2_svh,
            self.colmajor,
            self.codebook_id,
            self.policy,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if not x.is_cuda or x.dtype != torch.float16 or x.ndim != 2:
            raise TypeError("EXL3 MoE requires CUDA FP16 activations [tokens, hidden].")
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return x.new_empty((0, x.shape[1]))
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        w = topk_weights.to(torch.float32).contiguous()
        if self._local_expert_ids is not None:
            # Expert parallelism: the router hands out global ids. Slots this
            # rank does not own become -1; the kernels skip them and the
            # runner all-reduces the per-rank partial sums.
            ids = self._local_expert_ids[ids.long()]
        # Each launch covers 2 * tokens * topk grid rows (gate + up fused).
        chunk = min(self.MAX_GRID_Y // (2 * ids.shape[1]), self.policy.chunk_tokens)
        if num_tokens <= chunk:
            return self._forward(layer, x, ids, w).to(x.dtype)
        out = torch.empty_like(x)
        for s in range(0, num_tokens, chunk):
            e = min(s + chunk, num_tokens)
            out[s:e] = self._forward(layer, x[s:e], ids[s:e], w[s:e]).to(x.dtype)
        return out

    def apply_monolithic(self, layer, x, router_logits, input_ids=None) -> torch.Tensor:
        raise NotImplementedError("EXL3 MoE is not monolithic.")


# ---------------------------------------------------------------------------
# N-gram embedding rows ("exl3_ngram_trellis", the exllamav3 convert_ngram
# format). One 160-wide tail-biting mul1 ring plus an fp16 scale per row,
# packed as little-endian uint16 words stored int16: word 0 is the scale's
# bit pattern, the remaining dim * K / 16 words hold the ring bitstream in
# which stream bits [i*K, (i+1)*K) are the low K bits of position i's 16-bit
# trellis state (the higher bits are the symbols of the preceding positions).
#     row[i] = mul1_codebook[state_i] * scale + head_bias[head]
# ---------------------------------------------------------------------------

NGRAM_ROW_DIM = 160


def _f16_from_bits(bits: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([bits], dtype=torch.uint16, device=device).view(torch.float16)


@cache
def mul1_codebook(device: torch.device) -> torch.Tensor:
    """All 65536 decoded mul1 values (fp16), bit-exact with the CUDA decoder."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (s * MUL1_MULT) & 0xFFFFFFFF
    bsum = sum((prod >> (8 * i)) & 0xFF for i in range(4))
    h = (0x6400 + bsum).to(torch.int16).view(torch.float16).float()
    k_inv = _f16_from_bits(0x1EEE, device)
    k_bias = _f16_from_bits(0xC931, device)
    return (h * k_inv + k_bias).to(torch.float16)


def ngram_trellis_decode_rows(
    packed: torch.Tensor,
    K: int,
    codebook: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode int16 rings [N, 1 + 160*K/16] to fp32 rows [N, 160] on the
    rings' device (CPU in the PLE offload process), bit-exact with
    exllamav3's ``ngram_codec.dequant_rows``.

    ``bias`` is the per-row head bias [N, 160], gathered by the caller from
    the [heads, 160] table with head = searchsorted(head_offsets, row, right)
    - 1."""
    dim = (packed.shape[1] - 1) * 16 // K
    scales = packed[:, 0].contiguous().view(torch.float16)
    stream = packed[:, 1:].contiguous().view(torch.uint16).to(torch.int64)
    words = stream.shape[1]
    bit = torch.arange(dim, device=stream.device) * K
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
    symbols = (window >> (bit & 15)) & ((1 << K) - 1)
    states = torch.zeros_like(symbols)
    for j in range((15 + K) // K):
        states |= torch.roll(symbols, j, dims=1) << (j * K)
    states &= 0xFFFF
    out = codebook[states].float() * scales.float().unsqueeze(1)
    if bias is not None:
        out = out + bias.float()
    return out
