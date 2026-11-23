# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped NVFP4 and MXFP4 MoE over the skinny QPN kernels (SM70/SM75).

The backend oracle admits compatible configurations by default. Expert weights
are permuted in place at load time into the fragment order of the card's
tensor-core MMA: mma.m8n8k4 on SM70, mma.m16n8k8 from SM75 on, which Turing
runs at twice its m8n8k4 rate. Each layer's weights live on one card, so one
order per card covers every serving path. Device-side
routing handles both scale formats; chunking bounds native CUDA grid dimensions
and temporary bytes without a fixed token or concurrency admission limit.

Activations stay fp16 (w4a16). NVFP4 carries one fp8-e4m3 scale per 16
codes, MXFP4 one E8M0 scale per 32; the codes, their packing and the fragment
order are the same, so both formats share the kernels.
"""

import dataclasses
from dataclasses import dataclass
from enum import IntEnum
from typing import overload

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.sm70.reduction import _mtp_weighted_reduce
from vllm.model_executor.layers.fused_moe.sm70.routing import group_routing
from vllm.model_executor.layers.quantization.utils.csf32_expand import (
    CsfExpertScales,
    expand_csf32_experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.model_executor.layers.quantization.utils.s5_scales import (
    SCALE_BITS,
    PackedScales,
    encode_scales,
    scale_bits_for,
    scale_spread,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

# The grouped operator uses slots as its grid-y dimension.
_CUDA_GRID_Y_LIMIT = 65535
_QPN_MAX_M = 16
_SKINNY_PREFILL_ENABLE = True
_SKINNY_PREFILL_MIN_M = 64
_SKINNY_PREFILL_MAX_CHUNK = 8192
# Slot-row reduction: up to this many tokens the Triton kernel serves the
# rows; past it main's native skinny_weighted_reduce is tried first. V100,
# CUDA graph, bytewise equal outputs: the Triton kernel is faster up to 64
# tokens (1.6 against 2.9 us at 1 token for DeepSeek-V4's shape), about
# even at 128 (11.2 against 11.5 us; GLM-5.3 14.9 against 14.6 us) and
# takes 10 to 29 % longer from 512 tokens on.
_TRITON_REDUCE_MAX_TOKENS = 128
_SKINNY_PREFILL_WS: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_skinny_prefill_ws(
    device: torch.device,
    num_tokens: int,
    num_slots: int,
    num_experts: int,
    inter_dim: int,
    hidden_dim: int,
) -> dict[str, torch.Tensor]:
    """Lazily grow per-device workspace buffers for skinny_moe_qpn_prefill_sm70."""
    ws = _SKINNY_PREFILL_WS.get(device)
    if ws is None:
        ws = {}
        _SKINNY_PREFILL_WS[device] = ws

    def _ensure_1d(key: str, size: int, dtype: torch.dtype) -> torch.Tensor:
        buf = ws.get(key)
        if buf is None or buf.numel() < size:
            buf = torch.empty((size,), dtype=dtype, device=device)
            ws[key] = buf
        return buf

    max_tiles = (num_slots + 63) // 64 + num_experts
    n_slices = (hidden_dim + 127) // 128

    _ensure_1d("counts", num_experts, torch.int32)
    _ensure_1d("offsets", num_experts + 1, torch.int32)
    _ensure_1d("cursors", num_experts, torch.int32)
    _ensure_1d("sorted_tok", num_slots, torch.int32)
    _ensure_1d("sorted_wt", num_slots, torch.float32)
    _ensure_1d("tile_exp", max_tiles, torch.int32)
    _ensure_1d("tile_start", max_tiles, torch.int32)
    _ensure_1d("tile_count", max_tiles, torch.int32)
    _ensure_1d("num_tiles", 1, torch.int32)
    _ensure_1d("act_flat", num_slots * inter_dim, torch.float16)
    _ensure_1d("accum_f32", n_slices * num_tokens * 128, torch.float32)
    return ws


class QpnFragmentOrder(IntEnum):
    """Register order of the packed expert weights, one per MMA shape.

    The values are the native operator's ``fragment_order`` argument.
    """

    M8N8K4 = 0
    M16N8K8 = 1


def qpn_fragment_order(device_id: int | None = None) -> QpnFragmentOrder:
    """The order the given card's kernels read: m16n8k8 where the card has it.

    Without an index the platform answers for the device this process runs on,
    without creating a CUDA context (kernel selection runs in processes that
    must not hold one).
    """
    if current_platform.has_device_capability(75, device_id=device_id):
        return QpnFragmentOrder.M16N8K8
    return QpnFragmentOrder.M8N8K4


def grouped_splitk(k: int, order: QpnFragmentOrder) -> int:
    """Split-K warps per CTA for a GEMM that reduces over ``k``.

    Picks the most preferred specialization the native kernel instantiates
    that divides the actual K groups. Both kernels prefer 8 warps (tuning
    sweeps 2026-10-21); Turing's m16n8k8 kernel takes 4 where 8 would leave a
    warp fewer than 16 groups, Volta's m8n8k4 kernel 16 or 10 where 8 does
    not divide K.
    """
    if order == QpnFragmentOrder.M8N8K4:
        preference: tuple[int, ...] = (8, 16, 10)
    else:
        preference = (8, 4) if k >= 2048 else (4, 8)
    for split in preference:
        if k > 0 and k % 64 == 0 and (k // 16) % split == 0:
            return split
    raise ValueError(f"skinny grouped MoE has no split-K specialization for K={k}")


def _fragment_tables(
    order: QpnFragmentOrder, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where each packed code and scale byte of a tile comes from.

    Returns the output column [32 lanes, 16 codes] and the K offset inside the
    16-code group [32, 16] of every code a lane holds (codes in nibble order,
    low nibble first), and the column [32] of each of a scale group's 32
    scale bytes. The m16n8k8 tables mirror m16n8k8_fp4_column and
    m16n8k8_fp4_k in csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh.
    """
    lane = torch.arange(32, device=device).view(32, 1)
    if order == QpnFragmentOrder.M8N8K4:
        # Lane holds one column; its 16 K values interleaved so the decoder's
        # (i, i + 4) output is the adjacent-k B register pair.
        col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) > 0).long() * 4
        korder = torch.tensor(
            [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15], device=device
        )
        return col.expand(32, 16), korder.view(1, 16).expand(32, 16), col.view(32)
    # Code word w covers A tile w; nibble n sits at column 16w + l/4 + 8(n&1)
    # and K 4(l%4) + 2((n>>1)&1) + (n>>2). Scale byte r is column r/4 + 8(r%4).
    position = torch.arange(16, device=device).view(1, 16)
    word, nibble = position >> 3, position & 7
    col = 16 * word + (lane >> 2) + 8 * (nibble & 1)
    k = 4 * (lane & 3) + 2 * ((nibble >> 1) & 1) + (nibble >> 2)
    entry = torch.arange(32, device=device)
    return col, k, (entry >> 2) + 8 * (entry & 3)


def nvfp4_skinny_scale_reason(
    g1: torch.Tensor,
    g2: torch.Tensor,
    s1: torch.Tensor | None = None,
    s2: torch.Tensor | None = None,
) -> str | None:
    """Check FP16 rebiased global and block factors before weight mutation."""
    if g1.ndim == 2 and g1.shape[1] == 2 and not torch.equal(g1[:, 0], g1[:, 1]):
        return "gate and up global scales require a shared factor"
    for gscales, bscales in ((g1, s1), (g2, s2)):
        if not torch.isfinite(gscales).all() or bool((gscales < 0).any()):
            return "global NVFP4 scales must be finite and nonnegative"
        gm = (gscales.float() * 2**14).half()
        if not torch.isfinite(gm).all():
            return "global NVFP4 scale rebias exceeds FP16 range"
        if bscales is not None and bscales.numel() > 0:
            if bscales.dtype == torch.uint8:
                bs_f = bscales.view(torch.float8_e4m3fn).float()
            else:
                bs_f = bscales.float()
            if not torch.isfinite(bs_f).all():
                return "block NVFP4 scales contain non-finite values"
            gm_eff = (
                gm[:, 0].float()
                if (gm.ndim == 2 and gm.shape[1] == 2)
                else gm.float().reshape(-1)
            )
            if bs_f.shape[0] == gm_eff.shape[0]:
                bs_max = bs_f.abs().reshape(gm_eff.shape[0], -1).amax(dim=1)
            else:
                bs_max = bs_f.abs().amax()
            if not torch.isfinite((bs_max * gm_eff).half()).all():
                return "block * global NVFP4 scale rebias exceeds FP16 range"
    return None


def qpn_scale_entries(order: QpnFragmentOrder, device: torch.device) -> torch.Tensor:
    """Raster position of each tile row's scale byte, int32 [32].

    The inverse of the scale column table of ``_fragment_tables``; the CSF
    expansion writes compressed expert scales through it.
    """
    _, _, scale_col = _fragment_tables(order, device)
    entries = torch.empty(32, dtype=torch.int32, device=device)
    entries[scale_col] = torch.arange(32, dtype=torch.int32, device=device)
    return entries


@overload
def qpn_prepack(
    codes: torch.Tensor,
    scales: None,
    scale_group: int,
    order: QpnFragmentOrder,
) -> tuple[torch.Tensor, None]: ...


@overload
def qpn_prepack(
    codes: torch.Tensor,
    scales: torch.Tensor,
    scale_group: int,
    order: QpnFragmentOrder,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def qpn_prepack(
    codes: torch.Tensor,
    scales: torch.Tensor | None,
    scale_group: int,
    order: QpnFragmentOrder,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Permute one weight matrix into the fragment order the QPN kernels read.

    Codes become [tile N/32][group K/16][lane 32] x 8 bytes, with the nibbles
    placed so that the decoder's (i, i + 4) output pairs are exactly the MMA
    operand registers of the given order; scales become
    [tile N/32][group K/scale_group][32 bytes]. A pure permutation of the
    checkpoint bytes.

    Args:
        codes: [N, K/2] uint8, two e2m1 codes per byte, low nibble first.
        scales: [N, K/scale_group] uint8 scale bytes, or None to permute only
            the codes (compressed scales are expanded into this order later).
        scale_group: codes per scale, 16 for NVFP4 (fp8-e4m3) and 32 for
            MXFP4 (E8M0). The code layout is the same for both: a 32-code
            MXFP4 block is two adjacent 16-code groups sharing one scale.
        order: the MMA fragment order of the card the weights serve on.

    Returns:
        The permuted codes and scales, both flat and contiguous.
    """
    n, k2 = codes.shape
    k = k2 * 2
    if n % 32 or k % 64 or k % scale_group:
        raise ValueError(
            f"QPN prepack needs N % 32 == 0 and K % 64 == 0, got N={n} K={k}"
        )
    dev = codes.device
    tiles, groups = n // 32, k // scale_group
    code_col, code_k, scale_col = _fragment_tables(order, dev)
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(n, k)
    cgroups = k // 16  # code groups: always 16 codes per fragment pair
    g = torch.arange(groups, device=dev)
    cg = torch.arange(cgroups, device=dev)
    kidx = cg.view(cgroups, 1, 1) * 16 + code_k.view(1, 32, 16)
    qc = torch.empty(tiles, cgroups, 32, 8, dtype=torch.uint8, device=dev)
    qs = (
        None
        if scales is None
        else torch.empty(tiles, groups, 32, dtype=torch.uint8, device=dev)
    )
    # Chunk the gather: the int64 index intermediates are 16x the payload,
    # so cap the transients at ~300 MB.
    chunk = max(1, 36864 // max(groups, cgroups))
    for t0 in range(0, tiles, chunk):
        t1 = min(t0 + chunk, tiles)
        tt = t1 - t0
        tile_col = torch.arange(t0, t1, device=dev).view(tt, 1, 1) * 32
        ncol = tile_col + code_col.view(1, 32, 16)
        nb = nib[
            ncol.view(tt, 1, 32, 16).expand(tt, cgroups, 32, 16),
            kidx.view(1, cgroups, 32, 16).expand(tt, cgroups, 32, 16),
        ]
        qc[t0:t1] = nb[..., 0::2] | (nb[..., 1::2] << 4)
        if qs is not None and scales is not None:
            scol = tile_col.view(tt, 1) + scale_col.view(1, 32)
            qs[t0:t1] = scales[
                scol.view(tt, 1, 32).expand(tt, groups, 32),
                g.view(1, groups, 1).expand(tt, groups, 32),
            ]
    del nib
    return qc.view(-1).contiguous(), None if qs is None else qs.view(-1).contiguous()


def _expert_gemm(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    gscale: float,
    n: int,
) -> torch.Tensor:
    """One expert's GEMM at any M, on QPN-prepacked weight fragments."""
    m = x.size(0)
    if m <= _QPN_MAX_M:
        return torch.ops._C.skinny_qpn_gemm_sm70(x, codes, scales, gscale, n)
    return torch.cat(
        [
            torch.ops._C.skinny_qpn_gemm_sm70(
                x[i : i + _QPN_MAX_M], codes, scales, gscale, n
            )
            for i in range(0, m, _QPN_MAX_M)
        ]
    )


def skinny_moe_forward(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scales_u8: torch.Tensor,
    w2_scales_u8: torch.Tensor,
    g1: list[float],
    g2: list[float],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inter_dim: int,
    activation_fn,
) -> None:
    """Per-expert MoE forward; module-level so tests can drive it directly.

    ``activation_fn(out, inp)`` fills ``out`` [m, inter_dim] from ``inp``
    [m, N]; ``g1``/``g2`` are the per-expert multiplicative global scales
    (the reciprocal of the checkpoint's ``weight_global_scale``).
    """
    device = hidden_states.device
    top_k = topk_ids.size(1)
    w_flat = topk_weights.reshape(-1)

    # One host sync for the routing table instead of one per expert.
    slots_per_expert: dict[int, list[int]] = {}
    for slot, expert in enumerate(topk_ids.cpu().flatten().tolist()):
        slots_per_expert.setdefault(expert, []).append(slot)

    output.zero_()
    for expert, slots in slots_per_expert.items():
        slot_idx = torch.tensor(slots, dtype=torch.long, device=device)
        rows = slot_idx // top_k
        x_e = hidden_states.index_select(0, rows)

        y13 = _expert_gemm(
            x_e, w1[expert], w1_scales_u8[expert], g1[expert], w1.size(1)
        )
        inter = torch.empty((x_e.size(0), inter_dim), dtype=y13.dtype, device=device)
        activation_fn(inter, y13)
        y = _expert_gemm(
            inter, w2[expert], w2_scales_u8[expert], g2[expert], w2.size(1)
        )

        y.mul_(w_flat.index_select(0, slot_idx).unsqueeze(1).to(y.dtype))
        output.index_add_(0, rows, y)


# The kernels decode an E8M0 scale byte b as the fp16 bit pattern (b - 112)
# << 10, which is exact only while that exponent field stays inside fp16's
# normal range 1..30.
_E8M0_FP16_MIN = 113
_E8M0_FP16_MAX = 142
# They then multiply that block scale by the expert's global scale times
# 2^14 (the code decoder's exponent re-bias) in fp16, so every true scale
# times 2^14 has to be a power of two fp16 holds, subnormals included.
_DECODE_REBIAS_EXP = 14
_FP16_POW2_MIN_EXP = -24
_FP16_POW2_MAX_EXP = 15


def rebase_e8m0_for_fp16(
    scales_u8: torch.Tensor, *, dry_run: bool = False
) -> torch.Tensor:
    """Shift each expert's E8M0 scales, in place, into the window the kernels
    decode.

    MXFP4 scales are bare powers of two, 2^(b - 127), and span far more than
    fp16 can hold. Adding the same d to every byte of one expert and handing
    2^-d back as that expert's global scale changes nothing numerically, so
    the rebased raster reproduces the checkpoint exactly. Working on the bytes
    in place keeps the load-time peak at the raster itself (a 256-expert
    DeepSeek-V4 layer carries 128 MiB of w13 scales).

    Args:
        scales_u8: E8M0 bytes, [num_experts, ...]; rewritten in place.

    Returns:
        The per-expert global scales (float32, [num_experts]).

    Raises:
        ValueError: if a scale is NaN (0xFF), if an expert's scales span more
            exponents than fp16 decodes exactly, or if a scale lies outside
            the range the kernels' fp16 scale product represents. The raster
            is left untouched then.
    """
    flat = scales_u8.view(scales_u8.size(0), -1)
    if bool((flat == 0xFF).any()):
        raise ValueError("MXFP4 scale raster contains NaN (E8M0 0xFF)")
    lo = flat.amin(dim=1).to(torch.int32)
    hi = flat.amax(dim=1).to(torch.int32)
    product_lo = int(lo.min()) - 127 + _DECODE_REBIAS_EXP
    product_hi = int(hi.max()) - 127 + _DECODE_REBIAS_EXP
    if product_lo < _FP16_POW2_MIN_EXP or product_hi > _FP16_POW2_MAX_EXP:
        raise ValueError(
            f"MXFP4 scales 2^{product_lo - _DECODE_REBIAS_EXP}.."
            f"2^{product_hi - _DECODE_REBIAS_EXP} fall outside what the fp16 "
            f"skinny kernels represent exactly"
        )
    # Lift the smallest scale to the bottom of the decode window, but never
    # so far down that the global scale times 2^14 leaves fp16.
    shift = torch.clamp(
        _E8M0_FP16_MIN - lo, min=_DECODE_REBIAS_EXP - _FP16_POW2_MAX_EXP
    )
    too_wide = hi + shift > _E8M0_FP16_MAX
    if bool(too_wide.any()):
        expert = int(torch.nonzero(too_wide)[0])
        raise ValueError(
            f"MXFP4 scales of expert {expert} span "
            f"{int(hi[expert] - lo[expert])} exponents; the fp16 skinny "
            f"kernels decode at most {_E8M0_FP16_MAX - _E8M0_FP16_MIN} exactly"
        )
    # uint8 addition wraps modulo 256, so a shift of -1 is added as 255; the
    # checks above guarantee every result lands inside 113..142.
    if not dry_run:
        flat.add_((shift % 256).to(torch.uint8).unsqueeze(1))
    return torch.pow(2.0, -shift.to(torch.float32))


@dataclass(frozen=True)
class _ScaleCaches:
    """Per-expert scales in the forms the two serving paths read."""

    # Global scales as host floats (per-expert loop) and as a device tensor
    # (grouped kernel).
    g1: list[float]
    g2: list[float]
    g1_t: torch.Tensor
    g2_t: torch.Tensor
    # Block scale rasters, viewed as the bytes the kernels decode.
    w1_scales_u8: torch.Tensor
    w2_scales_u8: torch.Tensor


def skinny_w1_splitk(
    num_tokens: int,
    hidden_dim: int,
    order: QpnFragmentOrder,
    scale_mode: int = 0,
    *,
    raster: bool = True,
) -> int:
    """Split-K of the w13 projection.

    ``raster=False`` is a projection whose scales are not stored in the raster: packed
    (five- or six-bit) planes have none for the split-K 1, 2 and 4 kernels to read, and
    csf takes the same kernels so a layer gives the same bytes whichever way its scales
    are stored. The shape-driven choice (8, 10, 16 on Volta) replaces the tuned table.
    """
    if raster and order == QpnFragmentOrder.M8N8K4 and hidden_dim == 2048:
        # Empirically tuned on SM70 (V100) for Qwen4-35B-A3B (E=256, K=2048,
        # N_half=128, topk=8) across DFlash2-7 decode widths M=8,16,24,32,48,64.
        if scale_mode == 2:
            # Block-128x128 FP8: FAST_K2048_FP8 splitk=8 (8 KB SMEM, 3-4 CTAs/SM,
            # software-prefetched uint4 + 16-row reuse) wins across M=1..64.
            return 8
        if 6 <= num_tokens <= 12:
            return 8
        if 13 <= num_tokens <= 28:
            return 4
        if num_tokens >= 29:
            return 8
        # The rest of the tuned range keeps the 16 warps main's grouped launch
        # took there; the shape-driven choice below is for the other shapes.
        return 16
    return grouped_splitk(hidden_dim, order)


def skinny_w2_splitk(
    num_tokens: int,
    inter_dim: int,
    order: QpnFragmentOrder,
    *,
    raster: bool = True,
) -> int:
    """Split-K of the w2 projection; ``raster=False`` as in `skinny_w1_splitk`."""
    if raster and order == QpnFragmentOrder.M8N8K4 and inter_dim == 128:
        # Split 1 is the m8n8k4 four-tile kernel (skinny_nvfp4_moe_qpn_w2_nt4).
        return 1
    return grouped_splitk(inter_dim, order)


class Nvfp4SkinnySm70Experts(Nvfp4QuantizationEmulationTritonExperts):
    """NVFP4 MoE over the skinny QPN kernels on fragment-order expert weights."""

    def __init__(self, moe_config, quant_config):
        # Skip the emulation __init__ (its "dequantize on the fly" warnings
        # would be wrong here) but keep its scale stashing: the uint8 scale
        # rasters move out of the quant config so no base-class path
        # mistakes them for fp scales.
        TritonExperts.__init__(self, moe_config, quant_config)
        logger.info_once(
            "Using %s MoE backend: skinny QPN FP4 kernels on fragment-order "
            "expert weights, fp16 activations.",
            type(self).__name__,
        )
        w1_scale, w2_scale = self.quant_config.w1_scale, self.quant_config.w2_scale
        assert w1_scale is not None and w2_scale is not None, (
            "skinny NVFP4 MoE needs the checkpoint's block scales"
        )
        self._w1_block_scales: torch.Tensor = w1_scale
        self._w2_block_scales: torch.Tensor = w2_scale
        # 0 = NVFP4 (fp8-e4m3 per 16 codes), 1 = MXFP4 (E8M0 per 32)
        self._scale_mode: int = 0
        self._w13_scale_mode: int = 0
        # From this worker's own card: a node may mix card generations.
        self._fragment_order = qpn_fragment_order(
            torch.accelerator.current_device_index()
        )
        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None
        self.quantization_emulation = False
        # Built on first apply (weights live on the GPU then).
        self._scale_caches: _ScaleCaches | None = None
        # csf_32x2_v1 planes (w13, w2): the block scales above are then shared
        # rasters that each grouped call fills for its routed experts.
        self._csf_planes: (
            tuple[CsfExpertScales | None, CsfExpertScales | None] | None
        ) = None
        self._csf_scale_entries: torch.Tensor | None = None
        # The same scales as five- or six-bit planes (s5_scales.py), which the
        # kernels read in place; a projection whose rows span more than six bits
        # carry keeps its csf planes (above) and is expanded to the raster per call.
        self._packed_scales: tuple[PackedScales | None, PackedScales | None] | None = (
            None
        )

    def attach_csf_scales(self, w13: CsfExpertScales, w2: CsfExpertScales) -> None:
        """Serve compressed expert scales; call before process_weights_after_loading."""
        self._csf_planes = (w13, w2)
        self._csf_scale_entries = qpn_scale_entries(
            self._fragment_order, w13.bases.device
        )

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        # w4a16: activations are never quantized.
        return None

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return weight_key == kNvfp4Static and activation_key in (None, kNvfp4Dynamic)

    @staticmethod
    def _mxfp4_foldable(scales_u8: torch.Tensor) -> bool:
        """True when the NVFP4 scale raster is MXFP4 in disguise.

        NVFP4 ships one fp8-e4m3 scale per 16 codes. A checkpoint converted
        from MXFP4 has every scale duplicated across the two halves of its
        32-code block, and all scales are exact powers of two -- that is what
        an E8M0 exponent becomes when written as fp8. In that case only half
        the raster carries information and the kernel can read it as MXFP4.
        """
        # Byte arithmetic only: converting the whole raster to float costs
        # gigabytes of transients mid-load (256 experts per layer).
        # fp8-e4m3 is [sign:1][exp:4][mantissa:3]; a power of two has zero
        # mantissa, and the scales are positive.
        b = scales_u8.reshape(-1)
        if b.numel() % 2 or b.numel() == 0:
            return False
        if bool((b & 0x87).any()) or bool((b == 0).any()):
            # Zero is not an E8M0 power of two. Folding it would turn a zero
            # scale into 2^-7 and change the checkpoint's weights.
            return False
        pairs = b.view(-1, 2)
        return bool(torch.equal(pairs[:, 0], pairs[:, 1]))

    @staticmethod
    def _release_by_storage(
        layer: torch.nn.Module, tensors: tuple[torch.Tensor, ...]
    ) -> None:
        """Empty every layer parameter/buffer backed by these tensors."""
        ptrs = {t.untyped_storage().data_ptr() for t in tensors}
        freed = 0
        for holder in (layer._parameters, layer._buffers):
            for name, val in list(holder.items()):
                if val is None:
                    continue
                data = val.data if isinstance(val, torch.nn.Parameter) else val
                if data.numel() and data.untyped_storage().data_ptr() in ptrs:
                    freed += data.numel()
                    empty = data.new_empty(0)
                    if isinstance(val, torch.nn.Parameter):
                        val.data = empty
                    else:
                        holder[name] = empty
        for attr in ("w1_scale", "w2_scale"):
            if getattr(layer, attr, None) is not None:
                setattr(layer, attr, None)
        if freed:
            torch.accelerator.empty_cache()
            logger.info_once(
                "Skinny MoE: released %.2f MiB of full-length scale rasters",
                freed / 2**20,
            )

    @staticmethod
    def _fold_to_e8m0(scales_u8: torch.Tensor) -> torch.Tensor:
        """Drop the duplicate half and rewrite as E8M0 (value = 2^(b-127)).

        With a zero mantissa, fp8-e4m3 is 2^(e-7) where e = byte >> 3, so the
        E8M0 byte is e + 120. Pure integer work, no float transients.
        """
        half = scales_u8[..., ::2]
        return ((half >> 3) + 120).to(torch.uint8).contiguous()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Re-permute expert weights + scale rasters into QPN fragment
        order, in place (byte-equal permutation; shapes and footprint
        unchanged). Runs once per layer during weight loading, before the
        KV-cache pool is reserved, so the per-expert transients are safe.
        Every serving path below reads this layout; there is no
        checkpoint-layout copy left afterwards.
        """
        w13, w2 = layer.w13_weight.data, layer.w2_weight.data
        for name, w in (("w13", w13), ("w2", w2)):
            if w.size(1) % 32 or (w.size(2) * 2) % 64:
                raise RuntimeError(
                    f"skinny NVFP4 MoE requires QPN-eligible expert shapes "
                    f"(N % 32, K % 64); got {name} N={w.size(1)} "
                    f"K={w.size(2) * 2}"
                )
        if self._csf_planes is not None:
            # The shared rasters take the expanded scales in this card's order.
            for e in range(w13.size(0)):
                w13[e].view(-1).copy_(
                    qpn_prepack(w13[e], None, 16, self._fragment_order)[0]
                )
                w2[e].view(-1).copy_(
                    qpn_prepack(w2[e], None, 16, self._fragment_order)[0]
                )
            self._packed_scales = self._csf_to_packed()
            logger.info_once(
                "Skinny MoE: expert codes re-permuted to QPN fragment order; "
                "csf_32x2_v1 scales re-encoded as bit planes (%d experts)",
                w13.size(0),
            )
            return
        s13, s2, sg = self._scale_rasters(layer)
        order = self._fragment_order
        # The vec4 w13 layout pairs gate and up tiles for the w13+SiLU and
        # prefill kernels, which read the m8n8k4 order only.
        use_w13_vec4 = (
            order == QpnFragmentOrder.M8N8K4
            and sg == 16
            and w13.size(1) % 64 == 0
            and (w13.size(2) * 2) % 64 == 0
            and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
            and hasattr(torch.ops._C, "skinny_moe_qpn_prefill_sm70")
        )
        half_tiles = (w13.size(1) >> 5) >> 1
        g_w13 = (w13.size(2) * 2) >> 4
        for e in range(w13.size(0)):
            qc, qs = qpn_prepack(w13[e], s13[e], sg, order)
            if use_w13_vec4:
                qc = (
                    qc.view(2, half_tiles, g_w13, 32, 8)
                    .permute(1, 2, 3, 0, 4)
                    .reshape(-1)
                )
                qs = (
                    qs.view(2, half_tiles, g_w13 >> 1, 2, 32)
                    .permute(1, 2, 4, 3, 0)
                    .reshape(-1)
                )
            w13[e].view(-1).copy_(qc)
            s13[e].view(-1).copy_(qs)
            qc, qs = qpn_prepack(w2[e], s2[e], sg, order)
            w2[e].view(-1).copy_(qc)
            s2[e].view(-1).copy_(qs)
        if sg == 32:
            self._w1_block_scales = s13
            self._w2_block_scales = s2
            self._scale_mode = 1
            self._w13_scale_mode = 1
        elif use_w13_vec4:
            self._w13_scale_mode = 3
        else:
            self._w13_scale_mode = 0
        logger.info_once(
            "Skinny MoE: expert weights re-permuted to %s fragment order in "
            "place (%d experts, one scale per %d codes, w13_vec4=%s)",
            order.name.lower(),
            w13.size(0),
            sg,
            use_w13_vec4,
        )

    def _csf_to_packed(
        self,
    ) -> tuple[PackedScales | None, PackedScales | None]:
        """Re-encode the csf planes as bit planes where the rows fit.

        Each projection set is expanded for all experts into its shared raster
        (the expansion kernel the csf planes always went through) and measured;
        a set is packed in the smallest width that carries its widest row
        (`scale_bits_for`) and its csf planes are dropped, a set no width carries
        keeps them.
        """
        assert self._csf_planes is not None and self._csf_scale_entries is not None
        scales = self._get_scale_caches()
        converted: list[PackedScales | None] = []
        kept: list[CsfExpertScales | None] = []
        spreads: list[int] = []
        for planes, raster in zip(
            self._csf_planes, (scales.w1_scales_u8, scales.w2_scales_u8)
        ):
            assert planes is not None
            experts = raster.shape[0]
            routed = torch.arange(experts, dtype=torch.int32, device=raster.device)
            expand_csf32_experts(
                raster.view(experts, -1),
                planes,
                routed,
                torch.arange(experts + 1, dtype=torch.int32, device=raster.device),
                self._csf_scale_entries,
            )
            spread = scale_spread(raster.view(experts, -1), planes.groups)
            spreads.append(spread)
            bits = scale_bits_for(spread)
            converted.append(
                None
                if bits is None
                else encode_scales(raster.view(experts, -1), planes.groups, bits)
            )
            kept.append(planes if bits is None else None)
        if all(plane is None for plane in kept):
            self._csf_planes = None
            self._csf_scale_entries = None
        else:
            self._csf_planes = (kept[0], kept[1])
        if any(plane is not None for plane in kept):
            logger.info(
                "Skinny MoE: csf scales stay compressed where %d bits do not "
                "carry them (row spans %d / %d)",
                SCALE_BITS[-1],
                spreads[0],
                spreads[1],
            )
        self._release_rasters((converted[0], converted[1]))
        return converted[0], converted[1]

    def _release_rasters(
        self, packed: tuple[PackedScales | None, PackedScales | None]
    ) -> None:
        """Let go of the shared raster of every projection now served from bit
        planes (the kernels read the planes and ignore the raster argument); the
        last layer of a card to do so frees the raster."""
        caches = self._get_scale_caches()
        placeholder = caches.w1_scales_u8.new_empty(0)
        if packed[0] is not None:
            self._w1_block_scales = placeholder
            self.quant_config._w1.scale = placeholder
            caches = dataclasses.replace(caches, w1_scales_u8=placeholder)
        if packed[1] is not None:
            self._w2_block_scales = placeholder
            self.quant_config._w2.scale = placeholder
            caches = dataclasses.replace(caches, w2_scales_u8=placeholder)
        self._scale_caches = caches

    def scale_rasters_released(self) -> tuple[bool, bool]:
        """Which projections no longer need a raster (served from bit planes)."""
        packed = self._packed_scales or (None, None)
        return packed[0] is not None, packed[1] is not None

    def _scale_rasters(
        self, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return the w13/w2 scale rasters as bytes and their group size."""
        s13 = self._w1_block_scales.view(torch.uint8)
        s2 = self._w2_block_scales.view(torch.uint8)
        # MXFP4 keeps one scale per 32 codes where NVFP4 has one per 16. When
        # the raster is MXFP4 in disguise, half of it is redundant: fold it and
        # hand the kernel the shorter table. The codes are untouched either way
        # -- a 32-code MXFP4 block is two adjacent 16-code groups.
        if self._mxfp4_foldable(s13) and self._mxfp4_foldable(s2):
            full13, full2 = s13, s2
            s13 = self._fold_to_e8m0(s13)
            s2 = self._fold_to_e8m0(s2)
            # Release the full-length rasters. Dropping our own reference is
            # not enough: the layer still holds the parameters they came from,
            # so the folded copy would sit on top of the original instead of
            # replacing it (measured: 1.9 GiB per stage LOST, not gained).
            # Match by storage pointer rather than by attribute name.
            self._release_by_storage(layer, (full13, full2))
            del full13, full2
            logger.info_once(
                "Skinny MoE: scale rasters folded to MXFP4 (one E8M0 scale per "
                "32 codes), halving scale memory for %d experts",
                s13.size(0),
            )
            return s13, s2, 32
        return s13, s2, 16

    @staticmethod
    def _supports_current_device() -> bool:
        # The kernels run mma.m8n8k4 on SM70 and m16n8k8 on SM75, tested on
        # both. The capability comes from this worker's own device: on a node
        # that mixes card generations, device 0 answers for another card.
        if not current_platform.is_cuda() or not torch.accelerator.is_available():
            return False
        device_id = torch.accelerator.current_device_index()
        return any(
            current_platform.is_device_capability(cap, device_id=device_id)
            for cap in ((7, 0), (7, 5))
        )

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        from vllm.config import get_current_vllm_config

        if not cls._supports_current_device():
            return False, "requires an SM70 or SM75 CUDA device"
        kernel_config = get_current_vllm_config().kernel_config
        # Record consultation before the disable check: enabled and disabled
        # executions of a loaded MoE family require distinct compiled graphs.
        kernel_config.sm70_skinny_moe_applicable = True
        if not kernel_config.sm70_skinny_moe:
            return False, "disabled by kernel_config.sm70_skinny_moe"
        order = qpn_fragment_order()
        for name, k in (
            ("hidden", moe_config.hidden_dim),
            ("intermediate", moe_config.intermediate_size_per_partition),
        ):
            try:
                grouped_splitk(k, order)
            except ValueError as exc:
                return False, f"{name} dimension: {exc}"
        if moe_config.in_dtype != torch.float16:
            return False, "requires FP16 activations"
        if moe_config.has_bias:
            return False, "expert bias is unsupported"
        if moe_config.is_lora_enabled:
            return False, "LoRA is unsupported"
        if moe_config.apply_router_weight_on_input:
            return False, "input-side router weighting is unsupported"
        if not 0 < moe_config.experts_per_token <= _CUDA_GRID_Y_LIMIT:
            return False, "requires a positive routing width"
        if moe_config.moe_parallel_config.ep_size > 1:
            return False, "expert-parallel routing is unsupported"
        if moe_config.moe_parallel_config.enable_eplb:
            return False, "expert load balancing is unsupported"
        if not hasattr(torch.ops._C, "skinny_moe_qpn_sm70"):
            return False, "native skinny MoE operator is missing"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # The per-expert loop allocates its own small transients; only the
        # fused output buffer is needed from the framework.
        return ((8,), (8,), (M, K))

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        num_tokens = hidden_states.size(0)
        if num_tokens == 0:
            return
        inter_dim = self.adjust_N_for_activation(w1.size(1), activation)
        hidden_dim = hidden_states.size(1)
        if (
            _SKINNY_PREFILL_ENABLE
            and num_tokens >= _SKINNY_PREFILL_MIN_M
            and activation == MoEActivation.SILU
            and expert_map is None
            and not apply_router_weight_on_input
            and hidden_states.dtype == torch.float16
            and output.dtype == torch.float16
            and w1.dtype == torch.uint8
            and w1.size(1) == 2 * inter_dim
            and w2.size(1) == hidden_dim
            and hidden_dim % 32 == 0
            and inter_dim % 32 == 0
            and self._volta_prefill_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            for start in range(0, num_tokens, _SKINNY_PREFILL_MAX_CHUNK):
                end = min(start + _SKINNY_PREFILL_MAX_CHUNK, num_tokens)
                self._apply_prefill(
                    output[start:end],
                    hidden_states[start:end],
                    w1,
                    w2,
                    topk_weights[start:end],
                    topk_ids[start:end],
                    inter_dim,
                )
            return

        # Grid-y is the native routing limit, independent of model, TP or
        # concurrency. Chunking also bounds slot-major temporary allocations.
        top_k = topk_ids.size(1)
        if not 0 < top_k <= _CUDA_GRID_Y_LIMIT:
            raise ValueError("routing width exceeds the native CUDA grid-y limit")
        bytes_per_token = top_k * 2 * (w1.size(1) + w2.size(1))
        chunk = min(_CUDA_GRID_Y_LIMIT // top_k, max(1, (128 << 20) // bytes_per_token))
        for start in range(0, num_tokens, chunk):
            end = start + chunk
            self._apply_grouped(
                output[start:end],
                hidden_states[start:end].contiguous(),
                w1,
                w2,
                topk_weights[start:end],
                topk_ids[start:end],
                activation,
                expert_map,
                apply_router_weight_on_input,
            )

    def _swiglu_limit(self) -> float:
        """The layer's gemm1_clamp_limit for the kernels with a built-in SwiGLU.

        The fused w13 + SiLU kernel and the prefill kernel apply it as
        swiglu_limit_func does; 0.0 means no limit (DeepSeek-V4 and GLM-5.3
        set 10.0).
        """
        limit = self.quant_config.gemm1_clamp_limit
        return 0.0 if limit is None else float(limit)

    def scale_raster_stored(self) -> bool:
        """Whether the shared scale raster holds every expert's scales as stored.

        Compressed (csf) scales reach the raster only for the experts the grouped
        operator routes to, and packed (five- or six-bit) scales never do: the
        kernels that read the raster directly (the Volta prefill operator, the
        Qwen4 fused decode) must stay away from both.
        """
        return self._csf_planes is None and self._packed_scales is None

    def _volta_prefill_available(self) -> bool:
        # The prefill operator reads the m8n8k4 fragment order only; weights
        # packed for another card's MMA (m16n8k8 on SM75) go through the
        # grouped operator, which takes the order as an argument. It also reads
        # the scale raster of every expert as stored (`scale_raster_stored`).
        return (
            self._fragment_order == QpnFragmentOrder.M8N8K4
            and self.scale_raster_stored()
            and hasattr(torch.ops._C, "skinny_moe_qpn_prefill_sm70")
        )

    def maybe_apply_prefill_with_shared(
        self,
        layer: torch.nn.Module,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        shared_experts,
    ) -> torch.Tensor | None:
        """Fast SM70 prefill MoE with fused shared-expert gate+add & TP4 RS IPC."""
        num_tokens = hidden_states.size(0)
        pending_gl: torch.Tensor | None = None
        pending_sh: torch.Tensor | None = None
        pending_shared_mlp = None
        pending_gl_consumed = False
        if shared_experts is not None and num_tokens >= _SKINNY_PREFILL_MIN_M:
            pending_shared_mlp = getattr(shared_experts, "_layer", None)
            if bool(getattr(pending_shared_mlp, "_fn_defer_gate_to_moe", False)):
                from vllm._sm70_flashnext_prefill_ops import (
                    pop_pending_shared_gate_logits,
                )

                down_proj = getattr(pending_shared_mlp, "down_proj", None)
                down_w = getattr(down_proj, "weight", None)
                if isinstance(down_w, torch.Tensor):
                    pending_gl = pop_pending_shared_gate_logits(
                        hidden_states.device.index or 0, int(down_w.data_ptr())
                    )
                    sh_out = getattr(shared_experts, "_output", None)
                    sh_idx = getattr(shared_experts, "_output_idx", 0)
                    if isinstance(sh_out, (list, tuple)) and sh_idx < len(sh_out):
                        pending_sh = sh_out[sh_idx]

        def _flush_pending_shared_gate() -> None:
            nonlocal pending_gl_consumed
            if (
                not pending_gl_consumed
                and pending_gl is not None
                and isinstance(pending_sh, torch.Tensor)
                and pending_gl.shape[0] == pending_sh.shape[0]
            ):
                torch.ops.vllm_sm70_fn_prefill.shared_gate_mul_inplace(
                    pending_sh, pending_gl
                )
                pending_gl_consumed = True

        if num_tokens == 0:
            _flush_pending_shared_gate()
            return None

        inter_dim = self.adjust_N_for_activation(w1.size(1), activation)
        hidden_dim = hidden_states.size(1)
        if not (
            _SKINNY_PREFILL_ENABLE
            and num_tokens >= _SKINNY_PREFILL_MIN_M
            and activation == MoEActivation.SILU
            and expert_map is None
            and not apply_router_weight_on_input
            and hidden_states.dtype == torch.float16
            and w1.dtype == torch.uint8
            and w1.size(1) == 2 * inter_dim
            and w2.size(1) == hidden_dim
            and hidden_dim % 32 == 0
            and inter_dim % 32 == 0
            and self._volta_prefill_available()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and shared_experts is not None
        ):
            _flush_pending_shared_gate()
            return None

        runner = getattr(layer, "runner", None)
        sh_out = getattr(shared_experts, "_output", None)
        sh_idx = getattr(shared_experts, "_output_idx", 0)
        sh = (
            sh_out[sh_idx]
            if isinstance(sh_out, (list, tuple)) and sh_idx < len(sh_out)
            else None
        )
        shared_mlp = pending_shared_mlp or getattr(shared_experts, "_layer", None)
        if pending_gl is None and shared_mlp is not None:
            from vllm._sm70_flashnext_prefill_ops import (
                pop_pending_shared_gate_logits,
            )

            down_proj = getattr(shared_mlp, "down_proj", None)
            down_w = getattr(down_proj, "weight", None)
            if isinstance(down_w, torch.Tensor):
                pending_gl = pop_pending_shared_gate_logits(
                    hidden_states.device.index or 0, int(down_w.data_ptr())
                )
                pending_sh = sh

        shared_ok = (
            runner is not None
            and getattr(runner, "routed_scaling_factor", 1.0) == 1.0
            and not getattr(runner, "_fused_output_is_reduced", False)
            and getattr(runner, "routed_output_transform", None) is None
            and isinstance(sh, torch.Tensor)
            and sh.shape == (num_tokens, hidden_dim)
            and sh.dtype == torch.float16
            and sh.device == hidden_states.device
            and sh.is_contiguous()
            and (
                pending_gl is None
                or (
                    pending_gl.dtype == torch.float16
                    and pending_gl.is_contiguous()
                    and pending_gl.numel() >= num_tokens
                )
            )
        )
        if not shared_ok:
            _flush_pending_shared_gate()
            return None
        assert runner is not None and isinstance(sh, torch.Tensor)

        # Case A: TP4 HC sequence-parallel direct-to-RS-IPC fused shared+routed
        if num_tokens >= 320 and getattr(layer, "_hc_prefill_peer_consumer", False):
            from vllm._sm70_flashnext_prefill_ops import (
                has_sm70_flashnext_prefill_ops,
            )
            from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
                hc_prefill_sequence_parallel_active,
            )
            from vllm.runtime_resources import current_runtime_resources

            resources = current_runtime_resources()
            owner = resources.get("hc_prefill_peer") if resources is not None else None
            if (
                has_sm70_flashnext_prefill_ops()
                and hc_prefill_sequence_parallel_active()
                and owner is not None
                and getattr(owner, "p2p_enabled", False)
            ):
                padded_rows = ((num_tokens + 3) // 4) * 4
                ipc_view = owner.get_next_rs_view(padded_rows)
                if ipc_view is not None:
                    if shared_mlp is not None:
                        shared_mlp._fn_defer_gate_to_moe = True
                    for start in range(0, num_tokens, _SKINNY_PREFILL_MAX_CHUNK):
                        end = min(start + _SKINNY_PREFILL_MAX_CHUNK, num_tokens)
                        out_end = padded_rows if end == num_tokens else end
                        self._apply_prefill(
                            ipc_view[start:out_end],
                            hidden_states[start:end],
                            w1,
                            w2,
                            topk_weights[start:end],
                            topk_ids[start:end],
                            inter_dim,
                            shared_out=sh[start:end],
                            shared_gate_logits=(
                                pending_gl[start:end]
                                if pending_gl is not None
                                else None
                            ),
                            scale_0125=True,
                        )
                    pending_gl_consumed = True
                    out = ipc_view[:num_tokens]
                    owner.mark_rs_prestaged(
                        int(out.data_ptr()),
                        int(sh.data_ptr()),
                        True,
                        int(ipc_view.data_ptr()),
                        False,
                    )
                    logger.info_once(
                        "SM70 skinny NVFP4 prefill MoE direct-to-RS-IPC "
                        "(fused shared*sigmoid(gate)+routed*0.125f) enabled."
                    )
                    return out

        # Case B: TP1/TP2 fused shared*sigmoid(gate)+routed in epilogue
        # Only when eager moe_runner can elide the external shared+routed add.
        if getattr(runner, "output_transform", None) is not None or getattr(
            runner, "_sm70_compiled_graph_keeps_shared_add", False
        ):
            _flush_pending_shared_gate()
            return None
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if shared_mlp is not None and has_sm70_flashnext_prefill_ops():
            shared_mlp._fn_defer_gate_to_moe = True
        out = torch.empty(
            (num_tokens, hidden_dim), dtype=torch.float16, device=hidden_states.device
        )
        for start in range(0, num_tokens, _SKINNY_PREFILL_MAX_CHUNK):
            end = min(start + _SKINNY_PREFILL_MAX_CHUNK, num_tokens)
            self._apply_prefill(
                out[start:end],
                hidden_states[start:end],
                w1,
                w2,
                topk_weights[start:end],
                topk_ids[start:end],
                inter_dim,
                shared_out=sh[start:end],
                shared_gate_logits=(
                    pending_gl[start:end] if pending_gl is not None else None
                ),
                scale_0125=False,
            )
        pending_gl_consumed = True
        runner._sm70_shared_fused_in_routed_ptr = int(out.data_ptr())
        logger.info_once(
            "SM70 skinny NVFP4 prefill MoE fused shared*sigmoid(gate)+routed enabled."
        )
        return out

    def _apply_prefill(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        inter_dim: int,
        *,
        shared_out: torch.Tensor | None = None,
        shared_gate_logits: torch.Tensor | None = None,
        scale_0125: bool = False,
    ) -> None:
        scales = self._get_scale_caches()
        num_tokens, top_k = topk_ids.shape
        num_slots = num_tokens * top_k
        hidden_dim = hidden_states.size(1)
        num_experts = scales.g2_t.size(0)

        x_c = hidden_states.contiguous()
        out_is_contig = output.is_contiguous()
        out_c = output if out_is_contig else torch.empty_like(output)
        ids_c = (
            topk_ids
            if (
                topk_ids.dtype in (torch.int32, torch.int64)
                and topk_ids.is_contiguous()
            )
            else topk_ids.to(torch.int32).contiguous()
        )
        wts_c = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
        sh_c = shared_out.contiguous() if shared_out is not None else None
        gl_c = (
            shared_gate_logits.contiguous() if shared_gate_logits is not None else None
        )

        ws = _get_skinny_prefill_ws(
            x_c.device,
            num_tokens,
            num_slots,
            num_experts,
            inter_dim,
            hidden_dim,
        )
        ws_act = ws["act_flat"][: num_slots * inter_dim].view(num_slots, inter_dim)
        torch.ops._C.skinny_moe_qpn_prefill_sm70(
            out_c,
            x_c,
            ids_c,
            wts_c,
            w1,
            scales.w1_scales_u8,
            scales.g1_t,
            w2,
            scales.w2_scales_u8,
            scales.g2_t,
            ws["counts"],
            ws["offsets"],
            ws["cursors"],
            ws["sorted_tok"],
            ws["sorted_wt"],
            ws["tile_exp"],
            ws["tile_start"],
            ws["tile_count"],
            ws["num_tiles"],
            ws_act,
            ws["accum_f32"],
            getattr(self, "_w13_scale_mode", self._scale_mode),
            sh_c,
            gl_c,
            scale_0125,
            self._swiglu_limit(),
        )
        if not out_is_contig:
            output.copy_(out_c)

    def _check_apply_args(
        self, w1, hidden_states, expert_map, apply_router_weight_on_input
    ):
        assert w1.dtype == torch.uint8
        assert hidden_states.dtype == torch.float16, (
            f"skinny NVFP4 kernels take fp16 activations, got {hidden_states.dtype}"
        )
        if expert_map is not None:
            raise NotImplementedError(
                "Per-expert skinny NVFP4 MoE does not support expert parallelism."
            )
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "Per-expert skinny NVFP4 MoE does not support "
                "apply_router_weight_on_input."
            )

    def _get_scale_caches(self) -> _ScaleCaches:
        if self._scale_caches is None:
            g1, g2 = self.quant_config.g1_alphas, self.quant_config.g2_alphas
            assert g1 is not None and g2 is not None, (
                "skinny NVFP4 MoE needs the checkpoint's global scales"
            )
            self._scale_caches = _ScaleCaches(
                g1=g1.cpu().tolist(),
                g2=g2.cpu().tolist(),
                g1_t=g1.to(torch.float32).contiguous(),
                g2_t=g2.to(torch.float32).contiguous(),
                w1_scales_u8=self._w1_block_scales.view(torch.uint8),
                w2_scales_u8=self._w2_block_scales.view(torch.uint8),
            )
        return self._scale_caches

    def _apply_grouped(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        expert_map,
        apply_router_weight_on_input,
    ):
        self._check_apply_args(
            w1, hidden_states, expert_map, apply_router_weight_on_input
        )
        scales = self._get_scale_caches()
        num_tokens, top_k = topk_ids.shape
        inter_dim = self.adjust_N_for_activation(w1.size(1), activation)
        device = hidden_states.device
        # Compact device-side routing (all fixed shapes, CUDA-graph safe): the
        # kernel launches min(S, experts) group rows and skips the empty ones.
        num_slots = topk_ids.numel()
        from vllm import _custom_ops as ops

        planned = ops.try_native_plan_skinny_routes_e256(topk_ids, w1.size(0))
        if planned is not None:
            perm, gids32, goff32 = planned
        else:
            perm, gids32, goff32 = group_routing(topk_ids)
        packed_w13, packed_w2 = self._packed_scales or (None, None)
        if self._csf_planes is not None:
            # Projections without bit planes: csf expanded to the raster here.
            assert self._csf_scale_entries is not None
            for planes, raster, packed, projection in (
                (self._csf_planes[0], scales.w1_scales_u8, packed_w13, w1),
                (self._csf_planes[1], scales.w2_scales_u8, packed_w2, w2),
            ):
                if packed is None and planes is not None:
                    expand_csf32_experts(
                        raster.view(projection.size(0), -1),
                        planes,
                        gids32,
                        goff32,
                        self._csf_scale_entries,
                    )
        inter = torch.empty(
            (num_slots, inter_dim), dtype=hidden_states.dtype, device=device
        )
        # Main's raster kernels (fused w13+SiLU, split-K 1, 2 and 4) round differently
        # from the grouped operator. Packed planes have no raster for them; csf, whose
        # raster holds only the routed experts, keeps away from them as well, so a layer
        # gives the same bytes whichever way its scales are stored.
        csf13, csf2 = self._csf_planes or (None, None)
        w13_raster = packed_w13 is None and csf13 is None
        w2_raster = packed_w2 is None and csf2 is None
        w1_splitk = skinny_w1_splitk(
            num_tokens,
            hidden_states.size(1),
            self._fragment_order,
            self._scale_mode,
            raster=w13_raster,
        )
        if (
            self._fragment_order == QpnFragmentOrder.M8N8K4
            and activation == MoEActivation.SILU
            and (num_tokens <= 256 or self._w13_scale_mode == 3)
            and inter_dim % 32 == 0
            and w1.size(1) == inter_dim * 2
            and w1_splitk in (4, 8, 10, 16)
            and w13_raster
            and hasattr(torch.ops._C, "skinny_moe_qpn_w13_silu_sm70")
        ):
            torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
                hidden_states,
                w1,
                scales.w1_scales_u8,
                scales.g1_t,
                perm,
                gids32,
                goff32,
                top_k,
                inter,
                num_tokens,
                w1_splitk,
                getattr(self, "_w13_scale_mode", self._scale_mode),
                self._swiglu_limit(),
            )
        else:
            y13 = torch.empty(
                (num_slots, w1.size(1)), dtype=hidden_states.dtype, device=device
            )
            torch.ops._C.skinny_moe_qpn_sm70(
                hidden_states,
                w1,
                scales.w1_scales_u8,
                scales.g1_t,
                perm,
                gids32,
                goff32,
                top_k,
                y13,
                False,
                num_tokens,
                w1_splitk,
                self._scale_mode,
                self._fragment_order,
                None if packed_w13 is None else packed_w13.base,
                None if packed_w13 is None else packed_w13.nib,
                None if packed_w13 is None else packed_w13.hi,
            )
            self.activation(activation, inter, y13)
        y2 = torch.empty((num_slots, w2.size(1)), dtype=inter.dtype, device=device)
        w2_splitk = skinny_w2_splitk(
            num_tokens, inter_dim, self._fragment_order, raster=w2_raster
        )
        torch.ops._C.skinny_moe_qpn_sm70(
            inter,
            w2,
            scales.w2_scales_u8,
            scales.g2_t,
            perm,
            gids32,
            goff32,
            top_k,
            y2,
            True,
            num_tokens,
            w2_splitk,
            self._scale_mode,
            self._fragment_order,
            None if packed_w2 is None else packed_w2.base,
            None if packed_w2 is None else packed_w2.nib,
            None if packed_w2 is None else packed_w2.hi,
        )
        y2_3d = y2.view(num_tokens, top_k, -1)
        # One pass over the slot rows straight into the output (the reduction
        # moe_unpermute computes) instead of writing and re-reading two FP32
        # copies of y2. Short chunks take the Triton kernel; longer ones first
        # try main's native kernel, which is faster there.
        if num_tokens <= _TRITON_REDUCE_MAX_TOKENS or not (
            ops.try_native_skinny_weighted_reduce(output, y2_3d, topk_weights)
        ):
            _mtp_weighted_reduce(y2, topk_weights, output)


class Mxfp4SkinnySm70Experts(Nvfp4SkinnySm70Experts):
    """MXFP4 MoE through the same skinny kernels, in their E8M0 scale mode.

    MXFP4 differs from NVFP4 only in the scale raster: one E8M0 exponent per
    32 codes instead of an fp8 scale per 16. The codes, their packing and
    the fragment order are identical. The oracle hands over rasters already
    rebased by :func:`rebase_e8m0_for_fp16`, with the per-expert global
    scales as ``g1_alphas``/``g2_alphas``.
    """

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, None)

    def _scale_rasters(
        self, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        return (
            self._w1_block_scales.view(torch.uint8),
            self._w2_block_scales.view(torch.uint8),
            32,
        )


def skinny_backend_admitted(moe_config, *, mxfp4: bool = False) -> bool:
    """Reuse the oracle's capability contract before an SM70 legacy override."""
    from vllm.config import get_current_vllm_config

    cls = Mxfp4SkinnySm70Experts if mxfp4 else Nvfp4SkinnySm70Experts
    if not cls._supports_current_device():
        return False
    supported, reason = cls.is_supported_config(
        cls,
        moe_config,
        kMxfp4Static if mxfp4 else kNvfp4Static,
        None,
        mk.FusedMoEActivationFormat.Standard,
    )
    key = (
        f"{cls.__name__}:{moe_config.hidden_dim}:"
        f"{moe_config.intermediate_size_per_partition}"
    )
    get_current_vllm_config().kernel_config.moe_kernel_selections[key] = {
        "kernel": cls.__name__,
        "enabled": supported,
        "reason": reason,
        "scope": "configured_moe_capability",
    }
    if not supported:
        logger.info_once("Skinny MoE fallback: %s", reason)
    return supported
