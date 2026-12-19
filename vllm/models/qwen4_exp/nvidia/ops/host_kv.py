# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned, per-vector E4M3 QSA history with a bounded device hot-page cache.

The selector's positions and masks are preserved. Cache contention falls back
to authoritative host bytes, never spins or drops selected pages. All storage
and workspaces are allocated before graph capture.
"""

import numpy as np
import torch

from vllm.models.deepseek_v4.common.ops.fp8_software import (
    fp8_e4m3fn_bits_to_fp32_bitcast,
    fp32_to_fp8_e4m3fn_bits,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

_WORKSPACES: dict[tuple, tuple[torch.Tensor, ...]] = {}
# Prefill history stages, shared by all QSA layers of a device.
_STAGES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


@triton.jit
def _stage_pages(
    src,
    dst,
    src_scales,
    dst_scales,
    blocks,
    WORDS: tl.constexpr,
    SCALES: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    """dst page p = src page blocks[p] (int64 words), plus its token scales.

    src/src_scales may be device-mapped pinned host memory: one launch reads
    every staged page over PCIe instead of one memcpy per page run.
    """
    page = tl.program_id(0)
    chunk = tl.program_id(1)
    block = tl.load(blocks + page).to(tl.int64)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < WORDS
    value = tl.load(src + block * WORDS + offs, mask=mask)
    tl.store(dst + page.to(tl.int64) * WORDS + offs, value, mask=mask)
    if SCALES > 0 and chunk == 0:
        s = tl.arange(0, SCALE_BLOCK)
        smask = s < SCALES
        scale = tl.load(src_scales + block * SCALES + s, mask=smask)
        tl.store(dst_scales + page.to(tl.int64) * SCALES + s, scale, mask=smask)


@triton.jit
def _merge_windows(
    Acc,
    AccState,
    Part,
    PartState,
    Out,
    Gate,
    Lse,
    os0,
    os1,
    gs0,
    gs1,
    ls0,
    H: tl.constexpr,
    D: tl.constexpr,
    FINAL: tl.constexpr,
    GATED: tl.constexpr,
    OUT_FP32: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    """Fold one window's normalized rows and (max, sum) into the running
    rows; FINAL also writes the gated FP16 output (or FP32 + LSE for DCP)."""
    pid = tl.program_id(0)
    row, head = pid // H, pid % H
    m0 = tl.load(AccState + pid * 2)
    s0 = tl.load(AccState + pid * 2 + 1)
    m1 = tl.load(PartState + pid * 2)
    s1 = tl.load(PartState + pid * 2 + 1)
    m = tl.maximum(m0, m1)
    w0 = s0 * tl.exp2(m0 - m)
    w1 = s1 * tl.exp2(m1 - m)
    total = w0 + w1
    offs = tl.arange(0, D)
    a = tl.load(Acc + pid * D + offs)
    b = tl.load(Part + pid * D + offs)
    value = tl.where(total > 0, (a * w0 + b * w1) / total, 0.0)
    if FINAL:
        if WRITE_LSE:
            lse_val = tl.where(total > 0, m + tl.log2(total), -float("inf"))
            tl.store(Lse + row * ls0 + head, lse_val)
        if GATED:
            value = value.to(tl.float16).to(tl.float32)
            g = tl.load(Gate + row * gs0 + head * gs1 + offs).to(tl.float32)
            value = value / (1.0 + tl.exp2(-g * 1.4426950408889634))
        tl.store(
            Out + row * os0 + head * os1 + offs,
            value if OUT_FP32 else value.to(tl.float16),
        )
    else:
        tl.store(Acc + pid * D + offs, value)
        tl.store(AccState + pid * 2, m)
        tl.store(AccState + pid * 2 + 1, total)


def merge_windows(acc, acc_state, part, part_state, out=None, gate=None, lse=None):
    rows, heads, dim = acc.shape
    final = out is not None
    gated = gate is not None
    write_lse = final and lse is not None
    _merge_windows[(rows * heads,)](
        acc,
        acc_state,
        part,
        part_state,
        out if final else acc,
        gate if gated else acc,
        lse if write_lse else acc_state,
        out.stride(0) if final else 0,
        out.stride(1) if final else 0,
        gate.stride(0) if gated else 0,
        gate.stride(1) if gated else 0,
        lse.stride(0) if write_lse else 0,
        H=heads,
        D=dim,
        FINAL=final,
        GATED=gated,
        OUT_FP32=bool(final and out.dtype == torch.float32),
        WRITE_LSE=write_lse,
        num_warps=2,
    )


@triton.jit
def _write(
    K,
    V,
    Slots,
    History,
    Scales,
    Tags,
    PageSlots,
    Hot,
    Epoch,
    Ks: tl.constexpr,
    Vs: tl.constexpr,
    Blocks: tl.constexpr,
    Page: tl.constexpr,
    Dim: tl.constexpr,
    Sets: tl.constexpr,
    FP8: tl.constexpr,
    HOT: tl.constexpr = True,
    HOT_FP8: tl.constexpr = False,
    HotScales=None,
    INT8: tl.constexpr = False,
):
    # HOT=False: a plain history copy (a prefill stage buffer): no epoch,
    # no hot-cache update.
    row = tl.program_id(0)
    if HOT and row == 0:
        tl.atomic_add(Epoch, 1)
    slot = tl.load(Slots + row)
    if slot >= 0 and slot < Blocks * Page:
        dims = tl.arange(0, Dim)
        kv = tl.arange(0, 2)
        values = tl.where(
            kv[:, None] == 0,
            tl.load(K + row * Ks + dims[None, :]),
            tl.load(V + row * Vs + dims[None, :]),
        ).to(tl.float32)
        if INT8:
            scales = tl.maximum(tl.max(tl.abs(values), 1) * (1.0 / 127.0), 1.0e-8)
            scaled = tl.clamp(
                tl.extra.cuda.libdevice.rint(values / scales[:, None]),
                -127.0,
                127.0,
            )
            codes = scaled.to(tl.int8)
            tl.store(Scales + slot * 2 + kv, scales)
        elif FP8:
            scales = tl.maximum(tl.div_rn(tl.max(tl.abs(values), 1), 448.0), 2.0**-126)
            codes = fp32_to_fp8_e4m3fn_bits(tl.div_rn(values, scales[:, None]))
            tl.store(Scales + slot * 2 + kv, scales)
        else:
            codes = values.to(tl.float16)
        block, token = slot // Page, slot % Page
        tl.store(
            History + ((block * 2 + kv[:, None]) * Page + token) * Dim + dims[None, :],
            codes,
        )
        if HOT:
            # Update an existing hot copy from the encoded representation. Writes
            # and attention are stream ordered, including tentative overwrites.
            page = (slot // 4).to(tl.int32)
            resident = tl.load(PageSlots + page)
            tag = tl.load(Tags + tl.maximum(resident, 0), resident >= 0, other=-1)
            decoded = codes.to(tl.float16)
            if INT8:
                decoded = (codes.to(tl.float32) * scales[:, None]).to(tl.float16)
            elif FP8:
                decoded = (fp8_e4m3fn_bits_to_fp32_bitcast(codes) * scales[:, None]).to(
                    tl.float16
                )
            if HOT_FP8:
                decoded = codes
                tl.store(
                    HotScales + tl.maximum(resident, 0) * 8 + slot % 4 * 2 + kv,
                    scales,
                    (resident >= 0) & (tag == page),
                )
            tl.store(
                Hot
                + ((tl.maximum(resident, 0) * 4 + slot % 4) * 2 + kv[:, None]) * Dim
                + dims[None, :],
                decoded,
                (resident >= 0) & (tag == page),
            )


@triton.jit
def _protect(
    Indices,
    Table,
    Requests,
    Positions,
    Lengths,
    Tags,
    PageSlots,
    Stamps,
    Epoch,
    VirtualPositions,
    VirtualLengths,
    Initial,
    Width: tl.constexpr,
    TableWidth: tl.constexpr,
    TableStride: tl.constexpr,
    IndexStride: tl.constexpr,
    NumRequests: tl.constexpr,
    Blocks: tl.constexpr,
    Page: tl.constexpr,
    Sets: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * 256 + tl.arange(0, 256)
    logical = tl.load(Indices + row * IndexStride + columns, columns < Width, other=-1)
    req = tl.load(Requests + row)
    position = tl.load(Positions + row)
    length = tl.load(
        Lengths + tl.maximum(req, 0), (req >= 0) & (req < NumRequests), other=0
    )
    if tl.program_id(1) == 0:
        visible = tl.maximum(tl.minimum(position + 1, length), 0)
        selected_count = tl.minimum(visible, Width)
        tl.store(VirtualPositions + row, selected_count - 1)
        tl.store(VirtualLengths + row, selected_count)
    valid = (columns < Width) & (logical >= 0) & (logical <= position)
    valid &= (logical < length) & (req >= 0) & (req < NumRequests)
    valid &= logical // Page < TableWidth
    blocks = tl.load(
        Table + tl.maximum(req, 0) * TableStride + tl.maximum(logical, 0) // Page,
        valid,
        other=-1,
    )
    valid &= (blocks >= 0) & (blocks < Blocks)
    if tl.sum(valid.to(tl.int32), 0) == 0:
        tl.store(Initial + row * Width + columns, -2, columns < Width)
        return
    tokens = tl.maximum(blocks, 0) * Page + tl.maximum(logical, 0) % Page
    pages = tokens // 4
    registered = tl.load(PageSlots + pages)
    slots = tl.maximum(registered, 0)
    tags = tl.load(Tags + slots, registered >= 0, other=-1)
    epoch = tl.load(Epoch)
    matched = (registered >= 0) & (tags == pages)
    tl.store(Stamps + slots, epoch, valid & matched)
    hot_token = slots * 4 + tokens % 4
    tl.store(
        Initial + row * Width + columns,
        tl.where(valid, tl.where(matched, hot_token, -1), -2),
        columns < Width,
    )


@triton.jit
def _gather(
    History,
    Scales,
    Hot,
    Tags,
    Stamps,
    Epoch,
    Hands,
    PageSlots,
    Stats,
    Indices,
    Table,
    Requests,
    Positions,
    Lengths,
    Out,
    Remapped,
    Initial,
    Resolved,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    TableWidth: tl.constexpr,
    TableStride: tl.constexpr,
    IndexStride: tl.constexpr,
    NumRequests: tl.constexpr,
    Blocks: tl.constexpr,
    Page: tl.constexpr,
    Dim: tl.constexpr,
    Sets: tl.constexpr,
    FP8: tl.constexpr,
    STAGE: tl.constexpr,
    HOT_FP8: tl.constexpr = False,
    HotScales=None,
    HANDS: tl.constexpr = 1,
    INT8: tl.constexpr = False,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    lanes = tl.arange(0, 16)
    dims = tl.arange(0, Dim)
    kv = tl.arange(0, 2)
    columns = tile * 16 + lanes
    logical = tl.load(Indices + row * IndexStride + columns, columns < Width, other=-1)
    req = tl.load(Requests + row)
    position = tl.load(Positions + row)
    length = tl.load(
        Lengths + tl.maximum(req, 0), (req >= 0) & (req < NumRequests), other=0
    )
    valid = (columns < Width) & (logical >= 0) & (logical <= position)
    valid &= (logical < length) & (req >= 0) & (req < NumRequests)
    valid &= logical // Page < TableWidth
    blocks = tl.load(
        Table + tl.maximum(req, 0) * TableStride + tl.maximum(logical, 0) // Page,
        valid,
        other=-1,
    )
    valid &= (blocks >= 0) & (blocks < Blocks)
    tl.store(
        Remapped + row * Width + columns, tl.where(valid, columns, -1), columns < Width
    )
    if tl.sum(valid.to(tl.int32), 0) == 0:
        tl.store(Resolved + row * Width + columns, -2, columns < Width)
        return
    initial = tl.load(Initial + row * Width + columns, columns < Width, other=-2)
    initial_hit = valid & (initial >= 0)
    if tl.sum((initial_hit | ~valid).to(tl.int32), 0) == 16:
        # The preceding protection kernel pins these pages until attention
        # completes. Its stream dependency supplies visibility; no per-query
        # tag CAS, host decode or bucket lock is needed for an initial hit.
        tl.store(Resolved + row * Width + columns, initial, columns < Width)
        if STAGE == 1:
            values = tl.load(
                Hot
                + (tl.maximum(initial, 0)[:, None, None] * 2 + kv[None, :, None]) * Dim
                + dims[None, None, :],
                initial_hit[:, None, None],
                other=0,
            )
            if HOT_FP8:
                scales = tl.load(
                    HotScales + tl.maximum(initial, 0)[:, None] * 2 + kv[None, :],
                    initial_hit[:, None],
                    other=0,
                )
                if INT8:
                    values = (
                        values.to(tl.int8).to(tl.float32) * scales[:, :, None]
                    ).to(tl.float16)
                else:
                    values = (
                        fp8_e4m3fn_bits_to_fp32_bitcast(values) * scales[:, :, None]
                    ).to(tl.float16)
            tl.store(
                Out
                + ((row * 2 + kv[None, :, None]) * Padded + columns[:, None, None])
                * Dim
                + dims[None, None, :],
                values,
                columns[:, None, None] < Padded,
            )
        counter = (row * tl.cdiv(Width, 16) + tile) * 3
        tl.store(
            Stats + counter, tl.load(Stats + counter) + tl.sum(valid.to(tl.int64), 0)
        )
        return
    tokens = tl.maximum(blocks, 0) * Page + tl.maximum(logical, 0) % Page
    pages = tl.reshape(tokens // 4, (4, 4))
    page_lanes = tl.arange(0, 4)
    first = tl.sum(tl.where(page_lanes[None, :] == 0, pages, 0), 1)
    valid4 = tl.reshape(valid, (4, 4))
    valid0 = tl.sum(tl.where(page_lanes[None, :] == 0, valid4.to(tl.int32), 0), 1) > 0
    lane_match = ~valid4 | (
        (pages == first[:, None])
        & (tl.reshape(tokens % 4, (4, 4)) == page_lanes[None, :])
    )
    aligned = valid0 & (tl.sum(lane_match.to(tl.int32), 1) == 4)
    registered = tl.load(PageSlots + first)
    slots = tl.maximum(registered, 0)
    tags = tl.load(Tags + slots, registered >= 0, other=-1)
    acquired = tl.atomic_cas(
        PageSlots + first,
        tl.where(registered >= 0, registered, -3),
        registered,
        sem="acquire",
    )
    hit = aligned & (registered >= 0) & (acquired == registered) & (tags == first)
    claim = (
        aligned
        & ~hit
        & (
            tl.atomic_cas(
                PageSlots + first,
                tl.where(aligned & ~hit, -1, -3),
                tl.full((4,), -2, tl.int32),
            )
            == -1
        )
    )
    reserved = tl.full((4,), False, tl.int1)
    epoch = tl.load(Epoch)
    probes = tl.arange(0, 16)
    # Bounded CLOCK probes: never wait for another CTA or evict a selected
    # page. Pending copies and capacity overflow use the exact host fallback.
    for _ in range(4):
        pending = claim & ~reserved
        if tl.sum(pending.to(tl.int32), 0) > 0:
            # HANDS independent CLOCK hands, each sweeping its own slot range,
            # so concurrent misses do not serialize on one counter.
            lane_hand = (row * tl.cdiv(Width, 16) + tile) % HANDS
            span: tl.constexpr = (Sets * 4) // HANDS
            hand = tl.atomic_add(
                Hands + lane_hand + tl.zeros((4,), tl.int32),
                tl.where(pending, 16, 0),
            ).to(tl.uint32)
            base = (lane_hand * span).to(tl.uint32)
            candidates = base + (hand[:, None] + probes[None, :]) % span
            stamps = tl.load(Stamps + candidates)
            # Evict the least recently selected probe (stamps hold the epoch of
            # last use); pages selected in this epoch stay pinned.
            age = tl.where(stamps != epoch, epoch - stamps, -1)
            oldest = tl.max(age, 1)
            chosen = tl.min(
                tl.where(
                    (age == oldest[:, None]) & (oldest[:, None] >= 0),
                    probes[None, :],
                    16,
                ),
                1,
            )
            candidate = (base + (hand + tl.minimum(chosen, 15)) % span).to(tl.int32)
            observed = tl.load(Stamps + candidate)
            attempt = pending & (chosen < 16) & (observed != epoch)
            won = attempt & (
                tl.atomic_cas(
                    Stamps + candidate,
                    tl.where(attempt, observed, -1),
                    tl.broadcast_to(epoch, (4,)),
                )
                == observed
            )
            slots = tl.where(won, candidate, slots)
            reserved |= won
    install = claim & reserved
    old_tag = tl.load(Tags + slots)
    tl.atomic_cas(
        PageSlots + tl.maximum(old_tag, 0),
        tl.where(install & (old_tag >= 0), slots, -3),
        tl.full((4,), -1, tl.int32),
    )
    hot_tokens = tl.reshape(slots[:, None] * 4 + page_lanes[None, :], (16,))
    token_hits = tl.reshape(tl.broadcast_to(hit[:, None], (4, 4)), (16,))
    token_installs = tl.reshape(tl.broadcast_to(install[:, None], (4, 4)), (16,))
    # Direct readers consume existing hot values themselves, and read a
    # failed installation from authoritative history. Resolve only needs
    # values that it actually writes to a new hot slot or staging.
    # A failed direct installation has no values to materialize.
    if STAGE > 0 or tl.sum(install.to(tl.int32), 0) > 0:
        need_cached = token_hits & (STAGE > 0)
        phys_tokens = tl.reshape(first[:, None] * 4 + page_lanes[None, :], (16,))
        hist_tokens = tl.where(token_installs, phys_tokens, tokens)
        hist_blocks = tl.where(
            token_installs, hist_tokens // Page, tl.maximum(blocks, 0)
        )
        hist_offsets = tl.where(
            token_installs, hist_tokens % Page, tl.maximum(logical, 0) % Page
        )
        need_history = (
            token_installs if STAGE == 0 else (token_installs | (valid & ~token_hits))
        )
        cached = tl.load(
            Hot
            + (hot_tokens[:, None, None] * 2 + kv[None, :, None]) * Dim
            + dims[None, None, :],
            need_cached[:, None, None],
            other=0,
        )
        if HOT_FP8:
            cached_scales = tl.load(
                HotScales + hot_tokens[:, None] * 2 + kv[None, :],
                need_cached[:, None],
                other=0,
            )
            if INT8:
                cached = (
                    cached.to(tl.int8).to(tl.float32) * cached_scales[:, :, None]
                ).to(tl.float16)
            else:
                cached = (
                    fp8_e4m3fn_bits_to_fp32_bitcast(cached) * cached_scales[:, :, None]
                ).to(tl.float16)
        codes = tl.load(
            History
            + (
                (hist_blocks.to(tl.int64)[:, None, None] * 2 + kv[None, :, None]) * Page
                + hist_offsets[:, None, None]
            )
            * Dim
            + dims[None, None, :],
            need_history[:, None, None],
            other=0,
        )
        if FP8:
            scales = tl.load(
                Scales + hist_tokens[:, None] * 2 + kv[None, :],
                need_history[:, None],
                other=0,
            )
            if INT8:
                decoded = (codes.to(tl.int8).to(tl.float32) * scales[:, :, None]).to(
                    tl.float16
                )
            else:
                decoded = (
                    fp8_e4m3fn_bits_to_fp32_bitcast(codes) * scales[:, :, None]
                ).to(tl.float16)
        else:
            decoded = codes.to(tl.float16)
        values = tl.where(token_hits[:, None, None], cached, decoded)
        tl.store(
            Hot
            + (hot_tokens[:, None, None] * 2 + kv[None, :, None]) * Dim
            + dims[None, None, :],
            codes if HOT_FP8 else values,
            token_installs[:, None, None],
        )
        if HOT_FP8:
            tl.store(
                HotScales + hot_tokens[:, None] * 2 + kv[None, :],
                scales,
                token_installs[:, None],
            )
        if STAGE > 0:
            store_values = columns < Padded
            if STAGE == 2:
                store_values &= valid & ~(token_hits | token_installs)
            out_values = tl.where(valid[:, None, None], values, 0)
            tl.store(
                Out
                + ((row * 2 + kv[None, :, None]) * Padded + columns[:, None, None])
                * Dim
                + dims[None, None, :],
                out_values,
                store_values[:, None, None],
            )
        tl.debug_barrier()
    tl.atomic_cas(Tags + slots, tl.where(install, old_tag, -2), first, sem="release")
    tl.atomic_cas(PageSlots + first, tl.where(install, -2, -3), slots, sem="release")
    tl.atomic_cas(
        PageSlots + first,
        tl.where(claim & ~install, -2, -3),
        tl.full((4,), -1, tl.int32),
    )
    tl.store(
        Resolved + row * Width + columns,
        tl.where(valid, tl.where(token_hits | token_installs, hot_tokens, -1), -2),
        columns < Width,
    )
    counter = (row * tl.cdiv(Width, 16) + tile) * 3
    counters = tl.arange(0, 4)
    hits = tl.sum((valid & token_hits).to(tl.int64), 0)
    misses = tl.sum((valid & ~token_hits).to(tl.int64), 0)
    contended = tl.sum((aligned & ~hit & ~install).to(tl.int64), 0)
    delta = tl.where(counters == 0, hits, tl.where(counters == 1, misses, contended))
    old = tl.load(Stats + counter + counters, counters < 3, other=0)
    tl.store(Stats + counter + counters, old + delta, counters < 3)


class HostQSAKV:
    """Own stable host history, protected CLOCK slots and bounded miss staging."""

    def __init__(
        self,
        blocks: int,
        page_size: int,
        dim: int,
        device: torch.device,
        *,
        hot_tokens: int = 32768,
        rows: int = 32,
        width: int = 2051,
        history: torch.Tensor | None = None,
        dtype: torch.dtype = torch.uint8,
        device_reference: bool = False,
        direct_device: bool | None = None,
        is_speculative_draft: bool = False,
        resolve_rows: int = 32,
        hot_fp8: bool = False,
        gpu_page_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        if blocks <= 0 or page_size <= 0 or page_size % 4 or dim != 256:
            raise ValueError("Host QSA KV requires positive page4 geometry and D256")
        if hot_tokens <= 0 or hot_tokens % 16 or rows <= 0 or width <= 0:
            raise ValueError("Invalid hot cache or staging capacity")
        self.blocks, self.page_size, self.dim = blocks, page_size, dim
        self.rows, self.width = rows, width
        # Rows one hot-cache resolve may cover. Staging (``rows``) bounds only
        # the Triton miss path; direct readers resolve larger prefill slices.
        self.resolve_rows = max(rows, resolve_rows)
        self.padded = triton.cdiv(width, 4) * 4
        self.sets = hot_tokens // 16
        dtype = history.dtype if history is not None else dtype
        if dtype not in (torch.uint8, torch.int8, torch.float16):
            raise ValueError("Host history requires E4M3/INT8 bytes or FP16 values")
        self.int8 = dtype == torch.int8
        self.e4m3 = dtype == torch.uint8
        self.fp8 = self.e4m3 or self.int8
        if hot_fp8 and not self.fp8:
            raise ValueError(
                "Encoded hot cache requires E4M3 or INT8 authoritative history"
            )
        self.hot_fp8 = hot_fp8
        self.device_reference = device_reference
        self.is_speculative_draft = is_speculative_draft
        self.host = None
        if history is None:
            self.host = torch.zeros(
                (blocks, 2, page_size, 1, dim), dtype=dtype, pin_memory=True
            )
        elif history.shape != (blocks, 2, page_size, 1, dim) or (
            not history.is_contiguous()
        ):
            raise ValueError("Host history must use contiguous page-major bytes")
        scale_shape = (blocks * page_size if self.fp8 else 1, 2)
        if device_reference:
            # Preserve the host allocator geometry and byte layout for the
            # placement experiment; only the writer/reader backing changes.
            self.history = torch.zeros(
                (blocks, 2, page_size, 1, dim), dtype=dtype, device=device
            )
            self.host_scales = torch.zeros(
                scale_shape, dtype=torch.float32, device=device
            )
            self.scales = self.host_scales
        else:
            self.host_scales = torch.zeros(
                scale_shape, dtype=torch.float32, pin_memory=True
            )
            with torch.accelerator.device_index(device.index):
                self.history = (
                    history
                    if history is not None
                    else get_accelerator_view_from_cpu_tensor(self.host)
                )
                self.scales = get_accelerator_view_from_cpu_tensor(self.host_scales)
        self.hot_values = torch.empty(
            (hot_tokens, 2, dim),
            dtype=dtype if hot_fp8 else torch.float16,
            device=device,
        )
        self.hot_scales = torch.empty(
            (hot_tokens, 2) if hot_fp8 else (0,),
            dtype=torch.float32,
            device=device,
        )
        self.tags = torch.full((self.sets, 4), -1, dtype=torch.int32, device=device)
        self.stamps = torch.zeros_like(self.tags)
        self.epoch = torch.ones(1, dtype=torch.int32, device=device)
        # Independent CLOCK hands; a power of two that divides the slot count
        # and leaves each hand at least one probe window of slots.
        self.num_hands = 1
        while self.num_hands < 64 and (self.sets * 4) // (self.num_hands * 2) >= 16:
            self.num_hands *= 2
        self.hands = torch.zeros(self.num_hands, dtype=torch.int32, device=device)
        self.page_slots = torch.full(
            (blocks * page_size // 4,), -1, dtype=torch.int32, device=device
        )
        self._stats = torch.zeros(
            (self.resolve_rows * triton.cdiv(width, 16), 3),
            dtype=torch.int64,
            device=device,
        )
        # QSA layers execute serially on the model stream. Share staging across
        # owners while keeping each owner's hot pages and scales persistent.
        workspace_key = (device.index, rows, self.resolve_rows, width, dim)
        if workspace_key not in _WORKSPACES:
            meta = self.resolve_rows
            # Stage-2 miss rows can reach resolve_rows; size the shared
            # staging tensor to meta rather than the 32-row staging cap.
            _WORKSPACES[workspace_key] = (
                torch.zeros(
                    (meta, 2, self.padded, 1, dim),
                    dtype=torch.float16,
                    device=device,
                ),
                torch.empty((meta, width), dtype=torch.int32, device=device),
                torch.arange(meta, dtype=torch.int32, device=device),
                torch.full((meta,), width - 1, dtype=torch.int64, device=device),
                torch.full((meta,), width, dtype=torch.int32, device=device),
                torch.empty((meta, width), dtype=torch.int32, device=device),
                torch.empty((meta, width), dtype=torch.int32, device=device),
                torch.zeros(
                    meta * triton.cdiv(width, 16) + 2,
                    dtype=torch.int32,
                    device=device,
                ),
            )
        (
            self.staging,
            self.remapped,
            self.requests,
            self.positions,
            self.lengths,
            self.initial,
            self.resolved,
            self._miss_queue,
        ) = _WORKSPACES[workspace_key]
        self.table = self.requests.view(-1, 1)

        from .device_kv_attention import (
            host_history_stage_copy,
            initialize_device_history_attention,
        )

        self._stage_host_run = host_history_stage_copy()
        self.device_history_workspace: tuple[torch.Tensor, torch.Tensor] | None = None
        self.device_history_reason: str | None = None
        self.device_history_hot = False
        initialize_device_history_attention(self, direct_device)
        qsa_ns = (
            getattr(torch.ops, "vllm_sm70_qsa_device", None)
            if self._stage_host_run is not None
            else None
        )
        self._resolve_hot_op = (
            getattr(qsa_ns, "resolve_hot", None) if qsa_ns is not None else None
        )
        self._warm_hot_staged_op = (
            getattr(qsa_ns, "warm_hot_staged", None) if qsa_ns is not None else None
        )
        self._pending_d2h_event: torch.cuda.Event | None = None
        self._gpu_page_cache_hist: torch.Tensor | None = None
        self._gpu_page_cache_scales: torch.Tensor | None = None
        self._gpu_cache_cap = 0
        self._gpu_cache_slot_of_block = np.zeros(0, dtype=np.int32)
        self._gpu_cache_block_of_slot = np.zeros(0, dtype=np.int32)
        self._gpu_cache_clock = 0
        self._cpu_page_pairs: torch.Tensor | None = None
        self._cpu_page_pairs_np: np.ndarray | None = None
        self._gpu_page_pairs: torch.Tensor | None = None
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if (
            not device_reference
            and not is_speculative_draft
            and self.fp8
            and self.dim == 256
            and has_sm70_flashnext_prefill_ops()
        ):
            if gpu_page_cache is not None:
                pre_hist, pre_scales = gpu_page_cache
                cap_pages = min(self.blocks, int(pre_hist.shape[0]))
            else:
                cap_pages = min(
                    self.blocks, max(16, min(128, 16384 // max(1, page_size)))
                )
                pre_hist = pre_scales = None
            if cap_pages > 0:
                self._gpu_cache_cap = cap_pages
                if pre_hist is not None and pre_scales is not None:
                    self._gpu_page_cache_hist = pre_hist[:cap_pages]
                    self._gpu_page_cache_scales = pre_scales[: cap_pages * page_size]
                else:
                    self._gpu_page_cache_hist = torch.empty(
                        (cap_pages, 2, page_size, 1, dim), dtype=dtype, device=device
                    )
                    self._gpu_page_cache_scales = torch.empty(
                        (cap_pages * page_size, 2), dtype=torch.float32, device=device
                    )
                self._gpu_cache_slot_of_block = np.full(self.blocks, -1, dtype=np.int32)
                self._gpu_cache_block_of_slot = np.full(cap_pages, -1, dtype=np.int32)
                max_pairs = max(self.blocks, 256)
                self._pair_ring_idx = 0
                self._cpu_page_pairs = torch.empty(
                    (16, 3, max_pairs), dtype=torch.int32, pin_memory=True
                )
                self._cpu_page_pairs_np = self._cpu_page_pairs.numpy()
                self._gpu_page_pairs = torch.empty(
                    (16, 3, max_pairs), dtype=torch.int32, device=device
                )

    def _copy_page_pairs_async(
        self,
        dst_slots: list[int],
        src_idxs: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(dst_slots)
        assert (
            self._cpu_page_pairs is not None
            and self._cpu_page_pairs_np is not None
            and self._gpu_page_pairs is not None
        )
        if n > self._cpu_page_pairs.shape[2]:
            new_cap = max(n, self._cpu_page_pairs.shape[2] * 2)
            self._cpu_page_pairs = torch.empty(
                (16, 3, new_cap), dtype=torch.int32, pin_memory=True
            )
            self._cpu_page_pairs_np = self._cpu_page_pairs.numpy()
            self._gpu_page_pairs = torch.empty(
                (16, 3, new_cap), dtype=torch.int32, device=self.history.device
            )
        r = self._pair_ring_idx
        self._pair_ring_idx = (r + 1) & 15
        self._cpu_page_pairs_np[r, 0, :n] = dst_slots
        self._cpu_page_pairs_np[r, 1, :n] = src_idxs
        self._gpu_page_pairs[r, :2, :n].copy_(
            self._cpu_page_pairs[r, :2, :n], non_blocking=True
        )
        return (
            self._gpu_page_pairs[r, 0, :n],
            self._gpu_page_pairs[r, 1, :n],
        )

    def _copy_page_triples_async(
        self,
        dst_slots: list[int],
        src_idxs: list[int],
        phys_blks: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(dst_slots)
        assert (
            self._cpu_page_pairs is not None
            and self._cpu_page_pairs_np is not None
            and self._gpu_page_pairs is not None
        )
        if n > self._cpu_page_pairs.shape[2]:
            new_cap = max(n, self._cpu_page_pairs.shape[2] * 2)
            self._cpu_page_pairs = torch.empty(
                (16, 3, new_cap), dtype=torch.int32, pin_memory=True
            )
            self._cpu_page_pairs_np = self._cpu_page_pairs.numpy()
            self._gpu_page_pairs = torch.empty(
                (16, 3, new_cap), dtype=torch.int32, device=self.history.device
            )
        r = self._pair_ring_idx
        self._pair_ring_idx = (r + 1) & 15
        self._cpu_page_pairs_np[r, 0, :n] = dst_slots
        self._cpu_page_pairs_np[r, 1, :n] = src_idxs
        self._cpu_page_pairs_np[r, 2, :n] = phys_blks
        self._gpu_page_pairs[r, :, :n].copy_(
            self._cpu_page_pairs[r, :, :n], non_blocking=True
        )
        return (
            self._gpu_page_pairs[r, 0, :n],
            self._gpu_page_pairs[r, 1, :n],
            self._gpu_page_pairs[r, 2, :n],
        )

    def sync_pending_d2h(self) -> None:
        ev = self._pending_d2h_event
        if ev is not None:
            torch.cuda.current_stream(self.history.device).wait_event(ev)
            self._pending_d2h_event = None

    def invalidate_gpu_page_cache(self, phys_blocks) -> None:
        if not self._gpu_cache_cap:
            return
        slot_of = self._gpu_cache_slot_of_block
        blk_of = self._gpu_cache_block_of_slot
        n_blocks = self.blocks
        for b in phys_blocks:
            bi = int(b)
            if 0 <= bi < n_blocks:
                sl = int(slot_of[bi])
                if sl >= 0:
                    slot_of[bi] = -1
                    blk_of[sl] = -1

    def clear_gpu_page_cache(self) -> None:
        if not self._gpu_cache_cap:
            return
        self._gpu_cache_slot_of_block.fill(-1)
        self._gpu_cache_block_of_slot.fill(-1)
        self._gpu_cache_clock = 0

    def _alloc_gpu_cache_slot(self, phys_blk: int) -> int:
        slot_of = self._gpu_cache_slot_of_block
        existing = int(slot_of[phys_blk])
        if existing >= 0:
            return existing
        blk_of = self._gpu_cache_block_of_slot
        sl = self._gpu_cache_clock
        self._gpu_cache_clock = (sl + 1) % self._gpu_cache_cap
        old_blk = int(blk_of[sl])
        if old_blk >= 0:
            slot_of[old_blk] = -1
        slot_of[phys_blk] = sl
        blk_of[sl] = phys_blk
        return sl

    def has_all_prefix_pages_on_gpu(self, plan, new_tokens: int) -> bool:
        if not self._gpu_cache_cap or plan is None or len(plan) < 8:
            return False
        prefix = self.prefix_pages(plan, new_tokens)
        if prefix <= 0:
            return True
        sources_np = plan[7]
        return bool(np.all(self._gpu_cache_slot_of_block[sources_np[:prefix]] >= 0))

    def cache_staged_pages_only(self, plan, history, scales, start_idx: int) -> None:
        _, k, _, _, _ = plan[:5]
        if start_idx >= k:
            return
        if not self._gpu_cache_cap or self._gpu_page_cache_hist is None:
            return
        sources_np = plan[7]
        # Keep only the most recent unique pages up to _gpu_cache_cap so a
        # single copy_qsa_pages launch never maps two source pages onto the
        # same ring slot, and wait for any pending D2H read before overwriting
        # GPU cache slots.
        selected: list[tuple[int, int]] = []
        seen_blks: set[int] = set()
        for idx in range(k - 1, start_idx - 1, -1):
            phys_blk = int(sources_np[idx])
            if phys_blk in seen_blks:
                continue
            seen_blks.add(phys_blk)
            selected.append((phys_blk, idx))
            if len(selected) >= self._gpu_cache_cap:
                break
        if not selected:
            return
        selected.reverse()
        self.sync_pending_d2h()
        dst_slots = []
        src_idxs = []
        for phys_blk, idx in selected:
            sl = self._alloc_gpu_cache_slot(phys_blk)
            dst_slots.append(sl)
            src_idxs.append(idx)
        dst_t, src_t = self._copy_page_pairs_async(dst_slots, src_idxs)
        torch.ops.vllm_sm70_fn_prefill.copy_qsa_pages(
            self._gpu_page_cache_hist,
            self._gpu_page_cache_scales if self.fp8 else None,
            history,
            scales if self.fp8 else None,
            dst_t,
            src_t,
        )

    def cache_and_persist_staged_pages(
        self, plan, history, scales, start_idx: int, d2h_stream
    ) -> None:
        _, k, _, _, _ = plan[:5]
        if start_idx >= k:
            return
        sources_np = plan[7]
        if not self._gpu_cache_cap or self._gpu_page_cache_hist is None:
            return
        dev = history.device
        cap = self._gpu_cache_cap
        idx = start_idx
        while idx < k:
            # Wait for any in-flight D2H DMA on current_stream before reusing
            # GPU page cache slots, and bound each batch to <= cap distinct
            # slots so ring wrap-around cannot overwrite an earlier page
            # before d2h_stream persists it to host memory.
            self.sync_pending_d2h()
            dst_slots: list[int] = []
            src_idxs: list[int] = []
            phys_blks: list[int] = []
            used_slots: set[int] = set()
            while idx < k and len(dst_slots) < cap:
                phys_blk = int(sources_np[idx])
                existing = int(self._gpu_cache_slot_of_block[phys_blk])
                if existing >= 0 and existing in used_slots:
                    break
                sl = self._alloc_gpu_cache_slot(phys_blk)
                if sl in used_slots:
                    break
                used_slots.add(sl)
                dst_slots.append(sl)
                src_idxs.append(idx)
                phys_blks.append(phys_blk)
                idx += 1
            if not dst_slots:
                break
            dst_t, src_t = self._copy_page_pairs_async(dst_slots, src_idxs)
            torch.ops.vllm_sm70_fn_prefill.copy_qsa_pages(
                self._gpu_page_cache_hist,
                self._gpu_page_cache_scales if self.fp8 else None,
                history,
                scales if self.fp8 else None,
                dst_t,
                src_t,
            )
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(dev))
            if self._pending_d2h_event is not None:
                d2h_stream.wait_event(self._pending_d2h_event)
            d2h_stream.wait_event(ready)
            with torch.cuda.stream(d2h_stream):
                torch.ops.vllm_sm70_fn_prefill.async_persist_qsa_pages_batch(
                    self.history,
                    self.scales if self.fp8 else None,
                    self._gpu_page_cache_hist,
                    self._gpu_page_cache_scales if self.fp8 else None,
                    phys_blks,
                    dst_slots,
                )
                done = torch.cuda.Event()
                done.record(d2h_stream)
                self._pending_d2h_event = done

    def write(self, key: torch.Tensor, value: torch.Tensor, slots: torch.Tensor):
        if key.shape[1:] != (1, self.dim) or value.shape != key.shape:
            raise ValueError("Host KV writer requires one local KV head")
        if slots.numel():
            self.sync_pending_d2h()
            if (
                self._gpu_cache_cap > 0
                and slots.numel() > 64
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Metadata builder only tracks fine-grained dirty blocks for
                # small/decode batches; any larger non-staged direct write to
                # host history must drop cached GPU copies to avoid stale reads.
                self.clear_gpu_page_cache()
            _write[(slots.numel(),)](
                key,
                value,
                slots,
                self.history,
                self.scales,
                self.tags,
                self.page_slots,
                self.hot_values,
                self.epoch,
                key.stride(0),
                value.stride(0),
                self.blocks,
                self.page_size,
                self.dim,
                self.sets,
                self.fp8,
                HOT_FP8=self.hot_fp8,
                HotScales=self.hot_scales,
                INT8=self.int8,
                num_warps=4,
            )

    def write_staged(self, key, value, slots, plan, history, scales):
        """Write this step's K/V straight into a prefill stage buffer
        (`history`/`scales` from stage_history): the same encoding as
        `write`, at each token's staged page, instead of copying the pages
        back from the host."""
        _, k, _, pages, _ = plan[:5]
        if not slots.numel() or not k:
            return
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if (
            self.dim == 256
            and has_sm70_flashnext_prefill_ops()
            and not torch.cuda.is_current_stream_capturing()
            and key.dtype == torch.float16
            and value.dtype == torch.float16
            and key.stride(-1) == 1
            and value.stride(-1) == 1
        ):
            staged_of_i32 = getattr(self, "_staged_of_i32", None)
            if staged_of_i32 is None or staged_of_i32.numel() != self.blocks:
                staged_of_i32 = torch.empty(
                    (self.blocks,), dtype=torch.int32, device=slots.device
                )
                self._staged_of_i32 = staged_of_i32
            pages_i32 = (
                pages if pages.dtype == torch.int32 else pages.to(torch.int32)
            ).contiguous()
            slots_contig = slots if slots.is_contiguous() else slots.contiguous()
            torch.ops.vllm_sm70_fn_prefill.build_staged_map(staged_of_i32, pages_i32)
            torch.ops.vllm_sm70_fn_prefill.write_staged_kv(
                key[:, 0, :],
                value[:, 0, :],
                slots_contig,
                staged_of_i32,
                history,
                scales,
                self.tags,
                self.page_slots,
                self.hot_values,
                self.hot_scales if self.hot_fp8 else None,
                self.hot_fp8,
            )
            return
        page = self.page_size
        staged_of = torch.full(
            (self.blocks,), -1, dtype=torch.int64, device=slots.device
        )
        staged_of[pages.long()] = torch.arange(k, device=slots.device)
        source = slots.long()
        target = staged_of[(source // page).clamp(0, self.blocks - 1)]
        target = torch.where(
            (source >= 0) & (target >= 0), target * page + source % page, -1
        )
        _write[(slots.numel(),)](
            key,
            value,
            target,
            history,
            scales,
            self.tags,
            self.page_slots,
            self.hot_values,
            self.epoch,
            key.stride(0),
            value.stride(0),
            # Blocks is constexpr: the fixed pool size (a loose bound; targets
            # are already < k pages), not k, which changes every step and
            # would recompile the kernel each time.
            self.blocks,
            page,
            self.dim,
            self.sets,
            self.fp8,
            HOT=False,
            HOT_FP8=self.hot_fp8,
            HotScales=self.hot_scales,
            INT8=self.int8,
            num_warps=4,
        )

    def sync_stage_inputs(self, block_table, lengths):
        """Copy `(block_table, lengths)` to CPU with at most one stream sync."""
        table_cpu = block_table.to("cpu", non_blocking=True)
        lengths_cpu = lengths.to("cpu", non_blocking=True)
        if block_table.is_cuda:
            torch.cuda.current_stream(block_table.device).synchronize()
        elif lengths.is_cuda:
            torch.cuda.current_stream(lengths.device).synchronize()
        return table_cpu.numpy(), [int(n) for n in lengths_cpu.tolist()]

    def stage_plan(
        self,
        block_table,
        lengths,
        capacity_tokens,
        query_lens: list[int] | None = None,
        host_inputs=None,
    ):
        """Host plan for stage_history: (runs, pages, device table) or None.

        Depends only on the step's block table and lengths, so one plan
        (one host sync) serves every layer of a step with this geometry.
        """
        capacity = self._stage_capacity(capacity_tokens)
        staged, sources, lengths_host, prefix_k, upto_k = self._stage_layout(
            block_table,
            lengths,
            query_lens=query_lens,
            host_inputs=host_inputs,
        )
        if sources.size > capacity or not sources.size:
            return None
        return self._make_stage_plan(
            staged,
            sources,
            lengths_host,
            prefix_k=prefix_k,
            upto_k=upto_k,
        )

    def stage_window_plans(
        self,
        block_table,
        lengths,
        capacity_tokens,
        host_inputs=None,
    ):
        """stage_plan for a history larger than the stage buffer: one plan
        per buffer-sized window of the staged pages, or [] when the history
        fits (or is empty). A window's table maps only its own pages (-1
        elsewhere), so a row reader masks every other window's keys."""
        capacity = self._stage_capacity(capacity_tokens)
        staged, sources, lengths_host, _, _ = self._stage_layout(
            block_table,
            lengths,
            host_inputs=host_inputs,
        )
        if sources.size <= capacity or not capacity:
            return []
        plans = []
        for first in range(0, sources.size, capacity):
            last = min(first + capacity, sources.size)
            window = np.where(
                (staged >= first) & (staged < last), staged - first, -1
            ).astype(np.int32)
            plans.append(
                self._make_stage_plan(window, sources[first:last], lengths_host)
            )
        return plans

    def _stage_layout(
        self,
        block_table,
        lengths,
        query_lens: list[int] | None = None,
        host_inputs=None,
    ):
        """(staged table, source pages, lengths, prefix_k, upto_k): deduplicated
        physical pages across requests, ordered as pure pre-step pages
        `[0, prefix_k)`, partial boundary pages `[prefix_k, upto_k)`, and pure
        in-step pages `[upto_k, k)` when `query_lens` is provided."""
        page = self.page_size
        table, lengths_host = (
            host_inputs
            if host_inputs is not None
            else self.sync_stage_inputs(block_table, lengths)
        )
        sizes = [(n + page - 1) // page for n in lengths_host]
        staged = np.full(table.shape, -1, dtype=np.int32)

        if query_lens is not None and len(query_lens) == len(lengths_host):
            seen_mask = np.zeros(self.blocks, dtype=np.bool_)
            has_old = np.zeros(self.blocks, dtype=np.bool_)
            has_new = np.zeros(self.blocks, dtype=np.bool_)
            seen_order: list[int] = []
            req_valid: list[tuple[int, np.ndarray, np.ndarray]] = []
            for request, count in enumerate(sizes):
                if count <= 0:
                    continue
                row = table[request, :count]
                valid = np.flatnonzero((row >= 0) & (row < self.blocks))
                if not valid.size:
                    continue
                blks = row[valid]
                req_valid.append((request, valid, blks))
                len_r = lengths_host[request]
                new_r = max(0, int(query_lens[request]))
                old_r = max(0, len_r - new_r)
                page_starts = valid * page
                page_ends = np.minimum((valid + 1) * page, len_r)
                old_mask = page_starts < old_r
                new_mask = page_ends > old_r
                if np.any(old_mask):
                    has_old[blks[old_mask]] = True
                if np.any(new_mask):
                    has_new[blks[new_mask]] = True
                for b in blks.tolist():
                    if not seen_mask[b]:
                        seen_mask[b] = True
                        seen_order.append(b)
            if not seen_order:
                return staged, np.zeros(0, dtype=np.int32), lengths_host, 0, 0
            seen_arr = np.asarray(seen_order, dtype=np.int32)
            ho = has_old[seen_arr]
            hn = has_new[seen_arr]
            pure_old = seen_arr[ho & ~hn]
            partial = seen_arr[ho & hn]
            pure_new = seen_arr[~ho & hn]
            prefix_k = int(pure_old.size)
            upto_k = prefix_k + int(partial.size)
            sources = np.concatenate((pure_old, partial, pure_new)).astype(
                np.int32, copy=False
            )
            pos_of = np.full(self.blocks, -1, dtype=np.int32)
            pos_of[sources] = np.arange(sources.size, dtype=np.int32)
            for request, valid, blks in req_valid:
                staged[request, valid] = pos_of[blks]
            return staged, sources, lengths_host, prefix_k, upto_k

        # Deduplicate physical pages across requests in encounter order while
        # keeping exact page ordering for single-request unique tables.
        pos_of = np.full(self.blocks, -1, dtype=np.int32)
        unique_sources: list[int] = []
        for request, count in enumerate(sizes):
            if count <= 0:
                continue
            row = table[request, :count]
            valid = np.flatnonzero((row >= 0) & (row < self.blocks))
            if not valid.size:
                continue
            blks = row[valid]
            for b in blks.tolist():
                if pos_of[b] < 0:
                    pos_of[b] = len(unique_sources)
                    unique_sources.append(b)
            staged[request, valid] = pos_of[blks]
        sources = (
            np.asarray(unique_sources, dtype=np.int32)
            if unique_sources
            else np.zeros(0, dtype=np.int32)
        )
        return staged, sources, lengths_host, None, None

    def _make_stage_plan(
        self,
        staged,
        sources,
        lengths_host,
        prefix_k: int | None = None,
        upto_k: int | None = None,
    ):
        k = int(sources.size)
        # Runs of consecutive source blocks (first block, first staged, count)
        # for the host-tensor copy path.
        breaks = np.flatnonzero(np.diff(sources) != 1) + 1
        starts = np.concatenate(([0], breaks))
        counts = np.diff(np.concatenate((starts, [sources.size])))
        runs = [[int(sources[a]), int(a), int(n)] for a, n in zip(starts, counts)]
        # A logical plan can outlive four other plans in the same prefill step.
        # Own its device tables; the pinned allocator tracks the async copies.
        device = self.history.device
        staged_device = (
            torch.from_numpy(staged).pin_memory().to(device, non_blocking=True)
        )
        pages_device = (
            torch.from_numpy(sources).pin_memory().to(device, non_blocking=True)
        )
        return (
            runs,
            k,
            staged_device,
            pages_device,
            lengths_host,
            prefix_k,
            upto_k,
            sources,
        )

    def _stage_capacity(self, capacity_tokens):
        # One byte budget (capacity_tokens E4M3 K/V tokens) shared by every
        # layer and dtype: FP16 draft history stages half as many tokens.
        page_bytes = 2 * self.page_size * self.dim * self.history.element_size()
        return capacity_tokens * 2 * self.dim // page_bytes

    def _stage_views(self, capacity_tokens, slot):
        """(history, scales) views of stage buffer `slot` (0/1)."""
        page = self.page_size
        capacity = self._stage_capacity(capacity_tokens)
        budget = capacity_tokens * 2 * self.dim
        device = self.history.device
        key = (device.index, budget, slot)
        if key not in _STAGES:
            _STAGES[key] = (
                torch.empty(budget, dtype=torch.uint8, device=device),
                torch.empty((capacity_tokens, 2), dtype=torch.float32, device=device),
            )
        raw, raw_scales = _STAGES[key]
        source = self.host if self.host is not None else self.history
        history = raw[: capacity * 2 * page * self.dim * source.element_size()]
        history = history.view(source.dtype).view(capacity, 2, page, 1, self.dim)
        scales = raw_scales[: capacity * page] if self.fp8 else raw_scales[:1]
        return history, scales

    def _stage_range(self, plan, history, scales, first, last):
        """Copy staged pages [first, last) of `plan` into the stage views."""
        runs, _, _, pages, _ = plan[:5]
        if last <= first:
            return
        if (
            self._gpu_cache_cap > 0
            and self._gpu_page_cache_hist is not None
            and len(plan) >= 8
            and not torch.cuda.is_current_stream_capturing()
        ):
            sources_np = plan[7]
            slot_of = self._gpu_cache_slot_of_block
            hit_dst = []
            hit_src = []
            miss_indices = []
            for idx in range(first, last):
                phys_blk = int(sources_np[idx])
                sl = int(slot_of[phys_blk])
                if sl >= 0:
                    hit_dst.append(idx)
                    hit_src.append(sl)
                else:
                    miss_indices.append(idx)
            if hit_dst:
                dst_t, src_t = self._copy_page_pairs_async(hit_dst, hit_src)
                torch.ops.vllm_sm70_fn_prefill.copy_qsa_pages(
                    history,
                    scales if self.fp8 else None,
                    self._gpu_page_cache_hist,
                    self._gpu_page_cache_scales if self.fp8 else None,
                    dst_t,
                    src_t,
                )
            if not miss_indices:
                return
            self.sync_pending_d2h()
            # Group contiguous miss indices and populate GPU cache after host copy
            m_start = miss_indices[0]
            m_prev = m_start
            miss_ranges = []
            for mi in miss_indices[1:]:
                if mi == m_prev + 1:
                    m_prev = mi
                else:
                    miss_ranges.append((m_start, m_prev + 1))
                    m_start = m_prev = mi
            miss_ranges.append((m_start, m_prev + 1))
            for m_lo, m_hi in miss_ranges:
                self._stage_range_from_host(plan, history, scales, m_lo, m_hi)
            # Populate at most _gpu_cache_cap unique most-recent miss pages so
            # ring wrap-around cannot alias two pages onto the same cache slot.
            miss_selected: list[tuple[int, int]] = []
            seen_miss_blks: set[int] = set()
            for mi in reversed(miss_indices):
                phys_blk = int(sources_np[mi])
                if phys_blk in seen_miss_blks:
                    continue
                seen_miss_blks.add(phys_blk)
                miss_selected.append((phys_blk, mi))
                if len(miss_selected) >= self._gpu_cache_cap:
                    break
            miss_selected.reverse()
            inst_dst = []
            inst_src = []
            for phys_blk, mi in miss_selected:
                sl = self._alloc_gpu_cache_slot(phys_blk)
                inst_dst.append(sl)
                inst_src.append(mi)
            dst_c, src_c = self._copy_page_pairs_async(inst_dst, inst_src)
            torch.ops.vllm_sm70_fn_prefill.copy_qsa_pages(
                self._gpu_page_cache_hist,
                self._gpu_page_cache_scales if self.fp8 else None,
                history,
                scales if self.fp8 else None,
                dst_c,
                src_c,
            )
            return
        self.sync_pending_d2h()
        self._stage_range_from_host(plan, history, scales, first, last)

    def _stage_range_from_host(self, plan, history, scales, first, last):
        runs, _, _, pages, _ = plan[:5]
        if last <= first:
            return
        page = self.page_size
        source = self.host if self.host is not None else self.history
        if source.is_cuda:
            # Mapped host history: copy every run on the copy engine. Each run
            # is at least one whole page (hundreds of KiB), so DMA submission
            # is cheap, and unlike the SM gather it neither occupies SMs nor
            # slows the model kernels it overlaps with on the prefetch stream.
            if self._stage_host_run is not None:
                copies = []
                for source_block, target, count in runs:
                    if target >= last:
                        break
                    lo, hi = max(target, first), min(target + count, last)
                    if lo < hi:
                        copies.append((source_block + lo - target, lo, hi - lo))
                if copies and all(
                    self._stage_host_run(source, self.scales, history, scales, *run)
                    for run in copies
                ):
                    return
            # Device-addressable history (the mapped serving pool): one
            # gather launch for the pages and their scales.
            words = 2 * page * self.dim * source.element_size() // 8
            block = min(4096, triton.next_power_of_2(words))
            scale_count = 2 * page if self.fp8 else 0
            _stage_pages[(last - first, triton.cdiv(words, block))](
                source.view(-1).view(torch.int64),
                history[first:].reshape(-1).view(torch.int64),
                self.scales,
                scales[first * page :] if self.fp8 else scales,
                pages[first:last],
                WORDS=words,
                SCALES=scale_count,
                BLOCK=block,
                SCALE_BLOCK=triton.next_power_of_2(max(scale_count, 1)),
            )
            return
        for source_block, target, count in runs:
            lo, hi = max(target, first), min(target + count, last)
            if lo >= hi:
                continue
            src = source_block + lo - target
            history[lo:hi].copy_(source[src : src + hi - lo], non_blocking=True)
            if self.fp8:
                scales[lo * page : hi * page].copy_(
                    self.host_scales[src * page : (src + hi - lo) * page],
                    non_blocking=True,
                )

    def prefix_pages(self, plan, new_tokens):
        """Staged pages holding only tokens written before this step."""
        if len(plan) >= 6 and plan[5] is not None:
            return int(plan[5])
        lengths = plan[4]
        if len(lengths) != 1:
            return 0
        return max(0, lengths[0] - new_tokens) // self.page_size

    def prefetch_prefix(
        self, plan, new_tokens, capacity_tokens, slot, stream, buffer_free
    ):
        """Stage this owner's prefix pages into buffer `slot` on `stream`
        (after `buffer_free`); returns the completion event."""
        prefix = self.prefix_pages(plan, new_tokens)
        stream.wait_stream(torch.cuda.current_stream())
        if buffer_free is not None:
            stream.wait_event(buffer_free)
        with torch.cuda.stream(stream):
            history, scales = self._stage_views(capacity_tokens, slot)
            self._stage_range(plan, history, scales, 0, prefix)
            if not self.fp8:
                scales.copy_(self.host_scales, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        return done, prefix

    def stage_history(
        self,
        block_table,
        lengths,
        capacity_tokens,
        plan=None,
        slot=0,
        staged_pages=0,
        upto=None,
    ):
        """Copy every request's history pages to a shared device buffer.

        Returns (history, scales, table) for the device-history reader, the
        table remapped to the staged pages, or None when the history does not
        fit (or is not on the host). Copies run on the current stream after
        this step's writes, so the current chunk's own tokens are included.
        The first `staged_pages` pages are already in buffer `slot`; with
        `upto`, pages from `upto` on are left for write_staged.
        """
        if self.device_reference or capacity_tokens <= 0:
            return None
        if plan is None:
            plan = self.stage_plan(block_table, lengths, capacity_tokens)
        if plan is None:
            return None
        _, k, staged_table, _, _ = plan[:5]
        page = self.page_size
        history, scales = self._stage_views(capacity_tokens, slot)
        self._stage_range(
            plan, history, scales, staged_pages, k if upto is None else min(upto, k)
        )
        if not self.fp8 and not staged_pages:
            scales.copy_(self.host_scales, non_blocking=True)
        return history[:k], scales[: k * page] if self.fp8 else scales, staged_table

    def gather(self, indices, block_table, token_to_req, positions, lengths):
        self._resolve(indices, block_table, token_to_req, positions, lengths, 1)
        key, value = self.staging[: indices.shape[0]].unbind(1)
        return key, value, self.remapped[: indices.shape[0]]

    def resolve(self, indices, block_table, token_to_req, positions, lengths):
        self._resolve(indices, block_table, token_to_req, positions, lengths, 2)
        return self.resolved[: indices.shape[0]]

    def resolve_hot(self, indices, block_table, token_to_req, positions, lengths):
        """Install selected pages in the hot cache without staging values.

        Returns hot token ids (-1: read the authoritative history, -2: not
        selected) for readers that also address the history directly.
        """
        self._resolve(indices, block_table, token_to_req, positions, lengths, 0)
        return self.resolved[: indices.shape[0]]

    def warm_hot_staged(self, block_table, staged_table, history, scales, lengths):
        """Warm the hot cache directly from device-staged prefill history."""
        if (
            self._warm_hot_staged_op is None
            or not self.device_history_hot
            or block_table.stride(1) != 1
            or staged_table.stride(1) != 1
            or not lengths.is_contiguous()
        ):
            return
        if (
            not torch.cuda.is_current_stream_capturing()
            and hasattr(torch.ops, "vllm_sm70_fn_prefill")
            and hasattr(torch.ops.vllm_sm70_fn_prefill, "inc_hot_epoch")
        ):
            torch.ops.vllm_sm70_fn_prefill.inc_hot_epoch(self.epoch)
        self._warm_hot_staged_op(
            history,
            scales,
            self.hot_values,
            self.hot_scales if self.hot_fp8 else None,
            self.tags,
            self.stamps,
            self.epoch,
            self.hands,
            self.page_slots,
            block_table,
            staged_table,
            lengths,
            self.blocks,
        )

    def _resolve(self, indices, block_table, token_to_req, positions, lengths, stage):
        rows = indices.shape[0]
        # Stage 1 (gather) is bounded by the Triton miss staging rows; stages
        # 0 and 2 can cover every resolved row (max_num_seqs * (1 + MTP)).
        capacity = self.rows if stage == 1 else self.resolve_rows
        if indices.shape[1] != self.width or rows > capacity:
            raise ValueError("Host KV selection exceeds fixed staging capacity")
        if block_table.shape[0] != lengths.numel():
            raise ValueError("Host KV request metadata disagrees")
        if rows:
            self.sync_pending_d2h()
            if (
                stage == 0
                and self._resolve_hot_op is not None
                and indices.stride(1) == 1
                and block_table.stride(1) == 1
                and token_to_req.is_contiguous()
                and positions.is_contiguous()
                and lengths.is_contiguous()
                and positions.dtype in (torch.int32, torch.int64)
            ):
                self._resolve_hot_op(
                    self.history,
                    self.scales,
                    self.hot_values,
                    self.hot_scales if self.hot_fp8 else None,
                    self.tags,
                    self.stamps,
                    self.epoch,
                    self.hands,
                    self.page_slots,
                    self._stats,
                    self._miss_queue,
                    indices,
                    block_table,
                    token_to_req,
                    positions,
                    lengths,
                    self.positions,
                    self.lengths,
                    self.resolved,
                )
                return
            _protect[(rows, triton.cdiv(self.width, 256))](
                indices,
                block_table,
                token_to_req,
                positions,
                lengths,
                self.tags,
                self.page_slots,
                self.stamps,
                self.epoch,
                self.positions,
                self.lengths,
                self.initial,
                self.width,
                block_table.shape[1],
                block_table.stride(0),
                indices.stride(0),
                block_table.shape[0],
                self.blocks,
                self.page_size,
                self.sets,
                num_warps=4,
            )
            _gather[(rows, triton.cdiv(self.width, 16))](
                self.history,
                self.scales,
                self.hot_values,
                self.tags,
                self.stamps,
                self.epoch,
                self.hands,
                self.page_slots,
                self._stats,
                indices,
                block_table,
                token_to_req,
                positions,
                lengths,
                self.staging,
                self.remapped,
                self.initial,
                self.resolved,
                self.width,
                self.padded,
                block_table.shape[1],
                block_table.stride(0),
                indices.stride(0),
                block_table.shape[0],
                self.blocks,
                self.page_size,
                self.dim,
                self.sets,
                self.fp8,
                stage,
                HOT_FP8=self.hot_fp8,
                HotScales=self.hot_scales,
                HANDS=self.num_hands,
                INT8=self.int8,
                num_warps=4,
            )

    @property
    def stats(self):
        """Reduce diagnostic counters only when explicitly requested."""
        return self._stats.sum(0)
