# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing groups of the grouped skinny MoE calls.

The slots of a routing (token x top-k) are sorted by expert, and consecutive
equal experts form a group: ``gids[g]`` is the group's expert, ``goff[g]`` its
first slot in the sorted order. Unused group slots stay empty (``goff == S``,
``gids == 0``). All shapes are fixed, so the launch is CUDA-graph safe.
"""

import torch

from vllm.triton_utils import tl, triton

# Up to this many slots one program sorts the whole routing: one warp (a
# register/shuffle bitonic sort) up to 128 slots, the 8 of a decode token to
# the 128 of a 16-token speculative verify; more warps up to 512 slots.
_ONE_WARP_SLOTS = 128
_ONE_PROGRAM_SLOTS = 512
_ONE_PROGRAM_WARPS = 8
# Larger routings are counted and placed per block of slots by many programs.
_SLOTS_PER_BLOCK = 256
_BLOCK_WARPS = 4
# Rows of the per-block expert counts one placement program sums per loop step;
# more rows spill registers at 512 experts.
_COUNT_ROWS_PER_STEP = 8


def group_routing_reference(
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The routing groups as torch ops; defines the result for any slot count."""
    device = topk_ids.device
    flat = topk_ids.reshape(-1).to(torch.int64)
    num_slots = flat.numel()
    perm = torch.argsort(flat, stable=True).to(torch.int32)
    sorted_e = flat[perm.long()]
    new_group = torch.ones(num_slots, dtype=torch.bool, device=device)
    new_group[1:] = sorted_e[1:] != sorted_e[:-1]
    gidx = torch.cumsum(new_group, 0) - 1
    goff = torch.full((num_slots + 1,), num_slots, dtype=torch.int64, device=device)
    goff.scatter_reduce_(
        0,
        gidx,
        torch.arange(num_slots, dtype=torch.int64, device=device),
        reduce="amin",
    )
    gids = torch.zeros(num_slots, dtype=torch.int64, device=device)
    gids.scatter_(0, gidx, sorted_e)
    return perm, gids.to(torch.int32), goff.to(torch.int32)


@triton.jit
def _group_routing_kernel(
    ids_ptr,
    perm_ptr,
    gids_ptr,
    goff_ptr,
    num_slots,
    BLOCK: tl.constexpr,
    LOG2_BLOCK: tl.constexpr,
):
    slot = tl.arange(0, BLOCK)
    valid = slot < num_slots
    expert = tl.load(ids_ptr + slot, mask=valid, other=0).to(tl.int32)
    # One sort key per slot, expert-major and slot-minor: the keys are distinct,
    # so sorting them is the stable sort by expert and the slot index rides in
    # the low bits (needs |expert| < 2**(31 - LOG2_BLOCK), far above any expert
    # count). Padding lanes take the largest key and end up behind every slot.
    key = tl.where(valid, expert * BLOCK + slot, 0x7FFFFFFF)
    ordered = tl.sort(key)
    perm = ordered & (BLOCK - 1)
    sorted_expert = ordered >> LOG2_BLOCK
    previous_expert = tl.gather(sorted_expert, tl.maximum(slot - 1, 0), axis=0)
    starts = valid & ((slot == 0) | (sorted_expert != previous_expert))
    group = tl.cumsum(starts.to(tl.int32), axis=0) - 1
    tl.store(perm_ptr + slot, perm, mask=valid)
    # Unused group rows first, then each group start scatters into its row; the
    # barrier orders the two writes to the same address.
    tl.store(goff_ptr + slot, num_slots, mask=valid)
    tl.store(gids_ptr + slot, 0, mask=valid)
    tl.debug_barrier()
    tl.store(goff_ptr + group, slot, mask=starts)
    tl.store(gids_ptr + group, sorted_expert, mask=starts)
    tl.store(goff_ptr + num_slots, num_slots)


@triton.jit
def _block_counts_kernel(
    ids_ptr,
    counts_ptr,
    num_slots,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
):
    # counts[block, expert]: how many slots of this block route to the expert.
    block = tl.program_id(0)
    slot = block * BLOCK + tl.arange(0, BLOCK)
    valid = slot < num_slots
    expert = tl.load(ids_ptr + slot, mask=valid, other=0).to(tl.int32)
    counts = tl.histogram(expert, EXPERTS, mask=valid)
    tl.store(counts_ptr + block * EXPERTS + tl.arange(0, EXPERTS), counts)


@triton.jit
def _place_block_kernel(
    ids_ptr,
    counts_ptr,
    perm_ptr,
    gids_ptr,
    goff_ptr,
    num_slots,
    num_blocks,
    BLOCK: tl.constexpr,
    LOG2_BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
    ROWS: tl.constexpr,
):
    block = tl.program_id(0)
    expert_index = tl.arange(0, EXPERTS)
    # Over all blocks: each expert's slot total, the slots it has in the blocks
    # before this one, and its slots in this block. The sorted order is
    # expert-major, then block, then slot, which is the stable order by expert.
    total = tl.zeros([EXPERTS], dtype=tl.int32)
    before = tl.zeros([EXPERTS], dtype=tl.int32)
    own = tl.zeros([EXPERTS], dtype=tl.int32)
    for first_row in range(0, num_blocks, ROWS):
        row = first_row + tl.arange(0, ROWS)
        counts = tl.load(
            counts_ptr + row[:, None] * EXPERTS + expert_index[None, :],
            mask=(row < num_blocks)[:, None],
            other=0,
        )
        total += tl.sum(counts, axis=0)
        before += tl.sum(tl.where((row < block)[:, None], counts, 0), axis=0)
        own += tl.sum(tl.where((row == block)[:, None], counts, 0), axis=0)
    expert_start = tl.cumsum(total, axis=0) - total
    # Sorted position = start of the expert + its slots in earlier blocks + the
    # slot's rank among this block's slots of the same expert. The block sort
    # below yields expert-start-in-block + rank, so subtract the former.
    shift = expert_start + before - (tl.cumsum(own, axis=0) - own)

    local = tl.arange(0, BLOCK)
    slot = block * BLOCK + local
    valid = slot < num_slots
    expert = tl.load(ids_ptr + slot, mask=valid, other=0).to(tl.int32)
    # The key packing of _group_routing_kernel: distinct, so the sort is stable.
    key = tl.where(valid, expert * BLOCK + local, 0x7FFFFFFF)
    ordered = tl.sort(key)
    sorted_valid = local < num_slots - block * BLOCK
    sorted_expert = tl.where(sorted_valid, ordered >> LOG2_BLOCK, 0)
    position = tl.gather(shift, sorted_expert, axis=0) + local
    tl.store(
        perm_ptr + position,
        block * BLOCK + (ordered & (BLOCK - 1)),
        mask=sorted_valid,
    )

    # Group rows: block 0 writes the used ones, every block the unused ones of
    # its own slot range, so no two programs write the same row.
    used = total > 0
    group = tl.cumsum(used.to(tl.int32), axis=0) - 1
    num_groups = tl.sum(used.to(tl.int32), axis=0)
    first_block = block == 0
    tl.store(goff_ptr + group, expert_start, mask=used & first_block)
    tl.store(gids_ptr + group, expert_index, mask=used & first_block)
    unused = valid & (slot >= num_groups)
    tl.store(goff_ptr + slot, num_slots, mask=unused)
    tl.store(gids_ptr + slot, 0, mask=unused)
    tl.store(goff_ptr + num_slots, num_slots, mask=first_block)


def _route_in_one_program(
    flat_ids: torch.Tensor,
    perm: torch.Tensor,
    gids: torch.Tensor,
    goff: torch.Tensor,
    num_warps: int,
) -> None:
    num_slots = flat_ids.numel()
    # tl.sort needs at least two lanes.
    block = max(2, triton.next_power_of_2(num_slots))
    _group_routing_kernel[(1,)](
        flat_ids,
        perm,
        gids,
        goff,
        num_slots,
        BLOCK=block,
        LOG2_BLOCK=block.bit_length() - 1,
        num_warps=num_warps,
    )


def _route_in_blocks(
    flat_ids: torch.Tensor,
    num_experts: int,
    perm: torch.Tensor,
    gids: torch.Tensor,
    goff: torch.Tensor,
) -> None:
    num_slots = flat_ids.numel()
    num_blocks = triton.cdiv(num_slots, _SLOTS_PER_BLOCK)
    # tl.histogram counts into power-of-two bins; the padding bins stay zero.
    experts = triton.next_power_of_2(num_experts)
    counts = torch.empty(
        (num_blocks, experts), dtype=torch.int32, device=flat_ids.device
    )
    _block_counts_kernel[(num_blocks,)](
        flat_ids,
        counts,
        num_slots,
        BLOCK=_SLOTS_PER_BLOCK,
        EXPERTS=experts,
        num_warps=_BLOCK_WARPS,
    )
    _place_block_kernel[(num_blocks,)](
        flat_ids,
        counts,
        perm,
        gids,
        goff,
        num_slots,
        num_blocks,
        BLOCK=_SLOTS_PER_BLOCK,
        LOG2_BLOCK=_SLOTS_PER_BLOCK.bit_length() - 1,
        EXPERTS=experts,
        ROWS=_COUNT_ROWS_PER_STEP,
        num_warps=_BLOCK_WARPS,
    )


def group_routing(
    topk_ids: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort order, group experts and group offsets of a routing, int32 tensors
    of ``S``, ``S`` and ``S + 1`` entries (``S`` = token x top-k slots), equal
    to :func:`group_routing_reference`. Every id must lie in
    ``[0, num_experts)``."""
    num_slots = topk_ids.numel()
    device = topk_ids.device
    flat_ids = topk_ids.reshape(-1)
    perm = torch.empty(num_slots, dtype=torch.int32, device=device)
    gids = torch.empty(num_slots, dtype=torch.int32, device=device)
    goff = torch.empty(num_slots + 1, dtype=torch.int32, device=device)
    if num_slots <= _ONE_WARP_SLOTS:
        _route_in_one_program(flat_ids, perm, gids, goff, num_warps=1)
    elif num_slots <= _ONE_PROGRAM_SLOTS:
        _route_in_one_program(flat_ids, perm, gids, goff, num_warps=_ONE_PROGRAM_WARPS)
    else:
        _route_in_blocks(flat_ids, num_experts, perm, gids, goff)
    return perm, gids, goff
