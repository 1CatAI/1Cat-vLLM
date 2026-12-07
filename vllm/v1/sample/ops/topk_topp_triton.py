# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Combined Top-K and Top-P Triton kernels.

Based on the paper "Qrita: High-performance Top-k and Top-p Algorithm for GPUs
using Pivot-based Truncation and Selection" By Park et al.
(https://arxiv.org/abs/2602.01518)

"""

import torch

import vllm.envs as envs
from vllm.config.execution_policy import layer_policy
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.sample.ops.topk_topp_runtime import bind_topk_topp_runtime


def _use_sm70_topk_topp_8_warps(
    device: torch.device,
    batch_size: int,
    vocab_size: int,
    topk_enabled: bool,
    topp_enabled: bool,
    policy=None,
) -> bool:
    if (
        device.type != "cuda"
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability((7, 0))
    ):
        return False

    policy = layer_policy() if policy is None else policy
    if (
        policy.value("topk_topp_b8_b16_warps8")
        and vocab_size == 154_880
        and batch_size == 8
        and not topk_enabled
        and topp_enabled
    ):
        return True
    if (
        policy.value("topk_topp_b8_b16_warps8")
        and vocab_size == 248_320
        and batch_size in (8, 16)
        and topk_enabled
        and topp_enabled
    ):
        return True
    return (
        vocab_size == 248_320
        and topk_enabled
        and topp_enabled
        and policy.value("topk_topp_warps8")
        and batch_size in (5, 10, 20, 40, 60, 80)
    )


# fmt: off
_NORMAL_CDF_TO_SIGMA_TABLE = [
  3.656,  3.650,  3.650,  3.650,  3.626,  3.626,  3.626,  3.514,  3.514,  3.503, 
  3.503,  3.434,  3.434,  3.428,  3.428,  3.387,  3.380,  3.380,  3.376,  3.373, 
  3.373,  3.356,  3.354,  3.354,  3.291,  3.249,  3.234,  3.214,  3.198,  3.198, 
  3.185,  3.177,  3.177,  3.165,  3.164,  3.161,  3.138,  3.120,  3.115,  3.113, 
  3.093,  3.066,  3.054,  3.043,  3.037,  3.023,  2.993,  2.991,  2.976,  2.970, 
  2.952,  2.946,  2.932,  2.908,  2.902,  2.895,  2.886,  2.874,  2.861,  2.844, 
  2.836,  2.810,  2.801,  2.790,  2.784,  2.779,  2.767,  2.757,  2.745,  2.733, 
  2.723,  2.716,  2.693,  2.678,  2.671,  2.656,  2.649,  2.629,  2.611,  2.595, 
  2.592,  2.585,  2.574,  2.550,  2.543,  2.534,  2.521,  2.518,  2.497,  2.485, 
  2.468,  2.450,  2.441,  2.430,  2.412,  2.402,  2.389,  2.383,  2.377,  2.364, 
  2.349,  2.338,  2.332,  2.319,  2.310,  2.301,  2.282,  2.274,  2.266,  2.250, 
  2.242,  2.236,  2.226,  2.215,  2.207,  2.196,  2.179,  2.171,  2.162,  2.147, 
  2.135,  2.121,  2.109,  2.095,  2.085,  2.073,  2.063,  2.045,  2.030,  2.016, 
  2.003,  1.992,  1.983,  1.972,  1.960,  1.949,  1.940,  1.928,  1.912,  1.897, 
  1.881,  1.869,  1.854,  1.838,  1.824,  1.807,  1.792,  1.779,  1.764,  1.751, 
  1.739,  1.726,  1.711,  1.697,  1.685,  1.668,  1.652,  1.636,  1.622,  1.603, 
  1.585,  1.568,  1.551,  1.534,  1.513,  1.499,  1.480,  1.464,  1.441,  1.422, 
  1.394,  1.373,  1.347,  1.320,  1.296,  1.270,  1.246,  1.219,  1.190,  1.163, 
  1.135,  1.104,  1.073,  1.041,  1.006,  0.969,  0.931,  0.894,  0.851,  0.806, 
  0.757,  0.702,  0.643,  0.574,  0.498,  0.405,  0.288,  0.134, -0.110, -3.813 
]

_PERCENTILE_TO_STD_TABLE = [
  2.576,  2.319,  2.178,  2.064,  1.968,  1.892,  1.819,  1.757,  1.708,  1.659, 
  1.616,  1.568,  1.526,  1.492,  1.456,  1.420,  1.382,  1.342,  1.309,  1.280, 
  1.249,  1.221,  1.193,  1.169,  1.145,  1.121,  1.095,  1.073,  1.050,  1.030, 
  1.008,  0.987,  0.966,  0.945,  0.926,  0.910,  0.891,  0.871,  0.854,  0.837, 
  0.819,  0.803,  0.784,  0.767,  0.753,  0.734,  0.719,  0.702,  0.690,  0.675, 
  0.658,  0.640,  0.625,  0.609,  0.595,  0.578,  0.564,  0.550,  0.537,  0.521, 
  0.509,  0.495,  0.481,  0.466,  0.453,  0.439,  0.424,  0.410,  0.397,  0.383, 
  0.370,  0.356,  0.343,  0.330,  0.316,  0.302,  0.289,  0.274,  0.261,  0.247, 
  0.235,  0.223,  0.209,  0.196,  0.184,  0.172,  0.159,  0.149,  0.137,  0.124, 
  0.112,  0.100,  0.086,  0.074,  0.062,  0.050,  0.035,  0.023,  0.009, -0.003, 
 -0.015, -0.027, -0.039, -0.052, -0.063, -0.074, -0.085, -0.097, -0.109, -0.122, 
 -0.134, -0.147, -0.158, -0.171, -0.184, -0.196, -0.210, -0.223, -0.235, -0.248, 
 -0.261, -0.275, -0.289, -0.302, -0.317, -0.328, -0.341, -0.353, -0.368, -0.382, 
 -0.396, -0.410, -0.426, -0.439, -0.452, -0.465, -0.480, -0.493, -0.507, -0.521, 
 -0.537, -0.551, -0.568, -0.582, -0.597, -0.614, -0.628, -0.643, -0.658, -0.673, 
 -0.691, -0.706, -0.721, -0.738, -0.754, -0.769, -0.789, -0.808, -0.824, -0.838, 
 -0.857, -0.877, -0.893, -0.912, -0.929, -0.947, -0.965, -0.983, -1.003, -1.027, 
 -1.050, -1.070, -1.092, -1.117, -1.139, -1.162, -1.189, -1.216, -1.241, -1.272, 
 -1.300, -1.330, -1.367, -1.404, -1.441, -1.485, -1.523, -1.564, -1.607, -1.658, 
 -1.710, -1.778, -1.832, -1.901, -1.978, -2.068, -2.174, -2.325, -2.577, -3.813 
]
# fmt: on


@triton.jit
def _update_min_larger_stats(data, above_mask, min_larger, num_min_larger, sentinel):
    """Update running (min, count) of values above a pivot across tiles.

    Tracks the smallest value strictly above a pivot and how many times
    it occurs.  Called once per tile per pivot; the running state is
    carried across tiles via `min_larger` / `num_min_larger`.

    Merge rule:
      - tile min < running min  → replace both
      - tile min == running min → accumulate count
      - tile min > running min  → keep running values
    """
    tile_min = tl.min(tl.where(above_mask, data, sentinel))
    tile_eq = above_mask & (tl.abs(data - tile_min) < 1e-9)
    tile_cnt = tl.sum(tile_eq)
    is_new = tile_min < min_larger
    is_same = tl.abs(tile_min - min_larger) < 1e-9
    num_min_larger = tl.where(is_new, tile_cnt, num_min_larger + tile_cnt * is_same)
    min_larger = tl.minimum(min_larger, tile_min)
    return min_larger, num_min_larger


@triton.jit(do_not_specialize_on_alignment=["BATCH_SIZE"])
def _topk_topp_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    BUFFER,
    PERCENTILE_TO_STD_TABLE,
    NORMAL_CDF_TO_SIGMA_TABLE,
    K,
    P,
    BATCH_SIZE,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_TRUNC: tl.constexpr,
    TOPK_ENABLED: tl.constexpr,
    TOPP_ENABLED: tl.constexpr,
    REFERENCE_ROWS=None,
):
    NUM_TILES: tl.constexpr = (VOCAB_SIZE + BLOCK_SIZE - 1) // BLOCK_SIZE
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for row_id in tl.range(pid, BATCH_SIZE, num_programs):
        LOGITS_ROW = LOGITS + row_id * LOGITS_STRIDE_0
        BUFFER_ROW = BUFFER + pid * VOCAB_SIZE

        final_pivot = -float("inf")
        duplicate_logit = float("inf")
        num_duplicate_logit = tl.zeros((), dtype=tl.uint32)
        num_keep = tl.zeros((), dtype=tl.uint32)
        num_kept = tl.zeros((), dtype=tl.uint32)
        needs_reference = tl.full((), False, tl.int1)

        max_logit = -float("inf")
        min_logit = float("inf")

        if TOPK_ENABLED:
            k = tl.load(K + row_id)
            if k < VOCAB_SIZE:
                # Zeroth pass: Compute avg and std from a sample block
                offs = tl.arange(0, BLOCK_SIZE)
                mask_n = offs < VOCAB_SIZE
                logits_blk0 = tl.load(
                    LOGITS_ROW + offs, mask=mask_n, other=-float("inf")
                )
                # Exclude -inf values (e.g. from grammar bitmasks) from
                # statistics to avoid NaN in pivot computation.
                finite_mask = (logits_blk0 > -float("inf")) & mask_n
                num_finite = tl.sum(finite_mask)
                finite_logits = tl.where(finite_mask, logits_blk0, 0.0)
                avg_logit = tl.where(
                    num_finite > 0, tl.sum(finite_logits) / num_finite, 0.0
                )
                sq_avg_logit = tl.where(
                    num_finite > 0,
                    tl.sum(finite_logits * finite_logits) / num_finite,
                    0.0,
                )
                std_logit = tl.sqrt(
                    tl.maximum(sq_avg_logit - avg_logit * avg_logit, 0.0)
                )

                # Calculate outlier pivot t for Gaussian sigma-truncation
                percentile = tl.cast(k / VOCAB_SIZE * 200, tl.uint32)
                percentile = tl.minimum(percentile, 199)
                sigma = tl.load(PERCENTILE_TO_STD_TABLE + percentile)
                sigma = sigma + tl.abs(sigma) * -0.15
                outlier_pivot = avg_logit + std_logit * sigma
                num_outliers = tl.zeros((), dtype=tl.uint32)

                # First pass: compute max and min logits and gather outliers
                num_finite_total = tl.zeros((), dtype=tl.uint32)
                for i in range(0, NUM_TILES):
                    offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask_n = offs_n < VOCAB_SIZE
                    logits_blk = tl.load(
                        LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                    )

                    max_logit = tl.maximum(max_logit, tl.max(logits_blk))
                    # Exclude -inf from min to keep binary search bounds
                    # finite (avoids NaN pivots).
                    finite_blk_mask = logits_blk > -float("inf")
                    finite_blk = tl.where(finite_blk_mask, logits_blk, float("inf"))
                    min_logit = tl.minimum(min_logit, tl.min(finite_blk))
                    num_finite_total += tl.sum(finite_blk_mask & mask_n)

                    outlier_mask = (logits_blk > outlier_pivot) & mask_n
                    cumulative_pos = tl.cast(
                        tl.cumsum(outlier_mask) - 1 + num_outliers, tl.int32
                    )
                    num_outliers += tl.sum(outlier_mask)
                    write_pos = tl.where(outlier_mask, cumulative_pos, -1)
                    tl.store(BUFFER_ROW + write_pos, logits_blk, mask=outlier_mask)

                # Second passes: Ternary search for pivots
                num_iters = 0
                k_pivot = float("inf")
                k_pivots_num = tl.zeros((), dtype=tl.uint32)
                min_larger = float("inf")
                num_min_larger = tl.zeros((), dtype=tl.uint32)
                # With fewer than k logits above the smallest finite one, the
                # k-th largest is that smallest logit (at most k finite logits,
                # e.g. under a grammar mask, or its tie straddles k), and every
                # finite logit survives. The whole-row search starts at the
                # smallest logit and only probes pivots above it, so it would
                # drop all of its copies. More than k outliers place the outlier
                # search's start below the k-th largest, so only the whole-row
                # search needs the count (the others keep 0 and, with more than
                # k finite logits, a False condition).
                num_min_logit = tl.zeros((), dtype=tl.uint32)
                if num_outliers <= k:
                    for i in range(0, NUM_TILES):
                        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                        logits_blk = tl.load(
                            LOGITS_ROW + offs_n,
                            mask=offs_n < VOCAB_SIZE,
                            other=-float("inf"),
                        )
                        num_min_logit += tl.sum(logits_blk == min_logit)
                topk_masks_nothing = num_finite_total - num_min_logit < k
                if topk_masks_nothing:
                    k_pivot = -float("inf")
                elif num_outliers > k:
                    max_range = max_logit
                    min_range = outlier_pivot
                    search_range = tl.cast(num_outliers, tl.int32)
                    search_iters = tl.cast(
                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                        tl.int32,
                    )
                    found_pivot = 0
                    while found_pivot == 0:
                        k_pivot_0 = (max_range - min_range) * 1.0 / 3.0 + min_range
                        k_pivots_num_0 = tl.zeros((), dtype=tl.uint32)
                        min_larger_0 = float("inf")
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                        k_pivot_1 = (max_range - min_range) * 2.0 / 3.0 + min_range
                        k_pivots_num_1 = tl.zeros((), dtype=tl.uint32)
                        min_larger_1 = float("inf")
                        num_min_larger_1 = tl.zeros((), dtype=tl.uint32)

                        # Single fused pass: compute k_pivots_num,
                        # min_larger, and num_min_larger together to avoid
                        # a second data scan. See _update_min_larger_stats
                        # for the tile-level merge logic.
                        for i in range(0, search_iters):
                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            logits_blk2 = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=-float("inf")
                            )

                            above_0 = logits_blk2 > k_pivot_0
                            above_1 = logits_blk2 > k_pivot_1
                            k_pivots_num_0 += tl.sum(above_0)
                            k_pivots_num_1 += tl.sum(above_1)

                            min_larger_0, num_min_larger_0 = _update_min_larger_stats(
                                logits_blk2,
                                above_0,
                                min_larger_0,
                                num_min_larger_0,
                                float("inf"),
                            )
                            min_larger_1, num_min_larger_1 = _update_min_larger_stats(
                                logits_blk2,
                                above_1,
                                min_larger_1,
                                num_min_larger_1,
                                float("inf"),
                            )

                        # Check if any of the pivots satisfy termination condition
                        if (
                            k_pivots_num_0 >= k
                            and k_pivots_num_0 - num_min_larger_0 < k
                        ):
                            k_pivot = k_pivot_0
                            k_pivots_num = k_pivots_num_0
                            min_larger = min_larger_0
                            num_min_larger = num_min_larger_0
                            found_pivot = 1
                        if (
                            k_pivots_num_1 >= k
                            and k_pivots_num_1 - num_min_larger_1 < k
                        ):
                            k_pivot = k_pivot_1
                            k_pivots_num = k_pivots_num_1
                            min_larger = min_larger_1
                            num_min_larger = num_min_larger_1
                            found_pivot = 1

                        # Update range
                        if k_pivots_num_1 > k:
                            min_range = k_pivot_1
                        elif k_pivots_num_0 > k:
                            min_range = k_pivot_0

                        if k_pivots_num_0 < k:
                            max_range = k_pivot_0
                        elif k_pivots_num_1 < k:
                            max_range = k_pivot_1

                        num_iters += 1
                        if num_iters >= 18 or tl.abs(min_range - max_range) < 1e-9:
                            k_pivot = (max_range + min_range) / 2.0
                            found_pivot = 1
                else:
                    # If top-k outlier gathering failed, search whole logit space
                    max_range = max_logit
                    min_range = min_logit
                    found_pivot = 0
                    while found_pivot == 0:
                        k_pivot_0 = (max_range - min_range) * 1.0 / 4.0 + min_range
                        k_pivots_num_0 = tl.zeros((), dtype=tl.uint32)
                        min_larger_0 = float("inf")
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                        k_pivot_1 = (max_range - min_range) * 2.0 / 4.0 + min_range
                        k_pivots_num_1 = tl.zeros((), dtype=tl.uint32)
                        min_larger_1 = float("inf")
                        num_min_larger_1 = tl.zeros((), dtype=tl.uint32)

                        # Single fused pass over full vocab (same approach
                        # as the buffer path above).
                        for i in range(0, NUM_TILES):
                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                            mask_n = offs_n < VOCAB_SIZE
                            logits_blk2 = tl.load(
                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                            )

                            above_0 = logits_blk2 > k_pivot_0
                            above_1 = logits_blk2 > k_pivot_1
                            k_pivots_num_0 += tl.sum(above_0)
                            k_pivots_num_1 += tl.sum(above_1)

                            min_larger_0, num_min_larger_0 = _update_min_larger_stats(
                                logits_blk2,
                                above_0,
                                min_larger_0,
                                num_min_larger_0,
                                float("inf"),
                            )
                            min_larger_1, num_min_larger_1 = _update_min_larger_stats(
                                logits_blk2,
                                above_1,
                                min_larger_1,
                                num_min_larger_1,
                                float("inf"),
                            )

                        # Check if any of the pivots satisfy termination condition
                        if (
                            k_pivots_num_0 >= k
                            and k_pivots_num_0 - num_min_larger_0 < k
                        ):
                            k_pivot = k_pivot_0
                            k_pivots_num = k_pivots_num_0
                            min_larger = min_larger_0
                            num_min_larger = num_min_larger_0
                            found_pivot = 1
                        if (
                            k_pivots_num_1 >= k
                            and k_pivots_num_1 - num_min_larger_1 < k
                        ):
                            k_pivot = k_pivot_1
                            k_pivots_num = k_pivots_num_1
                            min_larger = min_larger_1
                            num_min_larger = num_min_larger_1
                            found_pivot = 1

                        # Update range
                        if k_pivots_num_1 > k:
                            min_range = k_pivot_1
                        elif k_pivots_num_0 > k:
                            min_range = k_pivot_0

                        if k_pivots_num_0 < k:
                            max_range = k_pivot_0
                        elif k_pivots_num_1 < k:
                            max_range = k_pivot_1

                        num_iters += 1
                        if num_iters >= 18 or tl.abs(min_range - max_range) < 1e-9:
                            k_pivot = (max_range + min_range) / 2.0
                            if (
                                num_iters >= 18
                                and tl.abs(min_range - max_range) >= 1e-9
                            ):
                                needs_reference = tl.full((), True, tl.int1)
                            found_pivot = 1

                duplicate_logit = min_larger
                num_duplicate_logit = num_min_larger
                num_keep = num_duplicate_logit - (k_pivots_num - k)
                needs_reference = needs_reference | (num_keep < num_duplicate_logit)
                num_kept = tl.zeros((), dtype=tl.uint32)

                # Top-k only path. Rows that top-k leaves intact keep -inf;
                # their top-p runs as standalone top-p below.
                final_pivot = k_pivot

                if TOPP_ENABLED and not topk_masks_nothing:
                    #### TOP-P SAMPLING AFTER TOP-K ####
                    p = tl.load(P + row_id)
                    if p < 1.0:
                        min_logit = k_pivot
                        sum_exp_logits = 0.0
                        num_outliers_2 = tl.zeros((), dtype=tl.uint32)
                        search_range = tl.cast(num_outliers, tl.int32)
                        search_iters = tl.cast(
                            (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                            tl.int32,
                        )

                        # Third pass: Calculate exp logits and sum, gather outliers
                        if num_outliers > k:
                            for i in range(0, search_iters):
                                offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                    0, BLOCK_SIZE_TRUNC
                                )
                                mask_n_2 = offs_n < search_range

                                probs_blk = tl.load(
                                    BUFFER_ROW + offs_n,
                                    mask=mask_n_2,
                                    other=-float("inf"),
                                )

                                outlier_mask = (probs_blk > min_logit) & mask_n_2

                                # Duplicate logit handling for Top-k
                                if num_keep < num_duplicate_logit:
                                    duplicate_mask = (
                                        tl.abs(probs_blk - duplicate_logit) < 1e-9
                                    )
                                    duplicate_count = (
                                        tl.cumsum(duplicate_mask) + num_kept
                                    )
                                    duplicate_keep_mask = (
                                        duplicate_count <= num_keep
                                    ) & duplicate_mask
                                    duplicate_remove_mask = (
                                        duplicate_mask & ~duplicate_keep_mask
                                    )
                                    outlier_mask = outlier_mask & (
                                        ~duplicate_remove_mask
                                    )
                                    num_kept += tl.sum(duplicate_keep_mask)

                                probs_blk = tl.where(
                                    outlier_mask, probs_blk, -float("inf")
                                )
                                probs_blk = probs_blk - max_logit
                                probs_blk = tl.exp(probs_blk)
                                sum_exp_logits += tl.sum(probs_blk)

                            # Fourth pass: Calculate BUFFER and get outliers
                            num_kept_4 = tl.zeros((), dtype=tl.uint32)
                            for i in range(0, search_iters):
                                offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                    0, BLOCK_SIZE_TRUNC
                                )
                                mask_n_2 = offs_n < search_range

                                probs_blk = tl.load(
                                    BUFFER_ROW + offs_n,
                                    mask=mask_n_2,
                                    other=-float("inf"),
                                )

                                outlier_mask = (probs_blk > min_logit) & mask_n_2
                                if num_keep < num_duplicate_logit:
                                    duplicate_mask = (
                                        tl.abs(probs_blk - duplicate_logit) < 1e-9
                                    )
                                    duplicate_count = (
                                        tl.cumsum(duplicate_mask) + num_kept_4
                                    )
                                    duplicate_keep_mask = (
                                        duplicate_count <= num_keep
                                    ) & duplicate_mask
                                    duplicate_remove_mask = (
                                        duplicate_mask & ~duplicate_keep_mask
                                    )
                                    outlier_mask = outlier_mask & (
                                        ~duplicate_remove_mask
                                    )
                                    num_kept_4 += tl.sum(duplicate_keep_mask)

                                probs_blk = tl.where(
                                    outlier_mask, probs_blk, -float("inf")
                                )
                                probs_blk = probs_blk - max_logit
                                probs_blk = tl.exp(probs_blk)
                                probs_blk = probs_blk / sum_exp_logits
                                tl.store(BUFFER_ROW + offs_n, probs_blk, mask=mask_n_2)
                        else:
                            # If top-k outlier gathering failed,
                            # retry gathering using top-k pivot
                            for i in range(0, NUM_TILES):
                                offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                                mask_n = offs_n < VOCAB_SIZE

                                probs_blk = tl.load(
                                    LOGITS_ROW + offs_n,
                                    mask=mask_n,
                                    other=-float("inf"),
                                )

                                outlier_mask = (probs_blk > min_logit) & mask_n

                                # Duplicate logit handling for Top-k
                                duplicate_mask = (
                                    tl.abs(probs_blk - duplicate_logit) < 1e-9
                                )
                                duplicate_count = tl.cumsum(duplicate_mask) + num_kept
                                duplicate_keep_mask = (
                                    duplicate_count <= num_keep
                                ) & duplicate_mask
                                duplicate_remove_mask = (
                                    duplicate_mask & ~duplicate_keep_mask
                                )
                                outlier_mask = outlier_mask & (~duplicate_remove_mask)
                                num_kept += tl.sum(duplicate_keep_mask)

                                probs_blk = tl.where(
                                    outlier_mask, probs_blk, -float("inf")
                                )
                                probs_blk = probs_blk - max_logit
                                probs_blk = tl.exp(probs_blk)
                                sum_exp_logits += tl.sum(probs_blk)

                                cumulative_pos = tl.cast(
                                    tl.cumsum(outlier_mask) - 1 + num_outliers_2,
                                    tl.int32,
                                )
                                num_outliers_2 += tl.sum(outlier_mask)
                                write_pos = tl.where(outlier_mask, cumulative_pos, -1)
                                tl.store(
                                    BUFFER_ROW + write_pos, probs_blk, mask=outlier_mask
                                )

                            search_range = tl.cast(num_outliers_2, tl.int32)
                            search_iters = tl.cast(
                                (num_outliers_2 + BLOCK_SIZE_TRUNC - 1)
                                // BLOCK_SIZE_TRUNC,
                                tl.int32,
                            )

                            # Fourth pass: Calculate BUFFER and get outliers
                            for i in range(0, search_iters):
                                offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                    0, BLOCK_SIZE_TRUNC
                                )
                                mask_n_2 = offs_n < search_range

                                probs_blk = tl.load(
                                    BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                                )
                                probs_blk = probs_blk / sum_exp_logits
                                tl.store(BUFFER_ROW + offs_n, probs_blk, mask=mask_n_2)

                        max_range = tl.exp(max_logit - max_logit) / sum_exp_logits
                        min_range = tl.exp(min_logit - max_logit) / sum_exp_logits

                        p_pivot = 1.0
                        num_iters = 0
                        min_larger_prob = 1.0
                        num_min_larger = tl.zeros((), dtype=tl.uint32)
                        p_pivots_sum = 0.0

                        # Fifth passes: Search for p_pivot
                        found_pivot = 0
                        while found_pivot == 0:
                            p_pivot_0 = (max_range - min_range) * 1.0 / 3.0 + min_range
                            p_pivots_sum_0 = 0.0
                            min_larger_0 = 1.0
                            num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                            p_pivot_1 = (max_range - min_range) * 2.0 / 3.0 + min_range
                            p_pivots_sum_1 = 0.0
                            min_larger_1 = 1.0
                            num_min_larger_1 = tl.zeros((), dtype=tl.uint32)

                            # First pass: Calculate p_pivots_sum and min_larger
                            for i in range(0, search_iters):
                                offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                    0, BLOCK_SIZE_TRUNC
                                )
                                mask_n_2 = offs_n < search_range
                                probs_blk = tl.load(
                                    BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                                )

                                p_pivots_sum_0 += tl.sum(
                                    probs_blk * (probs_blk > p_pivot_0)
                                )
                                masked_larger_0 = tl.where(
                                    probs_blk > p_pivot_0, probs_blk, 1.0
                                )
                                min_larger_0 = tl.minimum(
                                    min_larger_0, tl.min(masked_larger_0)
                                )

                                p_pivots_sum_1 += tl.sum(
                                    probs_blk * (probs_blk > p_pivot_1)
                                )
                                masked_larger_1 = tl.where(
                                    probs_blk > p_pivot_1, probs_blk, 1.0
                                )
                                min_larger_1 = tl.minimum(
                                    min_larger_1, tl.min(masked_larger_1)
                                )

                            # Second pass: Calculate num_min_larger
                            for i in range(0, search_iters):
                                offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                    0, BLOCK_SIZE_TRUNC
                                )
                                mask_n_2 = offs_n < search_range
                                probs_blk = tl.load(
                                    BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                                )

                                num_min_larger_0 += tl.sum(
                                    tl.abs(probs_blk - min_larger_0) < 1e-9
                                )
                                num_min_larger_1 += tl.sum(
                                    tl.abs(probs_blk - min_larger_1) < 1e-9
                                )

                            # Check if any of the pivots satisfy termination condition
                            if p_pivots_sum_1 >= p and (
                                p_pivots_sum_1 - (min_larger_1 * num_min_larger_1) < p
                            ):
                                p_pivot = p_pivot_1
                                min_larger_prob = min_larger_1
                                num_min_larger = num_min_larger_1
                                p_pivots_sum = p_pivots_sum_1
                                found_pivot = 1
                            if p_pivots_sum_0 >= p and (
                                p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                            ):
                                p_pivot = p_pivot_0
                                min_larger_prob = min_larger_0
                                num_min_larger = num_min_larger_0
                                p_pivots_sum = p_pivots_sum_0
                                found_pivot = 1

                            # Update range
                            if p_pivots_sum_1 > p:
                                min_range = p_pivot_1
                            elif p_pivots_sum_0 > p:
                                min_range = p_pivot_0

                            if p_pivots_sum_0 < p:
                                max_range = p_pivot_0
                            elif p_pivots_sum_1 < p:
                                max_range = p_pivot_1

                            num_iters += 1
                            if (max_range - min_range) < 1e-9 or num_iters >= 18:
                                p_pivot = (max_range + min_range) / 2.0
                                if num_iters >= 18 and (max_range - min_range) >= 1e-9:
                                    needs_reference = tl.full((), True, tl.int1)
                                found_pivot = 1

                        duplicate_logit = (
                            tl.log(min_larger_prob * sum_exp_logits) + max_logit
                        )
                        num_duplicate_logit = num_min_larger
                        num_keep = num_duplicate_logit - tl.cast(
                            (p_pivots_sum - p) / min_larger_prob, tl.uint32
                        )
                        num_kept = tl.zeros((), dtype=tl.uint32)

                        # Top-k + Top-p path: never relax below k_pivot if
                        # p_pivot * sum_exp_logits underflows to 0 in FP32.
                        topp_pivot = tl.log(p_pivot * sum_exp_logits) + max_logit
                        final_pivot = tl.maximum(k_pivot, topp_pivot)

        if TOPP_ENABLED and final_pivot == -float("inf"):
            #### STANDALONE TOP-P SAMPLING ####
            p = tl.load(P + row_id)
            if p < 1.0:
                # Zeroth pass: Compute avg and std from a sample block
                offs = tl.arange(0, BLOCK_SIZE)
                mask_n = offs < VOCAB_SIZE
                logits_blk0 = tl.load(
                    LOGITS_ROW + offs, mask=mask_n, other=-float("inf")
                )
                # Exclude -inf values (e.g. from grammar bitmasks) from
                # statistics to avoid NaN in pivot computation.
                finite_mask = (logits_blk0 > -float("inf")) & mask_n
                num_finite = tl.sum(finite_mask)
                finite_logits = tl.where(finite_mask, logits_blk0, 0.0)
                avg_logit = tl.where(
                    num_finite > 0, tl.sum(finite_logits) / num_finite, 0.0
                )
                sq_avg_logit = tl.where(
                    num_finite > 0,
                    tl.sum(finite_logits * finite_logits) / num_finite,
                    0.0,
                )
                std_logit = tl.sqrt(
                    tl.maximum(sq_avg_logit - avg_logit * avg_logit, 0.0)
                )
                sum_exp_logits = 0.0

                # First pass: compute exact row max_logit and online
                # sum_exp_logits relative to true max_logit (prevents exp()
                # overflow to +inf or subnormal underflow when tile 0 is masked
                # out or temperature is low).
                for i in range(0, NUM_TILES):
                    offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask_n = offs_n < VOCAB_SIZE
                    logits_blk = tl.load(
                        LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                    )
                    blk_max = tl.max(logits_blk)
                    new_max = tl.maximum(max_logit, blk_max)
                    has_new = new_max > -float("inf")
                    rescale = tl.where(
                        (max_logit > -float("inf")) & has_new,
                        tl.exp(max_logit - new_max),
                        0.0,
                    )
                    safe_max = tl.where(has_new, new_max, 0.0)
                    probs_blk = tl.where(
                        mask_n & has_new, tl.exp(logits_blk - safe_max), 0.0
                    )
                    sum_exp_logits = sum_exp_logits * rescale + tl.sum(probs_blk)
                    max_logit = new_max
                max_sample = max_logit

                idx = tl.cast(p * 200, tl.int32)
                idx = tl.maximum(0, tl.minimum(idx, 199))
                sigma = tl.load(NORMAL_CDF_TO_SIGMA_TABLE + idx)
                sigma = sigma + tl.abs(sigma) * -0.25
                outlier_pivot = avg_logit + std_logit * sigma

                outlier_prob = tl.exp(outlier_pivot - max_sample) / sum_exp_logits
                sum_outlier_probs = 0.0
                num_outliers = tl.zeros((), dtype=tl.uint32)

                # Second pass: Calculate softmax and gather outliers
                for i in range(0, NUM_TILES):
                    offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask_n = offs_n < VOCAB_SIZE

                    probs_blk = tl.load(
                        LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                    )
                    probs_blk = tl.exp(probs_blk - max_sample)
                    probs_blk = probs_blk / sum_exp_logits

                    outlier_mask = (probs_blk > outlier_prob) & mask_n
                    sum_outlier_probs += tl.sum(outlier_mask * probs_blk)
                    cumulative_pos = tl.cast(
                        tl.cumsum(outlier_mask) - 1 + num_outliers, tl.int32
                    )
                    num_outliers += tl.sum(outlier_mask)
                    write_pos = tl.where(outlier_mask, cumulative_pos, -1)
                    tl.store(BUFFER_ROW + write_pos, probs_blk, mask=outlier_mask)

                max_range = tl.exp(max_logit - max_sample) / sum_exp_logits
                # Search down to probability 0, not to the smallest finite
                # logit's probability: a nucleus that keeps that logit needs a
                # pivot below it, which pivots above it can never satisfy.
                min_range = 0.0

                p_pivot = 1.0
                num_iters = 0
                min_larger_prob = 1.0
                num_min_larger = tl.zeros((), dtype=tl.uint32)
                p_pivots_sum = 0.0

                # Third pass: Search for p_pivot
                if sum_outlier_probs > p:
                    min_range = outlier_prob
                    search_range = tl.cast(num_outliers, tl.int32)
                    search_iters = tl.cast(
                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,
                        tl.int32,
                    )

                    found_pivot = 0
                    while found_pivot == 0:
                        p_pivot_0 = (max_range - min_range) * 1.0 / 3.0 + min_range
                        p_pivots_sum_0 = 0.0
                        min_larger_0 = 1.0
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                        p_pivot_1 = (max_range - min_range) * 2.0 / 3.0 + min_range
                        p_pivots_sum_1 = 0.0
                        min_larger_1 = 1.0
                        num_min_larger_1 = tl.zeros((), dtype=tl.uint32)

                        # First pass: Calculate p_pivots_sum and min_larger
                        for i in range(0, search_iters):
                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                            )

                            p_pivots_sum_0 += tl.sum(
                                probs_blk * (probs_blk > p_pivot_0)
                            )
                            masked_larger_0 = tl.where(
                                probs_blk > p_pivot_0, probs_blk, 1.0
                            )
                            min_larger_0 = tl.minimum(
                                min_larger_0, tl.min(masked_larger_0)
                            )

                            p_pivots_sum_1 += tl.sum(
                                probs_blk * (probs_blk > p_pivot_1)
                            )
                            masked_larger_1 = tl.where(
                                probs_blk > p_pivot_1, probs_blk, 1.0
                            )
                            min_larger_1 = tl.minimum(
                                min_larger_1, tl.min(masked_larger_1)
                            )

                        # Second pass: Calculate num_min_larger
                        for i in range(0, search_iters):
                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(
                                0, BLOCK_SIZE_TRUNC
                            )
                            mask_n_2 = offs_n < search_range
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n_2, other=0.0
                            )

                            num_min_larger_0 += tl.sum(
                                tl.abs(probs_blk - min_larger_0) < 1e-9
                            )
                            num_min_larger_1 += tl.sum(
                                tl.abs(probs_blk - min_larger_1) < 1e-9
                            )

                        # Check if any of the pivots satisfy termination condition
                        if (
                            p_pivots_sum_1 >= p
                            and p_pivots_sum_1 - (min_larger_1 * num_min_larger_1) < p
                        ):
                            p_pivot = p_pivot_1
                            min_larger_prob = min_larger_1
                            num_min_larger = num_min_larger_1
                            p_pivots_sum = p_pivots_sum_1
                            found_pivot = 1
                        if (
                            p_pivots_sum_0 >= p
                            and p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                        ):
                            p_pivot = p_pivot_0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1

                        # Update range
                        if p_pivots_sum_1 > p:
                            min_range = p_pivot_1
                        elif p_pivots_sum_0 > p:
                            min_range = p_pivot_0

                        if p_pivots_sum_0 < p:
                            max_range = p_pivot_0
                        elif p_pivots_sum_1 < p:
                            max_range = p_pivot_1

                        num_iters += 1
                        if (max_range - min_range) < 1e-9 or num_iters >= 18:
                            p_pivot = (max_range + min_range) / 2.0
                            if num_iters >= 18 and (max_range - min_range) >= 1e-9:
                                needs_reference = tl.full((), True, tl.int1)
                            found_pivot = 1
                else:
                    # Re-populate the buffer with full softmax probabilities
                    for i in range(0, NUM_TILES):
                        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                        mask_n = offs_n < VOCAB_SIZE

                        probs_blk = tl.load(
                            LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                        )
                        probs_blk = tl.exp(probs_blk - max_sample)
                        probs_blk = probs_blk / sum_exp_logits
                        tl.store(BUFFER_ROW + offs_n, probs_blk, mask=mask_n)

                    found_pivot = 0
                    while found_pivot == 0:
                        p_pivot_0 = (max_range - min_range) * 1.0 / 3.0 + min_range
                        p_pivots_sum_0 = 0.0
                        min_larger_0 = 1.0
                        num_min_larger_0 = tl.zeros((), dtype=tl.uint32)

                        p_pivot_1 = (max_range - min_range) * 2.0 / 3.0 + min_range
                        p_pivots_sum_1 = 0.0
                        min_larger_1 = 1.0
                        num_min_larger_1 = tl.zeros((), dtype=tl.uint32)

                        # First pass: Calculate p_pivots_sum and min_larger
                        for i in range(0, NUM_TILES):
                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                            mask_n = offs_n < VOCAB_SIZE
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n, other=0.0
                            )

                            p_pivots_sum_0 += tl.sum(
                                probs_blk * (probs_blk > p_pivot_0)
                            )
                            masked_larger_0 = tl.where(
                                probs_blk > p_pivot_0, probs_blk, 1.0
                            )
                            min_larger_0 = tl.minimum(
                                min_larger_0, tl.min(masked_larger_0)
                            )

                            p_pivots_sum_1 += tl.sum(
                                probs_blk * (probs_blk > p_pivot_1)
                            )
                            masked_larger_1 = tl.where(
                                probs_blk > p_pivot_1, probs_blk, 1.0
                            )
                            min_larger_1 = tl.minimum(
                                min_larger_1, tl.min(masked_larger_1)
                            )

                        # Second pass: Calculate num_min_larger
                        for i in range(0, NUM_TILES):
                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                            mask_n = offs_n < VOCAB_SIZE
                            probs_blk = tl.load(
                                BUFFER_ROW + offs_n, mask=mask_n, other=0.0
                            )

                            num_min_larger_0 += tl.sum(
                                tl.abs(probs_blk - min_larger_0) < 1e-9
                            )
                            num_min_larger_1 += tl.sum(
                                tl.abs(probs_blk - min_larger_1) < 1e-9
                            )

                        # Check if any of the pivots satisfy termination condition
                        if (
                            p_pivots_sum_1 >= p
                            and p_pivots_sum_1 - (min_larger_1 * num_min_larger_1) < p
                        ):
                            p_pivot = p_pivot_1
                            min_larger_prob = min_larger_1
                            num_min_larger = num_min_larger_1
                            p_pivots_sum = p_pivots_sum_1
                            found_pivot = 1
                        if (
                            p_pivots_sum_0 >= p
                            and p_pivots_sum_0 - (min_larger_0 * num_min_larger_0) < p
                        ):
                            p_pivot = p_pivot_0
                            min_larger_prob = min_larger_0
                            num_min_larger = num_min_larger_0
                            p_pivots_sum = p_pivots_sum_0
                            found_pivot = 1

                        # Update range
                        if p_pivots_sum_1 > p:
                            min_range = p_pivot_1
                        elif p_pivots_sum_0 > p:
                            min_range = p_pivot_0

                        if p_pivots_sum_0 < p:
                            max_range = p_pivot_0
                        elif p_pivots_sum_1 < p:
                            max_range = p_pivot_1

                        num_iters += 1
                        if (max_range - min_range) < 1e-9 or num_iters >= 18:
                            p_pivot = (max_range + min_range) / 2.0
                            if num_iters >= 18 and (max_range - min_range) >= 1e-9:
                                needs_reference = tl.full((), True, tl.int1)
                            found_pivot = 1

                duplicate_logit = tl.log(min_larger_prob * sum_exp_logits) + max_sample
                num_duplicate_logit = num_min_larger
                num_keep = num_duplicate_logit - tl.cast(
                    (p_pivots_sum - p) / min_larger_prob, tl.uint32
                )
                num_kept = tl.zeros((), dtype=tl.uint32)

                # Top-p only path
                final_pivot = tl.log(p_pivot * sum_exp_logits) + max_sample

        # Pivot-space duplicate selection does not preserve the reference's
        # token tie order, and log/exp reconstruction can miss the cutoff.
        # Mark only these ambiguous rows for exact reference masking.
        needs_reference = needs_reference | (num_keep < num_duplicate_logit)
        needs_reference = needs_reference | ~(final_pivot < max_logit)
        if REFERENCE_ROWS is not None:
            tl.store(REFERENCE_ROWS + row_id, needs_reference)

        # Sixth pass: Apply mask and store final output.
        # If the pivot >= max logit (or is NaN), no token would survive strict
        # `>`. When REFERENCE_ROWS is present, the caller reruns exact masking;
        # when REFERENCE_ROWS is disabled (e.g. VLLM_V41_TOPP_NO_FENCE=1), keep
        # only the argmax tie set (logits_blk >= max_logit) rather than
        # unmasking the entire vocabulary.
        if not (final_pivot < max_logit):
            if REFERENCE_ROWS is None and max_logit > -float("inf"):
                for i in range(0, NUM_TILES):
                    offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask_n = offs_n < VOCAB_SIZE
                    logits_blk = tl.load(
                        LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                    )
                    keep_mask = (logits_blk >= max_logit) & mask_n
                    logits_blk = tl.where(keep_mask, logits_blk, MASK_VALUE)
                    tl.store(LOGITS_ROW + offs_n, logits_blk, mask=mask_n)
            final_pivot = -float("inf")
        elif final_pivot != -float("inf") and not (
            REFERENCE_ROWS is not None and needs_reference
        ):
            for i in range(0, NUM_TILES):
                offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                mask_n = offs_n < VOCAB_SIZE
                logits_blk = tl.load(
                    LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")
                )
                keep_mask = (logits_blk > final_pivot) & mask_n

                # Duplicate logit handling
                if num_keep < num_duplicate_logit:
                    duplicate_mask = (
                        tl.abs(logits_blk - duplicate_logit) < 1e-9
                    ) & mask_n
                    duplicate_count = tl.cumsum(duplicate_mask) + num_kept
                    duplicate_keep_mask = (duplicate_count <= num_keep) & duplicate_mask
                    duplicate_remove_mask = duplicate_mask & ~duplicate_keep_mask
                    num_kept += tl.sum(duplicate_keep_mask)
                    keep_mask = keep_mask & (~duplicate_remove_mask)

                logits_blk = tl.where(keep_mask, logits_blk, MASK_VALUE)
                tl.store(LOGITS_ROW + offs_n, logits_blk, mask=mask_n)


@triton.jit
def _sort_topk_with_vocab_ties_kernel(
    values,
    indices,
    out_values,
    out_indices,
    value_stride,
    index_stride,
    width: tl.constexpr,
    out_width: tl.constexpr,
    block: tl.constexpr,
    descending: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < width
    value = tl.load(values + row * value_stride + col, valid, other=0)
    token = tl.load(indices + row * index_stride + col, valid, other=0).to(tl.uint32)
    bits = value.to(tl.uint32, bitcast=True)
    # Match the reference radix sort: signed zeros compare equal; NaN
    # encodings retain their radix ordering. Gather the original value so
    # even its signed-zero/NaN bits survive the reordering.
    bits = tl.where(value == 0, 0, bits)
    numeric = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    key = (numeric.to(tl.uint64) << 32) | (token.to(tl.uint64) << 8) | col.to(tl.uint64)
    pad: tl.constexpr = 0 if descending else 0xFFFFFFFFFFFFFFFF
    key = tl.where(valid, key, pad)
    ordered = tl.sort(key, descending=descending)
    source_col = tl.minimum((ordered & 255).to(tl.int32), block - 1)
    ordered_value = tl.gather(value, source_col, axis=0)
    out_valid = col < out_width
    tl.store(out_values + row * out_width + col, ordered_value, out_valid)
    tl.store(
        out_indices + row * out_width + col,
        ((ordered >> 8) & 0xFFFFFF).to(tl.int64),
        out_valid,
    )


def sort_topk_with_vocab_ties(
    values: torch.Tensor,
    indices: torch.Tensor,
    *,
    vocab_size: int,
    descending: bool = False,
    top_k: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order a shortlist by score, then vocabulary ID, retaining value bits."""
    out_width = values.shape[1] if top_k is None else min(int(top_k), values.shape[1])
    if out_width <= 0:
        raise ValueError("top_k must be positive")
    if (
        not values.is_cuda
        or values.dtype != torch.float32
        or not 0 < values.shape[1] <= 256
        or vocab_size >= 1 << 24
        or values.stride(-1) != 1
        or indices.stride(-1) != 1
    ):
        indices, permutation = indices.sort(dim=-1, descending=descending)
        values = values.gather(1, permutation)
        values, permutation = values.sort(dim=-1, descending=descending, stable=True)
        indices = indices.gather(1, permutation)
        if out_width < values.shape[1]:
            return (
                values[:, :out_width].contiguous(),
                indices[:, :out_width].contiguous(),
            )
        return values, indices
    block = triton.next_power_of_2(values.shape[1])
    out_values = values.new_empty((values.shape[0], out_width))
    out_indices = indices.new_empty((indices.shape[0], out_width))
    _sort_topk_with_vocab_ties_kernel[(values.shape[0],)](
        values,
        indices,
        out_values,
        out_indices,
        values.stride(0),
        indices.stride(0),
        values.shape[1],
        out_width,
        block,
        descending,
        num_warps=2 if block == 256 else 1,
    )
    return out_values, out_indices


@triton.jit
def _clear_compact_rows_kernel(
    logits,
    reference_rows,
    row_stride,
    vocab_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if not tl.load(reference_rows + row):
        offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            logits + row * row_stride + offsets,
            -float("inf"),
            mask=offsets < vocab_size,
        )


@triton.jit
def _scatter_compact_rows_kernel(
    logits,
    reference_rows,
    values,
    indices,
    row_stride,
    values_stride,
    indices_stride,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    if not tl.load(reference_rows + row):
        offsets = tl.arange(0, CAPACITY)
        value = tl.load(values + row * values_stride + offsets)
        index = tl.load(indices + row * indices_stride + offsets)
        tl.store(logits + row * row_stride + index, value)


@triton.jit
def _float_to_ordered_u32(val):
    bits = tl.cast(val, tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
    return tl.where(val != val, 0x00000000, ordered)


@triton.jit
def _ordered_u32_to_float(key):
    bits = tl.where((key & 0x80000000) != 0, key ^ 0x80000000, ~key)
    return tl.cast(bits, tl.float32, bitcast=True)


@triton.jit
def _resolve_reference_rows_kernel(
    out_ptr,
    src_ptr,
    reference_rows_ptr,
    k_ptr,
    p_ptr,
    out_stride,
    src_stride,
    vocab_size,
    MASK_VALUE: tl.constexpr,
    TOPK_ENABLED: tl.constexpr,
    TOPP_ENABLED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if not tl.load(reference_rows_ptr + row):
        return
    src_row = src_ptr + row * src_stride
    out_row = out_ptr + row * out_stride

    has_k = False
    cutoff_val = -float("inf")
    if TOPK_ENABLED:
        k_val = tl.load(k_ptr + row).to(tl.int32)
        if k_val > 0 and k_val < vocab_size:
            has_k = True
            cand = tl.full((), 0, dtype=tl.uint32)
            for step in range(32):
                bit = 31 - step
                probe_key = cand | (tl.full((), 1, dtype=tl.uint32) << bit)
                count_ge = tl.full((), 0, dtype=tl.int32)
                for start in range(0, vocab_size, BLOCK):
                    cols = start + tl.arange(0, BLOCK)
                    m = cols < vocab_size
                    v = tl.load(src_row + cols, mask=m, other=-float("inf"))
                    vk = _float_to_ordered_u32(v)
                    count_ge += tl.sum(((vk >= probe_key) & m).to(tl.int32), axis=0)
                cand = tl.where(count_ge >= k_val, probe_key, cand)
            cutoff_val = _ordered_u32_to_float(cand)

    has_p = False
    p_val = 1.0
    if TOPP_ENABLED:
        p_val = tl.load(p_ptr + row).to(tl.float32)
        if p_val < 1.0:
            has_p = True

    if not has_p:
        for start in range(0, vocab_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            m = cols < vocab_size
            v = tl.load(src_row + cols, mask=m, other=0.0)
            drop = has_k & (v < cutoff_val)
            out_v = tl.where(drop | (v == -float("inf")), MASK_VALUE, v)
            tl.store(out_row + cols, out_v, mask=m)
        return

    max_pair = tl.full((), 0, dtype=tl.uint64)
    bad_count = tl.full((), 0, dtype=tl.int32)
    kept_finite = tl.full((), 0, dtype=tl.int32)
    for start in range(0, vocab_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        m = cols < vocab_size
        v = tl.load(src_row + cols, mask=m, other=-float("inf"))
        kept = m & (~(v < cutoff_val) if has_k else m)
        is_bad = kept & ((v != v) | (v == float("inf")))
        bad_count += tl.sum(is_bad.to(tl.int32), axis=0)
        finite_kept = kept & (v > -float("inf")) & ~is_bad
        kept_finite += tl.sum(finite_kept.to(tl.int32), axis=0)
        vk = _float_to_ordered_u32(v)
        pair = (vk.to(tl.uint64) << 32) | cols.to(tl.uint64)
        tile_max = tl.max(
            tl.where(kept, pair, tl.zeros([BLOCK], dtype=tl.uint64)), axis=0
        )
        max_pair = tl.maximum(max_pair, tile_max)

    if bad_count > 0 or kept_finite == 0:
        for start in range(0, vocab_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            m = cols < vocab_size
            v = tl.load(src_row + cols, mask=m, other=0.0)
            drop = has_k & (v < cutoff_val)
            out_v = tl.where(drop | (v == -float("inf")), MASK_VALUE, v)
            tl.store(out_row + cols, out_v, mask=m)
        return

    max_vk = (max_pair >> 32).to(tl.uint32)
    last_max_idx = (max_pair & 0xFFFFFFFF).to(tl.int32)
    max_val = _ordered_u32_to_float(max_vk)

    denom = tl.full((), 0.0, dtype=tl.float32)
    for start in range(0, vocab_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        m = cols < vocab_size
        v = tl.load(src_row + cols, mask=m, other=-float("inf"))
        kept = m & (~(v < cutoff_val) if has_k else m) & (v > -float("inf"))
        denom += tl.sum(tl.where(kept, tl.exp(v - max_val), 0.0), axis=0)

    inv_denom = 1.0 / denom
    bound = 1.0 - p_val
    split_key = tl.full((), 0, dtype=tl.uint32)
    sum_lt_split = tl.full((), 0.0, dtype=tl.float32)
    for step in range(32):
        bit = 31 - step
        probe_key = split_key | (tl.full((), 1, dtype=tl.uint32) << bit)
        prob_lt = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, vocab_size, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            m = cols < vocab_size
            v = tl.load(src_row + cols, mask=m, other=-float("inf"))
            kept = m & (~(v < cutoff_val) if has_k else m) & (v > -float("inf"))
            vk = _float_to_ordered_u32(v)
            prob_lt += tl.sum(
                tl.where(kept & (vk < probe_key), tl.exp(v - max_val) * inv_denom, 0.0),
                axis=0,
            )
        take = (probe_key <= max_vk) & (prob_lt <= bound)
        split_key = tl.where(take, probe_key, split_key)
        sum_lt_split = tl.where(take, prob_lt, sum_lt_split)

    split_val = _ordered_u32_to_float(split_key)
    tie_prob = tl.where(
        split_val > -float("inf"), tl.exp(split_val - max_val) * inv_denom, 0.0
    )
    running_tie_count = tl.full((), 0, dtype=tl.int32)
    for start in range(0, vocab_size, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        m = cols < vocab_size
        v = tl.load(src_row + cols, mask=m, other=-float("inf"))
        kept = m & (~(v < cutoff_val) if has_k else m) & (v > -float("inf"))
        vk = _float_to_ordered_u32(v)
        is_tie = kept & (vk == split_key)
        tie_ranks = running_tie_count + tl.cumsum(is_tie.to(tl.int32), axis=0)
        running_tie_count += tl.sum(is_tie.to(tl.int32), axis=0)
        tie_cum = sum_lt_split + tie_ranks.to(tl.float32) * tie_prob
        drop_p = (vk < split_key) | (is_tie & (tie_cum <= bound))
        drop = (~kept | drop_p) & (cols != last_max_idx)
        out_v = tl.where(drop | (v == -float("inf")), MASK_VALUE, v)
        tl.store(out_row + cols, out_v, mask=m)


def _resolve_reference_rows_gpu(
    out: torch.Tensor,
    src: torch.Tensor,
    reference_rows: torch.Tensor,
    k_ptr: torch.Tensor,
    p_ptr: torch.Tensor,
    mask_value: float,
    *,
    topk_enabled: bool,
    topp_enabled: bool,
) -> None:
    if (
        out.is_cuda
        and out.dtype == torch.float32
        and src.dtype == torch.float32
        and out.stride(1) == 1
        and src.stride(1) == 1
        and reference_rows.dtype == torch.bool
        and reference_rows.is_contiguous()
        and k_ptr.dtype == torch.int32
        and k_ptr.is_contiguous()
        and p_ptr.dtype == torch.float32
        and p_ptr.is_contiguous()
    ):
        try:
            import vllm._sm70_router_C  # noqa: F401

            op = getattr(
                getattr(torch.ops, "vllm_sm70_router", None),
                "resolve_reference_rows_out",
                None,
            )
        except Exception:
            op = None
        if op is not None:
            op(
                out,
                src,
                reference_rows,
                k_ptr,
                p_ptr,
                float(mask_value),
                bool(topk_enabled),
                bool(topp_enabled),
            )
            return
    _resolve_reference_rows_kernel[(out.shape[0],)](
        out,
        src,
        reference_rows,
        k_ptr,
        p_ptr,
        out.stride(0),
        src.stride(0),
        out.shape[1],
        MASK_VALUE=mask_value,
        TOPK_ENABLED=topk_enabled,
        TOPP_ENABLED=topp_enabled,
        BLOCK=4096,
        num_warps=8,
    )


def _apply_top_k_top_p_compact(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor,
    mask_value: float,
    *,
    no_host_sync: bool = False,
) -> torch.Tensor:
    """Filter a bounded shortlist; retain reference handling at boundaries.

    A top-k cutoff keeps *all* equal logits, so a fixed-size shortlist is not
    sufficient if the lowest selected value reaches the cutoff. CUDA's large
    vocabulary reference uses stable radix sorting: equal values retain their
    vocabulary order. Restore that order before sorting the shortlist so that
    top-p also splits ties at the same token. Numerically close cumulative
    probabilities still use the full reference reduction.

    Rows are classified on the device, so admitting a batch needs no
    device-to-host sync: rows with nothing to filter (top-k disabled and
    top_p >= 1, e.g. greedy rows in a mixed batch) are left unchanged,
    top-k-only rows skip the top-p boundary check, and rows whose k does not
    fit the shortlist take the dense reference route with the other
    ambiguous rows.
    """
    capacity = 128
    vocab_size = logits.shape[1]
    no_top_p = p >= 1.0
    passthrough = ((k <= 0) | (k >= vocab_size)) & no_top_p
    admitted = (k > 0) & (k < capacity)
    shortlist_k = torch.where(admitted, k, torch.ones_like(k))

    values, indices = logits.topk(capacity, dim=-1, sorted=False)
    values, indices = sort_topk_with_vocab_ties(values, indices, vocab_size=vocab_size)
    cutoff = values.gather(1, (capacity - shortlist_k.long()).unsqueeze(1))
    reference_rows = (values[:, 0] >= cutoff[:, 0]) | ~torch.isfinite(values[:, -1])
    reference_rows |= torch.isnan(values[:, 0])
    values.masked_fill_(values < cutoff, -float("inf"))
    probabilities = values.softmax(dim=-1)
    cumulative = probabilities.cumsum(dim=-1)
    boundary = 1 - p.unsqueeze(1)
    # Conservative margin for the different FP32 softmax/cumsum reduction.
    # There are fewer than capacity nonzero probabilities in admitted rows.
    margin = 8 * capacity * torch.finfo(torch.float32).eps
    # With top_p >= 1 nothing is removed, so the boundary check would only
    # send top-k-only rows to the dense route (cumulative and boundary are 0).
    reference_rows |= ~no_top_p & ((cumulative - boundary).abs() <= margin).any(dim=-1)
    reference_rows |= ~admitted
    reference_rows &= ~passthrough
    keep_rows = reference_rows | passthrough
    remove = (cumulative <= boundary) & ~no_top_p.unsqueeze(1)
    remove[:, -1] = False
    values.masked_fill_(remove, -float("inf"))
    # Direct callers permit in-place filtering. Keep the original logits in
    # ambiguous rows until their dense reference is computed, and rewrite the
    # other rows from the shortlist without another full-vocabulary tensor.
    result = logits
    _clear_compact_rows_kernel[(logits.shape[0], triton.cdiv(logits.shape[1], 4096))](
        result,
        keep_rows,
        result.stride(0),
        result.shape[1],
        BLOCK=4096,
    )
    _scatter_compact_rows_kernel[(logits.shape[0],)](
        result,
        keep_rows,
        values,
        indices,
        result.stride(0),
        values.stride(0),
        indices.stride(0),
        CAPACITY=capacity,
        num_warps=4,
    )

    if no_host_sync:
        _resolve_reference_rows_gpu(
            result,
            result,
            reference_rows,
            k,
            p,
            mask_value,
            topk_enabled=True,
            topp_enabled=True,
        )
        if mask_value != float("-inf"):
            result.masked_fill_(torch.isneginf(result), mask_value)
        return result

    if reference_rows.any():
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

        rows = reference_rows.nonzero(as_tuple=True)[0]
        # Sorting the full vocabulary for every ambiguous row at once needs
        # batch-sized value/index/softmax buffers. Bound this rare fallback's
        # workspace to two rows, without changing ties or nucleus boundaries.
        # PyTorch uses a different cumulative scan for a singleton batch;
        # preserve the multi-row reduction even in an odd final chunk.
        # This eager path already synchronizes; captured callers use the
        # separate graph-compatible reference path below.
        for start in range(0, rows.numel(), 2):
            chunk = rows[start : start + 2]
            valid = chunk.numel()
            if valid == 1 and rows.numel() > 1:
                chunk = torch.cat((chunk, rows[:1]))
            reference = apply_top_k_top_p_pytorch(
                logits.index_select(0, chunk),
                k.index_select(0, chunk),
                p.index_select(0, chunk),
                rowwise_sort=True,
            )
            result.index_copy_(0, chunk[:valid], reference[:valid])
            del reference
    if mask_value != float("-inf"):
        result.masked_fill_(torch.isneginf(result), mask_value)
    return result


# VLLM_V41_TOPP_NO_FENCE=1 (default off): rows the pivot kernel flags as
# ambiguous keep the pivot mask instead of an exact reference recomputation, so
# the step needs no device-to-host sync. `reference_rows.any()` held the host
# until the step's forward had finished; on the last PP stage that serializes
# the micro-batches (4 x 1K T=0.6: py-spy 27% of stage-3 time there, 38 vs 26
# ms/round). Flagged rows are rare (tied logits at the cutoff, cutoffs within
# rounding of a logit): their nucleus may differ by tied or boundary tokens.
# Every row keeps its largest logit, which both filters always keep.
_NO_FENCE = envs.VLLM_V41_TOPP_NO_FENCE == "1"


def _keep_row_maxima(result: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    top = original.argmax(dim=-1, keepdim=True)
    return result.scatter_(1, top, original.gather(1, top))


def _compact_path_admitted(
    logits: torch.Tensor, topk_enabled: bool, topp_enabled: bool
) -> bool:
    """Whether a batch takes the shortlist route instead of the pivot kernel."""
    return (
        not _NO_FENCE
        and topk_enabled
        and topp_enabled
        and logits.shape[0] >= 2
        and logits.shape[1] >= 32768
        and logits.is_cuda
        and current_platform.is_cuda()
        and current_platform.is_device_capability((7, 0))
    )


def apply_top_k_top_p_triton(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
    *,
    runtime=None,
) -> torch.Tensor:
    """
    Apply combined top-k and top-p masking using Triton.

    Top-k is applied first (by logit value), then top-p is applied
    to the remaining k values (by probability).

    Args:
        logits: [batch_size, vocab_size] float32 tensor. The returned tensor
            may alias this input or be a new contiguous tensor for unsupported
            layouts.
        k: [batch_size] int32 tensor of top-k values per row, or None to disable top-k
        p: [batch_size] float32 tensor of top-p values per row (0 to 1),
            or None to disable top-p
        mask_value: Value for masked positions (default: -inf)

    Returns:
        The masked logits tensor. It may or may not be modified in-place.
    """
    assert logits.ndim == 2
    assert logits.dtype == torch.float32
    batch_size, vocab_size = logits.shape
    topk_enabled = k is not None
    topp_enabled = p is not None

    if batch_size == 0 or not (topk_enabled or topp_enabled):
        return logits

    # The pivot kernel can miss split ties in a single grammar-masked row.
    # Keep direct callers on the same reference route as the public sampler.
    if batch_size == 1:
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

        reference_logits = apply_top_k_top_p_pytorch(logits, k, p)
        if mask_value != float("-inf"):
            reference_logits.masked_fill_(torch.isneginf(reference_logits), mask_value)
        return reference_logits

    capturing = bool(logits.is_cuda and torch.cuda.is_current_stream_capturing())

    # The Triton kernel supports arbitrary row strides, but it still assumes
    # the vocab dimension is laid out contiguously within each row.
    if logits.stride(1) != 1:
        logits = logits.contiguous()

    if k is not None:
        assert k.ndim == 1 and k.shape[0] == batch_size
        k_ptr = k.to(torch.int32)
    else:
        k_ptr = logits  # Dummy pointer (won't be read)

    if p is not None:
        assert p.ndim == 1 and p.shape[0] == batch_size
        p_ptr = p.to(torch.float32)
    else:
        p_ptr = logits  # Dummy pointer (won't be read)

    no_host_sync = capturing or bool(
        logits.is_cuda
        and runtime is not None
        and getattr(runtime, "no_host_sync", False)
    )
    if _compact_path_admitted(logits, topk_enabled, topp_enabled):
        return _apply_top_k_top_p_compact(
            logits, k_ptr, p_ptr, mask_value, no_host_sync=no_host_sync
        )

    # Graph callers cannot execute the non-compact Triton fence or allocate
    # runtime.buffers inside stream capture; fall back before buffer setup.
    if capturing:
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

        reference_logits = apply_top_k_top_p_pytorch(logits, k, p)
        if mask_value != float("-inf"):
            reference_logits.masked_fill_(torch.isneginf(reference_logits), mask_value)
        return reference_logits

    num_sm = num_compute_units(logits.device.index)
    # Bound persistent per-program scratch buffer on large vocabularies
    # (e.g. vocab=248K FP32: 16 rows = 15.2 MiB vs 80 rows = 75.8 MiB).
    max_programs = 16 if vocab_size >= 131072 else num_sm
    NUM_PROGRAMS = min(num_sm, batch_size, max_programs)

    runtime = bind_topk_topp_runtime() if runtime is None else runtime
    # Cache per-Triton Program buffer on each device and engine.
    buf_key = (logits.device, logits.dtype, vocab_size)
    buffer = runtime.buffers.get(buf_key)
    if buffer is None or buffer.shape[0] < NUM_PROGRAMS:
        size = min(next_power_of_2(NUM_PROGRAMS), max_programs)
        buffer = logits.new_empty((size, vocab_size))
        runtime.buffers[buf_key] = buffer
    if buffer.shape[0] > NUM_PROGRAMS:
        buffer = buffer[:NUM_PROGRAMS]

    # Cache lookup table entries on each device.
    tables = runtime.tables.get(logits.device)
    if tables is None:
        normal_cdf_to_sigma_table = logits.new_tensor(_NORMAL_CDF_TO_SIGMA_TABLE)
        percentile_to_std_table = logits.new_tensor(_PERCENTILE_TO_STD_TABLE)
        runtime.tables[logits.device] = (
            normal_cdf_to_sigma_table,
            percentile_to_std_table,
        )
    else:
        normal_cdf_to_sigma_table, percentile_to_std_table = tables

    # Smaller tiles compile and run faster on CPU; GPU benefits from larger tiles.
    if logits.device.type == "cpu":
        block_size, block_size_trunc = 256, 128
    else:
        block_size, block_size_trunc = 8192, 4096

    launch_kwargs: dict[str, int] = {}
    if _use_sm70_topk_topp_8_warps(
        logits.device,
        batch_size,
        vocab_size,
        topk_enabled,
        topp_enabled,
        policy=runtime.policy,
    ):
        # Eight warps preserve the tile and masking algorithm while using the
        # otherwise idle lanes in its reduction-heavy passes. B8/B16 no-MTP
        # rows are default-on; the measured MTP verifier rows remain opt-in.
        launch_kwargs["num_warps"] = 8

    # When _NO_FENCE is inactive, rows flagged in reference_rows are left
    # untouched by _topk_topp_kernel so no upfront logits.clone() is needed (#1336).
    original_logits = logits.clone() if (_NO_FENCE and logits.is_cuda) else None
    reference_rows = torch.empty(batch_size, dtype=torch.bool, device=logits.device)
    _topk_topp_kernel[(NUM_PROGRAMS,)](
        logits,
        logits.stride(0),
        buffer,
        percentile_to_std_table,
        normal_cdf_to_sigma_table,
        k_ptr,
        p_ptr,
        BATCH_SIZE=batch_size,
        MASK_VALUE=mask_value,
        VOCAB_SIZE=vocab_size,
        BLOCK_SIZE=block_size,
        BLOCK_SIZE_TRUNC=block_size_trunc,
        TOPK_ENABLED=topk_enabled,
        TOPP_ENABLED=topp_enabled,
        REFERENCE_ROWS=reference_rows,
        **launch_kwargs,
    )

    if _NO_FENCE and logits.is_cuda:
        assert original_logits is not None
        return _keep_row_maxima(logits, original_logits)
    if no_host_sync:
        _resolve_reference_rows_gpu(
            logits,
            logits,
            reference_rows,
            k_ptr,
            p_ptr,
            mask_value,
            topk_enabled=topk_enabled,
            topp_enabled=topp_enabled,
        )
        return logits

    if reference_rows.any():
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

        # Boolean indexing performs a host-synchronizing nonzero for each
        # operand. Reuse one ordered row index for logits, parameters and the
        # final scatter without changing the reference's vocabulary tie order.
        reference_indices = reference_rows.nonzero(as_tuple=True)[0]
        reference_logits = apply_top_k_top_p_pytorch(
            logits.index_select(0, reference_indices),
            k.index_select(0, reference_indices) if k is not None else None,
            p.index_select(0, reference_indices) if p is not None else None,
        )
        if mask_value != float("-inf"):
            reference_logits.masked_fill_(torch.isneginf(reference_logits), mask_value)
        logits.index_copy_(0, reference_indices, reference_logits)
    return logits


def reset_buffer_cache(runtime=None):
    runtime = bind_topk_topp_runtime() if runtime is None else runtime
    runtime.close()
    torch.accelerator.empty_cache()
