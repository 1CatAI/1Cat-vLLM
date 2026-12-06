# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Candidate LM-head dots without an intermediate FP16 logit rounding."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _indexed_fp32_logits(
    X,
    W,
    IDS,
    OUT,
    START: tl.constexpr,
    VOCAB_ROWS: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    candidate = tl.program_id(1)
    token = tl.load(IDS + row * C + candidate) - START
    if token < 0 or token >= VOCAB_ROWS:
        return
    k = tl.arange(0, BLOCK_K)
    x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
    weight = tl.load(W + token * K + k, k < K, 0).to(tl.float32)
    value = tl.sum(x * weight, 0)
    tl.store(OUT + row * C + candidate, value)


if hasattr(torch.ops._C, "sm70_indexed_fp32_logits_out"):

    @torch.library.register_fake("_C::sm70_indexed_fp32_logits_out")
    def _sm70_indexed_fp32_logits_out_fake(
        out: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        candidate_ids: torch.Tensor,
        start: int,
    ) -> None:
        return None


def indexed_fp32_logits(
    x: torch.Tensor,
    weight: torch.Tensor,
    candidate_ids: torch.Tensor,
    out: torch.Tensor,
    start: int = 0,
) -> None:
    """Evaluate contiguous FP16 rows into an owned FP32 candidate buffer.

    The caller gates the supported SM70 local shape and candidate bounds. Each
    program computes one dot, avoiding both expanded cross-row products and
    FP16 storage of the logits used for top-k/top-p.
    """
    k = x.shape[1]
    if (
        hasattr(torch.ops._C, "sm70_indexed_fp32_logits_out")
        and x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and out.dtype == torch.float32
        and candidate_ids.dtype in (torch.int32, torch.int64)
        and x.is_contiguous()
        and weight.is_contiguous()
        and candidate_ids.is_contiguous()
        and out.is_contiguous()
        and k % 8 == 0
        and k <= 8192
        and (
            torch.compiler.is_compiling()
            or ((x.data_ptr() & 15) == 0 and (weight.data_ptr() & 15) == 0)
        )
    ):
        torch.ops._C.sm70_indexed_fp32_logits_out(
            out, x, weight, candidate_ids, int(start)
        )
        return
    _indexed_fp32_logits[(x.shape[0], candidate_ids.shape[1])](
        x,
        weight,
        candidate_ids,
        out,
        start,
        weight.shape[0],
        k,
        candidate_ids.shape[1],
        triton.next_power_of_2(k),
        num_warps=4,
    )
