# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch

from vllm.config.gdn_schedule import resolve_schedule
from vllm.triton_utils import tl, triton

from .op import exp


def _use_sm70_fused_sigmoid_schedule(device: torch.device, schedule=None) -> bool:
    schedule = resolve_schedule(schedule)
    from .fused_recurrent import _is_sm70_device

    return _is_sm70_device(device) and (
        schedule.sigmoid_enabled or schedule.sigmoid_override
    )


def _select_fused_sigmoid_schedule(
    V: int, N: int, HV: int, device: torch.device, schedule=None
) -> tuple[int, int, int]:
    schedule = resolve_schedule(schedule)
    del N, HV, device

    from .fused_recurrent import _round_num_warps

    v_pow2 = triton.next_power_of_2(V)
    if schedule.sigmoid_bv is not None:
        BV = min(
            v_pow2,
            triton.next_power_of_2(schedule.sigmoid_bv),
        )
    else:
        BV = min(v_pow2, 32)
    num_warps = (
        _round_num_warps(schedule.sigmoid_warps)
        if schedule.sigmoid_warps is not None
        else 4
    )
    num_stages = schedule.sigmoid_stages if schedule.sigmoid_stages is not None else 3
    return BV, num_warps, num_stages


def _select_fused_sigmoid_launch(
    V: int,
    N: int,
    HV: int,
    T: int,
    device: torch.device,
    *,
    match_recurrent_schedule: bool,
    schedule=None,
) -> tuple[int, int, int]:
    schedule = resolve_schedule(schedule)
    if not _use_sm70_fused_sigmoid_schedule(device, schedule=schedule):
        return min(triton.next_power_of_2(V), 32), 4, 3
    if not match_recurrent_schedule:
        return _select_fused_sigmoid_schedule(V, N, HV, device, schedule=schedule)

    # The unfused verifier uses this launch geometry. Keeping it for the first
    # fused rollout removes schedule-induced reduction-order changes from the
    # correctness comparison; schedule tuning is a separate performance gate.
    from .fused_recurrent import (
        _select_sm70_bv,
        _select_sm70_num_stages,
        _select_sm70_num_warps,
    )

    BV = _select_sm70_bv(V, N, HV, device, schedule=schedule)
    return (
        BV,
        _select_sm70_num_warps(BV, N, HV, schedule=schedule),
        _select_sm70_num_stages(T, schedule=schedule),
    )


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
        "IS_DDTREE": lambda args: args["ddtree_parent_ids"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    mixed_qkv,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    ddtree_parent_ids,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    Q_OFFSET: tl.constexpr,
    K_OFFSET: tl.constexpr,
    V_OFFSET: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    stride_parent_ids_seq: tl.constexpr,
    stride_parent_ids_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_DDTREE: tl.constexpr,
    IS_KDA: tl.constexpr,
    MIXED_QKV: tl.constexpr,
    PRECOMPUTED_GATING: tl.constexpr,
    QUANTIZE_BETA: tl.constexpr,
    QUANTIZE_STATE_EACH_STEP: tl.constexpr,
    MATCH_RECURRENT_NUMERICS: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        # no tokens to process for this sequence
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    if MIXED_QKV:
        p_q = mixed_qkv + bos * QKV_STRIDE + Q_OFFSET + i_h * K + o_k
        p_k = mixed_qkv + bos * QKV_STRIDE + K_OFFSET + i_h * K + o_k
        p_v = mixed_qkv + bos * QKV_STRIDE + V_OFFSET + i_hv * V + o_v
    else:
        p_q = q + (bos * H + i_h) * K + o_k
        p_k = k + (bos * H + i_h) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * HV + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * HV + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
                if IS_DDTREE:
                    i_t = tl.maximum(i_t, 0)
            else:
                i_t = 0
            # Load state index and check for invalid entries.
            # Mamba/GDN state tables use PAD_SLOT_ID=-1; state slot 0 is a
            # valid live slot in the 0.0.3 MTP path.
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            if state_idx < 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        if IS_DDTREE:
            parent_t = tl.load(
                ddtree_parent_ids
                + i_n * stride_parent_ids_seq
                + i_t * stride_parent_ids_tok
            ).to(tl.int64)
            parent_t = tl.where(parent_t < 0, 0, parent_t)
            reload_t = tl.where(i_t == 0, -1, parent_t)
            reload_state_idx = tl.load(
                ssm_state_indices
                + i_n * stride_indices_seq
                + reload_t * stride_indices_tok,
                mask=reload_t >= 0,
                other=-1,
            ).to(tl.int64)
            p_h_reload = h0 + reload_state_idx * stride_init_state_token
            p_h_reload = p_h_reload + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            reload_h = tl.load(
                p_h_reload,
                mask=mask_h & (reload_state_idx >= 0),
                other=0,
            ).to(tl.float32)
            b_h = tl.where((i_t > 0) & (reload_state_idx >= 0), reload_h, b_h)

        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        if PRECOMPUTED_GATING:
            b_g = (
                tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
                if IS_KDA
                else tl.load(p_a).to(tl.float32)
            )
            b_beta = tl.load(p_b).to(tl.float32)
        else:
            b_b = tl.load(p_b).to(tl.float32)

            # If the model is loaded in fp16, without the .float() here, A
            # might be -inf.
            a_val = (
                tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
                if IS_KDA
                else tl.load(p_a).to(tl.float32)
            )
            dt_val = (
                tl.load(p_dt_bias, mask=mask_k, other=0).to(tl.float32)
                if IS_KDA
                else tl.load(p_dt_bias).to(tl.float32)
            )
            x = a_val + dt_val
            softplus_x = tl.where(
                beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
            )
            b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x

            # compute beta_output = sigmoid(b)
            b_beta = tl.sigmoid(b_b.to(tl.float32))
            if QUANTIZE_BETA:
                # The split GDN verifier materializes beta in b.dtype before
                # the recurrent kernel consumes it. Preserve that boundary.
                b_beta = b_beta.to(p_b.dtype.element_ty).to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            if MATCH_RECURRENT_NUMERICS:
                # Preserve the split recurrent verifier's operation order.
                # Multiplication by rsqrt is mathematically equivalent but can
                # move a probabilistic rejection decision by one FP16 ULP.
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            else:
                b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
                b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        # [BV, BK]
        if not IS_KDA:
            if MATCH_RECURRENT_NUMERICS:
                b_h *= exp(b_g)
            else:
                b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        # [BV]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        # [BV, BK]
        b_h += b_v[:, None] * b_k[None, :]
        # [BV]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # keep the states for multi-query tokens
        if INPLACE_FINAL_STATE:
            # Load state index and check for invalid entries.
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if final_state_idx >= 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
                if QUANTIZE_STATE_EACH_STEP:
                    # Target verification handles several linear tokens in one
                    # invocation. Reloading the just-persisted state reproduces
                    # the low-precision store/load boundary of repeated decode.
                    b_h = tl.load(p_ht, mask=mask_h, other=0).to(tl.float32)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
            if QUANTIZE_STATE_EACH_STEP:
                b_h = tl.load(p_ht, mask=mask_h, other=0).to(tl.float32)

        if MIXED_QKV:
            p_q += QKV_STRIDE
            p_k += QKV_STRIDE
            p_v += QKV_STRIDE
        else:
            p_q += H * K
            p_k += H * K
            p_v += HV * V
        p_o += HV * V
        p_b += HV
        p_a += HV * K if IS_KDA else HV


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    ddtree_parent_ids: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
    schedule=None,
):
    """
    Fused triton implementation of sigmoid gating delta rule update.
    This function uses a single fused kernel that combines both sigmoid gating
    computation and the recurrent delta rule update for better performance.
    """
    schedule = resolve_schedule(schedule)
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    sm70_schedule = _use_sm70_fused_sigmoid_schedule(q.device, schedule=schedule)
    BV, num_warps, num_stages = (
        _select_fused_sigmoid_schedule(V, N, HV, q.device, schedule=schedule)
        if sm70_schedule
        else (min(triton.next_power_of_2(V), 32), 4, 3)
    )
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]}"
            f" when using `cu_seqlens`. Please flatten variable-length"
            f" inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    if ddtree_parent_ids is None:
        stride_parent_ids_seq, stride_parent_ids_tok = 1, 1
    elif ddtree_parent_ids.ndim == 1:
        stride_parent_ids_seq, stride_parent_ids_tok = ddtree_parent_ids.stride(0), 1
    else:
        stride_parent_ids_seq, stride_parent_ids_tok = ddtree_parent_ids.stride()

    grid = (NK, NV, N * HV)
    fused_sigmoid_gating_delta_rule_update_kernel[grid](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        mixed_qkv=q,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        ddtree_parent_ids=ddtree_parent_ids,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        Q_OFFSET=0,
        K_OFFSET=0,
        V_OFFSET=0,
        QKV_STRIDE=0,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        stride_parent_ids_seq=stride_parent_ids_seq,
        stride_parent_ids_tok=stride_parent_ids_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=is_kda,
        MIXED_QKV=False,
        PRECOMPUTED_GATING=False,
        QUANTIZE_BETA=False,
        QUANTIZE_STATE_EACH_STEP=False,
        MATCH_RECURRENT_NUMERICS=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    o = o.squeeze(0)
    return o, final_state


def fused_sigmoid_gating_delta_rule_update_mixed_qkv(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    mixed_qkv: torch.Tensor,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    ddtree_parent_ids: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    out: torch.Tensor | None = None,
    schedule=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused update that reads q/k/v directly from a packed mixed-qkv row."""
    schedule = resolve_schedule(schedule)
    if mixed_qkv.ndim != 2:
        raise ValueError("mixed_qkv must have shape [T, qkv_hidden].")
    if mixed_qkv.stride(1) != 1:
        mixed_qkv = mixed_qkv.contiguous()

    T = mixed_qkv.shape[0]
    B = 1
    H = num_q_heads
    HV = num_v_heads
    K = head_k_dim
    V = head_v_dim
    q_size = H * K
    k_size = H * K
    v_size = HV * V
    qkv_width = q_size + k_size + v_size
    qkv_stride = mixed_qkv.stride(0)
    if mixed_qkv.shape[1] != qkv_width:
        raise ValueError(
            f"mixed_qkv width {mixed_qkv.shape[1]} != expected {qkv_width}."
        )

    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    sm70_schedule = _use_sm70_fused_sigmoid_schedule(
        mixed_qkv.device, schedule=schedule
    )
    BV, num_warps, num_stages = (
        _select_fused_sigmoid_schedule(V, N, HV, mixed_qkv.device, schedule=schedule)
        if sm70_schedule
        else (min(triton.next_power_of_2(V), 32), 4, 3)
    )
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    if scale is None:
        scale = K**-0.5
    else:
        assert scale > 0, "scale must be positive"

    if out is None:
        o = mixed_qkv.new_empty(NK, B, T, HV, V)
    else:
        if (
            out.shape != (B, T, HV, V)
            or not out.is_contiguous()
            or out.dtype != mixed_qkv.dtype
            or out.device != mixed_qkv.device
        ):
            raise ValueError("out must be a contiguous matching [B, T, HV, V] buffer")
        o = out.unsqueeze(0)
    if inplace_final_state:
        final_state = initial_state
    else:
        assert initial_state is not None
        final_state = mixed_qkv.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    assert initial_state is not None
    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    if ddtree_parent_ids is None:
        stride_parent_ids_seq, stride_parent_ids_tok = 1, 1
    elif ddtree_parent_ids.ndim == 1:
        stride_parent_ids_seq, stride_parent_ids_tok = ddtree_parent_ids.stride(0), 1
    else:
        stride_parent_ids_seq, stride_parent_ids_tok = ddtree_parent_ids.stride()

    fused_sigmoid_gating_delta_rule_update_kernel[(NK, NV, N * HV)](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=mixed_qkv,
        k=mixed_qkv,
        v=mixed_qkv,
        mixed_qkv=mixed_qkv,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        ddtree_parent_ids=ddtree_parent_ids,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        Q_OFFSET=0,
        K_OFFSET=q_size,
        V_OFFSET=q_size + k_size,
        QKV_STRIDE=qkv_stride,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        stride_parent_ids_seq=stride_parent_ids_seq,
        stride_parent_ids_tok=stride_parent_ids_tok,
        INPLACE_FINAL_STATE=inplace_final_state,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=False,
        MIXED_QKV=True,
        PRECOMPUTED_GATING=False,
        QUANTIZE_BETA=False,
        QUANTIZE_STATE_EACH_STEP=False,
        MATCH_RECURRENT_NUMERICS=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o.squeeze(0), final_state


def fused_sigmoid_gating_delta_rule_update_mixed_qkv_out(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    mixed_qkv: torch.Tensor,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    out: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    quantize_beta: bool = False,
    quantize_state_each_step: bool = False,
    match_recurrent_schedule: bool = False,
    match_recurrent_numerics: bool = False,
    precomputed_g: torch.Tensor | None = None,
    precomputed_beta: torch.Tensor | None = None,
    sm70_tp2_q8_bv2: bool = False,
    schedule=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixed-QKV update that writes into a caller-provided output buffer.

    ``precomputed_g`` and ``precomputed_beta`` retain the split verifier's
    exact gating materialization while still removing the packed-QKV rearrange.
    Omitting both computes gating inside the recurrent kernel.
    Row-strided QKV views with contiguous features are consumed without a copy.
    """
    schedule = resolve_schedule(schedule)
    if mixed_qkv.ndim != 2:
        raise ValueError("mixed_qkv must have shape [T, qkv_hidden].")
    # Qwen's QKV view shares rows with Z/b/a; convolution preserves that
    # row stride. The native mixed-QKV loader already accepts QKV_STRIDE.
    if mixed_qkv.stride(1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    if cu_seqlens is None:
        raise ValueError("cu_seqlens is required for mixed_qkv_out.")
    if ssm_state_indices is None:
        raise ValueError("ssm_state_indices is required for mixed_qkv_out.")
    if (precomputed_g is None) != (precomputed_beta is None):
        raise ValueError(
            "precomputed_g and precomputed_beta must be provided together."
        )

    T = mixed_qkv.shape[0]
    N = cu_seqlens.numel() - 1
    H = num_q_heads
    HV = num_v_heads
    K = head_k_dim
    V = head_v_dim
    q_size = H * K
    k_size = H * K
    v_size = HV * V
    qkv_width = q_size + k_size + v_size
    if mixed_qkv.shape[1] != qkv_width:
        raise ValueError(
            f"mixed_qkv width {mixed_qkv.shape[1]} != expected {qkv_width}."
        )
    qkv_stride = mixed_qkv.stride(0)
    if out.shape != (T, 1, HV, V):
        raise ValueError(f"out must have shape {(T, 1, HV, V)}, got {out.shape}.")
    if scale is None:
        scale = K**-0.5
    else:
        assert scale > 0, "scale must be positive"

    use_precomputed_gating = precomputed_g is not None
    if use_precomputed_gating:
        assert precomputed_g is not None
        assert precomputed_beta is not None
        if precomputed_g.numel() != T * HV:
            raise ValueError(
                f"precomputed_g must contain {T * HV} values, "
                f"got {precomputed_g.numel()}."
            )
        if precomputed_beta.numel() != T * HV:
            raise ValueError(
                f"precomputed_beta must contain {T * HV} values, "
                f"got {precomputed_beta.numel()}."
            )
        if quantize_beta:
            raise ValueError("precomputed_beta is already materialized in its dtype.")
        kernel_a = precomputed_g.contiguous().view(T, HV)
        kernel_b = precomputed_beta.contiguous().view(T, HV)
    else:
        kernel_a = a.contiguous()
        kernel_b = b.contiguous()

    assert initial_state is not None
    final_state = initial_state
    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    if ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    if (
        K == 128
        and V == 128
        and HV % H == 0
        and not quantize_state_each_step
        and stride_indices_tok == 1
        and initial_state.dtype == torch.float32
        and initial_state.stride(1) == 128 * 128
        and initial_state.stride(2) == 128
        and initial_state.stride(3) == 1
        and initial_state.data_ptr() % 16 == 0
        and mixed_qkv.dtype == torch.float16
        and out.dtype == torch.float16
        and out.is_contiguous()
        and qkv_stride % 4 == 0
        and mixed_qkv.data_ptr() % 8 == 0
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.is_contiguous()
        and ssm_state_indices.dtype == torch.int32
        and (
            num_accepted_tokens is None
            or (
                num_accepted_tokens.dtype == torch.int32
                and num_accepted_tokens.is_contiguous()
            )
        )
        and kernel_a.dtype == kernel_b.dtype
        and kernel_a.dtype in (torch.float16, torch.float32)
        and mixed_qkv.is_cuda
        and _use_sm70_fused_sigmoid_schedule(mixed_qkv.device, schedule=schedule)
        and hasattr(torch.ops._C, "sm70_gdn_delta_rule_mixed_qkv_out")
    ):
        torch.ops._C.sm70_gdn_delta_rule_mixed_qkv_out(
            out,
            final_state,
            mixed_qkv,
            kernel_a,
            kernel_b,
            A_log,
            dt_bias,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            H,
            HV,
            float(scale),
            float(beta),
            float(threshold),
            bool(use_qk_l2norm_in_kernel),
            bool(use_precomputed_gating),
            bool(quantize_beta),
        )
        return out, final_state

    BK = triton.next_power_of_2(K)
    BV, num_warps, num_stages = _select_fused_sigmoid_launch(
        V,
        N,
        HV,
        T,
        mixed_qkv.device,
        match_recurrent_schedule=match_recurrent_schedule,
        schedule=schedule,
    )
    if (
        sm70_tp2_q8_bv2
        and (N, T, H, HV, K, V) == (1, 8, 8, 24, 128, 128)
        and (BV, num_warps) == (16, 1)
        and match_recurrent_schedule
        and match_recurrent_numerics
        and use_precomputed_gating
        and kernel_a.dtype == kernel_b.dtype == torch.float32
        and initial_state.dtype == torch.float32
        and mixed_qkv.dtype == out.dtype == torch.float16
        and num_accepted_tokens is not None
        and use_qk_l2norm_in_kernel
        and not quantize_state_each_step
        and _use_sm70_fused_sigmoid_schedule(mixed_qkv.device, schedule=schedule)
    ):
        # Same K128 reduction, one warp, gating and recurrent arithmetic.
        # Split the independent V columns across more CTAs for this q8 case.
        BV = 2
    if (
        N == 1
        and 1 <= T <= 16
        and (H, HV, K, V) == (4, 12, 128, 128)
        and (BV, num_warps) == (8, 1)
        and match_recurrent_schedule
        and match_recurrent_numerics
        and use_precomputed_gating
        and kernel_a.dtype == kernel_b.dtype == torch.float32
        and initial_state.dtype == torch.float32
        and mixed_qkv.dtype == out.dtype == torch.float16
        and num_accepted_tokens is not None
        and use_qk_l2norm_in_kernel
        and not quantize_state_each_step
        and _use_sm70_fused_sigmoid_schedule(mixed_qkv.device, schedule=schedule)
        and not schedule.recurrent_override
    ):
        # Independent V tiles share the unchanged K128 reduction. Smaller
        # one-warp tiles shorten the single-request verifier's register
        # dependency chains; output and every snapshot stay bitwise
        # identical. Batched requests retain their qualified geometry.
        BV = 2
    if (
        2 <= N <= 32
        and T % N == 0
        and 1 <= T // N <= 16
        and (H, HV, K, V) == (4, 12, 128, 128)
        and (BV, num_warps) == ((16, 1) if N < 4 else (32, 1))
        and match_recurrent_schedule
        and match_recurrent_numerics
        and use_precomputed_gating
        and kernel_a.dtype == kernel_b.dtype == torch.float32
        and initial_state.dtype == torch.float32
        and mixed_qkv.dtype == out.dtype == torch.float16
        and num_accepted_tokens is not None
        and use_qk_l2norm_in_kernel
        and not quantize_state_each_step
        and _use_sm70_fused_sigmoid_schedule(mixed_qkv.device, schedule=schedule)
        and not schedule.recurrent_override
    ):
        # The verifier writes one FP32 state snapshot per speculative row.
        # BV32 overfills each one-warp tile as batch grows. Admit the
        # operator family, including non-power-of-two batches such as N6,
        # rather than selected service concurrency counts. Larger batches
        # retain BV32, where the extra CTAs no longer help. BV8 keeps the
        # same K reduction and recurrence while exposing more independent
        # V tiles; output and every stored state remain bitwise identical.
        BV = 4 if N < 4 else 8
        if T // N <= 5:
            # Shorter recurrences reach their best occupancy at smaller
            # tiles for batches of up to five requests.
            BV = 2 if N <= 3 else 4 if N <= 5 else 8
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    fused_sigmoid_gating_delta_rule_update_kernel[(NK, NV, N * HV)](
        A_log=A_log,
        a=kernel_a,
        b=kernel_b,
        dt_bias=dt_bias,
        beta=beta,
        threshold=threshold,
        q=mixed_qkv,
        k=mixed_qkv,
        v=mixed_qkv,
        mixed_qkv=mixed_qkv,
        o=out,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        ddtree_parent_ids=None,
        scale=scale,
        N=N,
        T=T,
        B=1,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        Q_OFFSET=0,
        K_OFFSET=q_size,
        V_OFFSET=q_size + k_size,
        QKV_STRIDE=qkv_stride,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        stride_parent_ids_seq=1,
        stride_parent_ids_tok=1,
        INPLACE_FINAL_STATE=True,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_KDA=False,
        MIXED_QKV=True,
        PRECOMPUTED_GATING=use_precomputed_gating,
        QUANTIZE_BETA=quantize_beta,
        QUANTIZE_STATE_EACH_STEP=quantize_state_each_step,
        MATCH_RECURRENT_NUMERICS=match_recurrent_numerics,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, final_state
