# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 FP16 Q/K norm, full NeoX RoPE and paged KV publication on SM70."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op


@triton.jit
def _norm_rope_cache(
    QKV,
    Q,
    K,
    QW,
    KW,
    POSITIONS,
    COS_SIN,
    CACHE_K,
    CACHE_V,
    SLOTS,
    QKV_STRIDE: tl.constexpr,
    CK_BLOCK: tl.constexpr,
    CK_TOKEN: tl.constexpr,
    CK_HEAD: tl.constexpr,
    CV_BLOCK: tl.constexpr,
    CV_TOKEN: tl.constexpr,
    CV_HEAD: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    STORE_CACHE: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    q_width: tl.constexpr = NUM_Q_HEADS * 128
    kv_width: tl.constexpr = NUM_KV_HEADS * 128
    v_offset: tl.constexpr = q_width + kv_width
    lanes = tl.arange(0, 16)
    variance = tl.full((16,), 0, tl.float32)
    base = tl.where(
        head < NUM_Q_HEADS,
        head * 128,
        q_width + (head - NUM_Q_HEADS) * 128,
    )
    for part in tl.static_range(8):
        offset = lanes * 8 + part
        value = tl.load(QKV + row * QKV_STRIDE + base + offset).to(tl.float32)
        variance += value * value
    inv = tl.rsqrt(tl.sum(variance, 0) / 128 + EPS)
    d = tl.arange(0, 128)
    mate = (d + 64) % 128
    weight = tl.load(tl.where(head < NUM_Q_HEADS, QW, KW) + d).to(tl.float32)
    mate_weight = tl.load(tl.where(head < NUM_Q_HEADS, QW, KW) + mate).to(tl.float32)
    value = (
        (tl.load(QKV + row * QKV_STRIDE + base + d).to(tl.float32) * inv * weight)
        .to(tl.float16)
        .to(tl.float32)
    )
    other = (
        (
            tl.load(QKV + row * QKV_STRIDE + base + mate).to(tl.float32)
            * inv
            * mate_weight
        )
        .to(tl.float16)
        .to(tl.float32)
    )
    position = tl.load(POSITIONS + row)
    position = tl.where(position < 0, position + CACHE_ROWS, position)
    valid_position = (position >= 0) & (position < CACHE_ROWS)
    cosine = tl.load(COS_SIN + position * 128 + d % 64, valid_position, other=0).to(
        tl.float32
    )
    sine = tl.load(COS_SIN + position * 128 + d % 64 + 64, valid_position, other=0).to(
        tl.float32
    )
    rotated = value * cosine + tl.where(d < 64, -other, other) * sine
    if head < NUM_Q_HEADS:
        tl.store(Q + row * q_width + head * 128 + d, rotated)
    else:
        kv_head = head - NUM_Q_HEADS
        tl.store(K + row * kv_width + kv_head * 128 + d, rotated)
        if STORE_CACHE:
            slot = tl.load(SLOTS + row, row < NUM_SLOTS, other=-1)
            page = slot // PAGE
            token = slot % PAGE
            tl.store(
                CACHE_K + page * CK_BLOCK + token * CK_TOKEN + kv_head * CK_HEAD + d,
                rotated,
                (slot >= 0) & (slot < CACHE_TOKENS),
            )
            val = tl.load(QKV + row * QKV_STRIDE + v_offset + kv_head * 128 + d)
            tl.store(
                CACHE_V + page * CV_BLOCK + token * CV_TOKEN + kv_head * CV_HEAD + d,
                val,
                (slot >= 0) & (slot < CACHE_TOKENS),
            )


if hasattr(torch.ops._C, "sm70_dflash2_qk_norm_rope_cache_out"):

    @torch.library.register_fake("_C::sm70_dflash2_qk_norm_rope_cache_out")
    def _sm70_dflash2_qk_norm_rope_cache_out_fake(
        raw: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        key_cache: torch.Tensor | None,
        value_cache: torch.Tensor | None,
        slots: torch.Tensor | None,
        eps: float,
    ) -> None:
        return None


def qk_norm_rope_cache(
    raw,
    qw,
    kw,
    positions,
    cos_sin,
    key_cache=None,
    value_cache=None,
    slots=None,
    q_out=None,
    k_out=None,
    epsilon=1e-6,
):
    store_cache = key_cache is not None
    if q_out is not None and k_out is not None:
        q = q_out
        k = k_out
    else:
        kv_width = key_cache.shape[2] * 128 if store_cache else raw.shape[1] // 6
        q_width = raw.shape[1] - 2 * kv_width
        q = q_out if q_out is not None else raw.new_empty((raw.shape[0], q_width))
        k = k_out if k_out is not None else raw.new_empty((raw.shape[0], kv_width))
    num_q_heads = q.shape[1] // 128
    num_kv_heads = k.shape[1] // 128
    if (
        hasattr(torch.ops._C, "sm70_dflash2_qk_norm_rope_cache_out")
        and raw.is_cuda
        and raw.dtype == q.dtype == k.dtype == torch.float16
        and raw.stride(1) == q.stride(1) == k.stride(1) == 1
        and raw.stride(0) % 4 == 0
        and q.stride(0) % 4 == 0
        and k.stride(0) % 2 == 0
        and (
            torch.compiler.is_compiling()
            or (
                (raw.data_ptr() & 7) == 0
                and (q.data_ptr() & 7) == 0
                and (k.data_ptr() & 3) == 0
            )
        )
        and qw.dtype == kw.dtype
        and qw.dtype in (torch.float16, torch.float32)
        and qw.is_contiguous()
        and kw.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
        and cos_sin.dtype in (torch.float16, torch.float32)
        and cos_sin.is_contiguous()
        and cos_sin.shape[1] == 128
        and (
            not store_cache
            or (
                value_cache is not None
                and slots is not None
                and key_cache.dtype == value_cache.dtype == torch.float16
                and key_cache.ndim == value_cache.ndim == 4
                and key_cache.shape == value_cache.shape
                and key_cache.shape[2:] == (num_kv_heads, 128)
                and key_cache.stride(3) == value_cache.stride(3) == 1
                and key_cache.stride(0) % 2 == 0
                and key_cache.stride(1) % 2 == 0
                and key_cache.stride(2) % 2 == 0
                and value_cache.stride(0) % 2 == 0
                and value_cache.stride(1) % 2 == 0
                and value_cache.stride(2) % 2 == 0
                and (
                    torch.compiler.is_compiling()
                    or (
                        (key_cache.data_ptr() & 3) == 0
                        and (value_cache.data_ptr() & 3) == 0
                    )
                )
                and slots.ndim == 1
                and slots.dtype == torch.int64
                and slots.is_contiguous()
            )
        )
    ):
        torch.ops._C.sm70_dflash2_qk_norm_rope_cache_out(
            raw,
            q,
            k,
            qw,
            kw,
            positions,
            cos_sin,
            key_cache if store_cache else None,
            value_cache if store_cache else None,
            slots if store_cache else None,
            float(epsilon),
        )
        return q, k
    _norm_rope_cache[(raw.shape[0], num_q_heads + num_kv_heads)](
        raw,
        q,
        k,
        qw,
        kw,
        positions,
        cos_sin,
        key_cache,
        value_cache,
        slots,
        raw.stride(0),
        *(key_cache.stride()[:3] if store_cache else (0, 0, 0)),
        *(value_cache.stride()[:3] if store_cache else (0, 0, 0)),
        key_cache.shape[1] if store_cache else 1,
        epsilon,
        store_cache,
        slots.numel() if store_cache else 0,
        cos_sin.shape[0],
        key_cache.shape[0] * key_cache.shape[1] if store_cache else 0,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, k


def sm70_dflash2_qk_norm_rope_cache(
    raw: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    epsilon: float,
    layer_name: LayerNameType,
) -> None:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import _resolve_layer_name
    from vllm.v1.attention.backends.flash_v100.kv_layout import (
        _split_paged_kv_cache,
    )

    _, layer, kv_cache, slots = get_attention_context(_resolve_layer_name(layer_name))
    num_kv_heads = k_out.shape[1] // 128
    v_offset = q_out.shape[1] + k_out.shape[1]
    cache_args = {}
    if slots is not None and kv_cache.numel() > 0:
        kc, vc = _split_paged_kv_cache(kv_cache)
        if (
            kc.dtype == vc.dtype == torch.float16
            and kc.ndim == vc.ndim == 4
            and kc.shape == vc.shape
            and kc.shape[2:] == (num_kv_heads, 128)
            and kc.stride(3) == vc.stride(3) == 1
            and slots.ndim == 1
            and slots.dtype == torch.int64
        ):
            cache_args = dict(key_cache=kc, value_cache=vc, slots=slots)
    qk_norm_rope_cache(
        raw,
        qw,
        kw,
        positions,
        cos_sin,
        q_out=q_out,
        k_out=k_out,
        epsilon=epsilon,
        **cache_args,
    )
    if slots is not None and not cache_args:
        layer.impl.do_kv_cache_update(  # type: ignore[attr-defined]
            layer,
            k_out.view(-1, num_kv_heads, 128),
            raw[:, v_offset:].view(-1, num_kv_heads, 128),
            kv_cache,
            slots,
        )


def sm70_dflash2_qk_norm_rope_cache_fake(
    raw: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    epsilon: float,
    layer_name: LayerNameType,
) -> None:
    pass


direct_register_custom_op(
    op_name="sm70_dflash2_qk_norm_rope_cache",
    op_func=sm70_dflash2_qk_norm_rope_cache,
    fake_impl=sm70_dflash2_qk_norm_rope_cache_fake,
    mutates_args=["q_out", "k_out"],
)

_PAGED_GQA_M8_MAX_GROUP_SPLITS = 2048
_PAGED_GQA_M8_WORKSPACE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

if hasattr(torch.ops._C, "sm70_dflash2_paged_gqa_m8_out"):

    @torch.library.register_fake("_C::sm70_dflash2_paged_gqa_m8_out")
    def _sm70_dflash2_paged_gqa_m8_out_fake(
        out: torch.Tensor,
        q: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        ws_o: torch.Tensor,
        ws_ml: torch.Tensor,
        scale: float,
        is_causal: bool,
        window_left: int,
        window_right: int,
        splits: int,
    ) -> None:
        return None


def warm_paged_gqa_m8_workspace(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    dev_idx = (
        int(device.index)
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    ws = _PAGED_GQA_M8_WORKSPACE.get(dev_idx)
    if ws is not None:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    target_dev = torch.device("cuda", dev_idx)
    ws_o = torch.empty(
        (_PAGED_GQA_M8_MAX_GROUP_SPLITS * 8 * 128,),
        dtype=torch.float32,
        device=target_dev,
    )
    ws_ml = torch.empty(
        (_PAGED_GQA_M8_MAX_GROUP_SPLITS * 8 * 2,),
        dtype=torch.float32,
        device=target_dev,
    )
    _PAGED_GQA_M8_WORKSPACE[dev_idx] = (ws_o, ws_ml)
    return ws_o, ws_ml


def sm70_dflash2_paged_gqa_m8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    is_causal: bool,
    window_left: int,
    window_right: int,
    layer_name: LayerNameType,
) -> None:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import _resolve_layer_name
    from vllm.v1.attention.backends.flash_v100.kv_layout import (
        _split_paged_kv_cache,
    )

    attn_metadata, layer, kv_cache, _ = get_attention_context(
        _resolve_layer_name(layer_name)
    )
    num_heads = q.shape[1] // 128
    num_kv_heads = k.shape[1] // 128
    if attn_metadata is None or kv_cache.numel() == 0:
        layer.impl.forward(
            layer,
            q.view(-1, num_heads, 128),
            k.view(-1, num_kv_heads, 128),
            v.view(-1, num_kv_heads, 128),
            kv_cache,
            attn_metadata,
            output=out.view(-1, num_heads, 128),
        )
        return

    seq_lens = getattr(attn_metadata, "seq_lens", None)
    block_table = getattr(attn_metadata, "block_table", None)
    num_seqs = int(seq_lens.shape[0]) if seq_lens is not None else 0
    actual_toks = 8 * num_seqs
    if (
        hasattr(torch.ops._C, "sm70_dflash2_paged_gqa_m8_out")
        and num_seqs >= 1
        and int(getattr(attn_metadata, "max_query_len", 0)) == 8
        and int(getattr(attn_metadata, "num_actual_tokens", 0)) == actual_toks
        and q.shape[0] >= actual_toks
        and out.shape == q.shape
        and q.dtype == out.dtype == torch.float16
        and q.stride(1) == out.stride(1) == 1
        and q.stride(0) % 8 == 0
        and out.stride(0) % 8 == 0
        and getattr(attn_metadata, "anchor_lens", None) is None
        and getattr(layer, "sinks", None) is None
        and block_table is not None
        and block_table.ndim == 2
        and block_table.shape[0] >= num_seqs
        and block_table.shape[1] >= 1
        and block_table.stride(1) == 1
        and block_table.dtype == torch.int32
        and seq_lens is not None
        and seq_lens.ndim == 1
        and seq_lens.stride(0) == 1
        and seq_lens.dtype == torch.int32
        and num_seqs * num_heads <= 256
    ):
        kc, vc = _split_paged_kv_cache(kv_cache)
        ws = warm_paged_gqa_m8_workspace(q.device)
        if (
            ws is not None
            and kc.dtype == vc.dtype == torch.float16
            and kc.ndim == vc.ndim == 4
            and kc.shape == vc.shape
            and kc.shape[2:] == (num_kv_heads, 128)
            and kc.stride(3) == vc.stride(3) == 1
            and kc.stride(0) % 8 == 0
            and kc.stride(1) % 8 == 0
            and kc.stride(2) % 8 == 0
            and vc.stride(0) % 8 == 0
            and vc.stride(1) % 8 == 0
            and vc.stride(2) % 8 == 0
            and (q.data_ptr() & 15) == 0
            and (out.data_ptr() & 15) == 0
            and (kc.data_ptr() & 15) == 0
            and (vc.data_ptr() & 15) == 0
        ):
            ws_o, ws_ml = ws
            q_active = q if q.shape[0] == actual_toks else q[:actual_toks]
            out_active = out if out.shape[0] == actual_toks else out[:actual_toks]
            if out.shape[0] > actual_toks:
                out[actual_toks:].zero_()
            torch.ops._C.sm70_dflash2_paged_gqa_m8_out(
                out_active,
                q_active,
                kc,
                vc,
                block_table[:num_seqs],
                seq_lens[:num_seqs],
                ws_o,
                ws_ml,
                float(scale),
                bool(is_causal),
                int(window_left),
                int(window_right),
                0,
            )
            return

    layer.impl.forward(
        layer,
        q.view(-1, num_heads, 128),
        k.view(-1, num_kv_heads, 128),
        v.view(-1, num_kv_heads, 128),
        kv_cache,
        attn_metadata,
        output=out.view(-1, num_heads, 128),
    )


def sm70_dflash2_paged_gqa_m8_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    is_causal: bool,
    window_left: int,
    window_right: int,
    layer_name: LayerNameType,
) -> None:
    pass


direct_register_custom_op(
    op_name="sm70_dflash2_paged_gqa_m8",
    op_func=sm70_dflash2_paged_gqa_m8,
    fake_impl=sm70_dflash2_paged_gqa_m8_fake,
    mutates_args=["out"],
)
