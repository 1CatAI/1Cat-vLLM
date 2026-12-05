# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.config.sm70_dflash2 import (
    capture_sm70_dflash2_config,
    sm70_dflash2_enabled,
)
from vllm.config.speculative import (
    get_dflash_num_query_tokens,
)
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.sm70_topk_gather import gather_topk_pairs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.torch_utils import direct_register_custom_op

from .dflash_sm70 import (
    DFLASH_SM70_GATE_UP_INPUT_SCALE,
    DFLASH_SM70_WIDE_OUTPUT_SCALE,
    DFlashSM70MLP,
    DFlashSM70RMSNorm,
)
from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix

logger = init_logger(__name__)


def _use_sm70_bf16_emulation(config) -> bool:
    declared_dtype = getattr(config, "dtype", None)
    if declared_dtype is None:
        declared_dtype = getattr(config, "torch_dtype", None)
    is_bf16 = declared_dtype is torch.bfloat16 or str(declared_dtype).lower() in {
        "bfloat16",
        "bf16",
        "torch.bfloat16",
    }
    policy = capture_sm70_dflash2_config()
    from vllm.config.sm70_dflash2 import dflash2_bf16_emulation

    enabled = dflash2_bf16_emulation(policy)
    if not (enabled and is_bf16 and current_platform.is_cuda()):
        return False
    # Native BF16 arithmetic arrives with SM80. Volta and Turing both run the
    # draft in FP16, so both need the range-preserving path: the criterion is
    # the missing capability, not one architecture number. Ask the device this
    # worker builds on; device 0 of the visibility list may be another card on
    # a node that mixes architectures.
    return not current_platform.has_device_capability(
        80, device_id=torch.accelerator.current_device_index()
    )


@cache
def _flashinfer_topk() -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """Return FlashInfer radix top-k only where the installed kernel can run.

    Presence is not a sufficient capability check: FlashInfer can be installed
    in the V100 environment while its radix top-k has no SM70 implementation.
    """
    if not current_platform.is_cuda():
        return None
    # Same rule as _use_sm70_bf16_emulation: ask the worker's own device, not
    # device 0 of the visibility list; the cache is per process, i.e. per
    # worker.
    if not current_platform.has_device_capability(
        80, device_id=torch.accelerator.current_device_index()
    ):
        logger.info_once(
            "DFlash2 disables FlashInfer top-k below SM80; using torch.topk."
        )
        return None
    if not has_flashinfer():
        logger.info_once(
            "FlashInfer is unavailable; the DFlash2 selector uses torch.topk."
        )
        return None
    from flashinfer import top_k

    return top_k


def _topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    impl = _flashinfer_topk()
    if impl is None or not scores.is_cuda:
        return torch.topk(scores, k, dim=-1)
    return impl(scores, k, sorted=True, deterministic=True)


@triton.jit
def _dflash_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    in_row_scale_ptr,
    x_stride0,
    d_stride0,
    d_stride1,
    d_stride2,
    H: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    OUT_SCALE: tl.constexpr,
    HAS_IN_ROW_SCALE: tl.constexpr,
    INV_IN_RESIDUAL_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    grp = col // GROUP_SIZE
    pos = row % BLOCK_SIZE

    x0 = tl.load(x_ptr + row * x_stride0 + col, mask=mask, other=0)
    if HAS_IN_ROW_SCALE:
        s0 = tl.load(in_row_scale_ptr + row).to(tl.float32) * INV_IN_RESIDUAL_SCALE
        x0 = (x0.to(tl.float32) * s0).to(x0.dtype)
    b0 = tl.load(base_ptr + col, mask=mask, other=0)
    d0 = tl.load(delta_ptr + row * d_stride0 + grp * d_stride2, mask=mask, other=0)
    acc = (b0 + d0) * x0

    for tap in tl.static_range(1, TAPS):
        if pos >= tap:
            xt = tl.load(x_ptr + (row - tap) * x_stride0 + col, mask=mask, other=0)
            if HAS_IN_ROW_SCALE:
                st = (
                    tl.load(in_row_scale_ptr + (row - tap)).to(tl.float32)
                    * INV_IN_RESIDUAL_SCALE
                )
                xt = (xt.to(tl.float32) * st).to(xt.dtype)
            bt = tl.load(base_ptr + tap * H + col, mask=mask, other=0)
            dt = tl.load(
                delta_ptr + row * d_stride0 + tap * d_stride1 + grp * d_stride2,
                mask=mask,
                other=0,
            )
            acc = acc + (bt + dt) * xt

    if OUT_SCALE != 1.0:
        acc = (acc.to(x0.dtype) * OUT_SCALE).to(x0.dtype)
    tl.store(out_ptr + row * H + col, acc, mask=mask)


def _dflash_grouped_conv_triton_op(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    m, h = hidden_states.shape
    out = torch.empty_like(hidden_states)
    if m == 0:
        return out
    block_h = 256
    grid = (m, triton.cdiv(h, block_h))
    has_in_scale = in_row_scales is not None
    scale_ptr = in_row_scales if in_row_scales is not None else hidden_states
    _dflash_grouped_conv_kernel[grid](
        hidden_states,
        delta,
        base,
        out,
        scale_ptr,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        delta.stride(2),
        H=h,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=taps,
        BLOCK_H=block_h,
        OUT_SCALE=float(output_scale),
        HAS_IN_ROW_SCALE=has_in_scale,
        INV_IN_RESIDUAL_SCALE=float(1.0 / in_residual_scale),
        num_warps=4,
    )
    return out


def _dflash_grouped_conv_triton_fake(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="sm70_dflash_grouped_conv",
    op_func=_dflash_grouped_conv_triton_op,
    fake_impl=_dflash_grouped_conv_triton_fake,
)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    *,
    output_scale: float = 1.0,
    in_row_scales: torch.Tensor | None = None,
    in_residual_scale: float = 1.0,
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and hidden_states.ndim == 2
        and hidden_states.stride(-1) == 1
        and base.is_contiguous()
        and taps in (2, 4)
        and hidden_states.shape[1] == num_groups * group_size
    ):
        return torch.ops.vllm.sm70_dflash_grouped_conv(
            hidden_states,
            delta,
            base,
            block_size,
            num_groups,
            group_size,
            taps,
            output_scale,
            in_row_scales,
            in_residual_scale,
        )
    if in_row_scales is not None:
        hidden_states = (
            hidden_states.float() * (in_row_scales.reshape(-1, 1) / in_residual_scale)
        ).to(hidden_states.dtype)
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    out = output.flatten(-2)
    if output_scale != 1.0:
        out = out * output_scale
    return out


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
        *,
        output_scale: float = 1.0,
        in_row_scales: torch.Tensor | None = None,
        in_residual_scale: float = 1.0,
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
            output_scale=output_scale,
            in_row_scales=in_row_scales,
            in_residual_scale=in_residual_scale,
        )

    def prepare(
        self, hidden_states: torch.Tensor, *, output_scale: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return (
            self._convolve(
                hidden_states, coefficients[:, 0], 0, output_scale=output_scale
            ),
            coefficients[:, 1],
        )

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        in_row_scales: torch.Tensor | None = None,
        in_residual_scale: float = 1.0,
    ) -> torch.Tensor:
        return self._convolve(
            hidden_states,
            coefficients,
            1,
            in_row_scales=in_row_scales,
            in_residual_scale=in_residual_scale,
        )


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.use_sm70_bf16_emulation = _use_sm70_bf16_emulation(config)
        if self.use_sm70_bf16_emulation:
            runtime_dtype = vllm_config.model_config.dtype
            if runtime_dtype != torch.float16:
                raise ValueError(
                    "BF16 DFlash2 on SM70 requires FP16 runtime transport; "
                    f"got runtime dtype {runtime_dtype}."
                )
            self.self_attn.output_input_scale = DFLASH_SM70_WIDE_OUTPUT_SCALE
            self.mlp = DFlashSM70MLP(self.mlp)
            self.input_layernorm = DFlashSM70RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                runtime_dtype,
            )
            self.post_attention_layernorm = DFlashSM70RMSNorm(
                config.hidden_size,
                config.rms_norm_eps,
                runtime_dtype,
            )
        self.self_attn._sm70_dflash2_qk_rope = bool(
            self.use_sm70_bf16_emulation
            and config.hidden_size in (2048, 5120)
            and vllm_config.speculative_config is not None
            and get_dflash_num_query_tokens(vllm_config.speculative_config) == 8
            and vllm_config.model_config.dtype == torch.float16
            and get_tensor_model_parallel_world_size() in (2, 4)
            and current_platform.is_device_capability(
                70, device_id=torch.accelerator.current_device_index()
            )
            and (self.self_attn.q_size, self.self_attn.kv_size)
            in {(512, 128), (1024, 128), (1024, 256), (2048, 512)}
            and self.self_attn.head_dim == 128
            and self.self_attn.is_neox_style
            and self.self_attn.rotary_emb.rotary_dim == 128
            and self.self_attn.attn.attn_backend.get_name() == "FLASH_ATTN_V100"
        )
        if self.self_attn._sm70_dflash2_qk_rope:
            # Import registers the cache-aware opaque op before model tracing.
            from vllm.model_executor.layers.attention import (
                sm70_dflash2_qk_rope,  # noqa: F401
            )

            logger.info_once(
                "SM70 DFlash2 fused Q/K norm, RoPE and KV publication enabled."
            )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_block_size = get_dflash_num_query_tokens(speculative_config)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            # Keep the convolution boundary at the checkpoint-trained query block
            # (`1 + K` for fill-in, `K` for anchor-first) even when lookup
            # augments the target verification block.
            block_size=conv_block_size,
            params_dtype=vllm_config.model_config.dtype,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )

        if (
            self.use_sm70_bf16_emulation
            and get_tensor_model_parallel_world_size() in (2, 4)
            and current_platform.is_device_capability(
                70, device_id=torch.accelerator.current_device_index()
            )
        ):
            for projection in (
                self.self_attn.qkv_proj,
                self.self_attn.o_proj,
                self.mlp.gate_up_proj,
                self.mlp.down_proj,
                self.attention_conv.kernel_projection,
                self.mlp_conv.kernel_projection,
            ):
                if isinstance(projection.quant_method, UnquantizedLinearMethod):
                    projection._sm70_dflash2_fp16_m8 = True
                    projection._sm70_dflash2_fp8_m8 = conv_block_size == 8

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.use_sm70_bf16_emulation and isinstance(self.mlp, DFlashSM70MLP):
            hidden_states, coefficients = self.mlp_conv.prepare(
                hidden_states, output_scale=1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE
            )
            hidden_states, row_scales = self.mlp.forward_unscaled(
                hidden_states, pre_scaled=True
            )
            hidden_states = self.mlp_conv.finish(
                hidden_states,
                coefficients,
                in_row_scales=row_scales,
                in_residual_scale=DFLASH_SM70_WIDE_OUTPUT_SCALE,
            )
        else:
            hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


def _lookup_rows(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return table[ids]


def _lookup_sharded_rows_local(
    table: torch.Tensor,
    ids: torch.Tensor,
    start: int,
) -> torch.Tensor:
    local = ids - start
    owned = (local >= 0) & (local < table.shape[0])
    rows = table[local.clamp(0, table.shape[0] - 1)]
    return torch.where(owned[..., None], rows, torch.zeros_like(rows))


def _lookup_sharded_rows(
    table: torch.Tensor,
    ids: torch.Tensor,
    start: int,
    reduce: Callable[[torch.Tensor], torch.Tensor] = tensor_model_parallel_all_reduce,
) -> torch.Tensor:
    """Rows of a vocabulary-sharded table, replicated on every rank.

    Each id has exactly one owner; the other ranks contribute exact zeros, so
    the sum preserves finite nonzero values bitwise. Zero values are equal,
    but adding +0 from non-owners may clear an owner's negative-zero sign.
    """
    return reduce(_lookup_sharded_rows_local(table, ids, start))


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
    vocab_size: int | None = None,
    lookup: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = _lookup_rows,
    sharded_start: int | None = None,
) -> torch.Tensor:
    if vocab_size is None:
        vocab_size = successor_table.shape[0]
    succ_ids = candidate_ids.clamp(0, vocab_size - 1)
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    ).clamp(0, vocab_size - 1)
    if sharded_start is not None:
        # Batch both sharded table lookups into a single TP all-reduce so
        # sharded_selector_codebook saves ~191 MiB/GPU at half the comm cost.
        succ_local = _lookup_sharded_rows_local(
            successor_table, succ_ids, sharded_start
        )
        pred_local = _lookup_sharded_rows_local(
            predecessor_table, predecessor_ids, sharded_start
        )
        reduced = tensor_model_parallel_all_reduce(
            torch.stack((succ_local, pred_local), dim=0)
        )
        successors, predecessors = reduced[0], reduced[1]
    else:
        successors = lookup(successor_table, succ_ids)
        predecessors = lookup(predecessor_table, predecessor_ids)
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
        shard_codebooks: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.vocab_size = vocab_size
        tp_size = get_tensor_model_parallel_world_size() if shard_codebooks else 1
        # Sharded: each rank keeps a contiguous 1/TP of the vocabulary rows.
        self.shard_codebooks = tp_size > 1
        self.rows_per_rank = -(-vocab_size // tp_size)
        self.vocab_start = (
            get_tensor_model_parallel_rank() * self.rows_per_rank
            if self.shard_codebooks
            else 0
        )
        self.predecessor_codebook = nn.Parameter(
            torch.empty(self.rows_per_rank, rank, dtype=params_dtype),
            requires_grad=False,
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(self.rows_per_rank, rank, dtype=params_dtype),
            requires_grad=False,
        )
        if self.shard_codebooks:
            for codebook in (self.predecessor_codebook, self.successor_codebook):
                set_weight_attrs(codebook, {"weight_loader": self._load_rows})
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
            self.vocab_size,
            self._lookup,
            sharded_start=self.vocab_start if self.shard_codebooks else None,
        )

    def _lookup(self, table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if self.shard_codebooks:
            return _lookup_sharded_rows(table, ids, self.vocab_start)
        return _lookup_rows(table, ids)

    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        expected_shape = (self.vocab_size, param.shape[1])
        if tuple(loaded_weight.shape) != expected_shape:
            raise ValueError(
                f"Expected full codebook shape {expected_shape}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        rows = loaded_weight[self.vocab_start : self.vocab_start + self.rows_per_rank]
        param.data.zero_()
        param.data[: rows.shape[0]].copy_(rows)


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def _make_context_projection(
        self,
        *,
        vllm_config: VllmConfig,
        input_size: int,
        output_size: int,
        prefix: str,
    ) -> nn.Module:
        from vllm.model_executor.layers.quantization.gguf import GGUFConfig

        use_sharded_fc = (
            sm70_dflash2_enabled(
                "sharded_context_fc", capture_sm70_dflash2_config(vllm_config)
            )
            and (self.quant_config is None or isinstance(self.quant_config, GGUFConfig))
            and current_platform.is_cuda()
            and current_platform.is_device_capability(70)
            and vllm_config.parallel_config.tensor_parallel_size in (2, 4)
            and output_size % vllm_config.parallel_config.tensor_parallel_size == 0
            and (input_size, output_size)
            in {
                (25600, 5120),
                (20480, 4096),
                (10240, 2048),
            }
        )
        if not use_sharded_fc:
            return super()._make_context_projection(
                vllm_config=vllm_config,
                input_size=input_size,
                output_size=output_size,
                prefix=prefix,
            )

        projection = ColumnParallelLinear(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=True,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=prefix,
            return_bias=False,
        )
        projection._sm70_f16_force_enable = True
        # TurboMind wins at the 8-row decode shape, while cuBLAS is faster for
        # 128+ context rows. Keep the exact small-M path and let ordinary
        # F.linear handle chunked-prefill projection shapes.
        projection._sm70_f16_max_m = 64
        logger.info_once(
            "Using TP4 output-sharded DFlash2 target-hidden projection on SM70 "
            "(%d->%d plus compact all-gather).",
            input_size,
            output_size,
        )
        return projection

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.use_sm70_bf16_emulation = _use_sm70_bf16_emulation(self.config)
        if self.use_sm70_bf16_emulation:
            runtime_dtype = vllm_config.model_config.dtype
            self.hidden_norm = DFlashSM70RMSNorm(
                self.config.hidden_size,
                self.config.rms_norm_eps,
                runtime_dtype,
                residual_scale=1.0,
            )
            self.norm = DFlashSM70RMSNorm(
                self.config.hidden_size,
                self.config.rms_norm_eps,
                runtime_dtype,
            )
            logger.info_once(
                "Using range-preserving BF16 DFlash2 arithmetic on SM70 "
                "(FP32 residual, BF16 RNE, scaled FP16 projections)."
            )
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        # The selector is compiled separately from the draft backbone. A unique
        # model tag prevents the two incompatible input signatures from sharing
        # a persistent compile-cache namespace.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
                shard_codebooks=bool(
                    getattr(
                        capture_sm70_dflash2_config(vllm_config),
                        "sharded_selector_codebook",
                        False,
                    )
                ),
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        if self.use_sm70_bf16_emulation:
            return self.hidden_norm(context_states)
        return super()._normalize_context_states(context_states)


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._packed_topk_enabled = vllm_config.kernel_config.sm70_packed_topk_gather
        self._packed_topk_selections = (
            vllm_config.kernel_config.collective_kernel_selections
        )
        self._sm70_dflash2_policy = capture_sm70_dflash2_config(vllm_config)
        draft_config = self.config.dflash_config
        self.output_multiplier = float(draft_config.get("output_multiplier", 1.0))
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        self.final_logit_softcapping = softcap if softcap > 0 else None

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unquantized_head = isinstance(
            self.lm_head.quant_method,
            (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
        )
        if not unquantized_head:
            if not sm70_dflash2_enabled("quant_lm_head", self._sm70_dflash2_policy):
                raise ValueError(
                    "DFlash2 requires an unquantized target LM head for "
                    "candidate TopK; got "
                    f"{type(self.lm_head.quant_method).__name__}. Set "
                    "VLLM_SM70_DFLASH2_QUANT_LM_HEAD=1 to use the "
                    "dense-logit fallback over the quantized head."
                )
            logger.info_once(
                "VLLM_SM70_DFLASH2_QUANT_LM_HEAD=1: DFlash2 candidate TopK "
                "uses the dense-logit fallback over the quantized target "
                "LM head (%s).",
                type(self.lm_head.quant_method).__name__,
            )

        selector = self.model.candidate_selector
        draft_topk_fn = getattr(
            self.lm_head,
            "maybe_get_sm70_dflash2_draft_topk",
            self.lm_head.maybe_get_sm70_dflash2_top20,
        )
        local_candidates = (
            draft_topk_fn(hidden_states, selector.top_k) if unquantized_head else None
        )
        if local_candidates is None:
            logits = self.lm_head.quant_method.apply(
                self.lm_head, hidden_states, bias=None
            )
            num_pad = self.lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            values, ids = _topk(logits, selector.top_k)
            ids = ids.to(torch.int64) + self.lm_head.shard_indices.org_vocab_start_index
        else:
            values, ids = local_candidates

        if get_tensor_model_parallel_world_size() > 1:
            packed = gather_topk_pairs(
                values,
                ids,
                vocab_size=self.lm_head.num_embeddings_padded,
                enabled=self._packed_topk_enabled,
                selections=self._packed_topk_selections,
            )
            if packed is None:
                values = tensor_model_parallel_all_gather(values, dim=-1)
                ids = tensor_model_parallel_all_gather(ids, dim=-1)
            else:
                values, ids = packed

        if values.shape[-1] > selector.top_k:
            values, selected = _topk(values, selector.top_k)
            ids = ids.gather(-1, selected)

        values = values.float() * self.output_multiplier
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            values = torch.tanh(values / cap) * cap
        return ids, values


EntryClass = DFlash2Qwen3ForCausalLM
