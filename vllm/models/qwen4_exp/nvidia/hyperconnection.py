# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in ``ops/hc.py``; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape ``[..., HC*HS]`` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

from contextlib import nullcontext

import torch
from torch import nn

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.ple_offload_layer import is_offload_process
from vllm.model_executor.layers.quantization.sm70_online_qpn8 import (
    maybe_apply_fused_hc,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import direct_register_custom_op

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
from .sm70_fp16_hc import (
    maybe_apply_qwen38_sm70_fp16_fused_hc,
    maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine,
    sharded_hc_project,
)
from .sm70_hcx import (
    HCX_BATCH_M,
    HCX_H2048_1HOP_BATCH_M,
    can_defer_ll_allreduce,
    get_ll_allreduce_comm,
    register_h2048_1hop_device,
)


def _module_hcx_batch_m(module: object) -> int:
    if getattr(module, "_hcx_1hop", None) is not None:
        return HCX_H2048_1HOP_BATCH_M
    return HCX_BATCH_M


def _qwen4_hc_project_h2048_fused(
    xn: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    use_combine: bool,
    p2p_allgather: bool,
    defer_min_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = xn.shape[0]
    xn_c = xn if xn.is_contiguous() else xn.contiguous()
    down_out = torch.nn.functional.linear(xn_c, down_w)
    if m >= 32 and not torch.cuda.is_current_stream_capturing():
        lora = torch.empty((m, 256), dtype=torch.float16, device=xn_c.device)
        if use_combine:
            injection = torch.empty((m, 4), dtype=torch.float16, device=xn_c.device)
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, injection, down_out)
        else:
            injection = xn_c.new_empty((0, 4))
            torch.ops.vllm_sm70_fn_prefill.hc_split_silu_h256(lora, None, down_out)
        if p2p_allgather:
            from vllm.runtime_resources import current_runtime_resources

            resources = current_runtime_resources()
            owner = resources.get("hc_prefill_peer") if resources is not None else None
            if owner is not None and owner.can_up_gate_mix_h2048(xn_c, lora, up_w):
                defer_pull = bool(defer_min_m > 0 and (4 * m) >= defer_min_m)
                block = owner.up_gate_mix_h2048_allgather(
                    xn_c, lora, up_w, defer_pull=defer_pull
                )
                return block, injection
        block = torch.empty((m, 2048), dtype=torch.float16, device=xn_c.device)
        torch.ops.vllm_sm70_fn_prefill.hc_up_gate_mix_h2048(block, xn_c, lora, up_w)
        if p2p_allgather:
            from vllm.distributed import get_tp_group

            from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

            block = hc_sequence_allgather_rows(
                block, block.shape[0] * get_tp_group().world_size
            )
        return block, injection

    if use_combine:
        lora = down_out[:, :256].contiguous()
        injection = down_out[:, 256:260].contiguous()
    else:
        lora = down_out
        injection = xn_c.new_empty((0, 4))
    lora = hc_silu(lora, 4)
    gate = torch.nn.functional.linear(lora, up_w)
    block = hc_gate_mix(xn_c, gate, 4)
    if p2p_allgather:
        from vllm.distributed import get_tp_group

        from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

        block = hc_sequence_allgather_rows(
            block, block.shape[0] * get_tp_group().world_size
        )
    return block, injection


def _qwen4_hc_project_h2048_fused_fake(
    xn: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    use_combine: bool,
    p2p_allgather: bool,
    defer_min_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_w, up_w, defer_min_m
    from vllm.distributed import get_tensor_model_parallel_world_size

    m = xn.shape[0]
    out_m = m * get_tensor_model_parallel_world_size() if p2p_allgather else m
    block = xn.new_empty((out_m, 2048))
    injection = xn.new_empty((m, 4)) if use_combine else xn.new_empty((0, 4))
    return block, injection


direct_register_custom_op(
    op_name="qwen4_hc_project_h2048_fused",
    op_func=_qwen4_hc_project_h2048_fused,
    fake_impl=_qwen4_hc_project_h2048_fused_fake,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    ``combine_and_mix()`` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    ``use_combine=False`` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.lora_rank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.lora_rank + self.hc_count)) % 16 if use_combine else 0
        runtime = get_current_vllm_config_or_none()
        sharded_storage = bool(
            runtime is not None
            and runtime.kernel_config.hc_weight_storage == "sharded"
            and not is_offload_process()
        )
        # Loading staging only: pack on CPU and transfer final local shards.
        # Replicated GPU allocations leave large unreclaimable allocator holes.
        storage_context = torch.device("cpu") if sharded_storage else nullcontext()
        with storage_context:
            if use_combine:
                self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                    self.hyper_hidden_size,
                    [self.lora_rank, self.hc_count]
                    + ([self.pad_size] if self.pad_size else []),
                    bias=False,
                    params_dtype=config.params_dtype,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                    return_bias=False,
                    disable_tp=True,
                )
            else:
                self.input_mix_weight_down = ReplicatedLinear(
                    self.hyper_hidden_size,
                    self.lora_rank,
                    bias=False,
                    params_dtype=config.params_dtype,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                    return_bias=False,
                )
            self.input_mix_weight_up = ReplicatedLinear(
                self.lora_rank,
                self.hyper_hidden_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_up"),
                return_bias=False,
            )
        if sharded_storage:
            down = (
                self.input_mix_weight_down_block_inject
                if use_combine
                else self.input_mix_weight_down
            )
            for layer in (down, self.input_mix_weight_up):
                layer.weight._vllm_keep_on_cpu = True
                layer._hc_cpu_staging = True

    def _prefill_peer_pull_threshold(self) -> int:
        # Compiled H2048 consumers can read the gathered rows directly. An
        # eager-only wait in a projection fallback cannot order that read.
        if self.hidden_size == 2048 and torch.compiler.is_compiling():
            return 0
        return int(getattr(self, "_defer_ag_peers_min_m", 0))

    def _project_h2048_fused(
        self, xn: torch.Tensor, *, p2p_allgather: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling

        if is_sm70_decode_graph_compiling():
            return None
        if not (
            self.hidden_size == 2048
            and self.hc_count == 4
            and self.lora_rank == 256
            and xn.ndim == 2
            and xn.shape[1] == 8192
            and xn.is_cuda
            and xn.dtype == torch.float16
        ):
            return None
        from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops

        if not (
            has_sm70_flashnext_prefill_ops()
            and hasattr(torch.ops.vllm_sm70_fn_prefill, "hc_split_silu_h256")
            and hasattr(torch.ops.vllm_sm70_fn_prefill, "hc_up_gate_mix_h2048")
        ):
            return None
        down_mod = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        down_w = getattr(down_mod, "weight", None)
        up_w = getattr(self.input_mix_weight_up, "weight", None)
        if not (
            isinstance(down_w, torch.Tensor)
            and isinstance(up_w, torch.Tensor)
            and getattr(down_mod, "bias", None) is None
            and getattr(self.input_mix_weight_up, "bias", None) is None
            and down_w.ndim == 2
            and down_w.shape[1] == 8192
            and down_w.dtype == torch.float16
            and down_w.is_cuda
            and up_w.shape == (8192, 256)
            and up_w.dtype == torch.float16
            and up_w.is_cuda
            and up_w.is_contiguous()
        ):
            return None
        min_m = self._prefill_peer_pull_threshold()
        block, injection = torch.ops.vllm.qwen4_hc_project_h2048_fused(
            xn,
            down_w,
            up_w,
            bool(self.use_combine),
            bool(p2p_allgather),
            min_m,
        )
        return block, (injection if self.use_combine else None)

    def _project(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if hasattr(self, "hc_shard_down"):
            block, injection = sharded_hc_project(
                xn, self.hc_shard_down, self.hc_shard_up
            )
            return block, injection if self.use_combine else None
        fused_h2048 = self._project_h2048_fused(xn, p2p_allgather=False)
        if fused_h2048 is not None:
            return fused_h2048
        if self.use_combine:
            fused_fp16 = maybe_apply_qwen38_sm70_fp16_fused_hc(
                self.input_mix_weight_down_block_inject,
                self.input_mix_weight_up,
                xn,
                getattr(self, "_sm70_qwen38_fp16_fused_hc", False),
            )
            if fused_fp16 is not None:
                return fused_fp16

            fused = maybe_apply_fused_hc(
                self.input_mix_weight_down_block_inject,
                self.input_mix_weight_up,
                xn,
            )
            if fused is not None:
                return fused

            split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            fused_fp16_nc = maybe_apply_qwen38_sm70_fp16_fused_hc_no_combine(
                self.input_mix_weight_down,
                self.input_mix_weight_up,
                xn,
                getattr(self, "_sm70_qwen38_fp16_fused_hc_no_combine", False),
            )
            if fused_fp16_nc is not None:
                return fused_fp16_nc, None
            lora = self.input_mix_weight_down(xn)
            injection = None

        lora = hc_silu(lora, self.hc_count)
        gate = self.input_mix_weight_up(lora)
        return hc_gate_mix(xn, gate, self.hc_count), injection

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        block_input, injection = self._project(xn)

        return hidden_states, block_input, injection

    def enable_partial_inputs(self, name: str, runtime=None) -> None:
        """Block outputs reaching this module are TP partials from now on."""
        self._partial_inputs = True
        self._hcx_name = name
        _PARTIAL_MODULES[name] = self
        if runtime is not None:
            from .sm70_hcx import (
                pack_down,
                pack_down_1hop_fp16,
                pack_up,
                pack_up_1hop_fp16,
            )

            down = (
                self.input_mix_weight_down_block_inject.weight
                if self.use_combine
                else self.input_mix_weight_down.weight
            )
            up = self.input_mix_weight_up.weight
            is_h2048_down = down.dtype == torch.float16 and (
                (self.use_combine and tuple(down.shape) == (272, 8192))
                or (not self.use_combine and tuple(down.shape) == (256, 8192))
            )
            use_1hop = (
                is_h2048_down
                and getattr(runtime, "full", False)
                and getattr(runtime, "local_schedule", False)
                and not getattr(runtime, "diagnostic", False)
                and hasattr(torch.ops._C, "sm70_hcx_h2048_1hop_out")
            )
            if use_1hop:
                self._hcx = runtime
                runtime.h2048_1hop_active = True
                device = self.hc_norm.weight.device
                register_h2048_1hop_device(device)
                down_dev = down.data.to(device)
                if not self.use_combine:
                    down_dev = torch.nn.functional.pad(down_dev, (0, 0, 0, 16))
                wd_fp16, inj_w = pack_down_1hop_fp16(down_dev, runtime.logical_rank)
                wu_fp16, wu_empty = pack_up_1hop_fp16(
                    up.data.to(device), runtime.logical_rank
                )
                self._hcx_1hop = (wd_fp16, inj_w, wu_fp16, wu_empty)
            elif (
                self.use_combine
                and down.dtype == torch.float16
                and tuple(down.shape) in ((336, 10240), (272, 8192))
            ):
                self._hcx = runtime
                device = self.hc_norm.weight.device
                self._hcx_down = pack_down(down.data, runtime.logical_rank).to(device)
                self._hcx_up = pack_up(up.data, runtime.logical_rank).to(device)

    def _sequence_parallel_project(self, normalized):
        if hasattr(self, "hc_shard_down"):
            from .sm70_fp16_hc import sharded_hc_project_sequence_rows

            min_m = self._prefill_peer_pull_threshold()
            block, injection = sharded_hc_project_sequence_rows(
                normalized,
                self.hc_shard_down,
                self.hc_shard_up,
                min_m,
            )
            return block, injection if self.use_combine else None
        # Replicated-weight sequence-parallel HC (e.g. Qwen4-35B TP2/TP4):
        # run local [M/TP, 8192] projection + fused up/gate-mix, then AllGather
        # [M/TP, H] -> [M, H] across TP ranks.
        fused = self._project_h2048_fused(normalized, p2p_allgather=True)
        if fused is not None:
            return fused
        from vllm.distributed import get_tp_group

        from .sm70_hc_prefill_peer import hc_sequence_allgather_rows

        local_block, injection = self._project(normalized)
        block = hc_sequence_allgather_rows(
            local_block, local_block.shape[0] * get_tp_group().world_size
        )
        return block, injection if self.use_combine else None

    def sequence_parallel_mix(self, hidden_states):
        normalized = grouped_gemma_rmsnorm(
            hidden_states, self.hc_norm.weight, self.config.rms_norm_eps, self.hc_count
        )
        block, injection = self._sequence_parallel_project(normalized)
        return hidden_states, block, injection

    def _sequence_parallel_block(self, block_output):
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        first, second = self._partial_pair(block_output)
        if getattr(self, "_partial_inputs", False) or getattr(
            self, "_prefill_seq_partial", False
        ):
            if second is not None:
                source = first.float() + second.float()
                return group.reduce_scatter(source, dim=0).to(first.dtype)
            return group.reduce_scatter(first, dim=0)
        return first.reshape(group.world_size, -1, first.shape[-1])[group.rank_in_group]

    def sequence_parallel_combine(self, hidden_states, block_output, injection):
        from .sm70_hc_prefill_peer import hc_sequence_combine_norm

        separate = isinstance(block_output, tuple)
        first, second = block_output if separate else (block_output, None)
        is_partial = bool(
            getattr(self, "_partial_inputs", False)
            or getattr(self, "_prefill_seq_partial", False)
        )
        hidden, _ = hc_sequence_combine_norm(
            hidden_states,
            first,
            injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            getattr(self, "_hcx_moe_payload", False) and not separate,
            is_partial,
            False,
            second,
        )
        return hidden

    def sequence_parallel_combine_and_mix(self, hidden_states, block_output, injection):
        from .sm70_hc_prefill_peer import hc_sequence_combine_norm

        separate = isinstance(block_output, tuple)
        first, second = block_output if separate else (block_output, None)
        is_partial = bool(
            getattr(self, "_partial_inputs", False)
            or getattr(self, "_prefill_seq_partial", False)
        )
        hidden, normalized = hc_sequence_combine_norm(
            hidden_states,
            first,
            injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            getattr(self, "_hcx_moe_payload", False) and not separate,
            is_partial,
            True,
            second,
        )
        block, next_injection = self._sequence_parallel_project(normalized)
        return hidden, block, next_injection

    def _partial_pair(self, block_output, expected_rows: int | None = None):
        if isinstance(block_output, tuple):
            return block_output
        if (
            expected_rows is not None
            and expected_rows > 0
            and block_output.shape[0] == expected_rows
        ):
            return block_output, None
        if getattr(self, "_hcx_moe_payload", False) or (
            expected_rows is not None
            and expected_rows > 0
            and block_output.shape[0] == 2 * expected_rows
        ):
            rows = block_output.shape[0] // 2
            return block_output[:rows], block_output[rows:]
        return block_output, None

    def _reduce_partial(
        self, block_output: torch.Tensor, expected_rows: int | None = None
    ) -> torch.Tensor:
        if not getattr(self, "_partial_inputs", False):
            return block_output
        first, second = self._partial_pair(block_output, expected_rows)
        batch_m = _module_hcx_batch_m(self)
        if first.shape[0] > batch_m and not can_defer_ll_allreduce(
            first.shape[0], batch_m
        ):
            return first
        if second is not None:
            from vllm.distributed import tensor_model_parallel_all_reduce_sum2

            return tensor_model_parallel_all_reduce_sum2(first, second)
        from vllm.distributed import tensor_model_parallel_all_reduce

        return tensor_model_parallel_all_reduce(first)

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        ``hidden_states`` is the multi-stream state from before the pending
        block's mix. Its combine with ``block_output`` is fused with this
        module's input RMSNorm.
        """
        if getattr(self, "_partial_inputs", False):
            if isinstance(prev_block_output, tuple):
                first, second = prev_block_output
                if second is not None:
                    if not self.use_combine:
                        hidden, block = torch.ops.vllm.qwen38_sm70_hcx_final_mix_pair(
                            hidden_states, first, second, prev_injection, self._hcx_name
                        )
                        return hidden, block, None
                    return torch.ops.vllm.qwen38_sm70_hcx_combine_and_mix_pair(
                        hidden_states, first, second, prev_injection, self._hcx_name
                    )
                prev_block_output = first
            if not self.use_combine:
                hidden, block = torch.ops.vllm.qwen38_sm70_hcx_final_mix(
                    hidden_states, prev_block_output, prev_injection, self._hcx_name
                )
                return hidden, block, None
            return torch.ops.vllm.qwen38_sm70_hcx_combine_and_mix(
                hidden_states, prev_block_output, prev_injection, self._hcx_name
            )
        prev_block_output = self._reduce_partial(
            prev_block_output, hidden_states.shape[0]
        )
        return self._combine_and_mix_reduced(
            hidden_states, prev_block_output, prev_injection
        )

    def _combine_and_mix_reduced(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        block_input, injection = self._project(xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        if getattr(self, "_partial_inputs", False):
            if isinstance(block_output, tuple):
                first, second = block_output
                if second is not None:
                    return torch.ops.vllm.qwen38_sm70_hcx_combine_pair(
                        hidden_states, first, second, injection, self._hcx_name
                    )
                block_output = first
            return torch.ops.vllm.qwen38_sm70_hcx_combine(
                hidden_states, block_output, injection, self._hcx_name
            )
        block_output = self._reduce_partial(block_output, hidden_states.shape[0])
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


_PARTIAL_MODULES: dict[str, "GatedResidual"] = {}


def _hcx_combine_and_mix(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    module = _PARTIAL_MODULES[name]
    runtime = getattr(module, "_hcx", None)
    oproj = getattr(module, "_hcx_oproj", None)
    block_output, secondary = module._partial_pair(block_output, hidden_states.shape[0])
    rows = block_output.shape[0]
    batch_m = _module_hcx_batch_m(module)
    ar_prepushed = runtime.consume_w2_prepushed() if runtime is not None else False
    if runtime is not None and 0 < rows <= batch_m:
        packed_1hop = getattr(module, "_hcx_1hop", None)
        if packed_1hop is not None:
            return runtime.run_1hop(
                block_output,
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
                packed_1hop,
                None if oproj is None else oproj[1:],
                secondary=secondary,
                ar_prepushed=bool(ar_prepushed and oproj is None and secondary is None),
            )
        # One launch; the kernel walks 8-row groups for concurrent batches.
        diagnostic = (
            {"snapshot_name": name} if getattr(runtime, "diagnostic", False) else {}
        )
        return runtime.run(
            block_output,
            hidden_states,
            injection,
            module.hc_norm.weight,
            module.config.rms_norm_eps,
            module._hcx_down,
            module._hcx_up,
            None if oproj is None else oproj[1:],
            secondary=secondary,
            **diagnostic,
        )
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            combined = comm.allreduce_combine_norm(
                block_output.contiguous(),
                None if secondary is None else secondary.contiguous(),
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
            )
            if combined is not None:
                hidden, xn = combined
                block, inj = module._project(xn)
                assert inj is not None
                return hidden, block.contiguous(), inj.contiguous()
    from vllm.distributed import tensor_model_parallel_all_reduce

    if oproj is not None and block_output.shape[0] <= batch_m:
        # Deferred projection: the block output carries the contiguous o-proj input.
        layer, k = oproj[0], oproj[1]
        ox = block_output.reshape(-1)[: block_output.shape[0] * k].view(-1, k)
        block_output, _ = layer(ox.contiguous())
    reduced = block_output
    if block_output.shape[0] <= batch_m or can_defer_ll_allreduce(
        block_output.shape[0], batch_m
    ):
        if secondary is not None:
            from vllm.distributed import tensor_model_parallel_all_reduce_sum2

            reduced = tensor_model_parallel_all_reduce_sum2(block_output, secondary)
        else:
            reduced = tensor_model_parallel_all_reduce(block_output)
    hidden, block, inj = module._combine_and_mix_reduced(
        hidden_states, reduced, injection
    )
    assert inj is not None
    # Match the fake's contiguous outputs. The original large-M injection
    # is a view of the padded 336-column projection, with row stride 336.
    return hidden.contiguous(), block.contiguous(), inj.contiguous()


def _hcx_combine_and_mix_fake(hidden_states, block_output, injection, name):
    m = hidden_states.shape[0]
    return (
        torch.empty_like(hidden_states),
        block_output.new_empty((m, block_output.shape[1])),
        injection.new_empty((m, injection.shape[1])),
    )


def _hcx_combine(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> torch.Tensor:
    # Keep the M-dependent TP reduction opaque to range compilation. The
    # prefill trace can contain already-reduced payloads, whereas the same
    # compiled range executes un-reduced small verification batches.
    module = _PARTIAL_MODULES[name]
    first, second = module._partial_pair(block_output, hidden_states.shape[0])
    rows = first.shape[0]
    batch_m = _module_hcx_batch_m(module)
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            out = comm.allreduce_combine(
                first.contiguous(),
                None if second is None else second.contiguous(),
                hidden_states,
                injection,
            )
            if out is not None:
                return out
    reduced = module._reduce_partial(block_output, hidden_states.shape[0])
    return hc_combine(hidden_states, reduced, injection, module.hc_count)


def _hcx_final_mix(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    module = _PARTIAL_MODULES[name]
    runtime = getattr(module, "_hcx", None)
    first, second = module._partial_pair(block_output, hidden_states.shape[0])
    rows = first.shape[0]
    batch_m = _module_hcx_batch_m(module)
    ar_prepushed = runtime.consume_w2_prepushed() if runtime is not None else False
    if runtime is not None and 0 < rows <= batch_m:
        packed_1hop = getattr(module, "_hcx_1hop", None)
        if packed_1hop is not None:
            hidden, block, _ = runtime.run_1hop(
                first,
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
                packed_1hop,
                None,
                secondary=second,
                ar_prepushed=bool(ar_prepushed and second is None),
            )
            return hidden, block
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            combined = comm.allreduce_combine_norm(
                first.contiguous(),
                None if second is None else second.contiguous(),
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
            )
            if combined is not None:
                hidden, xn = combined
                block, _ = module._project(xn)
                return hidden, block.contiguous()
    reduced = module._reduce_partial(block_output, hidden_states.shape[0])
    hidden, block, _ = module._combine_and_mix_reduced(
        hidden_states, reduced, injection
    )
    return hidden.contiguous(), block.contiguous()


def _hcx_combine_and_mix_pair(
    hidden_states: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    module = _PARTIAL_MODULES[name]
    runtime = getattr(module, "_hcx", None)
    rows = first.shape[0]
    batch_m = _module_hcx_batch_m(module)
    if runtime is not None:
        runtime.consume_w2_prepushed()
    if runtime is not None and 0 < rows <= batch_m:
        packed_1hop = getattr(module, "_hcx_1hop", None)
        if packed_1hop is not None:
            return runtime.run_1hop(
                first,
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
                packed_1hop,
                None,
                secondary=second,
            )
        diagnostic = (
            {"snapshot_name": name} if getattr(runtime, "diagnostic", False) else {}
        )
        return runtime.run(
            first,
            hidden_states,
            injection,
            module.hc_norm.weight,
            module.config.rms_norm_eps,
            module._hcx_down,
            module._hcx_up,
            None,
            secondary=second,
            **diagnostic,
        )
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            combined = comm.allreduce_combine_norm(
                first.contiguous(),
                second.contiguous(),
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
            )
            if combined is not None:
                hidden, xn = combined
                block, inj = module._project(xn)
                assert inj is not None
                return hidden, block.contiguous(), inj.contiguous()
    from vllm.distributed import tensor_model_parallel_all_reduce_sum2

    reduced = tensor_model_parallel_all_reduce_sum2(first, second)
    hidden, block, inj = module._combine_and_mix_reduced(
        hidden_states, reduced, injection
    )
    assert inj is not None
    return hidden.contiguous(), block.contiguous(), inj.contiguous()


def _hcx_combine_and_mix_pair_fake(hidden_states, first, second, injection, name):
    m = hidden_states.shape[0]
    return (
        torch.empty_like(hidden_states),
        first.new_empty((m, first.shape[1])),
        injection.new_empty((m, injection.shape[1])),
    )


def _hcx_combine_pair(
    hidden_states: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> torch.Tensor:
    module = _PARTIAL_MODULES[name]
    rows = first.shape[0]
    batch_m = _module_hcx_batch_m(module)
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            out = comm.allreduce_combine(
                first.contiguous(),
                second.contiguous(),
                hidden_states,
                injection,
            )
            if out is not None:
                return out
    from vllm.distributed import tensor_model_parallel_all_reduce_sum2

    reduced = tensor_model_parallel_all_reduce_sum2(first, second)
    return hc_combine(hidden_states, reduced, injection, module.hc_count)


def _hcx_final_mix_pair(
    hidden_states: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    injection: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    module = _PARTIAL_MODULES[name]
    runtime = getattr(module, "_hcx", None)
    rows = first.shape[0]
    batch_m = _module_hcx_batch_m(module)
    if runtime is not None:
        runtime.consume_w2_prepushed()
    if runtime is not None and 0 < rows <= batch_m:
        packed_1hop = getattr(module, "_hcx_1hop", None)
        if packed_1hop is not None:
            hidden, block, _ = runtime.run_1hop(
                first,
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
                packed_1hop,
                None,
                secondary=second,
            )
            return hidden, block
    if 0 < rows <= batch_m or can_defer_ll_allreduce(rows, batch_m):
        comm = get_ll_allreduce_comm()
        if comm is not None:
            combined = comm.allreduce_combine_norm(
                first.contiguous(),
                second.contiguous(),
                hidden_states,
                injection,
                module.hc_norm.weight,
                module.config.rms_norm_eps,
            )
            if combined is not None:
                hidden, xn = combined
                block, _ = module._project(xn)
                return hidden, block.contiguous()
    from vllm.distributed import tensor_model_parallel_all_reduce_sum2

    reduced = tensor_model_parallel_all_reduce_sum2(first, second)
    hidden, block, _ = module._combine_and_mix_reduced(
        hidden_states, reduced, injection
    )
    return hidden.contiguous(), block.contiguous()


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_final_mix",
    op_func=_hcx_final_mix,
    fake_impl=lambda hidden_states, block_output, injection, name: (
        torch.empty_like(hidden_states),
        block_output.new_empty((hidden_states.shape[0], block_output.shape[1])),
    ),
)


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_final_mix_pair",
    op_func=_hcx_final_mix_pair,
    fake_impl=lambda hidden_states, first, second, injection, name: (
        torch.empty_like(hidden_states),
        first.new_empty((hidden_states.shape[0], first.shape[1])),
    ),
)


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_combine",
    op_func=_hcx_combine,
    fake_impl=lambda hidden_states, block_output, injection, name: torch.empty_like(
        hidden_states
    ),
)


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_combine_pair",
    op_func=_hcx_combine_pair,
    fake_impl=lambda hidden_states, first, second, injection, name: torch.empty_like(
        hidden_states
    ),
)


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_combine_and_mix",
    op_func=_hcx_combine_and_mix,
    fake_impl=_hcx_combine_and_mix_fake,
)


direct_register_custom_op(
    op_name="qwen38_sm70_hcx_combine_and_mix_pair",
    op_func=_hcx_combine_and_mix_pair,
    fake_impl=_hcx_combine_and_mix_pair_fake,
)

__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
