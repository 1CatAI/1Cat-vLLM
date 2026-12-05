# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 FP8 MoE method backed by TurboMind batched GEMM kernels."""

import os
from dataclasses import replace

import torch
from torch.nn import Parameter

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config.sm70_moe import Sm70MoEFormatConfig, capture_sm70_moe_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoeWeightScaleSupported,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.sm70.diagnostics import (
    fp8_stage_reference,
    report_stage_compare,
)
from vllm.model_executor.layers.fused_moe.sm70.method import Sm70MoEMethodBase
from vllm.model_executor.layers.fused_moe.sm70.single_token import execute_single_token
from vllm.model_executor.layers.fused_moe.sm70.stages import execute_routed
from vllm.model_executor.layers.fused_moe.sm70.workspace import Fp8MoEWorkspace
from vllm.model_executor.layers.quantization.sm70_moe_router import (
    select_sm70_quantized_moe_route,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    process_fp8_input_tensor_strategy_moe,
    process_fp8_weight_tensor_strategy_moe,
)
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)

_DEFAULT_PERSISTENT_MAX_TOKENS = 32
_COMPACT_DECOMPOSED_PLAN = replace(
    select_sm70_quantized_moe_route(batched_enabled=True, num_tokens=1, total_slots=1),
    zero_output_before_reduce=True,
)


def _log_runtime_route_once(message: str, *args) -> None:
    if torch.compiler.is_compiling():
        return
    logger.info_once(message, *args)


def _single_token_weighted_reduce_enabled(
    policy: Sm70MoEFormatConfig | None = None,
) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool(policy.single_token_reduce == "weighted") and hasattr(
        torch.ops._C, "awq_moe_single_token_weighted_reduce_out"
    )


def _single_token_indexed_w13_enabled(
    policy: Sm70MoEFormatConfig | None = None,
) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool("indexed" in (policy.single_token_w13 or ())) and hasattr(
        torch.ops._C, "fp8_moe_single_token_indexed_dense_w13_sm70_out"
    )


def _single_token_compact_w13_enabled(
    policy: Sm70MoEFormatConfig | None = None,
) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool("compact" in (policy.single_token_w13 or ())) and hasattr(
        torch.ops._C, "fp8_moe_single_token_compact_dense_w13_sm70_out"
    )


def _legacy_single_token_compact_enabled(
    policy: Sm70MoEFormatConfig | None = None,
) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool(policy.legacy_compact) and hasattr(
        torch.ops._C, "fp8_moe_single_token_sm70_out"
    )


def _permute_with_scratch_enabled(policy: Sm70MoEFormatConfig | None = None) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool(policy.permute_scratch) and hasattr(
        torch.ops._moe_C, "moe_permute_with_scratch"
    )


def _single_token_indexed_w2_enabled(policy: Sm70MoEFormatConfig | None = None) -> bool:
    policy = policy if policy is not None else capture_sm70_moe_config("fp8")
    return bool(policy.single_token_w2 == "indexed") and hasattr(
        torch.ops._C, "fp8_moe_single_token_indexed_dense_stage_sm70_out"
    )


class Fp8SM70MoEMethod(Sm70MoEMethodBase):
    """SM70 FP8 MoE path backed by TurboMind kernels.

    The default production lane is native batched FP8 MoE. Extra decode
    shortcuts are wired here but remain independently gated until their FP8
    numeric and model-level quality evidence is accepted.
    """

    def __init__(self, quant_config, layer: RoutedExperts):
        super().__init__(layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        self.weight_scale_name = (
            "weight_scale_inv" if self.block_quant else "weight_scale"
        )
        if not self.block_quant:
            raise ValueError("Fp8SM70MoEMethod requires block-wise FP8 weights.")
        if tuple(self.weight_block_size) != (128, 128):
            raise ValueError(
                "Fp8SM70MoEMethod only supports FP8 block size [128, 128]."
            )
        if self.moe.has_bias:
            raise NotImplementedError("SM70 FP8 MoE does not support bias yet.")
        self.group_size = 128
        self._initialize_sm70_policy("fp8", layer, logger)
        self.use_batched_w13_per_expert_dispatch = self.sm70_moe_policy.w13_per_expert
        self.use_batched_w2_per_expert_dispatch = self.sm70_moe_policy.w2_per_expert
        self.use_permute_with_scratch = _permute_with_scratch_enabled(
            self.sm70_moe_policy
        )
        diagnostics = self.sm70_moe_policy.diagnostics
        self.compact_compare_reference = diagnostics.compact_compare
        self.compact_compare_max_reports = diagnostics.compact_compare_reports or 0
        self.compact_exact_layout = bool(self.sm70_moe_policy.compact_exact_layout)
        self.compact_native_unpermute = self.sm70_moe_policy.compact_native_unpermute
        self.compact_decomposed = self.sm70_moe_policy.compact_decomposed
        self._compact_compare_reports = 0
        if diagnostics.strict_compare_fail:
            logger.warning_once(
                "VLLM_SM70_FP8_MOE_COMPACT_STRICT_COMPARE_FAIL is a no-op "
                "in latest vLLM. The old FP8 compact/router/gated MoE family "
                "is paused for quality risk; latest SM70 FP8 MoE uses the "
                "safe dense-stage/active-expert route unless an accepted "
                "replacement passes the numeric and model-level gates."
            )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.weight_block_size = self.weight_block_size

        params_dtype = torch.float8_e4m3fn
        block_n, block_k = self.weight_block_size

        w13_weight = Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_scale = Parameter(
            torch.ones(
                num_experts,
                2 * ((intermediate_size_per_partition + block_n - 1) // block_n),
                (hidden_size + block_k - 1) // block_k,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        w2_scale = Parameter(
            torch.ones(
                num_experts,
                (hidden_size + block_n - 1) // block_n,
                (intermediate_size_per_partition + block_k - 1) // block_k,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale_inv", w13_scale)
        layer.register_parameter("w2_weight_scale_inv", w2_scale)
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        )
        set_weight_attrs(w13_scale, extra_weight_attrs)
        set_weight_attrs(w2_scale, extra_weight_attrs)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_scale = layer.w13_weight_scale_inv.float()
        w2_scale = layer.w2_weight_scale_inv.float()

        if self.quant_config.activation_scheme == "static":
            w13_input_scale, w2_input_scale = process_fp8_input_tensor_strategy_moe(
                layer.w13_input_scale, layer.w2_input_scale
            )
            layer.w13_input_scale = w13_input_scale
            layer.w2_input_scale = w2_input_scale

        if not self.block_quant:
            shard_size = layer.intermediate_size_per_partition
            w13, w13_scale = process_fp8_weight_tensor_strategy_moe(
                w13, w13_scale, shard_size, layer.local_num_experts
            )

        num_experts = int(w13.shape[0])
        w13_n = int(w13.shape[1])
        w13_k = int(w13.shape[2])
        w2_n = int(w2.shape[1])
        w2_k = int(w2.shape[2])
        if (
            self.block_quant
            and os.environ.get("VLLM_SM70_FP8_SKINNY_MOE", "1") != "0"
            and not envs.VLLM_BATCH_INVARIANT
            and getattr(layer, "expert_map", None) is None
            and not getattr(layer, "apply_router_weight_on_input", False)
            and w13_n == 2 * w2_k
            and w2_n == w13_k
            and w2_k % 128 == 0
            and w13_k % 128 == 0
            and tuple(w13_scale.shape) == (num_experts, w13_n // 128, w13_k // 128)
            and tuple(w2_scale.shape) == (num_experts, w2_n // 128, w2_k // 128)
            and hasattr(torch.ops._C, "fp8_moe_qpn8_prepack_sm70")
            and hasattr(torch.ops._C, "skinny_moe_qpn_prefill_sm70")
            and bool(torch.isfinite(w13_scale).all())
            and bool(torch.isfinite(w2_scale).all())
            and float(w13_scale.abs().max().item()) * 256.0 < 65504.0
            and float(w2_scale.abs().max().item()) * 256.0 < 65504.0
        ):
            w13_qpn8 = torch.ops._C.fp8_moe_qpn8_prepack_sm70(
                w13.contiguous().view(torch.uint8)
            )
            w2_qpn8 = torch.ops._C.fp8_moe_qpn8_prepack_sm70(
                w2.contiguous().view(torch.uint8)
            )
            layer.w13_qpn8_codes = Parameter(w13_qpn8, requires_grad=False)
            layer.w2_qpn8_codes = Parameter(w2_qpn8, requires_grad=False)
            layer.w13_qpn8_scales_h = Parameter(
                (w13_scale * 256.0).clamp(-65504.0, 65504.0).half().contiguous(),
                requires_grad=False,
            )
            layer.w2_qpn8_scales_h = Parameter(
                (w2_scale * 256.0).clamp(-65504.0, 65504.0).half().contiguous(),
                requires_grad=False,
            )
            layer.w13_qpn8_dummy_g = Parameter(
                torch.ones((num_experts,), dtype=torch.float32, device=w13.device),
                requires_grad=False,
            )
            layer.w2_qpn8_dummy_g = Parameter(
                torch.ones((num_experts,), dtype=torch.float32, device=w2.device),
                requires_grad=False,
            )
            layer.sm70_num_experts = num_experts
            layer.sm70_hidden_logical_size = w2_n
            layer.sm70_intermediate_size = w2_k
            layer._sm70_fp8_skinny_ready = True
            del layer.w13_weight, layer.w2_weight
            del layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
            logger.info_once(
                "SM70 FP8 Skinny QPN8 MoE path enabled "
                "(%d experts, inter=%d, hidden=%d).",
                num_experts,
                w2_k,
                w2_n,
            )
            return

        (
            (w13_tm_weights, w13_tm_scales, w13_meta),
            (w2_tm_weights, w2_tm_scales, w2_meta),
        ) = self.weight_codec.prepare_weights(
            (w13, w13_scale), (w2, w2_scale), self.group_size
        )

        layer.w13_tm_weight = Parameter(
            torch.stack(w13_tm_weights), requires_grad=False
        )
        layer.w13_tm_scales = Parameter(torch.stack(w13_tm_scales), requires_grad=False)
        layer.w13_tm_meta = Parameter(torch.stack(w13_meta), requires_grad=False)
        layer.w2_tm_weight = Parameter(torch.stack(w2_tm_weights), requires_grad=False)
        layer.w2_tm_scales = Parameter(torch.stack(w2_tm_scales), requires_grad=False)
        layer.w2_tm_meta = Parameter(torch.stack(w2_meta), requires_grad=False)

        w13_k_ld, w13_q_ld = int(w13_meta[0][0].item()), int(w13_meta[0][1].item())
        w2_k_ld, w2_q_ld = int(w2_meta[0][0].item()), int(w2_meta[0][1].item())
        w13_ptrs = self.native_ops.awq_moe_build_strided_ptrs(
            layer.w13_tm_weight,
            layer.w13_tm_scales,
            w13_k_ld,
            w13_q_ld,
            num_experts,
        )
        w2_ptrs = self.native_ops.awq_moe_build_strided_ptrs(
            layer.w2_tm_weight,
            layer.w2_tm_scales,
            w2_k_ld,
            w2_q_ld,
            num_experts,
        )
        layer.w13_strided_ptrs_w = Parameter(w13_ptrs[0], requires_grad=False)
        layer.w13_strided_ptrs_s = Parameter(w13_ptrs[1], requires_grad=False)
        layer.w2_strided_ptrs_w = Parameter(w2_ptrs[0], requires_grad=False)
        layer.w2_strided_ptrs_s = Parameter(w2_ptrs[1], requires_grad=False)
        ptr_row_bytes = int(layer.w13_strided_ptrs_w.numel() // num_experts)
        layer.sm70_ptr_row_bytes = ptr_row_bytes
        layer.w13_strided_ptrs_w_rows = layer.w13_strided_ptrs_w.view(
            num_experts, ptr_row_bytes
        )
        layer.w13_strided_ptrs_s_rows = layer.w13_strided_ptrs_s.view(
            num_experts, ptr_row_bytes
        )
        layer.w2_strided_ptrs_w_rows = layer.w2_strided_ptrs_w.view(
            num_experts, ptr_row_bytes
        )
        layer.w2_strided_ptrs_s_rows = layer.w2_strided_ptrs_s.view(
            num_experts, ptr_row_bytes
        )

        layer.sm70_num_experts = num_experts
        layer.sm70_hidden_logical_size = int(w2.shape[1])
        layer.sm70_w13_k_dim = int(layer.w13_tm_weight.shape[1])
        layer.sm70_w13_n_dim = int(layer.w13_tm_weight.shape[2])
        layer.sm70_w2_k_dim = int(layer.w2_tm_weight.shape[1])
        layer.sm70_w2_n_dim = int(layer.w2_tm_weight.shape[2])
        layer.sm70_intermediate_size = layer.sm70_w2_k_dim
        layer.sm70_fp8_moe_batched_gemm = self.use_batched_gemm
        layer.sm70_fp8_moe_batched_w13_per_expert_dispatch = (
            self.use_batched_w13_per_expert_dispatch
        )
        layer.sm70_fp8_moe_batched_w2_per_expert_dispatch = (
            self.use_batched_w2_per_expert_dispatch
        )
        layer.sm70_fp8_moe_permute_with_scratch = self.use_permute_with_scratch

        self._allocate_buffers(layer)
        del layer.w13_weight, layer.w2_weight
        del layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
        logger.info_once(
            "SM70 FP8 MoE TurboMind %s path enabled (%d experts).",
            "batched" if self.use_batched_gemm else "per-expert dense",
            num_experts,
        )

    @eager_break_during_capture
    def _dense_moe_gemm_out(
        self,
        out: torch.Tensor,
        sorted_input: torch.Tensor,
        expert_offsets64: torch.Tensor,
        tm_weight: torch.Tensor,
        tm_scales: torch.Tensor,
        meta: torch.Tensor,
    ) -> None:
        offsets = expert_offsets64.detach().cpu().tolist()
        for expert_id in range(len(offsets) - 1):
            start = offsets[expert_id]
            end = offsets[expert_id + 1]
            if start == end:
                continue
            self.native_ops.fp8_gemm_sm70_out_meta(
                out[start:end],
                sorted_input[start:end],
                tm_weight[expert_id],
                tm_scales[expert_id],
                meta[expert_id],
            )

    def _allocate_buffers(self, layer: RoutedExperts) -> None:
        self.workspace = Fp8MoEWorkspace(
            self.moe.experts_per_token, self.use_permute_with_scratch
        )
        self.workspace.allocate(
            layer,
            buffer_prefix="_fp8_buf_",
            persistent_max_tokens=_DEFAULT_PERSISTENT_MAX_TOKENS,
            empty_weight_dtype=torch.float8_e4m3fn,
            empty_scale_dtype=torch.float32,
        )

    def _apply_batched_reference_for_compare(
        self, layer, x, topk_weights, topk_ids_i32, buffers, top_k
    ):
        return fp8_stage_reference(
            self.weight_codec,
            layer,
            x,
            topk_weights,
            topk_ids_i32,
            buffers,
            self.group_size,
            compact=False,
        )

    def _apply_compact_reference_for_compare(
        self, layer, x, topk_weights, topk_ids_i32, buffers, top_k
    ):
        return fp8_stage_reference(
            self.weight_codec,
            layer,
            x,
            topk_weights,
            topk_ids_i32,
            buffers,
            self.group_size,
            compact=True,
        )

    def _maybe_report_compare(
        self, layer, prefix, reference_tensors, actual_tensors, topk_ids_i32
    ):
        if self._compact_compare_reports >= self.compact_compare_max_reports:
            return
        report_stage_compare(
            logger,
            getattr(layer, "layer_name", "<unknown>"),
            prefix,
            self._compact_compare_reports,
            reference_tensors,
            actual_tensors,
            topk_ids_i32,
        )
        self._compact_compare_reports += 1

    def _get_buffers(
        self, layer: RoutedExperts, total_slots: int, num_tokens: int
    ) -> dict[str, torch.Tensor]:
        return self.workspace.get(
            layer, total_slots, num_tokens, buffer_prefix="_fp8_buf_"
        )

    def _apply_legacy_single_token_compact(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids_i32: torch.Tensor,
        buffers: dict[str, torch.Tensor],
        top_k: int,
        output: torch.Tensor,
    ) -> torch.Tensor:
        exact_layout = self.compact_exact_layout
        _log_runtime_route_once(
            "SM70 FP8 MoE legacy single-token %s compact path enabled "
            "(top_k=%d, experts=%d).",
            "exact-layout" if exact_layout else "top-k descriptor",
            top_k,
            layer.sm70_num_experts,
        )
        reference_tensors = None
        if self.compact_compare_reference:
            reference_tensors = self._apply_batched_reference_for_compare(
                layer, x, topk_weights, topk_ids_i32, buffers, top_k
            )
        if self.compact_decomposed:
            _log_runtime_route_once(
                "SM70 FP8 MoE legacy single-token exact-layout decomposed "
                "compact path enabled (top_k=%d, experts=%d).",
                top_k,
                layer.sm70_num_experts,
            )
            self.native_ops.awq_moe_single_token_exact_layout_prepare(
                topk_ids_i32,
                x,
                buffers["permuted_input"],
                buffers["expert_offsets"],
                buffers["expert_offsets64"],
                buffers["inv_permuted_idx"],
                layer.sm70_num_experts,
            )
            return execute_routed(
                self.weight_codec,
                _COMPACT_DECOMPOSED_PLAN,
                layer,
                buffers,
                x,
                topk_weights,
                self.group_size,
                layer._fp8_buf_dense_expert_ids,
            )
        self.native_ops.fp8_moe_single_token_sm70_out(
            output,
            x,
            topk_weights,
            topk_ids_i32,
            layer.w13_strided_ptrs_w_rows,
            layer.w13_strided_ptrs_s_rows,
            layer.w2_strided_ptrs_w_rows,
            layer.w2_strided_ptrs_s_rows,
            buffers["permuted_input"],
            buffers["gate_up"],
            buffers["intermediate"],
            buffers["sorted_output"],
            buffers["sorted_weights"],
            buffers["legacy_w13_ptrs_w"],
            buffers["legacy_w13_ptrs_s"],
            buffers["legacy_w2_ptrs_w"],
            buffers["legacy_w2_ptrs_s"],
            buffers["expert_offsets"]
            if exact_layout
            else buffers["active_expert_offsets"],
            buffers["inv_permuted_idx"],
            buffers["sorted_expert_ids"],
            buffers["broadcast_input_indices"],
            buffers["empty_weight"],
            buffers["empty_scale"],
            layer.sm70_w13_k_dim,
            layer.sm70_w13_n_dim,
            layer.sm70_w2_k_dim,
            layer.sm70_w2_n_dim,
            self.group_size,
            layer.sm70_hidden_logical_size,
            False,
            False,
            False,
            False,
            False,
            exact_layout,
        )
        if self.compact_native_unpermute:
            output.zero_()
            self.native_ops.moe_unpermute(
                buffers["sorted_output"],
                topk_weights,
                buffers["inv_permuted_idx"],
                None,
                top_k,
                output,
            )
        if reference_tensors is not None:
            actual_expert_offsets = (
                buffers["expert_offsets"]
                if exact_layout
                else buffers["active_expert_offsets"]
            )
            self._maybe_report_compare(
                layer,
                "compact",
                reference_tensors,
                {
                    "permuted_input": buffers["permuted_input"],
                    "expert_offsets": actual_expert_offsets,
                    "expert_offsets64": actual_expert_offsets.to(dtype=torch.int64),
                    "inv_permuted_idx": buffers["inv_permuted_idx"],
                    "gate_up": buffers["gate_up"],
                    "intermediate": buffers["intermediate"],
                    "sorted_output": buffers["sorted_output"],
                    "output": output,
                },
                topk_ids_i32,
            )
        return output

    def _run_fp8_skinny_chunks(
        self,
        output: torch.Tensor,
        x_c: torch.Tensor,
        ti_c: torch.Tensor,
        tw_c: torch.Tensor,
        layer: RoutedExperts,
        *,
        padded_rows: int | None = None,
        shared_out: torch.Tensor | None = None,
        shared_gate_logits: torch.Tensor | None = None,
        scale_0125: bool = False,
    ) -> None:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
            _SKINNY_PREFILL_MAX_CHUNK,
            _get_skinny_prefill_ws,
        )

        num_tokens = int(x_c.shape[0])
        hidden_dim = int(x_c.shape[1])
        top_k = int(ti_c.shape[1])
        num_experts = int(layer.sm70_num_experts)
        inter_dim = int(layer.sm70_intermediate_size)
        chunk_max = _SKINNY_PREFILL_MAX_CHUNK
        final_rows = padded_rows if padded_rows is not None else num_tokens

        for start in range(0, num_tokens, chunk_max):
            end = min(start + chunk_max, num_tokens)
            out_end = final_rows if end == num_tokens else end
            m = end - start
            s = m * top_k
            ws = _get_skinny_prefill_ws(
                x_c.device, m, s, num_experts, inter_dim, hidden_dim
            )
            torch.ops._C.skinny_moe_qpn_prefill_sm70(
                output[start:out_end],
                x_c[start:end],
                ti_c[start:end],
                tw_c[start:end],
                layer.w13_qpn8_codes,
                layer.w13_qpn8_scales_h,
                layer.w13_qpn8_dummy_g,
                layer.w2_qpn8_codes,
                layer.w2_qpn8_scales_h,
                layer.w2_qpn8_dummy_g,
                ws["counts"],
                ws["offsets"],
                ws["cursors"],
                ws["sorted_tok"],
                ws["sorted_wt"],
                ws["tile_exp"],
                ws["tile_start"],
                ws["tile_count"],
                ws["num_tiles"],
                ws["act_flat"][: s * inter_dim].view(s, inter_dim),
                ws["accum_f32"],
                2,
                shared_out[start:end] if shared_out is not None else None,
                (
                    shared_gate_logits[start:end]
                    if shared_gate_logits is not None
                    else None
                ),
                scale_0125,
            )

    def _apply_fp8_skinny(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
            _SKINNY_PREFILL_MIN_M,
        )

        num_tokens = int(x.shape[0])
        hidden_dim = int(x.shape[1])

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
                        x.device.index or 0, int(down_w.data_ptr())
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
            return x.new_empty((0, hidden_dim))

        x_c = x.contiguous()
        tw_c = topk_weights.float().contiguous()
        ti_c = topk_ids.contiguous()

        if (
            shared_experts is not None
            and num_tokens >= _SKINNY_PREFILL_MIN_M
            and x_c.dtype == torch.float16
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        ):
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
                        x_c.device.index or 0, int(down_w.data_ptr())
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
                and sh.device == x_c.device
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
            if shared_ok:
                assert runner is not None and isinstance(sh, torch.Tensor)
                # Case A: TP4 HC sequence-parallel direct-to-RS-IPC fused shared+routed
                if num_tokens >= 320 and getattr(
                    layer, "_hc_prefill_peer_consumer", False
                ):
                    from vllm._sm70_flashnext_prefill_ops import (
                        has_sm70_flashnext_prefill_ops,
                    )
                    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
                        hc_prefill_sequence_parallel_active,
                    )
                    from vllm.runtime_resources import current_runtime_resources

                    resources = current_runtime_resources()
                    owner = (
                        resources.get("hc_prefill_peer")
                        if resources is not None
                        else None
                    )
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
                            self._run_fp8_skinny_chunks(
                                ipc_view,
                                x_c,
                                ti_c,
                                tw_c,
                                layer,
                                padded_rows=padded_rows,
                                shared_out=sh,
                                shared_gate_logits=pending_gl,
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
                                "SM70 skinny FP8 prefill MoE direct-to-RS-IPC "
                                "(fused shared*sigmoid(gate)+routed*0.125f) enabled."
                            )
                            return out

                # Case B: TP1/TP2 fused shared*sigmoid(gate)+routed in epilogue
                if getattr(runner, "output_transform", None) is None and not getattr(
                    runner, "_sm70_compiled_graph_keeps_shared_add", False
                ):
                    from vllm._sm70_flashnext_prefill_ops import (
                        has_sm70_flashnext_prefill_ops,
                    )

                    if shared_mlp is not None and has_sm70_flashnext_prefill_ops():
                        shared_mlp._fn_defer_gate_to_moe = True
                    out = x_c.new_empty((num_tokens, hidden_dim))
                    self._run_fp8_skinny_chunks(
                        out,
                        x_c,
                        ti_c,
                        tw_c,
                        layer,
                        shared_out=sh,
                        shared_gate_logits=pending_gl,
                        scale_0125=False,
                    )
                    pending_gl_consumed = True
                    runner._sm70_shared_fused_in_routed_ptr = int(out.data_ptr())
                    logger.info_once(
                        "SM70 skinny FP8 prefill MoE fused "
                        "shared*sigmoid(gate)+routed enabled."
                    )
                    return out

        _flush_pending_shared_gate()
        output = x_c.new_empty((num_tokens, hidden_dim))
        self._run_fp8_skinny_chunks(output, x_c, ti_c, tw_c, layer)
        return output

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts_input
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "SM70 FP8 MoE does not support apply_router_weight_on_input yet."
            )

        if getattr(layer, "_sm70_fp8_skinny_ready", False):
            return self._apply_fp8_skinny(
                layer, x, topk_weights, topk_ids, shared_experts
            )

        num_tokens = x.shape[0]
        top_k = topk_ids.shape[1]
        total_slots = num_tokens * top_k
        buffers = self._get_buffers(layer, total_slots, num_tokens)
        output = buffers["output"]
        output.zero_()
        if total_slots == 0:
            return output

        topk_ids_i32 = buffers["topk_ids"]
        topk_ids_i32.copy_(topk_ids, non_blocking=True)
        if (
            num_tokens == 1
            and layer.sm70_fp8_moe_batched_gemm
            and self.legacy_single_token
        ):
            return self._apply_legacy_single_token_compact(
                layer, x, topk_weights, topk_ids_i32, buffers, top_k, output
            )
        if num_tokens == 1 and not layer.sm70_fp8_moe_batched_gemm:
            plan = self.single_token_plan
            return execute_single_token(
                self.weight_codec,
                plan,
                layer,
                x,
                topk_weights,
                topk_ids_i32,
                buffers,
                self.group_size,
            )
        if layer.sm70_fp8_moe_permute_with_scratch:
            buffers["permuted_idx"].fill_(total_slots)
            self.native_ops.moe_permute_with_scratch(
                x,
                topk_ids_i32,
                buffers["token_expert_indices"],
                layer.expert_map,
                layer.global_num_experts,
                layer.local_num_experts,
                top_k,
                buffers["permuted_input"],
                buffers["expert_offsets64"],
                buffers["inv_permuted_idx"],
                buffers["permuted_idx"],
                buffers["sort_workspace"],
                buffers["permuted_experts_id"],
                buffers["sorted_row_idx"],
                buffers["topk_ids_for_sort"],
            )
        else:
            self.native_ops.moe_permute(
                x,
                topk_ids_i32,
                buffers["token_expert_indices"],
                layer.expert_map,
                layer.global_num_experts,
                layer.local_num_experts,
                top_k,
                buffers["permuted_input"],
                buffers["expert_offsets64"],
                buffers["inv_permuted_idx"],
                buffers["permuted_idx"],
            )
        buffers["expert_offsets"].copy_(buffers["expert_offsets64"], non_blocking=True)

        route_plan = select_sm70_quantized_moe_route(
            batched_enabled=layer.sm70_fp8_moe_batched_gemm,
            num_tokens=num_tokens,
            total_slots=total_slots,
            w13_per_expert_dispatch=(
                layer.sm70_fp8_moe_batched_w13_per_expert_dispatch
            ),
            w2_per_expert_dispatch=(layer.sm70_fp8_moe_batched_w2_per_expert_dispatch),
        )

        output = execute_routed(
            self.weight_codec,
            route_plan,
            layer,
            buffers,
            x,
            topk_weights,
            self.group_size,
            layer._fp8_buf_dense_expert_ids,
        )
        if (
            num_tokens == 1
            and layer.sm70_fp8_moe_batched_gemm
            and self.compact_compare_reference
            and hasattr(torch.ops._C, "awq_moe_single_token_exact_layout_prepare")
        ):
            reference_tensors = self._apply_compact_reference_for_compare(
                layer, x, topk_weights, topk_ids_i32, buffers, top_k
            )
            self._maybe_report_compare(
                layer,
                "noncompact",
                reference_tensors,
                {
                    "permuted_input": buffers["permuted_input"],
                    "expert_offsets": buffers["expert_offsets"],
                    "expert_offsets64": buffers["expert_offsets64"],
                    "inv_permuted_idx": buffers["inv_permuted_idx"],
                    "gate_up": buffers["gate_up"],
                    "intermediate": buffers["intermediate"],
                    "sorted_output": buffers["sorted_output"],
                    "output": output,
                },
                topk_ids_i32,
            )
        return output

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, x, router_logits, input_ids
        raise NotImplementedError("SM70 FP8 MoE base path is not monolithic.")
