# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared SM70 MoE buffer lifecycle; format-specific stages migrate separately."""

import torch

from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.custom_all_reduce import (
    custom_ar_ipc_safe_allocation,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.utils.sm70_layer_workspaces import (
    LayerWorkspaceView,
    workspace_pool,
)

_fp8_moe_decode_scratch_workspaces: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}


class Fp8MoEWorkspace:
    """Persistent and overflow buffers shared independently of weight encoding.

    Legacy attributes stay on the layer, so graph addresses and patches keep
    their original owner. FP8 is the first consumer; stage kernels, compare
    and other formats are migrated in subsequent review scopes.
    """

    def __init__(self, top_k: int, use_permute_with_scratch: bool):
        self.top_k = top_k
        self.use_permute_with_scratch = use_permute_with_scratch

    @staticmethod
    def _build_shared_scratch(
        *,
        device: torch.device,
        persistent_tokens: int,
        max_slots: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        w13_n_dim: int,
        num_experts: int,
        sort_workspace_size: int,
    ) -> dict[str, torch.Tensor]:
        return {
            "permuted_input": torch.empty(
                max_slots, hidden_size, dtype=torch.float16, device=device
            ),
            "intermediate": torch.empty(
                max_slots, intermediate_size, dtype=torch.float16, device=device
            ),
            "gate_up": torch.empty(
                max_slots, w13_n_dim, dtype=torch.float16, device=device
            ),
            "sorted_output": torch.empty(
                max_slots, hidden_size, dtype=torch.float16, device=device
            ),
            "expert_offsets": torch.empty(
                num_experts + 1, dtype=torch.int32, device=device
            ),
            "expert_offsets64": torch.empty(
                num_experts + 1, dtype=torch.int64, device=device
            ),
            "inv_permuted_idx": torch.empty(
                persistent_tokens, top_k, dtype=torch.int32, device=device
            ),
            "topk_ids": torch.empty(
                persistent_tokens, top_k, dtype=torch.int32, device=device
            ),
            "token_expert_indices": torch.arange(
                max_slots, dtype=torch.int32, device=device
            ).view(persistent_tokens, top_k),
            "permuted_idx": torch.empty(max_slots, dtype=torch.int32, device=device),
            "sorted_expert_ids": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "sort_workspace": torch.empty(
                sort_workspace_size, dtype=torch.int8, device=device
            ),
            "permuted_experts_id": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "sorted_row_idx": torch.empty(max_slots, dtype=torch.int32, device=device),
            "topk_ids_for_sort": torch.empty(
                max_slots, dtype=torch.int32, device=device
            ),
            "active_expert_offsets": torch.arange(
                max_slots + 1, dtype=torch.int32, device=device
            ),
            "sorted_weights": torch.empty(top_k, dtype=torch.float32, device=device),
            "broadcast_input_indices": torch.empty(
                top_k, dtype=torch.int32, device=device
            ),
            "dense_expert_ids": torch.arange(
                num_experts, dtype=torch.int32, device=device
            ),
        }

    def allocate(
        self,
        layer: RoutedExperts,
        *,
        buffer_prefix: str,
        persistent_max_tokens: int,
        empty_weight_dtype: torch.dtype,
        empty_scale_dtype: torch.dtype,
    ) -> None:
        buffers = LayerWorkspaceView(layer, buffer_prefix)
        device = layer.w13_tm_weight.device
        top_k = self.top_k
        persistent_tokens = persistent_max_tokens
        max_slots = persistent_tokens * top_k
        hidden_size = layer.sm70_hidden_logical_size
        num_experts = layer.sm70_num_experts
        buffers.max_tokens = persistent_tokens
        buffers.max_slots = max_slots
        buffers.top_k = top_k
        # Graph capture reuses this resident buffer as the routed input of the
        # captured custom all_reduce_sum2, which must be CUDA-IPC exportable.
        with custom_ar_ipc_safe_allocation():
            buffers.output = torch.empty(
                persistent_tokens, hidden_size, dtype=torch.float16, device=device
            )
        if self.use_permute_with_scratch:
            sort_workspace_size = torch.ops._moe_C.moe_permute_sort_workspace_size(
                max_slots, layer.global_num_experts
            )
        else:
            sort_workspace_size = 0

        config = get_current_vllm_config_or_none()
        share_scratch = device.type == "cuda" and (
            config is None or not config.parallel_config.use_ubatching
        )
        if share_scratch:
            device_index = device.index
            if device_index is None:
                device_index = torch.accelerator.current_device_index()
            pool = workspace_pool(
                "fp8_moe_decode_scratch", _fp8_moe_decode_scratch_workspaces
            )
            key = (
                device_index,
                persistent_tokens,
                top_k,
                num_experts,
                hidden_size,
                int(layer.sm70_intermediate_size),
                int(layer.sm70_w13_n_dim),
                int(sort_workspace_size),
            )
            scratch = pool.get(key)
            if scratch is None:
                scratch = self._build_shared_scratch(
                    device=device,
                    persistent_tokens=persistent_tokens,
                    max_slots=max_slots,
                    top_k=top_k,
                    hidden_size=hidden_size,
                    intermediate_size=int(layer.sm70_intermediate_size),
                    w13_n_dim=int(layer.sm70_w13_n_dim),
                    num_experts=num_experts,
                    sort_workspace_size=int(sort_workspace_size),
                )
                pool[key] = scratch
        else:
            scratch = self._build_shared_scratch(
                device=device,
                persistent_tokens=persistent_tokens,
                max_slots=max_slots,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=int(layer.sm70_intermediate_size),
                w13_n_dim=int(layer.sm70_w13_n_dim),
                num_experts=num_experts,
                sort_workspace_size=int(sort_workspace_size),
            )
        for attr_name, tensor in scratch.items():
            setattr(buffers, attr_name, tensor)
        ptr_row_bytes = int(layer.sm70_ptr_row_bytes)
        buffers.compact_w13_ptrs_w = torch.empty(
            top_k * ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.compact_w13_ptrs_s = torch.empty(
            top_k * ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.legacy_w13_ptrs_w = torch.empty(
            top_k, ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.legacy_w13_ptrs_s = torch.empty(
            top_k, ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.legacy_w2_ptrs_w = torch.empty(
            top_k, ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.legacy_w2_ptrs_s = torch.empty(
            top_k, ptr_row_bytes, dtype=torch.uint8, device=device
        )
        buffers.empty_weight = torch.empty(0, dtype=empty_weight_dtype, device=device)
        buffers.empty_scale = torch.empty(0, dtype=empty_scale_dtype, device=device)

    def get(
        self,
        layer: RoutedExperts,
        total_slots: int,
        num_tokens: int,
        *,
        buffer_prefix: str,
    ) -> dict[str, torch.Tensor]:
        if total_slots <= getattr(
            layer, buffer_prefix + "max_slots"
        ) and num_tokens <= getattr(layer, buffer_prefix + "max_tokens"):
            return {
                "output": getattr(layer, buffer_prefix + "output")[:num_tokens],
                "permuted_input": getattr(layer, buffer_prefix + "permuted_input")[
                    :total_slots
                ],
                "intermediate": getattr(layer, buffer_prefix + "intermediate")[
                    :total_slots
                ],
                "gate_up": getattr(layer, buffer_prefix + "gate_up")[:total_slots],
                "sorted_output": getattr(layer, buffer_prefix + "sorted_output")[
                    :total_slots
                ],
                "expert_offsets": getattr(layer, buffer_prefix + "expert_offsets"),
                "expert_offsets64": getattr(layer, buffer_prefix + "expert_offsets64"),
                "inv_permuted_idx": getattr(layer, buffer_prefix + "inv_permuted_idx")[
                    :num_tokens
                ],
                "topk_ids": getattr(layer, buffer_prefix + "topk_ids")[:num_tokens],
                "token_expert_indices": getattr(
                    layer, buffer_prefix + "token_expert_indices"
                )[:num_tokens],
                "permuted_idx": getattr(layer, buffer_prefix + "permuted_idx")[
                    :total_slots
                ],
                "sorted_expert_ids": getattr(
                    layer, buffer_prefix + "sorted_expert_ids"
                )[:total_slots],
                "sort_workspace": getattr(layer, buffer_prefix + "sort_workspace"),
                "permuted_experts_id": getattr(
                    layer, buffer_prefix + "permuted_experts_id"
                )[:total_slots],
                "sorted_row_idx": getattr(layer, buffer_prefix + "sorted_row_idx")[
                    :total_slots
                ],
                "topk_ids_for_sort": getattr(
                    layer, buffer_prefix + "topk_ids_for_sort"
                )[:total_slots],
                "active_expert_offsets": (
                    getattr(layer, buffer_prefix + "active_expert_offsets")[
                        : total_slots + 1
                    ]
                ),
                "sorted_weights": getattr(layer, buffer_prefix + "sorted_weights"),
                "broadcast_input_indices": getattr(
                    layer, buffer_prefix + "broadcast_input_indices"
                ),
                "compact_w13_ptrs_w": getattr(
                    layer, buffer_prefix + "compact_w13_ptrs_w"
                ),
                "compact_w13_ptrs_s": getattr(
                    layer, buffer_prefix + "compact_w13_ptrs_s"
                ),
                "legacy_w13_ptrs_w": getattr(
                    layer, buffer_prefix + "legacy_w13_ptrs_w"
                ),
                "legacy_w13_ptrs_s": getattr(
                    layer, buffer_prefix + "legacy_w13_ptrs_s"
                ),
                "legacy_w2_ptrs_w": getattr(layer, buffer_prefix + "legacy_w2_ptrs_w"),
                "legacy_w2_ptrs_s": getattr(layer, buffer_prefix + "legacy_w2_ptrs_s"),
                "empty_weight": getattr(layer, buffer_prefix + "empty_weight"),
                "empty_scale": getattr(layer, buffer_prefix + "empty_scale"),
            }

        device = getattr(layer, buffer_prefix + "output").device
        top_k = getattr(layer, buffer_prefix + "top_k")
        hidden_size = layer.sm70_hidden_logical_size
        if self.use_permute_with_scratch:
            sort_workspace_size = torch.ops._moe_C.moe_permute_sort_workspace_size(
                total_slots, layer.global_num_experts
            )
            sort_workspace = torch.empty(
                sort_workspace_size, dtype=torch.int8, device=device
            )
            active_expert_offsets = torch.arange(
                total_slots + 1, dtype=torch.int32, device=device
            )
        else:
            sort_workspace = getattr(layer, buffer_prefix + "sort_workspace")
            active_expert_offsets = getattr(
                layer, buffer_prefix + "active_expert_offsets"
            )[: total_slots + 1]
        return {
            "output": torch.empty(
                num_tokens, hidden_size, dtype=torch.float16, device=device
            ),
            "permuted_input": torch.empty(
                total_slots, hidden_size, dtype=torch.float16, device=device
            ),
            "intermediate": torch.empty(
                total_slots,
                layer.sm70_intermediate_size,
                dtype=torch.float16,
                device=device,
            ),
            "gate_up": torch.empty(
                total_slots,
                layer.sm70_w13_n_dim,
                dtype=torch.float16,
                device=device,
            ),
            "sorted_output": torch.empty(
                total_slots, hidden_size, dtype=torch.float16, device=device
            ),
            "expert_offsets": torch.empty(
                layer.sm70_num_experts + 1, dtype=torch.int32, device=device
            ),
            "expert_offsets64": torch.empty(
                layer.sm70_num_experts + 1, dtype=torch.int64, device=device
            ),
            "inv_permuted_idx": torch.empty(
                num_tokens, top_k, dtype=torch.int32, device=device
            ),
            "topk_ids": torch.empty(
                num_tokens, top_k, dtype=torch.int32, device=device
            ),
            "token_expert_indices": torch.arange(
                total_slots, dtype=torch.int32, device=device
            ).view(num_tokens, top_k),
            "permuted_idx": torch.empty(total_slots, dtype=torch.int32, device=device),
            "sorted_expert_ids": torch.empty(
                total_slots, dtype=torch.int32, device=device
            ),
            "sort_workspace": sort_workspace,
            "permuted_experts_id": torch.empty(
                total_slots, dtype=torch.int32, device=device
            ),
            "sorted_row_idx": torch.empty(
                total_slots, dtype=torch.int32, device=device
            ),
            "topk_ids_for_sort": torch.empty(
                total_slots, dtype=torch.int32, device=device
            ),
            "active_expert_offsets": active_expert_offsets,
            "sorted_weights": getattr(layer, buffer_prefix + "sorted_weights"),
            "broadcast_input_indices": getattr(
                layer, buffer_prefix + "broadcast_input_indices"
            ),
            "compact_w13_ptrs_w": getattr(layer, buffer_prefix + "compact_w13_ptrs_w"),
            "compact_w13_ptrs_s": getattr(layer, buffer_prefix + "compact_w13_ptrs_s"),
            "legacy_w13_ptrs_w": getattr(layer, buffer_prefix + "legacy_w13_ptrs_w"),
            "legacy_w13_ptrs_s": getattr(layer, buffer_prefix + "legacy_w13_ptrs_s"),
            "legacy_w2_ptrs_w": getattr(layer, buffer_prefix + "legacy_w2_ptrs_w"),
            "legacy_w2_ptrs_s": getattr(layer, buffer_prefix + "legacy_w2_ptrs_s"),
            "empty_weight": getattr(layer, buffer_prefix + "empty_weight"),
            "empty_scale": getattr(layer, buffer_prefix + "empty_scale"),
        }
