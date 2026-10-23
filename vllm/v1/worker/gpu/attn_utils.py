# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.attention.ops.gdn_state import (
    CommonGDNSpecMetadata as CommonGDNSpecMetadata,
)
from vllm.v1.attention.ops.gdn_state import (
    compute_common_gdn_attn_metadata as _compute_gdn_metadata,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import (
    AttentionGroup,
    add_kv_sharing_layers_to_kv_cache_groups,
    allocate_host_kv_cache_pool,
    bind_kv_cache,
    kv_cache_view_page_rows,
    prepare_kernel_block_sizes,
)

logger = init_logger(__name__)
compute_common_gdn_attn_metadata = _compute_gdn_metadata


@dataclass(frozen=True)
class AttentionCGSupportInfo:
    min_cg_support: AttentionCGSupport = AttentionCGSupport.ALWAYS
    min_cg_attn_backend: str | None = None


def get_kv_cache_spec(vllm_config: VllmConfig) -> dict[str, KVCacheSpec]:
    kv_cache_spec: dict[str, KVCacheSpec] = {}
    layer_type = cast(type[Any], AttentionLayerBase)
    attn_layers = get_layers_from_vllm_config(vllm_config, layer_type)
    for layer_name, attn_module in attn_layers.items():
        if getattr(attn_module, "kv_sharing_target_layer_name", None):
            # This layer will use KV cache of the sharing target layer.
            continue
        # Skip modules that don't need KV cache (eg encoder-only attention)
        if spec := attn_module.get_kv_cache_spec(vllm_config):
            kv_cache_spec[layer_name] = spec
    return kv_cache_spec


def get_shared_kv_cache_layers(vllm_config: VllmConfig):
    attn_layers = get_layers_from_vllm_config(vllm_config, Attention)
    return {
        layer_name: kv_tgt_layer
        for layer_name, attn_module in attn_layers.items()
        if (kv_tgt_layer := attn_module.kv_sharing_target_layer_name)
    }


def init_attn_backend(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    active_layer_names: set[str] | None = None,
    num_metadata_builders: int = 1,
) -> tuple[list[list[AttentionGroup]], AttentionCGSupportInfo, list[int]]:
    # Phase 1: discover attention groups for each kv cache group.
    attn_groups: list[list[AttentionGroup]] = []

    # Add KV-sharing layers to their target's kv cache group so they are
    # discovered alongside the target layer in Phase 1 below.
    add_kv_sharing_layers_to_kv_cache_groups(
        get_shared_kv_cache_layers(vllm_config), kv_cache_config.kv_cache_groups
    )

    # Phase 1: discover attention groups for each kv cache group.
    for kv_cache_group_id, kv_cache_group_spec in enumerate(
        kv_cache_config.kv_cache_groups
    ):
        layer_names = kv_cache_group_spec.layer_names
        if active_layer_names is not None:
            layer_names = list(active_layer_names.intersection(layer_names))

        layer_type = cast(type[Any], AttentionLayerBase)
        attn_layers = get_layers_from_vllm_config(vllm_config, layer_type, layer_names)

        group_map: dict[tuple[tuple[str, str], KVCacheSpec], AttentionGroup] = {}
        group_order: list[tuple[tuple[str, str], KVCacheSpec]] = []

        for layer_name in layer_names:
            attn_backend = attn_layers[layer_name].get_attn_backend()

            layer_kv_cache_spec: KVCacheSpec = kv_cache_group_spec.kv_cache_spec
            if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]

            key = (attn_backend.full_cls_name(), layer_kv_cache_spec)
            if key not in group_map:
                group_map[key] = AttentionGroup(
                    attn_backend, [layer_name], layer_kv_cache_spec, kv_cache_group_id
                )
                group_order.append(key)
            else:
                group_map[key].layer_names.append(layer_name)

        attn_groups.append([group_map[key] for key in group_order])

    # Phase 2: pick a kernel block size per kv cache group that is supported
    # by all backends within that group.
    kernel_block_sizes = prepare_kernel_block_sizes(kv_cache_config, attn_groups)

    # Phase 3: create metadata builders and determine cudagraph support.
    attn_backend_workspace: torch.Tensor | None = None
    min_cg_support = AttentionCGSupport.ALWAYS
    min_cg_attn_backend = None
    for kv_cache_group_id, groups in enumerate(attn_groups):
        kernel_block_size = None
        if kv_cache_group_id < len(kernel_block_sizes):
            kernel_block_size = kernel_block_sizes[kv_cache_group_id]
        for group in groups:
            # One builder per micro-batch keeps their persistent buffers and
            # planning workspaces apart; the micro-batch builders own theirs.
            group.create_metadata_builders(
                vllm_config=vllm_config,
                device=device,
                kernel_block_size=kernel_block_size,
                num_metadata_builders=num_metadata_builders,
            )
            builder = group.get_metadata_builder(0)
            if attn_backend_workspace is None:
                if hasattr(builder, "_get_workspace_buffer"):
                    attn_backend_workspace = builder._get_workspace_buffer()
            else:
                if hasattr(builder, "set_workspace_buffer"):
                    builder.set_workspace_buffer(attn_backend_workspace)
            # Check cudagraph support for the attention backend
            cg_support = builder.get_cudagraph_support(
                vllm_config,
                cast(AttentionSpec, group.kv_cache_spec),
            )
            if cg_support.value < min_cg_support.value:
                min_cg_support = cg_support
                min_cg_attn_backend = group.backend.__name__

    attn_cg_support_info = AttentionCGSupportInfo(
        min_cg_support=min_cg_support, min_cg_attn_backend=min_cg_attn_backend
    )
    return attn_groups, attn_cg_support_info, kernel_block_sizes


def _allocate_kv_cache(
    kv_cache_config: KVCacheConfig, shared_layers: dict[str, str], device: torch.device
):
    kv_cache_raw_tensors = allocate_host_kv_cache_pool(kv_cache_config, device)
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        if kv_cache_tensor.host_backed:
            continue
        tensor = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=device)
        for layer_name in kv_cache_tensor.shared_by:
            kv_cache_raw_tensors[layer_name] = tensor

    layer_names = set()
    for group in kv_cache_config.kv_cache_groups:
        for layer_name in group.layer_names:
            layer_names.add(layer_name)
    assert layer_names == (kv_cache_raw_tensors.keys() | shared_layers.keys()), (
        "Some layers are not correctly initialized"
    )
    return kv_cache_raw_tensors


def _packed_attention_members(
    kv_cache_config: KVCacheConfig,
) -> dict[str, tuple[int, int]]:
    """Map each packed attention layer to (member index, member count)."""
    packed: dict[str, tuple[int, int]] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        members = getattr(tensor, "packed_members", None) or []
        for index, layer_name in enumerate(members):
            packed[layer_name] = (index, len(members))
    return packed


def _reshape_kv_cache(
    attn_groups: Sequence[AttentionGroup],
    kv_cache_raw_tensors: dict[str, torch.Tensor],
    cache_dtype: str,
    kernel_block_sizes: list[int],
    shared_kv_cache_layers: dict[str, str],
    packed_members: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    kv_caches: dict[str, Any] = {}
    has_attn, has_mamba = False, False

    for group in attn_groups:
        if group.kv_cache_group_id >= len(kernel_block_sizes):
            continue

        kv_cache_spec = group.kv_cache_spec
        if (
            isinstance(kv_cache_spec, AttentionSpec)
            and kv_cache_spec.storage_block_size != kv_cache_spec.block_size
        ):
            # Paged-MQA indexers consume 32/64-entry virtual pages inside the
            # compressed storage block. Backends with physical block tables
            # (for example QSA side caches) address the whole storage block.
            kernel_block_size = kv_cache_view_page_rows(
                kv_cache_spec,
                kernel_block_sizes[group.kv_cache_group_id],
                group.backend,
            )
        else:
            kernel_block_size = kernel_block_sizes[group.kv_cache_group_id]

        for layer_name in group.layer_names:
            if layer_name in shared_kv_cache_layers:
                # Shared layer — tensor will be aliased to its target later.
                continue

            kv_raw_tensor = kv_cache_raw_tensors[layer_name]
            packed = (packed_members or {}).get(layer_name)
            member_index, member_count = packed if packed is not None else (0, 1)
            # A packed physical block holds one page of every member.
            block_bytes = kv_cache_spec.page_size_bytes * member_count
            assert kv_raw_tensor.numel() % block_bytes == 0
            num_blocks = kv_raw_tensor.numel() // block_bytes

            if isinstance(kv_cache_spec, AttentionSpec):
                has_attn = True
                num_blocks_per_kv_block = (
                    kv_cache_spec.storage_block_size // kernel_block_size
                )
                kernel_num_blocks = num_blocks * num_blocks_per_kv_block
                kv_cache_shape = group.backend.get_kv_cache_shape(
                    kernel_num_blocks,
                    kernel_block_size,
                    kv_cache_spec.num_kv_heads,
                    kv_cache_spec.head_size,
                    cache_dtype_str=kv_cache_spec.layout_cache_dtype(cache_dtype),
                )

                # FIXME(woosuk): Add kv_cache_stride_order to all attention backends.
                try:
                    kv_cache_stride_order = group.backend.get_kv_cache_stride_order()
                    assert len(kv_cache_stride_order) == len(kv_cache_shape)
                except (AttributeError, NotImplementedError):
                    kv_cache_stride_order = tuple(range(len(kv_cache_shape)))

                kv_cache_shape = tuple(kv_cache_shape[i] for i in kv_cache_stride_order)
                inv_order = [
                    kv_cache_stride_order.index(i)
                    for i in range(len(kv_cache_stride_order))
                ]

                dtype = kv_cache_spec.dtype
                kv_tensor = kv_raw_tensor.view(dtype)
                if packed is not None:
                    if kv_cache_spec.page_size_padded is not None:
                        raise ValueError("Packed attention pages cannot be padded")
                    if inv_order[0] != 0:
                        raise ValueError(
                            "Packed attention pages need the block dimension "
                            "outermost in physical memory"
                        )
                    # Members interleave one kernel block at a time, so member
                    # j's kernel block k starts (k * count + j) kernel blocks
                    # into the tensor: a uniform stride of `count` kernel
                    # blocks with an offset of j. That holds across physical
                    # block boundaries because each block holds `count` pages.
                    # A meta tensor gives the strides without allocating.
                    strides = list(torch.empty(kv_cache_shape, device="meta").stride())
                    kernel_block_numel = strides[0]
                    strides[0] = kernel_block_numel * member_count
                    kv_cache = torch.as_strided(
                        kv_tensor,
                        size=kv_cache_shape,
                        stride=tuple(strides),
                        storage_offset=kernel_block_numel * member_index,
                    )
                elif kv_cache_spec.page_size_padded is not None:
                    if kernel_num_blocks != num_blocks:
                        raise ValueError(
                            "Virtually split compressed KV caches cannot use "
                            "padded physical pages"
                        )
                    # Use strided view to handle page_size_bytes that
                    # include padding. This follows the same pattern as
                    # MambaSpec handling in gpu_model_runner.py.
                    # NOTE: This assumes kv_cache_shape[0] == num_blocks
                    # (i.e. the first physical dimension is the block
                    # index), which holds for all current backends
                    # (MLA, FlashAttention, TritonAttention, etc.).
                    dtype_size = get_dtype_size(dtype)
                    page_stride = kv_cache_spec.page_size_bytes // dtype_size
                    strides = list(torch.empty(kv_cache_shape, device="meta").stride())
                    strides[inv_order[0]] = page_stride
                    kv_cache = torch.as_strided(
                        kv_tensor,
                        size=kv_cache_shape,
                        stride=tuple(strides),
                    )
                else:
                    # No padding — safe to use a contiguous view.
                    kv_cache = kv_tensor.view(kv_cache_shape)
                kv_caches[layer_name] = kv_cache.permute(*inv_order)

            elif isinstance(kv_cache_spec, MambaSpec):
                has_mamba = True
                state_tensors = []
                storage_offset_bytes = 0
                for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
                    dtype_size = get_dtype_size(dtype)
                    num_element_per_page = kv_cache_spec.page_size_bytes // dtype_size
                    target_shape = (num_blocks, *shape)
                    stride = torch.empty(target_shape, device="meta").stride()
                    target_stride = (num_element_per_page, *stride[1:])
                    assert storage_offset_bytes % dtype_size == 0
                    tensor = torch.as_strided(
                        kv_raw_tensor.view(dtype),
                        size=target_shape,
                        stride=target_stride,
                        storage_offset=storage_offset_bytes // dtype_size,
                    )
                    state_tensors.append(tensor)
                    storage_offset_bytes += stride[0] * dtype_size
                kv_caches[layer_name] = state_tensors
            else:
                raise NotImplementedError(
                    f"Unsupported KV cache spec type: {type(kv_cache_spec)}"
                )

    if has_attn and has_mamba:
        _update_hybrid_attention_layout(
            attn_groups=attn_groups,
            kv_caches=kv_caches,
            kernel_block_sizes=kernel_block_sizes,
            cache_dtype=cache_dtype,
            packed_members=packed_members,
        )

    # Map any sharing layers to their target layer's KV cache.
    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        kv_caches[layer_name] = kv_caches[target_layer_name]

    return kv_caches


def _update_hybrid_attention_layout(
    attn_groups: Iterable[AttentionGroup],
    kv_caches: dict[str, Any],
    kernel_block_sizes: list[int],
    cache_dtype: str,
    packed_members: dict[str, tuple[int, int]] | None = None,
) -> None:
    for group in attn_groups:
        if group.kv_cache_group_id >= len(kernel_block_sizes):
            continue

        kv_cache_spec = group.kv_cache_spec
        if not isinstance(kv_cache_spec, AttentionSpec):
            continue
        block_dim = group.backend.get_kv_cache_block_dim(
            kernel_block_sizes[group.kv_cache_group_id],
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
            cache_dtype_str=kv_cache_spec.layout_cache_dtype(cache_dtype),
        )
        # if the first dim of the kvcache's layout is already num_blocks, continue
        if block_dim == 0:
            continue

        assert block_dim == 1, (
            "Expected the dim `num_blocks` at the second dim when updating"
            " the kvcache's layout of full attention layer"
        )

        for layer_name in group.layer_names:
            if layer_name not in kv_caches:
                # Shared layer — will be aliased to its target after this pass.
                continue
            if layer_name in (packed_members or {}):
                raise ValueError(
                    "Packed attention pages need the block dimension first"
                )

            kv_cache = kv_caches[layer_name]
            if kv_cache.shape[0] == 2:
                assert kv_cache.shape[1] != 2, (
                    f"Cannot determine layout for tensor of shape {kv_cache.shape}"
                )
                hidden_size = kv_cache.shape[2:].numel()
                kv_cache.as_strided_(
                    size=kv_cache.shape,
                    stride=(
                        hidden_size,
                        2 * hidden_size,
                        *kv_cache.stride()[2:],
                    ),
                )


@dataclass
class VmmKVCacheState:
    """Tracks VMM-backed KV tensors for zero-recapture post-warmup expansion."""

    kv_cache_config: KVCacheConfig
    buffers: list[tuple[int, Any]]  # (kv_cache_tensor_idx, VmmExtensibleBuffer)
    bytes_per_block: list[int]
    shared_kv_cache_layers: dict[str, str]
    packed_members: dict[str, tuple[int, int]]
    prev_snapshots: list[tuple[int, int, int]] | None = None
    prev_num_blocks: int | None = None
    prev_sizes: list[int] | None = None


_VMM_EXCLUDED_BACKENDS = frozenset(
    {
        "GLM5_NEXT_SM70_SPARSE",
        "DEEPSEEK_V4_SPARSE",
        "QSA",
        "QWEN4_EXP_QSA",
    }
)


def is_extensible_kv_cache_eligible(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list[AttentionGroup]],
    device: torch.device,
) -> bool:
    """Return True if this worker's KV cache can safely use CUDA VMM."""
    import vllm.envs as envs
    from vllm.distributed.kv_transfer import has_kv_transfer_group
    from vllm.utils.vmm_kv import is_vmm_available

    flag = envs.VLLM_EXTENSIBLE_KV_CACHE
    if flag is False:
        return False
    if device.type != "cuda":
        return False
    if flag is None and not current_platform.is_device_capability(
        70, device_id=device.index
    ):
        return False
    if not is_vmm_available(device):
        return False
    if vllm_config.model_config.enable_sleep_mode:
        return False
    cache_cfg = vllm_config.cache_config
    if (
        cache_cfg.kv_cache_memory_bytes is not None
        or cache_cfg.num_gpu_blocks_override is not None
    ):
        return False
    if has_kv_transfer_group():
        return False
    if kv_cache_config.num_blocks <= 0 or not kv_cache_config.kv_cache_tensors:
        return False

    for kv_tensor in kv_cache_config.kv_cache_tensors:
        if kv_tensor.host_backed:
            return False
        if getattr(kv_tensor, "physical_num_blocks", None) is not None:
            return False
        if kv_tensor.size <= 0 or kv_tensor.size % kv_cache_config.num_blocks != 0:
            return False

    flattened = [group for groups in attn_groups for group in groups]
    has_attn = any(isinstance(g.kv_cache_spec, AttentionSpec) for g in flattened)
    has_mamba = any(isinstance(g.kv_cache_spec, MambaSpec) for g in flattened)
    if has_mamba:
        from vllm.config import CUDAGraphMode

        if vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
            # Mamba/GDN/causal_conv1d CUDA-graph-captured kernels bake
            # pre-expansion state.shape[0] (num_slots / num_cache_lines) by
            # value; expanding VMM blocks post-capture would cause slots >=
            # initial_num_blocks to be silently skipped or zeroed during replay.
            return False
    for group in flattened:
        spec = group.kv_cache_spec
        if not isinstance(spec, (AttentionSpec, MambaSpec)):
            return False
        if isinstance(spec, AttentionSpec):
            backend_name = str(group.backend.get_name()).upper()
            if backend_name in _VMM_EXCLUDED_BACKENDS or "SPARSE" in backend_name:
                return False
            # Verify physical dim 0 is num_blocks (or hybrid layout interleaves
            # K/V per block so physical dim 0 is still num_blocks).
            try:
                stride_order = group.backend.get_kv_cache_stride_order()
            except (AttributeError, NotImplementedError):
                stride_order = None
            sample_shape = group.backend.get_kv_cache_shape(
                7,
                spec.block_size,
                spec.num_kv_heads,
                spec.head_size,
                cache_dtype_str=spec.layout_cache_dtype(cache_cfg.cache_dtype),
            )
            if stride_order is not None and len(stride_order) == len(sample_shape):
                phys_shape = tuple(sample_shape[i] for i in stride_order)
            else:
                phys_shape = sample_shape
            if phys_shape[0] != 7 and not (
                has_attn and has_mamba and len(phys_shape) >= 2 and phys_shape[1] == 7
            ):
                return False
    return True


def _allocate_kv_cache_vmm(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], VmmKVCacheState]:
    from vllm.utils.vmm_kv import VmmExtensibleBuffer

    total_device_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    total_initial_bytes = sum(t.size for t in kv_cache_config.kv_cache_tensors)
    bytes_per_block = [
        t.size // kv_cache_config.num_blocks for t in kv_cache_config.kv_cache_tensors
    ]
    total_bpb = max(1, sum(bytes_per_block))
    max_extra_total = max(0, total_device_bytes - total_initial_bytes)

    kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
    buffers: list[tuple[int, VmmExtensibleBuffer]] = []
    try:
        for idx, (kv_cache_tensor, bpb) in enumerate(
            zip(kv_cache_config.kv_cache_tensors, bytes_per_block)
        ):
            max_extra = (max_extra_total * bpb + total_bpb - 1) // total_bpb
            reserve_bytes = kv_cache_tensor.size + max_extra
            buf = VmmExtensibleBuffer(
                device=device,
                initial_bytes=kv_cache_tensor.size,
                reserve_bytes=reserve_bytes,
            )
            buffers.append((idx, buf))
            tensor = buf.as_tensor()
            for layer_name in kv_cache_tensor.shared_by:
                kv_cache_raw_tensors[layer_name] = tensor
    except Exception:
        for _, buf in buffers:
            buf.close()
        raise

    layer_names = {
        layer_name
        for group in kv_cache_config.kv_cache_groups
        for layer_name in group.layer_names
    }
    assert layer_names == (kv_cache_raw_tensors.keys() | shared_layers.keys()), (
        "Some layers are not correctly initialized"
    )
    state = VmmKVCacheState(
        kv_cache_config=kv_cache_config,
        buffers=buffers,
        bytes_per_block=bytes_per_block,
        shared_kv_cache_layers=shared_layers,
        packed_members=_packed_attention_members(kv_cache_config),
    )
    return kv_cache_raw_tensors, state


def _flatten_tensors(val: Any) -> list[torch.Tensor]:
    if isinstance(val, torch.Tensor):
        return [val] if val.numel() > 0 else []
    if isinstance(val, (list, tuple)):
        res: list[torch.Tensor] = []
        for item in val:
            res.extend(_flatten_tensors(item))
        return res
    return []


def _collect_tensor_ptrs_and_strides(
    kv_caches: dict[str, Any],
) -> dict[str, list[tuple[int, tuple[int, ...]]]]:
    out: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
    for name, val in kv_caches.items():
        tensors = _flatten_tensors(val)
        if tensors:
            out[name] = [(int(t.data_ptr()), tuple(t.stride())) for t in tensors]
    return out


def _refresh_expanded_scale_caches(
    forward_context: dict[str, Any], kv_caches: dict[str, Any]
) -> None:
    """Re-initialize inline FP32 scales (1.0) on expanded int8_per_token_head caches."""
    for layer_name, kv_cache in kv_caches.items():
        if not isinstance(kv_cache, torch.Tensor):
            continue
        layer = forward_context.get(layer_name)
        impl = getattr(layer, "impl", None) if layer is not None else None
        if (
            impl is not None
            and hasattr(impl, "_ensure_scale_caches")
            and getattr(impl, "_pth_cache_key", None) is not None
        ):
            impl._ensure_scale_caches(kv_cache)


def expand_kv_cache_vmm(
    vmm_state: VmmKVCacheState,
    extra_blocks: int,
    runner_kv_caches: list[torch.Tensor | list[torch.Tensor]],
    forward_context: dict[str, Any],
    attn_groups: list[list[AttentionGroup]],
    cache_dtype: str,
    kernel_block_sizes: list[int],
) -> dict[str, Any]:
    """Expand VMM-backed KV tensors in place without changing base addresses."""
    kv_cache_config = vmm_state.kv_cache_config
    old_meta = _collect_tensor_ptrs_and_strides(
        {
            layer_name: getattr(forward_context.get(layer_name), "kv_cache", None)
            for group in kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
            if layer_name in forward_context
        }
    )

    vmm_state.prev_snapshots = [buf.snapshot() for _, buf in vmm_state.buffers]
    vmm_state.prev_num_blocks = kv_cache_config.num_blocks
    vmm_state.prev_sizes = [t.size for t in kv_cache_config.kv_cache_tensors]

    kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
    try:
        for (idx, buf), bpb in zip(vmm_state.buffers, vmm_state.bytes_per_block):
            kv_tensor_cfg = kv_cache_config.kv_cache_tensors[idx]
            new_size = kv_tensor_cfg.size + extra_blocks * bpb
            tensor = buf.extend(new_size)
            for layer_name in kv_tensor_cfg.shared_by:
                kv_cache_raw_tensors[layer_name] = tensor
    except Exception:
        for (_, buf), snap in zip(vmm_state.buffers, vmm_state.prev_snapshots):
            buf.rollback_to(snap)
        vmm_state.prev_snapshots = None
        vmm_state.prev_num_blocks = None
        vmm_state.prev_sizes = None
        raise

    flattened_attn_groups = [group for groups in attn_groups for group in groups]
    kv_caches = _reshape_kv_cache(
        attn_groups=flattened_attn_groups,
        kv_cache_raw_tensors=kv_cache_raw_tensors,
        kernel_block_sizes=kernel_block_sizes,
        cache_dtype=cache_dtype,
        shared_kv_cache_layers=vmm_state.shared_kv_cache_layers,
        packed_members=vmm_state.packed_members,
    )

    # Hard invariant: every tensor's data_ptr and stride MUST stay bit-identical
    # so previously captured CUDA graphs stay valid without recapture.
    new_meta = _collect_tensor_ptrs_and_strides(kv_caches)
    for name, prev_entries in old_meta.items():
        if not prev_entries or name not in new_meta:
            continue
        if new_meta[name] != prev_entries:
            for (_, buf), snap in zip(vmm_state.buffers, vmm_state.prev_snapshots):
                buf.rollback_to(snap)
            vmm_state.prev_snapshots = None
            vmm_state.prev_num_blocks = None
            vmm_state.prev_sizes = None
            raise RuntimeError(
                f"VMM KV expansion broke address/stride invariance for {name}: "
                f"before={prev_entries} after={new_meta[name]}"
            )

    for (idx, _), bpb in zip(vmm_state.buffers, vmm_state.bytes_per_block):
        kv_cache_config.kv_cache_tensors[idx].size += extra_blocks * bpb
    kv_cache_config.num_blocks += extra_blocks

    runner_kv_caches.clear()
    bind_kv_cache(kv_caches, forward_context, runner_kv_caches)
    _refresh_expanded_scale_caches(forward_context, kv_caches)
    return kv_caches


def rollback_kv_cache_vmm(
    vmm_state: VmmKVCacheState,
    runner_kv_caches: list[torch.Tensor | list[torch.Tensor]],
    forward_context: dict[str, Any],
    attn_groups: list[list[AttentionGroup]],
    cache_dtype: str,
    kernel_block_sizes: list[int],
) -> None:
    """Undo the last VMM expansion cleanly across all tensors."""
    if vmm_state.prev_snapshots is None or vmm_state.prev_num_blocks is None:
        return
    kv_cache_config = vmm_state.kv_cache_config
    kv_cache_raw_tensors: dict[str, torch.Tensor] = {}
    for (idx, buf), snap in zip(vmm_state.buffers, vmm_state.prev_snapshots):
        buf.rollback_to(snap)
        tensor = buf.as_tensor()
        for layer_name in kv_cache_config.kv_cache_tensors[idx].shared_by:
            kv_cache_raw_tensors[layer_name] = tensor
    if vmm_state.prev_sizes is not None:
        for kv_tensor_cfg, old_size in zip(
            kv_cache_config.kv_cache_tensors, vmm_state.prev_sizes
        ):
            kv_tensor_cfg.size = old_size
    kv_cache_config.num_blocks = vmm_state.prev_num_blocks
    vmm_state.prev_snapshots = None
    vmm_state.prev_num_blocks = None
    vmm_state.prev_sizes = None

    flattened_attn_groups = [group for groups in attn_groups for group in groups]
    kv_caches = _reshape_kv_cache(
        attn_groups=flattened_attn_groups,
        kv_cache_raw_tensors=kv_cache_raw_tensors,
        kernel_block_sizes=kernel_block_sizes,
        cache_dtype=cache_dtype,
        shared_kv_cache_layers=vmm_state.shared_kv_cache_layers,
        packed_members=vmm_state.packed_members,
    )
    runner_kv_caches.clear()
    bind_kv_cache(kv_caches, forward_context, runner_kv_caches)
    _refresh_expanded_scale_caches(forward_context, kv_caches)


def init_kv_cache(
    runner_kv_caches: list[torch.Tensor | list[torch.Tensor]],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list[AttentionGroup]],
    device: torch.device,
    cache_dtype: str,
    kernel_block_sizes: list[int],
    vllm_config: VllmConfig,
    vmm_state_out: list[VmmKVCacheState] | None = None,
) -> dict[str, Any]:
    shared_kv_cache_layers = get_shared_kv_cache_layers(vllm_config)
    use_vmm = vmm_state_out is not None and is_extensible_kv_cache_eligible(
        vllm_config, kv_cache_config, attn_groups, device
    )
    if use_vmm:
        try:
            kv_cache_raw_tensors, vmm_state = _allocate_kv_cache_vmm(
                kv_cache_config, shared_kv_cache_layers, device
            )
            assert vmm_state_out is not None
            vmm_state_out.append(vmm_state)
        except Exception as exc:
            logger.warning(
                "Falling back to standard KV cache allocation because CUDA VMM "
                "initialization failed: %s",
                exc,
            )
            kv_cache_raw_tensors = _allocate_kv_cache(
                kv_cache_config, shared_kv_cache_layers, device
            )
    else:
        kv_cache_raw_tensors = _allocate_kv_cache(
            kv_cache_config, shared_kv_cache_layers, device
        )
    flattened_attn_groups = list(group for groups in attn_groups for group in groups)
    kv_caches = _reshape_kv_cache(
        attn_groups=flattened_attn_groups,
        kv_cache_raw_tensors=kv_cache_raw_tensors,
        kernel_block_sizes=kernel_block_sizes,
        cache_dtype=cache_dtype,
        shared_kv_cache_layers=shared_kv_cache_layers,
        packed_members=_packed_attention_members(kv_cache_config),
    )
    bind_kv_cache(kv_caches, forward_context, runner_kv_caches)
    return kv_caches


def build_slot_mappings_by_layer(
    slot_mappings: torch.Tensor, kv_cache_config: KVCacheConfig
) -> dict[str, torch.Tensor]:
    slot_mappings_by_layer: dict[str, torch.Tensor] = {}
    kv_cache_groups = kv_cache_config.kv_cache_groups
    for slot_mapping, kv_cache_group in zip(slot_mappings, kv_cache_groups):
        for layer_name in kv_cache_group.layer_names:
            slot_mappings_by_layer[layer_name] = slot_mapping
    return slot_mappings_by_layer


def build_attn_metadata(
    attn_groups: list[list[AttentionGroup]],
    num_reqs: int,
    num_tokens: int,
    query_start_loc_gpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    max_query_len: int,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: torch.Tensor,
    kv_cache_config: KVCacheConfig,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    dcp_local_seq_lens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    for_cudagraph_capture: bool = False,
    causal: bool | torch.Tensor | Mapping[int, bool] = True,
    prefix_anchor_lens: torch.Tensor | None = None,
    is_dummy_batch: bool = False,
    ubatch_id: int = 0,
    block_tables_cpu: Sequence[Any] | None = None,
    is_all_prefilling: bool = False,
) -> dict[str, Any]:
    query_start_loc_cpu = query_start_loc_cpu[: num_reqs + 1]
    seq_lens = seq_lens[:num_reqs]
    if dcp_local_seq_lens is not None:
        dcp_local_seq_lens = dcp_local_seq_lens[:num_reqs]
    if seq_lens_cpu_upper_bound is not None:
        seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound[:num_reqs]
    exact_seq_lens_cpu = (
        seq_lens_cpu_upper_bound
        if (is_all_prefilling and not is_dummy_batch and not for_cudagraph_capture)
        else None
    )

    attn_metadata: dict[str, Any] = {}
    num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_kv_cache_groups):
        block_table = block_tables[i]
        block_table_cpu = (
            block_tables_cpu[i][:num_reqs]
            if (
                block_tables_cpu is not None
                and i < len(block_tables_cpu)
                and not is_dummy_batch
                and not for_cudagraph_capture
            )
            else None
        )
        slot_mapping = slot_mappings[i]
        # Hybrid drafters can assign different causality to each KV group.
        # A Mapping must be resolved here; passing the dict itself into the
        # backend metadata makes it truthy and silently selects causal kernels.
        group_causal = (
            causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(i, True)
        )

        common_attn_metadata_extra_kwargs = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=seq_lens,
            _seq_lens_cpu=exact_seq_lens_cpu,
            _block_table_cpu=block_table_cpu,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            max_seq_len=max_seq_len,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            is_dummy_batch=is_dummy_batch,
            causal=group_causal,
            dcp_local_seq_lens=dcp_local_seq_lens,
            positions=positions,
            prefix_anchor_lens=prefix_anchor_lens,
            **common_attn_metadata_extra_kwargs,
        )

        for attn_group in attn_groups[i]:
            attn_metadata_builder = attn_group.get_metadata_builder(ubatch_id)
            if for_cudagraph_capture:
                metadata = attn_metadata_builder.build_for_cudagraph_capture(
                    common_attn_metadata
                )
            else:
                attn_metadata_extra_kwargs = (
                    model_specific_attn_metadata.get_extra_attn_kwargs(
                        attn_metadata_builder,
                        num_reqs,
                    )
                    if model_specific_attn_metadata is not None
                    else {}
                )
                metadata = attn_metadata_builder.build(
                    common_prefix_len=0,
                    common_attn_metadata=common_attn_metadata,
                    **attn_metadata_extra_kwargs,
                )
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
    return attn_metadata
