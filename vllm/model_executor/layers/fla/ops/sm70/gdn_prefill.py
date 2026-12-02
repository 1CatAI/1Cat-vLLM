# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashQLA prefill/decode bindings with explicit layout and gate semantics."""

import functools
import os

import torch

from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fla.ops.gdn_profiling import GdnPrefillProfiler
from vllm.model_executor.layers.fla.ops.gdn_stages import normalize_qk
from vllm.platforms import current_platform

logger = init_logger(__name__)


def log_runtime_route_once(message: str, *args) -> None:
    if not torch.compiler.is_compiling():
        logger.info_once(message, *args)


def bind_flashqla_native_policy(config, policy, *, needed):
    """Bind a versioned native policy before forward/capture, once per engine."""
    if not needed:
        return None
    from flash_qla.ops.gated_delta_rule.chunk.sm70.fused_fwd import _load_ext
    from vllm.runtime_resources import runtime_resources_for

    resources = runtime_resources_for(config)
    if "flashqla_native_policy" not in resources:
        ext = _load_ext()
        abi = getattr(ext, "gdn_policy_abi_version", None)
        if abi is None or abi() != 1:
            raise RuntimeError(
                "FlashQLA GDN policy ABI 1 is required; rebuild the bundled extension"
            )
        resources["flashqla_native_policy"] = ext.GdnPolicy(
            policy.flashqla_column_groups
        )
    return resources["flashqla_native_policy"]


def select_original_prefill_threads(
    q, v, state, indices, requested, g, beta, cu_seqlens=None
):
    """Qualified launch tuning only; other tensors keep the 128-thread core."""
    return (
        256
        if requested == 256
        and (
            (indices is not None and indices.numel() >= 1)
            or (
                indices is None
                and state.shape[0] >= 1
                and cu_seqlens is not None
                and cu_seqlens.numel() >= 2
            )
        )
        and q.is_cuda
        and q.dtype == torch.float16
        and state.dtype == torch.float32
        and g.dtype == torch.float32
        and beta.dtype == torch.float32
        and q.shape[0] == 1
        and 1024 <= q.shape[1] <= 32768
        and q.shape[3] == 128
        and v.shape[3] == 128
        and q.shape[2] >= 4
        and q.shape[2] % 4 == 0
        and v.shape[2] == 3 * q.shape[2]
        and current_platform.is_device_capability(70)
        else 128
    )


def flashqla_sm70_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    core_attn_out: torch.Tensor | None = None,
    gate_is_exp: bool = False,
    *,
    use_original_tilelang: bool,
    profiler: GdnPrefillProfiler,
    native_policy=None,
    original_prefill_threads: int = 128,
):
    if use_original_tilelang:
        from flash_qla.ops.gated_delta_rule.chunk import (
            chunk_gated_delta_rule_fwd_sm70_tilelang,
        )

        log_runtime_route_once(
            "Using original FlashQLA-SM70 TileLang GDN prefill path "
            "(indexed_state=%s, direct_output=%s).",
            state_indices is not None,
            core_attn_out is not None,
        )
    else:
        from flash_qla.ops.gated_delta_rule.chunk.sm70 import (
            chunk_gated_delta_rule_fwd_sm70_vlk_varlen,
        )

    if use_qk_l2norm_in_kernel:
        profile_start = profiler.start()
        q, k = normalize_qk(q, k)
        profiler.end(
            "flashqla",
            "qk_l2norm",
            profile_start,
            tokens=q.shape[1],
        )
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, q.shape[1]], device=q.device, dtype=torch.int32)
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)

    output = None
    if core_attn_out is not None:
        candidate = core_attn_out[: q.shape[1]].unsqueeze(0)
        if (
            candidate.shape == v.shape
            and candidate.dtype == v.dtype
            and candidate.is_contiguous()
        ):
            output = candidate

    q_contiguous = q.is_contiguous()
    k_contiguous = k.is_contiguous()
    v_contiguous = v.is_contiguous()
    g_contiguous = g.is_contiguous()
    beta_contiguous = beta.is_contiguous()
    state_contiguous = initial_state.is_contiguous()
    profile_start = profiler.start()
    q_arg = q if q_contiguous else q.contiguous()
    k_arg = k if k_contiguous else k.contiguous()
    v_arg = v if v_contiguous else v.contiguous()
    g_arg = g if g_contiguous else g.contiguous()
    beta_arg = beta if beta_contiguous else beta.contiguous()
    state_arg = initial_state if state_contiguous else initial_state.contiguous()
    cu_arg = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
    profiler.end(
        "flashqla",
        "input_contiguous",
        profile_start,
        tokens=q.shape[1],
        details=(
            f"q={q_contiguous} k={k_contiguous} v={v_contiguous} "
            f"g={g_contiguous} beta={beta_contiguous} "
            f"state={state_contiguous} direct_output={output is not None} "
            f"gate_is_exp={gate_is_exp}"
        ),
    )

    profile_start = profiler.start()
    if use_original_tilelang:
        threads = select_original_prefill_threads(
            q_arg,
            v_arg,
            state_arg,
            state_indices,
            original_prefill_threads,
            g_arg,
            beta_arg,
            cu_arg,
        )
        if original_prefill_threads != 128:
            log_runtime_route_once(
                "SM70 original GDN prefill uses %d threads for H%d/HV%d M%d.",
                threads,
                q_arg.shape[2],
                v_arg.shape[2],
                q_arg.shape[1],
            )
        if gate_is_exp:
            logger.warning_once(
                "SM70 original TileLang FlashQLA prefill received exp(g); "
                "converting back to log(g). Configure fused_post_conv_prep to "
                "emit raw g for best performance."
            )
            g_arg = torch.log(g_arg)
        h_k = int(q_arg.shape[2]) if q_arg.ndim == 4 else 0
        h_v = int(v_arg.shape[2]) if v_arg.ndim == 4 else 0
        use_fn_custom_gdn = (
            os.getenv("FN_DISABLE_CUSTOM_GDN", "0") != "1"
            and has_sm70_flashnext_prefill_ops()
            and current_platform.is_device_capability(70)
            and chunk_offsets is None
            and (not inplace_final_state or state_contiguous)
            and q_arg.shape[0] == 1
            and q_arg.shape[1] >= 256
            and q_arg.ndim == 4
            and v_arg.ndim == 4
            and q_arg.shape[3] == 128
            and v_arg.shape[3] == 128
            and h_k >= 4
            and h_k % 4 == 0
            and h_v == 3 * h_k
            and k_arg.shape == q_arg.shape
            and v_arg.shape == (1, q_arg.shape[1], h_v, 128)
            and q_arg.dtype == k_arg.dtype == v_arg.dtype == torch.float16
            and g_arg.dtype == torch.float32
            and beta_arg.dtype in (torch.float16, torch.float32)
            and state_arg.dtype == torch.float32
            and not torch.cuda.is_current_stream_capturing()
        )
        if use_fn_custom_gdn:
            from flash_qla.utils import prepare_chunk_indices

            ci_arg = (
                prepare_chunk_indices(cu_arg, 64)
                if chunk_indices is None
                else chunk_indices.to(cu_arg.dtype).contiguous()
            )
            t_len = int(q_arg.shape[1])
            n_groups = h_k // 4
            ws_cache = getattr(flashqla_sm70_chunk_gated_delta_rule, "_fn_ws", None)
            if ws_cache is None:
                ws_cache = {}
                flashqla_sm70_chunk_gated_delta_rule._fn_ws = ws_cache  # type: ignore[attr-defined]
            dev_idx = q_arg.device.index or 0
            ent = ws_cache.get(dev_idx)
            if ent is None or ent[0] < t_len:
                cap = max(t_len, 4096)
                ent = (
                    cap,
                    torch.empty(
                        (1, cap, 12, 64), dtype=torch.float16, device=q_arg.device
                    ),
                    torch.empty(
                        (1, cap, 12, 64), dtype=torch.float16, device=q_arg.device
                    ),
                    torch.empty((1, cap, 12), dtype=torch.float32, device=q_arg.device),
                )
                ws_cache[dev_idx] = ent
            a_bar_buf = ent[1][:, :t_len]
            p_buf = ent[2][:, :t_len]
            g_cs_buf = ent[3][:, :t_len]
            out = torch.empty_like(v_arg) if output is None else output
            need_store = bool(output_final_state or inplace_final_state)
            real_batch = cu_arg.numel() - 1
            final_state = (
                None
                if (inplace_final_state or not output_final_state)
                else torch.empty(
                    (real_batch, h_v, 128, 128),
                    dtype=torch.float32,
                    device=q_arg.device,
                )
            )
            st_idx_arg = (
                state_indices.to(torch.int32).contiguous()
                if state_indices is not None
                else None
            )
            has_init_arg = (
                has_initial_state.to(torch.bool).contiguous()
                if has_initial_state is not None
                else None
            )

            def _run_group(
                q_g: torch.Tensor,
                k_g: torch.Tensor,
                v_g: torch.Tensor,
                g_g: torch.Tensor,
                b_g: torch.Tensor,
                st_g: torch.Tensor,
                st_idx_g: torch.Tensor | None,
                out_g: torch.Tensor,
                fin_g: torch.Tensor | None,
            ) -> None:
                if os.getenv("FN_DISABLE_FUSED_KKT", "0") == "1":
                    from flash_qla.ops.gated_delta_rule.chunk import (
                        _load_hopper_backend,
                    )

                    chunk_local_cumsum, _, _, _, _, kkt_solve, _ = (
                        _load_hopper_backend()
                    )
                    g_cs_local = chunk_local_cumsum(
                        g_g, chunk_size=64, cu_seqlens=cu_arg, chunk_indices=ci_arg
                    )
                    a_bar_local = kkt_solve(
                        k=k_g, b=b_g, cu_seqlens=cu_arg, chunk_indices=ci_arg
                    )
                    torch.ops.vllm_sm70_fn_prefill.gdn_chunk_fwd_sm70(
                        q_g,
                        k_g,
                        v_g,
                        a_bar_local,
                        p_buf,
                        g_cs_local,
                        b_g,
                        st_g,
                        cu_arg,
                        ci_arg,
                        st_idx_g,
                        has_init_arg,
                        out_g,
                        fin_g,
                        float(q.shape[-1] ** -0.5),
                        True,
                        True,
                        bool(inplace_final_state),
                        need_store,
                    )
                else:
                    torch.ops.vllm_sm70_fn_prefill.gdn_chunk_fwd_fused_sm70(
                        q_g,
                        k_g,
                        v_g,
                        a_bar_buf,
                        p_buf,
                        g_cs_buf,
                        g_g,
                        b_g,
                        st_g,
                        cu_arg,
                        ci_arg,
                        st_idx_g,
                        has_init_arg,
                        out_g,
                        fin_g,
                        float(q.shape[-1] ** -0.5),
                        True,
                        True,
                        bool(inplace_final_state),
                        need_store,
                    )

            if n_groups == 1:
                _run_group(
                    q_arg,
                    k_arg,
                    v_arg,
                    g_arg,
                    beta_arg,
                    state_arg,
                    st_idx_arg,
                    out,
                    final_state,
                )
            else:
                # TP2 (H_k=8, H_v=24) / TP1 (H_k=16, H_v=48): run independent
                # (4, 12)-head groups through the native 80-CTA HMMA kernel.
                # Gather only active batch slots to avoid copying the full pool.
                if st_idx_arg is not None:
                    active_idx = st_idx_arg[:real_batch]
                    valid_slots = active_idx >= 0
                    safe_idx = active_idx.clamp(min=0)
                    active_state = state_arg.index_select(0, safe_idx)
                else:
                    active_idx = None
                    valid_slots = None
                    safe_idx = None
                    active_state = state_arg[:real_batch]

                for grp in range(n_groups):
                    k0, k1 = grp * 4, (grp + 1) * 4
                    v0, v1 = grp * 12, (grp + 1) * 12
                    q_g = q_arg[:, :, k0:k1, :].contiguous()
                    k_g = k_arg[:, :, k0:k1, :].contiguous()
                    v_g = v_arg[:, :, v0:v1, :].contiguous()
                    g_g = g_arg[:, :, v0:v1].contiguous()
                    b_g = beta_arg[:, :, v0:v1].contiguous()
                    st_g = active_state[:, v0:v1, :, :].contiguous()
                    out_g = torch.empty(
                        (1, t_len, 12, 128), dtype=out.dtype, device=out.device
                    )
                    fin_g = (
                        torch.empty(
                            (real_batch, 12, 128, 128),
                            dtype=torch.float32,
                            device=q_arg.device,
                        )
                        if final_state is not None
                        else None
                    )
                    _run_group(q_g, k_g, v_g, g_g, b_g, st_g, None, out_g, fin_g)
                    out[:, :, v0:v1, :].copy_(out_g)
                    if inplace_final_state:
                        active_state[:, v0:v1, :, :].copy_(st_g)
                    if final_state is not None and fin_g is not None:
                        final_state[:, v0:v1, :, :].copy_(fin_g)

                if inplace_final_state:
                    if safe_idx is not None and valid_slots is not None:
                        orig = state_arg.index_select(0, safe_idx)
                        merged = torch.where(
                            valid_slots[:, None, None, None], active_state, orig
                        )
                        state_arg.index_copy_(0, safe_idx, merged)
                    else:
                        state_arg[:real_batch].copy_(active_state)
            log_runtime_route_once(
                "Using native SM70 80-CTA HMMA GDN chunk prefill path "
                "(H_k=%d, H_v=%d, groups=%d).",
                h_k,
                h_v,
                n_groups,
            )
        else:
            _, _, out, _, final_state = chunk_gated_delta_rule_fwd_sm70_tilelang(
                q=q_arg,
                k=k_arg,
                v=v_arg,
                g=g_arg,
                beta=beta_arg,
                cu_seqlens=cu_arg,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                initial_state=state_arg,
                scale=q.shape[-1] ** -0.5,
                output_final_state=output_final_state,
                output_h=False,
                auto_cp=False,
                state_layout_vlk=True,
                output=output,
                inplace_final_state=inplace_final_state,
                sm70_threads=threads,
            )
    else:
        out, final_state = chunk_gated_delta_rule_fwd_sm70_vlk_varlen(
            q=q_arg,
            k=k_arg,
            v=v_arg,
            g=g_arg,
            beta=beta_arg,
            cu_seqlens=cu_arg,
            initial_state=state_arg,
            scale=q.shape[-1] ** -0.5,
            output_final_state=output_final_state,
            validate_cu_seqlens=False,
            output=output,
            gate_is_exp=gate_is_exp,
            native_policy=native_policy,
        )
    profiler.end(
        "flashqla",
        "kernel",
        profile_start,
        tokens=q.shape[1],
        details=(
            f"direct_output={output is not None} gate_is_exp={gate_is_exp} "
            f"original_tilelang={use_original_tilelang}"
        ),
    )
    if core_attn_out is not None and output is None:
        profile_start = profiler.start()
        out_flat = out.squeeze(0).reshape(-1)
        out_view = core_attn_out.reshape(-1)[: out_flat.numel()]
        out_view.copy_(out_flat)
        out = core_attn_out[: out.shape[1]].unsqueeze(0)
        profiler.end(
            "flashqla",
            "output_copy",
            profile_start,
            tokens=q.shape[1],
        )
    return out, final_state


def flashqla_sm70_chunk_gated_delta_rule_vllm_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
):
    from flash_qla.ops.gated_delta_rule.chunk.sm70.fused_fwd import _load_ext

    if use_qk_l2norm_in_kernel:
        q, k = normalize_qk(q, k)
    ext = _load_ext()
    return ext.gdn_forward_vlk_varlen(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        initial_state.contiguous(),
        cu_seqlens.contiguous(),
        float(q.shape[-1] ** -0.5),
        True,
        False,
        False,
    )


@functools.cache
def _flashqla_sm70_decode_available() -> bool:
    try:
        from flash_qla.ops.gated_delta_rule.chunk.sm70.fused_fwd import (  # noqa: F401
            gdn_decode_mixed_qkv_global_state_sm70,
        )
    except ImportError:
        return False
    return True
