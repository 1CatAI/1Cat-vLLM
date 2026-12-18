// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 routed experts from a GGUF pack ("down rows" tensor parallelism).
//
// Rank r holds W13 for its slice of the intermediate (all experts, K = hidden) and W2 rows for its
// slice of the hidden size (K = the full intermediate). Each rank turns its tokens' SwiGLU slice
// into Q8_1, the slices are all-gathered rank-major, and each rank writes its own columns of the
// routed output; the zeroed rest is filled by the block's existing FP32 all-reduce.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeGgufW2Desc, OnecatMoeGgufW13Desc,
    OnecatStream, Session,
};
use onecat_weights::LoadedTensor;

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::moe_gguf_offload::{GGUF_STAGE_MIN_TOKENS, PassRoutes, pass_tables};
use super::types::{DSV41_SWIGLU_LIMIT, GgufExpertTables, GgufMoeExperts};

/// Bytes of one Q8_1 block (32 values, FP16 scale and sum).
const Q8_1_BLOCK_BYTES: usize = 36;
/// Tokens per W13 -> all-gather -> W2 round: keeps each rank's gathered slice under the 16 MiB
/// staging slot of the peer-to-peer all-gather at DeepSeek's 6 x 576 intermediate per token.
const GGUF_MOE_MAX_CHUNK_TOKENS: usize = 4096;
const ALIGN: usize = 256;

/// The routed experts of one layer when the pack holds them as raw GGML blocks, else `None`.
/// `tables`: each expert's address when the load offloaded part of them to host memory.
pub(super) fn gguf_experts(
    w13: (&LoadedTensor, *const c_void),
    w2: (&LoadedTensor, *const c_void),
    tables: Option<GgufExpertTables>,
) -> Result<Option<GgufMoeExperts>> {
    let (Some(w13_type), Some(w2_type)) = (w13.0.ggml_type, w2.0.ggml_type) else {
        if w13.0.ggml_type.is_some() || w2.0.ggml_type.is_some() {
            bail!(
                "'{}' / '{}': GGUF experts need both W13 and W2 as raw GGML blocks",
                w13.0.name,
                w2.0.name
            );
        }
        return Ok(None);
    };
    Ok(Some(GgufMoeExperts {
        w13: DevicePtr::from_raw(w13.1),
        w2: DevicePtr::from_raw(w2.1),
        w13_type,
        w2_type,
        tables,
    }))
}

#[inline]
fn align_up(v: usize) -> usize {
    v.div_ceil(ALIGN) * ALIGN
}

/// One routed-expert pass over `num_tokens` tokens (device pointers into the rank's buffers).
pub(super) struct GgufRoutedPass<'a> {
    pub(super) experts: &'a GgufMoeExperts,
    /// `[num_tokens, hidden]` FP16.
    pub(super) hidden_in: DevicePtr,
    /// `[num_tokens, top_k]` I32 / FP32.
    pub(super) expert_ids: DevicePtr,
    pub(super) expert_weights: DevicePtr,
    /// `[num_tokens, hidden]` FP32: this rank's columns written, the rest zeroed when `tp > 1`.
    pub(super) out_fp32: DeviceMutPtr,
    pub(super) workspace: DeviceMutPtr,
    pub(super) workspace_bytes: usize,
    pub(super) tp: usize,
    pub(super) rank: usize,
    pub(super) hidden: usize,
    pub(super) inter_local: usize,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) num_tokens: i32,
}

/// W13 -> Q8_1 slice, all-gather of the slices (`tp > 1`), W2 rows into the rank's columns;
/// token chunks sized by the workspace. No host sync and no allocation: graph-capturable.
pub(super) fn gguf_routed_forward(
    sess: &Session,
    comm: Option<&Comm>,
    p: &GgufRoutedPass<'_>,
    stream: OnecatStream,
) -> Result<()> {
    let (tp, hidden, inter_local) = (p.tp.max(1), p.hidden, p.inter_local);
    let k = p.top_k.max(0) as usize;
    let tokens = p.num_tokens.max(0) as usize;
    if tokens == 0 {
        return Ok(());
    }
    if !inter_local.is_multiple_of(32) || !hidden.is_multiple_of(tp) {
        bail!("GGUF MoE: intermediate {inter_local} / hidden {hidden} do not split at tp={tp}");
    }
    let slot_bytes = inter_local / 32 * Q8_1_BLOCK_BYTES;
    let x_row = hidden / 32 * Q8_1_BLOCK_BYTES;
    let local_per_token = k * slot_bytes;
    let gathered_per_token = if tp > 1 { tp * local_per_token } else { 0 };
    let chunk = (p.workspace_bytes.saturating_sub(4 * ALIGN)
        / (x_row + local_per_token + gathered_per_token))
        .min(GGUF_MOE_MAX_CHUNK_TOKENS)
        .min(tokens);
    if chunk == 0 {
        bail!(
            "GGUF MoE: workspace of {} B holds no token",
            p.workspace_bytes
        );
    }
    let gathered_off = align_up(chunk * local_per_token);
    let w13_ws_off = gathered_off + align_up(chunk * gathered_per_token);
    if tp > 1 {
        ops_mem::memset_async(p.out_fp32, 0, tokens * hidden * 4, stream)?;
    }
    let out_rows = hidden / tp;
    let routes = PassRoutes {
        ids: p.expert_ids,
        routes: tokens * k,
    };
    let (w13_table, w2_table) = pass_tables(
        sess,
        p.experts.tables.as_ref(),
        tokens,
        GGUF_STAGE_MIN_TOKENS,
        routes,
        stream,
    )?;
    let mut t0 = 0usize;
    while t0 < tokens {
        let c = chunk.min(tokens - t0);
        let local = p.workspace;
        let ids = p.expert_ids.byte_add(t0 * k * 4).as_typed_ptr::<i32>();
        ops_moe::moe_gguf_w13_q8(
            sess,
            &OnecatMoeGgufW13Desc {
                hidden_states: p.hidden_in.byte_add(t0 * hidden * 2).as_ptr(),
                w13_weight: p.experts.w13.as_ptr(),
                expert_ids: ids,
                inter_q8: local.as_mut_ptr(),
                workspace: p.workspace.byte_add(w13_ws_off).as_mut_ptr(),
                workspace_bytes: p.workspace_bytes.saturating_sub(w13_ws_off),
                num_tokens: c as i32,
                num_experts: p.num_experts,
                top_k: p.top_k,
                hidden_size: hidden as i32,
                intermediate_size: inter_local as i32,
                swiglu_limit: DSV41_SWIGLU_LIMIT,
                w13_type: p.experts.w13_type,
                w13_expert_ptrs: w13_table,
            },
            stream,
        )?;
        let inter_q8 = if tp > 1 {
            let gathered = p.workspace.byte_add(gathered_off);
            ops_comm::all_gather(
                require_comm(comm, "DeepSeek-V4.1 GGUF MoE all_gather")?,
                local.as_const(),
                gathered,
                c * local_per_token,
                // Bytes: the FP16/FP32 low-latency path reserves an all-ones word that
                // Q8_1 data can contain.
                OnecatDtype::ONECAT_DTYPE_UINT8,
                stream,
            )?;
            gathered
        } else {
            local
        };
        ops_moe::moe_gguf_w2_accum(
            sess,
            &OnecatMoeGgufW2Desc {
                inter_q8: inter_q8.as_ptr(),
                w2_weight: p.experts.w2.as_ptr(),
                expert_ids: ids,
                expert_weights: p.expert_weights.byte_add(t0 * k * 4).as_typed_ptr::<f32>(),
                output: p.out_fp32.byte_add(t0 * hidden * 4).as_mut_ptr(),
                num_tokens: c as i32,
                num_slots: (c * k) as i32,
                num_experts: p.num_experts,
                top_k: p.top_k,
                out_rows: out_rows as i32,
                out_ld: hidden as i32,
                out_col_offset: (p.rank * out_rows) as i32,
                intermediate_size: (inter_local * tp) as i32,
                inter_ranks: tp as i32,
                output_fp32: 1,
                w2_type: p.experts.w2_type,
                w2_expert_ptrs: w2_table,
            },
            stream,
        )?;
        t0 += c;
    }
    Ok(())
}

impl DeepseekV41Rank {
    /// Routed experts of a GGUF pack into `d_moe_out_fp32`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gguf_routed(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        g: &GgufMoeExperts,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let pass = GgufRoutedPass {
            experts: g,
            hidden_in: DevicePtr::from_buf(&self.d_block_in),
            expert_ids: DevicePtr::from_buf(&self.d_expert_ids),
            expert_weights: DevicePtr::from_buf(&self.d_expert_weights),
            out_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_fp32),
            workspace: DeviceMutPtr::from_buf(&self.d_workspace),
            workspace_bytes: self.d_workspace.len(),
            tp: self.tp_size,
            rank: self.rank,
            hidden: self.hidden_size.max(0) as usize,
            inter_local: self.moe_inter_local.max(0) as usize,
            num_experts,
            top_k,
            num_tokens,
        };
        gguf_routed_forward(sess, comm, &pass, stream)
    }
}

#[cfg(test)]
#[path = "moe_gguf_tests.rs"]
mod tests;
