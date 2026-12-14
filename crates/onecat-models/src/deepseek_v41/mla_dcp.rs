// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 DCP-Sharded INT8 MLA Indexer (Mode A / Layer-20 Pruning Mode B)
// and DCP-Sharded FP16 Window Ring + INT8 Group-64 MLA Attention + LSE/InvRoPE Combine.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatMlaDcpCombineDesc,
    OnecatMlaDcpInt8AttnDesc, OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc,
    OnecatMlaTopkMergeDesc, OnecatRopeTailDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSV41_CAND_SOURCE_LAYER, DSV41_CAND_TOPK_BLOCKS, DSV41_DCP_CHUNK_ROWS, DSV41_SLIDING_WINDOW,
    DSV41_WIN_RING_LEN, DeepseekV41Layer, MlaIndexerWeights, dsv41_uses_cand_pruning,
    linear_forward_fast,
};

impl DeepseekV41Rank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_indexer_dcp(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        idx: &MlaIndexerWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        linear_forward_fast(
            &idx.wq_b,
            sess,
            DevicePtr::from_buf(&self.d_q_latent),
            DeviceMutPtr::from_buf(&self.d_idx_q),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_mla::rope_apply_tail64_fp16(
            &OnecatRopeTailDesc {
                x_inout: self.d_idx_q.as_mut_ptr(),
                cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                    .as_typed_ptr::<f32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_heads: self.local_idx_heads,
                head_dim: self.idx_dim,
                max_position: self.max_rope_pos,
                pos_offset: 0,
                inverse: false,
            },
            stream,
        )?;
        let wp_desc = OnecatGemmFp16Desc {
            a: self.d_block_in.as_ptr(),
            b: idx.weights_proj.as_ptr(),
            bias: ptr::null(),
            c: self.d_idx_q_weights.as_mut_ptr(),
            m: num_tokens,
            n: self.local_idx_heads,
            k: self.hidden_size,
            alpha: 1.0 / 64.0,
            beta: 0.0,
            out_fp32: true,
            accumulate_fp32: true,
        };
        ops_linear::gemm_fp16(sess, &wp_desc, stream)?;

        let ratio = layer.ratio.max(1);
        let page_size_comp = self.block_size / ratio;
        let max_pages_cap = max_blocks_per_seq * page_size_comp;
        let max_comp_len = ((max_kv_len + ratio - 1) / ratio).min(max_pages_cap).max(1);

        let use_cand_prune = dsv41_uses_cand_pruning(layer.global_id);
        let is_cand_source = layer.global_id == DSV41_CAND_SOURCE_LAYER;
        let dcp = self.dcp_size.max(1);
        let total_idx_heads = self.local_idx_heads * (dcp as i32);

        let active_score_stride = if use_cand_prune {
            ((DSV41_CAND_TOPK_BLOCKS as usize) * 8).min(self.idx_score_stride)
        } else if dcp == 1 {
            (max_comp_len as usize)
                .next_multiple_of(64)
                .min(self.idx_score_stride)
        } else {
            let mc = max_comp_len as usize;
            let est = if mc <= 16_384 {
                mc
            } else {
                ((mc / dcp) + (mc / 16) + 1024).min(mc)
            };
            est.next_multiple_of(64).min(self.idx_score_stride)
        };

        let score_buf_elems = self.d_idx_scores.len() / 2;
        let max_rows_by_scores = score_buf_elems
            .checked_div(active_score_stride)
            .unwrap_or(1)
            .max(1);
        let chunk = self.idx_score_chunk_rows.min(max_rows_by_scores).max(1);
        let total = num_tokens as usize;
        let mut row_start = 0usize;
        while row_start < total {
            let rows = (total - row_start).min(chunk);
            let q_ptr = DevicePtr::from_buf_offset(
                &self.d_idx_q,
                row_start * (self.local_idx_heads as usize) * (self.idx_dim as usize) * 2,
            );
            let w_ptr = DevicePtr::from_buf_offset(
                &self.d_idx_q_weights,
                row_start * (self.local_idx_heads as usize) * 4,
            );
            let t2s_ptr = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
            let pos_ptr = DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
            let tk_out = DeviceMutPtr::from_buf_offset(
                &self.d_idx_topk,
                row_start * (self.idx_topk as usize) * 4,
            );
            let cand_ptr = if use_cand_prune {
                DevicePtr::from_buf_offset(
                    &self.d_cand_blocks,
                    row_start * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
                )
                .as_typed_ptr::<i32>()
            } else {
                ptr::null()
            };

            let (q_for_score, w_for_score, q_is_ag) = if dcp > 1 {
                let tp_comm = require_comm(comm, "DCP MLA indexer Q/W all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    q_ptr,
                    DeviceMutPtr::from_buf(&self.d_idx_q_ag),
                    rows * (self.local_idx_heads as usize) * (self.idx_dim as usize),
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                ops_comm::all_gather(
                    tp_comm,
                    w_ptr,
                    DeviceMutPtr::from_buf(&self.d_idx_w_ag),
                    rows * (self.local_idx_heads as usize),
                    OnecatDtype::ONECAT_DTYPE_FP32,
                    stream,
                )?;
                (
                    DevicePtr::from_buf(&self.d_idx_q_ag),
                    DevicePtr::from_buf(&self.d_idx_w_ag),
                    1i32,
                )
            } else {
                (q_ptr, w_ptr, 0i32)
            };

            ops_mla::attn_mla_index_score_int8_dcp(
                sess,
                &OnecatMlaIndexInt8Desc {
                    q_idx_fp16: q_for_score.as_ptr(),
                    k_idx_cache_i8: self.k_idx_i8[idx.idx_cache_slot].as_ptr(),
                    k_idx_scales_fp32: DevicePtr::from_buf(&self.k_idx_scales[idx.idx_cache_slot])
                        .as_typed_ptr::<f32>(),
                    q_weights_fp32: w_for_score.as_typed_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                    positions: pos_ptr.as_typed_ptr::<i32>(),
                    cand_blocks: cand_ptr,
                    out_scores_fp16: self.d_idx_scores.as_mut_ptr(),
                    out_blk_max_fp16: if is_cand_source && !use_cand_prune {
                        self.d_idx_blk_max.as_mut_ptr()
                    } else {
                        ptr::null_mut()
                    },
                    out_owned_lb: if use_cand_prune {
                        ptr::null_mut()
                    } else {
                        DeviceMutPtr::from_buf(&self.d_idx_owned_lb).as_typed_mut_ptr::<i32>()
                    },
                    out_owned_counts: if use_cand_prune {
                        ptr::null_mut()
                    } else {
                        DeviceMutPtr::from_buf(&self.d_idx_owned_counts).as_typed_mut_ptr::<i32>()
                    },
                    num_seqs,
                    num_rows: rows as i32,
                    idx_heads: total_idx_heads,
                    page_size_comp,
                    max_blocks_per_seq,
                    max_owned_blocks: if use_cand_prune {
                        0
                    } else {
                        max_blocks_per_seq
                    },
                    ratio,
                    max_comp_len,
                    score_stride: active_score_stride as i32,
                    num_cand_blocks: if use_cand_prune {
                        DSV41_CAND_TOPK_BLOCKS
                    } else {
                        0
                    },
                    dcp_size: dcp as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    q_is_ag_layout: q_is_ag,
                },
                stream,
            )?;

            // Token Top-512 selection (local radix + NVLink AllGather + exact merge when DCP > 1).
            ops_mla::attn_mla_index_topk_local(
                &OnecatMlaTopkLocalDesc {
                    scores_fp16: self.d_idx_scores.as_ptr(),
                    token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                    positions: pos_ptr.as_typed_ptr::<i32>(),
                    owned_lb: if use_cand_prune {
                        ptr::null()
                    } else {
                        DevicePtr::from_buf(&self.d_idx_owned_lb).as_typed_ptr::<i32>()
                    },
                    owned_counts: if use_cand_prune {
                        ptr::null()
                    } else {
                        DevicePtr::from_buf(&self.d_idx_owned_counts).as_typed_ptr::<i32>()
                    },
                    cand_blocks: cand_ptr,
                    out_topk_i32: if dcp > 1 {
                        ptr::null_mut()
                    } else {
                        tk_out.as_typed_mut_ptr::<i32>()
                    },
                    out_pairs_u64: if dcp > 1 {
                        DeviceMutPtr::from_buf(&self.d_idx_pairs_local).as_typed_mut_ptr::<u64>()
                    } else {
                        ptr::null_mut()
                    },
                    num_rows: rows as i32,
                    score_stride: active_score_stride as i32,
                    max_owned_blocks: if use_cand_prune {
                        0
                    } else {
                        max_blocks_per_seq
                    },
                    page_size_comp,
                    ratio,
                    elem_group_size: 1,
                    num_cand_blocks: if use_cand_prune {
                        DSV41_CAND_TOPK_BLOCKS
                    } else {
                        0
                    },
                    topk: self.idx_topk,
                },
                stream,
            )?;
            if dcp > 1 {
                let tp_comm = require_comm(comm, "DCP MLA indexer topk pairs all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    DevicePtr::from_buf(&self.d_idx_pairs_local),
                    DeviceMutPtr::from_buf(&self.d_idx_pairs_ag),
                    rows * (self.idx_topk as usize) * 8,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                ops_mla::attn_mla_index_topk_merge(
                    &OnecatMlaTopkMergeDesc {
                        gathered_pairs_u64: DevicePtr::from_buf(&self.d_idx_pairs_ag)
                            .as_typed_ptr::<u64>(),
                        out_topk_i32: tk_out.as_typed_mut_ptr::<i32>(),
                        num_rows: rows as i32,
                        dcp_size: dcp as i32,
                        topk: self.idx_topk,
                        sort_ascending: 1,
                    },
                    stream,
                )?;
            }

            // Layer 20 also extracts top-2048 8-token candidate blocks for Layers 24/28/32/36!
            if is_cand_source && !use_cand_prune {
                let cand_out = DeviceMutPtr::from_buf_offset(
                    &self.d_cand_blocks,
                    row_start * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
                );
                let blk_stride = (active_score_stride / 8).max(1) as i32;
                ops_mla::attn_mla_index_topk_local(
                    &OnecatMlaTopkLocalDesc {
                        scores_fp16: self.d_idx_blk_max.as_ptr(),
                        token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                        positions: pos_ptr.as_typed_ptr::<i32>(),
                        owned_lb: DevicePtr::from_buf(&self.d_idx_owned_lb).as_typed_ptr::<i32>(),
                        owned_counts: DevicePtr::from_buf(&self.d_idx_owned_counts)
                            .as_typed_ptr::<i32>(),
                        cand_blocks: ptr::null(),
                        out_topk_i32: if dcp > 1 {
                            ptr::null_mut()
                        } else {
                            cand_out.as_typed_mut_ptr::<i32>()
                        },
                        out_pairs_u64: if dcp > 1 {
                            DeviceMutPtr::from_buf(&self.d_idx_pairs_local)
                                .as_typed_mut_ptr::<u64>()
                        } else {
                            ptr::null_mut()
                        },
                        num_rows: rows as i32,
                        score_stride: blk_stride,
                        max_owned_blocks: max_blocks_per_seq,
                        page_size_comp,
                        ratio,
                        elem_group_size: 8,
                        num_cand_blocks: 0,
                        topk: DSV41_CAND_TOPK_BLOCKS,
                    },
                    stream,
                )?;
                if dcp > 1 {
                    let tp_comm = require_comm(comm, "DCP Layer-20 cand_blocks all_gather")?;
                    ops_comm::all_gather(
                        tp_comm,
                        DevicePtr::from_buf(&self.d_idx_pairs_local),
                        DeviceMutPtr::from_buf(&self.d_idx_pairs_ag),
                        rows * (DSV41_CAND_TOPK_BLOCKS as usize) * 8,
                        OnecatDtype::ONECAT_DTYPE_UINT8,
                        stream,
                    )?;
                    ops_mla::attn_mla_index_topk_merge(
                        &OnecatMlaTopkMergeDesc {
                            gathered_pairs_u64: DevicePtr::from_buf(&self.d_idx_pairs_ag)
                                .as_typed_ptr::<u64>(),
                            out_topk_i32: cand_out.as_typed_mut_ptr::<i32>(),
                            num_rows: rows as i32,
                            dcp_size: dcp as i32,
                            topk: DSV41_CAND_TOPK_BLOCKS,
                            sort_ascending: 1,
                        },
                        stream,
                    )?;
                }
            }

            row_start += rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        direct_ring_write: bool,
        rope_cache_ptr: DevicePtr,
        softmax_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let (comp_i8_ptr, comp_sc_ptr, has_comp) = if layer.ratio > 0 {
            if let Some(cslot) = layer.comp_cache_slot {
                (
                    DevicePtr::from_buf(&self.comp_kv_i8[cslot]),
                    DevicePtr::from_buf(&self.comp_kv_scales[cslot]),
                    true,
                )
            } else {
                (DevicePtr::null(), DevicePtr::null(), false)
            }
        } else {
            (DevicePtr::null(), DevicePtr::null(), false)
        };

        let use_dcp = has_comp && self.dcp_size > 1;
        let active_dcp = if use_dcp { self.dcp_size } else { 1 };
        let active_rank = if use_dcp { self.dcp_rank } else { 0 };
        let group2_layout = i32::from(
            self.local_o_groups == 2 && self.local_q_heads == 16 && (self.o_lora_rank & 7) == 0,
        );
        let q_row_bytes = (self.local_q_heads as usize) * (self.head_dim as usize) * 2;
        let lse_row_bytes = (self.local_q_heads as usize) * 4;
        let kv_normed_ptr = if direct_ring_write {
            ptr::null()
        } else {
            self.d_kv_latent.as_ptr()
        };

        let total = num_tokens as usize;
        let mut row_start = 0usize;
        while row_start < total {
            let rows = (total - row_start).min(DSV41_DCP_CHUNK_ROWS);
            let o_slice_bytes = rows * q_row_bytes;
            let lse_slice_bytes = rows * lse_row_bytes;
            let slot_bytes = (o_slice_bytes + lse_slice_bytes).next_multiple_of(16);

            let q_chunk = DevicePtr::from_buf_offset(&self.d_q_full, row_start * q_row_bytes);
            let q_for_attn = if use_dcp {
                let tp_comm = require_comm(comm, "DCP MLA Q all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    q_chunk,
                    DeviceMutPtr::from_buf(&self.d_dcp_q_ag),
                    rows * (self.local_q_heads as usize) * (self.head_dim as usize),
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_dcp_q_ag)
            } else {
                q_chunk
            };

            let t2s_chunk = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
            let pos_chunk = DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
            let topk_chunk = if has_comp {
                DevicePtr::from_buf_offset(
                    &self.d_idx_topk,
                    row_start * (self.idx_topk as usize) * 4,
                )
                .as_typed_ptr::<i32>()
            } else {
                ptr::null()
            };

            ops_mla::attn_mla_dcp_int8(
                sess,
                &OnecatMlaDcpInt8AttnDesc {
                    q_fp16: q_for_attn.as_ptr(),
                    win_ring_fp16: self.win_ring_caches[layer.win_cache_slot].as_ptr(),
                    kv_normed_fp16: kv_normed_ptr,
                    comp_cache_i8: comp_i8_ptr.as_ptr(),
                    comp_scales_fp32: comp_sc_ptr.as_typed_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: t2s_chunk.as_typed_ptr::<i32>(),
                    query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_ptr::<i32>(),
                    state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    topk_indices: topk_chunk,
                    out_local_fp16: self.d_dcp_o_lse_send.as_mut_ptr(),
                    lse_local_fp32: DeviceMutPtr::from_buf_offset(
                        &self.d_dcp_o_lse_send,
                        o_slice_bytes,
                    )
                    .as_typed_mut_ptr::<f32>(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    peer_stride_bytes: slot_bytes as i64,
                    num_tokens: rows as i32,
                    token_offset: row_start as i32,
                    local_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    ratio: if has_comp { layer.ratio } else { 0 },
                    window_size: DSV41_SLIDING_WINDOW,
                    win_ring_len: DSV41_WIN_RING_LEN,
                    topk: if has_comp { self.idx_topk } else { 0 },
                    dcp_size: active_dcp as i32,
                    dcp_rank: active_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    softmax_scale,
                },
                stream,
            )?;

            let (out_partials, lse_partials, combine_stride) = if use_dcp {
                let send_bytes = active_dcp * slot_bytes;
                let tp_comm = require_comm(comm, "DCP MLA O+LSE all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    DevicePtr::from_buf(&self.d_dcp_o_lse_send),
                    DeviceMutPtr::from_buf(&self.d_dcp_o_lse_recv),
                    send_bytes,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                let my_base = self.dcp_rank * slot_bytes;
                (
                    DevicePtr::from_buf_offset(&self.d_dcp_o_lse_recv, my_base),
                    DevicePtr::from_buf_offset(&self.d_dcp_o_lse_recv, my_base + o_slice_bytes),
                    send_bytes as i64,
                )
            } else {
                (
                    DevicePtr::from_buf(&self.d_dcp_o_lse_send),
                    DevicePtr::from_buf_offset(&self.d_dcp_o_lse_send, o_slice_bytes),
                    slot_bytes as i64,
                )
            };

            ops_mla::attn_mla_dcp_combine_invrope(
                &OnecatMlaDcpCombineDesc {
                    out_partials_fp16: out_partials.as_ptr(),
                    lse_partials_fp32: lse_partials.as_typed_ptr::<f32>(),
                    attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                    cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                    positions: pos_chunk.as_typed_ptr::<i32>(),
                    out_fp16: self.d_attn_out.as_mut_ptr(),
                    peer_stride_bytes: combine_stride,
                    num_tokens: rows as i32,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    num_shards: active_dcp as i32,
                    max_position: self.max_rope_pos,
                    group2_layout,
                    out_group_stride_tokens: num_tokens,
                    out_token_offset: row_start as i32,
                },
                stream,
            )?;

            row_start += rows;
        }
        Ok(())
    }
}
