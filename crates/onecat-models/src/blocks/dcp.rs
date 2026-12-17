// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Decode Context Parallelism (`DcpAttentionState`) &
// Backward-Compatible Vocab-Parallel Embedding (`VocabParallelEmbed`) blocks (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDcpLseCombineDesc, OnecatDcpPagedLseDesc,
    OnecatDcpSlotMapDesc, OnecatDtype, OnecatStream, Session,
};
use onecat_weights::WeightArena;

use super::{PagedKvArena, require_comm};

/// Inputs for one DCP-sharded paged / QSA-sparse attention dispatch.
pub struct DcpAttentionArgs<'a> {
    pub q: DevicePtr,
    pub kv_arena: &'a PagedKvArena,
    pub kv_layer_idx: usize,
    pub block_table: DevicePtr,
    pub topk_pages: DevicePtr,
    pub seq_lens: DevicePtr,
    pub query_start_loc: DevicePtr,
    pub query_positions: DevicePtr,
    pub q_gate: DevicePtr,
    pub output: DeviceMutPtr,
    pub workspace: DeviceMutPtr,
    pub workspace_bytes: usize,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
    pub topk_num_pages: i32,
    pub softmax_scale: f32,
    pub is_causal: bool,
}

/// Pre-allocated per-rank Decode Context Parallelism (DCP) state for MoE models with
/// `num_key_value_heads < tp_size` (`dcp_size = tp_size / num_key_value_heads`).
pub struct DcpAttentionState {
    pub rank: usize,
    pub tp_size: usize,
    pub dcp_size: usize,
    pub dcp_rank: usize,
    pub group_base_rank: usize,
    pub local_q_heads: i32,
    pub head_dim: i32,
    pub max_step_tokens: usize,
    d_mapped_slots: DeviceBuffer,
    d_q_ag: DeviceBuffer,
    d_o_lse_send: DeviceBuffer,
    d_o_lse_recv: DeviceBuffer,
}

impl DcpAttentionState {
    /// Returns `(o_slice_bytes, slot_bytes)` for one peer's contiguous 16B-aligned `(O_fp16, LSE_fp32)`.
    #[inline]
    pub fn slot_bytes(num_tokens: usize, local_q_heads: usize, head_dim: usize) -> (usize, usize) {
        let o_slice = num_tokens * local_q_heads * head_dim * 2;
        let slot = (o_slice + num_tokens * local_q_heads * 4).next_multiple_of(16);
        (o_slice, slot)
    }

    /// Exact scratch VRAM bytes allocated by [`Self::alloc`] for a given step geometry.
    #[inline]
    pub fn scratch_vram_bytes(
        tp_size: usize,
        dcp_size: usize,
        max_step_tokens: usize,
        local_q_heads: usize,
        head_dim: usize,
    ) -> usize {
        if dcp_size <= 1 {
            return 0;
        }
        let q_slice = max_step_tokens * local_q_heads * head_dim * 2;
        let (_, slot_bytes) = Self::slot_bytes(max_step_tokens, local_q_heads, head_dim);
        let send_bytes = if dcp_size == 2 {
            slot_bytes
        } else {
            dcp_size * slot_bytes
        };
        max_step_tokens * 4 + tp_size * q_slice + dcp_size * slot_bytes + tp_size * send_bytes
    }

    /// Allocates all pre-sized GPU scratch buffers required by DCP attention (zero runtime malloc).
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        sess: &Session,
        rank: usize,
        tp_size: usize,
        dcp_size: usize,
        max_step_tokens: usize,
        local_q_heads: i32,
        head_dim: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        if dcp_size < 2 || !dcp_size.is_power_of_two() || !tp_size.is_multiple_of(dcp_size) {
            bail!("DcpAttentionState::alloc: invalid tp_size={tp_size} dcp_size={dcp_size}");
        }
        if rank >= tp_size || local_q_heads <= 0 || head_dim <= 0 {
            bail!(
                "DcpAttentionState::alloc: invalid rank={rank} tp={tp_size} hq={local_q_heads} d={head_dim}"
            );
        }
        let max_t = max_step_tokens.max(1);
        let q_slice = max_t * (local_q_heads as usize) * (head_dim as usize) * 2;
        let (_, max_slot) = Self::slot_bytes(max_t, local_q_heads as usize, head_dim as usize);
        let max_send = if dcp_size == 2 {
            max_slot
        } else {
            dcp_size * max_slot
        };
        Ok(Self {
            rank,
            tp_size,
            dcp_size,
            dcp_rank: rank % dcp_size,
            group_base_rank: (rank / dcp_size) * dcp_size,
            local_q_heads,
            head_dim,
            max_step_tokens: max_t,
            d_mapped_slots: sess.alloc_zeroed(max_t * 4, stream)?,
            d_q_ag: sess.alloc_buffer(tp_size * q_slice)?,
            d_o_lse_send: sess.alloc_buffer(dcp_size * max_slot)?,
            d_o_lse_recv: sess.alloc_buffer(tp_size * max_send)?,
        })
    }

    /// Maps virtual `slot_mapping` to physical local slots for `kv_arena` (`-1` for peer blocks).
    pub fn map_slots(
        &self,
        virtual_slots: DevicePtr,
        num_tokens: i32,
        kv_arena: &PagedKvArena,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if (num_tokens as usize) > self.max_step_tokens {
            bail!(
                "DcpAttentionState::map_slots: num_tokens={num_tokens} > max={}",
                self.max_step_tokens
            );
        }
        ops_attn::attn_dcp_map_slots(
            &OnecatDcpSlotMapDesc {
                virtual_slots: virtual_slots.as_typed_ptr::<i32>(),
                phys_slots: DeviceMutPtr::from_buf(&self.d_mapped_slots).as_typed_mut_ptr::<i32>(),
                num_tokens,
                block_size: kv_arena.block_size,
                dcp_size: self.dcp_size as i32,
                dcp_rank: self.dcp_rank as i32,
                virtual_dummy_block: kv_arena.dummy_block,
                phys_dummy_block: kv_arena.phys_dummy_block,
            },
            stream,
        )?;
        Ok(DevicePtr::from_buf(&self.d_mapped_slots))
    }

    /// Executes exact DCP-sharded attention (`AllGather Q -> local sharded paged LSE ->
    /// AllGather (O, LSE) -> exact FP32 LSE combine + optional fused q_gate sigmoid`).
    pub fn forward_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        args: &DcpAttentionArgs<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        if args.num_seqs <= 0 || args.num_tokens <= 0 {
            return Ok(());
        }
        let num_tokens_u = args.num_tokens as usize;
        if num_tokens_u > self.max_step_tokens {
            bail!(
                "DcpAttentionState::forward_attention: num_tokens={} > max={}",
                args.num_tokens,
                self.max_step_tokens
            );
        }
        let comm_ref = require_comm(comm, "DcpAttentionState::forward_attention")?;
        let hq = self.local_q_heads as usize;
        let d = self.head_dim as usize;
        let q_elems = num_tokens_u * hq * d;
        let (o_slice_bytes, slot_bytes) = Self::slot_bytes(num_tokens_u, hq, d);

        let q_bytes = q_elems * 2;
        let q_group = if self.dcp_size == 2 {
            let peer_sub = 1 - self.dcp_rank;
            let peer_rank = (self.group_base_rank + peer_sub) as i32;
            ops_comm::pair_exchange(
                comm_ref,
                args.q,
                DeviceMutPtr::from_buf_offset(&self.d_q_ag, peer_sub * q_bytes),
                DeviceMutPtr::from_buf_offset(&self.d_q_ag, self.dcp_rank * q_bytes),
                q_bytes,
                peer_rank,
                stream,
            )?;
            DevicePtr::from_buf(&self.d_q_ag)
        } else {
            ops_comm::all_gather(
                comm_ref,
                args.q,
                DeviceMutPtr::from_buf(&self.d_q_ag),
                q_elems,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            DevicePtr::from_buf_offset(&self.d_q_ag, self.group_base_rank * q_bytes)
        };

        let kv = &args.kv_arena.layers[args.kv_layer_idx];
        let ks = DevicePtr::from_opt_buf(kv.k_scales.as_ref());
        let vs = DevicePtr::from_opt_buf(kv.v_scales.as_ref());
        let out_base = DeviceMutPtr::from_buf(&self.d_o_lse_send);
        let lse_base = DeviceMutPtr::from_buf_offset(&self.d_o_lse_send, o_slice_bytes);

        let desc = OnecatDcpPagedLseDesc {
            q: q_group.as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            k_scales: ks.as_typed_ptr::<f32>(),
            v_scales: vs.as_typed_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            topk_pages: args.topk_pages.as_typed_ptr::<i32>(),
            seq_lens: args.seq_lens.as_typed_ptr::<i32>(),
            query_start_loc: args.query_start_loc.as_typed_ptr::<i32>(),
            query_positions: args.query_positions.as_typed_ptr::<i32>(),
            out_local: out_base.as_mut_ptr(),
            lse_local: lse_base.as_typed_mut_ptr::<f32>(),
            workspace: args.workspace.as_mut_ptr(),
            workspace_bytes: args.workspace_bytes,
            peer_stride_bytes: slot_bytes as i64,
            num_seqs: args.num_seqs,
            num_tokens: args.num_tokens,
            max_q_len: args.max_q_len,
            max_kv_len: args.max_kv_len,
            max_blocks_per_seq: args.max_blocks_per_seq,
            topk_num_pages: args.topk_num_pages,
            dcp_size: self.dcp_size as i32,
            dcp_rank: self.dcp_rank as i32,
            virtual_dummy_block: args.kv_arena.dummy_block,
            phys_dummy_block: args.kv_arena.phys_dummy_block,
            local_q_heads: self.local_q_heads,
            num_kv_heads: args.kv_arena.local_kv_heads,
            head_dim: self.head_dim,
            block_size: args.kv_arena.block_size,
            softmax_scale: args.softmax_scale,
            kv_codec: args.kv_arena.kv_codec,
            is_causal: args.is_causal,
        };
        let total_rows = args.num_tokens * self.local_q_heads;
        let can_fused_splitk = self.dcp_size == 2
            && self.head_dim == 256
            && total_rows <= 384
            && ((args.output.as_mut_ptr() as usize) & 15) == 0
            && ((args.q_gate.as_ptr() as usize) & 15) == 0
            && ops_comm::DirectPushMailbox::query(comm_ref).is_some();
        let deferred_splitk = if can_fused_splitk {
            ops_attn::attn_dcp_paged_lse_defer_splitk(sess, &desc, stream)?
        } else {
            ops_attn::attn_dcp_paged_lse(sess, &desc, stream)?;
            None
        };

        if self.dcp_size == 2 {
            let peer_sub = 1 - self.dcp_rank;
            let peer_rank = (self.group_base_rank + peer_sub) as i32;
            let loc_off = self.dcp_rank * slot_bytes;
            let peer_off = peer_sub * slot_bytes;
            if let Some((split_o, split_lse, num_splits)) = deferred_splitk {
                ops_comm::pair_dcp_splitk_reduce_combine_fp16(
                    comm_ref,
                    &ops_comm::PairDcpSplitkCombineArgs {
                        split_o,
                        split_lse,
                        send_o: DevicePtr::from_buf_offset(&self.d_o_lse_send, peer_off),
                        send_lse: DevicePtr::from_buf_offset(
                            &self.d_o_lse_send,
                            peer_off + o_slice_bytes,
                        ),
                        self_o: DevicePtr::from_buf_offset(&self.d_o_lse_send, loc_off),
                        self_lse: DevicePtr::from_buf_offset(
                            &self.d_o_lse_send,
                            loc_off + o_slice_bytes,
                        ),
                        q_gate: args.q_gate,
                        output: args.output,
                        num_tokens: args.num_tokens,
                        local_q_heads: self.local_q_heads,
                        head_dim: self.head_dim,
                        num_splits,
                        self_sub: self.dcp_rank as i32,
                        peer_rank,
                    },
                    stream,
                )?;
                return Ok(());
            }
            if ops_comm::try_pair_dcp_lse_combine_fp16(
                comm_ref,
                &ops_comm::PairDcpLseCombineArgs {
                    send_o: DevicePtr::from_buf_offset(&self.d_o_lse_send, peer_off),
                    send_lse: DevicePtr::from_buf_offset(
                        &self.d_o_lse_send,
                        peer_off + o_slice_bytes,
                    ),
                    self_o: DevicePtr::from_buf_offset(&self.d_o_lse_send, loc_off),
                    self_lse: DevicePtr::from_buf_offset(
                        &self.d_o_lse_send,
                        loc_off + o_slice_bytes,
                    ),
                    q_gate: args.q_gate,
                    output: args.output,
                    total_rows,
                    head_dim: self.head_dim,
                    peer_rank,
                },
                stream,
            )? {
                return Ok(());
            }
        }

        let (o0, l0, peer_o, peer_l, stride) = if self.dcp_size == 2 {
            let peer_sub = 1 - self.dcp_rank;
            let peer_rank = (self.group_base_rank + peer_sub) as i32;
            ops_comm::pair_exchange(
                comm_ref,
                DevicePtr::from_buf_offset(&self.d_o_lse_send, peer_sub * slot_bytes),
                DeviceMutPtr::from_buf(&self.d_o_lse_recv),
                DeviceMutPtr::null(),
                slot_bytes,
                peer_rank,
                stream,
            )?;
            let loc_off = self.dcp_rank * slot_bytes;
            (
                DevicePtr::from_buf_offset(&self.d_o_lse_send, loc_off).as_ptr(),
                DevicePtr::from_buf_offset(&self.d_o_lse_send, loc_off + o_slice_bytes)
                    .as_typed_ptr::<f32>(),
                DevicePtr::from_buf(&self.d_o_lse_recv).as_ptr(),
                DevicePtr::from_buf_offset(&self.d_o_lse_recv, o_slice_bytes).as_typed_ptr::<f32>(),
                0i64,
            )
        } else {
            let send_bytes = self.dcp_size * slot_bytes;
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(&self.d_o_lse_send),
                DeviceMutPtr::from_buf(&self.d_o_lse_recv),
                send_bytes / 4,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
            let base_off = self.group_base_rank * send_bytes + self.dcp_rank * slot_bytes;
            (
                DevicePtr::from_buf_offset(&self.d_o_lse_recv, base_off).as_ptr(),
                DevicePtr::from_buf_offset(&self.d_o_lse_recv, base_off + o_slice_bytes)
                    .as_typed_ptr::<f32>(),
                std::ptr::null(),
                std::ptr::null(),
                send_bytes as i64,
            )
        };
        ops_attn::attn_dcp_lse_combine(
            &OnecatDcpLseCombineDesc {
                out_partials: o0,
                lse_partials: l0,
                peer_out_base: peer_o,
                peer_lse_base: peer_l,
                q_gate: args.q_gate.as_ptr(),
                output: args.output.as_mut_ptr(),
                peer_stride_bytes: stride,
                num_tokens: args.num_tokens,
                num_q_heads: self.local_q_heads,
                head_dim: self.head_dim,
                num_shards: self.dcp_size as i32,
            },
            stream,
        )
    }
}

/// Backward-compatible TP vocab-parallel embedding (`[V_local, H]` auto-detected vs `[V, H]`).
pub struct VocabParallelEmbed {
    weight: DevicePtr,
    vocab_size: i32,
    vocab_local: i32,
    vocab_offset: i32,
    hidden_size: i32,
    rank: usize,
    tp_size: usize,
    sharded: bool,
    d_local_ids: Option<DeviceBuffer>,
}

impl VocabParallelEmbed {
    /// Classifies an `embed_tokens.weight` tensor `dim0` into `(vocab_local, vocab_offset, sharded)`.
    pub fn classify_shape(
        dim0: i64,
        vocab_size: i32,
        rank: usize,
        tp_size: usize,
    ) -> Result<(i32, i32, bool)> {
        let n = dim0 as i32;
        if n == vocab_size {
            Ok((vocab_size, 0, false))
        } else if tp_size > 1 && n > 0 && n * (tp_size as i32) == vocab_size {
            Ok((n, (rank as i32) * n, true))
        } else {
            bail!(
                "unexpected embed_tokens.weight dim0={dim0} for vocab_size={vocab_size} tp={tp_size}"
            );
        }
    }

    /// Resolves `embed_tokens.weight` from `arena`, auto-detecting replicated vs TP-sharded layout.
    pub fn resolve_from_arena(
        arena: &WeightArena,
        key: &str,
        vocab_size: i32,
        hidden_size: i32,
        rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        let (meta, raw) = arena.get(key)?;
        let dim0 = meta.shape.first().copied().unwrap_or(vocab_size as i64);
        let (vocab_local, vocab_offset, sharded) =
            Self::classify_shape(dim0, vocab_size, rank, tp_size)?;
        Ok(Self {
            weight: DevicePtr::from_raw(raw),
            vocab_size,
            vocab_local,
            vocab_offset,
            hidden_size,
            rank,
            tp_size,
            sharded,
            d_local_ids: None,
        })
    }

    /// Allocates the tiny `[max_step_tokens]` INT32 token-ID map buffer when `sharded == true`.
    pub fn alloc_scratch(
        &mut self,
        sess: &Session,
        max_step_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.sharded {
            let cap = max_step_tokens.max(1);
            self.d_local_ids = Some(sess.alloc_zeroed(cap * 4, stream)?);
        }
        Ok(())
    }

    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.sharded
    }
    #[inline]
    pub fn weight_ptr(&self) -> DevicePtr {
        self.weight
    }
    #[inline]
    pub fn vocab_local(&self) -> i32 {
        self.vocab_local
    }
    #[inline]
    pub fn vocab_offset(&self) -> i32 {
        self.vocab_offset
    }

    /// Per-GPU FP16 VRAM bytes saved by vocab-parallel sharding (`0` when replicated).
    #[inline]
    pub fn saved_vram_bytes(&self) -> usize {
        if self.sharded {
            ((self.vocab_size - self.vocab_local).max(0) as usize) * (self.hidden_size as usize) * 2
        } else {
            0
        }
    }

    /// Looks up FP16 token embeddings into `output [num_tokens, hidden_size]`.
    pub fn lookup(
        &self,
        comm: Option<&Comm>,
        token_ids: DevicePtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lookup_with_scratch(comm, token_ids, output, None, num_tokens, stream)
    }

    /// Thread-safe FP16 token embedding lookup using a caller-owned `local_ids_scratch` buffer when
    /// sharded (or `self.d_local_ids` when `None`), allowing concurrent Main Path + Prefill Lane calls.
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_with_scratch(
        &self,
        comm: Option<&Comm>,
        token_ids: DevicePtr,
        output: DeviceMutPtr,
        local_ids_scratch: Option<&DeviceBuffer>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        if !self.sharded {
            return ops_tensor::embedding_lookup_fp16(
                token_ids,
                self.weight,
                output,
                num_tokens,
                self.hidden_size,
                self.vocab_size,
                stream,
            );
        }
        let d_ids = match local_ids_scratch {
            Some(buf) => buf,
            None => self
                .d_local_ids
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("VocabParallelEmbed: alloc_scratch required"))?,
        };
        let need_bytes = (num_tokens as usize) * 4;
        if d_ids.len() < need_bytes {
            bail!(
                "VocabParallelEmbed: local_ids scratch {} B < required {} B for num_tokens={num_tokens}",
                d_ids.len(),
                need_bytes
            );
        }
        ops_attn::attn_dcp_map_slots(
            &OnecatDcpSlotMapDesc {
                virtual_slots: token_ids.as_typed_ptr::<i32>(),
                phys_slots: DeviceMutPtr::from_buf(d_ids).as_typed_mut_ptr::<i32>(),
                num_tokens,
                block_size: self.vocab_local,
                dcp_size: self.tp_size as i32,
                dcp_rank: self.rank as i32,
                virtual_dummy_block: -1,
                phys_dummy_block: 0,
            },
            stream,
        )?;
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(d_ids),
            self.weight,
            output,
            num_tokens,
            self.hidden_size,
            self.vocab_local,
            stream,
        )?;
        let n_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let comm_ref = require_comm(comm, "VocabParallelEmbed::lookup")?;
        ops_comm::all_reduce(
            comm_ref,
            output.as_const(),
            output,
            n_elems,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcp_slot_and_vocab_parallel_embed_unit_checks() {
        assert_eq!(DcpAttentionState::slot_bytes(1, 4, 256), (2048, 2064));
        let (o_4k, slot_4k) = DcpAttentionState::slot_bytes(4096, 4, 256);
        assert_eq!(o_4k, 8 * 1024 * 1024);
        assert!(slot_4k < 16 * 1024 * 1024 && slot_4k.is_multiple_of(16));
        let scratch = DcpAttentionState::scratch_vram_bytes(4, 2, 4096, 4, 256);
        assert!(scratch > 80 * 1024 * 1024 && scratch < 85 * 1024 * 1024);
        assert_eq!(DcpAttentionState::scratch_vram_bytes(4, 1, 4096, 4, 256), 0);
        assert_eq!(
            VocabParallelEmbed::classify_shape(248_320, 248_320, 2, 4).unwrap(),
            (248_320, 0, false)
        );
        let (vl, vo, sh) = VocabParallelEmbed::classify_shape(62_080, 248_320, 2, 4).unwrap();
        assert_eq!((vl, vo, sh), (62_080, 124_160, true));
        assert_eq!(((248_320 - vl) as usize) * 2048 * 2, 762_839_040);
        assert_eq!(((248_320 - vl) as usize) * 5120 * 2, 1_907_097_600);
        assert!(VocabParallelEmbed::classify_shape(100_000, 248_320, 0, 4).is_err());
        assert!(VocabParallelEmbed::classify_shape(62_080, 248_320, 0, 1).is_err());
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VocabParallelEmbed>();
        assert_send_sync::<DcpAttentionState>();
    }
}
