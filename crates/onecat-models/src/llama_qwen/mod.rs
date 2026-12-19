// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic Llama 3 / Qwen2.5 / Qwen3 / Qwen3.6 / Mistral Dense GQA Rank Runner.
//
// Built on shared `blocks::{PagedKvArena, StepDeviceStaging, UnifiedLmHead, NgramLookupDrafter}`:
//   - Supports FP16, FP8-block, NVFP4, WNA16 (AWQ/GPTQ/W4A16/W8A16), and native 15-format GGUF
//   - Optional QKV biases, QK-RMSNorm, attention output gate, and model-free N-gram speculation
//   - Zero runtime cudaMalloc: fixed device buffers for CUDA-Graph-capturable decode & verify

mod forward;
mod weights;

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr,
    OnecatStream, Session,
};
use onecat_plan::{AccelerationProfile, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_vision::resolve_mrope_config;
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::{
    LmHeadConfig, LmHeadWeight, NgramLookupDrafter, PagedKvArena, PoolingStrategy,
    StepDeviceStaging, StepStagingConfig, UnifiedLmHead, VisionBridge, build_dummy_embed_step,
    pool_and_normalize, read_fp16_hidden_f32, resolve_max_batch,
};
use crate::{
    GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput, VisionStepInput,
};

use self::weights::{LlamaQwenLayerWeights, resolve_llama_qwen_kv_blocks, resolve_weights};

pub struct LlamaQwenRank {
    lora: crate::blocks::lora::LoraPool,
    // Keep WeightArena alive for the full lifetime of bound DevicePtr handles.
    _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) accel: AccelerationProfile,

    // Per-rank model dimensions
    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) inter_local: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) rotary_dim: i32,
    pub(super) rope_theta: f32,
    pub(super) mrope_section: [i32; 3],
    pub(super) mrope_interleaved: bool,
    pub(super) rms_eps: f32,
    pub(super) gemma_rms_norm: bool,

    // Capacity & CUDA Graph padding sentinel
    pub(super) max_batch: usize,
    pub(super) graph_max_kv_len: i32,

    // Bound weights into `_arena`
    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    layers: Vec<LlamaQwenLayerWeights>,

    // Shared runtime blocks
    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) ngram_drafter: Option<NgramLookupDrafter>,
    pub(super) vision_bridge: Option<VisionBridge>,
    pub(super) pending_vision: Vec<VisionStepInput>,

    // Fixed activation scratch buffers
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_fused_proj: DeviceBuffer,
    pub(super) d_q: DeviceBuffer,
    pub(super) d_gate: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_mlp_aux: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

impl LlamaQwenRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp_size = plan.tp_size;
        let hidden_size = model_cfg.hidden_size as i32;
        let vocab_size = model_cfg.vocab_size as i32;
        let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
        let local_kv_heads = (model_cfg.num_key_value_heads / tp_size).max(1) as i32;
        let head_dim = model_cfg.head_dim as i32;
        let rotary_dim = model_cfg.rotary_dim as i32;
        let block_size = plan.block_size as i32;

        if local_q_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 || rotary_dim % 2 != 0 {
            bail!(
                "invalid LlamaQwenRank head dims: q_heads={local_q_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}"
            );
        }

        // 1. Bind all weights from WeightArena
        let resolved = resolve_weights(&arena, model_cfg, plan, rank)?;
        let inter_local = resolved.inter_local;
        let num_layers = resolved.layers.len();

        // 2. Initialize FP64-computed RoPE cos/sin table on GPU
        let stream = sess.compute_stream();
        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache =
            sess.alloc_buffer(max_pos * (rotary_dim as usize) * std::mem::size_of::<f32>())?;
        ops_attention::rope_init_fp64_cache_ex(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            rotary_dim,
            model_cfg.rope_theta,
            model_cfg.yarn_factor,
            model_cfg.yarn_original_max_position_embeddings as i32,
            stream,
        )?;

        // 3. Allocate shared PagedKvArena (1 reserved dummy block; clamped by actual loaded arena)
        let total_kv_blocks = resolve_llama_qwen_kv_blocks(
            plan,
            arena.manifest.arena_bytes as usize,
            plan.vram.activation_workspace_bytes as usize,
            num_layers,
            block_size as usize,
            local_kv_heads as usize,
            head_dim as usize,
        )?;
        let kv_arena = PagedKvArena::alloc(
            sess,
            num_layers,
            total_kv_blocks,
            block_size as usize,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            stream,
        )?;

        // 4. Size step buffers + optional model-free N-gram lookup drafter
        let max_batch = resolve_max_batch(plan);
        let ngram_k =
            if plan.accel.spec.policy == SpecAccelPolicy::NgramLookup && plan.accel.spec.active {
                plan.accel.spec_draft_steps
            } else {
                0
            };
        let ngram_max_batch = if ngram_k > 0 { max_batch.min(8) } else { 0 };
        let max_verify_tokens = ngram_max_batch * (ngram_k + 1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_verify_tokens)
            .max(256);
        let max_logit_rows = max_batch.max(max_verify_tokens);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(262_144) as i32;

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_verify_tokens),
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: resolved.lm_head_vocab_local,
                vocab_offset: resolved.lm_head_vocab_offset,
                sharded: resolved.lm_head_sharded,
                max_logit_rows,
                max_full_logit_rows: max_logit_rows,
                max_last_hidden_rows: max_batch,
                alloc_packed_argmax: false,
                alloc_verify_tokens: max_verify_tokens.max(1),
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(resolved.lm_head),
            },
            stream,
        )?;

        let ngram_drafter = if ngram_k > 0 {
            Some(NgramLookupDrafter::new(
                ngram_k,
                ngram_max_batch,
                max_batch + 2 + max_verify_tokens,
            ))
        } else {
            None
        };
        let vision_bridge = VisionBridge::try_from_arena(sess, &arena, hidden_size, stream)?;

        // 5. Allocate activation scratch & workspace
        let q_dim_local = (local_q_heads * head_dim) as usize;
        let kv_dim_local = (local_kv_heads * head_dim) as usize;
        let fused_cols = if resolved.needs_fused_proj {
            let q_mult = if resolved.has_output_gate { 2 } else { 1 };
            q_mult * q_dim_local + 2 * kv_dim_local
        } else {
            0
        };

        let d_hidden = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_residual = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_fused_proj = sess.alloc_buffer(max_step_tokens * fused_cols * 2)?;
        let d_q = sess.alloc_buffer(max_step_tokens * q_dim_local * 2)?;
        let d_gate = sess.alloc_buffer(if resolved.has_output_gate {
            max_step_tokens * q_dim_local * 2
        } else {
            0
        })?;
        let d_k = sess.alloc_buffer(max_step_tokens * kv_dim_local * 2)?;
        let d_v = sess.alloc_buffer(max_step_tokens * kv_dim_local * 2)?;
        let d_attn_out = sess.alloc_buffer(max_step_tokens * q_dim_local * 2)?;
        let d_gate_up = sess.alloc_buffer(max_step_tokens * (2 * inter_local as usize) * 2)?;
        let d_mlp_mid = sess.alloc_buffer(max_step_tokens * (inter_local as usize) * 2)?;
        let d_mlp_aux = sess.alloc_buffer(if resolved.needs_mlp_aux {
            max_step_tokens * (inter_local as usize) * 2
        } else {
            0
        })?;

        let largest_n = (2 * inter_local as usize)
            .max(2 * q_dim_local + 2 * kv_dim_local)
            .max(hidden_size as usize);
        let largest_k = (inter_local as usize)
            .max(hidden_size as usize)
            .max(q_dim_local);
        let largest_weight_fp16 = largest_n * (hidden_size as usize) * 2;
        let q8_1_act_bytes = max_step_tokens * largest_k.div_ceil(32) * 36;
        let prefill_ws = largest_weight_fp16
            + max_step_tokens * (2 * inter_local as usize) * 2
            + q8_1_act_bytes
            + 4096;
        let workspace_bytes = prefill_ws
            .saturating_add(4 * 1024 * 1024)
            .max(64 * 1024 * 1024);
        let d_workspace = sess.alloc_buffer(workspace_bytes)?;

        ops_mem::stream_sync(stream)?;

        info!(
            rank,
            layers = num_layers,
            local_q_heads,
            local_kv_heads,
            head_dim,
            rotary_dim,
            inter_local,
            usable_kv_blocks = kv_arena.usable_blocks,
            lm_head_sharded = lm_head.is_sharded(),
            has_vision = vision_bridge.is_some(),
            ngram_k,
            workspace_mb = workspace_bytes / (1024 * 1024),
            "initialized LlamaQwenRank"
        );

        let (mrope_section, mrope_interleaved) = resolve_mrope_config(
            &format!("{} {}", model_cfg.architecture, model_cfg.model_type),
            rotary_dim as usize,
            model_cfg.mrope_section,
            model_cfg.mrope_interleaved,
        );

        Ok(Self {
            lora: Default::default(),
            _arena: arena,
            rank,
            tp_size,
            accel: plan.accel.clone(),
            vocab_size,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: model_cfg.rope_theta as f32,
            mrope_section,
            mrope_interleaved,
            rms_eps: model_cfg.rms_norm_eps,
            gemma_rms_norm: model_cfg.gemma_rms_norm,
            max_batch,
            graph_max_kv_len,
            embed_tokens: resolved.embed_tokens,
            final_norm: resolved.final_norm,
            layers: resolved.layers,
            cos_sin_cache,
            kv_arena,
            step_io,
            lm_head,
            ngram_drafter,
            vision_bridge,
            pending_vision: Vec::new(),
            d_hidden,
            d_residual,
            d_fused_proj,
            d_q,
            d_gate,
            d_k,
            d_v,
            d_attn_out,
            d_gate_up,
            d_mlp_mid,
            d_mlp_aux,
            d_workspace,
        })
    }
}

impl ModelRunner for LlamaQwenRank {
    fn supports_lora(&self) -> bool {
        true
    }
    fn load_lora_adapter(
        &mut self,
        sess: &Session,
        name: &str,
        path: &std::path::Path,
        stream: OnecatStream,
    ) -> Result<crate::LoraAdapterSummary> {
        let dims = crate::blocks::lora::Geometry {
            hidden: self.hidden_size as usize,
            head_dim: self.head_dim as usize,
            q: (self.local_q_heads * self.head_dim) as usize,
            kv: (self.local_kv_heads * self.head_dim) as usize,
            intermediate: self.inter_local as usize,
            max_tokens: self.d_hidden.len() / (2 * self.hidden_size as usize),
            attention: self
                .layers
                .iter()
                .map(|layer| Some(layer.qkv.has_output_gate()))
                .collect(),
        };
        self.lora.load(
            sess,
            name,
            path,
            (self.rank, self.tp_size),
            dims,
            self.d_gate_up.len(),
            stream,
        )
    }
    fn unload_lora_adapter(&mut self, name: &str) -> Result<bool> {
        Ok(self.lora.unload(name))
    }
    fn list_lora_adapters(&self) -> Vec<crate::LoraAdapterSummary> {
        self.lora.list()
    }
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.lora.prepare(input, stream)?;
        self.pending_vision.clear();
        if !input.is_pure_decode && !input.vision_inputs.is_empty() {
            self.pending_vision.extend_from_slice(&input.vision_inputs);
        }
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.lora.clear();
        self.pending_vision.clear();
        self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            0,
            self.graph_max_kv_len,
            stream,
        )
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lora.clear();
        debug_assert!(input.is_pure_decode);
        self.pending_vision.clear();
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            0,
            |s| s,
            stream,
        )
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            crate::ForwardOutcome::Completed(ptr) => Ok(ptr),
            crate::ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<crate::ForwardOutcome> {
        let result = self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            cancel,
            stream,
        );
        self.lora.clear();
        result
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    #[inline]
    fn has_vision_tower(&self) -> bool {
        self.vision_bridge.is_some()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.kv_arena.usable_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        match self.ngram_drafter.as_ref() {
            Some(d) => self.max_batch + 2 + d.max_batch() * (d.steps() + 1),
            None => self.max_batch,
        }
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.ngram_drafter.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        self.ngram_drafter
            .as_ref()
            .map_or(0, NgramLookupDrafter::steps)
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        self.ngram_drafter
            .as_ref()
            .map_or(0, NgramLookupDrafter::max_batch)
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            0,
            4,
            stream,
        )
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.pending_vision.clear();
        let k1 = self.mtp_steps() + 1;
        let _ = self.step_io.prepare_verify_graph_capture(
            bucket_size,
            k1,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            0,
            self.graph_max_kv_len,
            stream,
        )?;
        Ok(())
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = self.mtp_steps() + 1;
        self.forward_backbone_tokens(
            sess,
            comm,
            bucket_size as i32,
            (bucket_size * k1) as i32,
            k1 as i32,
            self.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            0,
            4,
            stream,
        )
    }

    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        _stream: OnecatStream,
    ) -> Result<()> {
        if let Some(drafter) = self.ngram_drafter.as_mut() {
            drafter.observe_prefill(input, sampled_tokens);
        }
        Ok(())
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.execute_ngram_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        _stream: OnecatStream,
    ) -> Result<()> {
        self.execute_ngram_sync_impl(sync)
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.kv_arena.host_bytes_per_block()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.kv_arena
            .evict_block_to_host_async(block_id, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.kv_arena
            .prefetch_block_from_host_async(src_host_buf, block_id, dma_stream, done_event)
    }

    #[inline]
    fn supports_embeddings(&self) -> bool {
        true
    }

    fn embed_step(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.prepare_step(sess, step, stream)?;
        let dims = step.forward_dims();
        self.forward_backbone_tokens(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            stream,
        )?;
        let hidden = read_fp16_hidden_f32(
            &self.d_hidden,
            dims.num_tokens as usize,
            self.hidden_size as usize,
            self.rank,
            stream,
        )?;
        Ok(Some(hidden))
    }

    fn embed_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            0,
        )?;
        let Some(hidden) = self.embed_step(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }

    fn warmup_comm(
        &mut self,
        _sess: &Session,
        comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}
