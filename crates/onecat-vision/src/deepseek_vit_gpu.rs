// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-SM70 GPU DeepSeek-V4.1 32-Layer FP32-Residual ViT + 3x3 Aligner
// (ZERO unsafe; reuses `onecat-ops::{linear, mhc, norm_hc, tensor, vision}` directly).

use std::collections::VecDeque;
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatHcCollapseExpandDesc,
    OnecatSliceCopyDesc, OnecatStream, OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, Session,
};
use onecat_weights::{
    SafetensorsSource, SourceDtype, WeightSource, bf16_to_fp16_vec, f32_to_fp16_vec,
};
use tracing::info;

use crate::preprocess::RgbImage;

use super::{DeepseekV41VisionConfig, prepare_deepseek_v41_patches, unfold_channel_major_fp16};

const DSV41_VISION_CACHE_CAP: usize = 16;

struct Dsv41Linear {
    weight: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    out_features: i32,
    in_features: i32,
}

struct Dsv41VitBlock {
    norm1_w: DeviceBuffer,
    wqkv: Dsv41Linear,
    wo: Dsv41Linear,
    norm2_w: DeviceBuffer,
    mlp_w1: Dsv41Linear,
    mlp_w2: Dsv41Linear,
}

/// One multimodal item to encode and scatter into DeepSeek-V4.1 Stage-0 text embeddings.
pub struct DeepseekV41VisionWork<'a> {
    pub image: &'a RgbImage,
    pub content_hash: u64,
    pub step_token_positions: &'a [i32],
}

/// Pure-SM70 GPU DeepSeek-V4.1 Vision Tower (`vision.*` + `aligner.*` + learned delimiters).
pub struct DeepseekV41VisionTower {
    pub cfg: DeepseekV41VisionConfig,
    patch_proj: Dsv41Linear,
    blocks: Vec<Dsv41VitBlock>,
    final_norm_w: DeviceBuffer,
    aligner_w1: Dsv41Linear,
    aligner_w2: Dsv41Linear,
    image_start: DeviceBuffer,
    image_end: DeviceBuffer,
    image_newline: DeviceBuffer,
    // Small host-RAM LRU cache of encoded `[num_tokens, text_hidden]` FP16 spans keyed by content_hash.
    span_cache: VecDeque<(u64, usize, Vec<u16>)>,
}

impl DeepseekV41VisionTower {
    /// Auto-loads DeepSeek-V4.1 vision weights directly from HuggingFace `model_dir` safetensors
    /// when `config.json` specifies `deepseek_v41_vision` and `vision.patch_embed.proj.weight` exists.
    pub fn try_load_from_model_dir(
        sess: &Session,
        model_dir: &Path,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if model_dir.as_os_str().is_empty() || !model_dir.is_dir() {
            return Ok(None);
        }
        let cfg_path = model_dir.join("config.json");
        let Ok(raw_cfg) = std::fs::read_to_string(&cfg_path) else {
            return Ok(None);
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw_cfg) else {
            return Ok(None);
        };
        let cfg = match DeepseekV41VisionConfig::from_config_json(&root) {
            Some(cfg) => cfg,
            None => {
                // Public checkpoints (e.g. DeepSeek-V4.1-Flash) ship `vision.*` + `aligner.*`
                // tensors without a `vision_config` section; derive the tower geometry from
                // the tensor shapes instead of silently serving text-only.
                let sf = match SafetensorsSource::open(model_dir) {
                    Ok(sf) => sf,
                    Err(err) => {
                        // A directory with no safetensors source is a `.1cw`-only pack: skip
                        // quietly. Safetensors shards that exist but cannot be opened must
                        // fail startup instead of silently dropping the vision tower.
                        if !dir_has_safetensors_shards(model_dir) {
                            return Ok(None);
                        }
                        return Err(err.context(
                            "model_dir carries safetensors shards that cannot be opened; \
                             refusing to silently skip the DeepSeek-V4.1 vision tower",
                        ));
                    }
                };
                let discovered = DeepseekV41VisionConfig::from_checkpoint_shapes(
                    &sf,
                    &root,
                    expected_text_hidden.max(0) as usize,
                )
                .with_context(|| {
                    "config.json has no DeepSeek-V4.1 vision_config and the checkpoint's \
                     vision.*/aligner.* tensors could not be mapped to a tower configuration"
                })?;
                let Some(discovered) = discovered else {
                    return Ok(None);
                };
                info!(
                    layers = discovered.num_hidden_layers,
                    dim = discovered.hidden_size,
                    heads = discovered.num_attention_heads,
                    patch_size = discovered.patch_size,
                    downsample_ratio = discovered.downsample_ratio,
                    text_hidden = discovered.text_hidden_size,
                    "discovered DeepSeek-V4.1 Vision Tower from checkpoint tensor shapes"
                );
                discovered
            }
        };
        if cfg.text_hidden_size as i32 != expected_text_hidden {
            bail!(
                "DeepSeek-V4.1 vision text_hidden_size ({}) != model hidden_size ({expected_text_hidden})",
                cfg.text_hidden_size
            );
        }
        let Ok(sf) = SafetensorsSource::open(model_dir) else {
            return Ok(None);
        };
        if sf.meta("vision.patch_embed.proj.weight").is_none() {
            return Ok(None);
        }

        let dim = cfg.hidden_size as i32;
        let inter = cfg.intermediate_size as i32;
        let patch_dim = (3 * cfg.patch_size * cfg.patch_size) as i32;
        let align_in = (cfg.hidden_size * cfg.downsample_ratio * cfg.downsample_ratio) as i32;
        let text_h = cfg.text_hidden_size as i32;

        let patch_proj = load_linear(
            sess,
            &sf,
            "vision.patch_embed.proj",
            dim,
            patch_dim,
            true,
            stream,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let bp = format!("vision.blocks.{i}");
            blocks.push(Dsv41VitBlock {
                norm1_w: load_fp16_buf(sess, &sf, &format!("{bp}.norm1.weight"), stream)?,
                wqkv: load_linear(
                    sess,
                    &sf,
                    &format!("{bp}.attn.wqkv"),
                    3 * dim,
                    dim,
                    true,
                    stream,
                )?,
                wo: load_linear(sess, &sf, &format!("{bp}.attn.wo"), dim, dim, true, stream)?,
                norm2_w: load_fp16_buf(sess, &sf, &format!("{bp}.norm2.weight"), stream)?,
                mlp_w1: load_linear(
                    sess,
                    &sf,
                    &format!("{bp}.mlp.w1"),
                    2 * inter,
                    dim,
                    false,
                    stream,
                )?,
                mlp_w2: load_linear(
                    sess,
                    &sf,
                    &format!("{bp}.mlp.w2"),
                    dim,
                    inter,
                    false,
                    stream,
                )?,
            });
        }
        let final_norm_w = load_fp16_buf(sess, &sf, "vision.norm.weight", stream)?;
        let aligner_w1 = load_linear(sess, &sf, "aligner.w1", text_h, align_in, true, stream)?;
        let aligner_w2 = load_linear(sess, &sf, "aligner.w2", text_h, text_h, true, stream)?;
        let image_start = load_fp16_buf(sess, &sf, "image_start", stream)?;
        let image_end = load_fp16_buf(sess, &sf, "image_end", stream)?;
        let image_newline = load_fp16_buf(sess, &sf, "image_newline", stream)?;
        ops_mem::stream_sync(stream)?;

        info!(
            layers = cfg.num_hidden_layers,
            dim = cfg.hidden_size,
            heads = cfg.num_attention_heads,
            patch_size = cfg.patch_size,
            downsample_ratio = cfg.downsample_ratio,
            text_hidden = cfg.text_hidden_size,
            "loaded pure-SM70 DeepSeek-V4.1 Vision Tower (FP32 residual + 3x3 aligner)"
        );
        Ok(Some(Self {
            cfg,
            patch_proj,
            blocks,
            final_norm_w,
            aligner_w1,
            aligner_w2,
            image_start,
            image_end,
            image_newline,
            span_cache: VecDeque::with_capacity(DSV41_VISION_CACHE_CAP),
        }))
    }

    /// Encodes all staged DeepSeek-V4.1 images (hitting the host LRU cache when repeated)
    /// and scatters their `[num_tokens, text_hidden]` embeddings into `text_embeds_inout`.
    pub fn encode_and_scatter(
        &mut self,
        sess: &Session,
        items: &[DeepseekV41VisionWork<'_>],
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        if items.is_empty() {
            return Ok(0);
        }
        let mut total_scattered = 0i32;
        let text_h = self.cfg.text_hidden_size;
        for item in items {
            if item.step_token_positions.is_empty() {
                continue;
            }
            let d_span = if let Some(cached) = self.lookup_cache(item.content_hash) {
                let buf = sess.alloc_buffer(cached.len() * 2)?;
                buf.copy_from_host_slice(cached, stream)?;
                buf
            } else {
                let (buf, n_tok) = self.encode_one_image_gpu(sess, item.image, stream)?;
                let mut host = vec![0u16; n_tok * text_h];
                buf.copy_to_host_slice(&mut host, stream)?;
                ops_mem::stream_sync(stream)?;
                self.insert_cache(item.content_hash, n_tok, host);
                buf
            };

            let n_span_tokens = d_span.len() / (text_h * 2);
            if n_span_tokens != item.step_token_positions.len() {
                bail!(
                    "DeepSeek-V4.1 vision produced {n_span_tokens} tokens != {} step_token_positions",
                    item.step_token_positions.len()
                );
            }
            let d_pos = sess.alloc_buffer(item.step_token_positions.len() * 4)?;
            d_pos.copy_from_host_slice(item.step_token_positions, stream)?;
            ops_vision::scatter_embed_fp16(
                DevicePtr::from_buf(&d_span),
                DevicePtr::from_buf(&d_pos),
                text_embeds_inout,
                n_span_tokens as i32,
                num_text_tokens,
                text_h as i32,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            total_scattered += n_span_tokens as i32;
        }
        Ok(total_scattered)
    }

    fn lookup_cache(&self, content_hash: u64) -> Option<&[u16]> {
        self.span_cache
            .iter()
            .find(|(h, _, _)| *h == content_hash)
            .map(|(_, _, data)| data.as_slice())
    }

    fn insert_cache(&mut self, content_hash: u64, n_tok: usize, data: Vec<u16>) {
        if self.span_cache.len() >= DSV41_VISION_CACHE_CAP {
            self.span_cache.pop_front();
        }
        self.span_cache.push_back((content_hash, n_tok, data));
    }

    fn encode_one_image_gpu(
        &self,
        sess: &Session,
        img: &RgbImage,
        stream: OnecatStream,
    ) -> Result<(DeviceBuffer, usize)> {
        let prep = prepare_deepseek_v41_patches(img, &self.cfg)?;
        let n = prep.grid.n_vit_h * prep.grid.n_vit_w;
        let n_i32 = n as i32;
        let dim = self.cfg.hidden_size;
        let dim_i32 = dim as i32;
        let inter = self.cfg.intermediate_size;
        let text_h = self.cfg.text_hidden_size;

        // Upload patches, 2D RoPE tables, cu_seqlens, and constant identity mHC mixers for FP32 residual.
        let d_patches = sess.alloc_buffer(prep.patches_fp16.len() * 2)?;
        d_patches.copy_from_host_slice(&prep.patches_fp16, stream)?;
        let d_cos = sess.alloc_buffer(prep.cos_f32.len() * 4)?;
        d_cos.copy_from_host_slice(&prep.cos_f32, stream)?;
        let d_sin = sess.alloc_buffer(prep.sin_f32.len() * 4)?;
        d_sin.copy_from_host_slice(&prep.sin_f32, stream)?;
        let d_cu = sess.alloc_buffer(8)?;
        d_cu.copy_from_host_slice(&[0i32, n_i32], stream)?;

        let mut post_host = vec![0.0f32; n * 4];
        let mut comb_host = vec![0.0f32; n * 16];
        for t in 0..n {
            post_host[t * 4] = 1.0;
            comb_host[t * 16] = 1.0;
            comb_host[t * 16 + 5] = 1.0;
            comb_host[t * 16 + 10] = 1.0;
            comb_host[t * 16 + 15] = 1.0;
        }
        let d_pre = sess.alloc_buffer(n * 4 * 4)?;
        let d_post = sess.alloc_buffer(n * 4 * 4)?;
        d_post.copy_from_host_slice(&post_host, stream)?;
        let d_comb = sess.alloc_buffer(n * 16 * 4)?;
        d_comb.copy_from_host_slice(&comb_host, stream)?;

        // Ephemeral FP32 4-stream residual (stream 0 carries exact FP32 residual) + FP16 layer scratch.
        let d_x_fp32 = sess.alloc_buffer(n * 4 * dim * 4)?;
        let d_norm = sess.alloc_buffer(n * dim * 2)?;
        let d_qkv = sess.alloc_buffer(n * 3 * dim * 2)?;
        let d_q = sess.alloc_buffer(n * dim * 2)?;
        let d_k = sess.alloc_buffer(n * dim * 2)?;
        let d_v = sess.alloc_buffer(n * dim * 2)?;
        let d_attn_o = sess.alloc_buffer(n * dim * 2)?;
        let d_sub_out = sess.alloc_buffer(n * dim * 2)?;
        let d_mlp_gu = sess.alloc_buffer(n * 2 * inter * 2)?;
        let d_mlp_mid = sess.alloc_buffer(n * inter * 2)?;

        // 1. Patch embedding -> FP32 stream 0.
        run_linear(
            sess,
            &self.patch_proj,
            DevicePtr::from_buf(&d_patches),
            DeviceMutPtr::from_buf(&d_sub_out),
            n_i32,
            stream,
        )?;
        ops_mhc::hc_init_fp32(
            DevicePtr::from_buf(&d_sub_out),
            DeviceMutPtr::from_buf(&d_x_fp32),
            DeviceMutPtr::from_buf(&d_pre),
            n_i32,
            dim_i32,
            stream,
        )?;

        let sdpa_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        // 2. 32 ViT blocks with exact FP32 residual stream.
        for blk in &self.blocks {
            ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: DevicePtr::from_buf(&d_x_fp32).as_typed_ptr::<f32>(),
                    pre_fp32: DevicePtr::from_buf(&d_pre).as_typed_ptr::<f32>(),
                    norm_w_fp16: blk.norm1_w.as_ptr(),
                    out_fp16: d_norm.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: dim_i32,
                    eps: self.cfg.rms_norm_eps,
                    ..Default::default()
                },
                stream,
            )?;
            run_linear(
                sess,
                &blk.wqkv,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_qkv),
                n_i32,
                stream,
            )?;
            for (src_col, dst_buf) in [(0, &d_q), (dim_i32, &d_k), (2 * dim_i32, &d_v)] {
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: d_qkv.as_ptr(),
                        dst: dst_buf.as_mut_ptr(),
                        num_rows: n_i32,
                        copy_cols: dim_i32,
                        src_stride: 3 * dim_i32,
                        dst_stride: dim_i32,
                        src_col_off: src_col,
                        dst_col_off: 0,
                    },
                    stream,
                )?;
            }
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: d_q.as_mut_ptr(),
                    k_inout: d_k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(&d_cos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(&d_sin).as_typed_ptr::<f32>(),
                    total_tokens: n_i32,
                    num_heads: self.cfg.num_attention_heads as i32,
                    head_dim: self.cfg.head_dim as i32,
                    neox_style: true,
                },
                stream,
            )?;
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: d_q.as_ptr(),
                    k: d_k.as_ptr(),
                    v: d_v.as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(&d_cu).as_typed_ptr::<i32>(),
                    output: d_attn_o.as_mut_ptr(),
                    total_tokens: n_i32,
                    num_images: 1,
                    num_heads: self.cfg.num_attention_heads as i32,
                    head_dim: self.cfg.head_dim as i32,
                    softmax_scale: sdpa_scale,
                },
                stream,
            )?;
            run_linear(
                sess,
                &blk.wo,
                DevicePtr::from_buf(&d_attn_o),
                DeviceMutPtr::from_buf(&d_sub_out),
                n_i32,
                stream,
            )?;
            ops_mhc::hc_expand_fp32(
                &OnecatHcCollapseExpandDesc {
                    block_out: d_sub_out.as_ptr(),
                    hidden_inout_fp32: DeviceMutPtr::from_buf(&d_x_fp32).as_typed_mut_ptr::<f32>(),
                    post_fp32: DevicePtr::from_buf(&d_post).as_typed_ptr::<f32>(),
                    comb_fp32: DevicePtr::from_buf(&d_comb).as_typed_ptr::<f32>(),
                    num_tokens: n_i32,
                    hidden_size: dim_i32,
                    block_out_fp32: false,
                    ..Default::default()
                },
                stream,
            )?;

            ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: DevicePtr::from_buf(&d_x_fp32).as_typed_ptr::<f32>(),
                    pre_fp32: DevicePtr::from_buf(&d_pre).as_typed_ptr::<f32>(),
                    norm_w_fp16: blk.norm2_w.as_ptr(),
                    out_fp16: d_norm.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: dim_i32,
                    eps: self.cfg.rms_norm_eps,
                    ..Default::default()
                },
                stream,
            )?;
            run_linear(
                sess,
                &blk.mlp_w1,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_mlp_gu),
                n_i32,
                stream,
            )?;
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_buf(&d_mlp_gu),
                DeviceMutPtr::from_buf(&d_mlp_mid),
                n_i32,
                inter as i32,
                0.0,
                stream,
            )?;
            run_linear(
                sess,
                &blk.mlp_w2,
                DevicePtr::from_buf(&d_mlp_mid),
                DeviceMutPtr::from_buf(&d_sub_out),
                n_i32,
                stream,
            )?;
            ops_mhc::hc_expand_fp32(
                &OnecatHcCollapseExpandDesc {
                    block_out: d_sub_out.as_ptr(),
                    hidden_inout_fp32: DeviceMutPtr::from_buf(&d_x_fp32).as_typed_mut_ptr::<f32>(),
                    post_fp32: DevicePtr::from_buf(&d_post).as_typed_ptr::<f32>(),
                    comb_fp32: DevicePtr::from_buf(&d_comb).as_typed_ptr::<f32>(),
                    num_tokens: n_i32,
                    hidden_size: dim_i32,
                    block_out_fp32: false,
                    ..Default::default()
                },
                stream,
            )?;
        }

        // 3. Final ViT RMSNorm -> 3x3 channel-major unfold -> Aligner MLP (w1 -> GELU -> w2).
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&d_x_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&d_pre).as_typed_ptr::<f32>(),
                norm_w_fp16: self.final_norm_w.as_ptr(),
                out_fp16: d_norm.as_mut_ptr(),
                num_tokens: n_i32,
                hidden_size: dim_i32,
                eps: self.cfg.rms_norm_eps,
                ..Default::default()
            },
            stream,
        )?;
        let mut vit_host = vec![0u16; n * dim];
        d_norm.copy_to_host_slice(&mut vit_host, stream)?;
        ops_mem::stream_sync(stream)?;

        let unfolded = unfold_channel_major_fp16(
            &vit_host,
            prep.grid.n_vit_h,
            prep.grid.n_vit_w,
            dim,
            self.cfg.downsample_ratio,
        )?;
        let n_align = prep.grid.n_llm_h * prep.grid.n_llm_w;
        let d_unfold = sess.alloc_buffer(unfolded.len() * 2)?;
        d_unfold.copy_from_host_slice(&unfolded, stream)?;
        let d_align_mid = sess.alloc_buffer(n_align * text_h * 2)?;
        let d_align_out = sess.alloc_buffer(n_align * text_h * 2)?;
        run_linear(
            sess,
            &self.aligner_w1,
            DevicePtr::from_buf(&d_unfold),
            DeviceMutPtr::from_buf(&d_align_mid),
            n_align as i32,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&d_align_mid),
            DeviceMutPtr::from_buf(&d_align_mid),
            (n_align * text_h) as i64,
            stream,
        )?;
        run_linear(
            sess,
            &self.aligner_w2,
            DevicePtr::from_buf(&d_align_mid),
            DeviceMutPtr::from_buf(&d_align_out),
            n_align as i32,
            stream,
        )?;

        // 4. Assemble `[image_start] + ([row_0..row_{w-1}, image_newline] * n_llm_h) + [image_end]`.
        let n_tok = prep.grid.num_tokens;
        let row_bytes = text_h * 2;
        let d_span = sess.alloc_buffer(n_tok * row_bytes)?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&d_span),
            DevicePtr::from_buf(&self.image_start),
            row_bytes,
            stream,
        )?;
        let mut dst_tok = 1usize;
        let llm_row_bytes = prep.grid.n_llm_w * row_bytes;
        for r in 0..prep.grid.n_llm_h {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&d_span, dst_tok * row_bytes),
                DevicePtr::from_buf_offset(&d_align_out, r * llm_row_bytes),
                llm_row_bytes,
                stream,
            )?;
            dst_tok += prep.grid.n_llm_w;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&d_span, dst_tok * row_bytes),
                DevicePtr::from_buf(&self.image_newline),
                row_bytes,
                stream,
            )?;
            dst_tok += 1;
        }
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&d_span, dst_tok * row_bytes),
            DevicePtr::from_buf(&self.image_end),
            row_bytes,
            stream,
        )?;
        Ok((d_span, n_tok))
    }
}

fn run_linear(
    sess: &Session,
    lin: &Dsv41Linear,
    input: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: input.as_ptr(),
            b: lin.weight.as_ptr(),
            bias: lin.bias.as_ref().map_or(ptr::null(), DeviceBuffer::as_ptr),
            c: output.as_mut_ptr(),
            m,
            n: lin.out_features,
            k: lin.in_features,
            alpha: 1.0,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: true,
        },
        stream,
    )
}

/// Whether `dir` contains any `*.safetensors` shard or index file. Fails closed: a directory
/// that cannot even be enumerated (ACL/permission-restricted) is reported as carrying shards,
/// so an unreadable model dir fails startup instead of silently skipping the vision tower.
fn dir_has_safetensors_shards(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return true;
    };
    entries.filter_map(std::result::Result::ok).any(|e| {
        let name = e.file_name();
        let lower = name.to_string_lossy().to_ascii_lowercase();
        lower.ends_with(".safetensors") || lower.ends_with(".safetensors.index.json")
    })
}

fn load_fp16_buf(
    sess: &Session,
    sf: &SafetensorsSource,
    name: &str,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let meta = sf
        .meta(name)
        .with_context(|| format!("missing DeepSeek-V4.1 vision tensor '{name}'"))?;
    let raw = sf.read_tensor_vec(name)?;
    let fp16_bytes = match meta.dtype {
        SourceDtype::F16 => raw,
        SourceDtype::Bf16 => bf16_to_fp16_vec(&raw)?,
        SourceDtype::F32 => f32_to_fp16_vec(&raw)?,
        other => bail!("unsupported vision tensor dtype {other:?} for '{name}'"),
    };
    let buf = sess.alloc_buffer(fp16_bytes.len())?;
    buf.copy_from_host_slice(&fp16_bytes, stream)?;
    Ok(buf)
}

fn load_linear(
    sess: &Session,
    sf: &SafetensorsSource,
    prefix: &str,
    out_features: i32,
    in_features: i32,
    has_bias: bool,
    stream: OnecatStream,
) -> Result<Dsv41Linear> {
    let weight = load_fp16_buf(sess, sf, &format!("{prefix}.weight"), stream)?;
    let bias = if has_bias {
        Some(load_fp16_buf(sess, sf, &format!("{prefix}.bias"), stream)?)
    } else {
        None
    };
    Ok(Dsv41Linear {
        weight,
        bias,
        out_features,
        in_features,
    })
}
