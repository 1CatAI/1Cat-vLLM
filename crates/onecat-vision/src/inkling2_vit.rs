// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-SM70 Inkling-2 Vision Transformer (`inkling2_vision`, 23L ViT).
//
// Exact match to `transformers/models/inkling2/modeling_inkling2.py` + `image_processing_inkling2.py`:
//   - Pad to 40x40 tiles (fill=-1.0 on 0..255), rescale 1/255, normalize mean=0.5 std=0.5
//   - Linear patch_embedding [1024, 1200] (20x20x3 HWC patches, 2x2 spatial merge grouped)
//   - 32x32 bilinear (align_corners=False) position_embedding + per-image CLS token
//   - Pre-LayerNorm (`ln_pre`, eps=1e-5) + 1-indexed pairwise axial 2D RoPE (theta=10000)
//   - 23 encoder blocks: LN -> separate Q/K/V -> RoPE -> varlen SDPA -> out_proj -> LayerScale
//                        -> LN -> c_fc -> GELU -> c_proj -> LayerScale
//   - Drop CLS -> 2x2 merged [N, 4096] -> proj_in -> GELU -> proj_out [N, 2304]
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, OnecatVisionLayerNormDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, Session,
};
use onecat_weights::{WeightArena, f16_to_f32, f32_to_f16};
use tracing::info;

use crate::preprocess::{RgbImage, resize_rgb_bilinear};
use crate::tower_types::{VisionLayerNormWeights, VisionLinear};

/// Canonical Inkling-2 multimodal token IDs from `Inkling-2-Mini-NVFP4/tokenizer_config.json`.
pub const INKLING2_CONTENT_TEXT_TOKEN_ID: i32 = 200004;
pub const INKLING2_CONTENT_IMAGE_TOKEN_ID: i32 = 200005;
pub const INKLING2_IMAGE_TOKEN_ID: i32 = 200054;
pub const INKLING2_PATCH_SIZE: usize = 20;
pub const INKLING2_MERGE_SIZE: usize = 2;
pub const INKLING2_TILE_SIZE: usize = INKLING2_PATCH_SIZE * INKLING2_MERGE_SIZE; // 40
pub const INKLING2_MAX_IMAGE_TOKENS: usize = 1280;

struct Inkling2BlockWeights {
    ln_1: VisionLayerNormWeights,
    q_proj: VisionLinear,
    k_proj: VisionLinear,
    v_proj: VisionLinear,
    out_proj: VisionLinear,
    ls_1_gamma: DevicePtr,
    ln_2: VisionLayerNormWeights,
    mlp_fc: VisionLinear,
    mlp_proj: VisionLinear,
    ls_2_gamma: DevicePtr,
}

/// Pure-SM70 Inkling-2 23-layer Vision Transformer tower.
pub struct Inkling2VisionTower {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    posemb_grid_size: usize,
    pos_embed_f32: Vec<f32>,
    cls_embed_f16: Vec<u16>,
    patch_embed: VisionLinear,
    ln_pre: VisionLayerNormWeights,
    blocks: Vec<Inkling2BlockWeights>,
    proj_in: VisionLinear,
    proj_out: VisionLinear,
}

/// Returns the `.1cw` weight prefix (`"visual"` or `"model.visual"`) if Inkling-2 vision weights exist.
pub fn detect_inkling2_vision_prefix(arena: &WeightArena) -> Option<&'static str> {
    for prefix in ["visual", "model.visual"] {
        if arena.has(&format!(
            "{prefix}.backbone.embeddings.patch_embedding.weight"
        )) {
            return Some(prefix);
        }
    }
    None
}

/// Computes Inkling-2 tile grid (`rows = ceil(h/40), cols = ceil(w/40)`), downscaling only if
/// `rows * cols > max_tokens`. Returns `(possibly_resized_image, [1, rows*2, cols*2], rows*cols)`.
pub fn prepare_inkling2_image(
    img: &RgbImage,
    max_tokens: usize,
) -> Result<(RgbImage, [i32; 3], usize)> {
    let cap = max_tokens.max(1);
    let tile = INKLING2_TILE_SIZE;
    let mut rows = img.height.div_ceil(tile).max(1);
    let mut cols = img.width.div_ceil(tile).max(1);
    let out_img = if rows.saturating_mul(cols) > cap {
        let scale = ((cap as f64) / ((rows * cols) as f64)).sqrt();
        let nh = ((img.height as f64) * scale).floor().max(tile as f64) as usize;
        let nw = ((img.width as f64) * scale).floor().max(tile as f64) as usize;
        rows = nh.div_ceil(tile).max(1);
        cols = nw.div_ceil(tile).max(1);
        while rows.saturating_mul(cols) > cap && (rows > 1 || cols > 1) {
            if rows >= cols && rows > 1 {
                rows -= 1;
            } else if cols > 1 {
                cols -= 1;
            }
        }
        resize_rgb_bilinear(img, rows * tile, cols * tile)?
    } else {
        img.clone()
    };
    let merged_tokens = rows * cols;
    let grid_thw = [1, rows as i32, cols as i32];
    Ok((out_img, grid_thw, merged_tokens))
}

impl Inkling2VisionTower {
    /// Auto-loads Inkling-2 ViT weights from `arena` if present; returns `Ok(None)` otherwise.
    pub fn from_arena(arena: &WeightArena, stream: OnecatStream) -> Result<Option<Self>> {
        let Some(prefix) = detect_inkling2_vision_prefix(arena) else {
            return Ok(None);
        };
        let bb = format!("{prefix}.backbone");
        let (pe_meta, pe_ptr) = arena.get(&format!("{bb}.embeddings.patch_embedding.weight"))?;
        if pe_meta.shape.len() != 2 {
            bail!(
                "unexpected Inkling2 patch_embedding.weight shape {:?}",
                pe_meta.shape
            );
        }
        let hidden_size = pe_meta.shape[0] as usize;
        let patch_dim = pe_meta.shape[1] as usize;
        let patch_size = INKLING2_PATCH_SIZE;
        let merge_size = INKLING2_MERGE_SIZE;
        if patch_dim != 3 * patch_size * patch_size {
            bail!(
                "unexpected Inkling2 patch_dim={patch_dim} (expected {})",
                3 * patch_size * patch_size
            );
        }
        let patch_embed = VisionLinear {
            weight: DevicePtr::from_raw(pe_ptr),
            bias: None,
            out_features: hidden_size as i32,
            in_features: patch_dim as i32,
        };

        let (pos_meta, pos_ptr) = arena.get(&format!("{bb}.embeddings.position_embedding"))?;
        let num_pos = pos_meta.shape[0] as usize;
        let posemb_grid_size = (num_pos as f64).sqrt().round() as usize;
        if posemb_grid_size * posemb_grid_size != num_pos
            || pos_meta.shape[1] as usize != hidden_size
        {
            bail!(
                "unexpected Inkling2 position_embedding shape {:?}",
                pos_meta.shape
            );
        }
        let pos_raw: Vec<u16> =
            ops_mem::read_device_vec(DevicePtr::from_raw(pos_ptr), num_pos * hidden_size, stream)?;
        let pos_embed_f32: Vec<f32> = pos_raw.iter().map(|&h| f16_to_f32(h)).collect();

        let (_, cls_ptr) = arena.get(&format!("{bb}.embeddings.class_embedding"))?;
        let (_, cls_pos_ptr) = arena.get(&format!("{bb}.embeddings.cls_position_embedding"))?;
        let cls_raw: Vec<u16> =
            ops_mem::read_device_vec(DevicePtr::from_raw(cls_ptr), hidden_size, stream)?;
        let cls_pos_raw: Vec<u16> =
            ops_mem::read_device_vec(DevicePtr::from_raw(cls_pos_ptr), hidden_size, stream)?;
        let cls_embed_f16: Vec<u16> = cls_raw
            .iter()
            .zip(cls_pos_raw.iter())
            .map(|(&a, &b)| f32_to_f16(f16_to_f32(a) + f16_to_f32(b)))
            .collect();

        let ln_pre = bind_ln(arena, &format!("{bb}.ln_pre"))?;
        let mut num_layers = 0usize;
        while arena.has(&format!("{bb}.layers.{num_layers}.self_attn.q_proj.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("found Inkling2 patch_embedding but zero backbone.layers.*");
        }
        let (fc0_meta, _) = arena.get(&format!("{bb}.layers.0.mlp.c_fc.weight"))?;
        let intermediate_size = fc0_meta.shape[0] as usize;
        let num_heads = hidden_size / 64;
        let head_dim = 64usize;

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let lp = format!("{bb}.layers.{i}");
            let (_, ls1) = arena.get(&format!("{lp}.ls_1.gamma"))?;
            let (_, ls2) = arena.get(&format!("{lp}.ls_2.gamma"))?;
            blocks.push(Inkling2BlockWeights {
                ln_1: bind_ln(arena, &format!("{lp}.ln_1"))?,
                q_proj: bind_lin(
                    arena,
                    &format!("{lp}.self_attn.q_proj"),
                    hidden_size,
                    hidden_size,
                )?,
                k_proj: bind_lin(
                    arena,
                    &format!("{lp}.self_attn.k_proj"),
                    hidden_size,
                    hidden_size,
                )?,
                v_proj: bind_lin(
                    arena,
                    &format!("{lp}.self_attn.v_proj"),
                    hidden_size,
                    hidden_size,
                )?,
                out_proj: bind_lin(
                    arena,
                    &format!("{lp}.self_attn.out_proj"),
                    hidden_size,
                    hidden_size,
                )?,
                ls_1_gamma: DevicePtr::from_raw(ls1),
                ln_2: bind_ln(arena, &format!("{lp}.ln_2"))?,
                mlp_fc: bind_lin(
                    arena,
                    &format!("{lp}.mlp.c_fc"),
                    intermediate_size,
                    hidden_size,
                )?,
                mlp_proj: bind_lin(
                    arena,
                    &format!("{lp}.mlp.c_proj"),
                    hidden_size,
                    intermediate_size,
                )?,
                ls_2_gamma: DevicePtr::from_raw(ls2),
            });
        }

        let merged_dim = merge_size * merge_size * hidden_size;
        let (pi_meta, _) = arena.get(&format!("{prefix}.proj_in.weight"))?;
        let proj_hidden = pi_meta.shape[0] as usize;
        let proj_in = bind_lin(arena, &format!("{prefix}.proj_in"), proj_hidden, merged_dim)?;
        let (po_meta, _) = arena.get(&format!("{prefix}.proj_out.weight"))?;
        let text_hidden_size = po_meta.shape[0] as usize;
        let proj_out = bind_lin(
            arena,
            &format!("{prefix}.proj_out"),
            text_hidden_size,
            proj_hidden,
        )?;

        info!(
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            text_hidden_size,
            posemb_grid_size,
            "loaded SM70 Inkling2VisionTower"
        );
        Ok(Some(Self {
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            merge_size,
            text_hidden_size,
            layer_norm_eps: 1e-5,
            rope_theta: 10000.0,
            posemb_grid_size,
            pos_embed_f32,
            cls_embed_f16,
            patch_embed,
            ln_pre,
            blocks,
            proj_in,
            proj_out,
        }))
    }

    /// Encodes one or more RGB images into projected `[total_merged_tokens, text_hidden_size]` FP16
    /// embeddings on GPU.
    pub fn encode_images(
        &self,
        sess: &Session,
        images: &[&RgbImage],
        stream: OnecatStream,
    ) -> Result<(DeviceBuffer, usize)> {
        if images.is_empty() {
            return Ok((sess.alloc_buffer(0)?, 0));
        }
        let h = self.hidden_size;
        let m = self.merge_size;
        let p = self.patch_size;
        let tile = m * p;
        let patch_dim = 3 * p * p;

        let mut pixels_f16: Vec<u16> = Vec::new();
        let mut pos_and_cls_f16: Vec<u16> = Vec::new();
        let mut patch_indices: Vec<i32> = Vec::new();
        let mut cu_seqlens: Vec<i32> = Vec::with_capacity(images.len() + 1);
        let mut rope_cos: Vec<f32> = Vec::new();
        let mut rope_sin: Vec<f32> = Vec::new();
        let mut total_merged = 0usize;
        let mut seq_cursor = 0i32;
        cu_seqlens.push(0);

        let spatial_dim = self.head_dim / 2;
        let quarter = spatial_dim / 2;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|k| 1.0f32 / self.rope_theta.powf((2 * k) as f32 / (spatial_dim as f32)))
            .collect();
        let pad_val_f16 = f32_to_f16((-1.0f32 / 255.0f32 - 0.5f32) / 0.5f32);

        for img in images {
            let rows = img.height.div_ceil(tile).max(1);
            let cols = img.width.div_ceil(tile).max(1);
            let gh = rows * m;
            let gw = cols * m;
            let n_patches = gh * gw;
            total_merged += rows * cols;

            // CLS row at index 0 of this image.
            pos_and_cls_f16.extend_from_slice(&self.cls_embed_f16);
            rope_cos.resize(rope_cos.len() + spatial_dim, 1.0f32);
            rope_sin.resize(rope_sin.len() + spatial_dim, 0.0f32);
            seq_cursor += 1;

            // Emit patches in merge_size=2 grouped order (bh, bw, mh, mw).
            pixels_f16.reserve(n_patches * patch_dim);
            pos_and_cls_f16.reserve(n_patches * h);
            for bh in 0..rows {
                for bw in 0..cols {
                    for mh in 0..m {
                        for mw in 0..m {
                            let py0 = (bh * m + mh) * p;
                            let px0 = (bw * m + mw) * p;
                            for dy in 0..p {
                                let y = py0 + dy;
                                for dx in 0..p {
                                    let x = px0 + dx;
                                    if y < img.height && x < img.width {
                                        let off = (y * img.width + x) * 3;
                                        for c in 0..3 {
                                            let v = (img.data[off + c] as f32)
                                                * (1.0f32 / 127.5f32)
                                                - 1.0f32;
                                            pixels_f16.push(f32_to_f16(v));
                                        }
                                    } else {
                                        pixels_f16.push(pad_val_f16);
                                        pixels_f16.push(pad_val_f16);
                                        pixels_f16.push(pad_val_f16);
                                    }
                                }
                            }
                            let gy = bh * m + mh;
                            let gx = bw * m + mw;
                            self.emit_pos_interp_align_false(gy, gx, gh, gw, &mut pos_and_cls_f16);
                            let h_pos = (gy + 1) as f32;
                            let w_pos = (gx + 1) as f32;
                            for &iv in &inv_freq {
                                let a = w_pos * iv;
                                rope_cos.push(a.cos());
                                rope_sin.push(a.sin());
                            }
                            for &iv in &inv_freq {
                                let a = h_pos * iv;
                                rope_cos.push(a.cos());
                                rope_sin.push(a.sin());
                            }
                            patch_indices.push(seq_cursor);
                            seq_cursor += 1;
                        }
                    }
                }
            }
            cu_seqlens.push(seq_cursor);
        }

        let total_seq = seq_cursor as usize;
        let total_patches = patch_indices.len();

        let d_pixels = sess.alloc_buffer(pixels_f16.len() * 2)?;
        d_pixels.copy_from_host_slice(&pixels_f16, stream)?;
        let d_patch_emb = sess.alloc_buffer(total_patches * h * 2)?;
        self.patch_embed.forward(
            sess,
            DevicePtr::from_buf(&d_pixels),
            DeviceMutPtr::from_buf(&d_patch_emb),
            total_patches as i32,
            0.0,
            stream,
        )?;

        let d_patch_idx = sess.alloc_buffer(total_patches * 4)?;
        d_patch_idx.copy_from_host_slice(&patch_indices, stream)?;
        let d_pos_cls = sess.alloc_buffer(total_seq * h * 2)?;
        d_pos_cls.copy_from_host_slice(&pos_and_cls_f16, stream)?;
        let d_scattered = sess.alloc_zeroed(total_seq * h * 2, stream)?;
        ops_vision::scatter_embed_fp16(
            DevicePtr::from_buf(&d_patch_emb),
            DevicePtr::from_buf(&d_patch_idx),
            DeviceMutPtr::from_buf(&d_scattered),
            total_patches as i32,
            total_seq as i32,
            h as i32,
            stream,
        )?;

        // Fused `d_hidden = ln_pre(d_scattered + d_pos_cls)`.
        let d_hidden = sess.alloc_buffer(total_seq * h * 2)?;
        ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: d_scattered.as_ptr(),
                residual_in: d_pos_cls.as_ptr(),
                gamma: self.ln_pre.gamma.as_ptr(),
                beta: DevicePtr::from_opt(self.ln_pre.beta).as_ptr(),
                output: d_hidden.as_mut_ptr(),
                residual_out: std::ptr::null_mut(),
                num_tokens: total_seq as i32,
                hidden_size: h as i32,
                eps: self.layer_norm_eps,
            },
            stream,
        )?;

        let d_cos = sess.alloc_buffer(rope_cos.len() * 4)?;
        d_cos.copy_from_host_slice(&rope_cos, stream)?;
        let d_sin = sess.alloc_buffer(rope_sin.len() * 4)?;
        d_sin.copy_from_host_slice(&rope_sin, stream)?;
        let d_cu = sess.alloc_buffer(cu_seqlens.len() * 4)?;
        d_cu.copy_from_host_slice(&cu_seqlens, stream)?;

        let d_norm = sess.alloc_buffer(total_seq * h * 2)?;
        let d_q = sess.alloc_buffer(total_seq * h * 2)?;
        let d_k = sess.alloc_buffer(total_seq * h * 2)?;
        let d_v = sess.alloc_buffer(total_seq * h * 2)?;
        let d_attn = sess.alloc_buffer(total_seq * h * 2)?;
        let d_proj = sess.alloc_buffer(total_seq * h * 2)?;
        let d_mlp = sess.alloc_buffer(total_seq * self.intermediate_size * 2)?;
        let sdpa_scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for blk in &self.blocks {
            ops_vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: d_hidden.as_ptr(),
                    residual_in: std::ptr::null(),
                    gamma: blk.ln_1.gamma.as_ptr(),
                    beta: DevicePtr::from_opt(blk.ln_1.beta).as_ptr(),
                    output: d_norm.as_mut_ptr(),
                    residual_out: std::ptr::null_mut(),
                    num_tokens: total_seq as i32,
                    hidden_size: h as i32,
                    eps: self.layer_norm_eps,
                },
                stream,
            )?;
            blk.q_proj.forward(
                sess,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_q),
                total_seq as i32,
                0.0,
                stream,
            )?;
            blk.k_proj.forward(
                sess,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_k),
                total_seq as i32,
                0.0,
                stream,
            )?;
            blk.v_proj.forward(
                sess,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_v),
                total_seq as i32,
                0.0,
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: d_q.as_mut_ptr(),
                    k_inout: d_k.as_mut_ptr(),
                    rotary_pos_cos: d_cos.as_ptr().cast::<f32>(),
                    rotary_pos_sin: d_sin.as_ptr().cast::<f32>(),
                    total_tokens: total_seq as i32,
                    num_heads: self.num_heads as i32,
                    head_dim: self.head_dim as i32,
                    neox_style: false,
                },
                stream,
            )?;
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: d_q.as_ptr(),
                    k: d_k.as_ptr(),
                    v: d_v.as_ptr(),
                    cu_seqlens: d_cu.as_ptr().cast::<i32>(),
                    output: d_attn.as_mut_ptr(),
                    total_tokens: total_seq as i32,
                    num_images: images.len() as i32,
                    num_heads: self.num_heads as i32,
                    head_dim: self.head_dim as i32,
                    softmax_scale: sdpa_scale,
                },
                stream,
            )?;
            blk.out_proj.forward(
                sess,
                DevicePtr::from_buf(&d_attn),
                DeviceMutPtr::from_buf(&d_proj),
                total_seq as i32,
                0.0,
                stream,
            )?;
            ops_vision::layerscale_add_fp16(
                DeviceMutPtr::from_buf(&d_hidden),
                DevicePtr::from_buf(&d_proj),
                blk.ls_1_gamma,
                total_seq as i32,
                h as i32,
                stream,
            )?;

            ops_vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: d_hidden.as_ptr(),
                    residual_in: std::ptr::null(),
                    gamma: blk.ln_2.gamma.as_ptr(),
                    beta: DevicePtr::from_opt(blk.ln_2.beta).as_ptr(),
                    output: d_norm.as_mut_ptr(),
                    residual_out: std::ptr::null_mut(),
                    num_tokens: total_seq as i32,
                    hidden_size: h as i32,
                    eps: self.layer_norm_eps,
                },
                stream,
            )?;
            blk.mlp_fc.forward(
                sess,
                DevicePtr::from_buf(&d_norm),
                DeviceMutPtr::from_buf(&d_mlp),
                total_seq as i32,
                0.0,
                stream,
            )?;
            ops_vision::gelu_fp16(
                DevicePtr::from_buf(&d_mlp),
                DeviceMutPtr::from_buf(&d_mlp),
                (total_seq * self.intermediate_size) as i64,
                stream,
            )?;
            blk.mlp_proj.forward(
                sess,
                DevicePtr::from_buf(&d_mlp),
                DeviceMutPtr::from_buf(&d_proj),
                total_seq as i32,
                0.0,
                stream,
            )?;
            ops_vision::layerscale_add_fp16(
                DeviceMutPtr::from_buf(&d_hidden),
                DevicePtr::from_buf(&d_proj),
                blk.ls_2_gamma,
                total_seq as i32,
                h as i32,
                stream,
            )?;
        }

        // Drop CLS tokens: each image's patches are contiguous at [cu_seqlens[i]+1 .. cu_seqlens[i+1]].
        let d_patches_out = sess.alloc_buffer(total_patches * h * 2)?;
        let mut dst_patch_off = 0usize;
        for w in cu_seqlens.windows(2) {
            let src_start = (w[0] + 1) as usize;
            let n_img_patches = (w[1] - w[0] - 1) as usize;
            if n_img_patches > 0 {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&d_patches_out).byte_add(dst_patch_off * h * 2),
                    DevicePtr::from_buf(&d_hidden).byte_add(src_start * h * 2),
                    n_img_patches * h * 2,
                    stream,
                )?;
                dst_patch_off += n_img_patches;
            }
        }
        let d_m1 = sess.alloc_buffer(total_merged * (self.proj_in.out_features as usize) * 2)?;
        self.proj_in.forward(
            sess,
            DevicePtr::from_buf(&d_patches_out),
            DeviceMutPtr::from_buf(&d_m1),
            total_merged as i32,
            0.0,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&d_m1),
            DeviceMutPtr::from_buf(&d_m1),
            (total_merged * (self.proj_in.out_features as usize)) as i64,
            stream,
        )?;
        let d_out = sess.alloc_buffer(total_merged * self.text_hidden_size * 2)?;
        self.proj_out.forward(
            sess,
            DevicePtr::from_buf(&d_m1),
            DeviceMutPtr::from_buf(&d_out),
            total_merged as i32,
            0.0,
            stream,
        )?;
        // Synchronize before dropping local scratch DeviceBuffers back to the VRAM pool.
        ops_mem::stream_sync(stream)?;
        Ok((d_out, total_merged))
    }

    fn emit_pos_interp_align_false(
        &self,
        gy: usize,
        gx: usize,
        gh: usize,
        gw: usize,
        out: &mut Vec<u16>,
    ) {
        let n = self.posemb_grid_size;
        let d = self.hidden_size;
        let sy = (((gy as f32) + 0.5) * (n as f32) / (gh as f32) - 0.5).clamp(0.0, (n - 1) as f32);
        let sx = (((gx as f32) + 0.5) * (n as f32) / (gw as f32) - 0.5).clamp(0.0, (n - 1) as f32);
        let y0 = (sy.floor() as usize).min(n - 1);
        let x0 = (sx.floor() as usize).min(n - 1);
        let y1 = (y0 + 1).min(n - 1);
        let x1 = (x0 + 1).min(n - 1);
        let dy = sy - (y0 as f32);
        let dx = sx - (x0 as f32);
        let w11 = dy * dx;
        let w10 = dy - w11;
        let w01 = dx - w11;
        let w00 = 1.0f32 - dy - w01;
        let r00 = &self.pos_embed_f32[(y0 * n + x0) * d..(y0 * n + x0 + 1) * d];
        let r01 = &self.pos_embed_f32[(y0 * n + x1) * d..(y0 * n + x1 + 1) * d];
        let r10 = &self.pos_embed_f32[(y1 * n + x0) * d..(y1 * n + x0 + 1) * d];
        let r11 = &self.pos_embed_f32[(y1 * n + x1) * d..(y1 * n + x1 + 1) * d];
        for k in 0..d {
            out.push(f32_to_f16(
                w00 * r00[k] + w01 * r01[k] + w10 * r10[k] + w11 * r11[k],
            ));
        }
    }
}

fn bind_ln(arena: &WeightArena, prefix: &str) -> Result<VisionLayerNormWeights> {
    let (_, gamma) = arena
        .get(&format!("{prefix}.weight"))
        .with_context(|| prefix.to_string())?;
    let beta = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLayerNormWeights {
        gamma: DevicePtr::from_raw(gamma),
        beta,
    })
}

fn bind_lin(arena: &WeightArena, prefix: &str, out_f: usize, in_f: usize) -> Result<VisionLinear> {
    let (meta, ptr) = arena
        .get(&format!("{prefix}.weight"))
        .with_context(|| prefix.to_string())?;
    if meta.shape.len() != 2 || meta.shape[0] as usize != out_f || meta.shape[1] as usize != in_f {
        bail!(
            "Inkling2 vision '{prefix}.weight' shape {:?} != [{out_f}, {in_f}]",
            meta.shape
        );
    }
    let bias = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLinear {
        weight: DevicePtr::from_raw(ptr),
        bias,
        out_features: out_f as i32,
        in_features: in_f as i32,
    })
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use crate::preprocess::decode_image_bytes;

    #[test]
    #[ignore]
    fn inkling2_vit_full_tensor_parity_dump() -> Result<()> {
        let pack_root = std::env::var("ONECAT_TEST_PACK_DIR").map_err(|_| {
            anyhow::anyhow!("set ONECAT_TEST_PACK_DIR to an Inkling-2 .1cw TP2 pack dir")
        })?;
        let pack_dir = std::path::Path::new(&pack_root);
        let sessions = vec![Session::new(0)?, Session::new(1)?];
        let comms = onecat_ops::Comm::create_local_p2p(&sessions)?;
        let opts = onecat_weights::LoadOptions::default();
        let mut loaded: Vec<(Session, WeightArena)> = std::thread::scope(|s| {
            let handles: Vec<_> = sessions
                .into_iter()
                .zip(comms)
                .enumerate()
                .map(|(r, (sess, comm))| {
                    let opts = &opts;
                    s.spawn(move || {
                        let a = WeightArena::load_rank(&sess, Some(&comm), pack_dir, r, 2, opts)?;
                        drop(comm);
                        Ok::<_, anyhow::Error>((sess, a))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| anyhow::anyhow!("loader panic"))?)
                .collect::<Result<Vec<_>>>()
        })?;
        let (sess, arena0) = loaded.remove(0);
        let stream = sess.compute_stream();
        let tower = Inkling2VisionTower::from_arena(&arena0, stream)?
            .ok_or_else(|| anyhow::anyhow!("missing Inkling2VisionTower in rank0.1cw"))?;

        let img_a = decode_image_bytes(&std::fs::read("/tmp/inkling2_vis_a.png")?, None)?;
        let img_b = decode_image_bytes(&std::fs::read("/tmp/inkling2_vis_b.png")?, None)?;
        let (pa, ga, na) = prepare_inkling2_image(&img_a, INKLING2_MAX_IMAGE_TOKENS)?;
        let (pb, gb, nb) = prepare_inkling2_image(&img_b, INKLING2_MAX_IMAGE_TOKENS)?;
        let h = tower.text_hidden_size;

        let dump = |imgs: &[&RgbImage], path: &str| -> Result<Vec<u16>> {
            let (buf, ntok) = tower.encode_images(&sess, imgs, stream)?;
            let mut host = vec![0u16; ntok * h];
            buf.copy_to_host_slice(&mut host, stream)?;
            ops_mem::stream_sync(stream)?;
            let bytes: Vec<u8> = host.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(path, &bytes)?;
            Ok(host)
        };

        let out_a = dump(&[&pa], "/tmp/inkling2_vis_a_v2.f16")?;
        let out_b = dump(&[&pb], "/tmp/inkling2_vis_b_v2.f16")?;
        let out_ab = dump(&[&pa, &pb], "/tmp/inkling2_vis_ab_v2.f16")?;
        let out_ba = dump(&[&pb, &pa], "/tmp/inkling2_vis_ba_v2.f16")?;

        assert_eq!(out_a.len(), na * h);
        assert_eq!(out_b.len(), nb * h);
        assert_eq!(out_ab.len(), (na + nb) * h);
        assert_eq!(out_ba.len(), (na + nb) * h);

        let max_diff_f16 = |x: &[u16], y: &[u16]| -> f32 {
            x.iter()
                .zip(y.iter())
                .map(|(&a, &b)| (f16_to_f32(a) - f16_to_f32(b)).abs())
                .fold(0.0f32, f32::max)
        };
        let d_ab_a = max_diff_f16(&out_ab[..na * h], &out_a);
        let d_ab_b = max_diff_f16(&out_ab[na * h..], &out_b);
        let d_ba_b = max_diff_f16(&out_ba[..nb * h], &out_b);
        let d_ba_a = max_diff_f16(&out_ba[nb * h..], &out_a);
        eprintln!(
            "PARITY_SHAPES A={:?}(N={na}) B={:?}(N={nb}) H={h} batch_max_diff=[ab_a={d_ab_a:.2e}, ab_b={d_ab_b:.2e}, ba_b={d_ba_b:.2e}, ba_a={d_ba_a:.2e}]",
            ga, gb
        );
        assert!(d_ab_a <= 1e-2 && d_ab_b <= 1e-2 && d_ba_b <= 1e-2 && d_ba_a <= 1e-2);
        Ok(())
    }
}
