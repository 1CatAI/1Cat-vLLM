// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Pure-SM70 GPU Gemma 4 Multimodal Projector & Unified Encoder-Free
// Vision Embedder (ZERO unsafe), plus unit tests for Gemma 4 vision preprocessing.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatRmsNormDesc, OnecatStream,
    OnecatVisionLayerNormDesc, Session,
};
use onecat_weights::{LoadedTensor, WeightArena};

use super::{Gemma4PreparedPatches, lookup_factorized_posemb_fp16};

/// Pure-SM70 GPU `Gemma4MultimodalEmbedder` projector (`rms_norm_no_weight -> linear`).
pub struct Gemma4MultimodalProjector {
    pub vision_hidden_size: i32,
    pub text_hidden_size: i32,
    rms_eps: f32,
    proj_w: DevicePtr,
    d_ones_fp16: DeviceBuffer,
}

impl Gemma4MultimodalProjector {
    pub fn from_arena(
        sess: &Session,
        arena: &WeightArena,
        rms_eps: f32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some((meta, proj_w)) = first_arena_opt(
            arena,
            &[
                "embed_vision.embedding_projection.weight",
                "model.embed_vision.embedding_projection.weight",
            ],
        ) else {
            return Ok(None);
        };
        if meta.shape.len() != 2 {
            bail!(
                "expected 2D embedding_projection.weight, got {:?}",
                meta.shape
            );
        }
        let (text_hidden_size, vision_hidden_size) = (meta.shape[0] as i32, meta.shape[1] as i32);
        let ones = vec![0x3C00u16; vision_hidden_size as usize];
        let d_ones_fp16 = sess.alloc_buffer(ones.len() * 2)?;
        d_ones_fp16.copy_from_host_slice(&ones, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Some(Self {
            vision_hidden_size,
            text_hidden_size,
            rms_eps,
            proj_w,
            d_ones_fp16,
        }))
    }

    pub fn project(
        &self,
        sess: &Session,
        input: DevicePtr,
        scratch: DeviceMutPtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: input.as_ptr(),
                weight: self.d_ones_fp16.as_ptr(),
                output: scratch.as_mut_ptr(),
                num_tokens,
                hidden_size: self.vision_hidden_size,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        run_gemm(
            sess,
            scratch.as_const(),
            self.proj_w,
            DevicePtr::null(),
            output,
            num_tokens,
            self.text_hidden_size,
            self.vision_hidden_size,
            stream,
        )
    }
}

/// Pure-SM70 GPU `Gemma4UnifiedVisionEmbedder` + `Gemma4MultimodalEmbedder` (ZERO `unsafe`).
pub struct Gemma4UnifiedEmbedder {
    patch_dim: i32,
    mm_embed_dim: i32,
    posemb_size: usize,
    ln_eps: f32,
    ln1: (DevicePtr, DevicePtr),
    dense: (DevicePtr, DevicePtr),
    ln2: (DevicePtr, DevicePtr),
    pos_norm: (DevicePtr, DevicePtr),
    pos_table_host_fp16: Vec<u16>,
    projector: Gemma4MultimodalProjector,
}

impl Gemma4UnifiedEmbedder {
    pub fn from_arena(
        sess: &Session,
        arena: &WeightArena,
        rms_eps: f32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some((pd_meta, pd_w)) = first_arena_opt(
            arena,
            &[
                "vision_embedder.patch_dense.weight",
                "model.vision_embedder.patch_dense.weight",
            ],
        ) else {
            return Ok(None);
        };
        if pd_meta.shape.len() != 2 {
            bail!("expected 2D patch_dense.weight, got {:?}", pd_meta.shape);
        }
        let (mm_embed_dim, patch_dim) = (pd_meta.shape[0] as i32, pd_meta.shape[1] as i32);
        let bind_ln = |sub: &str| -> Result<(DevicePtr, DevicePtr)> {
            let (_, w) = req_arena(
                arena,
                &[
                    &format!("vision_embedder.{sub}.weight"),
                    &format!("model.vision_embedder.{sub}.weight"),
                ],
            )?;
            let b = opt_arena_ptr(
                arena,
                &[
                    &format!("vision_embedder.{sub}.bias"),
                    &format!("model.vision_embedder.{sub}.bias"),
                ],
            );
            Ok((w, b))
        };
        let (ln1, ln2, pos_norm) = (
            bind_ln("patch_ln1")?,
            bind_ln("patch_ln2")?,
            bind_ln("pos_norm")?,
        );
        let pd_b = opt_arena_ptr(
            arena,
            &[
                "vision_embedder.patch_dense.bias",
                "model.vision_embedder.patch_dense.bias",
            ],
        );
        let (pe_meta, pe_ptr) = req_arena(
            arena,
            &[
                "vision_embedder.pos_embedding",
                "model.vision_embedder.pos_embedding",
            ],
        )?;
        if pe_meta.shape.len() != 3
            || pe_meta.shape[1] != 2
            || pe_meta.shape[2] as i32 != mm_embed_dim
        {
            bail!("invalid Unified pos_embedding shape {:?}", pe_meta.shape);
        }
        let posemb_size = pe_meta.shape[0] as usize;
        let pos_table_host_fp16 = ops_mem::read_device_vec::<u16>(
            pe_ptr,
            posemb_size * 2 * (mm_embed_dim as usize),
            stream,
        )?;
        let projector = Gemma4MultimodalProjector::from_arena(sess, arena, rms_eps, stream)?
            .ok_or_else(|| anyhow::anyhow!("Unified vision missing embed_vision projection"))?;
        Ok(Some(Self {
            patch_dim,
            mm_embed_dim,
            posemb_size,
            ln_eps: 1e-6,
            ln1,
            dense: (pd_w, pd_b),
            ln2,
            pos_norm,
            pos_table_host_fp16,
            projector,
        }))
    }

    #[inline]
    pub const fn text_hidden_size(&self) -> i32 {
        self.projector.text_hidden_size
    }

    pub fn encode_patches(
        &self,
        sess: &Session,
        prepared: &Gemma4PreparedPatches,
        stream: OnecatStream,
    ) -> Result<DeviceBuffer> {
        let n = prepared.grid.num_patches;
        if n == 0 {
            return Ok(sess.alloc_buffer(0)?);
        }
        let (pd, ed, hd) = (
            self.patch_dim as usize,
            self.mm_embed_dim as usize,
            self.projector.text_hidden_size as usize,
        );
        if prepared.pixel_values_fp16.len() < n * pd {
            bail!(
                "pixel_values len {} < {}",
                prepared.pixel_values_fp16.len(),
                n * pd
            );
        }
        let (d_raw, d_ln1) = (
            sess.alloc_buffer(n * pd * 2)?,
            sess.alloc_buffer(n * pd * 2)?,
        );
        let (d_emb, d_ln2, d_pos) = (
            sess.alloc_buffer(n * ed * 2)?,
            sess.alloc_buffer(n * ed * 2)?,
            sess.alloc_buffer(n * ed * 2)?,
        );
        let d_out = sess.alloc_buffer(n * hd * 2)?;

        d_raw.copy_from_host_slice(&prepared.pixel_values_fp16[..n * pd], stream)?;
        let pos_fp16 = lookup_factorized_posemb_fp16(
            &self.pos_table_host_fp16,
            self.posemb_size,
            ed,
            &prepared.pixel_position_ids[..n],
        )?;
        d_pos.copy_from_host_slice(&pos_fp16, stream)?;

        let m = n as i32;
        run_ln(
            DevicePtr::from_buf(&d_raw),
            DevicePtr::null(),
            self.ln1,
            DeviceMutPtr::from_buf(&d_ln1),
            m,
            self.patch_dim,
            self.ln_eps,
            stream,
        )?;
        run_gemm(
            sess,
            DevicePtr::from_buf(&d_ln1),
            self.dense.0,
            self.dense.1,
            DeviceMutPtr::from_buf(&d_emb),
            m,
            self.mm_embed_dim,
            self.patch_dim,
            stream,
        )?;
        run_ln(
            DevicePtr::from_buf(&d_emb),
            DevicePtr::null(),
            self.ln2,
            DeviceMutPtr::from_buf(&d_ln2),
            m,
            self.mm_embed_dim,
            self.ln_eps,
            stream,
        )?;
        run_ln(
            DevicePtr::from_buf(&d_ln2),
            DevicePtr::from_buf(&d_pos),
            self.pos_norm,
            DeviceMutPtr::from_buf(&d_emb),
            m,
            self.mm_embed_dim,
            self.ln_eps,
            stream,
        )?;
        self.projector.project(
            sess,
            DevicePtr::from_buf(&d_emb),
            DeviceMutPtr::from_buf(&d_ln2),
            DeviceMutPtr::from_buf(&d_out),
            m,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        Ok(d_out)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ln(
    input: DevicePtr,
    res: DevicePtr,
    gb: (DevicePtr, DevicePtr),
    out: DeviceMutPtr,
    m: i32,
    h: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    ops_vision::layernorm_fp16(
        &OnecatVisionLayerNormDesc {
            input: input.as_ptr(),
            residual_in: res.as_ptr(),
            gamma: gb.0.as_ptr(),
            beta: gb.1.as_ptr(),
            output: out.as_mut_ptr(),
            residual_out: ptr::null_mut(),
            num_tokens: m,
            hidden_size: h,
            eps,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_gemm(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    bias: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: a.as_ptr(),
            b: b.as_ptr(),
            bias: bias.as_ptr(),
            c: c.as_mut_ptr(),
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
            out_fp32: false,
            accumulate_fp32: true,
        },
        stream,
    )
}

fn first_arena_opt<'a>(
    arena: &'a WeightArena,
    keys: &[&str],
) -> Option<(&'a LoadedTensor, DevicePtr)> {
    keys.iter()
        .find_map(|&k| arena.get_opt(k).map(|(m, p)| (m, DevicePtr::from_raw(p))))
}

fn req_arena<'a>(arena: &'a WeightArena, keys: &[&str]) -> Result<(&'a LoadedTensor, DevicePtr)> {
    first_arena_opt(arena, keys).ok_or_else(|| {
        anyhow::anyhow!("missing Gemma 4 vision tensor (tried: {})", keys.join(", "))
    })
}

fn opt_arena_ptr(arena: &WeightArena, keys: &[&str]) -> DevicePtr {
    first_arena_opt(arena, keys).map_or(DevicePtr::null(), |(_, p)| p)
}

#[cfg(test)]
mod tests {
    use onecat_weights::{f16_to_f32, f32_to_f16};
    use serde_json::json;

    use crate::preprocess::RgbImage;

    use super::super::*;

    #[test]
    fn gemma4_grid_and_soft_tokens_preserve_aspect_and_bounds() {
        let g = compute_gemma4_grid(1024, 1024, 16, 3, 280).expect("square grid");
        assert_eq!(
            (g.target_h % 48, g.target_w % 48, g.target_h == g.target_w),
            (0, 0, true)
        );
        assert!(
            g.num_patches <= g.max_patches && g.num_soft_tokens <= 280 && g.num_soft_tokens > 0
        );
        let pano = compute_gemma4_grid(100, 4000, 16, 3, 280).expect("panoramic grid");
        assert!(
            pano.target_h >= 48 && pano.target_w > pano.target_h && pano.num_soft_tokens <= 280
        );
        let uni = compute_gemma4_grid(512, 256, 16, 1, 280).expect("unified grid");
        assert_eq!(uni.num_soft_tokens, uni.num_patches);
        assert_eq!(normalize_gemma4_soft_token_budget(200), 280);
    }

    #[test]
    fn gemma4_patchify_coordinates_and_padding_mask() {
        let cfg = Gemma4VisionConfig {
            patch_size: 4,
            pooling_kernel_size: 2,
            default_output_length: 4,
            ..Default::default()
        };
        let img = RgbImage::solid(16, 8, [255, 128, 0]).expect("solid image");
        let prep = prepare_gemma4_image_patches(&img, &cfg, None).expect("patchify");
        assert_eq!(prep.grid.max_patches, 16);
        for i in 0..prep.grid.num_patches {
            assert!(!prep.padding_mask[i] && prep.pixel_position_ids[i][0] >= 0);
        }
        for i in prep.grid.num_patches..prep.grid.max_patches {
            assert!(prep.padding_mask[i] && prep.pixel_position_ids[i] == [-1, -1]);
        }
        assert!((f16_to_f32(prep.pixel_values_fp16[0]) - 1.0).abs() < 1e-2);
        assert!((f16_to_f32(prep.pixel_values_fp16[2]) + 1.0).abs() < 1e-2);
    }

    #[test]
    fn gemma4_tokens_bidirectional_spans_and_config_parsing() {
        let cfg = Gemma4VisionConfig::from_config_json(&json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "boi_token_id": 255999, "eoi_token_id": 258882, "image_token_id": 258880, "video_token_id": 258884,
            "text_config": { "hidden_size": 2816, "use_bidirectional_attention": "vision" },
            "vision_config": { "patch_size": 16, "pooling_kernel_size": 3, "standardize": true }
        }));
        assert_eq!(cfg.mode, Gemma4VisionMode::SiglipTower);
        assert!(cfg.standardize && gemma4_layer_uses_bidirectional_vision(true, &cfg));
        assert!(!gemma4_layer_uses_bidirectional_vision(false, &cfg));

        let img_toks = build_gemma4_image_tokens(&cfg, 4);
        assert_eq!(
            img_toks,
            vec![255_999, 258_880, 258_880, 258_880, 258_880, 258_882]
        );
        let mut seq = vec![1, 2];
        seq.extend_from_slice(&img_toks);
        seq.push(3);
        assert_eq!(
            extract_gemma4_vision_spans(&seq, &cfg),
            vec![BidirectionalVisionSpan {
                start_tok: 3,
                end_tok: 7
            }]
        );

        let ucfg = Gemma4VisionConfig::from_config_json(&json!({
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "mm_embed_dim": 1536, "mm_posemb_size": 64, "text_config": { "hidden_size": 2560 }
        }));
        assert_eq!(ucfg.mode, Gemma4VisionMode::UnifiedEncoderFree);
        assert_eq!(
            (
                ucfg.pooling_kernel_size,
                ucfg.hidden_size,
                ucfg.position_embedding_size
            ),
            (1, 1536, 64)
        );
    }

    #[test]
    fn factorized_posemb_and_spatial_pool_math() {
        let table: Vec<u16> = [1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0]
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let out = lookup_factorized_posemb_fp16(&table, 2, 2, &[[0, 1], [1, 0], [-1, -1]])
            .expect("posemb");
        assert!(
            (f16_to_f32(out[0]) - 31.0).abs() < 1e-2 && (f16_to_f32(out[2]) - 13.0).abs() < 1e-2
        );
        assert_eq!(f16_to_f32(out[4]), 0.0);

        let grid = Gemma4ImageGrid {
            target_h: 8,
            target_w: 8,
            grid_h: 2,
            grid_w: 2,
            num_patches: 4,
            max_patches: 4,
            num_soft_tokens: 1,
            pooling_kernel_size: 2,
        };
        let pooled = spatial_pool_2d_fp16(&[f32_to_f16(1.0); 16], &grid, 4).expect("pool");
        assert!(pooled.iter().all(|&h| (f16_to_f32(h) - 2.0).abs() < 1e-2));
    }
}
