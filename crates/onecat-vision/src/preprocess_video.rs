// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multi-Frame Video (temporal_patch_size=2) & Mixed Media Step Batching.

use std::borrow::Cow;

use anyhow::{Context, Result, bail};

use crate::preprocess::{
    PreparedVisionBatch, PreprocessConfig, RgbImage, build_rope_2d_tables, pack_rgb_patches,
    resize_rgb_bilinear, smart_resize_grid,
};

/// Packs one temporal slice of `temporal_patch_size` equally-sized RGB frames into Conv3d-aligned
/// uint8 patch vectors (`[gh * gw, temporal_patch_size * patch_size * patch_size * 3]`).
pub fn pack_rgb_video_slice(
    slice_frames: &[&RgbImage],
    patch_size: usize,
    merge_size: usize,
    merge_grouped: bool,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    let Some(&first) = slice_frames.first() else {
        bail!("pack_rgb_video_slice: slice_frames must be non-empty");
    };
    if patch_size == 0 || merge_size == 0 {
        bail!("pack_rgb_video_slice: patch_size and merge_size must be > 0");
    }
    if !first.height.is_multiple_of(patch_size) || !first.width.is_multiple_of(patch_size) {
        bail!(
            "pack_rgb_video_slice: frame {}x{} not divisible by patch_size {patch_size}",
            first.height,
            first.width
        );
    }
    for (idx, frame) in slice_frames.iter().enumerate().skip(1) {
        if frame.height != first.height || frame.width != first.width {
            bail!(
                "pack_rgb_video_slice: frame {idx} ({}x{}) != frame 0 ({}x{})",
                frame.width,
                frame.height,
                first.width,
                first.height
            );
        }
    }
    let (gh, gw) = (first.height / patch_size, first.width / patch_size);
    if !gh.is_multiple_of(merge_size) || !gw.is_multiple_of(merge_size) {
        bail!("pack_rgb_video_slice: grid {gh}x{gw} not divisible by merge_size {merge_size}");
    }

    let tp = slice_frames.len();
    out.reserve(gh * gw * tp * patch_size * patch_size * 3);
    let emit_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
        let (y0, x0) = (py * patch_size, px * patch_size);
        for frame in slice_frames {
            for dy in 0..patch_size {
                let row_off = ((y0 + dy) * frame.width + x0) * 3;
                out.extend_from_slice(&frame.data[row_off..row_off + patch_size * 3]);
            }
        }
    };

    if merge_grouped {
        for bh in 0..(gh / merge_size) {
            for bw in 0..(gw / merge_size) {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        emit_patch(bh * merge_size + mh, bw * merge_size + mw, out);
                    }
                }
            }
        }
    } else {
        for py in 0..gh {
            for px in 0..gw {
                emit_patch(py, px, out);
            }
        }
    }
    Ok((gh, gw))
}

/// One static image or multi-frame video clip in a mixed prefill step batch.
pub enum MediaStepItem<'a> {
    Image {
        image: &'a RgbImage,
        expected_merged: usize,
    },
    Video {
        frames: &'a [&'a RgbImage],
        expected_merged: usize,
    },
}

fn append_video_frames(
    frames: &[&RgbImage],
    expected_merged: usize,
    cfg: &PreprocessConfig,
    packed_rgb_u8: &mut Vec<u8>,
    grids: &mut Vec<(usize, usize)>,
    grid_hw: &mut Vec<i32>,
) -> Result<()> {
    let Some(&first) = frames.first() else {
        bail!("prepare_video_batch: frames must be non-empty");
    };
    let tp = cfg.temporal_patch_size;
    let factor = cfg
        .patch_size
        .checked_mul(cfg.merge_size)
        .context("factor overflow")?;
    if tp == 0 || factor == 0 {
        bail!("prepare_video_batch: invalid PreprocessConfig");
    }
    let grid_t = frames.len().div_ceil(tp);
    let already_exact = expected_merged > 0
        && first.height.is_multiple_of(factor)
        && first.width.is_multiple_of(factor)
        && frames
            .iter()
            .all(|f| f.height == first.height && f.width == first.width)
        && grid_t * (first.height / factor) * (first.width / factor) == expected_merged;

    let (target_h, target_w) = if already_exact {
        (first.height, first.width)
    } else {
        let g = smart_resize_grid(
            first.height,
            first.width,
            cfg.patch_size,
            cfg.merge_size,
            cfg.min_pixels,
            cfg.max_pixels,
        )?;
        if expected_merged > 0 && grid_t * g.num_merged_tokens() != expected_merged {
            bail!(
                "video {} frames {}x{} resized to {} merged tokens, expected {expected_merged}",
                frames.len(),
                first.width,
                first.height,
                grid_t * g.num_merged_tokens()
            );
        }
        (g.height, g.width)
    };

    let mut resized: Vec<Cow<'_, RgbImage>> = Vec::with_capacity(frames.len());
    for &f in frames {
        if f.height == target_h && f.width == target_w {
            resized.push(Cow::Borrowed(f));
        } else {
            resized.push(Cow::Owned(resize_rgb_bilinear(f, target_h, target_w)?));
        }
    }

    let mut slice_refs: Vec<&RgbImage> = Vec::with_capacity(tp);
    for t in 0..grid_t {
        slice_refs.clear();
        for dt in 0..tp {
            let idx = (t * tp + dt).min(resized.len() - 1);
            slice_refs.push(resized[idx].as_ref());
        }
        let (gh, gw) = pack_rgb_video_slice(
            &slice_refs,
            cfg.patch_size,
            cfg.merge_size,
            cfg.merge_grouped,
            packed_rgb_u8,
        )?;
        grids.push((gh, gw));
        grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
        grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
    }
    Ok(())
}

/// Packs an ordered multi-frame video clip using real adjacent-frame temporal pairing
/// (`grid_t = frames.len().div_ceil(temporal_patch_size)`, duplicating the last frame if odd).
pub fn prepare_video_batch(
    frames: &[&RgbImage],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    prepare_media_step_batch(
        &[MediaStepItem::Video {
            frames,
            expected_merged: 0,
        }],
        cfg,
    )
}

/// Packs a mixed list of static images and multi-frame video clips into one contiguous GPU batch.
pub fn prepare_media_step_batch(
    items: &[MediaStepItem<'_>],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    let patch_dim = cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * 3;
    let m2 = cfg.merge_size * cfg.merge_size;
    let factor = cfg
        .patch_size
        .checked_mul(cfg.merge_size)
        .context("factor overflow")?;
    if m2 == 0 || patch_dim == 0 || factor == 0 {
        bail!("prepare_media_step_batch: invalid PreprocessConfig");
    }

    let mut packed_rgb_u8 = Vec::new();
    let mut grids = Vec::new();
    let mut grid_hw = Vec::new();
    for item in items {
        match *item {
            MediaStepItem::Image {
                image,
                expected_merged,
            } => {
                let exact = image.height.is_multiple_of(factor)
                    && image.width.is_multiple_of(factor)
                    && (image.height / factor) * (image.width / factor) == expected_merged;
                let (gh, gw) = if exact {
                    pack_rgb_patches(
                        image,
                        cfg.patch_size,
                        cfg.temporal_patch_size,
                        cfg.merge_size,
                        cfg.merge_grouped,
                        &mut packed_rgb_u8,
                    )?
                } else {
                    let g = smart_resize_grid(
                        image.height,
                        image.width,
                        cfg.patch_size,
                        cfg.merge_size,
                        cfg.min_pixels,
                        cfg.max_pixels,
                    )?;
                    if expected_merged > 0 && g.num_merged_tokens() != expected_merged {
                        bail!(
                            "vision image {}x{} resized to {} merged tokens, expected {expected_merged}",
                            image.width,
                            image.height,
                            g.num_merged_tokens()
                        );
                    }
                    let r = resize_rgb_bilinear(image, g.height, g.width)?;
                    pack_rgb_patches(
                        &r,
                        cfg.patch_size,
                        cfg.temporal_patch_size,
                        cfg.merge_size,
                        cfg.merge_grouped,
                        &mut packed_rgb_u8,
                    )?
                };
                grids.push((gh, gw));
                grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
                grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
            }
            MediaStepItem::Video {
                frames,
                expected_merged,
            } => append_video_frames(
                frames,
                expected_merged,
                cfg,
                &mut packed_rgb_u8,
                &mut grids,
                &mut grid_hw,
            )?,
        }
    }

    let rope = build_rope_2d_tables(
        &grids,
        cfg.head_dim,
        cfg.merge_size,
        cfg.rope_theta,
        cfg.merge_grouped,
    )?;
    Ok(PreparedVisionBatch {
        packed_rgb_u8,
        cu_seqlens: rope.cu_seqlens,
        grid_hw,
        rope_cos: rope.cos,
        rope_sin: rope.sin,
        num_images: grids.len(),
        total_patches: rope.total_tokens,
        total_merged_tokens: rope.total_tokens / m2,
        patch_dim,
        merge_grouped: cfg.merge_grouped,
    })
}
