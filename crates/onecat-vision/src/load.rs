// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — WeightArena VisionTower auto-loader, exact Qwen3/3.5/4-VL
// 2D learned pos_embed bilinear interpolation, and HF vision metadata resolver.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_weights::WeightSource as _;
use onecat_weights::{WeightArena, f16_to_f32, f32_to_f16};
use serde_json::Value;
use tracing::info;

use crate::arch::VisionArch;
use crate::tower::{
    VisionBlockWeights, VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionTower,
    VisionTowerConfig, VisionTowerWeights,
};

/// Default Qwen3.5 / Qwen3.8 / Qwen4 multimodal special token IDs.
pub const DEFAULT_VISION_START_TOKEN_ID: i32 = 248053;
pub const DEFAULT_VISION_END_TOKEN_ID: i32 = 248054;
pub const DEFAULT_IMAGE_TOKEN_ID: i32 = 248056;

/// Default Qwen3.5 / Qwen4 ViT smart-resize bounds (factor = 16 * 2 = 32).
pub const DEFAULT_MIN_PIXELS: usize = 64 * 32 * 32; // 65,536 (256x256 = 64 merged tokens)
pub const DEFAULT_MAX_PIXELS: usize = 1280 * 32 * 32; // 1,310,720 (1280 merged tokens)

/// Learned 2D ViT positional embedding table (`[num_grid_per_side^2, hidden_size]`),
/// pre-decoded to FP32 on host at boot for fast exact bilinear interpolation.
#[derive(Debug, Clone)]
pub struct VisionPosEmbed {
    pub table_f32: Vec<f32>,
    pub num_grid_per_side: usize,
    pub hidden_size: usize,
}

impl VisionPosEmbed {
    pub fn from_fp16_u16(raw_f16: &[u16], num_pos: usize, hidden_size: usize) -> Result<Self> {
        let side = isqrt_exact(num_pos).ok_or_else(|| {
            anyhow::anyhow!("pos_embed num_position_embeddings={num_pos} is not a perfect square")
        })?;
        let expected = num_pos
            .checked_mul(hidden_size)
            .context("pos_embed element count overflow")?;
        if raw_f16.len() != expected {
            bail!(
                "pos_embed len {} != expected {} ({num_pos} x {hidden_size})",
                raw_f16.len(),
                expected
            );
        }
        let table_f32 = raw_f16.iter().map(|&h| f16_to_f32(h)).collect();
        Ok(Self {
            table_f32,
            num_grid_per_side: side,
            hidden_size,
        })
    }
}

/// Bilinearly interpolates a 2D `[N, N, D]` learned `pos_embed` table to each `(gh, gw)` image
/// grid in exact Qwen3-VL / Qwen3.5 `fast_pos_embed_interpolate` spatial-merge order (`[L, D]` FP16).
pub fn interpolate_pos_embed_fp16(
    pe: &VisionPosEmbed,
    grid_hw: &[i32],
    merge_size: usize,
    merge_grouped: bool,
) -> Result<Vec<u16>> {
    if !grid_hw.len().is_multiple_of(2) || merge_size == 0 || pe.num_grid_per_side == 0 {
        bail!("interpolate_pos_embed_fp16: invalid grid_hw or merge_size");
    }
    let n = pe.num_grid_per_side;
    let d = pe.hidden_size;
    let total_patches: usize = grid_hw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|g| (g[0].max(0) as usize) * (g[1].max(0) as usize))
        .sum();
    let mut out = Vec::with_capacity(total_patches * d);

    let emit_interp = |hi: f32, wi: f32, out: &mut Vec<u16>| {
        let hf = (hi.floor() as usize).min(n - 1);
        let wf = (wi.floor() as usize).min(n - 1);
        let hc = (hf + 1).min(n - 1);
        let wc = (wf + 1).min(n - 1);
        let dh = hi - (hf as f32);
        let dw = wi - (wf as f32);

        let w11 = dh * dw;
        let w10 = dh - w11;
        let w01 = dw - w11;
        let w00 = 1.0f32 - dh - w01;

        let r00 = &pe.table_f32[(hf * n + wf) * d..(hf * n + wf + 1) * d];
        let r01 = &pe.table_f32[(hf * n + wc) * d..(hf * n + wc + 1) * d];
        let r10 = &pe.table_f32[(hc * n + wf) * d..(hc * n + wf + 1) * d];
        let r11 = &pe.table_f32[(hc * n + wc) * d..(hc * n + wc + 1) * d];

        for k in 0..d {
            let v = w00 * r00[k] + w01 * r01[k] + w10 * r10[k] + w11 * r11[k];
            out.push(f32_to_f16(v));
        }
    };

    for pair in grid_hw.as_chunks::<2>().0 {
        let gh = usize::try_from(pair[0]).context("negative grid_h")?;
        let gw = usize::try_from(pair[1]).context("negative grid_w")?;
        if merge_grouped && (gh % merge_size != 0 || gw % merge_size != 0) {
            bail!(
                "interpolate_pos_embed_fp16: grid {gh}x{gw} not divisible by merge_size {merge_size}"
            );
        }
        let h_idxs = linspace_f32(n - 1, gh);
        let w_idxs = linspace_f32(n - 1, gw);

        if merge_grouped {
            for bh in 0..(gh / merge_size) {
                for bw in 0..(gw / merge_size) {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let y = bh * merge_size + mh;
                            let x = bw * merge_size + mw;
                            emit_interp(h_idxs[y], w_idxs[x], &mut out);
                        }
                    }
                }
            }
        } else {
            for &hi in &h_idxs {
                for &wi in &w_idxs {
                    emit_interp(hi, wi, &mut out);
                }
            }
        }
    }
    Ok(out)
}

fn linspace_f32(max_val: usize, count: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0.0f32];
    }
    let scale = (max_val as f32) / ((count - 1) as f32);
    (0..count).map(|i| (i as f32) * scale).collect()
}

/// Returns `true` when `arena` contains a Vision Transformer tower (`visual.*` or `model.visual.*`).
pub fn has_vision_weights(arena: &WeightArena) -> bool {
    detect_vision_prefix(arena).is_some()
}

fn detect_vision_prefix(arena: &WeightArena) -> Option<&'static str> {
    for prefix in ["visual", "model.visual"] {
        if arena.has(&format!("{prefix}.patch_embed.proj.weight")) {
            return Some(prefix);
        }
    }
    None
}

impl VisionTower {
    /// Auto-detects `visual.*` or `model.visual.*` tensors inside `arena`, infers the exact
    /// `VisionTowerConfig` directly from tensor shapes, and builds a ready-to-run `VisionTower`.
    /// Returns `Ok(None)` with zero VRAM cost for text-only `.1cw` packs.
    pub fn from_arena(
        _sess: &Session,
        arena: &WeightArena,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some(prefix) = detect_vision_prefix(arena) else {
            return Ok(None);
        };

        let (pe_meta, pe_ptr) = arena.get(&format!("{prefix}.patch_embed.proj.weight"))?;
        let pe_bias = arena
            .get_opt(&format!("{prefix}.patch_embed.proj.bias"))
            .map(|(_, p)| DevicePtr::from_raw(p));
        let (hidden_size, patch_size, temporal_patch_size, patch_dim) =
            infer_patch_embed_dims(&pe_meta.shape)?;

        let mut num_layers = 0usize;
        while arena.has(&format!("{prefix}.blocks.{num_layers}.attn.qkv.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("found '{prefix}.patch_embed.proj.weight' but zero vision blocks in .1cw arena");
        }

        let is_swiglu = arena.has(&format!("{prefix}.blocks.0.mlp.gate_proj.weight"))
            && arena.has(&format!("{prefix}.blocks.0.mlp.up_proj.weight"))
            && arena.has(&format!("{prefix}.blocks.0.mlp.down_proj.weight"));
        let mlp_fc1_suffix = if arena.has(&format!("{prefix}.blocks.0.mlp.linear_fc1.weight")) {
            ("linear_fc1", "linear_fc2")
        } else {
            ("fc1", "fc2")
        };
        let fc1_probe_key = if is_swiglu {
            format!("{prefix}.blocks.0.mlp.gate_proj.weight")
        } else {
            format!("{prefix}.blocks.0.mlp.{}.weight", mlp_fc1_suffix.0)
        };
        let (fc1_meta, _) = arena.get(&fc1_probe_key)?;
        if fc1_meta.shape.len() != 2 || fc1_meta.shape[1] as usize != hidden_size {
            bail!(
                "unexpected vision mlp '{fc1_probe_key}' shape {:?} for hidden_size={hidden_size}",
                fc1_meta.shape
            );
        }
        let intermediate_size = fc1_meta.shape[0] as usize;

        let (proj1_prefix, proj2_prefix) =
            if arena.has(&format!("{prefix}.merger.linear_fc1.weight")) {
                (
                    format!("{prefix}.merger.linear_fc1"),
                    format!("{prefix}.merger.linear_fc2"),
                )
            } else {
                (
                    format!("{prefix}.merger.mlp.0"),
                    format!("{prefix}.merger.mlp.2"),
                )
            };
        let (proj1_meta, proj1_ptr) = arena.get(&format!("{proj1_prefix}.weight"))?;
        if proj1_meta.shape.len() != 2 {
            bail!(
                "unexpected vision '{proj1_prefix}.weight' shape {:?}",
                proj1_meta.shape
            );
        }
        let projector_hidden_size = proj1_meta.shape[0] as usize;
        let merged_dim = proj1_meta.shape[1] as usize;
        if !merged_dim.is_multiple_of(hidden_size) {
            bail!(
                "vision '{proj1_prefix}' in_features={merged_dim} not divisible by hidden_size={hidden_size}"
            );
        }
        let merge_size = isqrt_exact(merged_dim / hidden_size).ok_or_else(|| {
            anyhow::anyhow!(
                "vision merged_dim/hidden_size={} is not a perfect square",
                merged_dim / hidden_size
            )
        })?;

        let (proj2_meta, proj2_ptr) = arena.get(&format!("{proj2_prefix}.weight"))?;
        if proj2_meta.shape.len() != 2 || proj2_meta.shape[1] as usize != projector_hidden_size {
            bail!(
                "unexpected vision '{proj2_prefix}.weight' shape {:?}",
                proj2_meta.shape
            );
        }
        let text_hidden_size = proj2_meta.shape[0] as usize;
        let (num_heads, head_dim) = infer_vision_heads(hidden_size)?;

        let pos_embed = if let Some((pos_meta, pos_ptr)) =
            arena.get_opt(&format!("{prefix}.pos_embed.weight"))
        {
            if pos_meta.shape.len() != 2 || pos_meta.shape[1] as usize != hidden_size {
                bail!(
                    "unexpected vision pos_embed.weight shape {:?}",
                    pos_meta.shape
                );
            }
            let num_pos = pos_meta.shape[0] as usize;
            let raw_f16: Vec<u16> = ops_mem::read_device_vec(
                DevicePtr::from_raw(pos_ptr),
                num_pos * hidden_size,
                stream,
            )?;
            Some(VisionPosEmbed::from_fp16_u16(
                &raw_f16,
                num_pos,
                hidden_size,
            )?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let bp = format!("{prefix}.blocks.{i}");
            let mlp = if is_swiglu {
                VisionMlpWeights::SwiGlu {
                    gate_proj: bind_linear(
                        arena,
                        &format!("{bp}.mlp.gate_proj"),
                        intermediate_size,
                        hidden_size,
                    )?,
                    up_proj: bind_linear(
                        arena,
                        &format!("{bp}.mlp.up_proj"),
                        intermediate_size,
                        hidden_size,
                    )?,
                    down_proj: bind_linear(
                        arena,
                        &format!("{bp}.mlp.down_proj"),
                        hidden_size,
                        intermediate_size,
                    )?,
                }
            } else {
                VisionMlpWeights::Gelu {
                    fc1: bind_linear(
                        arena,
                        &format!("{bp}.mlp.{}", mlp_fc1_suffix.0),
                        intermediate_size,
                        hidden_size,
                    )?,
                    fc2: bind_linear(
                        arena,
                        &format!("{bp}.mlp.{}", mlp_fc1_suffix.1),
                        hidden_size,
                        intermediate_size,
                    )?,
                }
            };
            blocks.push(VisionBlockWeights {
                norm1: bind_ln(arena, &format!("{bp}.norm1"))?,
                qkv: bind_linear(
                    arena,
                    &format!("{bp}.attn.qkv"),
                    hidden_size * 3,
                    hidden_size,
                )?,
                out_proj: bind_linear(arena, &format!("{bp}.attn.proj"), hidden_size, hidden_size)?,
                norm2: bind_ln(arena, &format!("{bp}.norm2"))?,
                mlp,
            });
        }

        let post_norm = if let Some((mn_meta, mn_ptr)) = arena
            .get_opt(&format!("{prefix}.merger.norm.weight"))
            .or_else(|| arena.get_opt(&format!("{prefix}.merger.ln_q.weight")))
        {
            let dim = mn_meta.shape.first().copied().unwrap_or(0) as usize;
            if dim != hidden_size {
                bail!(
                    "vision merger norm weight len {dim} != hidden_size {hidden_size} (pre-merge norm expected)"
                );
            }
            let beta = arena
                .get_opt(&format!("{prefix}.merger.norm.bias"))
                .or_else(|| arena.get_opt(&format!("{prefix}.merger.ln_q.bias")))
                .map(|(_, p)| DevicePtr::from_raw(p));
            Some(VisionLayerNormWeights {
                gamma: DevicePtr::from_raw(mn_ptr),
                beta,
            })
        } else {
            None
        };

        let factor = patch_size * merge_size;
        let (image_mean, image_std) = if is_swiglu {
            (
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.261_302_6, 0.275_777_1],
            )
        } else {
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        };
        let config = VisionTowerConfig {
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            merge_size,
            projector_hidden_size,
            text_hidden_size,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean,
            image_std,
            min_pixels: 64 * factor * factor,
            max_pixels: 1280 * factor * factor,
        };

        let weights = VisionTowerWeights {
            patch_embed: VisionLinear {
                weight: DevicePtr::from_raw(pe_ptr),
                bias: pe_bias,
                out_features: hidden_size as i32,
                in_features: patch_dim as i32,
            },
            pos_embed,
            blocks,
            post_norm,
            projector_fc1: VisionLinear {
                weight: DevicePtr::from_raw(proj1_ptr),
                bias: arena
                    .get_opt(&format!("{proj1_prefix}.bias"))
                    .map(|(_, p)| DevicePtr::from_raw(p)),
                out_features: projector_hidden_size as i32,
                in_features: merged_dim as i32,
            },
            projector_fc2: VisionLinear {
                weight: DevicePtr::from_raw(proj2_ptr),
                bias: arena
                    .get_opt(&format!("{proj2_prefix}.bias"))
                    .map(|(_, p)| DevicePtr::from_raw(p)),
                out_features: text_hidden_size as i32,
                in_features: projector_hidden_size as i32,
            },
        };

        let tower = VisionTower::new(config, weights)?;
        info!(
            prefix,
            layers = num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            merge_size,
            out_hidden = text_hidden_size,
            has_pos_embed = tower.has_pos_embed(),
            "initialized pure-SM70 VisionTower from .1cw arena"
        );
        Ok(Some(tower))
    }
}

/// Vision preprocessing + special-token metadata resolved from HF `config.json` &
/// `preprocessor_config.json` (falling back cleanly to Qwen3.5 / Qwen4 defaults).
#[derive(Debug, Clone, Copy)]
pub struct VisionModelMetadata {
    pub arch: VisionArch,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub max_image_tokens: usize,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    pub image_token_id: i32,
    /// Whether serving this model can process image/video content at all: either `config.json`
    /// declares a `vision_config` section (Qwen-style VL configs) or the checkpoint carries a
    /// vision patch projection tensor (`visual.*` / `model.visual.*` / `vision.*`). Surfaced so
    /// the serving layer can reject multimodal requests with HTTP 400 up front instead of
    /// failing them inside the engine (which tears down PP stage workers).
    pub has_vision_weights: bool,
}

impl Default for VisionModelMetadata {
    fn default() -> Self {
        Self {
            arch: VisionArch::QwenVl,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: DEFAULT_MIN_PIXELS,
            max_pixels: DEFAULT_MAX_PIXELS,
            max_image_tokens: 0,
            vision_start_token_id: DEFAULT_VISION_START_TOKEN_ID,
            vision_end_token_id: DEFAULT_VISION_END_TOKEN_ID,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            has_vision_weights: false,
        }
    }
}

impl VisionModelMetadata {
    pub fn from_model_dirs(model_dir: &Path, pack_dir: &Path) -> Self {
        let mut meta = Self::default();
        if let Some(root) = read_json_either(model_dir, pack_dir, "config.json") {
            meta.arch = VisionArch::from_config_json(&root);
            let vc = root.get("vision_config");
            // Vision capability needs tensor evidence from the source the tower is actually
            // loaded from. Qwen/Gemma towers load from the packed arena, so the pack dir is
            // authoritative (a text-only `.1cw` pack must disable vision even when the
            // unpacked model dir still carries the tower); the DeepSeek-V4.1 tower is read
            // directly from the model dir — its `vision.*` tensors never enter the `.1cw`
            // pack — so that source wins instead. A `vision_config` section alone is trusted
            // only while neither directory proves anything (`.1cw`-only deployment with the
            // source safetensors already deleted).
            let (primary, secondary) = if meta.arch == VisionArch::DeepSeekVl {
                (model_dir, pack_dir)
            } else {
                (pack_dir, model_dir)
            };
            let active =
                checkpoint_vision_state(primary).or_else(|| checkpoint_vision_state(secondary));
            meta.has_vision_weights = active.unwrap_or(vc.is_some());
            if let Some(p) = vc.and_then(|v| v.get("patch_size")).and_then(Value::as_u64)
                && p > 0
            {
                meta.patch_size = p as usize;
            }
            if let Some(t) = vc
                .and_then(|v| v.get("temporal_patch_size"))
                .and_then(Value::as_u64)
                && t > 0
            {
                meta.temporal_patch_size = t as usize;
            }
            if let Some(m) = vc
                .and_then(|v| {
                    v.get("spatial_merge_size")
                        .or_else(|| v.get("downsample_ratio"))
                })
                .and_then(Value::as_u64)
                && m > 0
            {
                meta.merge_size = m as usize;
            }
            if let Some(mt) = vc
                .and_then(|v| v.get("max_image_tokens"))
                .and_then(Value::as_u64)
                && mt > 0
            {
                meta.max_image_tokens = mt as usize;
            }
            let tok_id = |key: &str| -> Option<i32> {
                root.get(key)
                    .or_else(|| root.get("text_config").and_then(|t| t.get(key)))
                    .and_then(Value::as_i64)
                    .map(|v| v as i32)
            };
            if meta.arch == VisionArch::DeepSeekVl {
                meta.temporal_patch_size = 1;
                meta.vision_start_token_id = tok_id("vision_start_token_id").unwrap_or(-1);
                meta.vision_end_token_id = tok_id("vision_end_token_id").unwrap_or(-1);
                meta.image_token_id = tok_id("image_token_id")
                    .unwrap_or(crate::deepseek_vit::DSV41_DEFAULT_IMAGE_TOKEN_ID);
                if let Some(mp) = vc.and_then(|v| v.get("min_pixels")).and_then(Value::as_u64)
                    && mp > 0
                {
                    meta.min_pixels = mp as usize;
                } else {
                    meta.min_pixels = crate::deepseek_vit::DSV41_DEFAULT_MIN_PIXELS;
                }
                if meta.max_image_tokens == 0 {
                    meta.max_image_tokens = crate::deepseek_vit::DSV41_DEFAULT_MAX_IMAGE_TOKENS;
                }
                let cell = meta.patch_size * meta.merge_size;
                meta.max_pixels = meta.max_image_tokens.saturating_mul(cell * cell);
                return meta;
            }
            if let Some(id) = tok_id("vision_start_token_id") {
                meta.vision_start_token_id = id;
            }
            if let Some(id) = tok_id("vision_end_token_id") {
                meta.vision_end_token_id = id;
            }
            if let Some(id) = tok_id("image_token_id") {
                meta.image_token_id = id;
            }
        }

        let factor = meta.patch_size * meta.merge_size;
        let sm70_cap = 1280 * factor * factor;
        meta.min_pixels = 64 * factor * factor;
        meta.max_pixels = sm70_cap;

        if let Some(pp) = read_json_either(model_dir, pack_dir, "preprocessor_config.json") {
            let min_p = pp
                .get("min_pixels")
                .or_else(|| pp.get("size").and_then(|s| s.get("shortest_edge")))
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let max_p = pp
                .get("max_pixels")
                .or_else(|| pp.get("size").and_then(|s| s.get("longest_edge")))
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            if let Some(v) = min_p
                && v >= factor * factor
            {
                meta.min_pixels = v.min(sm70_cap);
            }
            if let Some(v) = max_p
                && v >= meta.min_pixels
            {
                meta.max_pixels = v.min(sm70_cap);
            }
        }
        meta
    }
}

fn read_json_either(primary: &Path, fallback: &Path, file: &str) -> Option<Value> {
    for dir in [primary, fallback] {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let p = dir.join(file);
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
        {
            return Some(val);
        }
    }
    None
}

/// Vision-tensor evidence from one directory's HuggingFace Safetensors checkpoint:
/// `Some(true)` when a patch projection tensor exists under any known tower prefix (Qwen-style
/// `visual.*` / `model.visual.*`, DeepSeek-V4.1-Flash-style `vision.*`); `Some(false)` when the
/// checkpoint is readable but carries no vision tensors; `None` when the directory holds no
/// readable safetensors checkpoint (GGUF, `.1cw`-only packs, missing) and proves nothing.
/// Known locations of the vision patch projection across tower families (Qwen-style
/// `visual.*` / `model.visual.*`, DeepSeek-V4.1-Flash-style `vision.*`).
const VISION_PATCH_PROJECTION_KEYS: [&str; 7] = [
    "visual.patch_embed.proj.weight",
    "model.visual.patch_embed.proj.weight",
    "vision.patch_embed.proj.weight",
    // Gemma 4 Unified path: `Gemma4UnifiedEmbedder::from_arena` consumes these two.
    "vision_embedder.patch_dense.weight",
    "model.vision_embedder.patch_dense.weight",
    "embed_vision.embedding_projection.weight",
    "model.embed_vision.embedding_projection.weight",
];

/// Vision-tensor evidence from one directory: `Some(true)` when a vision patch projection
/// exists, `Some(false)` when a readable weight source carries no vision tensors, `None` when
/// the directory holds no readable weight source (proves nothing).
///
/// Both containers are probed: HuggingFace Safetensors checkpoints (`SafetensorsSource`) and
/// `.1cw` packs (`rank0.1cw` manifest, header-only read), so packing away the source
/// safetensors does not disable vision for a Qwen VL deployment. When a directory holds both,
/// the `.1cw` rank pack wins: that is the container `WeightArena::load_rank` actually loads,
/// so a stale source checkpoint sitting beside an active text-only pack must not re-enable
/// vision.
fn checkpoint_vision_state(dir: &Path) -> Option<bool> {
    if dir.as_os_str().is_empty() || !dir.is_dir() {
        return None;
    }
    let rank_pack = dir.join("rank0.1cw");
    if rank_pack.is_file() {
        // A present-but-unreadable pack proves nothing; the loader would fail on it anyway.
        let (_, manifest) =
            onecat_weights::WeightArena::read_header_and_manifest(&rank_pack).ok()?;
        return Some(
            manifest
                .tensors
                .iter()
                .any(|t| VISION_PATCH_PROJECTION_KEYS.contains(&t.name.as_str())),
        );
    }
    if let Ok(sf) = onecat_weights::SafetensorsSource::open(dir) {
        return Some(
            VISION_PATCH_PROJECTION_KEYS
                .iter()
                .any(|k| sf.meta(k).is_some()),
        );
    }
    None
}

fn bind_ln(arena: &WeightArena, prefix: &str) -> Result<VisionLayerNormWeights> {
    let (_, gamma) = arena.get(&format!("{prefix}.weight"))?;
    let beta = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLayerNormWeights {
        gamma: DevicePtr::from_raw(gamma),
        beta,
    })
}

fn bind_linear(
    arena: &WeightArena,
    prefix: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<VisionLinear> {
    let (meta, ptr) = arena.get(&format!("{prefix}.weight"))?;
    if meta.shape.len() != 2
        || meta.shape[0] as usize != expected_out
        || meta.shape[1] as usize != expected_in
    {
        bail!(
            "vision linear '{prefix}.weight' shape {:?} != [{expected_out}, {expected_in}]",
            meta.shape
        );
    }
    let bias = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLinear {
        weight: DevicePtr::from_raw(ptr),
        bias,
        out_features: expected_out as i32,
        in_features: expected_in as i32,
    })
}

fn infer_patch_embed_dims(shape: &[i64]) -> Result<(usize, usize, usize, usize)> {
    match shape {
        [out_c, in_c, t, ph, pw] if *in_c == 3 && ph == pw && *ph > 0 && *t > 0 => {
            let (h, p, tp) = (*out_c as usize, *ph as usize, *t as usize);
            Ok((h, p, tp, 3 * tp * p * p))
        }
        [out_c, in_c, ph, pw] if *in_c == 3 && ph == pw && *ph > 0 => {
            let (h, p) = (*out_c as usize, *ph as usize);
            Ok((h, p, 1, 3 * p * p))
        }
        [out_c, patch_dim] if *out_c > 0 && *patch_dim > 0 => {
            let h = *out_c as usize;
            let pd = *patch_dim as usize;
            if pd.is_multiple_of(6)
                && let Some(p) = isqrt_exact(pd / 6)
            {
                return Ok((h, p, 2, pd));
            }
            if pd.is_multiple_of(3)
                && let Some(p) = isqrt_exact(pd / 3)
            {
                return Ok((h, p, 1, pd));
            }
            bail!("cannot infer (patch_size, temporal_patch_size) from patch_dim={pd}")
        }
        other => bail!("unsupported vision patch_embed.proj.weight shape {other:?}"),
    }
}

fn infer_vision_heads(hidden_size: usize) -> Result<(usize, usize)> {
    for &hd in &[72usize, 80, 64, 128] {
        if hidden_size.is_multiple_of(hd) {
            return Ok((hidden_size / hd, hd));
        }
    }
    bail!("cannot infer vision num_heads/head_dim for hidden_size={hidden_size}")
}

fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    if s.checked_mul(s) == Some(n) {
        Some(s)
    } else {
        None
    }
}

#[cfg(test)]
#[path = "load_tests.rs"]
mod tests;
