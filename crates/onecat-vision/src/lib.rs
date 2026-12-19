// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Safe Vision Preprocessing & SM70 ViT Tower Crate.
//
// Strictly memory-safe: delegates every GPU operation to `onecat-ops::vision::*`
// and `onecat-ops::linear::gemm_fp16`.

#![forbid(unsafe_code)]

pub mod arch;
pub mod audio;
pub mod deepseek_vit;
pub mod gemma4_vit;
pub mod inkling2_vit;
pub mod load;
pub mod mrope;
mod pixtral_preprocess;
pub mod pixtral_vit;
pub mod preprocess;
mod preprocess_decode;
mod preprocess_video;
pub mod tower;
mod tower_types;

pub use arch::{VisionAdapterConfig, VisionArch};
pub use audio::{
    AudioFeatures, AudioMelConfig, DEFAULT_AUDIO_SAMPLE_RATE, DecodedAudio, MAX_AUDIO_BYTES,
    MAX_AUDIO_SAMPLES, MAX_AUDIO_SECS, MelScale, decode_wav_mono_f32, decode_wav_mono_f32_to_rate,
    extract_log_mel_spectrogram,
};
pub use inkling2_vit::{
    INKLING2_CONTENT_IMAGE_TOKEN_ID, INKLING2_CONTENT_TEXT_TOKEN_ID, INKLING2_IMAGE_TOKEN_ID,
    INKLING2_MAX_IMAGE_TOKENS, INKLING2_MERGE_SIZE, INKLING2_PATCH_SIZE, INKLING2_TILE_SIZE,
    Inkling2VisionTower, detect_inkling2_vision_prefix, prepare_inkling2_image,
};
pub use load::{
    DEFAULT_IMAGE_TOKEN_ID, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, VisionModelMetadata, VisionPosEmbed, has_vision_weights,
    interpolate_pos_embed_fp16,
};
pub use mrope::{build_mrope_3d_positions, default_mrope_section, resolve_mrope_config};
pub use pixtral_vit::{
    PIXTRAL_CLIP_MEAN, PIXTRAL_CLIP_STD, PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, PIXTRAL_DEFAULT_MERGE_SIZE, PIXTRAL_DEFAULT_NORM_EPS,
    PIXTRAL_DEFAULT_PATCH_SIZE, PIXTRAL_DEFAULT_ROPE_THETA, PixtralGrid, PixtralVisionConfig,
    PixtralVisionTower, PixtralWorkspace, build_pixtral_rope_2d, plan_pixtral_grid,
    resize_rgb_bicubic,
};
pub use preprocess::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, MediaStepItem, PreparedVisionBatch, PreprocessConfig,
    ResizedGrid, RgbImage, Rope2DTables, build_rope_2d_tables, decode_base64_data_url,
    decode_image_bytes, decode_image_data_url, decode_ppm, decode_raw_rgb, fnv1a_64_bytes,
    fnv1a_64_image, pack_rgb_patches, pack_rgb_video_slice, prepare_media_step_batch,
    prepare_step_vision_batch, prepare_video_batch, prepare_vision_batch, resize_rgb_bilinear,
    smart_resize_grid,
};
pub use tower::{
    VisionBlockWeights, VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionTower,
    VisionTowerConfig, VisionTowerWeights, VisionWorkspace,
};
