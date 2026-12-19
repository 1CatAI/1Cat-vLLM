// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Vision Architecture Registry (`VisionArch`) & Adapter Metadata.

use anyhow::{Result, bail};
use serde_json::Value;

/// Supported multimodal Vision Transformer adapter families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VisionArch {
    #[default]
    QwenVl,
    DeepSeekVl,
    SiglipLlava,
    Inkling2,
    MistralPixtral,
}

impl VisionArch {
    /// Detects the vision adapter architecture from HuggingFace `model_type` or `architectures`.
    pub fn from_model_hint(hint: &str) -> Self {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("mistral5")
            || lower.contains("nemochonk")
            || lower.contains("mistral_pixtral")
        {
            Self::MistralPixtral
        } else if lower.contains("inkling") {
            Self::Inkling2
        } else if lower.contains("deepseek") {
            Self::DeepSeekVl
        } else if lower.contains("siglip")
            || lower.contains("llava")
            || lower.contains("clip")
            || lower.contains("pixtral")
            || lower.contains("llama")
        {
            Self::SiglipLlava
        } else {
            Self::QwenVl
        }
    }

    /// Detects the vision adapter architecture from a parsed HuggingFace `config.json` root object.
    pub fn from_config_json(root: &Value) -> Self {
        if root.get("vision_encoder").is_some_and(Value::is_object)
            && root
                .get("model_type")
                .and_then(Value::as_str)
                .is_some_and(|m| m.eq_ignore_ascii_case("mistral5"))
        {
            return Self::MistralPixtral;
        }
        if let Some(vt) = root
            .get("vision_config")
            .and_then(|v| v.get("model_type"))
            .and_then(Value::as_str)
        {
            let arch = Self::from_model_hint(vt);
            if arch != Self::QwenVl || vt.to_ascii_lowercase().contains("qwen") {
                return arch;
            }
        }
        if let Some(arch_str) = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
        {
            return Self::from_model_hint(arch_str);
        }
        if let Some(mt) = root.get("model_type").and_then(Value::as_str) {
            return Self::from_model_hint(mt);
        }
        Self::QwenVl
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::QwenVl => "qwen_vl",
            Self::DeepSeekVl => "deepseek_vl",
            Self::SiglipLlava => "siglip_llava",
            Self::Inkling2 => "inkling2_vision",
            Self::MistralPixtral => "mistral_pixtral",
        }
    }
}

/// Architecture-parameterized preprocessing and rotary adapter contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionAdapterConfig {
    pub arch: VisionArch,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_mrope_3d: bool,
    pub interleaved_mrope: bool,
    pub mrope_section: [i32; 3],
    pub merge_grouped_patches: bool,
}

impl VisionAdapterConfig {
    /// Returns canonical defaults for `arch`.
    pub fn for_arch(arch: VisionArch) -> Self {
        match arch {
            VisionArch::QwenVl => Self {
                arch,
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                min_pixels: 64 * 32 * 32,
                max_pixels: 1280 * 32 * 32,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                use_mrope_3d: true,
                interleaved_mrope: true,
                mrope_section: [11, 11, 10],
                merge_grouped_patches: true,
            },
            VisionArch::DeepSeekVl => Self {
                arch,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                min_pixels: 64 * 28 * 28,
                max_pixels: 1280 * 28 * 28,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                use_mrope_3d: false,
                interleaved_mrope: false,
                mrope_section: [0, 0, 0],
                merge_grouped_patches: false,
            },
            VisionArch::SiglipLlava => Self {
                arch,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                min_pixels: 64 * 28 * 28,
                max_pixels: 1024 * 28 * 28,
                image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
                image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
                use_mrope_3d: false,
                interleaved_mrope: false,
                mrope_section: [0, 0, 0],
                merge_grouped_patches: false,
            },
            VisionArch::Inkling2 => Self {
                arch,
                patch_size: 20,
                temporal_patch_size: 1,
                merge_size: 2,
                min_pixels: 40 * 40,
                max_pixels: 1280 * 40 * 40,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                use_mrope_3d: false,
                interleaved_mrope: false,
                mrope_section: [0, 0, 0],
                merge_grouped_patches: true,
            },
            VisionArch::MistralPixtral => Self {
                arch,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                min_pixels: 28 * 28,
                max_pixels: 1540 * 1540,
                image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
                image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
                use_mrope_3d: false,
                interleaved_mrope: false,
                mrope_section: [0, 0, 0],
                merge_grouped_patches: false,
            },
        }
    }

    /// Resolves adapter config from a HuggingFace `config.json` root object and text `rotary_dim`,
    /// distinguishing Qwen2.5-VL (contiguous `[16, 24, 24]`) from Qwen3-VL (`[24, 20, 20]`) and
    /// Qwen3.5/Qwen4 (`[11, 11, 10]` interleaved).
    pub fn from_config_json(root: &Value, rotary_dim: usize) -> Self {
        let arch = VisionArch::from_config_json(root);
        let mut cfg = Self::for_arch(arch);
        if !cfg.use_mrope_3d {
            return cfg;
        }
        let text = root.get("text_config").unwrap_or(root);
        let rope_params = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"))
            .or_else(|| root.get("rope_scaling"));
        let explicit_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .and_then(Value::as_array)
            .and_then(|arr| {
                if arr.len() == 3 {
                    Some([
                        arr[0].as_i64()? as i32,
                        arr[1].as_i64()? as i32,
                        arr[2].as_i64()? as i32,
                    ])
                } else {
                    None
                }
            });
        let explicit_interleaved = rope_params
            .and_then(|rp| {
                rp.get("mrope_interleaved")
                    .or_else(|| rp.get("interleaved_mrope"))
            })
            .and_then(Value::as_bool);
        let arch_str = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        let mt_str = text
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let hint = format!("{arch_str} {mt_str}");
        let (sec, interleaved) = crate::mrope::resolve_mrope_config(
            &hint,
            rotary_dim,
            explicit_section,
            explicit_interleaved,
        );
        cfg.mrope_section = sec;
        cfg.interleaved_mrope = interleaved;
        cfg
    }

    /// Applies optional per-request `min_pixels` / `max_pixels` overrides cleanly.
    pub fn with_pixel_bounds(
        mut self,
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let factor = self.patch_size.saturating_mul(self.merge_size).max(1);
        let floor_px = factor * factor;
        if let Some(lo) = min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            self.min_pixels = lo;
        }
        if let Some(hi) = max_pixels {
            if hi < self.min_pixels {
                bail!(
                    "max_pixels ({hi}) must be >= min_pixels ({})",
                    self.min_pixels
                );
            }
            self.max_pixels = hi;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_vision_arch_detection_and_adapter_bounds() {
        assert_eq!(
            VisionArch::from_config_json(
                &json!({"architectures": ["Qwen3_5ForConditionalGeneration"]})
            ),
            VisionArch::QwenVl
        );
        assert_eq!(
            VisionArch::from_config_json(&json!({"architectures": ["DeepseekV4ForCausalLM"]})),
            VisionArch::DeepSeekVl
        );
        assert_eq!(
            VisionArch::from_config_json(
                &json!({"vision_config": {"model_type": "siglip_vision_model"}})
            ),
            VisionArch::SiglipLlava
        );

        let qwen = VisionAdapterConfig::for_arch(VisionArch::QwenVl);
        assert!(qwen.use_mrope_3d && qwen.interleaved_mrope);
        assert_eq!(qwen.temporal_patch_size, 2);

        let overridden = qwen
            .with_pixel_bounds(Some(4 * 32 * 32), Some(512 * 32 * 32))
            .unwrap();
        assert_eq!(overridden.min_pixels, 4 * 32 * 32);
        assert_eq!(overridden.max_pixels, 512 * 32 * 32);
        assert!(qwen.with_pixel_bounds(Some(100), None).is_err());
        assert!(
            qwen.with_pixel_bounds(Some(10 * 32 * 32), Some(4 * 32 * 32))
                .is_err()
        );

        let qwen25 = VisionAdapterConfig::from_config_json(
            &json!({"architectures": ["Qwen2_5_VLForConditionalGeneration"], "model_type": "qwen2_5_vl"}),
            128,
        );
        assert!(qwen25.use_mrope_3d);
        assert!(!qwen25.interleaved_mrope);
        assert_eq!(qwen25.mrope_section, [16, 24, 24]);

        let qwen3vl = VisionAdapterConfig::from_config_json(
            &json!({"architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl"}),
            128,
        );
        assert!(qwen3vl.use_mrope_3d && qwen3vl.interleaved_mrope);
        assert_eq!(qwen3vl.mrope_section, [24, 20, 20]);
    }
}
