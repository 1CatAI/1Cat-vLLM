// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Declarative model-family execution capabilities and prompt helpers.

use std::borrow::Cow;

use anyhow::{Result, bail};

use crate::config::KvCodecKind;
use crate::model_config::{ModelConfig, ModelFamily};

const DEEPSEEK_EXTRA_EOS: &[i32] = &[1, 128805];
const MISTRAL5_EXTRA_EOS: &[i32] = &[2];
const MUSE_GLIMMER_EXTRA_EOS: &[i32] = &[200_001, 200_008];

/// Declarative execution capabilities and policy invariants for a [`ModelFamily`].
///
/// Upper runtime layers (`onecat-engine`) query these capabilities instead of branching
/// directly on concrete `ModelFamily::*` variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Whether adaptive dynamic-K speculative decoding (`--spec-dynamic`) is supported.
    pub supports_dynamic_k: bool,
    /// Whether GPU-resident step `N+1` decode CUDA Graph lookahead chaining is supported.
    pub supports_decode_lookahead: bool,
    /// Whether `StepInput.positions` must remain physical KV indices while M-RoPE offsets
    /// travel separately in `StepInput.rope_pos_deltas`.
    pub uses_physical_kv_positions: bool,
    /// Whether decode CUDA Graph replay remains valid when `StepInput.rope_pos_deltas` is non-empty.
    pub supports_decode_graph_with_rope_deltas: bool,
    /// Whether multi-node Pipeline Parallel (`pp_size > 1`) stage workers support this family.
    pub supports_pipeline_parallel: bool,
    /// Whether this family maintains non-GDN recurrent prefix state (e.g. SConv) when
    /// `num_gdn_prefix_slots > 0`.
    pub has_non_gdn_recurrent_prefix_state: bool,
    /// Additional EOS token IDs required beyond `config.json` / `generation_config.json`.
    pub extra_eos_token_ids: &'static [i32],
    /// Whether raw/ChatML prompt text passed to `OnecatEngine::encode` must be translated
    /// into DeepSeek-V4.1's official BOS/role prompt format.
    pub uses_deepseek_prompt_format: bool,
    /// Optional literal BOS token string that must prefix raw completion/bench prompts
    /// when not already present (e.g. `"<bos>"` for Gemma 4).
    pub bos_prefix: Option<&'static str>,
    /// KV codec this family always stores because its rank runner has a fixed KV layout, so
    /// `--kv-codec` cannot select another one (`None` when the requested codec is honored).
    pub fixed_kv_codec: Option<KvCodecKind>,
    /// Whether the family's rank runner implements the L2 pinned-host HiCache KV block (and
    /// recurrent-state) DMA paths that `--hicache-gb` budgets.
    pub supports_l2_hicache: bool,
}

impl ModelFamily {
    /// Returns the static declarative execution capabilities for this model family.
    #[inline]
    pub const fn capabilities(self) -> ModelCapabilities {
        match self {
            Self::Qwen35Dense => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
            Self::Gemma4 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<bos>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
            Self::Qwen4Moe => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: true,
                supports_decode_graph_with_rope_deltas: false,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
            Self::DeepseekV41 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: true,
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: DEEPSEEK_EXTRA_EOS,
                uses_deepseek_prompt_format: true,
                bos_prefix: None,
                // MLA compressed KV is always stored INT8 (`flash_v100_mla_dcp_int8_sm70`).
                fixed_kv_codec: Some(KvCodecKind::Int8PerTokenHead),
                supports_l2_hicache: false,
            },
            Self::Inkling2 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
            Self::Mistral5 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: MISTRAL5_EXTRA_EOS,
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<s>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
            Self::MuseGlimmer => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: MUSE_GLIMMER_EXTRA_EOS,
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<|begin_of_text|>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
            },
        }
    }

    #[inline]
    pub const fn supports_dynamic_k(self) -> bool {
        self.capabilities().supports_dynamic_k
    }

    #[inline]
    pub const fn supports_decode_lookahead(self) -> bool {
        self.capabilities().supports_decode_lookahead
    }

    #[inline]
    pub const fn uses_physical_kv_positions(self) -> bool {
        self.capabilities().uses_physical_kv_positions
    }

    #[inline]
    pub const fn supports_decode_graph_with_rope_deltas(self) -> bool {
        self.capabilities().supports_decode_graph_with_rope_deltas
    }

    #[inline]
    pub const fn supports_pipeline_parallel(self) -> bool {
        self.capabilities().supports_pipeline_parallel
    }

    #[inline]
    pub const fn has_non_gdn_recurrent_prefix_state(self) -> bool {
        self.capabilities().has_non_gdn_recurrent_prefix_state
    }

    #[inline]
    pub const fn extra_eos_token_ids(self) -> &'static [i32] {
        self.capabilities().extra_eos_token_ids
    }

    /// KV codec this family always stores, when `--kv-codec` cannot change its KV layout.
    #[inline]
    pub const fn fixed_kv_codec(self) -> Option<KvCodecKind> {
        self.capabilities().fixed_kv_codec
    }

    /// Whether a requested `--hicache-gb` budget can take effect for this family.
    #[inline]
    pub const fn supports_l2_hicache(self) -> bool {
        self.capabilities().supports_l2_hicache
    }

    /// Resolves the KV codec this family will actually store for a requested `--kv-codec`.
    ///
    /// A family with a fixed KV layout rejects every codec it cannot store instead of silently
    /// ignoring the flag. The CLI default `fp16` cannot be told apart from an explicit
    /// `--kv-codec fp16`, so it is accepted as "no preference" and reported as the fixed layout.
    /// Every other family keeps the request as-is; its codec support is checked by the planner.
    pub fn resolve_kv_codec(self, requested: KvCodecKind) -> Result<KvCodecKind> {
        match self.fixed_kv_codec() {
            Some(fixed) if requested != KvCodecKind::Fp16 && requested != fixed => bail!(
                "{} stores a fixed {} KV cache, so it does not support --kv-codec {} \
                 (omit --kv-codec or pass --kv-codec {})",
                self.as_str(),
                fixed.as_str(),
                requested.as_str(),
                fixed.as_str()
            ),
            Some(fixed) => Ok(fixed),
            None => Ok(requested),
        }
    }

    /// Resolves the L2 pinned-host HiCache budget (`--hicache-gb`) this family can actually use.
    ///
    /// Returns the effective budget plus the diagnostic to surface when a positive request is
    /// dropped because the family's rank runner has no host KV/GDN offload path.
    pub fn resolve_hicache_cpu_gb(self, requested_gb: f32) -> (f32, Option<String>) {
        if self.supports_l2_hicache() || requested_gb <= 0.0 {
            return (requested_gb, None);
        }
        (
            0.0,
            Some(format!(
                "L2 HiCache is not supported by {}, so --hicache-gb {requested_gb} is ignored \
                 (this family has no host KV offload path)",
                self.as_str()
            )),
        )
    }

    /// Applies family-specific prompt formatting prior to tokenization when required.
    pub fn format_prompt(self, text: &str) -> Cow<'_, str> {
        let caps = self.capabilities();
        if caps.uses_deepseek_prompt_format {
            Cow::Owned(format_deepseek_v41_prompt(text))
        } else if let Some(bos) = caps.bos_prefix {
            if text.starts_with(bos) {
                Cow::Borrowed(text)
            } else {
                Cow::Owned(format!("{bos}{text}"))
            }
        } else {
            Cow::Borrowed(text)
        }
    }
}

impl ModelConfig {
    /// Returns `true` when this model maintains recurrent prefix-cache snapshot state
    /// (GDN linear-attention layers or family-declared non-GDN recurrent state such as SConv).
    #[inline]
    pub fn has_recurrent_prefix_state(&self, num_gdn_prefix_slots: usize) -> bool {
        self.num_gdn_layers() > 0
            || (self.family.has_non_gdn_recurrent_prefix_state() && num_gdn_prefix_slots > 0)
    }
}

/// Translates `onecat-serve`'s Qwen ChatML wrapper (or raw prompt) into DeepSeek-V4.1's exact
/// official chat template (`thinking=False` so concise direct answers fit within 128 tokens).
fn format_deepseek_v41_prompt(text: &str) -> String {
    const BOS: &str = "<｜begin▁of▁sentence｜>";
    const EOS: &str = "<｜end▁of▁sentence｜>";
    const SYS: &str = "<｜System｜>";
    const USR: &str = "<｜User｜>";
    const AST: &str = "<｜Assistant｜>";
    const IM_START: &str = "<|im_start|>";
    const IM_END: &str = "<|im_end|>";

    if !text.starts_with(IM_START) {
        if text.starts_with(BOS) {
            return text.to_string();
        }
        return format!("{BOS}{text}");
    }

    let mut out = String::with_capacity(text.len() + 64);
    out.push_str(BOS);
    let mut rest = text;
    let mut ended_with_gen_prompt = false;
    while let Some(after_start) = rest.strip_prefix(IM_START) {
        if let Some(nl) = after_start.find('\n') {
            let role = after_start[..nl].trim();
            let after_role = &after_start[nl + 1..];
            if let Some(end_idx) = after_role.find(IM_END) {
                let content = &after_role[..end_idx];
                match role {
                    "system" => {
                        out.push_str(SYS);
                        out.push_str(content);
                    }
                    "user" => {
                        out.push_str(USR);
                        out.push_str(content);
                    }
                    "assistant" => {
                        out.push_str(AST);
                        out.push_str("</think>");
                        out.push_str(content);
                        out.push_str(EOS);
                    }
                    _ => {
                        out.push_str(USR);
                        out.push_str(content);
                    }
                }
                rest = &after_role[end_idx + IM_END.len()..];
                if let Some(stripped) = rest.strip_prefix('\n') {
                    rest = stripped;
                }
            } else {
                if role == "assistant" {
                    out.push_str(AST);
                    out.push_str("</think>");
                    ended_with_gen_prompt = true;
                }
                break;
            }
        } else {
            break;
        }
    }
    if !ended_with_gen_prompt {
        out.push_str(AST);
        out.push_str("</think>");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_family_capabilities_matrix() {
        let q35 = ModelFamily::Qwen35Dense.capabilities();
        assert!(q35.supports_dynamic_k);
        assert!(q35.supports_decode_lookahead);
        assert!(!q35.uses_physical_kv_positions);
        assert!(q35.supports_decode_graph_with_rope_deltas);
        assert!(!q35.supports_pipeline_parallel);
        assert!(!q35.has_non_gdn_recurrent_prefix_state);
        assert!(q35.extra_eos_token_ids.is_empty());
        assert!(!q35.uses_deepseek_prompt_format);

        let q4 = ModelFamily::Qwen4Moe.capabilities();
        assert!(q4.supports_dynamic_k);
        assert!(!q4.supports_decode_lookahead);
        assert!(q4.uses_physical_kv_positions);
        assert!(!q4.supports_decode_graph_with_rope_deltas);
        assert!(!q4.supports_pipeline_parallel);

        let dsv = ModelFamily::DeepseekV41.capabilities();
        assert!(dsv.supports_dynamic_k);
        assert!(!dsv.supports_decode_lookahead);
        assert!(dsv.supports_pipeline_parallel);
        assert_eq!(dsv.extra_eos_token_ids, &[1, 128805]);
        assert!(dsv.uses_deepseek_prompt_format);
        assert_eq!(dsv.fixed_kv_codec, Some(KvCodecKind::Int8PerTokenHead));
        assert!(!dsv.supports_l2_hicache);

        let ink = ModelFamily::Inkling2.capabilities();
        assert!(ink.supports_decode_lookahead);
        assert!(ink.has_non_gdn_recurrent_prefix_state);

        let g4 = ModelFamily::Gemma4.capabilities();
        assert!(g4.supports_decode_lookahead);
        assert!(!g4.uses_physical_kv_positions);
        assert!(g4.supports_decode_graph_with_rope_deltas);

        let m5 = ModelFamily::Mistral5.capabilities();
        assert!(m5.supports_dynamic_k);
        assert!(m5.supports_decode_lookahead);
        assert!(!m5.uses_physical_kv_positions);
        assert!(m5.supports_decode_graph_with_rope_deltas);
        assert!(!m5.supports_pipeline_parallel);
        assert_eq!(m5.extra_eos_token_ids, &[2]);
        assert_eq!(m5.bos_prefix, Some("<s>"));
        assert!(m5.supports_l2_hicache);

        // Only the fixed-layout MLA family cannot select its KV codec or offload KV to host L2.
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Gemma4,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Mistral5,
        ] {
            assert_eq!(family.fixed_kv_codec(), None);
            assert!(family.supports_l2_hicache());
        }
    }

    #[test]
    fn fixed_kv_codec_family_rejects_unstorable_codecs_and_reports_the_fixed_one() {
        let dsv = ModelFamily::DeepseekV41;
        // The CLI default is a no-op on a fixed-layout family and is reported as what it stores.
        assert_eq!(
            dsv.resolve_kv_codec(KvCodecKind::Fp16).unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            dsv.resolve_kv_codec(KvCodecKind::Int8PerTokenHead).unwrap(),
            KvCodecKind::Int8PerTokenHead
        );

        let fp8_err = dsv
            .resolve_kv_codec(KvCodecKind::Fp8E4m3)
            .unwrap_err()
            .to_string();
        assert!(
            fp8_err.contains("deepseek_v41 stores a fixed int8_per_token_head KV cache"),
            "got: {fp8_err}"
        );
        assert!(fp8_err.contains("--kv-codec fp8_e4m3"), "got: {fp8_err}");
        assert!(fp8_err.contains("omit --kv-codec"), "got: {fp8_err}");
        assert!(dsv.resolve_kv_codec(KvCodecKind::Nvfp4Planar).is_err());

        // Every other family passes the request through untouched; the planner validates
        // its own codec support (e.g. Qwen4Moe rejecting nvfp4).
        let selectable = [
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Gemma4,
            ModelFamily::Mistral5,
        ];
        let codecs = [
            KvCodecKind::Fp16,
            KvCodecKind::Int8PerTokenHead,
            KvCodecKind::Fp8E4m3,
            KvCodecKind::Nvfp4Planar,
        ];
        for family in selectable {
            for codec in codecs {
                assert_eq!(family.resolve_kv_codec(codec).unwrap(), codec);
            }
        }
    }

    #[test]
    fn hicache_budget_is_dropped_with_a_diagnostic_only_without_host_offload() {
        let (gb, note) = ModelFamily::DeepseekV41.resolve_hicache_cpu_gb(64.0);
        assert_eq!(gb, 0.0);
        let note = note.expect("a dropped --hicache-gb budget must be diagnosed");
        assert!(
            note.contains("L2 HiCache is not supported by deepseek_v41"),
            "got: {note}"
        );
        assert!(note.contains("--hicache-gb 64 is ignored"), "got: {note}");

        // A disabled request is not a dropped one.
        assert_eq!(
            ModelFamily::DeepseekV41.resolve_hicache_cpu_gb(0.0),
            (0.0, None)
        );

        // Families with a host offload path keep the requested budget untouched.
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Gemma4,
            ModelFamily::Mistral5,
        ] {
            assert_eq!(family.resolve_hicache_cpu_gb(2.5), (2.5, None));
        }
    }

    #[test]
    fn format_prompt_borrows_non_deepseek_and_translates_deepseek() {
        let raw = "Hello world";
        assert!(matches!(
            ModelFamily::Qwen35Dense.format_prompt(raw),
            Cow::Borrowed("Hello world")
        ));
        let ds_raw = ModelFamily::DeepseekV41.format_prompt(raw);
        assert_eq!(ds_raw.as_ref(), "<｜begin▁of▁sentence｜>Hello world");

        let chatml = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        let ds_chat = ModelFamily::DeepseekV41.format_prompt(chatml);
        assert_eq!(
            ds_chat.as_ref(),
            "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>"
        );

        let g4_raw = ModelFamily::Gemma4.format_prompt(raw);
        assert_eq!(g4_raw.as_ref(), "<bos>Hello world");
        assert!(matches!(
            ModelFamily::Gemma4.format_prompt("<bos>Hello world"),
            Cow::Borrowed("<bos>Hello world")
        ));

        let m5_raw = ModelFamily::Mistral5.format_prompt(raw);
        assert_eq!(m5_raw.as_ref(), "<s>Hello world");
        assert!(matches!(
            ModelFamily::Mistral5.format_prompt("<s>Hello world"),
            Cow::Borrowed("<s>Hello world")
        ));
    }
}
