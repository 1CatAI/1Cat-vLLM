// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Declarative model-family execution capabilities and prompt helpers.

use std::borrow::Cow;

use crate::model_config::{ModelConfig, ModelFamily};

const DEEPSEEK_EXTRA_EOS: &[i32] = &[1, 128805];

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
            },
            Self::DeepseekV41 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: true,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: DEEPSEEK_EXTRA_EOS,
                uses_deepseek_prompt_format: true,
                bos_prefix: None,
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

        let ink = ModelFamily::Inkling2.capabilities();
        assert!(ink.supports_decode_lookahead);
        assert!(ink.has_non_gdn_recurrent_prefix_state);

        let g4 = ModelFamily::Gemma4.capabilities();
        assert!(g4.supports_decode_lookahead);
        assert!(!g4.uses_physical_kv_positions);
        assert!(g4.supports_decode_graph_with_rope_deltas);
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
    }
}
