// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Architecture/family hint precedence unit tests.

use crate::chat_template::TemplateFamily;
use crate::parsers::{ParserFamily, ReasoningStyle, ToolParserKind};
use crate::resolve_arch_family_hint;

#[test]
fn known_architectures_ignore_conflicting_served_aliases() {
    let cases = [
        // Qwen3.8-27B / Qwen3.5 / Qwen2.5 under adversarial DeepSeek / Gemma / Inkling / Qwen4 aliases
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "deepseek-flash",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "deepseek-v4.1",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "rsi-qwen",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen2ForCausalLM",
            "qwen2",
            "gemma-4-compat",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        (
            "qwen35_dense",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            "qwen4-compat",
            TemplateFamily::QwenChatMl,
            ParserFamily::Qwen,
            ToolParserKind::HermesQwen,
        ),
        // Qwen4 MoE under DeepSeek / Qwen3 aliases
        (
            "qwen4_moe",
            "Qwen4MoeForConditionalGeneration",
            "qwen4_moe",
            "deepseek-flash",
            TemplateFamily::Qwen4,
            ParserFamily::Qwen4,
            ToolParserKind::HermesQwen,
        ),
        // Real DeepSeek-V4.1 under Qwen / neutral / Claude aliases
        (
            "deepseek_v41",
            "DeepseekV41ForCausalLM",
            "deepseek_v41",
            "rsi-qwen",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        (
            "deepseek_v41",
            "DSparkDeepseekV41ForCausalLM",
            "deepseek_v41_text",
            "claude-sonnet-4-5",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        // Real DeepSeek-V3 / V3.2 under Qwen / V4.1 aliases
        (
            "deepseek_v41",
            "DeepseekV3ForCausalLM",
            "deepseek_v3",
            "rsi-qwen",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        (
            "deepseek_v41",
            "DeepseekV3ForCausalLM",
            "deepseek_v32",
            "deepseek-v4.1",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        // Gemma4 / Inkling2 / Llama3 under DeepSeek alias
        (
            "gemma4",
            "Gemma4ForConditionalGeneration",
            "gemma4",
            "deepseek-flash",
            TemplateFamily::Gemma4,
            ParserFamily::Gemma4,
            ToolParserKind::Gemma4,
        ),
        (
            "inkling2",
            "Inkling2LoopForConditionalGeneration",
            "inkling2_loop",
            "deepseek-flash",
            TemplateFamily::Inkling2,
            ParserFamily::Inkling2,
            ToolParserKind::Inkling2,
        ),
        (
            "qwen35_dense",
            "LlamaForCausalLM",
            "llama",
            "deepseek-flash",
            TemplateFamily::Llama3,
            ParserFamily::Generic,
            ToolParserKind::HermesQwen,
        ),
        // Unknown architecture falls back cleanly to served_name
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "deepseek-v4.1",
            TemplateFamily::DeepSeekV41,
            ParserFamily::DeepSeekV41,
            ToolParserKind::DeepSeekV41,
        ),
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "deepseek-flash",
            TemplateFamily::DeepSeekV32,
            ParserFamily::DeepSeekV32,
            ToolParserKind::DeepSeekV32V4,
        ),
        (
            "qwen35_dense",
            "CustomForCausalLM",
            "custom",
            "claude-v4.1",
            TemplateFamily::QwenChatMl,
            ParserFamily::Generic,
            ToolParserKind::HermesQwen,
        ),
    ];

    for (fam, arch, mtype, alias, exp_tpl, exp_parser, exp_tool) in cases {
        let hint = resolve_arch_family_hint(fam, arch, mtype);
        let tpl = TemplateFamily::detect(hint, alias);
        let parser = ParserFamily::detect(hint, alias);
        assert_eq!(
            tpl, exp_tpl,
            "template mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
        );
        assert_eq!(
            parser, exp_parser,
            "parser mismatch for ({fam}, {arch}, {mtype}, alias={alias}) hint={hint}"
        );
        assert_eq!(
            parser.tool_parser_kind(),
            exp_tool,
            "tool parser mismatch for ({fam}, {arch}, {mtype}, alias={alias})"
        );
        if matches!(
            parser,
            ParserFamily::DeepSeekV41 | ParserFamily::DeepSeekV32
        ) {
            assert_eq!(
                parser.reasoning_style(),
                ReasoningStyle::ThinkTag {
                    allow_implicit_tool_end: false
                }
            );
        }
    }
}
