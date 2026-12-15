// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Qwen4 XML `<function=...><parameter=...>...</function>` tool grammar builder.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde_json::{Value, json};

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, append_think_tag_rules, escape_lark_regex_literal,
    lark_literal, normalize_schema_object,
};
use super::tool_grammar_dsml::{
    DsmlStrSpec, StringValContext, attach_root_defs, build_dsml_string_val_spec,
    collect_top_level_variants, resolve_local_ref, schema_is_string,
};

const PARAM_CLOSE_NL: &str = "\n</parameter>";

/// Generates a Qwen4 native XML `<tool_call>\n<function=...>\n<parameter=...>\n...\n</parameter>\n</function>\n</tool_call>`
/// `llguidance` Lark grammar matching Qwen4's own system prompt and `HermesQwenStreamParser`.
pub(super) fn build_qwen4_xml_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    if require_call {
        let body_rhs = if opts.parallel_tool_calls {
            "tool_call (\"\\n\" tool_call)*"
        } else {
            "tool_call"
        };
        let _ = writeln!(g, "body: {body_rhs}");
        let _ = writeln!(
            g,
            "tool_call: {} fn_call {}",
            lark_literal("<tool_call>\n"),
            lark_literal("\n</tool_call>")
        );
    } else {
        let open_esc = escape_lark_regex_literal("<tool_call>");
        let _ = writeln!(
            g,
            "body: SAFE_TEXT? | prefix_to_tc \"\\n\" fn_call {}",
            lark_literal("\n</tool_call>")
        );
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){open_esc}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_tc[lazy]: /(.|\\n)*{open_esc}/");
    }

    let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(g, "fn_call: {}", alts.join(" | "));

    let mut needs_str_close = false;
    let mut needs_any_param = false;
    let pclose_esc = escape_lark_regex_literal("</parameter>");

    for (i, tool) in tools.iter().enumerate() {
        let fn_open = format!("<function={}>", tool.name);
        let fn_close = "\n</function>";
        let variants = collect_top_level_variants(&tool.parameters, &tool.parameters, 0);
        if variants.len() <= 1 {
            let eff_schema = variants.first().unwrap_or(&tool.parameters);
            let (param_refs, param_rules, used_str, used_any) =
                build_qwen4_param_rules(&i.to_string(), eff_schema, &tool.parameters, &pclose_esc)?;
            needs_str_close |= used_str;
            needs_any_param |= used_any;
            emit_qwen4_call_rule(
                &mut g,
                &format!("call_{i}"),
                &fn_open,
                fn_close,
                &param_refs,
                &param_rules,
            );
        } else {
            let var_names: Vec<String> = (0..variants.len())
                .map(|v| format!("call_{i}_v{v}"))
                .collect();
            let _ = writeln!(g, "call_{i}: {}", var_names.join(" | "));
            for (v, var_schema) in variants.iter().enumerate() {
                let tag_id = format!("{i}_v{v}");
                let (param_refs, param_rules, used_str, used_any) =
                    build_qwen4_param_rules(&tag_id, var_schema, &tool.parameters, &pclose_esc)?;
                needs_str_close |= used_str;
                needs_any_param |= used_any;
                emit_qwen4_call_rule(
                    &mut g,
                    &format!("call_{i}_v{v}"),
                    &fn_open,
                    fn_close,
                    &param_refs,
                    &param_rules,
                );
            }
        }
    }

    if needs_any_param {
        needs_str_close = true;
        let _ = writeln!(
            g,
            "q4_any_param: {} Q4_IDENT {} q4_str_close",
            lark_literal("\n<parameter="),
            lark_literal(">\n")
        );
        g.push_str("Q4_IDENT: /[A-Za-z0-9_.\\-]+/\n");
    }
    if needs_str_close {
        // The stream parser treats these tags as frame boundaries. A free-form
        // string must not swallow a second call while waiting for its own close.
        g.push_str("q4_str_close[lazy]: Q4_STRING_END\n");
        let _ = writeln!(
            g,
            "Q4_STRING_END: /(?s:.*)\\n{pclose_esc}/ & ~/(?s:.*)<(parameter=|function=|\\/function>|\\/?tool_call>)(?s:.*)/"
        );
    }
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}

fn emit_qwen4_call_rule(
    g: &mut String,
    rule_name: &str,
    fn_open: &str,
    fn_close: &str,
    param_refs: &[String],
    param_rules: &str,
) {
    if param_refs.is_empty() {
        let _ = writeln!(
            g,
            "{rule_name}: {} {}",
            lark_literal(fn_open),
            lark_literal(fn_close)
        );
    } else {
        let _ = writeln!(
            g,
            "{rule_name}: {} {} {}",
            lark_literal(fn_open),
            param_refs.join(" "),
            lark_literal(fn_close)
        );
    }
    g.push_str(param_rules);
}

fn build_qwen4_param_rules(
    rule_tag: &str,
    schema: &Value,
    root_schema: &Value,
    pclose_esc: &str,
) -> Result<(Vec<String>, String, bool, bool), String> {
    let props = schema.get("properties").and_then(Value::as_object);
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let Some(prop_map) = props else {
        return Ok(empty_q4_props_fallback(schema));
    };
    if prop_map.is_empty() {
        return Ok(empty_q4_props_fallback(schema));
    }

    let mut keys: Vec<&String> = prop_map.keys().collect();
    keys.sort_by(|a, b| {
        let ar = required.contains(a.as_str());
        let br = required.contains(b.as_str());
        br.cmp(&ar).then_with(|| a.cmp(b))
    });

    let defs_val = root_schema
        .get("$defs")
        .or_else(|| schema.get("$defs"))
        .cloned();
    let legacy_defs_val = root_schema
        .get("definitions")
        .or_else(|| schema.get("definitions"))
        .cloned();

    let mut refs = Vec::with_capacity(keys.len());
    let mut rules = String::new();
    let mut used_str_close = false;

    for (j, key) in keys.iter().enumerate() {
        let raw_prop = prop_map.get(*key).cloned().unwrap_or_else(|| json!({}));
        let prop_schema = resolve_local_ref(&raw_prop, root_schema, 0);
        let is_req = required.contains(key.as_str());
        let is_str = schema_is_string(&prop_schema);

        let p_rule = format!("p_{rule_tag}_{j}");
        let open_tag = format!("\n<parameter={key}>\n");

        if is_str {
            let str_ctx = StringValContext {
                rule_tag,
                param_idx: j,
                root_schema,
                pclose_esc,
                forbidden_close: "</parameter>",
                close_literal: PARAM_CLOSE_NL,
                forbid_qwen4_frame_tags: true,
            };
            match build_dsml_string_val_spec(&str_ctx, &prop_schema)? {
                DsmlStrSpec::GenericClose => {
                    used_str_close = true;
                    let _ = writeln!(rules, "{p_rule}: {} q4_str_close", lark_literal(&open_tag));
                }
                DsmlStrSpec::EmptyOnly => {
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {}",
                        lark_literal(&open_tag),
                        lark_literal(PARAM_CLOSE_NL),
                    );
                }
                DsmlStrSpec::RuleRhs { rhs, extra_term } => {
                    let v_rule = format!("pv_{rule_tag}_{j}");
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {v_rule} {}\n{v_rule}: {rhs}",
                        lark_literal(&open_tag),
                        lark_literal(PARAM_CLOSE_NL),
                    );
                    if let Some(term_line) = extra_term {
                        rules.push_str(&term_line);
                    }
                }
                DsmlStrSpec::ClosedRule { rhs, extra_term } => {
                    let v_rule = format!("pv_{rule_tag}_{j}");
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {v_rule}\n{v_rule}: {rhs}",
                        lark_literal(&open_tag),
                    );
                    rules.push_str(&extra_term);
                }
            }
        } else {
            let v_rule = format!("pv_{rule_tag}_{j}");
            let eff = attach_root_defs(
                normalize_schema_object(prop_schema),
                defs_val.as_ref(),
                legacy_defs_val.as_ref(),
            );
            let eff_str = serde_json::to_string(&eff).unwrap_or_else(|_| "{}".to_string());
            let _ = writeln!(
                rules,
                "{p_rule}: {} {v_rule} {}\n{v_rule}: %json {eff_str}",
                lark_literal(&open_tag),
                lark_literal(PARAM_CLOSE_NL),
            );
        }

        if is_req {
            refs.push(p_rule);
        } else {
            refs.push(format!("{p_rule}?"));
        }
    }

    Ok((refs, rules, used_str_close, false))
}

fn empty_q4_props_fallback(schema: &Value) -> (Vec<String>, String, bool, bool) {
    if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
        return (Vec::new(), String::new(), false, false);
    }
    (
        vec!["(q4_any_param)*".to_string()],
        String::new(),
        false,
        true,
    )
}

#[cfg(test)]
mod tests {
    use onecat_engine::request::TokenMaskProvider;
    use serde_json::{Value, json};

    use crate::grammar::{
        JsonSchemaCompiler, ResponseFormat, ToolChoice, ToolGrammarOptions,
        active_structured_prefix, compile_tool_grammar,
    };
    use crate::parsers::{ParserFamily, parse_complete};

    #[test]
    fn single_call_string_cannot_consume_another_tool_frame() {
        let tools = [json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": false
            }
        })];
        let open = "<tool_call>\n<function=lookup>\n<parameter=key>\n";
        let close = "\n</parameter>\n</function>\n</tool_call>";
        let valid = format!("{open}A < B\n<item>42</item>{close}");
        let split = format!("{open}</function>\n</tool_call>{open}42{close}");
        let duplicate = format!("{open}<parameter=key>\n42{close}");
        assert!(
            compile_tool_grammar(
                Some(&tools),
                &ToolChoice::Auto,
                ToolGrammarOptions {
                    family: ParserFamily::Qwen4,
                    parallel_tool_calls: false,
                    allow_optional_think: false,
                },
            )
            .unwrap()
            .is_none()
        );
        for choice in [
            ToolChoice::Required,
            ToolChoice::Named("lookup".to_string()),
        ] {
            let constraint = compile_tool_grammar(
                Some(&tools),
                &choice,
                ToolGrammarOptions {
                    family: ParserFamily::Qwen4,
                    parallel_tool_calls: false,
                    allow_optional_think: false,
                },
            )
            .unwrap()
            .unwrap();
            assert!(constraint.validate(&valid).is_ok());
            assert!(constraint.validate(&split).is_err());
            assert!(constraint.validate(&duplicate).is_err());
            assert!(constraint.validate(&format!("{valid}{valid}")).is_err());
        }
    }

    #[test]
    fn test_qwen4_xml_tool_grammar_and_roundtrip() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "enum": ["Tokyo", "Paris"] },
                        "days": { "type": "integer" }
                    },
                    "required": ["city", "days"]
                }
            }
        })];
        let c = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Named("get_weather".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::Qwen4,
                parallel_tool_calls: false,
                allow_optional_think: true,
            },
        )
        .unwrap()
        .unwrap();

        let ok = concat!(
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nTokyo\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        let ok_think = format!("<think>plan</think>\n{ok}");
        let bad_enum = concat!(
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\nLondon\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        assert!(c.validate(ok).is_ok());
        assert!(c.validate(&ok_think).is_ok());
        assert!(c.validate(bad_enum).is_err());

        let parsed = parse_complete(ParserFamily::Qwen4, &ok_think, false, true, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("plan"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"city": "Tokyo", "days": 3})
        );
    }

    #[test]
    fn test_response_format_optional_thinking_qwen_gemma4_inkling2() {
        // 1. active_structured_prefix recognizes Gemma 4 & Inkling 2 thinking markers.
        assert!(active_structured_prefix("<|channel>thought\nplan", false, true).is_none());
        assert_eq!(
            active_structured_prefix("<|channel>thought\nplan<channel|>\n{\"a\":1}", false, true),
            Some("{\"a\":1}")
        );
        assert!(
            active_structured_prefix("<|message_model|><|content_thinking|>plan", false, true)
                .is_none()
        );
        assert_eq!(
            active_structured_prefix(
                "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>{\"a\":1}",
                false,
                true,
            ),
            Some("{\"a\":1}")
        );

        // 2. Qwen optional `<think>` allowed at step 0 alongside `{`.
        let qwen_vocab: Vec<String> = vec![
            "<think>".to_string(),
            "plan".to_string(),
            "</think>".to_string(),
            "{".to_string(),
            "\"ok\":true".to_string(),
            "}".to_string(),
            "<|im_end|>".to_string(),
        ];
        let qwen_c = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap()
            .with_optional_thinking(ParserFamily::Qwen)
            .with_vocab(qwen_vocab.clone())
            .with_eos_tokens(vec![6]);
        let m0 = TokenMaskProvider::allowed_token_mask(&qwen_c, "", qwen_vocab.len()).unwrap();
        assert_eq!(m0[0], 1, "step 0 must allow <think>");
        assert_eq!(m0[3], 1, "step 0 must allow {{");
        assert!(
            TokenMaskProvider::allowed_token_mask(&qwen_c, "<think>plan", qwen_vocab.len())
                .is_none()
        );
        let after = TokenMaskProvider::allowed_token_mask(
            &qwen_c,
            "<think>plan</think>\n{",
            qwen_vocab.len(),
        )
        .unwrap();
        assert_eq!(after[4], 1);
        assert_eq!(after[5], 1);

        // 3. Gemma 4 optional `<|channel>thought...<channel|>` allowed at step 0 alongside `{`.
        let g4_vocab: Vec<String> = vec![
            "<|channel>thought".to_string(),
            "plan".to_string(),
            "<channel|>".to_string(),
            "{".to_string(),
            "\"ok\":true".to_string(),
            "}".to_string(),
            "<turn|>".to_string(),
        ];
        let g4_c = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap()
            .with_optional_thinking(ParserFamily::Gemma4)
            .with_vocab(g4_vocab.clone())
            .with_eos_tokens(vec![6]);
        let g4_m0 = TokenMaskProvider::allowed_token_mask(&g4_c, "", g4_vocab.len()).unwrap();
        assert_eq!(g4_m0[0], 1, "Gemma 4 step 0 must allow <|channel>thought");
        assert_eq!(g4_m0[3], 1, "Gemma 4 step 0 must allow {{");
        assert!(
            TokenMaskProvider::allowed_token_mask(&g4_c, "<|channel>thought\nplan", g4_vocab.len())
                .is_none()
        );
        let g4_after = TokenMaskProvider::allowed_token_mask(
            &g4_c,
            "<|channel>thought\nplan<channel|>{",
            g4_vocab.len(),
        )
        .unwrap();
        assert_eq!(g4_after[4], 1);

        // 4. Inkling 2 tool grammar allows optional `<|message_model|>` before `<|content_thinking|>`.
        let ink_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "calc",
                "parameters": {
                    "type": "object",
                    "x-guidance": { "whitespace_flexible": false },
                    "properties": { "expr": { "type": "string" } },
                    "required": ["expr"],
                    "additionalProperties": false
                }
            }
        })];
        let ink = compile_tool_grammar(
            Some(&ink_tools),
            &ToolChoice::Named("calc".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::Inkling2,
                parallel_tool_calls: false,
                allow_optional_think: true,
            },
        )
        .unwrap()
        .unwrap();
        let with_msg_model = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|>calc<|content_invoke_tool_json|>{\"name\": \"calc\", \"args\": {\"expr\":\"2+2\"}}<|end_message|>";
        let without_msg_model = "<|content_thinking|>plan<|end_message|><|message_model|>calc<|content_invoke_tool_json|>{\"name\": \"calc\", \"args\": {\"expr\":\"2+2\"}}<|end_message|>";
        assert!(ink.validate(with_msg_model).is_ok());
        assert!(ink.validate(without_msg_model).is_ok());
    }
}
