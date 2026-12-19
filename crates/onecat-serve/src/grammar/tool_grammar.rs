// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Full `tool_choice` & `parallel_tool_calls` llguidance Lark/JSON-Schema compiler.

use std::fmt::Write as _;

use serde_json::{Value, json};

use crate::parsers::ParserFamily;

use super::tool_grammar_dsml::{DSML_V32_TAGS, DSML_V41_TAGS, build_dsml_lark};
use super::tool_grammar_qwen4::build_qwen4_xml_lark;
use super::{JsonSchemaCompiler, ResponseFormat, StructuredConstraint};

/// Normalized tool selection policy shared across OpenAI Chat, Anthropic Messages & Responses APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoice {
    /// Returns the tools slice to expose to the chat template renderer.
    /// Under `ToolChoice::None`, tool declarations are omitted so the template does not inject
    /// `# Tools` / `<tool_call>` protocol prompts while tool calling is disabled (historical
    /// `tool` / `tool_calls` turns remain intact in all chat templates).
    pub fn template_tools<'a>(&self, tools: Option<&'a [Value]>) -> Option<&'a [Value]> {
        if *self == Self::None { None } else { tools }
    }

    /// Returns a concise system instruction aligning model reasoning with the enforced tool policy.
    pub fn system_instruction(&self, has_tools: bool, parallel_tool_calls: bool) -> Option<String> {
        if !has_tools {
            return None;
        }
        match self {
            Self::Auto if !parallel_tool_calls => {
                Some("If you call a tool, invoke at most one tool call.".to_string())
            }
            Self::Auto => None,
            Self::None => Some(
                "Tool calling is disabled for this request and no tools are available. Answer directly in plain text without invoking tools or emitting tool-call syntax."
                    .to_string(),
            ),
            Self::Required if parallel_tool_calls => {
                Some("You must invoke one or more of the declared tools.".to_string())
            }
            Self::Required => {
                Some("You must invoke exactly one of the declared tools.".to_string())
            }
            Self::Named(name) => Some(format!(
                "You must invoke the tool \"{name}\" with valid JSON arguments."
            )),
        }
    }
}

/// Extracted tool name + JSON Schema `parameters` normalized from OpenAI/Anthropic/Responses JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub parameters: Value,
}

/// Compilation options controlling dialect wire format, parallel calls, and optional `<think>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolGrammarOptions {
    pub family: ParserFamily,
    pub parallel_tool_calls: bool,
    pub allow_optional_think: bool,
}

impl ToolGrammarOptions {
    pub fn new(family: ParserFamily) -> Self {
        Self {
            family,
            parallel_tool_calls: true,
            allow_optional_think: false,
        }
    }
}

/// Parses OpenAI Chat Completions & Responses `tool_choice` JSON into [`ToolChoice`].
pub fn parse_openai_tool_choice(raw: Option<&Value>) -> Result<ToolChoice, String> {
    let Some(val) = raw else {
        return Ok(ToolChoice::Auto);
    };
    match val {
        Value::Null => Ok(ToolChoice::Auto),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" | "any" => Ok(ToolChoice::Required),
            other => Err(format!("unsupported tool_choice string '{other}'")),
        },
        Value::Object(map) => {
            let kind = map
                .get("type")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .ok_or_else(|| "tool_choice object requires string `type`".to_string())?;
            match kind.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" | "any" => Ok(ToolChoice::Required),
                "function" => {
                    let name = map
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| map.get("name").and_then(Value::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "tool_choice.type == 'function' requires non-empty `function.name` or `name`"
                                .to_string()
                        })?;
                    Ok(ToolChoice::Named(name.to_string()))
                }
                "tool" => {
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "tool_choice.type == 'tool' requires non-empty `name`".to_string()
                        })?;
                    Ok(ToolChoice::Named(name.to_string()))
                }
                other => Err(format!("unsupported tool_choice object type '{other}'")),
            }
        }
        _ => Err("tool_choice must be a string or object".to_string()),
    }
}

/// Parses Anthropic Messages `tool_choice` (`auto`, `none`, `any`, `tool`) into [`ToolChoice`].
pub fn parse_anthropic_tool_choice(kind: &str, name: Option<&str>) -> Result<ToolChoice, String> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ToolChoice::Auto),
        "none" => Ok(ToolChoice::None),
        "any" | "required" => Ok(ToolChoice::Required),
        "tool" | "function" => {
            let tool_name = name
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "anthropic tool_choice.type == 'tool' requires non-empty `name`".to_string()
                })?;
            Ok(ToolChoice::Named(tool_name.to_string()))
        }
        other => Err(format!("unsupported anthropic tool_choice type '{other}'")),
    }
}

/// Extracts normalized [`ToolDefinition`] items from OpenAI, Responses, or Anthropic tool JSONs.
pub fn extract_tool_definitions(tools: &[Value]) -> Vec<ToolDefinition> {
    let mut defs = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(name) = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let raw_params = fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| json!({"type": "object"}));
        defs.push(ToolDefinition {
            name: name.to_string(),
            parameters: normalize_schema_object(raw_params),
        });
    }
    defs
}

/// Selects the active token-mask constraint across `tool_choice` and `response_format`.
/// Mandatory tool choices (`Required` / `Named`) prioritize tool grammar; under `Auto` (even
/// when `parallel_tool_calls: false`) or `None`, an explicit `response_format` grammar is kept.
pub fn resolve_active_mask_constraint<'a>(
    tool_choice: &ToolChoice,
    tool_constraint: Option<&'a StructuredConstraint>,
    response_constraint: Option<&'a StructuredConstraint>,
) -> Option<&'a StructuredConstraint> {
    match tool_choice {
        ToolChoice::Required | ToolChoice::Named(_) => tool_constraint.or(response_constraint),
        ToolChoice::Auto => response_constraint.or(tool_constraint),
        ToolChoice::None => response_constraint,
    }
}

/// Returns `true` when `tool_choice: "auto"` + `parallel_tool_calls: false` with declared tools
/// and no explicit `response_format` constraint should use the lightweight `SingleToolStopMask`.
pub fn should_use_single_tool_stop_mask(
    has_tools: bool,
    tool_choice: &ToolChoice,
    parallel_tool_calls: bool,
    has_response_constraint: bool,
) -> bool {
    has_tools
        && *tool_choice == ToolChoice::Auto
        && !parallel_tool_calls
        && !has_response_constraint
}

/// Compiles a model-family-native `llguidance` Lark + `%json` grammar enforcing mandatory
/// `tool_choice` (`required` or named function). `ToolChoice::Auto` returns `Ok(None)` so
/// single-tool enforcement uses the zero-BPE-distortion `SingleToolStopMask`.
pub fn compile_tool_grammar(
    tools: Option<&[Value]>,
    choice: &ToolChoice,
    opts: ToolGrammarOptions,
) -> Result<Option<StructuredConstraint>, String> {
    let defs = tools.map(extract_tool_definitions).unwrap_or_default();
    let (selected, require_call) = match choice {
        ToolChoice::None | ToolChoice::Auto => return Ok(None),
        ToolChoice::Required => {
            if defs.is_empty() {
                return Err(
                    "tool_choice 'required'/'any' requires at least one tool definition"
                        .to_string(),
                );
            }
            (defs, true)
        }
        ToolChoice::Named(target) => {
            let found = defs
                .into_iter()
                .find(|t| t.name == *target)
                .ok_or_else(|| format!("tool_choice references unknown tool '{target}'"))?;
            (vec![found], true)
        }
    };

    let lark = build_tool_lark(&selected, require_call, opts)?;
    let mut constraint = JsonSchemaCompiler::compile(&ResponseFormat::Grammar { grammar: lark })?;
    if let Some(c) = &mut constraint {
        c.qwen4_tool_tokens = matches!(opts.family, ParserFamily::Qwen4 | ParserFamily::Mistral5);
    }
    Ok(constraint)
}

/// Generates the raw `llguidance` Lark grammar string for unit inspection and compilation.
pub fn build_tool_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    if tools.is_empty() {
        return Err("cannot build tool grammar for empty tool list".to_string());
    }
    match opts.family {
        ParserFamily::Qwen | ParserFamily::Generic => {
            Ok(build_hermes_qwen_lark(tools, require_call, opts))
        }
        ParserFamily::Qwen4 => build_qwen4_xml_lark(tools, require_call, opts),
        ParserFamily::DeepSeekV41 => build_dsml_lark(tools, require_call, opts, DSML_V41_TAGS),
        ParserFamily::DeepSeekV32 => build_dsml_lark(tools, require_call, opts, DSML_V32_TAGS),
        ParserFamily::Inkling2 => Ok(build_inkling2_lark(tools, require_call, opts)),
        ParserFamily::Gemma4 => Ok(build_gemma4_lark(tools, require_call, opts)),
        ParserFamily::Mistral5 => Ok(build_mistral5_lark(tools, require_call, opts)),
        ParserFamily::MuseGlimmer => Ok(build_hermes_qwen_lark(tools, require_call, opts)),
    }
}

/// Builds a family-aware Lark grammar allowing an optional reasoning block before a JSON
/// Schema payload when `parse_reasoning && !implicit_thinking`.
pub fn build_json_with_optional_thinking_lark(schema: &Value, family: ParserFamily) -> String {
    let schema_str = serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string());
    let mut g = String::new();
    match family {
        ParserFamily::Gemma4 => {
            let close_esc = escape_lark_regex_literal("<channel|>");
            let _ = writeln!(g, "start: think_block? WS? body");
            let _ = writeln!(g, "body: %json {schema_str}");
            g.push_str("think_block: \"<|channel>thought\" gemma4_think_close WS?\n");
            let _ = writeln!(g, "gemma4_think_close[lazy]: /(.|\\n)*{close_esc}/");
            g.push_str("WS: /[ \\t\\r\\n]+/\n");
        }
        ParserFamily::Inkling2 => {
            let txt_esc = escape_lark_regex_literal("<|content_text|>");
            let end_esc = escape_lark_regex_literal("<|end_message|>");
            let _ = writeln!(g, "start: think_block? ink_text_prefix? WS? body ink_end?");
            let _ = writeln!(g, "body: %json {schema_str}");
            g.push_str("ink_msg_prefix: \"<|message_model|>\"\n");
            g.push_str("ink_text_prefix: ink_msg_prefix? \"<|content_text|>\"\n");
            g.push_str("ink_end: \"<|end_message|>\"\n");
            g.push_str(
                "think_block: ink_msg_prefix? \"<|content_thinking|>\" ink_think_close WS?\n",
            );
            let _ = writeln!(g, "ink_think_close[lazy]: /(.|\\n)*({txt_esc}|{end_esc})/");
            g.push_str("WS: /[ \\t\\r\\n]+/\n");
        }
        ParserFamily::Mistral5 => {
            let _ = writeln!(g, "start: think_block? WS? body");
            let _ = writeln!(g, "body: %json {schema_str}");
            append_mistral_think_rules(&mut g);
        }
        ParserFamily::Qwen
        | ParserFamily::Qwen4
        | ParserFamily::DeepSeekV41
        | ParserFamily::DeepSeekV32
        | ParserFamily::MuseGlimmer
        | ParserFamily::Generic => {
            let _ = writeln!(g, "start: think_block? WS? body");
            let _ = writeln!(g, "body: %json {schema_str}");
            append_think_tag_rules(&mut g);
        }
    }
    g
}

fn append_json_wrapped_calls(
    g: &mut String,
    tools: &[ToolDefinition],
    rule_prefix: &str,
    union_rule: &str,
    make_prefix: impl Fn(&ToolDefinition, &str) -> String,
    suffix: &str,
) {
    let alts: Vec<String> = (0..tools.len())
        .map(|i| format!("{rule_prefix}_{i}"))
        .collect();
    let _ = writeln!(g, "{union_rule}: {}", alts.join(" | "));
    let suffix_lit = lark_literal(suffix);
    for (i, tool) in tools.iter().enumerate() {
        let name_json = serde_json::to_string(&tool.name).unwrap_or_else(|_| "\"\"".to_string());
        let prefix = make_prefix(tool, &name_json);
        let schema_str =
            serde_json::to_string(&tool.parameters).unwrap_or_else(|_| "{}".to_string());
        let _ = writeln!(
            g,
            "{rule_prefix}_{i}: {} args_{i} {suffix_lit}\nargs_{i}: %json {schema_str}",
            lark_literal(&prefix),
        );
    }
}

fn build_hermes_qwen_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> String {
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
        append_json_wrapped_calls(
            &mut g,
            tools,
            "call",
            "tool_call",
            |_, name_json| format!("<tool_call>\n{{\"name\": {name_json}, \"arguments\": "),
            "}\n</tool_call>",
        );
    } else {
        let open_esc = escape_lark_regex_literal("<tool_call>");
        g.push_str("body: SAFE_TEXT? | prefix_to_tc tool_call_tail\n");
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){open_esc}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_tc[lazy]: /(.|\\n)*{open_esc}/");
        append_json_wrapped_calls(
            &mut g,
            tools,
            "tail",
            "tool_call_tail",
            |_, name_json| format!("\n{{\"name\": {name_json}, \"arguments\": "),
            "}\n</tool_call>",
        );
    }

    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    g
}

fn build_gemma4_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> String {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");
    if require_call {
        let body_rhs = if opts.parallel_tool_calls {
            "tool_call+"
        } else {
            "tool_call"
        };
        let _ = writeln!(g, "body: {body_rhs}");
        append_json_wrapped_calls(
            &mut g,
            tools,
            "call",
            "tool_call",
            |t, _| format!("<|tool_call>call:{}", t.name),
            "<tool_call|>",
        );
    } else {
        let t_esc = escape_lark_regex_literal("<|tool_call>");
        g.push_str("body: SAFE_TEXT? | prefix_to_g4 tool_call_tail\n");
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){t_esc}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_g4[lazy]: /(.|\\n)*{t_esc}/");
        append_json_wrapped_calls(
            &mut g,
            tools,
            "call_tail",
            "tool_call_tail",
            |t, _| format!("call:{}", t.name),
            "<tool_call|>",
        );
    }
    if opts.allow_optional_think {
        let c_close = escape_lark_regex_literal("<channel|>");
        g.push_str("think_block: \"<|channel>thought\" gemma4_think_close WS?\n");
        let _ = writeln!(g, "gemma4_think_close[lazy]: /(.|\\n)*{c_close}/");
        g.push_str("WS: /[ \\t\\r\\n]+/\n");
    }
    g
}

fn build_inkling2_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> String {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    if require_call {
        let body_rhs = if opts.parallel_tool_calls {
            "tool_call+"
        } else {
            "tool_call"
        };
        let _ = writeln!(g, "body: {body_rhs}");
        append_json_wrapped_calls(
            &mut g,
            tools,
            "call",
            "tool_call",
            |t, name_json| {
                format!(
                    "<|message_model|>{}<|content_invoke_tool_json|>{{\"name\": {name_json}, \"args\": ",
                    t.name
                )
            },
            "}<|end_message|>",
        );
    } else {
        let m_esc = escape_lark_regex_literal("<|message_model|>");
        let i_esc = escape_lark_regex_literal("<|content_invoke_tool_json|>");
        g.push_str("body: SAFE_TEXT? | prefix_to_ink tool_call_tail\n");
        let _ = writeln!(
            g,
            "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){m_esc}(?s:.*)/ & ~/(?s:.*){i_esc}(?s:.*)/"
        );
        let _ = writeln!(g, "prefix_to_ink[lazy]: /(.|\\n)*{m_esc}/");
        append_json_wrapped_calls(
            &mut g,
            tools,
            "tail",
            "tool_call_tail",
            |t, name_json| {
                format!(
                    "{}<|content_invoke_tool_json|>{{\"name\": {name_json}, \"args\": ",
                    t.name
                )
            },
            "}<|end_message|>",
        );
    }

    if opts.allow_optional_think {
        let txt_esc = escape_lark_regex_literal("<|content_text|>");
        let end_esc = escape_lark_regex_literal("<|end_message|>");
        g.push_str("ink_msg_prefix: \"<|message_model|>\"\n");
        g.push_str("think_block: ink_msg_prefix? \"<|content_thinking|>\" ink_think_close\n");
        let _ = writeln!(g, "ink_think_close[lazy]: /(.|\\n)*({txt_esc}|{end_esc})/");
    }
    g
}

fn build_mistral5_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> String {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");
    g.push_str("call_id_opt: \"[CALL_ID]\" /[A-Za-z0-9_-]{1,32}/\n");

    if require_call {
        let body_rhs = if opts.parallel_tool_calls {
            "tool_call+"
        } else {
            "tool_call"
        };
        let _ = writeln!(g, "body: {body_rhs}");
        let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
        let _ = writeln!(g, "tool_call: {}", alts.join(" | "));
        for (i, tool) in tools.iter().enumerate() {
            let schema_str =
                serde_json::to_string(&tool.parameters).unwrap_or_else(|_| "{}".to_string());
            let head = lark_literal(&format!("[TOOL_CALLS]{}", tool.name));
            let _ = writeln!(
                g,
                "call_{i}: {head} call_id_opt? \"[ARGS]\" args_{i}\nargs_{i}: %json {schema_str}"
            );
        }
    } else {
        let open_esc = escape_lark_regex_literal("[TOOL_CALLS]");
        g.push_str("body: SAFE_TEXT? | prefix_to_mc tool_call_tail\n");
        let _ = writeln!(g, "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){open_esc}(?s:.*)/");
        let _ = writeln!(g, "prefix_to_mc[lazy]: /(.|\\n)*{open_esc}/");
        let alts: Vec<String> = (0..tools.len()).map(|i| format!("tail_{i}")).collect();
        let _ = writeln!(g, "tool_call_tail: {}", alts.join(" | "));
        for (i, tool) in tools.iter().enumerate() {
            let schema_str =
                serde_json::to_string(&tool.parameters).unwrap_or_else(|_| "{}".to_string());
            let head = lark_literal(&tool.name);
            let _ = writeln!(
                g,
                "tail_{i}: {head} call_id_opt? \"[ARGS]\" args_{i}\nargs_{i}: %json {schema_str}"
            );
        }
    }

    if opts.allow_optional_think {
        append_mistral_think_rules(&mut g);
    }
    g
}

fn append_mistral_think_rules(g: &mut String) {
    let end_esc = escape_lark_regex_literal("[/THINK]");
    g.push_str("think_block: \"[THINK]\" mistral_think_close WS?\n");
    let _ = writeln!(g, "mistral_think_close[lazy]: /(.|\\n)*{end_esc}/");
    g.push_str("WS: /[ \\t\\r\\n]+/\n");
}

pub(super) fn append_think_tag_rules(g: &mut String) {
    let end_esc = escape_lark_regex_literal("</think>");
    g.push_str("think_block: \"<think>\" think_close WS?\n");
    let _ = writeln!(g, "think_close[lazy]: /(.|\\n)*{end_esc}/");
    g.push_str("WS: /[ \\t\\r\\n]+/\n");
}

pub(super) fn normalize_schema_object(schema: Value) -> Value {
    match schema {
        Value::Object(m) => Value::Object(m),
        Value::Bool(false) => json!({"not": {}}),
        _ => json!({"type": "object"}),
    }
}

/// Formats an arbitrary UTF-8 string as a double-quoted `llguidance` Lark terminal literal.
pub(super) fn lark_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Escapes all regex metacharacters and `/` so `s` matches literally inside a Lark `/.../` regex.
pub(super) fn escape_lark_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        if matches!(
            ch,
            '\\' | '.'
                | '+'
                | '*'
                | '?'
                | '('
                | ')'
                | '|'
                | '['
                | ']'
                | '{'
                | '}'
                | '^'
                | '$'
                | '/'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use onecat_engine::request::TokenMaskProvider;

    use super::*;
    use crate::grammar::{
        JsonSchemaCompiler, ResponseFormat, SingleToolStopMask, unpack_bitmask_u32,
    };

    #[test]
    fn test_resolve_active_mask_constraint_preserves_response_format_under_auto() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": { "type": "object", "properties": { "q": { "type": "string" } } }
            }
        })];
        let resp_fmt = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        let auto_tool = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Auto,
            ToolGrammarOptions {
                family: ParserFamily::Qwen,
                parallel_tool_calls: false,
                allow_optional_think: false,
            },
        )
        .unwrap();
        // Auto + parallel_tool_calls:false uses SingleToolStopMask instead of heavy CFG.
        assert!(auto_tool.is_none());
        assert!(should_use_single_tool_stop_mask(
            true,
            &ToolChoice::Auto,
            false,
            false
        ));
        assert!(!should_use_single_tool_stop_mask(
            true,
            &ToolChoice::Auto,
            false,
            true
        ));
        assert!(!should_use_single_tool_stop_mask(
            true,
            &ToolChoice::Auto,
            true,
            false
        ));
        assert!(!should_use_single_tool_stop_mask(
            false,
            &ToolChoice::Auto,
            false,
            false
        ));

        let req_tool = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Required,
            ToolGrammarOptions {
                family: ParserFamily::Qwen,
                parallel_tool_calls: false,
                allow_optional_think: false,
            },
        )
        .unwrap()
        .unwrap();

        // Auto + parallel_tool_calls:false MUST preserve explicit response_format!
        let chosen_auto =
            resolve_active_mask_constraint(&ToolChoice::Auto, auto_tool.as_ref(), Some(&resp_fmt))
                .unwrap();
        assert!(chosen_auto.kind.is_json());

        // Required / Named tool choice prioritizes tool grammar over response_format.
        let chosen_req =
            resolve_active_mask_constraint(&ToolChoice::Required, Some(&req_tool), Some(&resp_fmt))
                .unwrap();
        assert!(!chosen_req.kind.is_json());
    }

    #[test]
    fn test_single_tool_stop_mask_all_parser_families() {
        let vocab = Arc::new(vec!["a".to_string(), "b".to_string(), "<eos>".to_string()]);
        let sz = vocab.len();
        let check_eos = |mask: &SingleToolStopMask, open: &str, closed: &str| {
            assert!(mask.allowed_token_bitmask(open, sz).is_none());
            let bits = mask.allowed_token_bitmask(closed, sz).unwrap();
            assert_eq!(unpack_bitmask_u32(&bits, sz), vec![0, 0, 1]);
        };

        let ds41 = SingleToolStopMask::new(
            ParserFamily::DeepSeekV41,
            vec![2],
            Arc::clone(&vocab),
            false,
        );
        check_eos(
            &ds41,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\"></｜DSML｜ invoke>",
        );

        let ds32 = SingleToolStopMask::new(
            ParserFamily::DeepSeekV32,
            vec![2],
            Arc::clone(&vocab),
            false,
        );
        check_eos(
            &ds32,
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"f\">",
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"f\"></｜DSML｜invoke>",
        );

        let g4 = SingleToolStopMask::new(ParserFamily::Gemma4, vec![2], Arc::clone(&vocab), false);
        check_eos(
            &g4,
            "<|channel>thought\nplan<channel|><|tool_call>call:f{x:1}",
            "<|channel>thought\nplan<channel|><|tool_call>call:f{x:1}<tool_call|>",
        );
        assert!(
            g4.allowed_token_bitmask("<|channel>thought\nignore <tool_call|>", sz)
                .is_none()
        );

        let ink = SingleToolStopMask::new(ParserFamily::Inkling2, vec![2], vocab, false);
        check_eos(
            &ink,
            "<|message_model|><|content_text|>Hi<|end_message|><|message_model|>f<|content_invoke_tool_json|>{}",
            "<|message_model|><|content_text|>Hi<|end_message|><|message_model|>f<|content_invoke_tool_json|>{}<|end_message|>",
        );
    }
}

#[cfg(test)]
#[path = "tool_grammar_tests.rs"]
mod extra_tests;
