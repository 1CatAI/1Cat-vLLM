// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Official DeepSeek-V4.1 & DeepSeek-V3.2/V4 DSML chat renderers.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::chat_template::{RenderOptions, TemplateMessage, TemplateToolCall};
use crate::chat_templates_builtin::plan_positional_tool_alignment;

const DSML_V41_TOOL_INSTRUCTIONS: &str = concat!(
    "## Tools\n\n",
    "You have access to a set of tools to help answer the user's question. ",
    "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n",
    "<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n",
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n",
    "...\n",
    "</｜DSML｜ invoke>\n",
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n",
    "...\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>\n\n",
    "String parameters should be specified as is and set `string=\"true\"`. ",
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n",
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n",
    "Otherwise, output directly after </think> with tool calls or final response.\n\n",
    "### Available Tool Schemas\n\n",
);

const DSML_V32_TOOL_INSTRUCTIONS: &str = concat!(
    "## Tools\n\n",
    "You have access to a set of tools to help answer the user's question. ",
    "You can invoke tools by writing a \"<｜DSML｜function_calls>\" block like the following:\n\n",
    "<｜DSML｜function_calls>\n",
    "<｜DSML｜invoke name=\"$TOOL_NAME\">\n",
    "<｜DSML｜parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n",
    "...\n",
    "</｜DSML｜invoke>\n",
    "</｜DSML｜function_calls>\n\n",
    "String parameters should be specified as is and set `string=\"true\"`. ",
    "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n",
    "### Available Tool Schemas\n\n",
);

#[derive(Clone, Copy)]
struct DsmlRenderTags {
    calls_open: &'static str,
    calls_close: &'static str,
    invoke_open_prefix: &'static str,
    invoke_close: &'static str,
    param_open_prefix: &'static str,
    param_close: &'static str,
    tool_instructions: &'static str,
    use_v41_tool_result: bool,
}

const V41_RENDER_TAGS: DsmlRenderTags = DsmlRenderTags {
    calls_open: "<｜DSML｜ calls>",
    calls_close: "</｜DSML｜ calls>",
    invoke_open_prefix: "<｜DSML｜ invoke ",
    invoke_close: "</｜DSML｜ invoke>",
    param_open_prefix: "<｜DSML｜ parameter ",
    param_close: "</｜DSML｜ parameter>",
    tool_instructions: DSML_V41_TOOL_INSTRUCTIONS,
    use_v41_tool_result: true,
};

const V32_RENDER_TAGS: DsmlRenderTags = DsmlRenderTags {
    calls_open: "<｜DSML｜function_calls>",
    calls_close: "</｜DSML｜function_calls>",
    invoke_open_prefix: "<｜DSML｜invoke ",
    invoke_close: "</｜DSML｜invoke>",
    param_open_prefix: "<｜DSML｜parameter ",
    param_close: "</｜DSML｜parameter>",
    tool_instructions: DSML_V32_TOOL_INSTRUCTIONS,
    use_v41_tool_result: false,
};

/// Returns `true` when a lowercase family/architecture/model identifier explicitly targets DeepSeek-V4.1.
pub(crate) fn is_deepseek_v41_ident(lower: &str) -> bool {
    lower.contains("deepseek_v41")
        || lower.contains("deepseek-v4.1")
        || lower.contains("deepseekv41")
        || (lower.contains("deepseek") && (lower.contains("v4.1") || lower.contains("v41")))
}

fn resolve_deepseek_thinking(opts: &RenderOptions<'_>) -> (bool, u8, bool) {
    let extra = opts.extra_kwargs;
    let thinking_mode = extra
        .and_then(|m| m.get("thinking_mode"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let thinking = if let Some(mode) = thinking_mode {
        mode != "chat"
    } else if let Some(b) = extra
        .and_then(|m| m.get("thinking"))
        .and_then(Value::as_bool)
    {
        b
    } else if let Some(et) = opts.enable_thinking {
        et
    } else if let Some(b) = extra
        .and_then(|m| m.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        b
    } else {
        let effort_str = opts.reasoning_effort.or_else(|| {
            extra
                .and_then(|m| m.get("reasoning_effort"))
                .and_then(Value::as_str)
        });
        !effort_str.is_some_and(|e| e.trim().eq_ignore_ascii_case("none"))
    };

    let budget = resolve_deepseek_budget(opts);
    let drop_thinking = extra
        .and_then(|m| m.get("drop_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    (thinking, budget, drop_thinking)
}

fn resolve_deepseek_budget(opts: &RenderOptions<'_>) -> u8 {
    if let Some(n) = opts
        .extra_kwargs
        .and_then(|m| m.get("reasoning_effort"))
        .and_then(Value::as_u64)
        && (1..=100).contains(&n)
    {
        return n as u8;
    }
    let raw = opts.reasoning_effort.or_else(|| {
        opts.extra_kwargs
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(Value::as_str)
    });
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("minimal" | "low") => 50,
        Some("max") => 100,
        Some(s) => s
            .parse::<u8>()
            .ok()
            .filter(|&v| (1..=100).contains(&v))
            .unwrap_or(75),
        None => 75,
    }
}

fn normalize_deepseek_tool_schema(tool: &Value) -> Value {
    let fn_val = tool.get("function").unwrap_or(tool);
    let Some(fn_obj) = fn_val.as_object() else {
        return tool.clone();
    };
    let ns = tool
        .get("namespace")
        .filter(|v| !v.is_null())
        .or_else(|| fn_obj.get("namespace").filter(|v| !v.is_null()));
    let ns_name = ns.and_then(|v| v.as_str().or_else(|| v.get("name").and_then(Value::as_str)));
    let ns_desc = ns.and_then(|v| v.get("description").and_then(Value::as_str));

    let mut out = Map::new();
    for (k, v) in fn_obj {
        if k != "namespace" {
            out.insert(k.clone(), v.clone());
        }
    }
    if let Some(ns_str) = ns_name
        && let Some(raw_name) = out
            .get("name")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
        && !raw_name.contains("::")
    {
        out.insert(
            "name".to_string(),
            Value::String(format!("{ns_str}::{raw_name}")),
        );
    }
    if let Some(desc_prefix) = ns_desc
        && !desc_prefix.is_empty()
    {
        let existing = out.get("description").and_then(Value::as_str).unwrap_or("");
        out.insert(
            "description".to_string(),
            Value::String(format!("{desc_prefix}\n{existing}")),
        );
    }
    Value::Object(out)
}

fn write_deepseek_tools_block(out: &mut String, tools: &[Value], tags: DsmlRenderTags) {
    out.push_str(tags.tool_instructions);
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let schema = normalize_deepseek_tool_schema(tool);
        if let Ok(s) = serde_json::to_string(&schema) {
            out.push_str(&s);
        }
    }
    out.push_str(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
}

fn push_dsml_tool_calls(out: &mut String, calls: &[TemplateToolCall], tags: DsmlRenderTags) {
    if calls.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n\n{}", tags.calls_open);
    for tc in calls {
        let _ = writeln!(
            out,
            "{}name=\"{}\">",
            tags.invoke_open_prefix, tc.function.name
        );
        let parsed_owned;
        let args_val = match &tc.function.arguments {
            Value::String(raw) => match serde_json::from_str::<Value>(raw.trim()) {
                Ok(v) => {
                    parsed_owned = v;
                    &parsed_owned
                }
                Err(_) => &tc.function.arguments,
            },
            other => other,
        };
        match args_val {
            Value::Object(map) => {
                for (k, v) in map {
                    match v {
                        Value::String(s) => {
                            let _ = writeln!(
                                out,
                                "{}name=\"{k}\" string=\"true\">{s}{}",
                                tags.param_open_prefix, tags.param_close
                            );
                        }
                        other => {
                            let json_str = serde_json::to_string(other).unwrap_or_default();
                            let _ = writeln!(
                                out,
                                "{}name=\"{k}\" string=\"false\">{json_str}{}",
                                tags.param_open_prefix, tags.param_close
                            );
                        }
                    }
                }
            }
            Value::String(s) if !s.is_empty() => {
                let _ = writeln!(
                    out,
                    "{}name=\"arguments\" string=\"true\">{s}{}",
                    tags.param_open_prefix, tags.param_close
                );
            }
            Value::Null | Value::String(_) => {}
            other => {
                let json_str = serde_json::to_string(other).unwrap_or_default();
                let _ = writeln!(
                    out,
                    "{}name=\"arguments\" string=\"false\">{json_str}{}",
                    tags.param_open_prefix, tags.param_close
                );
            }
        }
        let _ = writeln!(out, "{}", tags.invoke_close);
    }
    out.push_str(tags.calls_close);
}

enum MergedTurn<'a> {
    System(&'a str),
    LatestReminder(&'a str),
    User {
        blocks: Vec<UserBlock<'a>>,
        has_user_text: bool,
    },
    Assistant(&'a TemplateMessage),
}

enum UserBlock<'a> {
    Text(&'a str),
    ToolResult(&'a str),
}

fn render_deepseek_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
    tags: DsmlRenderTags,
) -> (String, Vec<usize>) {
    let plan = plan_positional_tool_alignment(messages);
    let (thinking, budget, drop_thinking) = resolve_deepseek_thinking(opts);
    let tools = opts.tools.filter(|t| !t.is_empty());
    let has_tools = tools.is_some();
    let effective_drop = drop_thinking && !has_tools;

    let mut turns: Vec<MergedTurn<'_>> = Vec::with_capacity(plan.order.len() + 1);
    for &idx in &plan.order {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" | "developer" => turns.push(MergedTurn::System(&m.content)),
            "latest_reminder" => turns.push(MergedTurn::LatestReminder(&m.content)),
            "assistant" => turns.push(MergedTurn::Assistant(m)),
            "tool" => {
                let content = plan.effective_content(idx, m);
                if let Some(MergedTurn::User { blocks, .. }) = turns.last_mut() {
                    blocks.push(UserBlock::ToolResult(content));
                } else {
                    turns.push(MergedTurn::User {
                        blocks: vec![UserBlock::ToolResult(content)],
                        has_user_text: false,
                    });
                }
            }
            _ => {
                if let Some(MergedTurn::User {
                    blocks,
                    has_user_text,
                }) = turns.last_mut()
                {
                    blocks.push(UserBlock::Text(&m.content));
                    *has_user_text = true;
                } else {
                    turns.push(MergedTurn::User {
                        blocks: vec![UserBlock::Text(&m.content)],
                        has_user_text: true,
                    });
                }
            }
        }
    }

    let leading_sys = matches!(turns.first(), Some(MergedTurn::System(_)));
    let sys_offset = usize::from(leading_sys);
    let has_system_header = leading_sys || has_tools || (thinking && tags.use_v41_tool_result);

    // Find the last turn index that starts a real user/mid-system turn for `drop_thinking`.
    let mut last_user_turn: Option<usize> = None;
    for (ti, turn) in turns.iter().enumerate() {
        let starts_turn = match turn {
            MergedTurn::System(_) => ti >= sys_offset && ti > 0,
            MergedTurn::User { has_user_text, .. } => *has_user_text,
            MergedTurn::LatestReminder(_) | MergedTurn::Assistant(_) => false,
        };
        if starts_turn {
            last_user_turn = Some(ti);
        }
    }

    let mut out = String::with_capacity(256 + messages.len() * 64);
    out.push_str("<｜begin▁of▁sentence｜>");

    if has_system_header {
        out.push_str("<｜System｜>");
        if thinking && tags.use_v41_tool_result {
            let _ = write!(
                out,
                "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            );
        }
        let sys_text = if let Some(MergedTurn::System(s)) = turns.first() {
            *s
        } else {
            ""
        };
        out.push_str(sys_text);
        if let Some(tool_list) = tools {
            if !sys_text.is_empty() {
                out.push_str("\n\n");
            }
            write_deepseek_tools_block(&mut out, tool_list, tags);
        }
    }

    let mut opened_think_for_next_asst = false;
    let mut emitted_asst_header_for_next = false;
    for (ti, turn) in turns.iter().enumerate() {
        if ti == 0 && leading_sys {
            continue;
        }
        let is_last = ti + 1 == turns.len();
        let next_is_asst = matches!(turns.get(ti + 1), Some(MergedTurn::Assistant(_)));
        let next_is_reminder = matches!(turns.get(ti + 1), Some(MergedTurn::LatestReminder(_)));

        match turn {
            MergedTurn::System(content) => {
                out.push_str("<｜System｜>");
                out.push_str(content);
                if (is_last && opts.add_generation_prompt) || next_is_asst || next_is_reminder {
                    let open_think =
                        thinking && (!effective_drop || last_user_turn.is_none_or(|lu| ti >= lu));
                    out.push_str("<｜Assistant｜>");
                    out.push_str(if open_think { "<think>" } else { "</think>" });
                    opened_think_for_next_asst = open_think;
                    emitted_asst_header_for_next = true;
                }
            }
            MergedTurn::LatestReminder(content) => {
                out.push_str("<｜latest_reminder｜>");
                out.push_str(content);
            }
            MergedTurn::User { blocks, .. } => {
                out.push_str("<｜User｜>");
                if tags.use_v41_tool_result {
                    for (bi, blk) in blocks.iter().enumerate() {
                        if bi > 0 {
                            out.push_str("\n\n");
                        }
                        match blk {
                            UserBlock::Text(t) => out.push_str(t),
                            UserBlock::ToolResult(r) => {
                                let _ = write!(out, "<tool_result>{r}</tool_result>");
                            }
                        }
                    }
                } else {
                    let mut in_tool_group = false;
                    for blk in blocks {
                        match blk {
                            UserBlock::ToolResult(r) => {
                                if !in_tool_group {
                                    out.push_str("<｜DSML｜function_results>");
                                    in_tool_group = true;
                                }
                                let _ = write!(out, "<｜DSML｜result>{r}</｜DSML｜result>");
                            }
                            UserBlock::Text(t) => {
                                if in_tool_group {
                                    out.push_str("</｜DSML｜function_results>");
                                    in_tool_group = false;
                                }
                                out.push_str(t);
                            }
                        }
                    }
                    if in_tool_group {
                        out.push_str("</｜DSML｜function_results>");
                    }
                }
                if (is_last && opts.add_generation_prompt) || next_is_asst || next_is_reminder {
                    let open_think =
                        thinking && (!effective_drop || last_user_turn.is_none_or(|lu| ti >= lu));
                    out.push_str("<｜Assistant｜>");
                    out.push_str(if open_think { "<think>" } else { "</think>" });
                    opened_think_for_next_asst = open_think;
                    emitted_asst_header_for_next = true;
                }
            }
            MergedTurn::Assistant(m) => {
                if !emitted_asst_header_for_next {
                    let open_think =
                        thinking && (!effective_drop || last_user_turn.is_none_or(|lu| ti > lu));
                    out.push_str("<｜Assistant｜>");
                    out.push_str(if open_think { "<think>" } else { "</think>" });
                    opened_think_for_next_asst = open_think;
                }
                if opened_think_for_next_asst {
                    if let Some(ref r) = m.reasoning_content {
                        out.push_str(r);
                    }
                    out.push_str("</think>");
                }
                out.push_str(&m.content);
                if let Some(ref calls) = m.tool_calls {
                    push_dsml_tool_calls(&mut out, calls, tags);
                }
                out.push_str("<｜end▁of▁sentence｜>");
                opened_think_for_next_asst = false;
                emitted_asst_header_for_next = false;
            }
        }
    }

    let only_empty_or_sys = turns.is_empty() || (turns.len() == 1 && leading_sys);
    drop(turns);
    if opts.add_generation_prompt && only_empty_or_sys {
        out.push_str("<｜Assistant｜>");
        out.push_str(if thinking { "<think>" } else { "</think>" });
    }
    (out, plan.order)
}

/// Official DeepSeek-V4.1 prompt renderer (`encoding/encoding.py` parity):
/// - Emits `Reasoning Effort: {budget}` in thinking mode and `## Tools` DSML schema instructions
///   with `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` (leading spaces).
/// - Merges consecutive `tool` messages into `<｜User｜><tool_result>...</tool_result>` reordered
///   to match the preceding assistant `tool_calls` order.
pub(crate) fn render_deepseek_v41_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> (String, Vec<usize>) {
    render_deepseek_chat(messages, opts, V41_RENDER_TAGS)
}

/// DeepSeek-V3.2 / V4 DSML prompt renderer:
/// - Uses `<｜DSML｜function_calls>` / `<｜DSML｜invoke>` / `<｜DSML｜parameter>` and
///   `<｜DSML｜function_results><｜DSML｜result>...</｜DSML｜result></｜DSML｜function_results>`.
pub(crate) fn render_deepseek_v32_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> (String, Vec<usize>) {
    render_deepseek_chat(messages, opts, V32_RENDER_TAGS)
}
