// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Built-in fallback Harmony chat template renderer for Muse-Glimmer 1.5.
//
// Used only when `chat_template.jinja` is absent or fails MiniJinja compilation.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use serde_json::Value;

use super::{RenderOptions, TemplateMessage};

pub(crate) fn render_muse_glimmer_chat(
    messages: &[TemplateMessage],
    opts: &RenderOptions<'_>,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    let effort = opts
        .reasoning_effort
        .or_else(|| {
            opts.extra_kwargs
                .and_then(|m| m.get("reasoning_effort"))
                .and_then(Value::as_str)
        })
        .unwrap_or_else(|| {
            if opts.enable_thinking == Some(false) {
                "low"
            } else {
                "xhigh"
            }
        });
    let strength = match effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    };
    let mut sys = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Reasoning strength: {strength}."),
    ];
    let mut rest = messages;
    if let Some(first) = messages.first()
        && matches!(first.role.as_str(), "system" | "developer")
        && !first.content.is_empty()
    {
        sys.insert(1, first.content.clone());
        rest = &messages[1..];
    }
    if let Some(tools) = opts.tools
        && !tools.is_empty()
    {
        sys.push(format!(
            "Tools: {}",
            serde_json::to_string(tools).unwrap_or_default()
        ));
    }
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys.join("\n\n"));
    out.push_str("<|eot|>");
    for m in rest {
        let body = &m.content;
        match m.role.as_str() {
            "user" | "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&m.role);
                out.push_str("<|message|>");
                out.push_str(body);
                out.push_str("<|eot|>");
            }
            "tool" => {
                let name = m.name.as_deref().unwrap_or("tool");
                out.push_str("<|start|>tool ");
                out.push_str(name);
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(name);
                out.push_str("\">\n");
                out.push_str(body);
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                if let Some(ref r) = m.reasoning_content
                    && !r.is_empty()
                {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(r);
                    out.push_str("<|eom|>");
                }
                if let Some(ref tcs) = m.tool_calls
                    && !tcs.is_empty()
                {
                    for (idx, tc) in tcs.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&tc.function.name);
                        out.push_str("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                        out.push_str(&tc.function.name);
                        out.push_str("\">\n");
                        if let Some(obj) = tc.function.arguments.as_object() {
                            for (k, v) in obj {
                                out.push_str("<atem:parameter name=\"");
                                out.push_str(k);
                                out.push_str("\">");
                                if let Some(s) = v.as_str() {
                                    out.push_str(s);
                                } else {
                                    out.push_str(&v.to_string());
                                }
                                out.push_str("</atem:parameter>\n");
                            }
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        out.push_str(if idx + 1 == tcs.len() {
                            "<|eot|>"
                        } else {
                            "<|eom|>"
                        });
                    }
                } else {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(body);
                    out.push_str("<|eot|>");
                }
            }
            _ => {}
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}
