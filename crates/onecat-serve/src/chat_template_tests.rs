// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for Jinja2 chat template rendering, implicit-thinking detection,
// DeepSeek-V4.1 DSML history formatting, and Qwen4 media-order alignment.

use serde_json::json;

use super::*;
use crate::vision_input::collect_message_media_ordered;

#[test]
fn test_jinja2_custom_template_with_tools_and_thinking() {
    let tpl = "{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}{% if tools %}[TOOLS:{{ tools | length }}]{% endif %}{% if add_generation_prompt %}[AST]{% if enable_thinking %}<think>\n{% endif %}{% endif %}";
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(tpl),
        "<BOS>",
        "<EOS>",
        TemplateFamily::QwenChatMl,
    );
    assert!(renderer.has_hf_template());

    let msgs = vec![TemplateMessage::simple("user", "What is the weather?")];
    let tools = vec![json!({"type": "function", "function": {"name": "get_weather"}})];
    let rendered = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: None,
            tools: Some(&tools),
            extra_kwargs: None,
        },
    );
    assert_eq!(
        rendered.text,
        "<BOS>[user]What is the weather?[TOOLS:1][AST]<think>\n"
    );
    assert!(rendered.implicit_thinking);
}

#[test]
fn test_builtin_qwen_fallback_and_tools() {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some("{{ undefined_fn() }}"),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let msgs = vec![
        TemplateMessage::simple("system", "Be brief."),
        TemplateMessage::simple("user", "Hi"),
    ];
    let tools = vec![json!({"type": "function", "function": {"name": "ping"}})];
    let out = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: None,
            tools: Some(&tools),
            extra_kwargs: None,
        },
    );
    assert!(out.text.contains("<|im_start|>system\nBe brief."));
    assert!(out.text.contains("# Tools"));
    assert!(out.text.contains("<tools>"));
    assert!(out.text.contains("\"ping\""));
    assert!(
        out.text
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    );
    assert!(!out.implicit_thinking);
}

#[test]
fn test_builtin_deepseek_v41_and_multimodal_extract() {
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let raw_content = json!([
        {"type": "text", "text": "Describe: "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0="}}
    ]);
    let (text, images) = extract_content_and_images(Some(&raw_content));
    assert_eq!(images.len(), 1);
    assert_eq!(images[0].media_type.as_deref(), Some("image/png"));
    assert_eq!(images[0].decoded_bytes, Some(5));
    assert!(text.contains("Describe: "));

    let mut msg = TemplateMessage::simple("user", text);
    msg.images = images;
    let out = renderer.render(
        &[msg],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: None,
            tools: None,
            extra_kwargs: None,
        },
    );
    assert!(out.text.starts_with("<｜begin▁of▁sentence｜>"));
    assert!(out.text.contains("Reasoning Effort: 75"));
    assert!(out.text.ends_with("<｜Assistant｜><think>"));
    assert!(out.implicit_thinking);
    assert_eq!(out.image_count, 1);
}

#[test]
fn test_deepseek_v41_renders_reasoning_dsml_tool_calls_consecutive_tools_and_system() {
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"]
            }
        }
    })];
    let mut asst = TemplateMessage::simple("assistant", "Checking both.");
    asst.reasoning_content = Some("Need weather and time.".to_string());
    asst.tool_calls = Some(vec![
        TemplateToolCall {
            id: "c1".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo", "days": 2}),
            },
        },
        TemplateToolCall {
            id: "c2".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "get_time".to_string(),
                arguments: Value::String(r#"{"tz":"UTC"}"#.to_string()),
            },
        },
    ]);
    let mut tool2 = TemplateMessage::simple("tool", "12:00 UTC");
    tool2.tool_call_id = Some("c2".to_string());
    let mut tool1 = TemplateMessage::simple("tool", "Sunny 22C");
    tool1.tool_call_id = Some("c1".to_string());
    let msgs = vec![
        TemplateMessage::simple("system", "Primary rules."),
        TemplateMessage::simple("user", "Status?"),
        TemplateMessage::simple("system", "Extra policy."),
        asst,
        // Intentionally out-of-order tool results: must reorder to match assistant tool_calls (`c1` before `c2`).
        tool2,
        tool1,
    ];
    let out_chat = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            tools: Some(&tools),
            ..RenderOptions::default()
        },
    );
    assert!(out_chat.text.contains("<｜System｜>Primary rules."));
    assert!(out_chat.text.contains("## Tools"));
    assert!(out_chat.text.contains("<｜DSML｜ calls>"));
    assert!(out_chat.text.contains("### Available Tool Schemas"));
    assert!(out_chat.text.contains("\"name\":\"get_weather\""));
    assert!(out_chat.text.contains("<｜System｜>Extra policy."));
    assert!(!out_chat.text.contains("<｜User｜>Extra policy."));
    assert!(
        out_chat
            .text
            .contains("<｜Assistant｜></think>Checking both.\n\n<｜DSML｜ calls>\n")
    );
    assert!(
        out_chat
            .text
            .contains("<｜DSML｜ invoke name=\"get_weather\">")
    );
    assert!(
        out_chat.text.contains(
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>"
        )
    );
    assert!(
        out_chat
            .text
            .contains("<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>")
    );
    assert!(out_chat.text.contains(
        "<｜DSML｜ invoke name=\"get_time\">\n<｜DSML｜ parameter name=\"tz\" string=\"true\">UTC</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
    ));
    // Consecutive tool results must reorder (`c1` before `c2`) and coalesce inside one `<｜User｜>` with `<tool_result>`.
    assert!(out_chat.text.contains(
        "<｜User｜><tool_result>Sunny 22C</tool_result>\n\n<tool_result>12:00 UTC</tool_result><｜Assistant｜></think>"
    ));
    assert!(!out_chat.implicit_thinking);

    // Thinking mode preserves reasoning across tool turns and emits `Reasoning Effort` + `<think>`.
    let out_think = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some("max"),
            tools: Some(&tools),
            ..RenderOptions::default()
        },
    );
    assert!(out_think.text.contains("Reasoning Effort: 100"));
    assert!(
        out_think
            .text
            .contains("<｜Assistant｜><think>Need weather and time.</think>Checking both.")
    );
    assert!(out_think.text.ends_with("<｜Assistant｜><think>"));
    assert!(out_think.implicit_thinking);
}

#[test]
fn test_deepseek_v32_template_and_family_priority_over_alias() {
    // Known architectures must NEVER be hijacked by `--served-name`.
    assert_eq!(
        TemplateFamily::detect("qwen35_dense", "deepseek-flash"),
        TemplateFamily::QwenChatMl
    );
    assert_eq!(
        TemplateFamily::detect("qwen35_dense", "deepseek-v4.1"),
        TemplateFamily::QwenChatMl
    );
    assert_eq!(
        TemplateFamily::detect("qwen4_moe", "deepseek-flash"),
        TemplateFamily::Qwen4
    );
    assert_eq!(
        TemplateFamily::detect("deepseek_v41", "rsi-qwen"),
        TemplateFamily::DeepSeekV41
    );
    assert_eq!(
        TemplateFamily::detect("deepseek_v32", "rsi-qwen"),
        TemplateFamily::DeepSeekV32
    );
    assert_eq!(
        TemplateFamily::detect("gemma4", "deepseek-flash"),
        TemplateFamily::Gemma4
    );
    assert_eq!(
        TemplateFamily::detect("inkling2", "deepseek-flash"),
        TemplateFamily::Inkling2
    );
    assert_eq!(
        TemplateFamily::detect("llama", "deepseek-flash"),
        TemplateFamily::Llama3
    );
    // Unknown architecture falls back cleanly to alias.
    assert_eq!(
        TemplateFamily::detect("", "deepseek-v4.1"),
        TemplateFamily::DeepSeekV41
    );
    assert_eq!(
        TemplateFamily::detect("unknown", "deepseek-flash"),
        TemplateFamily::DeepSeekV32
    );

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV32);
    let tools = vec![json!({"type": "function", "function": {"name": "Read"}})];
    let msgs = vec![
        TemplateMessage::simple("user", "Read /tmp/app.txt"),
        TemplateMessage::simple("tool", "BUILD_TAG=NEBULA-123456"),
    ];
    let out = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            tools: Some(&tools),
            ..RenderOptions::default()
        },
    );
    assert!(out.text.contains("<｜DSML｜function_calls>"));
    assert!(out.text.contains(
        "<｜DSML｜function_results><｜DSML｜result>BUILD_TAG=NEBULA-123456</｜DSML｜result></｜DSML｜function_results>"
    ));
    assert!(out.text.ends_with("<｜Assistant｜></think>"));
    assert!(!out.implicit_thinking);
}

#[test]
fn test_detect_implicit_thinking_anchors_and_llama3() {
    // No assistant generation anchor at all -> must NOT falsely scan user text.
    assert!(!detect_implicit_thinking(
        "User prompt talking about <think> tags in Markdown.\nAnswer: "
    ));
    // Llama 3 anchor with user quoting `<|im_start|>assistant\n<think>`: max anchor wins -> false.
    assert!(!detect_implicit_thinking(
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n\
         Quote: <|im_start|>assistant\n<think><|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    ));
    // Llama 3 anchor followed by an open `<think>` (with content/space) -> true.
    assert!(detect_implicit_thinking(
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n<think>\nStep 1"
    ));
    // Gemma 4 anchor after quoted ChatML `<|im_start|>assistant\n<think>` -> false.
    assert!(!detect_implicit_thinking(
        "<bos><|turn>user\nExample: <|im_start|>assistant\n<think><turn|>\n<|turn>model\n"
    ));
    // Inkling-2 closed thinking after `<|message_model|>` -> false; open -> true.
    assert!(!detect_implicit_thinking(
        "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>"
    ));
    assert!(detect_implicit_thinking(
        "<|message_model|><|content_thinking|>plan "
    ));
}

#[test]
fn test_qwen4_implicit_think_detection_and_fallback() {
    // Prompt ending with `<think>\n` enables implicit thinking.
    assert!(detect_implicit_thinking(
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ));
    // Explicit `<think>` in user text must NOT trigger implicit thinking when closed/absent in assistant turn.
    assert!(!detect_implicit_thinking(
        "<|im_start|>user\nExplain <think> tag<|im_end|>\n<|im_start|>assistant\n"
    ));
    // HF template containing `<think>` that falls back to built-in QwenChatMl preserves default `<think>\n`.
    let renderer = ChatTemplateRenderer::from_template_str(
        Some("{{ unsupported_python_fn() }}<think>\n"),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let rendered = renderer.render(
        &[TemplateMessage::simple("user", "2+2?")],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            tools: None,
            extra_kwargs: None,
        },
    );
    assert!(rendered.text.trim_end().ends_with("<think>"));
    assert!(rendered.implicit_thinking);
}

#[test]
fn test_qwen4_official_chat_encoder_parity() {
    assert_eq!(
        TemplateFamily::detect("qwen4_moe", "qwen4"),
        TemplateFamily::Qwen4
    );
    assert_eq!(
        TemplateFamily::detect("qwen3_moe", "qwen3.8-27b"),
        TemplateFamily::QwenChatMl
    );
    let renderer = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4);
    let hi = vec![TemplateMessage::simple("user", "Hi")];

    let on = renderer.render(
        &hi,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            ..RenderOptions::default()
        },
    );
    assert_eq!(
        on.text,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert!(on.implicit_thinking);

    let off = renderer.render(
        &hi,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        },
    );
    assert_eq!(
        off.text,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    assert!(!off.implicit_thinking);

    let low = renderer.render(
        &[
            TemplateMessage::simple("developer", "Be concise."),
            TemplateMessage::simple("user", "Hi"),
        ],
        &RenderOptions {
            add_generation_prompt: true,
            reasoning_effort: Some("low"),
            ..RenderOptions::default()
        },
    );
    assert_eq!(
        low.text,
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert!(low.implicit_thinking);

    let tools = vec![json!({"type": "function", "function": {"name": "get_weather"}})];
    let mut asst = TemplateMessage::simple("assistant", "");
    asst.reasoning_content = Some("Let me check.".to_string());
    asst.tool_calls = Some(vec![TemplateToolCall {
        id: "c1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "get_weather".to_string(),
            arguments: Value::String(r#"{"city":"Tokyo"}"#.to_string()),
        },
    }]);
    let mut tool_msg = TemplateMessage::simple("tool", "Sunny 22C");
    tool_msg.tool_call_id = Some("c1".to_string());
    let multi = renderer.render(
        &[TemplateMessage::simple("user", "Weather?"), asst, tool_msg],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            tools: Some(&tools),
            ..RenderOptions::default()
        },
    );
    assert!(
        multi
            .text
            .contains("Reasoning effort is set to high.\n\n# Tools\n\n")
    );
    assert!(multi.text.contains("<|im_start|>assistant\n<think>Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call><|im_end|>\n"));
    assert!(
        multi
            .text
            .contains("<|im_start|>tool\nSunny 22C\n<|im_end|>\n<|im_start|>assistant\n<think>")
    );
}

#[test]
fn test_qwen4_reordered_tool_media_matches_rendered_placeholder_order() {
    let renderer = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4);
    let mut asst = TemplateMessage::simple("assistant", "");
    asst.tool_calls = Some(vec![
        TemplateToolCall {
            id: "call_first".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "screenshot".to_string(),
                arguments: json!({"id": 1}),
            },
        },
        TemplateToolCall {
            id: "call_second".to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "screenshot".to_string(),
                arguments: json!({"id": 2}),
            },
        },
    ]);
    // Client sends tool responses out of order: `call_second` before `call_first`.
    let mut tool_b = TemplateMessage::simple("tool", format!("B:{VISION_PLACEHOLDER}"));
    tool_b.tool_call_id = Some("call_second".to_string());
    tool_b.media.push(MediaPart::Image {
        part: parse_image_url("https://example.com/b.png"),
        bounds: VisionPixelBounds::default(),
    });
    let mut tool_a = TemplateMessage::simple("tool", format!("A:{VISION_PLACEHOLDER}"));
    tool_a.tool_call_id = Some("call_first".to_string());
    tool_a.media.push(MediaPart::Image {
        part: parse_image_url("https://example.com/a.png"),
        bounds: VisionPixelBounds::default(),
    });

    let msgs = vec![
        TemplateMessage::simple("user", "Compare both"),
        asst,
        tool_b,
        tool_a,
    ];
    let rendered = renderer.render(&msgs, &RenderOptions::default());
    let pos_a = rendered.text.find("A:").expect("A rendered");
    let pos_b = rendered.text.find("B:").expect("B rendered");
    assert!(
        pos_a < pos_b,
        "Qwen4 must emit call_first before call_second"
    );
    assert_eq!(rendered.message_order.as_deref(), Some(&[0, 1, 3, 2][..]));

    let media = collect_message_media_ordered(&msgs, rendered.message_order.as_deref());
    assert_eq!(media.len(), 2);
    match (&media[0], &media[1]) {
        (MediaPart::Image { part: p0, .. }, MediaPart::Image { part: p1, .. }) => {
            assert_eq!(p0.url.as_deref(), Some("https://example.com/a.png"));
            assert_eq!(p1.url.as_deref(), Some("https://example.com/b.png"));
        }
        other => panic!("expected two ordered images, got {other:?}"),
    }
}

#[test]
fn test_builtin_gemma4_template_fallback() {
    assert_eq!(
        TemplateFamily::detect("gemma4", "gemma-4-E2B-it"),
        TemplateFamily::Gemma4
    );
    let renderer = ChatTemplateRenderer::from_template_str(
        Some("{{ unsupported_namespace() }}"),
        "<bos>",
        "<eos>",
        TemplateFamily::Gemma4,
    );
    let out = renderer.render(
        &[TemplateMessage::simple("user", "What is 15 * 14?")],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: None,
            tools: None,
            extra_kwargs: None,
        },
    );
    assert!(
        out.text
            .starts_with("<bos><|turn>system\n<|think|>\n<turn|>\n")
    );
    assert!(out.text.contains("<|turn>user\nWhat is 15 * 14?<turn|>\n"));
    assert!(out.text.ends_with("<|turn>model\n"));
    assert!(!out.implicit_thinking);
}

#[test]
fn hf_generation_spans_preserve_literals_and_request_local_values() {
    let tpl = r#"{{ "{% generation %}" }}: {%- generation -%}
        {{ messages[0].content }}:{{ reasoning_effort }}
    {%- endgeneration -%}!"#;
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "", "", TemplateFamily::Inkling2);
    assert!(renderer.has_hf_template());
    for (text, enabled, expected) in [("first", false, "none"), ("second", true, "high")] {
        let rendered = renderer.render(
            &[TemplateMessage::simple("user", text)],
            &RenderOptions {
                enable_thinking: Some(enabled),
                reasoning_effort: Some("high"),
                ..Default::default()
            },
        );
        assert_eq!(
            rendered.text,
            format!("{{% generation %}}:{text}:{expected}!")
        );
    }
    let bad = ChatTemplateRenderer::from_template_str(
        Some("{% generation %}broken"),
        "",
        "",
        TemplateFamily::Inkling2,
    );
    assert!(!bad.has_hf_template());
}

#[test]
fn rsi0077_flash_next_official_jinja_renders_natively_without_qwen4_fallback() {
    // Representative Flash-Next / Qwen3.8 official Jinja2 template exercising:
    // `namespace(...)`, `macro`, `messages[::-1]`, `.startswith()`/`.endswith()`,
    // `tool_call.arguments|items`, `loop.previtem`/`loop.nextitem`, and `enable_thinking=false`.
    let flash_next_tpl = r#"{%- macro render_content(content) -%}
{%- if content is string -%}{{- content -}}{%- else -%}{{- '' -}}{%- endif -%}
{%- endmacro -%}
{%- set reasoning_instructions = '' -%}
{%- if enable_thinking is undefined or enable_thinking is true -%}
    {%- set resolved = reasoning_effort|default('xhigh') -%}
    {%- if resolved == 'xhigh' -%}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh.' -%}
    {%- endif -%}
{%- endif -%}
{%- if messages[0].role == 'system' -%}
    {%- set sys = render_content(messages[0].content)|trim -%}
    {{- '<|im_start|>system\n' + (reasoning_instructions + '\n\n' if reasoning_instructions else '') + sys + '<|im_end|>\n' -}}
{%- elif reasoning_instructions -%}
    {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' -}}
{%- endif -%}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) -%}
{%- for message in messages[::-1] -%}
    {%- set index = (messages|length - 1) - loop.index0 -%}
    {%- if ns.multi_step_tool and message.role == "user" -%}
        {%- set content = render_content(message.content)|trim -%}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) -%}
            {%- set ns.multi_step_tool = false -%}
            {%- set ns.last_query_index = index -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- for message in messages -%}
    {%- set content = render_content(message.content)|trim -%}
    {%- if message.role == "user" -%}
        {{- '<|im_start|>user\n' + content + '<|im_end|>\n' -}}
    {%- elif message.role == "assistant" -%}
        {{- '<|im_start|>assistant\n<think>\n' + (message.reasoning_content|default('')|trim) + '\n</think>\n\n' + content -}}
        {%- if message.tool_calls -%}
            {%- for tc in message.tool_calls -%}
                {%- set fn = tc.function -%}
                {{- '<tool_call>\n<function=' + fn.name + '>\n' -}}
                {%- for k, v in fn.arguments|items -%}
                    {{- '<parameter=' + k + '>\n' + (v|string) + '\n</parameter>\n' -}}
                {%- endfor -%}
                {{- '</function>\n</tool_call>' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- elif message.role == "tool" -%}
        {%- if loop.previtem and loop.previtem.role != "tool" -%}{{- '<|im_start|>user' -}}{%- endif -%}
        {{- '\n<tool_response>\n' + content + '\n</tool_response>' -}}
        {%- if loop.last or loop.nextitem.role != "tool" -%}{{- '<|im_end|>\n' -}}{%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}
        {{- '<think>\n\n</think>\n\n' -}}
    {%- else -%}
        {{- '<think>\n' -}}
    {%- endif -%}
{%- endif -%}"#;

    let renderer = ChatTemplateRenderer::from_template_str(
        Some(flash_next_tpl),
        "",
        "<|im_end|>",
        TemplateFamily::Qwen4,
    );
    assert!(renderer.has_hf_template());

    let msgs = vec![TemplateMessage::simple("user", "仅原样输出代号 青桐QJ72")];
    let off = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        },
    );
    // Must render official Flash-Next prompt verbatim (NOT Qwen4 fallback's
    // `Reasoning effort is set to off.` + `<think></think>` missing `\n\n`).
    assert_eq!(
        off.text,
        "<|im_start|>user\n仅原样输出代号 青桐QJ72<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert!(!off.text.contains("Reasoning effort is set to off."));
    assert!(!off.implicit_thinking);

    let on = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            ..RenderOptions::default()
        },
    );
    assert!(
        on.text
            .starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n")
    );
    assert!(on.text.ends_with("<|im_start|>assistant\n<think>\n"));
    assert!(on.implicit_thinking);

    // Multi-turn tool call + tool response renders cleanly via `pycompat` + `|items`.
    let mut asst = TemplateMessage::simple("assistant", "");
    asst.reasoning_content = Some("Lookup".to_string());
    asst.tool_calls = Some(vec![TemplateToolCall {
        id: "c1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "lookup".to_string(),
            arguments: json!({"key": "QJ72"}),
        },
    }]);
    let tool = TemplateMessage::simple("tool", "ok");
    let multi = renderer.render(
        &[TemplateMessage::simple("user", "Go"), asst, tool],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        },
    );
    assert!(multi.text.contains("<parameter=key>\nQJ72\n</parameter>\n"));
    assert!(
        multi
            .text
            .contains("<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n")
    );
    assert!(
        multi
            .text
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    );
}

#[test]
fn pycompat_methods_handle_str_and_map_and_reject_unknown_methods() {
    let tpl = "{{ s.strip() }}|{{ s.lstrip(' ').rstrip('!') }}|{{ s.startswith(('  he', 'no')) }}|{{ s.endswith('ld!') }}|{{ 'a,b,c'.split(',', 1)|join(';') }}|{{ 'foo bar'.replace('bar', 'baz') }}|{{ 'Hi'.lower() }}|{{ 'Hi'.upper() }}|{{ 'ababa'.find('ba') }}|{{ 'ababa'.rfind('ba') }}|{{ d.get('k', 'def') }}|{{ d.get('missing', 'fallback') }}";
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "", "", TemplateFamily::QwenChatMl);
    let mut extra = Map::new();
    extra.insert("s".to_string(), json!("  hello world!"));
    extra.insert("d".to_string(), json!({"k": "v"}));
    let out = renderer.render(
        &[TemplateMessage::simple("user", "x")],
        &RenderOptions {
            extra_kwargs: Some(&extra),
            ..RenderOptions::default()
        },
    );
    assert_eq!(
        out.text,
        "hello world!|hello world|True|True|a;b,c|foo baz|hi|HI|1|3|v|fallback"
    );

    // Unknown method must still error & fall back cleanly (never silently swallow).
    let bad_method = ChatTemplateRenderer::from_template_str(
        Some("{{ messages[0].content.nonexistent_py_method() }}"),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let fb = bad_method.render(
        &[TemplateMessage::simple("user", "ping")],
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        },
    );
    assert!(fb.text.contains("<|im_start|>user\nping<|im_end|>\n"));
}

#[test]
fn mistral5_hf_template_maps_enable_thinking_false_to_reasoning_effort_none() {
    let tpl = "{% if reasoning_effort %}EFF={{ reasoning_effort }}{% else %}EFF=unset{% endif %}|{% for m in messages %}{{ m.content }}{% endfor %}";
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(tpl), "<s>", "</s>", TemplateFamily::Mistral5);
    assert!(renderer.has_hf_template());

    let msgs = vec![TemplateMessage::simple("user", "hello")];
    let disabled = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: None,
            tools: None,
            extra_kwargs: None,
        },
    );
    assert_eq!(disabled.text, "EFF=none|hello");

    // Also overrides an explicit effort when `enable_thinking: false` is set (matches Inkling2).
    let overridden = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: Some("high"),
            tools: None,
            extra_kwargs: None,
        },
    );
    assert_eq!(overridden.text, "EFF=none|hello");

    // Preserves explicit `reasoning_effort` when thinking is enabled or unset.
    let enabled = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some("low"),
            tools: None,
            extra_kwargs: None,
        },
    );
    assert_eq!(enabled.text, "EFF=low|hello");
}
