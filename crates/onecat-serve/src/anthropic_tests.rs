// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Anthropic Messages API DTOs & response block conversion.

use serde_json::Value;

use crate::chat_template::{MediaPart, VIDEO_PLACEHOLDER};
use crate::parsers::{ParserFamily, parse_complete};

use super::*;

#[test]
fn test_anthropic_request_conversion_and_response_blocks() {
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "max_tokens": 512,
        "system": "You are a helpful agent.",
        "thinking": { "type": "enabled", "budget_tokens": 256 },
        "tools": [{
            "name": "get_weather",
            "description": "Lookup city weather",
            "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } }
        }],
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Check this: " },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AQIDBA==" } }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "call weather" },
                    { "type": "tool_use", "id": "call_1", "name": "get_weather", "input": { "city": "Paris" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "call_1", "content": "Sunny 21C" }
                ]
            }
        ]
    }))
    .unwrap();

    let tools_oa = anthropic_tools_to_openai(req.tools.as_deref().unwrap());
    assert_eq!(tools_oa[0]["function"]["name"], "get_weather");

    let msgs = anthropic_to_template_messages(req.system, req.messages);
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(msgs[1].images.len(), 1);
    assert_eq!(msgs[1].images[0].decoded_bytes, Some(4));
    assert_eq!(
        msgs[2].tool_calls.as_ref().unwrap()[0].function.name,
        "get_weather"
    );
    assert_eq!(msgs[3].role, "tool");
    assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

    let parsed = parse_complete(
        ParserFamily::Qwen,
        "<think>Need weather.</think>\n\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"London\"}}</tool_call>",
        false,
        true,
        true,
    );
    let resp = build_anthropic_response(
        "msg_1".to_string(),
        "qwen4".to_string(),
        FinishReason::Stop,
        parsed,
        25,
        15,
    );
    let val = serde_json::to_value(&resp).unwrap();
    assert_eq!(val["type"], "message");
    assert_eq!(val["stop_reason"], "tool_use");
    assert_eq!(val["content"][0]["type"], "thinking");
    assert_eq!(val["content"][1]["type"], "tool_use");
    assert_eq!(val["content"][1]["input"]["city"], "London");
}

#[test]
fn test_anthropic_tool_choice_named_any_and_disable_parallel_1byte_sse() {
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "max_tokens": 256,
        "tools": [{
            "name": "get_weather",
            "input_schema": {
                "type": "object",
                "properties": { "city": { "type": "string", "enum": ["Tokyo", "Paris"] } },
                "required": ["city"],
                "additionalProperties": false
            }
        }],
        "tool_choice": {
            "type": "tool",
            "name": "get_weather",
            "disable_parallel_tool_use": true
        },
        "messages": [{ "role": "user", "content": "Weather?" }]
    }))
    .unwrap();

    let tc = req.tool_choice.as_ref().unwrap();
    assert_eq!(tc.disable_parallel_tool_use, Some(true));
    let parsed_tc = parse_anthropic_tool_choice(&tc.kind, tc.name.as_deref()).unwrap();
    assert_eq!(parsed_tc, ToolChoice::Named("get_weather".to_string()));
    let oa_tools = anthropic_tools_to_openai(req.tools.as_deref().unwrap());
    let c = compile_tool_grammar(
        Some(&oa_tools),
        &parsed_tc,
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    let valid = concat!(
        "<tool_call>\n",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Tokyo\"}}\n",
        "</tool_call>",
    );
    assert!(c.validate(valid).is_ok());
    assert!(c.validate(&format!("{valid}\n{valid}")).is_err());

    let full = format!("<think>plan</think>\n\n{valid}");
    let mut driver = AnthropicStreamDriver::new(
        "msg_1b".to_string(),
        "qwen4".to_string(),
        10,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, true),
    );
    let mut events = driver.ensure_started();
    let chars: Vec<char> = full.chars().collect();
    for (i, ch) in chars.iter().enumerate() {
        let fr = (i + 1 == chars.len()).then_some(FinishReason::Stop);
        events.extend(driver.push_token(&ch.to_string(), fr, 10, i + 1));
    }
    let msg_delta: Value = serde_json::from_str(&events[events.len() - 2].1).unwrap();
    assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
}

#[test]
fn test_multimodal_video_url_and_pixel_bounds_across_all_three_apis() {
    use crate::openai_types::{ChatCompletionRequest, ChatMessage};
    use crate::responses::{ResponsesRequest, responses_input_to_messages};

    // 1. OpenAI Chat Completions: video_url + top-level & per-part min_pixels/max_pixels.
    let oa_req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "min_pixels": 4096,
        "max_pixels": 65536,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Watch:"},
                {"type": "video_url", "video_url": {
                    "frames": ["data:image/png;base64,AQIDBA==", "data:image/png;base64,BAUGBw=="],
                    "min_pixels": 1024,
                    "max_pixels": 16384
                }}
            ]
        }]
    }))
    .unwrap();
    assert_eq!(
        (oa_req.min_pixels, oa_req.max_pixels),
        (Some(4096), Some(65536))
    );
    let oa_msgs: Vec<_> = oa_req
        .messages
        .into_iter()
        .map(ChatMessage::into_template_message)
        .collect();
    assert!(vision_input::has_media(&oa_msgs));
    assert!(oa_msgs[0].content.contains(VIDEO_PLACEHOLDER));
    let oa_media = vision_input::collect_message_media(&oa_msgs);
    assert_eq!(oa_media.len(), 1);
    match &oa_media[0] {
        MediaPart::Video { frames, bounds } => {
            assert_eq!(frames.len(), 2);
            assert_eq!(bounds.min_pixels, Some(1024));
            assert_eq!(bounds.max_pixels, Some(16384));
        }
        MediaPart::Image { .. } | MediaPart::Audio(_) => panic!("expected video part"),
    }

    // 2. OpenAI Responses API: input_video + pixel bounds.
    let resp_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "min_pixels": 2048,
        "max_pixels": 32768,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Analyze clip"},
                {"type": "input_video", "video_url": {"urls": ["data:image/png;base64,AQIDBA=="]}, "max_pixels": 8192}
            ]
        }]
    }))
    .unwrap();
    assert_eq!(
        (resp_req.min_pixels, resp_req.max_pixels),
        (Some(2048), Some(32768))
    );
    let resp_msgs = responses_input_to_messages(None, resp_req.input);
    assert!(vision_input::has_media(&resp_msgs));
    assert!(resp_msgs[0].content.contains(VIDEO_PLACEHOLDER));
    let resp_media = vision_input::collect_message_media(&resp_msgs);
    match &resp_media[0] {
        MediaPart::Video { frames, bounds } => {
            assert_eq!(frames.len(), 1);
            assert_eq!(bounds.max_pixels, Some(8192));
        }
        MediaPart::Image { .. } | MediaPart::Audio(_) => panic!("expected video part"),
    }

    // 3. Anthropic Messages API: video block + pixel bounds.
    let anth_req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "max_tokens": 64,
        "min_pixels": 4096,
        "max_pixels": 65536,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe video"},
                {"type": "video", "frames": ["data:image/png;base64,AQIDBA==", "data:image/png;base64,BAUGBw=="], "min_pixels": 2048}
            ]
        }]
    }))
    .unwrap();
    assert_eq!(
        (anth_req.min_pixels, anth_req.max_pixels),
        (Some(4096), Some(65536))
    );
    let anth_msgs = anthropic_to_template_messages(None, anth_req.messages);
    assert!(vision_input::has_media(&anth_msgs));
    assert!(anth_msgs[0].content.contains(VIDEO_PLACEHOLDER));
    let anth_media = vision_input::collect_message_media(&anth_msgs);
    match &anth_media[0] {
        MediaPart::Video { frames, bounds } => {
            assert_eq!(frames.len(), 2);
            assert_eq!(bounds.min_pixels, Some(2048));
        }
        MediaPart::Image { .. } | MediaPart::Audio(_) => panic!("expected video part"),
    }
}

#[test]
fn test_anthropic_usage_cache_read_tokens_sync_and_sse() {
    let parsed = parse_complete(ParserFamily::Qwen, "Hello!", false, false, false);
    let resp = build_anthropic_response_with_cache(
        "msg_cache".to_string(),
        "qwen4".to_string(),
        FinishReason::Stop,
        parsed,
        1024,
        768,
        12,
    );
    let v = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["usage"]["input_tokens"], 256);
    assert_eq!(v["usage"]["cache_read_input_tokens"], 768);
    assert_eq!(v["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(v["usage"]["output_tokens"], 12);

    // Deferred message_start in SSE driver carries exact cache_read_input_tokens.
    let mut driver = AnthropicStreamDriver::new(
        "msg_cache_sse".to_string(),
        "qwen4".to_string(),
        1024,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let events = driver.push_token_with_cache("Hello!", Some(FinishReason::Stop), 1024, 768, 5);
    assert_eq!(events[0].0, "message_start");
    let start: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(start["message"]["usage"]["input_tokens"], 256);
    assert_eq!(start["message"]["usage"]["cache_read_input_tokens"], 768);
    let delta_ev = events.iter().find(|(k, _)| *k == "message_delta").unwrap();
    let delta: Value = serde_json::from_str(&delta_ev.1).unwrap();
    assert_eq!(delta["usage"]["input_tokens"], 256);
    assert_eq!(delta["usage"]["cache_read_input_tokens"], 768);
    assert_eq!(delta["usage"]["output_tokens"], 5);

    // Omitted max_tokens parses as None (resolved against remaining context).
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "messages": [{ "role": "user", "content": "hi" }]
    }))
    .unwrap();
    assert_eq!(req.max_tokens, None);
}

#[test]
fn test_anthropic_tool_error_document_and_stop_sequence() {
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "is_error": true, "content": "exit status 1"},
                    {"type": "document", "title": "notes.txt", "source": {"type": "text", "data": "line1"}}
                ]
            }
        ]
    }))
    .unwrap();
    let msgs = try_anthropic_to_template_messages(None, req.messages).unwrap();
    assert_eq!(msgs[0].role, "tool");
    assert!(msgs[0].content.starts_with("[TOOL ERROR]"));
    assert!(msgs[0].content.contains("exit status 1"));
    assert!(msgs[1].content.contains("notes.txt") && msgs[1].content.contains("line1"));

    // Binary PDF document returns clear 400 error instead of silent drop.
    let pdf_req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "messages": [{
            "role": "user",
            "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}]
        }]
    }))
    .unwrap();
    let err = try_anthropic_to_template_messages(None, pdf_req.messages).unwrap_err();
    assert!(err.contains("application/pdf"));

    // Stop sequence propagates stop_reason="stop_sequence" & stop_sequence string in sync & SSE.
    let parsed = parse_complete(ParserFamily::Qwen, "Hello", false, false, false);
    let resp = build_anthropic_response_with_stop(
        "msg_stop".to_string(),
        "qwen4".to_string(),
        FinishReason::Stop,
        Some("</end>".to_string()),
        parsed,
        64,
        0,
        4,
    );
    assert_eq!(resp.stop_reason, "stop_sequence");
    assert_eq!(resp.stop_sequence.as_deref(), Some("</end>"));

    let mut driver = AnthropicStreamDriver::new(
        "msg_stop_sse".to_string(),
        "qwen4".to_string(),
        64,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let evs = driver.push_token_with_stop("Hi", Some(FinishReason::Stop), Some("STOP!"), 64, 0, 2);
    let delta_ev = evs.iter().find(|(k, _)| *k == "message_delta").unwrap();
    let delta: Value = serde_json::from_str(&delta_ev.1).unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "STOP!");
}

#[test]
fn test_anthropic_effort_tool_name_resolution_and_null_stop_sequence() {
    // output_config.effort maps cleanly into (enable_thinking, reasoning_effort).
    assert_eq!(
        resolve_anthropic_thinking(None, Some("high")),
        (Some(true), Some("high".to_string()))
    );
    assert_eq!(
        resolve_anthropic_thinking(None, Some("off")),
        (Some(false), Some("off".to_string()))
    );
    assert_eq!(
        resolve_anthropic_thinking(
            Some(&AnthropicThinkingConfig {
                kind: "disabled".to_string(),
                budget_tokens: None,
            }),
            Some("high"),
        ),
        (Some(false), None)
    );

    // tool_result inherits resolved tool name from the prior assistant tool_use id.
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "gemma4",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "tu_weather", "name": "get_weather", "input": { "city": "Tokyo" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "tu_weather", "content": "Sunny" }
                ]
            }
        ]
    }))
    .unwrap();
    let msgs = try_anthropic_to_template_messages(None, req.messages).unwrap();
    assert_eq!(msgs[1].role, "tool");
    assert_eq!(msgs[1].tool_call_id.as_deref(), Some("tu_weather"));
    assert_eq!(msgs[1].name.as_deref(), Some("get_weather"));

    // Whenever stop_reason != "stop_sequence" (e.g. tool_use or max_tokens), stop_sequence MUST be None/null.
    let parsed_tool = parse_complete(
        ParserFamily::Qwen,
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>",
        false,
        false,
        true,
    );
    let resp_tool = build_anthropic_response_with_stop(
        "msg_tu".to_string(),
        "qwen4".to_string(),
        FinishReason::Stop,
        Some("</tool_call>".to_string()),
        parsed_tool,
        10,
        0,
        5,
    );
    assert_eq!(resp_tool.stop_reason, "tool_use");
    assert_eq!(resp_tool.stop_sequence, None);

    let parsed_len = parse_complete(ParserFamily::Qwen, "partial", false, false, false);
    let resp_len = build_anthropic_response_with_stop(
        "msg_len".to_string(),
        "qwen4".to_string(),
        FinishReason::Length,
        Some("STOP".to_string()),
        parsed_len,
        10,
        0,
        5,
    );
    assert_eq!(resp_len.stop_reason, "max_tokens");
    assert_eq!(resp_len.stop_sequence, None);

    let mut driver = AnthropicStreamDriver::new(
        "msg_tu_sse".to_string(),
        "qwen4".to_string(),
        10,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, true),
    );
    let evs = driver.push_token_with_stop(
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>",
        Some(FinishReason::Stop),
        Some("</tool_call>"),
        10,
        0,
        5,
    );
    let delta_ev = evs.iter().find(|(k, _)| *k == "message_delta").unwrap();
    let delta: Value = serde_json::from_str(&delta_ev.1).unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert!(delta["delta"]["stop_sequence"].is_null());
}

#[test]
fn test_deepseek_v41_and_v32_anthropic_stream_nonstream_and_tool_roundtrip() {
    use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily};
    use crate::grammar::{ToolChoice, ToolGrammarOptions, compile_tool_grammar};

    let req1: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "rsi-qwen",
        "max_tokens": 128,
        "system": "Only use tools.",
        "tools": [{
            "name": "Read",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"]
            }
        }],
        "messages": [
            {"role": "user", "content": "Read /tmp/app.txt and return BUILD_TAG."}
        ]
    }))
    .expect("turn1 req");
    let openai_tools = anthropic_tools_to_openai(req1.tools.as_deref().unwrap());

    // 1. DeepSeek-V4.1 template + forced grammar + non-streaming & streaming DSML Read roundtrip.
    let v41_renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let turn1_msgs = try_anthropic_to_template_messages(req1.system, req1.messages).expect("msgs");
    let turn1_prompt = v41_renderer.render(
        &turn1_msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            tools: Some(&openai_tools),
            ..RenderOptions::default()
        },
    );
    assert!(turn1_prompt.text.contains("## Tools"));
    assert!(turn1_prompt.text.contains("<｜DSML｜ calls>"));
    assert!(turn1_prompt.text.ends_with("<｜Assistant｜></think>"));
    assert!(!turn1_prompt.implicit_thinking);

    for choice in [ToolChoice::Required, ToolChoice::Named("Read".to_string())] {
        let g = compile_tool_grammar(
            Some(&openai_tools),
            &choice,
            ToolGrammarOptions {
                family: ParserFamily::DeepSeekV41,
                parallel_tool_calls: true,
                allow_optional_think: false,
            },
        )
        .expect("v41 forced grammar compiles");
        assert!(g.is_some());
    }

    let v41_raw = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Read\">\n<｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/app.txt</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let parsed_v41 = parse_complete(ParserFamily::DeepSeekV41, v41_raw, false, false, true);
    let resp_v41 = build_anthropic_response(
        "msg_ds41".to_string(),
        "rsi-qwen".to_string(),
        FinishReason::Stop,
        parsed_v41,
        120,
        24,
    );
    let resp_v41_val = serde_json::to_value(&resp_v41).unwrap();
    assert_eq!(resp_v41_val["stop_reason"], "tool_use");
    assert_eq!(resp_v41_val["content"].as_array().unwrap().len(), 1);
    assert_eq!(resp_v41_val["content"][0]["type"], "tool_use");
    assert_eq!(resp_v41_val["content"][0]["name"], "Read");
    assert_eq!(
        resp_v41_val["content"][0]["input"]["file_path"],
        "/tmp/app.txt"
    );

    // Streaming split across multi-byte fullwidth DSML delimiters.
    let mut sse_v41 = AnthropicStreamDriver::new(
        "msg_ds41_sse".to_string(),
        "rsi-qwen".to_string(),
        120,
        OutputStreamParser::new(ParserFamily::DeepSeekV41, false, false, true),
    );
    let mut all_evs = Vec::new();
    let chars: Vec<String> = v41_raw.chars().map(|c| c.to_string()).collect();
    for (i, ch) in chars.iter().enumerate() {
        let fin = (i + 1 == chars.len()).then_some(FinishReason::Stop);
        all_evs.extend(sse_v41.push_token(ch, fin, 120, i + 1));
    }
    let has_read_start = all_evs.iter().any(|(k, v)| {
        *k == "content_block_start"
            && v.contains("\"type\":\"tool_use\"")
            && v.contains("\"name\":\"Read\"")
    });
    let has_tool_use_stop = all_evs
        .iter()
        .any(|(k, v)| *k == "message_delta" && v.contains("\"stop_reason\":\"tool_use\""));
    assert!(has_read_start, "v41 SSE missing Read tool_use start");
    assert!(has_tool_use_stop, "v41 SSE missing stop_reason=tool_use");

    // Turn 2 tool_result feedback roundtrip renders `<tool_result>BUILD_TAG=NEBULA-904217</tool_result>`.
    let req2: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "rsi-qwen",
        "max_tokens": 128,
        "system": "Only use tools.",
        "messages": [
            {"role": "user", "content": "Read /tmp/app.txt and return BUILD_TAG."},
            {"role": "assistant", "content": [{
                "type": "tool_use",
                "id": "call_read_1",
                "name": "Read",
                "input": {"file_path": "/tmp/app.txt"}
            }]},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "call_read_1",
                "content": "BUILD_TAG=NEBULA-904217"
            }]}
        ]
    }))
    .expect("turn2 req");
    let turn2_msgs = try_anthropic_to_template_messages(req2.system, req2.messages).expect("msgs");
    let turn2_prompt = v41_renderer.render(
        &turn2_msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            tools: Some(&openai_tools),
            ..RenderOptions::default()
        },
    );
    assert!(
        turn2_prompt
            .text
            .contains("<｜DSML｜ invoke name=\"Read\">\n<｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/app.txt</｜DSML｜ parameter>")
    );
    assert!(turn2_prompt.text.contains(
        "<｜User｜><tool_result>BUILD_TAG=NEBULA-904217</tool_result><｜Assistant｜></think>"
    ));

    // 2. DeepSeek-V3.2 non-streaming DSML Read parse & forced grammar alignment.
    let v32_raw = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"Read\">\n<｜DSML｜parameter name=\"file_path\" string=\"true\">/tmp/app.txt</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    let parsed_v32 = parse_complete(ParserFamily::DeepSeekV32, v32_raw, false, false, true);
    let resp_v32 = build_anthropic_response(
        "msg_ds32".to_string(),
        "rsi-qwen".to_string(),
        FinishReason::Stop,
        parsed_v32,
        100,
        20,
    );
    let resp_v32_val = serde_json::to_value(&resp_v32).unwrap();
    assert_eq!(resp_v32_val["stop_reason"], "tool_use");
    assert_eq!(resp_v32_val["content"][0]["name"], "Read");
    assert_eq!(
        resp_v32_val["content"][0]["input"]["file_path"],
        "/tmp/app.txt"
    );
}

#[test]
fn test_rsi0022_count_tokens_shares_exact_prompt_builder_with_messages() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};
    use crate::status::AnthropicCountTokensRequest;

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::QwenChatMl);

    // 1. Wordy JSON schema + thinking disabled + system prompt + min/max pixels match bit-for-bit.
    let wordy_desc = "Lookup code. ".to_string() + &"item ".repeat(120);
    let shared_payload = json!({
        "model": "rsi-qwen",
        "system": "Group labels: apple apple",
        "messages": [{"role": "user", "content": "Give me the ticket as JSON."}],
        "thinking": {"type": "disabled"},
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "ticket": {
                            "type": "string",
                            "enum": ["EAGLE-5733"],
                            "description": wordy_desc
                        }
                    },
                    "required": ["ticket"],
                    "additionalProperties": false
                },
                "strict": true
            }
        },
        "min_pixels": 4096,
        "max_pixels": 65536
    });
    let msg_req: AnthropicMessagesRequest = serde_json::from_value(shared_payload.clone()).unwrap();
    let cnt_req: AnthropicCountTokensRequest = serde_json::from_value(shared_payload).unwrap();

    let p_msg = prepare_anthropic_prompt(
        &renderer,
        ParserFamily::Qwen,
        AnthropicPromptInput {
            messages: msg_req.messages,
            system: msg_req.system,
            tools: msg_req.tools,
            tool_choice: msg_req.tool_choice,
            parallel_tool_calls: msg_req.parallel_tool_calls,
            thinking: msg_req.thinking,
            output_config: msg_req.output_config,
            chat_template_kwargs: msg_req.chat_template_kwargs,
            min_pixels: msg_req.min_pixels,
            max_pixels: msg_req.max_pixels,
        },
    )
    .unwrap();
    let p_cnt = prepare_anthropic_prompt(&renderer, ParserFamily::Qwen, cnt_req.into()).unwrap();
    assert_eq!(p_msg.rendered.text, p_cnt.rendered.text);
    assert!(p_cnt.rendered.text.contains("EAGLE-5733"));
    assert_eq!(p_cnt.request_bounds.min_pixels, Some(4096));
    assert_eq!(p_cnt.request_bounds.max_pixels, Some(65536));

    // 2. Named tool_choice & disable_parallel_tool_use preserve shared prefix with auto while
    //    compiling strict tool grammar and matching count_tokens bit-for-bit.
    let tool_payload = json!({
        "model": "rsi-qwen",
        "messages": [{"role": "user", "content": "Lookup Paris."}],
        "tools": [{"name": "Lookup", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "tool", "name": "Lookup", "disable_parallel_tool_use": true}
    });
    let auto_payload = json!({
        "model": "rsi-qwen",
        "messages": [{"role": "user", "content": "Lookup Paris."}],
        "tools": [{"name": "Lookup", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto"}
    });
    let tc_cnt: AnthropicCountTokensRequest = serde_json::from_value(tool_payload).unwrap();
    let auto_cnt: AnthropicCountTokensRequest = serde_json::from_value(auto_payload).unwrap();
    let p_tc = prepare_anthropic_prompt(&renderer, ParserFamily::Qwen, tc_cnt.into()).unwrap();
    let p_auto = prepare_anthropic_prompt(&renderer, ParserFamily::Qwen, auto_cnt.into()).unwrap();
    assert!(p_tc.rendered.text.contains("Lookup"));
    assert_eq!(p_tc.rendered.text, p_auto.rendered.text);
    assert!(p_tc.tool_constraint.is_some());
    assert!(!p_tc.parallel_tool_calls);

    // 3. Invalid schema, unknown tool_choice, and orphan tool_use_id all fail closed.
    for bad in [
        json!({
            "model": "rsi-qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": "not-an-object"}}
        }),
        json!({
            "model": "rsi-qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "Lookup", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "NonExistent"}
        }),
        json!({
            "model": "rsi-qwen",
            "messages": [
                {"role": "user", "content": "Lookup Paris and Tokyo."},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "c1", "name": "Lookup", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "c2", "name": "Lookup", "input": {"city": "Tokyo"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c2", "content": "COPPER"},
                    {"type": "tool_result", "tool_use_id": "c_unknown", "content": "MANGO"},
                    {"type": "tool_result", "tool_use_id": "c1", "content": "VIOLET"}
                ]}
            ]
        }),
    ] {
        let req: AnthropicCountTokensRequest = serde_json::from_value(bad).unwrap();
        assert!(prepare_anthropic_prompt(&renderer, ParserFamily::Qwen, req.into()).is_err());
    }
}

#[test]
fn test_rsi0026_anthropic_rejects_malformed_text_blocks_and_preserves_valid() {
    let bad_blocks = [
        json!([{"type": "text", "text": "SUN"}, {"type": "text"}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "text", "text": null}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "text", "text": 42}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "text", "text": {"k": "FROST"}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "text", "text": ["FROST"]}]),
        json!([{"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": null}]}]),
    ];
    for bad in bad_blocks {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "stream": true,
            "messages": [{"role": "user", "content": bad}]
        }))
        .unwrap();
        assert!(try_anthropic_to_template_messages(req.system, req.messages).is_err());
    }

    // Malformed system text block also fails closed.
    let bad_sys: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "system": [{"type": "text", "text": null}],
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert!(try_anthropic_to_template_messages(bad_sys.system, bad_sys.messages).is_err());

    // Valid empty string text block and text-free tool_use/tool_result succeed.
    let ok: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": ""}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Lookup", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]}
        ]
    }))
    .unwrap();
    let msgs = try_anthropic_to_template_messages(ok.system, ok.messages).unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].role, "user");
    assert_eq!(msgs[0].content, "");
    assert_eq!(msgs[1].role, "assistant");
    assert_eq!(msgs[2].role, "tool");
}
