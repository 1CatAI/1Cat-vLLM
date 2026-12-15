// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — 1-Byte & Random-Chunk UTF-8/Tag Streaming Regression Suite
// across OpenAI Chat Completions, Anthropic Messages & OpenAI Responses for all tool families.

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use crate::anthropic::AnthropicStreamDriver;
use crate::openai::ChatSseDriver;
use crate::responses::ResponsesStreamDriver;

use super::{OutputStreamParser, ParserFamily, parse_complete};

#[derive(Debug, PartialEq)]
struct StreamSummary {
    reasoning: String,
    content: String,
    tool_calls: Vec<(String, Value)>,
    stop_reason: String,
}

/// Feeds raw UTF-8 bytes 1 byte at a time, yielding each completed UTF-8 character slice
/// (splitting every ASCII tag character individually while keeping multi-byte UTF-8 valid).
fn split_1byte_utf8_stream(input: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut pending = Vec::with_capacity(4);
    for &b in input.as_bytes() {
        pending.push(b);
        if let Ok(s) = std::str::from_utf8(&pending) {
            chunks.push(s.to_string());
            pending.clear();
        }
    }
    assert!(pending.is_empty(), "input must be valid UTF-8");
    chunks
}

/// Deterministic xorshift64 random chunk splitter at arbitrary UTF-8 char boundaries (`1..=7` chars).
fn split_random_utf8_chunks(input: &str, mut seed: u64) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let step = ((seed as usize) % 7) + 1;
        let end = (i + step).min(chars.len());
        chunks.push(chars[i..end].iter().collect());
        i = end;
    }
    chunks
}

fn run_openai_chat_sse(
    family: ParserFamily,
    implicit_thinking: bool,
    chunks: &[String],
) -> StreamSummary {
    let parser = OutputStreamParser::new(family, implicit_thinking, true, true);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-reg".to_string(),
        "test-model".to_string(),
        1_700_000_000,
        true,
        16,
        parser,
    );
    let mut payloads = Vec::new();
    let total = chunks.len();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = if idx + 1 == total {
            Some(FinishReason::Stop)
        } else {
            None
        };
        payloads.extend(driver.push_token(ch, fr, 16, idx + 1));
    }
    if total == 0 {
        payloads.extend(driver.finish_eof());
    }

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools: Vec<(String, String)> = Vec::new();
    let mut saw_role = 0usize;
    let mut stop_reason = String::new();

    for raw in &payloads {
        let v: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        let ch0 = &v["choices"][0];
        let delta = &ch0["delta"];
        if delta["role"].as_str() == Some("assistant") {
            saw_role += 1;
        }
        if let Some(r) = delta["reasoning_content"].as_str() {
            reasoning.push_str(r);
        }
        if let Some(c) = delta["content"].as_str() {
            content.push_str(c);
        }
        if let Some(arr) = delta["tool_calls"].as_array() {
            for tc in arr {
                let ti = tc["index"].as_u64().unwrap() as usize;
                while tools.len() <= ti {
                    tools.push((String::new(), String::new()));
                }
                if let Some(id) = tc["id"].as_str() {
                    assert!(id.starts_with("call_"));
                }
                if let Some(name) = tc["function"]["name"].as_str() {
                    tools[ti].0.push_str(name);
                }
                if let Some(args) = tc["function"]["arguments"].as_str() {
                    tools[ti].1.push_str(args);
                }
            }
        }
        if let Some(fr) = ch0["finish_reason"].as_str() {
            stop_reason = fr.to_string();
        }
    }
    assert_eq!(saw_role, 1, "OpenAI SSE must send assistant role once");
    let tool_calls = tools
        .into_iter()
        .map(|(n, a)| (n, serde_json::from_str::<Value>(&a).unwrap()))
        .collect();
    StreamSummary {
        reasoning,
        content,
        tool_calls,
        stop_reason,
    }
}

fn run_anthropic_sse(
    family: ParserFamily,
    implicit_thinking: bool,
    chunks: &[String],
) -> StreamSummary {
    let parser = OutputStreamParser::new(family, implicit_thinking, true, true);
    let mut driver =
        AnthropicStreamDriver::new("msg_reg".to_string(), "test-model".to_string(), 16, parser);
    let mut events = driver.ensure_started();
    let total = chunks.len();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = if idx + 1 == total {
            Some(FinishReason::Stop)
        } else {
            None
        };
        events.extend(driver.push_token(ch, fr, 16, idx + 1));
    }

    assert_eq!(events.first().unwrap().0, "message_start");
    assert_eq!(events.last().unwrap().0, "message_stop");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools: Vec<(String, String)> = Vec::new();
    let mut active_tool_pos: Option<usize> = None;
    let mut started_blocks = 0usize;
    let mut stopped_blocks = 0usize;
    let mut stop_reason = String::new();

    for (ev_name, data) in &events {
        let v: Value = serde_json::from_str(data).unwrap();
        match *ev_name {
            "content_block_start" => {
                assert_eq!(v["index"].as_u64().unwrap() as usize, started_blocks);
                started_blocks += 1;
                if v["content_block"]["type"] == "tool_use" {
                    let name = v["content_block"]["name"].as_str().unwrap().to_string();
                    tools.push((name, String::new()));
                    active_tool_pos = Some(tools.len() - 1);
                } else {
                    active_tool_pos = None;
                }
            }
            "content_block_delta" => match v["delta"]["type"].as_str().unwrap() {
                "thinking_delta" => reasoning.push_str(v["delta"]["thinking"].as_str().unwrap()),
                "text_delta" => content.push_str(v["delta"]["text"].as_str().unwrap()),
                "input_json_delta" => {
                    let ti = active_tool_pos.unwrap();
                    tools[ti]
                        .1
                        .push_str(v["delta"]["partial_json"].as_str().unwrap());
                }
                "signature_delta" => {
                    assert!(!v["delta"]["signature"].as_str().unwrap().is_empty());
                }
                other => panic!("unexpected anthropic delta type {other}"),
            },
            "content_block_stop" => {
                stopped_blocks += 1;
                active_tool_pos = None;
            }
            "message_delta" => {
                stop_reason = v["delta"]["stop_reason"].as_str().unwrap().to_string();
            }
            _ => {}
        }
    }
    assert_eq!(
        started_blocks, stopped_blocks,
        "every started Anthropic content block must close"
    );
    let tool_calls = tools
        .into_iter()
        .map(|(n, a)| (n, serde_json::from_str::<Value>(&a).unwrap()))
        .collect();
    StreamSummary {
        reasoning,
        content,
        tool_calls,
        stop_reason,
    }
}

fn run_responses_sse(
    family: ParserFamily,
    implicit_thinking: bool,
    chunks: &[String],
) -> StreamSummary {
    let parser = OutputStreamParser::new(family, implicit_thinking, true, true);
    let mut driver = ResponsesStreamDriver::new(
        "resp_reg".to_string(),
        "test-model".to_string(),
        1_700_000_000,
        16,
        parser,
    );
    let mut events = driver.ensure_started();
    let total = chunks.len();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = if idx + 1 == total {
            Some(FinishReason::Stop)
        } else {
            None
        };
        events.extend(driver.push_token(ch, fr, 16, idx + 1));
    }

    assert_eq!(events.first().unwrap().0, "response.created");
    assert_eq!(events.last().unwrap().0, "response.completed");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools: Vec<(String, String)> = Vec::new();
    let mut active_tool_pos: Option<usize> = None;

    for (seq_idx, (ev_name, data)) in events.iter().enumerate() {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(v["sequence_number"].as_u64().unwrap() as usize, seq_idx);
        match *ev_name {
            "response.reasoning_text.delta" => {
                reasoning.push_str(v["delta"].as_str().unwrap());
            }
            "response.output_text.delta" => {
                content.push_str(v["delta"].as_str().unwrap());
            }
            "response.output_item.added" => {
                if v["item"]["type"] == "function_call" {
                    let name = v["item"]["name"].as_str().unwrap().to_string();
                    tools.push((name, String::new()));
                    active_tool_pos = Some(tools.len() - 1);
                } else {
                    active_tool_pos = None;
                }
            }
            "response.function_call_arguments.delta" => {
                let ti = active_tool_pos.unwrap();
                tools[ti].1.push_str(v["delta"].as_str().unwrap());
            }
            _ => {}
        }
    }

    let completed: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(completed["response"]["output_text"], content);
    let status = completed["response"]["status"]
        .as_str()
        .unwrap()
        .to_string();
    let tool_calls = tools
        .into_iter()
        .map(|(n, a)| (n, serde_json::from_str::<Value>(&a).unwrap()))
        .collect();
    StreamSummary {
        reasoning,
        content,
        tool_calls,
        stop_reason: status,
    }
}

struct RegressionCase<'a> {
    name: &'a str,
    family: ParserFamily,
    implicit_thinking: bool,
    payload: &'a str,
    expected_reasoning: &'a str,
    expected_stream_content: &'a str,
    expected_tools: Vec<(&'a str, Value)>,
}

fn assert_case_across_all_apis(case: &RegressionCase<'_>) {
    let expected_tools: Vec<(String, Value)> = case
        .expected_tools
        .iter()
        .map(|(n, v)| ((*n).to_string(), v.clone()))
        .collect();
    let has_tools = !expected_tools.is_empty();
    let expected_oa = StreamSummary {
        reasoning: case.expected_reasoning.to_string(),
        content: case.expected_stream_content.to_string(),
        tool_calls: expected_tools.clone(),
        stop_reason: if has_tools { "tool_calls" } else { "stop" }.to_string(),
    };
    let expected_anth = StreamSummary {
        reasoning: case.expected_reasoning.to_string(),
        content: case.expected_stream_content.to_string(),
        tool_calls: expected_tools.clone(),
        stop_reason: if has_tools { "tool_use" } else { "end_turn" }.to_string(),
    };
    let expected_resp = StreamSummary {
        reasoning: case.expected_reasoning.to_string(),
        content: case.expected_stream_content.to_string(),
        tool_calls: expected_tools.clone(),
        stop_reason: "completed".to_string(),
    };

    // 1. Single-shot non-streaming `parse_complete` parity check.
    let complete = parse_complete(
        case.family,
        case.payload,
        case.implicit_thinking,
        true,
        true,
    );
    assert_eq!(
        complete.reasoning.as_deref().unwrap_or(""),
        case.expected_reasoning,
        "case {} parse_complete reasoning mismatch",
        case.name
    );
    let complete_tools: Vec<(String, Value)> = complete
        .tool_calls
        .iter()
        .map(|tc| {
            (
                tc.name.clone(),
                serde_json::from_str(&tc.arguments).unwrap(),
            )
        })
        .collect();
    assert_eq!(
        complete_tools, expected_tools,
        "case {} parse_complete tools mismatch",
        case.name
    );

    // 2. 1-byte UTF-8 streaming splits across ALL 3 APIs!
    let one_byte = split_1byte_utf8_stream(case.payload);
    assert_eq!(
        run_openai_chat_sse(case.family, case.implicit_thinking, &one_byte),
        expected_oa,
        "case {} 1-byte OpenAI SSE mismatch",
        case.name
    );
    assert_eq!(
        run_anthropic_sse(case.family, case.implicit_thinking, &one_byte),
        expected_anth,
        "case {} 1-byte Anthropic SSE mismatch",
        case.name
    );
    assert_eq!(
        run_responses_sse(case.family, case.implicit_thinking, &one_byte),
        expected_resp,
        "case {} 1-byte Responses SSE mismatch",
        case.name
    );

    // 3. 16 deterministic random-chunk UTF-8/tag split seeds across ALL 3 APIs!
    for seed in 1u64..=16u64 {
        let rnd = split_random_utf8_chunks(case.payload, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        assert_eq!(
            run_openai_chat_sse(case.family, case.implicit_thinking, &rnd),
            expected_oa,
            "case {} seed={seed} OpenAI SSE mismatch",
            case.name
        );
        assert_eq!(
            run_anthropic_sse(case.family, case.implicit_thinking, &rnd),
            expected_anth,
            "case {} seed={seed} Anthropic SSE mismatch",
            case.name
        );
        assert_eq!(
            run_responses_sse(case.family, case.implicit_thinking, &rnd),
            expected_resp,
            "case {} seed={seed} Responses SSE mismatch",
            case.name
        );
    }
}

#[test]
fn test_1byte_and_random_splits_qwen_hermes_json_and_xml_all_apis() {
    let cases = [
        RegressionCase {
            name: "qwen_hermes_json_think_parallel_utf8",
            family: ParserFamily::Qwen,
            implicit_thinking: false,
            payload: "<think>分析東京天气🚀\nCheck \"quotes\" and {braces}.</think>\n\nChecking now.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"東京\", \"meta\": {\"note\": \"fn() { return \\\"ok\\\"; }\"}}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"Asia/Tokyo\"}}\n</tool_call>",
            expected_reasoning: "分析東京天气🚀\nCheck \"quotes\" and {braces}.",
            expected_stream_content: "Checking now.\n\n",
            expected_tools: vec![
                (
                    "get_weather",
                    json!({"city": "東京", "meta": {"note": "fn() { return \"ok\"; }"}}),
                ),
                ("get_time", json!({"tz": "Asia/Tokyo"})),
            ],
        },
        RegressionCase {
            name: "qwen_implicit_think_false_positive_tags",
            family: ParserFamily::Qwen,
            implicit_thinking: true,
            payload: "Step 1: check <tool_fake> first.\n</think>\n\nResult <think_not> ok.\n<tool_call>\n{\"name\":\"ping\",\"arguments\":{\"msg\":\"hello 🌍\"}}\n</tool_call>",
            expected_reasoning: "Step 1: check <tool_fake> first.\n",
            expected_stream_content: "Result <think_not> ok.\n",
            expected_tools: vec![("ping", json!({"msg": "hello 🌍"}))],
        },
        RegressionCase {
            name: "qwen_xml_tool_call_think_utf8",
            family: ParserFamily::Qwen,
            implicit_thinking: false,
            payload: "<think>Need docs for SM70.</think>\n\nSearching.\n<tool_call>\n<function=search_docs>\n<parameter=query>\nSM70 矩阵乘法\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>",
            expected_reasoning: "Need docs for SM70.",
            expected_stream_content: "Searching.\n",
            expected_tools: vec![("search_docs", json!({"query": "SM70 矩阵乘法", "limit": 5}))],
        },
        RegressionCase {
            name: "qwen_implicit_tool_call_closes_think",
            family: ParserFamily::Qwen,
            implicit_thinking: true,
            payload: "Need weather immediately.<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
            expected_reasoning: "Need weather immediately.",
            expected_stream_content: "",
            expected_tools: vec![("get_weather", json!({"city": "Paris"}))],
        },
    ];
    for case in &cases {
        assert_case_across_all_apis(case);
    }
}

#[test]
fn test_1byte_and_random_splits_deepseek_dsml_and_inkling2_all_apis() {
    let cases = [
        RegressionCase {
            name: "deepseek_v41_dsml_think_parallel_utf8",
            family: ParserFamily::DeepSeekV41,
            implicit_thinking: false,
            payload: "<think>先查杭州天气和空气质量。</think>\n\n正在查询。\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">杭州</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_aqi\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">杭州</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            expected_reasoning: "先查杭州天气和空气质量。",
            expected_stream_content: "正在查询。\n\n",
            expected_tools: vec![
                ("get_weather", json!({"location": "杭州", "days": 3})),
                ("get_aqi", json!({"city": "杭州"})),
            ],
        },
        RegressionCase {
            name: "deepseek_v32_dsml_function_calls_utf8",
            family: ParserFamily::DeepSeekV32,
            implicit_thinking: false,
            payload: "<think>Call lookup.</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜parameter name=\"q\" string=\"true\">V100 加速</｜DSML｜parameter>\n<｜DSML｜parameter name=\"top_k\" string=\"false\">8</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            expected_reasoning: "Call lookup.",
            expected_stream_content: "",
            expected_tools: vec![("lookup", json!({"q": "V100 加速", "top_k": 8}))],
        },
        RegressionCase {
            name: "inkling2_think_and_parallel_tools_utf8",
            family: ParserFamily::Inkling2,
            implicit_thinking: false,
            payload: "<|content_thinking|>思考计算 2+2 🚀<|content_text|>Running.<|message_model|>calc<|content_invoke_tool_json|>{\"name\":\"calc\",\"args\":{\"expr\":\"2+2\",\"label\":\"和\"}}<|end_message|><|message_model|>echo<|content_invoke_tool_json|>{\"name\":\"echo\",\"args\":{\"text\":\"done\"}}<|end_message|>",
            expected_reasoning: "思考计算 2+2 🚀",
            expected_stream_content: "Running.",
            expected_tools: vec![
                ("calc", json!({"expr": "2+2", "label": "和"})),
                ("echo", json!({"text": "done"})),
            ],
        },
    ];
    for case in &cases {
        assert_case_across_all_apis(case);
    }
}
