// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for schema-aware XML parameter typing and wire precision.

use std::sync::Arc;

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::{ParamTypeHint, ToolParamSchemaIndex, format_xml_param_value};
use crate::anthropic_stream::{AnthropicStreamDriver, build_anthropic_response_with_stop};
use crate::openai_stream::ChatSseDriver;
use crate::parsers::{
    OutputStreamParser, ParsedEvent, ParserFamily, parse_complete_with_finish_and_tools,
};
use crate::responses::build_responses_body_with_cache;
use crate::responses_stream::ResponsesStreamDriver;

fn qwen4_xml(tool_name: &str, params: &[(&str, &str)]) -> String {
    let mut out = format!("<tool_call>\n<function={tool_name}>\n");
    for (k, v) in params {
        out.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    out.push_str("</function>\n</tool_call>");
    out
}

fn run_byte_stream(raw: &str, schemas: Option<Arc<ToolParamSchemaIndex>>) -> Vec<(String, String)> {
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Qwen4, false, false, true, schemas);
    let mut calls: Vec<(String, String)> = Vec::new();
    for ch in raw.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        for ev in parser.push(s) {
            apply_event(&mut calls, ev);
        }
    }
    for ev in parser.finish() {
        apply_event(&mut calls, ev);
    }
    calls
}

fn apply_event(calls: &mut Vec<(String, String)>, ev: ParsedEvent) {
    match ev {
        ParsedEvent::ToolStart { index, name, .. } => {
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            calls[index].0 = name;
        }
        ParsedEvent::ToolArgsDelta { index, delta } => {
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            calls[index].1.push_str(&delta);
        }
        _ => {}
    }
}

#[test]
fn rsi_0010_all_seven_string_payloads_preserve_exact_type_and_precision() {
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" }
                },
                "required": ["key"]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");
    assert_eq!(schemas.param_hint("Lookup", "key"), ParamTypeHint::String);

    let samples = [
        "12345",
        "true",
        "null",
        "[1,2]",
        "123456789012345678901",
        "1e3",
        "{\"region\":\"hk\"}",
        "00123",
        " 007 ",
        "\"quoted\"",
        "say \"123\"",
        "",
    ];
    for sample in samples {
        let raw = qwen4_xml("Lookup", &[("key", sample)]);
        let parsed = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &raw,
            false,
            false,
            true,
            FinishReason::Stop,
            Some(schemas.clone()),
        );
        assert_eq!(parsed.tool_calls.len(), 1, "sample={sample}");
        let args_raw = &parsed.tool_calls[0].arguments;
        if sample == "123456789012345678901" {
            assert!(
                args_raw.contains("\"123456789012345678901\""),
                "wire arguments lost precision: {args_raw}"
            );
            assert!(
                !args_raw.contains("e+20"),
                "unexpected sci notation: {args_raw}"
            );
        }
        let val: Value = serde_json::from_str(args_raw).expect("valid json");
        assert_eq!(
            val["key"],
            Value::String(sample.to_string()),
            "sample={sample}"
        );

        let streamed = run_byte_stream(&raw, Some(schemas.clone()));
        assert_eq!(streamed.len(), 1);
        assert_eq!(streamed[0].0, "Lookup");
        assert_eq!(
            streamed[0].1, *args_raw,
            "stream parity mismatch for {sample}"
        );
    }
}

#[test]
fn mixed_types_and_cross_tool_same_param_name_stay_strict() {
    let tools = [
        json!({
            "name": "MixedTool",
            "input_schema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "count": { "type": "integer" },
                    "ratio": { "type": "number" },
                    "active": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "integer" } },
                    "meta": { "type": "object" },
                    "empty": { "type": "null" }
                }
            }
        }),
        json!({
            "type": "function",
            "name": "ToolStr",
            "parameters": {
                "type": "object",
                "properties": { "key": { "type": "string" } }
            }
        }),
        json!({
            "type": "function",
            "name": "ToolInt",
            "parameters": {
                "type": "object",
                "properties": { "key": { "type": "integer" } }
            }
        }),
    ];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");

    let raw_mixed = qwen4_xml(
        "MixedTool",
        &[
            ("id", "123456789012345678901"),
            ("count", "42"),
            ("ratio", "1.5"),
            ("active", "true"),
            ("tags", "[1, 2]"),
            ("meta", "{\"region\": \"hk\"}"),
            ("empty", "null"),
        ],
    );
    let parsed = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        &raw_mixed,
        false,
        false,
        true,
        FinishReason::Stop,
        Some(schemas.clone()),
    );
    let val: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("json");
    assert_eq!(val["id"], json!("123456789012345678901"));
    assert_eq!(val["count"], json!(42));
    assert_eq!(val["ratio"], json!(1.5));
    assert_eq!(val["active"], json!(true));
    assert_eq!(val["tags"], json!([1, 2]));
    assert_eq!(val["meta"], json!({"region": "hk"}));
    assert_eq!(val["empty"], Value::Null);

    let parallel_raw = concat!(
        "<tool_call>\n<function=ToolStr>\n<parameter=key>\n12345\n</parameter>\n</function>\n",
        "<function=ToolInt>\n<parameter=key>\n12345\n</parameter>\n</function>\n</tool_call>"
    );
    let parsed_pair = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        parallel_raw,
        false,
        false,
        true,
        FinishReason::Stop,
        Some(schemas.clone()),
    );
    assert_eq!(parsed_pair.tool_calls.len(), 2);
    let a: Value = serde_json::from_str(&parsed_pair.tool_calls[0].arguments).expect("a");
    let b: Value = serde_json::from_str(&parsed_pair.tool_calls[1].arguments).expect("b");
    assert_eq!(a["key"], json!("12345"));
    assert_eq!(b["key"], json!(12345));

    let streamed = run_byte_stream(parallel_raw, Some(schemas));
    assert_eq!(streamed[0].1, parsed_pair.tool_calls[0].arguments);
    assert_eq!(streamed[1].1, parsed_pair.tool_calls[1].arguments);
}

#[test]
fn nullable_ref_and_oneof_schemas_classify_and_format_cleanly() {
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "Resolve",
            "parameters": {
                "$defs": {
                    "ExactKey": { "type": "string" },
                    "OptKey": { "anyOf": [{ "type": "string" }, { "type": "null" }] }
                },
                "type": "object",
                "properties": {
                    "ref_key": { "$ref": "#/$defs/ExactKey" },
                    "opt_key": { "$ref": "#/$defs/OptKey" },
                    "arr_nullable": { "type": ["string", "null"] },
                    "arr_string_only": { "type": ["string"] },
                    "enum_str": { "enum": ["12345", "true"] },
                    "const_str": { "const": "null" },
                    "union_mixed": { "type": ["string", "integer"] }
                }
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");
    assert_eq!(
        schemas.param_hint("Resolve", "ref_key"),
        ParamTypeHint::String
    );
    assert_eq!(
        schemas.param_hint("Resolve", "opt_key"),
        ParamTypeHint::FlexibleString { allow_null: true }
    );
    assert_eq!(
        schemas.param_hint("Resolve", "arr_nullable"),
        ParamTypeHint::FlexibleString { allow_null: true }
    );
    assert_eq!(
        schemas.param_hint("Resolve", "arr_string_only"),
        ParamTypeHint::String
    );
    assert_eq!(
        schemas.param_hint("Resolve", "enum_str"),
        ParamTypeHint::String
    );
    assert_eq!(
        schemas.param_hint("Resolve", "const_str"),
        ParamTypeHint::String
    );
    assert_eq!(
        schemas.param_hint("Resolve", "union_mixed"),
        ParamTypeHint::Any
    );

    let flex = ParamTypeHint::FlexibleString { allow_null: true };
    assert_eq!(format_xml_param_value("null", flex), "null");
    assert_eq!(format_xml_param_value("\"12345\"", flex), "\"12345\"");
    assert_eq!(format_xml_param_value("12345", flex), "\"12345\"");
    assert_eq!(format_xml_param_value("true", flex), "\"true\"");
    assert_eq!(
        format_xml_param_value("123456789012345678901", flex),
        "\"123456789012345678901\""
    );
    assert_eq!(
        format_xml_param_value("123456789012345678901", ParamTypeHint::Json),
        "123456789012345678901"
    );
}

#[test]
fn three_apis_wire_precision_stream_and_non_stream() {
    let big = "123456789012345678901";
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": { "key": { "type": "string", "enum": [big] } },
                "required": ["key"]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");
    let raw = qwen4_xml("Lookup", &[("key", big)]);

    let parsed = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        &raw,
        false,
        false,
        true,
        FinishReason::Stop,
        Some(schemas.clone()),
    );
    let anth_resp = build_anthropic_response_with_stop(
        "msg_1".to_string(),
        "m".to_string(),
        FinishReason::Stop,
        None,
        parsed.clone(),
        10,
        0,
        5,
    );
    let anth_wire = serde_json::to_string(&anth_resp).expect("anth wire");
    assert!(
        anth_wire.contains(&format!("\"{big}\"")),
        "anth_wire={anth_wire}"
    );
    assert!(!anth_wire.contains("e+20"), "anth_wire={anth_wire}");

    let resp_body = build_responses_body_with_cache(
        "resp_1".to_string(),
        "m".to_string(),
        1,
        FinishReason::Stop,
        parsed,
        10,
        0,
        5,
    );
    let resp_wire = serde_json::to_string(&resp_body).expect("resp wire");
    assert!(resp_wire.contains(big), "resp_wire={resp_wire}");
    assert!(!resp_wire.contains("e+20"), "resp_wire={resp_wire}");

    let chat_parser = OutputStreamParser::with_tool_schemas(
        ParserFamily::Qwen4,
        false,
        false,
        true,
        Some(schemas.clone()),
    );
    let mut chat = ChatSseDriver::new(
        "chatcmpl_1".to_string(),
        "m".to_string(),
        1,
        false,
        10,
        chat_parser,
    );
    let chat_wire = chat
        .push_token(&raw, Some(FinishReason::Stop), 10, 5)
        .join("\n");
    assert!(chat_wire.contains(big), "chat_wire={chat_wire}");
    assert!(!chat_wire.contains("e+20"), "chat_wire={chat_wire}");

    let anth_parser = OutputStreamParser::with_tool_schemas(
        ParserFamily::Qwen4,
        false,
        false,
        true,
        Some(schemas.clone()),
    );
    let mut anth_sse =
        AnthropicStreamDriver::new("msg_2".to_string(), "m".to_string(), 10, anth_parser);
    let anth_sse_wire: String = anth_sse
        .push_token(&raw, Some(FinishReason::Stop), 10, 5)
        .into_iter()
        .map(|(_, d)| d)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(anth_sse_wire.contains(big), "anth_sse_wire={anth_sse_wire}");
    assert!(
        !anth_sse_wire.contains("e+20"),
        "anth_sse_wire={anth_sse_wire}"
    );

    let resp_parser = OutputStreamParser::with_tool_schemas(
        ParserFamily::Qwen4,
        false,
        false,
        true,
        Some(schemas),
    );
    let mut resp_sse =
        ResponsesStreamDriver::new("resp_2".to_string(), "m".to_string(), 1, 10, resp_parser);
    let mut resp_evs = resp_sse.ensure_started();
    resp_evs.extend(resp_sse.push_token(&raw, Some(FinishReason::Stop), 10, 5));
    let resp_sse_wire: String = resp_evs
        .into_iter()
        .map(|(_, d)| d)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(resp_sse_wire.contains(big), "resp_sse_wire={resp_sse_wire}");
    assert!(
        !resp_sse_wire.contains("e+20"),
        "resp_sse_wire={resp_sse_wire}"
    );
}
