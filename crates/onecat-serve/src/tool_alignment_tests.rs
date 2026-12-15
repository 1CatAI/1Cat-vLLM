// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for RSI-0017 tool_call_id validation & positional template alignment.

use super::*;
use crate::anthropic_types::{AnthropicMessagesRequest, try_anthropic_to_template_messages};
use crate::chat_template::{ChatTemplateRenderer, TemplateFamily, TemplateFunctionCall};
use crate::openai_types::{ChatCompletionRequest, ChatMessage};
use crate::responses::{ResponsesRequest, try_responses_input_to_messages};
use crate::vision_input::collect_message_media_ordered;

const QWEN25_HF_TPL: &str = r#"{%- for message in messages %}
{%- if message.role == "assistant" %}
<|im_start|>assistant
{%- if message.content %}{{ message.content }}{%- endif %}
{%- for tc in message.tool_calls %}
<tool_call>
{"name": {{ tc.function.name | tojson }}, "arguments": {{ tc.function.arguments | tojson }}}
</tool_call>
{%- endfor %}<|im_end|>
{%- elif message.role == "tool" %}
{%- if loop.index0 == 0 or messages[loop.index0 - 1].role != "tool" %}<|im_start|>user{%- endif %}
<tool_response>
{{ message.content }}
</tool_response>
{%- if loop.last or messages[loop.index0 + 1].role != "tool" %}<|im_end|>
{%- endif %}
{%- else %}
<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{%- endif %}"#;

fn lookup_calls(c1: &str, c2: &str) -> TemplateMessage {
    let mut asst = TemplateMessage::simple("assistant", "");
    asst.tool_calls = Some(vec![
        TemplateToolCall {
            id: c1.to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "Lookup".to_string(),
                arguments: json!({"city": "Paris"}),
            },
        },
        TemplateToolCall {
            id: c2.to_string(),
            kind: "function".to_string(),
            function: TemplateFunctionCall {
                name: "Lookup".to_string(),
                arguments: json!({"city": "Tokyo"}),
            },
        },
    ]);
    asst
}

fn tool_msg(id: Option<&str>, content: &str) -> TemplateMessage {
    let mut m = TemplateMessage::simple("tool", content);
    m.tool_call_id = id.map(ToOwned::to_owned);
    m
}

#[test]
fn test_rsi0017_qwen25_hf_and_builtin_align_parallel_tool_results_across_three_apis() {
    let hf_renderer = ChatTemplateRenderer::from_template_str(
        Some(QWEN25_HF_TPL),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    assert!(hf_renderer.has_hf_template());
    let builtin_renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::QwenChatMl);
    let opts = RenderOptions {
        add_generation_prompt: true,
        ..RenderOptions::default()
    };

    let make_chat = |r0_id: &str, r0_val: &str, r1_id: &str, r1_val: &str| {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "messages": [
                {"role": "user", "content": "Return Paris station code."},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_paris", "type": "function", "function": {"name": "Lookup", "arguments": "{\"city\":\"Paris\"}"}},
                    {"id": "call_tokyo", "type": "function", "function": {"name": "Lookup", "arguments": "{\"city\":\"Tokyo\"}"}}
                ]},
                {"role": "tool", "tool_call_id": r0_id, "content": r0_val},
                {"role": "tool", "tool_call_id": r1_id, "content": r1_val}
            ]
        }))
        .unwrap();
        ChatMessage::try_into_template_messages(req.messages).unwrap()
    };

    let make_anth = |r0_id: &str, r0_val: &str, r1_id: &str, r1_val: &str| {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "messages": [
                {"role": "user", "content": "Return Paris station code."},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "call_paris", "name": "Lookup", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "call_tokyo", "name": "Lookup", "input": {"city": "Tokyo"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r0_id, "content": r0_val},
                    {"type": "tool_result", "tool_use_id": r1_id, "content": r1_val}
                ]}
            ]
        }))
        .unwrap();
        try_anthropic_to_template_messages(req.system, req.messages).unwrap()
    };

    let make_resp = |r0_id: &str, r0_val: &str, r1_id: &str, r1_val: &str| {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "input": [
                {"role": "user", "content": "Return Paris station code."},
                {"type": "function_call", "call_id": "call_paris", "name": "Lookup", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call", "call_id": "call_tokyo", "name": "Lookup", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": r0_id, "output": r0_val},
                {"type": "function_call_output", "call_id": r1_id, "output": r1_val}
            ]
        }))
        .unwrap();
        try_responses_input_to_messages(None, req.input).unwrap()
    };

    for renderer in [&hf_renderer, &builtin_renderer] {
        for msgs_set in [
            [
                make_chat("call_paris", "VIOLET", "call_tokyo", "COPPER"),
                make_chat("call_tokyo", "COPPER", "call_paris", "VIOLET"),
                make_chat("call_tokyo", "VIOLET", "call_paris", "COPPER"),
                make_chat("call_paris", "COPPER", "call_tokyo", "VIOLET"),
            ],
            [
                make_anth("call_paris", "VIOLET", "call_tokyo", "COPPER"),
                make_anth("call_tokyo", "COPPER", "call_paris", "VIOLET"),
                make_anth("call_tokyo", "VIOLET", "call_paris", "COPPER"),
                make_anth("call_paris", "COPPER", "call_tokyo", "VIOLET"),
            ],
            [
                make_resp("call_paris", "VIOLET", "call_tokyo", "COPPER"),
                make_resp("call_tokyo", "COPPER", "call_paris", "VIOLET"),
                make_resp("call_tokyo", "VIOLET", "call_paris", "COPPER"),
                make_resp("call_paris", "COPPER", "call_tokyo", "VIOLET"),
            ],
        ] {
            for m in &msgs_set {
                assert!(validate_tool_result_references(m).is_ok());
            }
            let base = renderer.render(&msgs_set[0], &opts);
            let reverse = renderer.render(&msgs_set[1], &opts);
            let refs = renderer.render(&msgs_set[2], &opts);
            let swap = renderer.render(&msgs_set[3], &opts);
            assert_eq!(base.text, reverse.text);
            assert_ne!(base.text, refs.text);
            assert_eq!(refs.text, swap.text);
            assert!(base.text.find("VIOLET").unwrap() < base.text.find("COPPER").unwrap());
            assert!(refs.text.find("COPPER").unwrap() < refs.text.find("VIOLET").unwrap());
            assert_eq!(reverse.message_order.as_deref(), Some(&[0, 1, 3, 2][..]));
            // Full 1:1 backfill must NOT add any partial-binding annotation text.
            assert!(!base.text.contains("[tool_call_id="));
        }
    }
}

#[test]
fn test_rsi0017_attempt2_rejects_orphan_duplicate_missing_and_preserves_partial_and_cross_turn() {
    let hf_renderer = ChatTemplateRenderer::from_template_str(
        Some(QWEN25_HF_TPL),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let qwen4_renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4);
    let ds_renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);

    // 1. Orphan inserted in middle (orphanFlip), appended at end (orphanBack), prepended
    //    (unknownFront), duplicate (dupFront), and missing/empty ID (missingFront) all fail
    //    validation across Chat Completions, Anthropic Messages, and OpenAI Responses!
    let make_chat_run = |results: Vec<(Option<&str>, &str)>| {
        let mut msgs = vec![
            json!({"role": "user", "content": "Paris station code?"}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_paris", "type": "function", "function": {"name": "Lookup", "arguments": "{\"city\":\"Paris\"}"}},
                {"id": "call_tokyo", "type": "function", "function": {"name": "Lookup", "arguments": "{\"city\":\"Tokyo\"}"}}
            ]}),
        ];
        for (id, val) in results {
            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), json!("tool"));
            if let Some(cid) = id {
                obj.insert("tool_call_id".to_string(), json!(cid));
            }
            obj.insert("content".to_string(), json!(val));
            msgs.push(Value::Object(obj));
        }
        let req: ChatCompletionRequest =
            serde_json::from_value(json!({"model": "qwen25", "messages": msgs})).unwrap();
        ChatMessage::try_into_template_messages(req.messages).unwrap()
    };

    let make_anth_run = |results: Vec<(Option<&str>, &str)>| {
        let mut blocks = Vec::new();
        for (id, val) in results {
            let mut obj = serde_json::Map::new();
            obj.insert("type".to_string(), json!("tool_result"));
            if let Some(cid) = id {
                obj.insert("tool_use_id".to_string(), json!(cid));
            }
            obj.insert("content".to_string(), json!(val));
            blocks.push(Value::Object(obj));
        }
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "messages": [
                {"role": "user", "content": "Paris station code?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "call_paris", "name": "Lookup", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "call_tokyo", "name": "Lookup", "input": {"city": "Tokyo"}}
                ]},
                {"role": "user", "content": blocks}
            ]
        }))
        .unwrap();
        try_anthropic_to_template_messages(req.system, req.messages).unwrap()
    };

    let make_resp_run = |results: Vec<(Option<&str>, &str)>| {
        let mut items = vec![
            json!({"role": "user", "content": "Paris station code?"}),
            json!({"type": "function_call", "call_id": "call_paris", "name": "Lookup", "arguments": "{\"city\":\"Paris\"}"}),
            json!({"type": "function_call", "call_id": "call_tokyo", "name": "Lookup", "arguments": "{\"city\":\"Tokyo\"}"}),
        ];
        for (id, val) in results {
            let mut obj = serde_json::Map::new();
            obj.insert("type".to_string(), json!("function_call_output"));
            if let Some(cid) = id {
                obj.insert("call_id".to_string(), json!(cid));
            }
            obj.insert("output".to_string(), json!(val));
            items.push(Value::Object(obj));
        }
        let req: ResponsesRequest =
            serde_json::from_value(json!({"model": "qwen25", "input": items})).unwrap();
        try_responses_input_to_messages(None, req.input).unwrap()
    };

    type AnomalousCase<'a> = (&'a str, Vec<(Option<&'a str>, &'a str)>);
    let anomalous_cases: &[AnomalousCase<'_>] = &[
        (
            "orphan_middle",
            vec![
                (Some("call_tokyo"), "COPPER"),
                (Some("call_RSI_unknown"), "MANGO"),
                (Some("call_paris"), "VIOLET"),
            ],
        ),
        (
            "orphan_end",
            vec![
                (Some("call_paris"), "VIOLET"),
                (Some("call_tokyo"), "COPPER"),
                (Some("call_RSI_unknown"), "MANGO"),
            ],
        ),
        (
            "orphan_front",
            vec![
                (Some("call_RSI_unknown"), "MANGO"),
                (Some("call_paris"), "VIOLET"),
                (Some("call_tokyo"), "COPPER"),
            ],
        ),
        (
            "duplicate_id",
            vec![
                (Some("call_tokyo"), "MANGO"),
                (Some("call_paris"), "VIOLET"),
                (Some("call_tokyo"), "COPPER"),
            ],
        ),
        (
            "missing_id",
            vec![
                (None, "MANGO"),
                (Some("call_paris"), "VIOLET"),
                (Some("call_tokyo"), "COPPER"),
            ],
        ),
        (
            "empty_id",
            vec![
                (Some("   "), "MANGO"),
                (Some("call_paris"), "VIOLET"),
                (Some("call_tokyo"), "COPPER"),
            ],
        ),
    ];

    for (label, run) in anomalous_cases {
        for (api, msgs) in [
            ("chat", make_chat_run(run.clone())),
            ("anthropic", make_anth_run(run.clone())),
            ("responses", make_resp_run(run.clone())),
        ] {
            let err = validate_tool_result_references(&msgs).unwrap_err();
            assert!(!err.is_empty(), "{label}/{api} must fail closed");
        }
    }

    // Defense-in-depth: even if render() is called directly on orphan_middle without HTTP
    // validation, matched calls STILL align [Paris=VIOLET, Tokyo=COPPER] before the orphan.
    let direct_orphan = make_chat_run(vec![
        (Some("call_tokyo"), "COPPER"),
        (Some("call_RSI_unknown"), "MANGO"),
        (Some("call_paris"), "VIOLET"),
    ]);
    let direct_out = hf_renderer.render(&direct_orphan, &RenderOptions::default());
    assert!(
        direct_out.text.find("VIOLET").unwrap() < direct_out.text.find("COPPER").unwrap(),
        "valid calls must never swap even on direct render: {}",
        direct_out.text
    );
    assert!(direct_out.text.find("COPPER").unwrap() < direct_out.text.find("MANGO").unwrap());

    // 2. Legal partial backfill (onlyB: only Tokyo returned after Paris+Tokyo calls) passes
    //    validation and renders explicit call binding on position-sensitive templates so Tokyo's
    //    COPPER cannot be misbound to Paris's positional slot.
    for (api, partial) in [
        ("chat", make_chat_run(vec![(Some("call_tokyo"), "COPPER")])),
        ("anth", make_anth_run(vec![(Some("call_tokyo"), "COPPER")])),
        ("resp", make_resp_run(vec![(Some("call_tokyo"), "COPPER")])),
    ] {
        assert!(
            validate_tool_result_references(&partial).is_ok(),
            "{api} partial backfill must remain valid"
        );
        for renderer in [&hf_renderer, &qwen4_renderer, &ds_renderer] {
            let out = renderer.render(&partial, &RenderOptions::default());
            assert!(
                out.text.contains("call_tokyo")
                    && out.text.contains("Tokyo")
                    && out.text.contains("COPPER"),
                "partial backfill missing explicit binding ({api}): {}",
                out.text
            );
        }
    }

    // 3. Multi-turn history validates each assistant turn independently, rejects cross-turn
    //    stale IDs inside a new assistant turn, and preserves valid delayed cross-turn results.
    let multi_ok = vec![
        TemplateMessage::simple("user", "turn1"),
        lookup_calls("a1", "a2"),
        tool_msg(Some("a2"), "T1_B"),
        tool_msg(Some("a1"), "T1_A"),
        lookup_calls("b1", "b2"),
        tool_msg(Some("b2"), "T2_B"),
        tool_msg(Some("b1"), "T2_A"),
    ];
    assert!(validate_tool_result_references(&multi_ok).is_ok());
    assert_eq!(
        reorder_qwen4_message_indices(&multi_ok),
        vec![0, 1, 3, 2, 4, 6, 5]
    );

    let stale_in_turn2 = vec![
        TemplateMessage::simple("user", "turn1"),
        lookup_calls("a1", "a2"),
        tool_msg(Some("a1"), "T1_A"),
        tool_msg(Some("a2"), "T1_B"),
        lookup_calls("b1", "b2"),
        tool_msg(Some("b2"), "T2_B"),
        tool_msg(Some("a1"), "STALE"),
        tool_msg(Some("b1"), "T2_A"),
    ];
    assert!(validate_tool_result_references(&stale_in_turn2).is_err());

    let delayed_cross_turn = vec![
        TemplateMessage::simple("user", "turn1"),
        lookup_calls("a1", "a2"),
        tool_msg(Some("a1"), "VIOLET"),
        TemplateMessage::simple("user", "also here is Tokyo"),
        tool_msg(Some("a2"), "COPPER"),
    ];
    assert!(validate_tool_result_references(&delayed_cross_turn).is_ok());
    let delayed_out = hf_renderer.render(&delayed_cross_turn, &RenderOptions::default());
    assert!(delayed_out.text.contains("tool_call_id=a2"));

    // Duplicate assistant tool_call IDs followed by tool results fail validation.
    let dup_asst = vec![
        lookup_calls("same", "same"),
        tool_msg(Some("same"), "X"),
        tool_msg(Some("same"), "Y"),
    ];
    assert!(validate_tool_result_references(&dup_asst).is_err());
    assert_eq!(reorder_qwen4_message_indices(&dup_asst), vec![0, 1, 2]);
}

#[test]
fn test_rsi0017_native_id_template_media_order_and_trimmed_history() {
    // 1. Native tool_call_id-aware HF template keeps original arrival order & raw content untouched.
    let id_tpl = concat!(
        "{% for m in messages %}{% if m.role == 'tool' %}",
        "[{{ m.tool_call_id }}={{ m.content }}]{% endif %}{% endfor %}",
    );
    let id_renderer =
        ChatTemplateRenderer::from_template_str(Some(id_tpl), "", "", TemplateFamily::QwenChatMl);
    let reversed = vec![
        TemplateMessage::simple("user", "go"),
        lookup_calls("c1", "c2"),
        tool_msg(Some("c2"), "COPPER"),
        tool_msg(Some("c1"), "VIOLET"),
    ];
    let native_out = id_renderer.render(&reversed, &RenderOptions::default());
    assert_eq!(native_out.text, "[c2=COPPER][c1=VIOLET]");
    assert!(native_out.message_order.is_none());

    // Partial backfill on native ID-aware template also leaves content un-annotated.
    let partial_native = vec![
        TemplateMessage::simple("user", "go"),
        lookup_calls("c1", "c2"),
        tool_msg(Some("c2"), "COPPER"),
    ];
    let partial_native_out = id_renderer.render(&partial_native, &RenderOptions::default());
    assert_eq!(partial_native_out.text, "[c2=COPPER]");

    // 2. Multimodal tool results in Qwen2.5 HF template stay aligned with placeholders.
    let hf_renderer = ChatTemplateRenderer::from_template_str(
        Some(QWEN25_HF_TPL),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let mut t2 = tool_msg(Some("c2"), &format!("B:{VISION_PLACEHOLDER}"));
    t2.media.push(MediaPart::Image {
        part: parse_image_url("https://example.com/b.png"),
        bounds: VisionPixelBounds::default(),
    });
    let mut t1 = tool_msg(Some("c1"), &format!("A:{VISION_PLACEHOLDER}"));
    t1.media.push(MediaPart::Image {
        part: parse_image_url("https://example.com/a.png"),
        bounds: VisionPixelBounds::default(),
    });
    let vl_msgs = vec![
        TemplateMessage::simple("user", "compare"),
        lookup_calls("c1", "c2"),
        t2,
        t1,
    ];
    assert!(validate_tool_result_references(&vl_msgs).is_ok());
    let vl_out = hf_renderer.render(&vl_msgs, &RenderOptions::default());
    assert!(vl_out.text.find("A:").unwrap() < vl_out.text.find("B:").unwrap());
    let ordered_media = collect_message_media_ordered(&vl_msgs, vl_out.message_order.as_deref());
    match (&ordered_media[0], &ordered_media[1]) {
        (MediaPart::Image { part: p0, .. }, MediaPart::Image { part: p1, .. }) => {
            assert_eq!(p0.url.as_deref(), Some("https://example.com/a.png"));
            assert_eq!(p1.url.as_deref(), Some("https://example.com/b.png"));
        }
        other => panic!("expected ordered images, got {other:?}"),
    }

    // 3. Trimmed history without prior assistant tool_calls remains valid.
    let trimmed = vec![
        TemplateMessage::simple("user", "resume"),
        tool_msg(Some("old_call"), "OK"),
    ];
    assert!(validate_tool_result_references(&trimmed).is_ok());
    assert_eq!(reorder_qwen4_message_indices(&trimmed), vec![0, 1]);
}

#[test]
fn test_rsi0017_r11_stored_branching_allows_sibling_forks_and_rejects_reused_missing_unknown() {
    use std::time::Duration;

    use axum::http::HeaderMap;

    use crate::responses::ResponseInput;
    use crate::responses::responses_store::{
        ResponseStoreCommit, ResponsesStore, derive_response_scope, resolve_responses_conversation,
    };

    let store = ResponsesStore::new(16, 131_072, 32_768, Duration::from_secs(60));
    let scope = derive_response_scope(11, 3000, "rsi-q4", &HeaderMap::new(), Some("qa"));

    // Parent turn issues a real read_fixture(build.txt) tool call.
    let parent_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("Read build.txt and return the tag.".to_string()),
        true,
    )
    .unwrap();
    let mut parent_asst = TemplateMessage::simple("assistant", "");
    parent_asst.tool_calls = Some(vec![TemplateToolCall {
        id: "call_read_1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "read_fixture".to_string(),
            arguments: json!({"path": "build.txt"}),
        },
    }]);
    ResponseStoreCommit::new(
        scope.clone(),
        "resp_parent".to_string(),
        parent_conv.storable_turns,
    )
    .commit_into(&store, parent_asst)
    .unwrap();

    // 1. Two independent sibling branches forked from the SAME parent_id BOTH succeed
    //    (parent call_id is NOT globally consumed across independent forks).
    let branch_a = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_parent"),
        None,
        ResponseInput::Items(vec![json!({
            "type": "function_call_output",
            "call_id": "call_read_1",
            "output": "TAG=LIME829"
        })]),
        true,
    )
    .unwrap();
    assert!(validate_tool_result_references_with_mode(&branch_a.prompt_messages, true).is_ok());
    ResponseStoreCommit::new(
        scope.clone(),
        "resp_branch_a".to_string(),
        branch_a.storable_turns,
    )
    .commit_into(&store, TemplateMessage::simple("assistant", "LIME829"))
    .unwrap();

    let branch_b = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_parent"),
        None,
        ResponseInput::Items(vec![json!({
            "type": "function_call_output",
            "call_id": "call_read_1",
            "output": "TAG=PLUM793"
        })]),
        true,
    )
    .unwrap();
    assert!(validate_tool_result_references_with_mode(&branch_b.prompt_messages, true).is_ok());

    // 2. Unknown, missing, and duplicate call_id on parent all fail closed.
    for bad_input in [
        vec![
            json!({"type": "function_call_output", "call_id": "call_unknown_xyz", "output": "AQUA183"}),
        ],
        vec![json!({"type": "function_call_output", "output": "AQUA183"})],
        vec![json!({"type": "function_call_output", "call_id": "", "output": "AQUA183"})],
        vec![
            json!({"type": "function_call_output", "call_id": "call_read_1", "output": "LIME829"}),
            json!({"type": "function_call_output", "call_id": "call_read_1", "output": "AQUA183"}),
        ],
    ] {
        let conv = resolve_responses_conversation(
            &store,
            &scope,
            Some("resp_parent"),
            None,
            ResponseInput::Items(bad_input),
            false,
        )
        .unwrap();
        assert!(validate_tool_result_references_with_mode(&conv.prompt_messages, true).is_err());
    }

    // 3. On completed child branch_a (which ALREADY answered call_read_1 and received final
    //    assistant reply "LIME829"), reusing call_read_1, omitting call_id, or passing unknown
    //    call_id ALL fail closed — while normal user follow-up on branch_a still succeeds.
    for bad_child_input in [
        vec![
            json!({"type": "function_call_output", "call_id": "call_read_1", "output": "AQUA183"}),
        ],
        vec![json!({"type": "function_call_output", "output": "AQUA183"})],
        vec![
            json!({"type": "function_call_output", "call_id": "call_unknown_xyz", "output": "AQUA183"}),
        ],
    ] {
        let conv = resolve_responses_conversation(
            &store,
            &scope,
            Some("resp_branch_a"),
            None,
            ResponseInput::Items(bad_child_input),
            false,
        )
        .unwrap();
        let err =
            validate_tool_result_references_with_mode(&conv.prompt_messages, true).unwrap_err();
        assert!(!err.is_empty());
    }

    let ok_followup = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_branch_a"),
        None,
        ResponseInput::Text("Repeat the tag.".to_string()),
        false,
    )
    .unwrap();
    assert!(validate_tool_result_references_with_mode(&ok_followup.prompt_messages, true).is_ok());

    // 4. Stored conversation with ZERO prior tool calls also rejects spurious function_call_output
    //    when require_known_calls=true.
    let plain_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("Hello".to_string()),
        true,
    )
    .unwrap();
    ResponseStoreCommit::new(
        scope.clone(),
        "resp_plain".to_string(),
        plain_conv.storable_turns,
    )
    .commit_into(&store, TemplateMessage::simple("assistant", "Hi"))
    .unwrap();
    let spurious = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_plain"),
        None,
        ResponseInput::Items(vec![json!({
            "type": "function_call_output",
            "call_id": "call_spurious",
            "output": "AQUA183"
        })]),
        false,
    )
    .unwrap();
    assert!(validate_tool_result_references_with_mode(&spurious.prompt_messages, true).is_err());
}
