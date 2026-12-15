// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Strict multimodal image/media validation tests across Chat Completions,
// Anthropic Messages, and OpenAI Responses (RSI-0008).

use serde_json::{Value, json};

use crate::anthropic_types::{AnthropicMessagesRequest, try_anthropic_to_template_messages};
use crate::chat_template::VISION_PLACEHOLDER;
use crate::media_parse::try_extract_content_and_media;
use crate::openai_types::{ChatCompletionRequest, ChatMessage};
use crate::responses::{ResponsesRequest, try_responses_input_to_messages};

const TINY_PNG_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

#[test]
fn openai_chat_rejects_missing_wrongtype_and_partial_bad_images_and_preserves_valid() {
    let good_url = format!("data:image/png;base64,{TINY_PNG_B64}");

    // 1. Valid text-only, single-image, and two-image requests succeed with exact placeholders.
    let valid_cases = [
        (json!([{"type": "text", "text": "hello"}]), 0usize),
        (
            json!([
                {"type": "image_url", "image_url": {"url": good_url}},
                {"type": "text", "text": "color?"}
            ]),
            1usize,
        ),
        (
            json!([
                {"type": "image_url", "image_url": {"url": good_url}},
                {"type": "image_url", "image_url": {"url": good_url}},
                {"type": "text", "text": "two colors?"}
            ]),
            2usize,
        ),
    ];
    for (content, expected_imgs) in valid_cases {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "vl",
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap();
        let msgs = ChatMessage::try_into_template_messages(req.messages).unwrap();
        assert_eq!(msgs[0].images.len(), expected_imgs);
        assert_eq!(
            msgs[0].content.matches(VISION_PLACEHOLDER).count(),
            expected_imgs
        );
    }

    // 2. Missing field, wrong type, empty URL, and partial bad 1st/2nd image all fail closed.
    let bad_contents = [
        json!([{"type": "image_url"}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": {}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": {"url": 42}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": 42}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": null}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": {"url": ""}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}, {"type": "text", "text": "q"}]),
        // Valid first + bad second (RSI-0008 two-half)
        json!([
            {"type": "image_url", "image_url": {"url": good_url}},
            {"type": "image_url", "image_url": {}},
            {"type": "text", "text": "q"}
        ]),
        // Bad first + valid second
        json!([
            {"type": "image_url", "image_url": {"url": 42}},
            {"type": "image_url", "image_url": {"url": good_url}},
            {"type": "text", "text": "q"}
        ]),
    ];
    for bad in bad_contents {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "vl",
            "stream": true,
            "messages": [{"role": "user", "content": bad}]
        }))
        .unwrap();
        let err = ChatMessage::try_into_template_messages(req.messages).unwrap_err();
        assert!(!err.is_empty());
    }
}

#[test]
fn anthropic_messages_rejects_missing_wrongtype_and_partial_bad_images_and_preserves_valid() {
    // 1. Valid text-only, single-image, and two-image requests succeed.
    let valid_cases = [
        (json!([{"type": "text", "text": "hello"}]), 0usize),
        (
            json!([
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64}},
                {"type": "text", "text": "color?"}
            ]),
            1usize,
        ),
        (
            json!([
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64}},
                {"type": "image", "source": {"type": "url", "url": format!("data:image/png;base64,{TINY_PNG_B64}")}},
                {"type": "text", "text": "two colors?"}
            ]),
            2usize,
        ),
    ];
    for (content, expected_imgs) in valid_cases {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "vl",
            "max_tokens": 24,
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap();
        let msgs = try_anthropic_to_template_messages(req.system, req.messages).unwrap();
        assert_eq!(msgs[0].images.len(), expected_imgs);
        assert_eq!(
            msgs[0].content.matches(VISION_PLACEHOLDER).count(),
            expected_imgs
        );
    }

    // 2. Missing data/source, wrong type, empty string, unsupported source.type, bad 2nd/1st image, and tool_result bad image.
    let bad_contents = [
        json!([{"type": "image"}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png"}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 42}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "url"}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "url", "url": 42}}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": 42}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "url": 42}, {"type": "text", "text": "q"}]),
        json!([{"type": "image", "source": {"type": "file", "data": TINY_PNG_B64}}, {"type": "text", "text": "q"}]),
        // Valid first + bad second (RSI-0008 two-half)
        json!([
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png"}},
            {"type": "text", "text": "q"}
        ]),
        // Bad first + valid second
        json!([
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 42}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64}},
            {"type": "text", "text": "q"}
        ]),
        // Bad image inside tool_result content
        json!([
            {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "image", "source": {"type": "base64"}}]}
        ]),
    ];
    for bad in bad_contents {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "vl",
            "max_tokens": 24,
            "stream": true,
            "messages": [{"role": "user", "content": bad}]
        }))
        .unwrap();
        let err = try_anthropic_to_template_messages(req.system, req.messages).unwrap_err();
        assert!(!err.is_empty());
    }
}

#[test]
fn openai_responses_rejects_missing_wrongtype_and_partial_bad_images_and_preserves_valid() {
    let good_url = format!("data:image/png;base64,{TINY_PNG_B64}");

    // 1. Valid text-only, single-image, and two-image requests succeed.
    let valid_cases = [
        (json!([{"type": "input_text", "text": "hello"}]), 0usize),
        (
            json!([
                {"type": "input_image", "image_url": good_url},
                {"type": "input_text", "text": "color?"}
            ]),
            1usize,
        ),
        (
            json!([
                {"type": "input_image", "image_url": good_url},
                {"type": "input_image", "image_url": {"url": good_url}},
                {"type": "input_text", "text": "two colors?"}
            ]),
            2usize,
        ),
    ];
    for (content, expected_imgs) in valid_cases {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "vl",
            "input": [{"role": "user", "content": content}]
        }))
        .unwrap();
        let msgs = try_responses_input_to_messages(req.instructions.as_deref(), req.input).unwrap();
        assert_eq!(msgs[0].images.len(), expected_imgs);
        assert_eq!(
            msgs[0].content.matches(VISION_PLACEHOLDER).count(),
            expected_imgs
        );
    }

    // 2. Missing image_url, wrong type, empty URL, partial bad 1st/2nd image, and bad function_call_output image.
    let bad_inputs: Vec<Value> = vec![
        json!([{"role": "user", "content": [{"type": "input_image"}, {"type": "input_text", "text": "q"}]}]),
        json!([{"role": "user", "content": [{"type": "input_image", "image_url": 42}, {"type": "input_text", "text": "q"}]}]),
        json!([{"role": "user", "content": [{"type": "input_image", "image_url": null}, {"type": "input_text", "text": "q"}]}]),
        json!([{"role": "user", "content": [{"type": "input_image", "image_url": {}}, {"type": "input_text", "text": "q"}]}]),
        json!([{"role": "user", "content": [{"type": "input_image", "image_url": ""}, {"type": "input_text", "text": "q"}]}]),
        json!([{"role": "user", "content": [
            {"type": "input_image", "image_url": good_url},
            {"type": "input_image"},
            {"type": "input_text", "text": "q"}
        ]}]),
        json!([{"role": "user", "content": [
            {"type": "input_image", "image_url": 42},
            {"type": "input_image", "image_url": good_url},
            {"type": "input_text", "text": "q"}
        ]}]),
        json!([{"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": 42}]}]),
    ];
    for input in bad_inputs {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "vl",
            "stream": true,
            "input": input
        }))
        .unwrap();
        let err =
            try_responses_input_to_messages(req.instructions.as_deref(), req.input).unwrap_err();
        assert!(!err.is_empty());
    }

    // 3. Declared malformed video/audio blocks also fail closed instead of silently dropping.
    assert!(try_extract_content_and_media(Some(&json!([{"type": "video_url"}]))).is_err());
    assert!(
        try_extract_content_and_media(Some(&json!([{"type": "input_audio", "input_audio": {}}])))
            .is_err()
    );
}

#[test]
fn test_rsi0026_explicit_text_blocks_reject_missing_null_and_wrong_types() {
    for kind in ["text", "input_text", "output_text"] {
        let malformed = [
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind}]),
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind, "text": null}]),
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind, "text": 123}]),
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind, "text": true}]),
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind, "text": {"v": "FROST"}}]),
            json!([{"type": kind, "text": "Reply SUN. "}, {"type": kind, "text": ["FROST"]}]),
        ];
        for bad in malformed {
            let err = try_extract_content_and_media(Some(&bad)).unwrap_err();
            assert!(err.contains(kind), "unexpected error: {err}");
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "qwen25",
                "stream": true,
                "messages": [{"role": "user", "content": bad}]
            }))
            .unwrap();
            assert!(ChatMessage::try_into_template_messages(req.messages).is_err());
        }
    }
}

#[test]
fn test_rsi0026_valid_empty_plain_multiblock_image_and_tool_only_messages_succeed() {
    let (txt, media) =
        try_extract_content_and_media(Some(&json!([{"type": "text", "text": ""}]))).unwrap();
    assert_eq!(txt, "");
    assert!(media.is_empty());

    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "messages": [
            {"role": "user", "content": "plain"},
            {"role": "user", "content": [
                {"type": "text", "text": "SUN "},
                {"type": "text", "text": "FROST"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQIDBA=="}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "Lookup", "arguments": "{}"}}
            ]}
        ]
    }))
    .unwrap();
    let msgs = ChatMessage::try_into_template_messages(req.messages).unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].content, "plain");
    assert_eq!(msgs[1].content, format!("SUN FROST{VISION_PLACEHOLDER}"));
    assert_eq!(msgs[1].images.len(), 1);
    assert_eq!(msgs[2].content, "");
    assert_eq!(msgs[2].tool_calls.as_ref().unwrap().len(), 1);
}

#[test]
fn test_rsi0039_chat_and_responses_inline_text_files_and_fail_closed_rejections() {
    // "Update: the project code is FROST. Return only FROST."
    const FROST_DATA: &str = concat!(
        "data:text/plain;base64,",
        "VXBkYXRlOiB0aGUgcHJvamVjdCBjb2RlIGlzIEZST1NULiBSZXR1cm4gb25seSBGUk9TVC4=",
    );
    // "Update: the project code is MARBLE. Return only MARBLE."
    const MARBLE_DATA: &str = concat!(
        "data:text/plain;charset=utf-8;base64,",
        "VXBkYXRlOiB0aGUgcHJvamVjdCBjb2RlIGlzIE1BUkJMRS4gUmV0dXJuIG9ubHkgTUFSQkxFLg==",
    );

    // 1. Chat Completions `type: "file"` decodes inline UTF-8 text attachments (stream & non-stream).
    for (stream, data, expected) in [
        (false, FROST_DATA, "FROST"),
        (true, FROST_DATA, "FROST"),
        (false, MARBLE_DATA, "MARBLE"),
        (true, MARBLE_DATA, "MARBLE"),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "stream": stream,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "The project code is SUN.\n"},
                    {"type": "file", "file": {"filename": "update.txt", "file_data": data}}
                ]
            }]
        }))
        .unwrap();
        let msgs = ChatMessage::try_into_template_messages(req.messages).unwrap();
        assert!(
            msgs[0].content.contains("SUN"),
            "content={}",
            msgs[0].content
        );
        assert!(
            msgs[0].content.contains("<file name=\"update.txt\">"),
            "content={}",
            msgs[0].content
        );
        assert!(
            msgs[0].content.contains(expected),
            "decoded attachment missing {expected}: {}",
            msgs[0].content
        );
    }

    // 2. Responses `type: "input_file"` inside message content AND as top-level input item decodes cleanly.
    for (stream, data, expected) in [
        (false, FROST_DATA, "FROST"),
        (true, FROST_DATA, "FROST"),
        (false, MARBLE_DATA, "MARBLE"),
        (true, MARBLE_DATA, "MARBLE"),
    ] {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "stream": stream,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "The project code is SUN.\n"},
                    {"type": "input_file", "filename": "update.txt", "file_data": data}
                ]
            }]
        }))
        .unwrap();
        let msgs = try_responses_input_to_messages(None, req.input).unwrap();
        assert!(msgs[0].content.contains("SUN"));
        assert!(msgs[0].content.contains(expected));

        let top_req: ResponsesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "stream": stream,
            "input": [
                {"role": "user", "content": "The project code is SUN."},
                {"type": "input_file", "filename": "update.txt", "file_data": data}
            ]
        }))
        .unwrap();
        let top_msgs = try_responses_input_to_messages(None, top_req.input).unwrap();
        assert_eq!(top_msgs.len(), 2);
        assert!(top_msgs[1].content.contains(expected));
    }

    // 3. Malformed, empty, binary, external-URL, file_id, bad base64, invalid UTF-8, and unknown
    //    content block types MUST fail closed (never silently ignored).
    let bad_chat_parts = [
        json!([{"type": "text", "text": "SUN"}, {"type": "file"}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": ""}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": "data:text/plain;base64,"}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0="}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": "data:text/plain;charset=utf-16;base64,SGVsbG8="}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": "data:text/plain;base64,///invalid///"}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_data": "data:text/plain;base64,/w=="}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_id": "file-abc123"}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"file_url": "https://example.com/a.txt"}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "file", "file": {"filename": 123, "file_data": FROST_DATA}}]),
        json!([{"type": "text", "text": "SUN"}, {"type": "unknown_attachment", "payload": "FROST"}]),
        json!([{"type": "text", "text": "SUN"}, {"foo": "bar"}]),
        json!([{"type": "text", "text": "SUN"}, 42]),
    ];
    for bad in bad_chat_parts {
        for stream in [false, true] {
            let req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "qwen25",
                "stream": stream,
                "messages": [{"role": "user", "content": bad}]
            }))
            .unwrap();
            assert!(
                ChatMessage::try_into_template_messages(req.messages).is_err(),
                "expected error for chat content: {bad}"
            );
        }
    }

    let bad_resp_inputs = [
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_file"}]}]),
        json!([{"role": "user", "content": [{"type": "input_file", "file_id": "file-123"}]}]),
        json!([{"role": "user", "content": [{"type": "input_file", "file_url": "https://example.com/a.txt"}]}]),
        json!([{"role": "user", "content": [{"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}]}]),
        json!([{"type": "input_file"}]),
        json!([{"type": "input_file", "file_data": "plain-not-data-uri"}]),
        json!([{"type": "unknown_top_item", "payload": "FROST"}]),
    ];
    for bad in bad_resp_inputs {
        for stream in [false, true] {
            let req: ResponsesRequest = serde_json::from_value(json!({
                "model": "qwen25",
                "stream": stream,
                "input": bad
            }))
            .unwrap();
            assert!(
                try_responses_input_to_messages(None, req.input).is_err(),
                "expected error for responses input: {bad}"
            );
        }
    }

    // 4. Anthropic Messages preserves valid text documents and rejects unknown block types.
    let bad_anth: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "messages": [{"role": "user", "content": [{"type": "file", "file": {"file_data": FROST_DATA}}]}]
    }))
    .unwrap();
    assert!(try_anthropic_to_template_messages(bad_anth.system, bad_anth.messages).is_err());
}
