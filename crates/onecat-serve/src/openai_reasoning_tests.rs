// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tests of the reasoning split decision (`resolve_reasoning_parse`) on rendered prompts.

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::*;
use crate::parsers::ParserFamily;

fn rendered_prompt(text: &str) -> crate::chat_template::RenderedPrompt {
    crate::chat_template::RenderedPrompt {
        text: text.to_string(),
        implicit_thinking: crate::chat_template::detect_implicit_thinking(text),
        image_count: 0,
        message_order: None,
    }
}

/// Runs the chat-completions prompt path (`prepare_chat_prompt`) on one user turn and returns the
/// prepared prompt, so the tests see the flags a real request gets.
fn prepare_one_turn(
    renderer: &crate::chat_template::ChatTemplateRenderer,
    family: ParserFamily,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    kwargs: Option<serde_json::Map<String, Value>>,
) -> PreparedChatPrompt {
    let messages =
        serde_json::from_value(json!([{"role": "user", "content": "Say only the word hello."}]))
            .unwrap();
    prepare_chat_prompt(
        renderer,
        family,
        ChatPromptInput {
            messages,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            enable_thinking,
            reasoning_effort: reasoning_effort.map(str::to_string),
            chat_template_kwargs: kwargs,
            add_generation_prompt: true,
            min_pixels: None,
            max_pixels: None,
        },
    )
    .unwrap()
}

/// Splits what a model that reasoned would write after such a prompt.
fn parse_reasoned_output(
    family: ParserFamily,
    prepared: &PreparedChatPrompt,
) -> (Option<String>, String) {
    let parsed = crate::parsers::parse_complete_with_finish_stop_and_tools(
        family,
        "plan</think>hello",
        prepared.implicit_thinking,
        prepared.parse_reasoning,
        false,
        FinishReason::Stop,
        None,
        None,
    );
    (parsed.reasoning, parsed.content)
}

#[test]
fn a_template_that_always_opens_think_splits_reasoning_even_with_thinking_off() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The template appends `<think>` to the generation prompt whatever enable_thinking says, so the
    // model reasons anyway; without the split its thinking and `</think>` became the answer.
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(
            "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|><think>",
        ),
        "",
        "",
        TemplateFamily::QwenChatMl,
    );
    let prepared = prepare_one_turn(&renderer, ParserFamily::Generic, Some(false), None, None);
    assert!(prepared.rendered.text.ends_with("<|assistant|><think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::Generic, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn qwen4_with_thinking_off_but_reasoning_effort_high_splits_reasoning() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The built-in Qwen4 renderer lets an explicit reasoning_effort win over enable_thinking=false
    // (resolve_qwen4_reasoning_effort), so the prompt opens `<think>` while the request resolves
    // to thinking off.
    let renderer = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4);
    let prepared = prepare_one_turn(
        &renderer,
        ParserFamily::Qwen4,
        Some(false),
        Some("high"),
        None,
    );
    assert!(prepared.rendered.text.trim_end().ends_with("<think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::Qwen4, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn deepseek_with_thinking_kwarg_on_and_enable_thinking_off_splits_reasoning() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    // The built-in DeepSeek renderer reads chat_template_kwargs.thinking before enable_thinking
    // (resolve_deepseek_thinking), so the prompt opens `<think>` while the request resolves to
    // thinking off.
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41);
    let kwargs = json!({"thinking": true}).as_object().cloned();
    let prepared = prepare_one_turn(
        &renderer,
        ParserFamily::DeepSeekV41,
        Some(false),
        None,
        kwargs,
    );
    assert!(prepared.rendered.text.trim_end().ends_with("<think>"));
    assert!(prepared.parse_reasoning);
    assert!(prepared.implicit_thinking);
    let (reasoning, content) = parse_reasoned_output(ParserFamily::DeepSeekV41, &prepared);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "hello");
}

#[test]
fn a_template_that_honours_thinking_off_leaves_the_output_unsplit() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    let renderer = ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::Qwen4);
    let off = prepare_one_turn(&renderer, ParserFamily::Qwen4, Some(false), None, None);
    assert!(off.rendered.text.trim_end().ends_with("<think></think>"));
    assert!(!off.parse_reasoning);
    assert!(!off.implicit_thinking);
    // Thinking on keeps splitting, and the prompt opens the block.
    let on = prepare_one_turn(&renderer, ParserFamily::Qwen4, None, None, None);
    assert!(on.rendered.text.trim_end().ends_with("<think>"));
    assert!(on.parse_reasoning);
    assert!(on.implicit_thinking);
}

#[test]
fn families_that_always_split_keep_splitting_with_thinking_off() {
    let closed = rendered_prompt("assistant\n");
    for family in [
        ParserFamily::Gemma4,
        ParserFamily::Inkling2,
        ParserFamily::Mistral5,
        ParserFamily::MuseGlimmer,
    ] {
        let parse = openai_prompt::resolve_reasoning_parse(Some(false), family, &closed);
        assert!(parse.parse_reasoning);
        assert!(!parse.implicit_thinking);
    }
}
