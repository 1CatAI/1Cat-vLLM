// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for sampling defaults, validation, document blocks & ThinkingBudgetMask.

use serde_json::json;

use super::*;

#[test]
fn default_sampling_honors_generation_config_and_explicit_greedy() {
    let cfg = DefaultSamplingConfig::from_json(&json!({
        "do_sample": true,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.5
    }));
    // Omitted client fields inherit generation_config.json defaults.
    assert_eq!(
        cfg.apply(None, None, None, None, None),
        (Some(0.6), Some(0.95), Some(20), None, Some(0.5))
    );
    // Explicit temperature=0.0 stays pure greedy without injecting top_p/top_k/penalties.
    assert_eq!(
        cfg.apply(Some(0.0), None, None, None, None),
        (Some(0.0), None, None, None, None)
    );
    // Explicit do_sample=false disables sampling defaults.
    let greedy = DefaultSamplingConfig::from_json(&json!({"do_sample": false, "temperature": 0.7}));
    assert_eq!(
        greedy.apply(None, None, None, None, None),
        (None, None, None, None, None)
    );
}

#[test]
fn document_block_extracts_text_and_rejects_binary_pdf_cleanly() {
    let txt = extract_anthropic_document_text(
        Some(&json!({"type": "text", "data": "hello world"})),
        Some("readme.txt"),
    )
    .unwrap();
    assert!(txt.contains("readme.txt") && txt.contains("hello world"));

    let b64_txt = extract_anthropic_document_text(
        Some(&json!({"type": "base64", "media_type": "text/plain", "data": "aGVsbG8="})),
        None,
    )
    .unwrap();
    assert_eq!(b64_txt, "hello");

    let err = extract_anthropic_document_text(
        Some(&json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="})),
        None,
    )
    .unwrap_err();
    assert!(err.contains("application/pdf"));
}

#[test]
fn thinking_budget_mask_forces_close_tag_at_budget() {
    let mask = ThinkingBudgetMask::new(2, 3, "</think>", true, None);
    assert!(mask.allowed_token_mask("step0", 16).is_none());
    assert!(mask.allowed_token_mask("step0 step1", 16).is_none());
    let forced = mask.allowed_token_mask("step0 step1 step2", 16).unwrap();
    assert_eq!(forced[3], 1);
    assert_eq!(forced.iter().filter(|&&v| v == 1).count(), 1);
    // Once </think> appears, mask stops constraining.
    assert!(mask.allowed_token_mask("step0</think>answer", 16).is_none());
}

#[test]
fn validate_sampling_input_rejects_invalid_and_accepts_valid() {
    assert!(validate_sampling_input(&SamplingValidationInput::default()).is_ok());
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            min_p: Some(0.0),
            repetition_penalty: Some(1.1),
            presence_penalty: Some(-2.0),
            frequency_penalty: Some(2.0),
            max_tokens: Some(1),
            n: Some(1),
            ..SamplingValidationInput::default()
        })
        .is_ok()
    );
    for bad in [
        SamplingValidationInput {
            temperature: Some(-0.1),
            ..Default::default()
        },
        SamplingValidationInput {
            temperature: Some(f32::NAN),
            ..Default::default()
        },
        SamplingValidationInput {
            top_p: Some(0.0),
            ..Default::default()
        },
        SamplingValidationInput {
            top_p: Some(1.1),
            ..Default::default()
        },
        SamplingValidationInput {
            min_p: Some(-0.01),
            ..Default::default()
        },
        SamplingValidationInput {
            min_p: Some(1.01),
            ..Default::default()
        },
        SamplingValidationInput {
            repetition_penalty: Some(0.0),
            ..Default::default()
        },
        SamplingValidationInput {
            presence_penalty: Some(2.5),
            ..Default::default()
        },
        SamplingValidationInput {
            frequency_penalty: Some(-2.5),
            ..Default::default()
        },
        SamplingValidationInput {
            frequency_penalty: Some(f32::INFINITY),
            ..Default::default()
        },
        SamplingValidationInput {
            max_tokens: Some(0),
            ..Default::default()
        },
        SamplingValidationInput {
            n: Some(0),
            ..Default::default()
        },
    ] {
        assert!(
            validate_sampling_input(&bad).is_err(),
            "should fail: {bad:?}"
        );
    }
    let mut bad_bias = HashMap::new();
    bad_bias.insert("1".to_string(), f32::NAN);
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&bad_bias),
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn family_close_think_token_and_step0_open_and_spec_verify() {
    let vocab: Vec<String> = vec![
        "<|content_thinking|>".into(),
        "<|end_message|>".into(),
        "<think>".into(),
        "</think>".into(),
        "<channel|>".into(),
        "{".into(),
    ];
    assert_eq!(
        find_close_think_token_for_family(&vocab, ParserFamily::Inkling2),
        Some((1, "<|end_message|>"))
    );
    assert_eq!(
        find_close_think_token_for_family(&vocab, ParserFamily::Gemma4),
        Some((4, "<channel|>"))
    );
    assert_eq!(
        find_open_think_token_for_family(&vocab, ParserFamily::Qwen),
        Some(2)
    );

    struct OnlyBraceMask;
    impl TokenMaskProvider for OnlyBraceMask {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            let mut m = vec![0u8; vocab_size];
            m[5] = 1;
            Some(m)
        }
        fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
            vec![5]
        }
        fn spec_verify_bitmasks(
            &self,
            _prefix: &str,
            draft_tokens: &[i32],
            vocab_size: usize,
        ) -> Option<Vec<Option<Vec<u32>>>> {
            Some(vec![
                Some(single_token_bitmask(5, vocab_size));
                draft_tokens.len() + 1
            ])
        }
    }

    // Non-implicit thinking: step 0 must allow explicit `<think>` (token 2) alongside `{` (token 5).
    let explicit = ThinkingBudgetMask::new(2, 3, "</think>", false, Some(Arc::new(OnlyBraceMask)))
        .with_open_think_token(Some(2));
    let step0 = explicit.allowed_token_bitmask("", 16).unwrap();
    assert_ne!(step0[0] & (1 << 2), 0, "step 0 must allow <think>");
    assert_ne!(step0[0] & (1 << 5), 0, "step 0 must still allow inner {{");
    assert!(explicit.forced_tokens("", 16).is_empty());

    // Implicit thinking spec_verify_bitmasks: budget=2, drafts=[0, 0, 0] -> pos 0,1 None, pos 2,3 force close (3).
    let spec_mask = ThinkingBudgetMask::new(2, 3, "</think>", true, Some(Arc::new(OnlyBraceMask)));
    assert!(!spec_mask.supports_spec_verify("thinking"));
    assert!(spec_mask.supports_spec_verify("done</think>"));
    let verify = spec_mask
        .spec_verify_bitmasks("thinking", &[0, 0, 0], 16)
        .unwrap();
    assert_eq!(verify.len(), 4);
    assert!(verify[0].is_none());
    assert!(verify[1].is_none());
    assert_eq!(verify[2].as_deref(), Some(&[1u32 << 3][..]));
    assert_eq!(verify[3].as_deref(), Some(&[1u32 << 3][..]));

    // Mid-round close tag at draft[0] = 3 engages inner mask at pos 1 and 2.
    let mid = spec_mask
        .spec_verify_bitmasks("thinking", &[3, 5], 16)
        .unwrap();
    assert_eq!(mid.len(), 3);
    assert!(mid[0].is_none());
    assert_eq!(mid[1].as_deref(), Some(&[1u32 << 5][..]));
    assert_eq!(mid[2].as_deref(), Some(&[1u32 << 5][..]));

    // After thinking closes, spec_verify_bitmasks delegates directly to inner.
    let post = spec_mask
        .spec_verify_bitmasks("done</think>", &[5], 16)
        .unwrap();
    assert_eq!(post.len(), 2);
    assert_eq!(post[0].as_deref(), Some(&[1u32 << 5][..]));
    assert_eq!(post[1].as_deref(), Some(&[1u32 << 5][..]));
}

#[test]
fn omitted_seed_varies_across_requests_while_explicit_seed_stays_deterministic() {
    let make_input = |seed: Option<u64>| SamplingInput {
        temperature: Some(0.8),
        top_p: Some(0.95),
        top_k: None,
        max_tokens: 64,
        stop_strings: Vec::new(),
        seed,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        min_p: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        n: Some(1),
        session_id: None,
    };

    let fixed_a = build_sampling_params(make_input(Some(12345)));
    let fixed_b = build_sampling_params(make_input(Some(12345)));
    assert_eq!(fixed_a.seed, 12345);
    assert_eq!(fixed_b.seed, 12345);

    let seeds: std::collections::HashSet<u64> = (0..8)
        .map(|_| build_sampling_params(make_input(None)).seed)
        .collect();
    assert!(
        seeds.len() >= 2,
        "omitted seed must not collapse to a constant default across requests"
    );
}

#[test]
fn openai_thinking_token_budget_deserializes_aliases_and_resolves_controls() {
    use crate::anthropic_types::AnthropicThinkingConfig;
    use crate::openai_types::ChatCompletionRequest;

    for field in [
        "thinking_token_budget",
        "thinking_budget",
        "max_thinking_tokens",
    ] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"{field}":64}}"#);
        let req: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        assert_eq!(req.thinking_token_budget, Some(64), "field={field}");
        assert_eq!(
            resolve_openai_thinking_controls(req.enable_thinking, req.thinking_token_budget, None),
            (None, Some(64))
        );
    }

    // Zero budget without explicit enable_thinking disables thinking cleanly.
    assert_eq!(
        resolve_openai_thinking_controls(None, Some(0), None),
        (Some(false), None)
    );
    // Explicit enable_thinking=false suppresses any budget.
    assert_eq!(
        resolve_openai_thinking_controls(Some(false), Some(128), None),
        (Some(false), None)
    );
    // Anthropic-style `thinking` object also works on OpenAI chat completions.
    let th = AnthropicThinkingConfig {
        kind: "enabled".to_string(),
        budget_tokens: Some(48),
    };
    assert_eq!(
        resolve_openai_thinking_controls(None, None, Some(&th)),
        (Some(true), Some(48))
    );
    // `wrap_thinking_budget` forces close tag at the budget boundary.
    let wrapped = wrap_thinking_budget(None, Some(2), Some((9, "</think>")), None, true)
        .expect("budget mask must wrap when close token exists");
    assert!(wrapped.allowed_token_bitmask("step0", 16).is_none());
    assert!(wrapped.allowed_token_bitmask("step1", 16).is_none());
    assert_eq!(
        wrapped.allowed_token_bitmask("step2", 16).as_deref(),
        Some(&[1u32 << 9][..])
    );
}

#[test]
fn deepseek_v41_family_fallback_and_extended_defaults() {
    let missing = std::path::Path::new("/nonexistent/1cat-dsv41-model-dir");
    let dsv41 =
        DefaultSamplingConfig::from_model_dirs_for_family(missing, missing, "deepseek_v41", false);
    assert_eq!(dsv41.temperature, Some(1.0));
    assert_eq!(dsv41.top_p, Some(1.0));

    // `--default-greedy` always suppresses family fallbacks.
    let forced_greedy =
        DefaultSamplingConfig::from_model_dirs_for_family(missing, missing, "deepseek_v41", true);
    assert_eq!(forced_greedy, DefaultSamplingConfig::default());

    // Unrelated families without generation_config.json remain untouched.
    assert_eq!(
        DefaultSamplingConfig::from_model_dirs_for_family(missing, missing, "qwen3", false),
        DefaultSamplingConfig::default()
    );

    // `from_json` parses `min_p` and `frequency_penalty`, and `apply_input` respects explicit T=0.
    let cfg = DefaultSamplingConfig::from_json(&json!({
        "temperature": 1.0,
        "top_p": 0.95,
        "min_p": 0.05,
        "frequency_penalty": 0.25
    }));
    let sampled = build_sampling_params_with_defaults(&cfg, SamplingInput::default());
    assert_eq!(sampled.temperature, 1.0);
    assert_eq!(sampled.top_p, 0.95);
    assert_eq!(sampled.min_p, 0.05);
    assert_eq!(sampled.frequency_penalty, 0.25);

    let greedy = build_sampling_params_with_defaults(
        &cfg,
        SamplingInput {
            temperature: Some(0.0),
            ..Default::default()
        },
    );
    assert_eq!(greedy.temperature, 0.0);
    assert_eq!(greedy.top_p, 1.0);
    assert_eq!(greedy.min_p, 0.0);
    assert_eq!(greedy.frequency_penalty, 0.0);
}

#[test]
fn mistral5_family_fallback_defaults_and_greedy_override() {
    let missing = std::path::Path::new("/nonexistent/1cat-mistral5-model-dir");
    for hint in [
        "mistral5",
        "Mistral5ForConditionalGeneration",
        "Mistral5ForCausalLM",
        "mistral-5",
        "nemochonk",
    ] {
        let cfg = DefaultSamplingConfig::from_model_dirs_for_family(missing, missing, hint, false);
        assert_eq!(cfg.temperature, Some(1.0), "hint={hint}");
        assert_eq!(cfg.top_p, Some(1.0), "hint={hint}");
        assert_eq!(cfg.min_p, Some(0.005), "hint={hint}");
        let params = build_sampling_params_with_defaults(&cfg, SamplingInput::default());
        assert_eq!(params.temperature, 1.0, "hint={hint}");
        assert_eq!(params.top_p, 1.0, "hint={hint}");
        assert_eq!(params.min_p, 0.005, "hint={hint}");
    }

    // `--default-greedy` suppresses the Mistral 5 family fallback.
    assert_eq!(
        DefaultSamplingConfig::from_model_dirs_for_family(missing, missing, "mistral5", true),
        DefaultSamplingConfig::default()
    );

    // Explicit `temperature=0` stays pure greedy (`min_p == 0.0`).
    let m5 = DefaultSamplingConfig::family_fallback("mistral5");
    let greedy = build_sampling_params_with_defaults(
        &m5,
        SamplingInput {
            temperature: Some(0.0),
            ..Default::default()
        },
    );
    assert_eq!(greedy.temperature, 0.0);
    assert_eq!(greedy.top_p, 1.0);
    assert_eq!(greedy.min_p, 0.0);
}
