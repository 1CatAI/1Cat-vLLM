// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified streaming tool-call parser facade & comprehensive unit tests.

use std::sync::Arc;

use uuid::Uuid;

use super::dsml::{DsmlStreamParser, InklingToolStreamParser};
use super::gemma4::Gemma4ToolStreamParser;
use super::hermes::HermesQwenStreamParser;
use super::mistral_tools::MistralToolStreamParser;
use super::muse_glimmer::MuseGlimmerAtemStreamParser;
use super::tool_schema::ToolParamSchemaIndex;

/// Supported model-family tool call wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolParserKind {
    None,
    HermesQwen,
    DeepSeekV41,
    DeepSeekV32V4,
    Inkling2,
    Gemma4,
    Mistral,
    MuseGlimmer,
}

/// Incremental tool-call or visible text event emitted while streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolDelta {
    Text(String),
    Start {
        index: usize,
        id: String,
        name: String,
    },
    ArgsDelta {
        index: usize,
        delta: String,
    },
    Complete {
        index: usize,
    },
}

pub(crate) fn make_tool_call_id() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..24])
}

/// Unified streaming tool-call parser dispatching to the active dialect.
pub struct ToolCallStreamParser {
    inner: ParserInner,
}

#[derive(Default)]
struct DualToolReindexer {
    next_index: usize,
    dsml_map: Vec<Option<usize>>,
    hermes_map: Vec<Option<usize>>,
}

impl DualToolReindexer {
    fn remap(&mut self, from_dsml: bool, ev: ToolDelta) -> ToolDelta {
        let map = if from_dsml {
            &mut self.dsml_map
        } else {
            &mut self.hermes_map
        };
        match ev {
            ToolDelta::Text(t) => ToolDelta::Text(t),
            ToolDelta::Start { index, id, name } => {
                let assigned = self.next_index;
                self.next_index += 1;
                if map.len() <= index {
                    map.resize(index + 1, None);
                }
                map[index] = Some(assigned);
                ToolDelta::Start {
                    index: assigned,
                    id,
                    name,
                }
            }
            ToolDelta::ArgsDelta { index, delta } => {
                let mapped = map.get(index).copied().flatten().unwrap_or(index);
                ToolDelta::ArgsDelta {
                    index: mapped,
                    delta,
                }
            }
            ToolDelta::Complete { index } => {
                let mapped = map.get(index).copied().flatten().unwrap_or(index);
                ToolDelta::Complete { index: mapped }
            }
        }
    }
}

enum ParserInner {
    None,
    HermesQwen(HermesQwenStreamParser),
    DsmlOrHermes(Box<(DsmlStreamParser, HermesQwenStreamParser, DualToolReindexer)>),
    Inkling(InklingToolStreamParser),
    Gemma4(Gemma4ToolStreamParser),
    Mistral(MistralToolStreamParser),
    MuseGlimmer(MuseGlimmerAtemStreamParser),
}

impl ToolCallStreamParser {
    pub fn new(kind: ToolParserKind) -> Self {
        Self::with_tool_schemas(kind, None)
    }

    pub fn with_tool_schemas(
        kind: ToolParserKind,
        tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
    ) -> Self {
        let inner = match kind {
            ToolParserKind::None => ParserInner::None,
            ToolParserKind::HermesQwen => {
                ParserInner::HermesQwen(HermesQwenStreamParser::with_tool_schemas(tool_schemas))
            }
            ToolParserKind::DeepSeekV41 => ParserInner::DsmlOrHermes(Box::new((
                DsmlStreamParser::new_v41(tool_schemas.clone()),
                HermesQwenStreamParser::with_tool_schemas(tool_schemas),
                DualToolReindexer::default(),
            ))),
            ToolParserKind::DeepSeekV32V4 => ParserInner::DsmlOrHermes(Box::new((
                DsmlStreamParser::new_v32_v4(tool_schemas.clone()),
                HermesQwenStreamParser::with_tool_schemas(tool_schemas),
                DualToolReindexer::default(),
            ))),
            ToolParserKind::Inkling2 => ParserInner::Inkling(InklingToolStreamParser::new(true)),
            ToolParserKind::Gemma4 => ParserInner::Gemma4(Gemma4ToolStreamParser::new()),
            ToolParserKind::Mistral => ParserInner::Mistral(MistralToolStreamParser::new()),
            ToolParserKind::MuseGlimmer => {
                ParserInner::MuseGlimmer(MuseGlimmerAtemStreamParser::new(true, tool_schemas))
            }
        };
        Self { inner }
    }

    pub(crate) fn new_inkling_text_only() -> Self {
        Self {
            inner: ParserInner::Inkling(InklingToolStreamParser::new(false)),
        }
    }

    pub(crate) fn new_muse_glimmer_text_only() -> Self {
        Self {
            inner: ParserInner::MuseGlimmer(MuseGlimmerAtemStreamParser::new(false, None)),
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        match &self.inner {
            ParserInner::None => false,
            ParserInner::HermesQwen(p) => p.has_in_flight_tool_call(),
            ParserInner::DsmlOrHermes(inner) => {
                let (dsml, hermes, _) = &**inner;
                dsml.has_in_flight_tool_call() || hermes.has_in_flight_tool_call()
            }
            ParserInner::Inkling(p) => p.has_in_flight_tool_call(),
            ParserInner::Gemma4(p) => p.has_in_flight_tool_call(),
            ParserInner::Mistral(p) => p.has_in_flight_tool_call(),
            ParserInner::MuseGlimmer(p) => p.has_in_flight_tool_call(),
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        let raw = match &mut self.inner {
            ParserInner::None => vec![ToolDelta::Text(delta.to_string())],
            ParserInner::HermesQwen(p) => p.push(delta),
            ParserInner::DsmlOrHermes(inner) => {
                let (dsml, hermes, reidx) = &mut **inner;
                let mut out = Vec::new();
                for ev in dsml.push(delta) {
                    match ev {
                        ToolDelta::Text(t) => {
                            for hev in hermes.push(&t) {
                                out.push(reidx.remap(false, hev));
                            }
                        }
                        other => out.push(reidx.remap(true, other)),
                    }
                }
                out
            }
            ParserInner::Inkling(p) => p.push(delta),
            ParserInner::Gemma4(p) => p.push(delta),
            ParserInner::Mistral(p) => p.push(delta),
            ParserInner::MuseGlimmer(p) => p.push(delta),
        };
        coalesce_tool_deltas(raw)
    }

    pub fn finish(&mut self) -> Vec<ToolDelta> {
        let raw = match &mut self.inner {
            ParserInner::None => Vec::new(),
            ParserInner::HermesQwen(p) => p.finish(),
            ParserInner::DsmlOrHermes(inner) => {
                let (dsml, hermes, reidx) = &mut **inner;
                let mut out = Vec::new();
                for ev in dsml.finish() {
                    match ev {
                        ToolDelta::Text(t) => {
                            for hev in hermes.push(&t) {
                                out.push(reidx.remap(false, hev));
                            }
                        }
                        other => out.push(reidx.remap(true, other)),
                    }
                }
                for hev in hermes.finish() {
                    out.push(reidx.remap(false, hev));
                }
                out
            }
            ParserInner::Inkling(p) => p.finish(),
            ParserInner::Gemma4(p) => p.finish(),
            ParserInner::Mistral(p) => p.finish(),
            ParserInner::MuseGlimmer(p) => p.finish(),
        };
        coalesce_tool_deltas(raw)
    }

    pub fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let raw = match &mut self.inner {
            ParserInner::None => Vec::new(),
            ParserInner::HermesQwen(p) => p.finish_truncated(),
            ParserInner::DsmlOrHermes(inner) => {
                let (dsml, hermes, reidx) = &mut **inner;
                let mut out = Vec::new();
                for ev in dsml.finish_truncated() {
                    match ev {
                        ToolDelta::Text(t) => {
                            for hev in hermes.push(&t) {
                                out.push(reidx.remap(false, hev));
                            }
                        }
                        other => out.push(reidx.remap(true, other)),
                    }
                }
                for hev in hermes.finish_truncated() {
                    out.push(reidx.remap(false, hev));
                }
                out
            }
            ParserInner::Inkling(p) => p.finish_truncated(),
            ParserInner::Gemma4(p) => p.finish_truncated(),
            ParserInner::Mistral(p) => p.finish_truncated(),
            ParserInner::MuseGlimmer(p) => p.finish_truncated(),
        };
        coalesce_tool_deltas(raw)
    }
}

fn coalesce_tool_deltas(items: Vec<ToolDelta>) -> Vec<ToolDelta> {
    let mut merged: Vec<ToolDelta> = Vec::with_capacity(items.len());
    for item in items {
        match (merged.last_mut(), item) {
            (Some(ToolDelta::Text(prev)), ToolDelta::Text(next)) => prev.push_str(&next),
            (
                Some(ToolDelta::ArgsDelta {
                    index: pi,
                    delta: pd,
                }),
                ToolDelta::ArgsDelta {
                    index: ni,
                    delta: nd,
                },
            ) if *pi == ni => {
                pd.push_str(&nd);
            }
            (_, other) => merged.push(other),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[derive(Debug, PartialEq)]
    struct CollectedCall {
        index: usize,
        name: String,
        args: String,
        completed: bool,
    }

    fn run_tool_stream(kind: ToolParserKind, chunks: &[&str]) -> (String, Vec<CollectedCall>) {
        let mut parser = ToolCallStreamParser::new(kind);
        let mut text = String::new();
        let mut calls: Vec<CollectedCall> = Vec::new();

        let mut apply = |events: Vec<ToolDelta>| {
            for ev in events {
                match ev {
                    ToolDelta::Text(t) => text.push_str(&t),
                    ToolDelta::Start { index, id, name } => {
                        assert!(id.starts_with("call_"));
                        assert_eq!(calls.len(), index);
                        calls.push(CollectedCall {
                            index,
                            name,
                            args: String::new(),
                            completed: false,
                        });
                    }
                    ToolDelta::ArgsDelta { index, delta } => {
                        calls[index].args.push_str(&delta);
                    }
                    ToolDelta::Complete { index } => {
                        calls[index].completed = true;
                    }
                }
            }
        };

        for ch in chunks {
            apply(parser.push(ch));
        }
        apply(parser.finish());
        (text, calls)
    }

    #[test]
    fn test_hermes_qwen_json_1byte_and_sequential() {
        let full = "Checking weather.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"meta\": {\"code\": \"fn() {}\"}}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"Asia/Tokyo\"}}\n</tool_call>";
        let chars: Vec<String> = full.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let (text, calls) = run_tool_stream(ToolParserKind::HermesQwen, &refs);
        assert_eq!(text, "Checking weather.\n\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].completed);
        let a0: Value = serde_json::from_str(&calls[0].args).unwrap();
        assert_eq!(a0, json!({"city": "Tokyo", "meta": {"code": "fn() {}"}}));
        assert_eq!(calls[1].name, "get_time");
        assert!(calls[1].completed);
        let a1: Value = serde_json::from_str(&calls[1].args).unwrap();
        assert_eq!(a1, json!({"tz": "Asia/Tokyo"}));
    }

    #[test]
    fn test_qwen_xml_tool_call_streaming() {
        let full = "Sure.<tool_call>\n<function=search_docs>\n<parameter=query>\nSM70 GEMM\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>";
        let chunks: Vec<&str> = full
            .as_bytes()
            .chunks(2)
            .map(|b| std::str::from_utf8(b).unwrap())
            .collect();
        let (text, calls) = run_tool_stream(ToolParserKind::HermesQwen, &chunks);
        assert_eq!(text, "Sure.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search_docs");
        assert!(calls[0].completed);
        let args: Value = serde_json::from_str(&calls[0].args).unwrap();
        assert_eq!(args, json!({"query": "SM70 GEMM", "limit": 5}));
    }

    #[test]
    fn test_deepseek_v41_dsml_arbitrary_splits() {
        let full = "Let me check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">杭州</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_aqi\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">杭州</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let chars: Vec<String> = full.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let (text, calls) = run_tool_stream(ToolParserKind::DeepSeekV41, &refs);
        assert_eq!(text, "Let me check.\n\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].completed);
        let a0: Value = serde_json::from_str(&calls[0].args).unwrap();
        assert_eq!(a0, json!({"location": "杭州", "days": 3}));
        assert_eq!(calls[1].name, "get_aqi");
        assert!(calls[1].completed);
        let a1: Value = serde_json::from_str(&calls[1].args).unwrap();
        assert_eq!(a1, json!({"city": "杭州"}));
    }

    #[test]
    fn test_inkling2_tool_call() {
        let full = "Running.<|message_model|>calc<|content_invoke_tool_json|>{\"name\":\"calc\",\"args\":{\"expr\":\"2+2\"}}<|end_message|>";
        let (text, calls) = run_tool_stream(
            ToolParserKind::Inkling2,
            &[&full[..20], &full[20..55], &full[55..]],
        );
        assert_eq!(text, "Running.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "calc");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].args).unwrap(),
            json!({"expr": "2+2"})
        );
    }

    #[test]
    fn test_partial_tag_never_leaks_to_text() {
        let mut p = ToolCallStreamParser::new(ToolParserKind::HermesQwen);
        let d1 = p.push("hello <tool_");
        assert_eq!(d1, vec![ToolDelta::Text("hello ".to_string())]);
        let d2 = p.push("call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_");
        assert!(d2.iter().all(|e| !matches!(e, ToolDelta::Text(_))));
        let d3 = p.push("call>world");
        assert!(
            d3.iter()
                .any(|e| matches!(e, ToolDelta::Complete { index: 0 }))
        );
        assert!(
            d3.iter()
                .any(|e| *e == ToolDelta::Text("world".to_string()))
        );
    }

    #[test]
    fn test_inkling2_streams_text_incrementally_and_preserves_trailing_lt() {
        let mut p = ToolCallStreamParser::new(ToolParserKind::Inkling2);
        assert!(p.push("<|message_model|><|content_text|>").is_empty());
        // Text MUST stream immediately BEFORE `<|end_message|>` arrives!
        assert_eq!(
            p.push("Hello "),
            vec![ToolDelta::Text("Hello ".to_string())]
        );
        assert_eq!(
            p.push("world!"),
            vec![ToolDelta::Text("world!".to_string())]
        );
        assert!(p.push("<|end_message|>").is_empty());

        // Literal trailing `<` on EOF must NOT be stripped!
        let mut p2 = ToolCallStreamParser::new(ToolParserKind::Inkling2);
        let mut out = p2.push("<|message_model|><|content_text|>a <");
        out.extend(p2.finish());
        let text: String = out
            .into_iter()
            .filter_map(|e| match e {
                ToolDelta::Text(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(text, "a <");
    }

    #[test]
    fn test_hermes_unclosed_eof_detecting_truncated_string_and_multi_xml_functions() {
        // 1. Unclosed `<tool_call>` on EOF must flush raw text WITHOUT fabricating `</tool_call>`.
        let (t_unclosed, c_unclosed) =
            run_tool_stream(ToolParserKind::HermesQwen, &["hi <tool_call>not_json"]);
        assert_eq!(t_unclosed, "hi <tool_call>not_json");
        assert!(c_unclosed.is_empty());

        // 2. Unclosed `<tool_call>` still in Detecting state must flush raw text on EOF.
        let (t_det, c_det) = run_tool_stream(ToolParserKind::HermesQwen, &["<tool_call>   "]);
        assert_eq!(t_det, "<tool_call>   ");
        assert!(c_det.is_empty());

        // 3. Truncated unclosed stringified arguments MUST be discarded (RSI-0014),
        //    while complete valid stringified JSON arguments decode and complete cleanly.
        let (t_trunc, c_trunc) = run_tool_stream(
            ToolParserKind::HermesQwen,
            &["<tool_call>{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\""],
        );
        assert!(t_trunc.is_empty());
        assert!(c_trunc.is_empty());

        let (t_str_ok, c_str_ok) = run_tool_stream(
            ToolParserKind::HermesQwen,
            &[
                "<tool_call>{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}</tool_call>",
            ],
        );
        assert!(t_str_ok.is_empty());
        assert_eq!(c_str_ok.len(), 1);
        assert_eq!(c_str_ok[0].name, "edit");
        assert!(c_str_ok[0].completed);
        assert_eq!(c_str_ok[0].args, "{\"path\":\"a.rs\"}");

        // 4. Multiple `<function=...>` blocks inside ONE `<tool_call>` wrapper.
        let multi_xml = concat!(
            "<tool_call>\n",
            "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n",
            "<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n",
            "</tool_call>",
        );
        let (_t_m, c_m) = run_tool_stream(ToolParserKind::HermesQwen, &[multi_xml]);
        assert_eq!(c_m.len(), 2);
        assert_eq!(c_m[0].name, "get_weather");
        assert_eq!(c_m[0].index, 0);
        assert_eq!(c_m[1].name, "get_time");
        assert_eq!(c_m[1].index, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&c_m[1].args).unwrap(),
            json!({"tz": "UTC"})
        );
    }

    #[test]
    fn test_dsml_or_hermes_reindexes_mixed_tool_calls_monotonically() {
        let mixed = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"first\">\n",
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>\n",
            "<tool_call>{\"name\":\"second\",\"arguments\":{\"b\":2}}</tool_call>",
        );
        let (_text, calls) = run_tool_stream(ToolParserKind::DeepSeekV41, &[mixed]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name, "first");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].name, "second");
    }
}
