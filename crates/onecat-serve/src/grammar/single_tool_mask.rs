// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Lightweight zero-BPE-distortion SingleToolStopMask for
// `tool_choice: "auto"` + `parallel_tool_calls: false`.

use std::sync::Arc;

use onecat_engine::request::TokenMaskProvider;

use crate::grammar_tok::{active_structured_prefix, unpack_bitmask_u32};
use crate::parsers::{
    ParserFamily, find_gemma4_close_tag, find_hermes_close_tag, find_json_close_tag,
    has_mistral_closed_call, has_muse_glimmer_closed_call,
};

/// Lightweight, lock-free `TokenMaskProvider` enforcing `parallel_tool_calls: false` under
/// `tool_choice: "auto"` without compiling a full-body CFG.
///
/// Leaves sampling 100% unconstrained (`None`) during reasoning, free prose, and the entire
/// first tool call, then physically forces `EOS` the instant the first tool call closes.
#[derive(Debug, Clone)]
pub struct SingleToolStopMask {
    family: ParserFamily,
    eos_token_ids: Vec<u32>,
    vocab_size: usize,
    implicit_thinking: bool,
    vocab_pieces: Arc<Vec<String>>,
    eos_bitmask: Vec<u32>,
    has_eos: bool,
}

impl SingleToolStopMask {
    pub fn new(
        family: ParserFamily,
        eos_token_ids: Vec<u32>,
        vocab_pieces: Arc<Vec<String>>,
        implicit_thinking: bool,
    ) -> Self {
        let vocab_size = vocab_pieces.len();
        let eos_bitmask = build_eos_bitmask(&eos_token_ids, vocab_size);
        let has_eos = eos_bitmask.iter().any(|&w| w != 0);
        Self {
            family,
            eos_token_ids,
            vocab_size,
            implicit_thinking,
            vocab_pieces,
            eos_bitmask,
            has_eos,
        }
    }

    /// Returns `true` once `prefix` contains at least one closed tool-call frame outside reasoning.
    pub fn has_closed_tool_call(&self, prefix: &str) -> bool {
        if self.family == ParserFamily::Inkling2 {
            return has_inkling_closed_call(prefix);
        }
        if let Some(active) = active_structured_prefix(prefix, self.implicit_thinking, false) {
            return family_has_closed_tool_call(self.family, active);
        }
        // Still inside reasoning: handle implicit direct tool-call handoff when no explicit
        // `</think>` / `<channel|>` preceded the tool frame.
        match self.family {
            ParserFamily::Qwen | ParserFamily::Qwen4 | ParserFamily::Generic
                if self.implicit_thinking =>
            {
                prefix
                    .find("<tool_call>")
                    .is_some_and(|p| has_closed_hermes_tool_call(&prefix[p..]))
            }
            ParserFamily::Gemma4 => prefix
                .find("<|tool_call>")
                .is_some_and(|p| has_gemma4_close(&prefix[p + "<|tool_call>".len()..])),
            ParserFamily::Mistral5 if self.implicit_thinking => prefix
                .find("[TOOL_CALLS]")
                .is_some_and(|p| has_mistral_closed_call(&prefix[p..])),
            _ => false,
        }
    }

    fn eos_bitmask_for(&self, vocab_size: usize) -> Option<Vec<u32>> {
        if !self.has_eos || vocab_size == 0 {
            return None;
        }
        if vocab_size == self.vocab_size {
            return Some(self.eos_bitmask.clone());
        }
        let words = build_eos_bitmask(&self.eos_token_ids, vocab_size);
        words.iter().any(|&w| w != 0).then_some(words)
    }
}

impl TokenMaskProvider for SingleToolStopMask {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        let bits = self.allowed_token_bitmask(prefix, vocab_size)?;
        Some(unpack_bitmask_u32(&bits, vocab_size))
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        if self.has_closed_tool_call(prefix) {
            self.eos_bitmask_for(vocab_size)
        } else {
            None
        }
    }

    fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
        Vec::new()
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let eos = self.eos_bitmask_for(vocab_size)?;
        let total = draft_tokens.len() + 1;
        if self.has_closed_tool_call(prefix) {
            return Some(vec![Some(eos); total]);
        }
        let mut sim_text = prefix.to_string();
        let mut out: Vec<Option<Vec<u32>>> = Vec::with_capacity(total);
        out.push(None);
        for &d in draft_tokens {
            if d >= 0
                && let Some(piece) = self.vocab_pieces.get(d as usize)
            {
                sim_text.push_str(piece);
            }
            if self.has_closed_tool_call(&sim_text) {
                out.resize(total, Some(eos));
                return Some(out);
            }
            out.push(None);
        }
        None
    }

    fn supports_spec_verify(&self, _prefix: &str) -> bool {
        true
    }
}

fn build_eos_bitmask(eos_token_ids: &[u32], vocab_size: usize) -> Vec<u32> {
    let mut words = vec![0u32; vocab_size.div_ceil(32)];
    for &id in eos_token_ids {
        let idx = id as usize;
        if idx < vocab_size {
            words[idx >> 5] |= 1u32 << (idx & 31);
        }
    }
    words
}

fn has_gemma4_close(s: &str) -> bool {
    find_gemma4_close_tag(s).is_some() || s.contains("<|call_end|>")
}

fn has_gemma4_closed_call(active: &str) -> bool {
    active
        .find("<|tool_call>")
        .is_some_and(|p| has_gemma4_close(&active[p + "<|tool_call>".len()..]))
        || active.contains("<|call_end|>")
}

fn has_inkling_closed_call(s: &str) -> bool {
    const OPEN: &str = "<|content_invoke_tool_json|>";
    s.find(OPEN).is_some_and(|p| {
        let rest = &s[p + OPEN.len()..];
        let offset = rest.len() - rest.trim_start().len();
        if rest[offset..].starts_with('{') {
            find_json_close_tag(rest, offset, "<|end_message|>").is_some()
        } else {
            rest.contains("<|end_message|>")
        }
    })
}

fn has_closed_hermes_tool_call(active: &str) -> bool {
    if let Some(p) = active.find("<tool_call>") {
        return find_hermes_close_tag(&active[p + "<tool_call>".len()..], "</tool_call>").is_some();
    }
    active
        .find("<function=")
        .is_some_and(|p| find_hermes_close_tag(&active[p..], "</function>").is_some())
}

fn family_has_closed_tool_call(family: ParserFamily, active: &str) -> bool {
    match family {
        ParserFamily::Qwen | ParserFamily::Qwen4 | ParserFamily::Generic => {
            has_closed_hermes_tool_call(active)
        }
        ParserFamily::DeepSeekV41 => {
            active.contains("</｜DSML｜ invoke>")
                || active.contains("</｜DSML｜ calls>")
                || has_closed_hermes_tool_call(active)
        }
        ParserFamily::DeepSeekV32 => {
            active.contains("</｜DSML｜invoke>")
                || active.contains("</｜DSML｜function_calls>")
                || active.contains("</｜DSML｜tool_calls>")
                || active.contains("</｜DSML｜toolcalls>")
                || active.contains("</｜DSML｜tool>")
                || has_closed_hermes_tool_call(active)
        }
        ParserFamily::Gemma4 => has_gemma4_closed_call(active),
        ParserFamily::Inkling2 => has_inkling_closed_call(active),
        ParserFamily::Mistral5 => has_mistral_closed_call(active),
        ParserFamily::MuseGlimmer => has_muse_glimmer_closed_call(active),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tool_stop_mask_qwen4_reasoning_eos_and_spec_verify() {
        let vocab = Arc::new(vec![
            "Checking.\n".to_string(),
            "<tool_call>\n".to_string(),
            "<function=lookup>\n</function>\n".to_string(),
            "</tool_call>".to_string(),
            "<|im_end|>".to_string(),
            "</think>".to_string(),
        ]);
        let sz = vocab.len();
        let mask = SingleToolStopMask::new(ParserFamily::Qwen4, vec![4], Arc::clone(&vocab), false);

        assert!(mask.supports_spec_verify(""));
        assert!(mask.forced_tokens("", sz).is_empty());
        assert!(mask.allowed_token_bitmask("Plain prose.", sz).is_none());
        assert!(
            mask.allowed_token_bitmask("<think>Ignore </tool_call>.</think>\nHi", sz)
                .is_none()
        );
        assert!(
            mask.allowed_token_bitmask("<think>Thinking about </tool_call>", sz)
                .is_none()
        );
        let open = "<tool_call>\n<function=lookup>\n</function>\n";
        assert!(mask.allowed_token_bitmask(open, sz).is_none());

        let closed = format!("{open}</tool_call>");
        let bits = mask.allowed_token_bitmask(&closed, sz).unwrap();
        assert_eq!(unpack_bitmask_u32(&bits, sz), vec![0, 0, 0, 0, 1, 0]);

        assert!(mask.spec_verify_bitmasks("Hello", &[0, 1], sz).is_none());
        let ver = mask
            .spec_verify_bitmasks("<tool_call>\n", &[2, 3, 1], sz)
            .unwrap();
        assert_eq!(ver.len(), 4);
        assert!(ver[0].is_none());
        assert!(ver[1].is_none());
        assert_eq!(
            unpack_bitmask_u32(ver[2].as_ref().unwrap(), sz),
            vec![0, 0, 0, 0, 1, 0]
        );
        assert_eq!(
            unpack_bitmask_u32(ver[3].as_ref().unwrap(), sz),
            vec![0, 0, 0, 0, 1, 0]
        );

        let imp = SingleToolStopMask::new(ParserFamily::Qwen4, vec![4], Arc::clone(&vocab), true);
        assert!(imp.allowed_token_bitmask("plan </tool_call>", sz).is_none());
        let after = "plan</think>\n<tool_call>x</tool_call>";
        assert!(imp.allowed_token_bitmask(after, sz).is_some());

        let m5 = SingleToolStopMask::new(ParserFamily::Mistral5, vec![4], vocab, false);
        assert!(
            m5.allowed_token_bitmask("[THINK]ignore [TOOL_CALLS]f[ARGS]{}", sz)
                .is_none()
        );
        assert!(
            m5.allowed_token_bitmask(
                "[THINK]ok[/THINK][TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1",
                sz
            )
            .is_none()
        );
        let m5_bits = m5
            .allowed_token_bitmask(
                "[THINK]ok[/THINK][TOOL_CALLS]f[CALL_ID]c1[ARGS]{\"a\":1}",
                sz,
            )
            .unwrap();
        assert_eq!(unpack_bitmask_u32(&m5_bits, sz), vec![0, 0, 0, 0, 1, 0]);
    }
}
