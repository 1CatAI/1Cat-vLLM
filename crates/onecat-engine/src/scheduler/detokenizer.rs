// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — O(1) Sliding-Window Incremental Detokenizer & Deferred SSE Emission.

use std::time::Instant;
#[cfg(test)]
use tokenizers::Tokenizer;

use tokio::sync::mpsc;

use crate::request::{FinishReason, RequestTelemetry, TokenLogprobInfo, TokenOutput};
use crate::tokenizer::TokenizerDecode;

/// Per-sequence incremental detokenizer state & SSE channel sender.
///
/// Decoupled from `ActiveSequence` so:
/// 1. Hot-path CPU-GPU async overlap can defer BPE detokenization & Tokio channel emission
///    into Step `N`'s GPU window even after a finished sequence frees its KV/GDN slots.
/// 2. KV OOM preemption preserves exact sliding-window UTF-8 state across re-admission.
pub(crate) struct SeqDetokState {
    pub(super) generated_u32: Vec<u32>,
    pub(super) prefix_offset: usize,
    pub(super) read_offset: usize,
    pub(super) prefix_text: String,
    /// Byte length of raw `tokenizer.decode(generated_u32, true)` text appended so far
    /// (excluding preserved structural tags injected directly), keeping fallback full-decodes
    /// aligned even after `<think>` / `</think>` / `<|channel>` tokens.
    pub(super) raw_decoded_len: usize,
    pub(super) decoded_text: String,
    /// Byte offset into `decoded_text` already streamed out to downstream callers; trailing
    /// bytes `decoded_text[emitted_len..]` are held back while they match a proper prefix of
    /// a multi-token stop sequence.
    pub(super) emitted_len: usize,
    pub(super) prompt_len: usize,
    pub(super) cached_tokens: usize,
    pub(super) stop_strings: Vec<String>,
    pub(super) tx: mpsc::UnboundedSender<TokenOutput>,
    pub(super) queued_at: Instant,
    pub(super) scheduled_at: Instant,
    pub(super) first_token_at: Option<Instant>,
    pub(super) spec_steps: usize,
    pub(super) draft_tokens: usize,
    pub(super) accepted_draft_tokens: usize,
}

impl SeqDetokState {
    pub(super) fn new(
        prompt_len: usize,
        cached_tokens: usize,
        stop_strings: Vec<String>,
        tx: mpsc::UnboundedSender<TokenOutput>,
    ) -> Self {
        let now = Instant::now();
        Self {
            generated_u32: Vec::new(),
            prefix_offset: 0,
            read_offset: 0,
            prefix_text: String::new(),
            raw_decoded_len: 0,
            decoded_text: String::new(),
            emitted_len: 0,
            prompt_len,
            cached_tokens,
            stop_strings,
            tx,
            queued_at: now,
            scheduled_at: now,
            first_token_at: None,
            spec_steps: 0,
            draft_tokens: 0,
            accepted_draft_tokens: 0,
        }
    }

    pub(super) fn with_queued_at(mut self, queued_at: Instant) -> Self {
        self.queued_at = queued_at;
        self
    }

    #[inline]
    pub(super) fn record_spec_round(&mut self, proposed: usize, accepted: usize) {
        self.spec_steps += 1;
        self.draft_tokens += proposed;
        self.accepted_draft_tokens += accepted;
    }
}

/// Token staged during fast integer commit for overlapped detokenization & SSE emission.
#[derive(Debug, Clone)]
pub struct DeferredToken {
    pub seq_id: u64,
    pub token_id: i32,
    pub is_eos: bool,
    pub finish_reason: Option<FinishReason>,
    pub completion_tokens: usize,
    pub logprob_info: Option<TokenLogprobInfo>,
}

/// Structural reasoning / tool-call special tokens that MUST be surfaced to downstream
/// parsers (`ReasoningStreamParser`, `ToolCallParser`) even when the model's tokenizer marks
/// them `special: true` (e.g. Qwen4 `<think>` / `</think>` / `<tool_call>`, Gemma 4
/// `<|channel>` / `<channel|>` / `<|tool_call>` / `<tool_call|>` / `<|"|>`).
fn preserved_structural_tag<T: TokenizerDecode + ?Sized>(
    tokenizer: &T,
    tok: i32,
) -> Option<String> {
    if tok < 0 {
        return None;
    }
    let piece = tokenizer.id_to_token_str(tok as u32)?;
    match piece.as_str() {
        "<think>"
        | "</think>"
        | "<tool_call>"
        | "</tool_call>"
        | "<|content_thinking|>"
        | "<|/content_thinking|>"
        | "<|message_model|>"
        | "<|content_text|>"
        | "<|content_invoke_tool_json|>"
        | "<|end_message|>"
        | "<｜tool▁calls▁begin｜>"
        | "<｜tool▁calls▁end｜>"
        | "<｜tool▁call▁begin｜>"
        | "<｜tool▁call▁end｜>"
        | "<｜tool▁sep｜>"
        | "<|channel>"
        | "<channel|>"
        | "<|tool_call>"
        | "<tool_call|>"
        | "<|\"|>"
        | "[THINK]"
        | "[/THINK]"
        | "[TOOL_CALLS]"
        | "[ARGS]"
        | "[CALL_ID]" => Some(piece),
        _ => None,
    }
}

/// Inverse of the GPT-2 / HuggingFace `ByteLevel` byte-to-unicode bijection (`0x00..=0xFF`).
#[inline]
fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    match cp {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(cp as u8),
        0x100..=0x120 => Some((cp - 0x100) as u8),
        0x121..=0x142 => Some((cp - 0x121 + 0x7F) as u8),
        0x143 => Some(0xAD),
        _ => None,
    }
}

fn decode_gpt2_byte_level_piece(piece: &str) -> Option<Vec<u8>> {
    if piece.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        bytes.push(gpt2_char_to_byte(ch)?);
    }
    Some(bytes)
}

fn parse_byte_fallback_piece(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() == 6
        && b[0] == b'<'
        && b[1] == b'0'
        && b[2] == b'x'
        && b[3].is_ascii_hexdigit()
        && b[4].is_ascii_hexdigit()
        && b[5] == b'>'
    {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

/// Decodes a single token ID into `(raw_label, raw_content_bytes)`:
/// - Special tokens (`decode(skip_special=true)` empty while `decode(skip_special=false)`
///   non-empty, such as `<|im_end|>`) return `(dec_raw, None)` so callers can clearly distinguish
///   special stop/EOS IDs (OpenAI Chat `bytes: null`) from visible text tokens.
/// - Visible tokens (including split UTF-8 ByteLevel BPE fragments, SentencePiece `<0xHH>`
///   ByteFallback tokens, combining marks, and literal `U+FFFD`) return `(dec_raw, Some(bytes))`
///   containing the exact pre-UTF-8 byte sequence.
pub fn decode_token_with_raw_bytes<T: TokenizerDecode + ?Sized>(
    tokenizer: &T,
    id: u32,
) -> (String, Option<Vec<u8>>) {
    if let Some(exact) = tokenizer.decode_token_raw(id) {
        return exact;
    }
    let dec_skip = tokenizer.decode_ids(&[id], true).unwrap_or_default();
    let dec_raw = tokenizer.decode_ids(&[id], false).unwrap_or_default();
    if dec_skip.is_empty() && !dec_raw.is_empty() {
        return (dec_raw, None);
    }
    let Some(piece) = tokenizer.id_to_token_str(id) else {
        return (dec_raw, Some(dec_skip.into_bytes()));
    };
    if let Some(byte) = parse_byte_fallback_piece(&piece)
        && dec_skip != piece
    {
        return (dec_raw, Some(vec![byte]));
    }
    if let Some(bytes) = decode_gpt2_byte_level_piece(&piece)
        && dec_skip == String::from_utf8_lossy(&bytes)
    {
        return (dec_raw, Some(bytes));
    }
    (dec_raw, Some(dec_skip.into_bytes()))
}

/// Recovers the raw pre-UTF8 bytes for a single non-special token across ByteLevel BPE,
/// SentencePiece ByteFallback (`<0xHH>`), and plain UTF-8 vocabularies.
fn token_raw_bytes<T: TokenizerDecode + ?Sized>(tokenizer: &T, id: u32) -> Vec<u8> {
    decode_token_with_raw_bytes(tokenizer, id)
        .1
        .unwrap_or_default()
}

/// Splits `bytes` into `(complete_prefix, trailing_incomplete_len)`:
/// - Valid UTF-8 characters (including genuine literal `U+FFFD` = `[0xEF, 0xBF, 0xBD]`) and
///   definitively invalid interior bytes (`error_len == Some(n)`) remain in `complete_prefix`.
/// - Trailing incomplete multibyte UTF-8 prefixes (`error_len == None`, 1..=3 bytes such as
///   `[0xF0, 0x9F]` of `🧩` or `[0xE7, 0xB5]` of `終`) are excluded from `complete_prefix` and
///   their byte length is returned in `trailing_incomplete_len`.
fn split_complete_utf8_prefix(bytes: &[u8]) -> (String, usize) {
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        match std::str::from_utf8(&bytes[pos..]) {
            Ok(valid) => {
                out.push_str(valid);
                return (out, 0);
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    if let Ok(valid) = std::str::from_utf8(&bytes[pos..pos + valid_len]) {
                        out.push_str(valid);
                    }
                    pos += valid_len;
                }
                match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        pos += bad_len;
                    }
                    None => {
                        return (out, bytes.len() - pos);
                    }
                }
            }
        }
    }
    (out, 0)
}

fn decode_complete_utf8_prefix<T: TokenizerDecode + ?Sized>(
    ids: &[u32],
    tokenizer: &T,
) -> (String, usize) {
    let mut bytes = Vec::new();
    for &id in ids {
        bytes.extend_from_slice(&token_raw_bytes(tokenizer, id));
    }
    split_complete_utf8_prefix(&bytes)
}

/// Finds the earliest byte offset (`>= search_start`) matching any non-empty stop string in
/// `stop_strings` (breaking exact start-offset ties by `stop_strings` list order).
fn find_earliest_stop(
    text: &str,
    search_start: usize,
    stop_strings: &[String],
) -> Option<(usize, String)> {
    let mut start = search_start.min(text.len());
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let slice = &text[start..];
    let mut best: Option<(usize, &str)> = None;
    for stop in stop_strings {
        if stop.is_empty() {
            continue;
        }
        if let Some(rel_pos) = slice.find(stop.as_str()) {
            let abs_pos = start + rel_pos;
            if best.is_none_or(|(best_pos, _)| abs_pos < best_pos) {
                best = Some((abs_pos, stop.as_str()));
            }
        }
    }
    best.map(|(pos, s)| (pos, s.to_string()))
}

/// Returns the maximum byte length `k` of a suffix of `text` that matches a proper prefix of
/// any non-empty stop string in `stop_strings` (guaranteed to land on a UTF-8 char boundary).
fn max_partial_stop_overlap(text: &str, stop_strings: &[String]) -> usize {
    let text_bytes = text.as_bytes();
    let tlen = text_bytes.len();
    let mut max_overlap = 0usize;
    for stop in stop_strings {
        let stop_bytes = stop.as_bytes();
        let slen = stop_bytes.len();
        if slen <= 1 || tlen == 0 {
            continue;
        }
        let upper = (slen - 1).min(tlen);
        if upper <= max_overlap {
            continue;
        }
        for k in (max_overlap + 1..=upper).rev() {
            let start = tlen - k;
            if text.is_char_boundary(start)
                && stop.is_char_boundary(k)
                && text_bytes[start..] == stop_bytes[..k]
            {
                max_overlap = k;
                break;
            }
        }
    }
    max_overlap
}

/// Detokenizes one [`DeferredToken`] using an O(1) bounded sliding window and emits it to the
/// sequence's SSE channel. Returns `true` if the sequence is now finished (either via
/// `item.finish_reason` or via a `stop_strings` match).
pub(super) fn emit_deferred_token<T: TokenizerDecode + ?Sized>(
    detok: &mut SeqDetokState,
    item: &DeferredToken,
    tokenizer: &T,
) -> bool {
    let prev_len = detok.generated_u32.len();
    let next_tok = item.token_id;
    if next_tok >= 0 {
        detok.generated_u32.push(next_tok as u32);
    }

    let mut finish_reason = item.finish_reason;
    let mut matched_stop: Option<String> = None;
    let delta = if item.is_eos {
        if detok.read_offset < prev_len {
            let (complete_prefix, _) = decode_complete_utf8_prefix(
                &detok.generated_u32[detok.read_offset..prev_len],
                tokenizer,
            );
            if !complete_prefix.is_empty() {
                detok.raw_decoded_len += complete_prefix.len();
                detok.decoded_text.push_str(&complete_prefix);
                if !detok.stop_strings.is_empty()
                    && let Some((match_pos, stop)) = find_earliest_stop(
                        &detok.decoded_text,
                        detok.emitted_len,
                        &detok.stop_strings,
                    )
                {
                    detok.decoded_text.truncate(match_pos);
                    matched_stop = Some(stop);
                }
            }
            detok.read_offset = prev_len;
        }
        let tail = detok.decoded_text[detok.emitted_len..].to_string();
        detok.emitted_len = detok.decoded_text.len();
        tail
    } else {
        // Bounded sliding-window decode: O(1) per token instead of decoding 0..L every step.
        let window_text = tokenizer
            .decode_ids(&detok.generated_u32[detok.prefix_offset..], true)
            .unwrap_or_default();

        let raw_delta = if window_text.starts_with(&detok.prefix_text) {
            let mut commit_full = !window_text.ends_with('\u{FFFD}');
            let mut final_prefix = String::new();
            if !commit_full {
                let (complete_prefix, trailing_incomplete) = decode_complete_utf8_prefix(
                    &detok.generated_u32[detok.read_offset..],
                    tokenizer,
                );
                if trailing_incomplete == 0 {
                    // Genuine complete U+FFFD (or definitively invalid non-prefix byte): safe to emit.
                    commit_full = true;
                } else if finish_reason.is_some() {
                    // Truncated mid-UTF-8 char at budget/stop boundary: emit only complete prefix.
                    final_prefix = complete_prefix;
                }
            }
            if commit_full {
                let raw = window_text[detok.prefix_text.len()..].to_string();
                let cur_len = detok.generated_u32.len();
                if !raw.is_empty() && cur_len - detok.prefix_offset >= 8 {
                    detok.prefix_offset = detok.read_offset;
                    detok.read_offset = cur_len;
                    detok.prefix_text = tokenizer
                        .decode_ids(
                            &detok.generated_u32[detok.prefix_offset..detok.read_offset],
                            true,
                        )
                        .unwrap_or_default();
                } else {
                    detok.read_offset = cur_len;
                    detok.prefix_text = window_text;
                }
                raw
            } else {
                final_prefix
            }
        } else {
            // Defensive fallback if an exotic tokenizer normalizes across the window anchor.
            let full_decoded = tokenizer
                .decode_ids(&detok.generated_u32, true)
                .unwrap_or_default();
            let cur_len = detok.generated_u32.len();
            if full_decoded.len() >= detok.raw_decoded_len
                && full_decoded.is_char_boundary(detok.raw_decoded_len)
            {
                let mut commit_full = !full_decoded.ends_with('\u{FFFD}');
                let mut final_prefix = String::new();
                if !commit_full {
                    let (complete_prefix, trailing_incomplete) = decode_complete_utf8_prefix(
                        &detok.generated_u32[detok.read_offset..],
                        tokenizer,
                    );
                    if trailing_incomplete == 0 {
                        commit_full = true;
                    } else if finish_reason.is_some() {
                        final_prefix = complete_prefix;
                    }
                }
                if commit_full {
                    let raw = full_decoded[detok.raw_decoded_len..].to_string();
                    detok.prefix_offset = cur_len.saturating_sub(2);
                    detok.read_offset = cur_len;
                    detok.prefix_text = tokenizer
                        .decode_ids(
                            &detok.generated_u32[detok.prefix_offset..detok.read_offset],
                            true,
                        )
                        .unwrap_or_default();
                    raw
                } else {
                    final_prefix
                }
            } else {
                String::new()
            }
        };

        if !raw_delta.is_empty() {
            detok.raw_decoded_len += raw_delta.len();
            detok.decoded_text.push_str(&raw_delta);
        } else if let Some(tag) = preserved_structural_tag(tokenizer, next_tok) {
            detok.decoded_text.push_str(&tag);
        }

        // Evaluate stop strings on every non-EOS token (including the final max_tokens step so
        // an exact stop sequence overrides FinishReason::Length -> FinishReason::Stop, and after
        // structural tag injection so e.g. "\n</think>" matches).
        if !detok.stop_strings.is_empty()
            && let Some((match_pos, stop)) =
                find_earliest_stop(&detok.decoded_text, detok.emitted_len, &detok.stop_strings)
        {
            detok.decoded_text.truncate(match_pos);
            finish_reason = Some(FinishReason::Stop);
            matched_stop = Some(stop);
        }

        let safe_len = if finish_reason.is_some() || detok.stop_strings.is_empty() {
            detok.decoded_text.len()
        } else {
            let holdback = max_partial_stop_overlap(&detok.decoded_text, &detok.stop_strings);
            detok
                .decoded_text
                .len()
                .saturating_sub(holdback)
                .max(detok.emitted_len)
        };
        if safe_len > detok.emitted_len {
            let out = detok.decoded_text[detok.emitted_len..safe_len].to_string();
            detok.emitted_len = safe_len;
            out
        } else {
            String::new()
        }
    };

    let now = Instant::now();
    let first = *detok.first_token_at.get_or_insert(now);
    let telemetry = finish_reason.is_some().then(|| {
        let sched = detok.scheduled_at.max(detok.queued_at);
        let first = first.max(sched);
        let last = now.max(first);
        Box::new(RequestTelemetry {
            queue_s: sched
                .saturating_duration_since(detok.queued_at)
                .as_secs_f64(),
            prefill_s: first.saturating_duration_since(sched).as_secs_f64(),
            decode_s: last.saturating_duration_since(first).as_secs_f64(),
            inference_s: last.saturating_duration_since(sched).as_secs_f64(),
            ttft_s: first
                .saturating_duration_since(detok.queued_at)
                .as_secs_f64(),
            num_spec_steps: detok.spec_steps,
            num_draft_tokens: detok.draft_tokens,
            num_accepted_draft_tokens: detok.accepted_draft_tokens,
        })
    });

    let _ = detok.tx.send(TokenOutput {
        token_id: next_tok,
        text_delta: delta,
        finish_reason,
        prompt_tokens: detok.prompt_len,
        cached_tokens: detok.cached_tokens,
        completion_tokens: item.completion_tokens,
        logprob_info: item.logprob_info.clone(),
        matched_stop,
        telemetry,
    });

    finish_reason.is_some()
}

#[cfg(test)]
#[path = "detokenizer_tests.rs"]
mod tests;
