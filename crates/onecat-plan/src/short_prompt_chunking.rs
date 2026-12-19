// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefill chunk size by prompt length (short prompts use smaller chunks).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Prompts of at most `threshold_tokens` are prefilled in chunks of at most `chunk_tokens`; longer
/// prompts keep the full `prefill_chunk`.
///
/// Why: with pipeline parallelism the chunks of one sequence run staggered across the stages, so a
/// short prompt can finish sooner in small chunks, while a long prompt gains from large GEMMs. It
/// was measured only under pipeline parallelism (PP5); the scheduler applies the cap to every
/// layout. All buffers are sized by the largest chunk (`prefill_chunk`), so the small chunk
/// costs no memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortPromptChunking {
    pub chunk_tokens: usize,
    pub threshold_tokens: usize,
}

impl ShortPromptChunking {
    /// Builds the setting from the two optional command-line values. Both or neither must be
    /// given, and both must be positive; anything else is a startup error, never ignored.
    pub fn from_flags(chunk: Option<usize>, threshold: Option<usize>) -> Result<Option<Self>> {
        match (chunk, threshold) {
            (None, None) => Ok(None),
            (Some(chunk_tokens), Some(threshold_tokens)) => {
                if chunk_tokens == 0 || threshold_tokens == 0 {
                    bail!(
                        "--short-prompt-chunk ({chunk_tokens}) and --short-prompt-threshold \
                         ({threshold_tokens}) must both be greater than 0"
                    );
                }
                Ok(Some(Self {
                    chunk_tokens,
                    threshold_tokens,
                }))
            }
            _ => bail!("--short-prompt-chunk and --short-prompt-threshold must be set together"),
        }
    }

    /// The small chunk may not exceed the full chunk, otherwise it would not be a cap.
    pub fn validate(&self, prefill_chunk: usize) -> Result<()> {
        if self.chunk_tokens > prefill_chunk {
            bail!(
                "--short-prompt-chunk {} exceeds the prefill chunk {prefill_chunk}",
                self.chunk_tokens
            );
        }
        Ok(())
    }

    /// Largest prefill chunk a prompt of `prompt_len` tokens may use. All prompt tokens count,
    /// cached or not, so the chunking of a request does not depend on the prefix-cache state.
    /// `validate` has already ensured that `chunk_tokens` does not exceed `prefill_chunk`.
    pub fn chunk_limit(&self, prompt_len: usize, prefill_chunk: usize) -> usize {
        if prompt_len <= self.threshold_tokens {
            self.chunk_tokens
        } else {
            prefill_chunk
        }
    }
}

#[cfg(test)]
#[path = "short_prompt_chunking_tests.rs"]
mod tests;
