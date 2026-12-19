// SPDX-License-Identifier: Apache-2.0
//! Requests with one long prefix and different tails must prefill the prefix once.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::hybrid_checkpoint::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const GIB: u64 = 1024 * 1024 * 1024;

struct Sim {
    sched: ContinuousScheduler,
    tok: Tokenizer,
    rng: u64,
    next_id: u64,
    rxs: Vec<(u64, mpsc::UnboundedReceiver<TokenOutput>)>,
    prefilled: usize,
}

impl Sim {
    /// Four concurrent requests and 64 prefix slots, as `onecat serve --tp 2 --max-concurrency 4`.
    fn new(lane: bool) -> Self {
        let mut sched = ContinuousScheduler::new(
            PagedKvPool::new(84_125, 16, true),
            16,
            4,
            4096,
            262_144,
            true,
            0,
            0,
            vec![63],
        )
        .with_hybrid_prefix_cache(16, 64)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        );
        if lane {
            sched = sched.with_prefill_lane(PrefillLanePlan::resolve(
                80,
                7,
                0,
                8 * GIB,
                4,
                true,
                8,
                true,
            ));
        }
        let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            vocab.join(",")
        );
        Self {
            sched,
            tok: Tokenizer::from_bytes(json.as_bytes()).unwrap(),
            rng: 12_345,
            next_id: 1,
            rxs: Vec::new(),
            prefilled: 0,
        }
    }

    fn text(&mut self, len: usize) -> Vec<i32> {
        (0..len)
            .map(|_| {
                self.rng = self
                    .rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((self.rng >> 33) % 59 + 1) as i32
            })
            .collect()
    }

    fn send(&mut self, doc: &[i32], tail: usize) -> CancellationToken {
        let mut prompt_tokens = doc.to_vec();
        prompt_tokens.extend(self.text(tail));
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let id = self.next_id;
        self.next_id += 1;
        self.sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: cancel.clone(),
            tx,
        });
        self.rxs.push((id, rx));
        cancel
    }

    /// One lane chunk and one main step; `false` when nothing is left to run.
    fn tick(&mut self) -> bool {
        let mut busy = false;
        let _ = self.sched.try_admit_to_lane();
        if let Some(task) = self.sched.next_lane_chunk(PrefillLaneTier::Full) {
            self.prefilled += task.input.step.num_tokens as usize;
            let _ = self
                .sched
                .complete_lane_chunk(task.req_id, task.next_computed_tokens);
            busy = true;
        }
        if let Some(ScheduledWork::Standard(step)) = self.sched.schedule_next() {
            if !step.input.is_pure_decode {
                self.prefilled += step.input.num_tokens as usize;
            }
            let sampled = vec![7i32; step.seqs.len()];
            self.sched.commit_step(&step, &sampled, &self.tok);
            busy = true;
        }
        busy
    }

    /// Runs to the end and returns `(cached tokens per request, prompt tokens prefilled)`.
    fn finish(&mut self) -> (Vec<usize>, usize) {
        let mut idle = 0;
        for _ in 0..100_000 {
            idle = if self.tick() { 0 } else { idle + 1 };
            if idle > 3 {
                break;
            }
        }
        assert_eq!(self.sched.waiting_count(), 0, "a request was left waiting");
        assert_eq!(self.sched.running_count(), 0);
        assert!(!self.sched.has_active_lane_jobs());
        let cached = std::mem::take(&mut self.rxs)
            .into_iter()
            .map(|(_, mut rx)| {
                let mut last = None;
                while let Ok(o) = rx.try_recv() {
                    last = Some(o.cached_tokens);
                }
                last.unwrap_or(usize::MAX)
            })
            .collect();
        (cached, std::mem::take(&mut self.prefilled))
    }

    /// Fills the prefix pool with endpoints of finished conversations, as after hours of use.
    fn fill_pool(&mut self) {
        for _ in 0..80 {
            let doc = self.text(600);
            let _ = self.send(&doc, 8);
            let _ = self.finish();
        }
    }
}

#[test]
fn one_after_another_reuse_the_fork_when_tails_are_shorter_than_a_lane_chunk() {
    for lane in [false, true] {
        for (doc_len, tail) in [(16_000, 21), (5_000, 21), (16_000, 127), (16_000, 600)] {
            let mut sim = Sim::new(lane);
            sim.fill_pool();
            let doc = sim.text(doc_len);
            let mut cached = Vec::new();
            for _ in 0..4 {
                let _ = sim.send(&doc, tail);
                cached.push(sim.finish().0[0]);
            }
            let fork = doc_len / 16 * 16;
            assert_eq!(cached[0], 0);
            // The second finds the 8K periodic checkpoint when the prompt is long enough.
            assert_eq!(cached[1], if doc_len > 8_448 { 8_192 } else { 0 });
            assert_eq!(
                cached[2..],
                [fork, fork],
                "lane={lane} doc={doc_len} tail={tail}"
            );
        }
    }
}

#[test]
fn simultaneous_requests_prefill_the_shared_prefix_once() {
    for lane in [false, true] {
        for (n, doc_len, tail) in [
            (4, 16_000, 21),
            (3, 64_000, 300),
            (2, 5_000, 40),
            (6, 16_000, 90),
        ] {
            let mut sim = Sim::new(lane);
            sim.fill_pool();
            let doc = sim.text(doc_len);
            for _ in 0..n {
                let _ = sim.send(&doc, tail);
            }
            let (cached, prefilled) = sim.finish();
            let fork = doc_len / 16 * 16;
            assert_eq!(cached.iter().filter(|&&c| c == 0).count(), 1, "{cached:?}");
            assert_eq!(
                cached.iter().filter(|&&c| c == fork).count(),
                n - 1,
                "{cached:?}"
            );
            assert!(
                prefilled <= doc_len + n * (tail + 16),
                "lane={lane} n={n}: {prefilled} tokens prefilled"
            );
        }
    }
}

#[test]
fn a_request_that_arrives_midway_joins_the_prompt_in_flight() {
    for lane in [false, true] {
        let mut sim = Sim::new(lane);
        let doc = sim.text(40_000);
        let _ = sim.send(&doc, 30);
        for _ in 0..3 {
            assert!(sim.tick());
        }
        let _ = sim.send(&doc, 30);
        let (cached, prefilled) = sim.finish();
        assert_eq!(cached, [0, 40_000]);
        assert!(prefilled < 40_200, "{prefilled}");
    }
}

#[test]
fn cancelling_the_prompt_in_flight_releases_the_requests_that_wait_for_it() {
    for lane in [false, true] {
        let mut sim = Sim::new(lane);
        let doc = sim.text(40_000);
        let leader = sim.send(&doc, 30);
        assert!(sim.tick());
        for _ in 0..3 {
            let _ = sim.send(&doc, 30);
        }
        assert!(sim.tick());
        leader.cancel();
        let (cached, _) = sim.finish();
        // One of the three takes over; the other two reuse what it prefills.
        assert_eq!(
            cached[1..].iter().filter(|&&c| c == 40_000).count(),
            2,
            "{cached:?}"
        );
    }
}

#[test]
fn unrelated_prompts_and_short_shared_headers_are_never_held() {
    for lane in [false, true] {
        let mut sim = Sim::new(lane);
        let header = sim.text(1_000);
        for _ in 0..3 {
            let mut doc = header.clone();
            doc.extend(sim.text(20_000));
            let _ = sim.send(&doc, 0);
        }
        let _ = sim.tick();
        assert!(sim.sched.waiting.iter().all(|w| w.shared_hold.is_none()));
        let (cached, _) = sim.finish();
        assert!(cached.iter().all(|&c| c <= 1_000), "{cached:?}");
    }
}
