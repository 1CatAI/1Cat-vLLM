// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for intermediate-chunk empty `logit_token_indices` LM-head skip.

use onecat_kv::PagedKvPool;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

fn make_req(id: u64, len: usize) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: (0..len).map(|i| (i % 50) as i32 + 1).collect(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

#[test]
fn intermediate_prefill_chunks_leave_logit_indices_empty_and_final_chunk_populates_exact_indices() {
    let kv = PagedKvPool::new(256, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 32, 256, false, 3, 4, vec![63]);

    // 70-token prompt across 3 chunks (32 + 32 + 6):
    // Chunks 1 & 2 are purely intermediate (`produces_output == false`) -> empty logit indices!
    // Chunk 3 finishes the prompt (`produces_output == true`) -> exact index `5` (`len - 1`).
    let (r1, _rx1) = make_req(1, 70);
    sched.enqueue(r1);

    let ScheduledWork::Standard(c1) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 1 prefill");
    };
    assert_eq!(c1.input.num_tokens, 32);
    assert!(!c1.seqs[0].produces_output);
    assert!(c1.input.logit_token_indices.is_empty());
    assert_eq!(c1.input.mtp_produces_output, vec![false]);
    let _ = sched.commit_step_fast(&c1, &[0]);

    let ScheduledWork::Standard(c2) = sched.schedule_next().unwrap() else {
        panic!("expected chunk 2 prefill");
    };
    assert_eq!(c2.input.num_tokens, 32);
    assert!(!c2.seqs[0].produces_output);
    assert!(c2.input.logit_token_indices.is_empty());
    assert_eq!(c2.input.mtp_produces_output, vec![false]);
    let _ = sched.commit_step_fast(&c2, &[0]);

    let ScheduledWork::Standard(c3) = sched.schedule_next().unwrap() else {
        panic!("expected final chunk 3 prefill");
    };
    assert_eq!(c3.input.num_tokens, 6);
    assert!(c3.seqs[0].produces_output);
    assert_eq!(c3.input.logit_token_indices, vec![5]);
    assert_eq!(c3.input.mtp_produces_output, vec![true]);
}

#[test]
fn mixed_intermediate_and_finishing_prefill_step_keeps_per_sequence_logit_indices() {
    let kv = PagedKvPool::new(256, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 64, 256, false, 3, 4, vec![63]);

    // Enqueue a 20-token prompt (finishes in 1 chunk) and a 80-token prompt (uses remaining 44
    // budget -> intermediate). Since seq 0 finishes, both sequences keep indexed entries.
    let (short_r, _rxs) = make_req(10, 20);
    let (long_r, _rxl) = make_req(11, 80);
    sched.enqueue(short_r);
    sched.enqueue(long_r);

    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected mixed prefill step");
    };
    assert_eq!(step.seqs.len(), 2);
    assert!(step.seqs.iter().any(|s| s.produces_output));
    assert!(step.seqs.iter().any(|s| !s.produces_output));
    assert_eq!(step.input.logit_token_indices.len(), 2);
    assert_eq!(
        step.input.logit_token_indices,
        vec![
            step.input.query_start_loc[1] - 1,
            step.input.query_start_loc[2] - 1
        ]
    );
}

#[test]
fn pp_concurrent_long_prompts_stream_full_body_waves_then_finish_together() {
    let kv = PagedKvPool::new(1024, 16, false);
    let mut sched =
        ContinuousScheduler::new(kv, 16, 8, 64, 512, false, 3, 8, vec![63]).with_pp_stages(4);
    let mut _rxs = Vec::new();
    for id in 1..=4u64 {
        let (mut r, rx) = make_req(id, 128);
        r.prompt_tokens = (0..128)
            .map(|i| ((i + id as usize * 7) % 50) as i32 + 1)
            .collect();
        sched.enqueue(r);
        _rxs.push(rx);
    }
    let mut intermediate_steps = 0usize;
    let mut finishing_steps = 0usize;
    for _ in 0..16 {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        if step.seqs.iter().all(|s| !s.produces_output) {
            assert_eq!(step.input.num_tokens, 64);
            assert!(step.input.logit_token_indices.is_empty());
            intermediate_steps += 1;
        } else {
            assert_eq!(step.seqs.len(), 4);
            assert!(step.seqs.iter().all(|s| s.produces_output));
            assert_eq!(step.input.num_tokens, 64);
            finishing_steps += 1;
        }
        let dummy_toks = vec![1i32; step.seqs.len()];
        let _ = sched.commit_step_fast(&step, &dummy_toks);
        if finishing_steps > 0 {
            break;
        }
    }
    assert_eq!(intermediate_steps, 7);
    assert_eq!(finishing_steps, 1);
}
