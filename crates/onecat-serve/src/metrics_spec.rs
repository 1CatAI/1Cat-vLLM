// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Speculative-decode Prometheus telemetry (RSI-0049 per-tier counters).

use std::fmt::Write;

use onecat_engine::{SchedulerMetricsSnapshot, SpecTelemetryStats};

/// Appends the speculative-decode metric family to the Prometheus exposition: draft token
/// flow, acceptance ratio, mean wall time per verification round, the fixed-width round
/// distribution behind the dynamic-K controller, and the regular-decode baseline for
/// like-for-like comparison (#1891).
pub(super) fn append_spec_telemetry(out: &mut String, escaped: &str, sp: &SpecTelemetryStats) {
    let accept_ratio = if sp.draft_proposed > 0 {
        sp.draft_accepted as f64 / sp.draft_proposed as f64
    } else {
        0.0
    };
    let avg_round_s = if sp.spec_batch_rounds > 0 {
        sp.spec_round_wall_us as f64 / 1e6 / sp.spec_batch_rounds as f64
    } else {
        0.0
    };
    let regular_avg_step_s = if sp.regular_decode_steps > 0 {
        sp.regular_decode_wall_us as f64 / 1e6 / sp.regular_decode_steps as f64
    } else {
        0.0
    };
    let _ = write!(
        out,
        "# HELP onecat_spec_decode_draft_tokens_total Cumulative draft tokens proposed by the drafter.\n\
         # TYPE onecat_spec_decode_draft_tokens_total counter\n\
         onecat_spec_decode_draft_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_draft_accepted_total Cumulative draft tokens accepted by verification.\n\
         # TYPE onecat_spec_decode_draft_accepted_total counter\n\
         onecat_spec_decode_draft_accepted_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_verified_tokens_total Cumulative tokens processed by speculative verification rounds.\n\
         # TYPE onecat_spec_decode_verified_tokens_total counter\n\
         onecat_spec_decode_verified_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_delivered_tokens_total Cumulative target tokens delivered by speculative decoding.\n\
         # TYPE onecat_spec_decode_delivered_tokens_total counter\n\
         onecat_spec_decode_delivered_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_trimmed_tokens_total Cumulative speculative tokens trimmed after acceptance.\n\
         # TYPE onecat_spec_decode_trimmed_tokens_total counter\n\
         onecat_spec_decode_trimmed_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_spec_decode_accept_ratio Accepted draft tokens over proposed draft tokens [0..1].\n\
         # TYPE onecat_spec_decode_accept_ratio gauge\n\
         onecat_spec_decode_accept_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_avg_round_seconds Mean wall time per speculative verification round.\n\
         # TYPE onecat_spec_decode_avg_round_seconds gauge\n\
         onecat_spec_decode_avg_round_seconds{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_spec_decode_rounds_by_k Cumulative speculative verification rounds at draft width k.\n\
         # TYPE onecat_spec_decode_rounds_by_k counter\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"1\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"2\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"3\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"4\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"5\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"6\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"7\"}} {}\n\
         onecat_spec_decode_rounds_by_k{{model=\"{escaped}\",width=\"8\"}} {}\n\
         # HELP onecat_regular_decode_steps_total Cumulative pure regular-decode GPU steps (no speculation).\n\
         # TYPE onecat_regular_decode_steps_total counter\n\
         onecat_regular_decode_steps_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_tokens_total Cumulative tokens emitted by pure regular-decode GPU steps.\n\
         # TYPE onecat_regular_decode_tokens_total counter\n\
         onecat_regular_decode_tokens_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_regular_decode_avg_step_seconds Mean wall time per pure regular-decode GPU step.\n\
         # TYPE onecat_regular_decode_avg_step_seconds gauge\n\
         onecat_regular_decode_avg_step_seconds{{model=\"{escaped}\"}} {:.6}\n",
        sp.draft_proposed,
        sp.draft_accepted,
        sp.verified_tokens,
        sp.delivered_tokens,
        sp.trimmed_tokens,
        accept_ratio,
        avg_round_s,
        // The engine records width k at rounds_by_k[k - 1] (telemetry.rs, k in 1..=8).
        sp.rounds_by_k[0],
        sp.rounds_by_k[1],
        sp.rounds_by_k[2],
        sp.rounds_by_k[3],
        sp.rounds_by_k[4],
        sp.rounds_by_k[5],
        sp.rounds_by_k[6],
        sp.rounds_by_k[7],
        sp.regular_decode_steps,
        sp.regular_decode_tokens,
        regular_avg_step_s,
    );
}

/// Appends SGLang-aligned scheduler phase, preemption, queue-wait & Decode ITL Prometheus metrics.
pub(super) fn append_scheduler_telemetry(
    out: &mut String,
    escaped: &str,
    sc: &SchedulerMetricsSnapshot,
) {
    let pf_ratio = sc.prefill_time_share_pct / 100.0;
    let dec_ratio = sc.decode_time_share_pct / 100.0;
    let _ = write!(
        out,
        "# HELP onecat_scheduler_prefill_yields_total Cumulative prefill-to-decode yields protecting active decoder ITL.\n\
         # TYPE onecat_scheduler_prefill_yields_total counter\n\
         onecat_scheduler_prefill_yields_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_preemptions_total Cumulative KV OOM sequence preemptions back to waiting queue.\n\
         # TYPE onecat_scheduler_preemptions_total counter\n\
         onecat_scheduler_preemptions_total{{model=\"{escaped}\"}} {}\n\
         # HELP onecat_scheduler_prefill_time_share_ratio Fraction of GPU step time spent in Pure-Prefill [0..1].\n\
         # TYPE onecat_scheduler_prefill_time_share_ratio gauge\n\
         onecat_scheduler_prefill_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_decode_time_share_ratio Fraction of GPU step time spent in Pure-Decode [0..1].\n\
         # TYPE onecat_scheduler_decode_time_share_ratio gauge\n\
         onecat_scheduler_decode_time_share_ratio{{model=\"{escaped}\"}} {:.6}\n\
         # HELP onecat_scheduler_queue_wait_ms Rolling scheduler admission queue-wait latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_queue_wait_ms gauge\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_queue_wait_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         # HELP onecat_scheduler_itl_ms Rolling per-sequence inter-token decode latency quantiles in milliseconds.\n\
         # TYPE onecat_scheduler_itl_ms gauge\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.5\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.95\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"0.99\"}} {:.3}\n\
         onecat_scheduler_itl_ms{{model=\"{escaped}\",quantile=\"max\"}} {:.3}\n",
        sc.prefill_yields,
        sc.preemptions_total,
        pf_ratio,
        dec_ratio,
        sc.queue_wait_p50_ms,
        sc.queue_wait_p95_ms,
        sc.itl_p50_ms,
        sc.itl_p95_ms,
        sc.itl_p99_ms,
        sc.itl_max_ms,
    );
}
