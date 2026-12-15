#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on a dedicated V100 runner with a local, prepacked model and pinned baselines.
set -euo pipefail

cd "$(dirname "$0")/../.."
bin=crates/target/release/onecat
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
model=${ONECAT_NIGHTLY_MODEL:?set the prepacked model directory}
tp=${ONECAT_NIGHTLY_TP:-4}
port=${ONECAT_NIGHTLY_PORT:-28936}
url="http://127.0.0.1:$port"
name="nightly-$$"
bench=
bench_args=()
http_args=()
case "${1:-}" in
  --smoke) echo "Smoke only, no regression baselines" ;;
  "")
    bench=${ONECAT_NIGHTLY_BENCH_BASELINE:?set the fixed-width bench baseline}
    http=${ONECAT_NIGHTLY_HTTP_BASELINE:?set the serving baseline}
    [[ -s "$bench" && -s "$http" ]] || { echo "Missing nightly baseline" >&2; exit 1; }
    bench_args=(--baseline-json "$bench")
    http_args=(--baseline-json "$http")
    ;;
  *) echo "Usage: $0 [--smoke]" >&2; exit 2 ;;
esac
[[ -s "$model/pack_meta.json" && -s "$model/config.json" && -s "$model/tokenizer.json" ]] ||
  { echo "Expected a self-contained .1cw pack" >&2; exit 1; }
command -v curl >/dev/null
jq -e --argjson tp "$tp" '.tp_size == $tp and .pp_size == 1' "$model/pack_meta.json" >/dev/null ||
  { echo "Pack topology differs from the requested single-node TP" >&2; exit 1; }
if [[ -n "${bench:-}" ]] && jq -e '.has_mtp or .has_dflash2' "$model/pack_meta.json" >/dev/null; then
  jq -e '.ms_per_round | type == "number" and . > 0' "$bench" >/dev/null ||
    { echo "A speculative bench baseline must include ms_per_round" >&2; exit 1; }
fi
mkdir -p build
export NO_PROXY=127.0.0.1,localhost

# Keep independent reports even when the first track violates a threshold.
failed=0
"$bin" verify --model "$model" --tp "$tp" --no-spec-dynamic "${bench_args[@]}" \
  --json-out build/v100_bench.json || failed=1

stop_server() {
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" || true
}
"$bin" serve --host 127.0.0.1 --port "$port" --model "$model" --tp "$tp" \
  --served-name "$name" --max-context 8192 --max-concurrency 1 >build/v100_serve.log 2>&1 &
pid=$!
trap stop_server EXIT
trap 'exit 1' INT TERM
deadline=$((SECONDS + 180))
until curl --noproxy '*' --max-time 2 -fs "$url/health" 2>/dev/null |
  jq -e --arg model "$name" '.status == "ok" and .ready_secs > 0 and .model == $model' >/dev/null; do
  if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
    echo "Nightly server failed to start, see build/v100_serve.log" >&2
    exit 1
  fi
  sleep 1
done
"$bin" verify --base-url "$url" --model "$name" "${http_args[@]}" \
  --json-out build/v100_http.json || failed=1
exit "$failed"
