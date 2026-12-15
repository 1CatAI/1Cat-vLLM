<!-- markdownlint-disable -->
PLEASE FILL IN THE PR DESCRIPTION BELOW BEFORE REQUESTING REVIEW.

## Purpose

- Summary of change & linked issue (`Fixes #...` / `Refs #...`):
- Why this does not duplicate an existing open PR:
- AI assistance disclosure (write `None` or state tools used & confirm human line-by-line review):

## Architecture & Scope

- Affected V2 layers (`L0` runtime / `L1` comm / `L2` SM70 kernels / `L2.5` sys-ops / `L3` plan-weights-kv-vision-models / `L4` engine / `L5` serve-cli / `docs-ci`):
- Existing family path / `blocks/*` / C ABI reused (and rationale for any new operator or runner):
- Unverified scope or follow-up gaps:

| Path / capability | Format / precision | Conditions (shape, TP/PP, KV codec, graph) | Expected selection / fallback | Evidence (static / unit / ctest / V100 measured) | Unverified scope |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

## Verification & Test Results

> For documentation-only changes, write **N/A — docs/tooling only** for GPU rows and run `bash tools/v2/check_v2_hygiene.sh --check-source .`.

- [ ] `bash tools/v2/check_v2_hygiene.sh --check-source .` (20/20 gates)
- [ ] `shellcheck -s bash --severity=error tools/v2/*.sh`
- [ ] `cargo fmt --manifest-path crates/Cargo.toml --all -- --check`
- [ ] `cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings`
- [ ] `cargo test --manifest-path crates/Cargo.toml --workspace --locked`
- [ ] `ctest --test-dir build/cpp --output-on-failure` (or `test_abi_layout` on CPU)
- [ ] `onecat audit-ptx build/cpp/lib1cat_sm70.so --strict` (`sms=['70']`, `max_lmem == 0B`)
- [ ] DCO sign-off on all commits (`git commit -s`)

### Benchmark / Quality Evidence (required for runtime or kernel changes)

- Baseline commit SHA vs. PR commit SHA:
- Hardware & clocks (`onecat doctor --json` summary):
- Track A (`--no-spec-dynamic`, fixed-K raw `ms/round`) before -> after:
- Track B (default dynamic) & `onecat verify` / task-quality results:

---
**BEFORE SUBMITTING, PLEASE READ [CONTRIBUTING.md](https://github.com/1CatAI/1Cat-vLLM/blob/main/CONTRIBUTING.md) and [docs/contributing/1cat-v2-architecture.md](https://github.com/1CatAI/1Cat-vLLM/blob/main/docs/contributing/1cat-v2-architecture.md).**
