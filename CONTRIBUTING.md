# Contributing to 1CatRT

Thank you for contributing to **1CatRT** (formerly 1Cat-vLLM V2) — the pure-Rust 2024 + zero-PyTorch AOT CUDA 12.8 inference engine for NVIDIA Tesla V100 (SM70).

> Legacy V1 (Python/PyTorch) is archived read-only on branch `release/v1.6` and tag `v1.6.1`. All active development targets V2 (`crates/` + `csrc/sm70/`). Zero tracked Python (`.py`) files or `libtorch` dependencies are allowed in V2.

## Required Reading Before Coding

1. **[1Cat V2 Architecture Constitution](docs/contributing/1cat-v2-architecture.md)** — Mandatory 6-layer acyclic stack, C ABI naming, zero-`unsafe` boundaries, LOC caps, PTX zero-spill (`lmem == 0B`), and operator/model contracts.
2. **[V2 Codebase Guide & Roadmap](docs/design/v2-codebase-guide-and-roadmap.md)** — Module map, reusable `blocks/*` catalog, 8 kernel capability families, and step-by-step onboarding playbooks.
3. **[Runtime Acceptance Contract](docs/contributing/1cat-development.md#runtime-acceptance-contract)** — Root-cause-driven experiments, bounded numerical tolerances, and Track A/B evidence rules.
4. **[Agent Instructions](AGENTS.md)** — Mandatory policy for all AI-assisted contributions.

## Development Environment

### Prerequisites (Linux x86_64 + NVIDIA V100 SM70)

- **CUDA Toolkit**: 12.8 (minimum 12.0) with `nvcc` and `cuobjdump` on `PATH`
- **C/C++ Build Tools**: `cmake >= 3.20`, `ninja-build`, `g++` (C++20)
- **Rust Toolchain**: `1.95.0` (pinned by `rust-toolchain.toml`) with `rustfmt` and `clippy`
- **Optional Linters**: `shellcheck`, `clang-format` (`.clang-format`), `pre-commit`

### Build, Audit & Test Loop

```bash
# 1. Configure & build AOT sm_70 lib1cat_sm70.so + CTests
cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j"$(nproc)"
ctest --test-dir build/cpp --output-on-failure

# 2. Check Rust formatting, Clippy (-D warnings), unit tests & release binary
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked

# 3. Run SM70 PTX/SASS zero-spill audit (lmem == 0B) & 20/20 hygiene gate
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
crates/target/release/onecat audit-ptx build/cpp/lib1cat_sm70.so --strict
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
```

## Non-Negotiable CI Gates

Every pull request must pass `.github/workflows/v2-ci.yml`:

- **20/20 Source & Leak Hygiene**: `bash tools/v2/check_v2_hygiene.sh --check-source .` (pure C ABI headers, zero Torch/Python, zero hot-path `getenv()`, strict 8-family kernel taxonomy, `EngineConfig <= 25` fields, `extern "C"` confined to `onecat-sys`, zero `unsafe` in `models/engine/serve/vision`, file LOC caps, 1:1 C ABI ↔ Rust FFI symbol parity, zero production `.unwrap()/.expect()`, zero internal cluster/NAS leaks, zero `ModelFamily::` branches in `onecat-engine`, and strict `onecat-ops -> onecat-sys` crate DAG).
- **Zero Tracked Python**: `git ls-files '*.py'` must be empty.
- **Shellcheck**: `shellcheck -s bash --severity=error tools/v2/*.sh`.
- **Rust Quality**: `cargo fmt --all -- --check` and `cargo clippy --workspace --locked --all-targets -- -D warnings`.
- **ABI & Silicon Audit**: `test_abi_layout`, `onecat-sys` ABI layout tests, ELF `DT_NEEDED` check (`0 libtorch`, `0 libpython`), and `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`).

## Pull Requests, DCO & AI Disclosure

- **DCO Sign-Off**: Every commit must certify the [Developer Certificate of Origin](DCO) via `git commit -s` (`Signed-off-by: Name <email>`).
- **AI-Assisted Contributions**: A human submitter must review every changed line, run relevant verification commands, disclose AI assistance in the PR description, and add `Co-authored-by:` commit trailers (see [AGENTS.md](AGENTS.md)).
- **PR Description**: Fill in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) with exact test commands, Track A (`--no-spec-dynamic`) vs. Track B numbers for performance changes, and explicit unverified scope.
- **Community Standards & Security**: Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and report security vulnerabilities privately via [SECURITY.md](SECURITY.md).

For fuller onboarding guidance, see [docs/contributing/README.md](docs/contributing/README.md).
