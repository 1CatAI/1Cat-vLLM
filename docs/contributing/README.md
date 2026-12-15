# 1Cat-vLLM V2 Developer Guide

Welcome to **1Cat-vLLM V2** (`1CatAI/1Cat-vLLM`). All active development targets the pure-Rust 2024 + AOT SM70 CUDA 12.8 stack (`crates/` + `csrc/sm70/`).

> Legacy Python/PyTorch V1 is preserved read-only on `release/v1.6` / tag `v1.6.1`. Do not introduce Python files (`.py`), `libtorch`, `libpython`, or Triton JIT dependencies into V2.

## 1. Repository Layout

- `csrc/sm70/include/onecat/` — Pure C99 public C ABI headers (`<= 800 LOC`, zero CUDA/C++/STL/Torch headers).
- `csrc/sm70/runtime/` — L0 CUDA runtime (`DeviceSession`, `VramPool`, `PinnedRing`, `GraphCache`, `abi_layout.cpp`).
- `csrc/sm70/comm/` — L1 NVLink 1-RTT LL / DirectPush / P2P-LL communicators and dynamic-`dlopen` IB NCCL.
- `csrc/sm70/kernels/<family>/` — L2 AOT `sm_70` kernels strictly partitioned across 8 capability families (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`; `<= 1,500 LOC/file`, `max_lmem == 0B`).
- `csrc/sm70/tests/` — CTest silicon & ABI layout suite.
- `crates/` — 10-crate Rust 2024 workspace (`onecat-sys` → `onecat-ops` → `onecat-{plan,kv,weights,vision,models}` → `onecat-engine` → `onecat-{serve,cli}`).
- `tools/v2/` — Hygiene gate (`check_v2_hygiene.sh`), release bundler (`package_release.sh`), and optional remote SSH build helper (`remote_build_sm70.sh`).
- `docker/Dockerfile.v2` — Lean multi-stage CUDA 12.8 builder & runtime container.

Before writing code, read:
- **[1Cat V2 Architecture Constitution](1cat-v2-architecture.md)**
- **[V2 Codebase Guide & Roadmap](../design/v2-codebase-guide-and-roadmap.md)**
- **[Runtime Acceptance Contract](1cat-development.md)**

## 2. Building & Testing Locally

### Clone & Prerequisites

```bash
git clone https://github.com/1CatAI/1Cat-vLLM.git
cd 1Cat-vLLM
```

Required tools on Linux x86_64 with NVIDIA CUDA Toolkit 12.8 (minimum 12.0):
- `cmake >= 3.20`, `ninja-build`, C++20 compiler (`g++`), `nvcc`, `cuobjdump`
- Rust `1.95.0` (pinned in `rust-toolchain.toml`) with `rustfmt` and `clippy`
- `shellcheck` and `clang-format` (for shell & CUDA formatting)

### Build SM70 CUDA Library & Run CTests

```bash
cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j"$(nproc)"

# Full silicon suite on a V100 host:
ctest --test-dir build/cpp --output-on-failure

# CPU-only ABI layout verification (no GPU required):
ctest --test-dir build/cpp -R test_abi_layout --output-on-failure
```

### Build, Lint & Test Rust Workspace

```bash
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked
```

### Hygiene Gate & SM70 PTX Zero-Spill Audit

```bash
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
crates/target/release/onecat audit-ptx build/cpp/lib1cat_sm70.so --strict
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
shellcheck -s bash --severity=error tools/v2/*.sh
```

### Optional: Remote V100 Sync & Build

When editing on a laptop/workstation and compiling on a remote V100 host configured in `~/.ssh/config`:

```bash
bash tools/v2/remote_build_sm70.sh <ssh-host-alias>
```

Override remote paths via `ONECAT_REMOTE_SRC`, `ONECAT_REMOTE_BUILD`, `ONECAT_REMOTE_BIN`, `ONECAT_REMOTE_RUSTUP_HOME`, and `ONECAT_REMOTE_CARGO_HOME`.

## 3. Adding Kernels or Models

- **SM70 Operators**: Follow Section 3 of [1cat-v2-architecture.md](1cat-v2-architecture.md) — reuse existing capability families, keep C ABI headers pure C without model/shape prefixes, update the 3-way ABI layout checks (`abi_layout.cpp`, `test_abi_layout.cu`, `crates/onecat-sys/src/abi_layout_tests.rs`), guard stream-only entries with `ScopedDevice`, and pass `onecat audit-ptx --strict` (`lmem == 0B`).
- **Model Architectures & Quantization**: Follow Section 4 of [1cat-v2-architecture.md](1cat-v2-architecture.md) — extend existing `ModelFamily` recipes and `crates/onecat-models/src/blocks/*` before adding a new runner, keep every non-sys `.rs` file `<= 800 LOC`, maintain `0 unsafe` in `models/engine/serve/vision`, and report Track A (`--no-spec-dynamic`) and Track B benchmarks separately.

## 4. Submitting Pull Requests

- **Search first**: Check [existing issues](https://github.com/1CatAI/1Cat-vLLM/issues) and open PRs before starting work.
- **PR title prefixes**: Use concise prefixes such as `[Bugfix]`, `[Kernel]`, `[Model]`, `[Engine]`, `[Serve]`, `[CI/Build]`, or `[Doc]`.
- **DCO Sign-Off**: All commits must include `Signed-off-by:` (`git commit -s`) certifying the [DCO](../../DCO).
- **AI-Assisted Work**: Follow [AGENTS.md](../../AGENTS.md) — disclose AI tools in the PR description, add `Co-authored-by:` commit trailers, and ensure a human reviewer validates every changed line and test result.
- **Security**: Never file public issues for security vulnerabilities; use [SECURITY.md](../../SECURITY.md).
