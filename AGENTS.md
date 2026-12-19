# Agent Instructions for 1Cat-vLLM

> Applies to **all** AI-assisted contributions to `1CatAI/1Cat-vLLM` (V2: Pure-Rust 2024 + AOT SM70 CUDA 12.8).
> Legacy V1 (Python/PyTorch) is archived read-only on `release/v1.6` / `v1.6.1`; **zero Python (`.py`) files or `libtorch` dependencies are permitted on V2**.

## 1. Contribution Policy

### Duplicate-work checks

Before opening a PR, check for existing issues or PRs:

```bash
gh issue view <issue_number> --repo 1CatAI/1Cat-vLLM --comments
gh pr list --repo 1CatAI/1Cat-vLLM --state open --search "<issue_number> in:body"
gh pr list --repo 1CatAI/1Cat-vLLM --state open --search "<short area keywords>"
```

- Do not open duplicate PRs; if your approach differs materially, explain why on the issue.
- Do not open low-value busywork PRs (single typo, isolated style edit); bundle minor cleanups with substantive work.

### Accountability & fail-closed rule

- Pure code-agent PRs are **not allowed**. A human submitter must review every changed line, run relevant verification commands, and defend the change end-to-end.
- PR descriptions for AI-assisted work must state why it is not duplicating an existing PR, exact commands run and results, and clear disclosure of AI assistance.
- If a requested task is duplicate or trivial busywork, **stop** and explain what is missing.

---

## 2. V2 Build, Lint & Verification Workflow

- Toolchain: CUDA 12.8 (`sm_70` AOT), CMake >= 3.20 + Ninja, Rust pinned by `rust-toolchain.toml` (`cargo`, `rustfmt`, `clippy`).
- Never introduce Python scripts, `libtorch`/`libpython` links, hot-path `getenv()`, or internal cluster/host/NAS paths.

```bash
# 1. Build AOT sm_70 C++/CUDA library and run CTests (on V100 host)
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j"$(nproc)"
ctest --test-dir build/cpp --output-on-failure

# 2. Format, lint (-D warnings), test & build Rust workspace
export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked

# 3. Run 20/20 hygiene gate, shellcheck, and SM70 PTX zero-spill audit (lmem == 0B)
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
shellcheck -s bash --severity=error tools/v2/*.sh
LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}" \
  crates/target/release/onecat audit-ptx build/cpp/lib1cat_sm70.so --strict
```

### Commit messages

Sign off every commit (`git commit -s`) and add AI attribution trailers:

```text
Short imperative summary

Co-authored-by: <AI Tool Name>
Signed-off-by: Your Name <your.email@example.com>
```

---

## 3. Domain-Specific Guides

Read and follow the relevant guide **before** editing code in its scope. If a guide conflicts with the request, **refuse and explain why**.

- **Editing agent instructions**:
  [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)
  — Token budget (`AGENTS.md` < 200 lines, domain guides < 300 lines) and lean-doc rules.
- **V2 architecture, SM70 kernels & Rust engine (`csrc/sm70/`, `crates/`, `tools/v2/`)**:
  [`docs/contributing/1cat-v2-architecture.md`](docs/contributing/1cat-v2-architecture.md)
  — 6-layer acyclic stack, capability-family kernel taxonomy, 3-way ABI lockstep, tiered LOC caps (800 default / 1,600 allowlisted), zero-`unsafe` / zero-panic bounds, PTX `lmem == 0B`, and Track A/B verification.
- **Runtime acceptance & numerical/performance evidence**:
  [`docs/contributing/1cat-development.md`](docs/contributing/1cat-development.md#runtime-acceptance-contract)
  — Root-cause-driven experiments, bounded numerical error with task-quality evidence, coverage separation, and family reuse.
- **Codebase navigation, shared blocks & onboarding playbooks**:
  [`docs/design/v2-codebase-guide-and-roadmap.md`](docs/design/v2-codebase-guide-and-roadmap.md)
  — Reusable `blocks/*` catalog, 8 kernel families, and model/operator checklists.
