#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sync local 1Cat-vLLM V2 sources to a remote SM70 (Tesla V100) host over SSH
# and build lib1cat_sm70.so + CTests + PTX/ELF hygiene gates + Rust `onecat`.
#
# Configurable environment variables (defaults resolve under remote $HOME):
#   ONECAT_REMOTE_SRC         Remote source mirror directory (default: $HOME/onecat-src)
#   ONECAT_REMOTE_BUILD       Remote build directory (default: $HOME/onecat-build)
#   ONECAT_REMOTE_BIN         Remote binary publish directory (default: $HOME/onecat-bin)
#   ONECAT_REMOTE_RUSTUP_HOME Optional remote RUSTUP_HOME override
#   ONECAT_REMOTE_CARGO_HOME  Optional remote CARGO_HOME override
#   ONECAT_CUDA_BIN           Remote CUDA bin directory (default: /usr/local/cuda/bin)
set -euo pipefail

# One SSH config host selects the same destination and port for rsync and ssh.
if [[ $# -ne 1 || ! "$1" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]]; then
  echo "Usage: $0 <ssh-config-host>" >&2
  echo "Optional env: ONECAT_REMOTE_SRC ONECAT_REMOTE_BUILD ONECAT_REMOTE_BIN ONECAT_REMOTE_RUSTUP_HOME ONECAT_REMOTE_CARGO_HOME ONECAT_CUDA_BIN" >&2
  exit 2
fi
host="$1"

REMOTE_HOME=""
if [[ -z "${ONECAT_REMOTE_SRC:-}" || -z "${ONECAT_REMOTE_BUILD:-}" || -z "${ONECAT_REMOTE_BIN:-}" ]]; then
  REMOTE_HOME="$(ssh "$host" 'printf %s "$HOME"')"
  if [[ -z "$REMOTE_HOME" ]]; then
    echo "ERROR: failed to resolve remote HOME on $host" >&2
    exit 1
  fi
fi

REMOTE_SRC="${ONECAT_REMOTE_SRC:-${REMOTE_HOME}/onecat-src}"
REMOTE_BUILD="${ONECAT_REMOTE_BUILD:-${REMOTE_HOME}/onecat-build}"
REMOTE_BIN="${ONECAT_REMOTE_BIN:-${REMOTE_HOME}/onecat-bin}"
REMOTE_RUSTUP_HOME="${ONECAT_REMOTE_RUSTUP_HOME:-}"
REMOTE_CARGO_HOME="${ONECAT_REMOTE_CARGO_HOME:-}"
CUDA_BIN="${ONECAT_CUDA_BIN:-/usr/local/cuda/bin}"

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

echo "=== 1. Syncing csrc/sm70, crates, tools/v2 to ${host}:${REMOTE_SRC} ==="
ssh "$host" bash -s -- "$REMOTE_SRC" <<'EOS'
set -euo pipefail
mkdir -p "$1/csrc" "$1/tools"
EOS

rsync -az --delete --exclude 'build/' csrc/sm70 "${host}:${REMOTE_SRC}/csrc/"
rsync -az --delete --exclude 'target/' crates "${host}:${REMOTE_SRC}/"
rsync -az --delete tools/v2 "${host}:${REMOTE_SRC}/tools/"
rsync -az LICENSE NOTICE rust-toolchain.toml "${host}:${REMOTE_SRC}/"

echo "=== 2. Building lib1cat_sm70.so + CTests + Audit Gates + Rust onecat on $host ==="
ssh "$host" bash -s -- \
  "$REMOTE_SRC" "$REMOTE_BUILD" "$REMOTE_BIN" \
  "$REMOTE_RUSTUP_HOME" "$REMOTE_CARGO_HOME" "$CUDA_BIN" <<'EOS'
set -euo pipefail

SRC="$1"
BUILD="$2"
BIN_OUT="$3"
if [[ -n "$4" ]]; then
  export RUSTUP_HOME="$4"
fi
if [[ -n "$5" ]]; then
  export CARGO_HOME="$5"
fi
CUDA_BIN="$6"
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:${CUDA_BIN}:$PATH"

mkdir -p "$BUILD/cpp" "$BUILD/cargo-target"

echo "--- [A] Source Hygiene Gate ---"
bash "$SRC/tools/v2/check_v2_hygiene.sh" --check-source "$SRC"

echo "--- [B] CMake + Ninja Build (sm_70 AOT lib1cat_sm70.so + CTests) ---"
cmake -S "$SRC/csrc/sm70" -B "$BUILD/cpp" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build "$BUILD/cpp" -j"$(nproc)"

echo "--- [C] ELF Hygiene Gate (0 libtorch, 0 libpython) ---"
bash "$SRC/tools/v2/check_v2_hygiene.sh" --check-elf "$BUILD/cpp"

echo "--- [D] Rust 2024 Workspace Build (onecat binary) ---"
export ONECAT_SM70_LIB_DIR="$BUILD/cpp"
export CARGO_TARGET_DIR="$BUILD/cargo-target"
cargo build --manifest-path "$SRC/crates/Cargo.toml" --release --locked
bash "$SRC/tools/v2/check_v2_hygiene.sh" --check-elf "$BUILD/cargo-target/release"

echo "--- [E] Build-Time SM70 Silicon Audit (lmem == 0, pure-Rust onecat audit-ptx) ---"
LD_LIBRARY_PATH="$BUILD/cpp:${LD_LIBRARY_PATH:-}" \
  "$BUILD/cargo-target/release/onecat" audit-ptx "$BUILD/cpp/lib1cat_sm70.so" --strict \
  --json-out "$BUILD/sm70_ptx_audit.json"

echo "--- [F] CTest Real-V100 Silicon Suite ---"
ctest --test-dir "$BUILD/cpp" --output-on-failure

echo "--- [G] Smoke: onecat doctor ---"
LD_LIBRARY_PATH="$BUILD/cpp:${LD_LIBRARY_PATH:-}" "$BUILD/cargo-target/release/onecat" doctor

echo "--- [H] Publish unified v2 binaries to $BIN_OUT ---"
mkdir -p "$BIN_OUT"
cp -f "$BUILD/cpp/lib1cat_sm70.so" "$BIN_OUT/lib1cat_sm70.so.tmp"
cp -f "$BUILD/cargo-target/release/onecat" "$BIN_OUT/onecat.tmp"
mv -f "$BIN_OUT/lib1cat_sm70.so.tmp" "$BIN_OUT/lib1cat_sm70.so"
mv -f "$BIN_OUT/onecat.tmp" "$BIN_OUT/onecat"
ls -lh "$BIN_OUT/lib1cat_sm70.so" "$BIN_OUT/onecat"
EOS
