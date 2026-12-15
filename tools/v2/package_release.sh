#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build a zero-LD_LIBRARY_PATH Linux x86_64 SM70 release tarball containing
# `bin/onecat`, `lib/lib1cat_sm70.so`, `install.sh`, `LICENSE`, `NOTICE`, and
# `SHA256SUMS`.
#
# Modes:
#   --bundle-cuda (default): also bundles CUDA 12 runtime shared libraries
#       (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`) for hosts
#       with only the NVIDIA driver. Redistribution of those NVIDIA libraries
#       is governed by the NVIDIA CUDA Toolkit EULA (see NOTICE).
#   --thin / --no-cuda-libs: omits NVIDIA proprietary CUDA shared libraries so
#       public redistributions contain only Apache-2.0 1Cat binaries (target
#       host must provide CUDA 12 runtime libraries).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: package_release.sh [--thin|--no-cuda-libs|--bundle-cuda] [BIN_SRC] [LIB_SRC] [OUT_DIR]

Defaults:
  BIN_SRC = crates/target/release/onecat
  LIB_SRC = build/cpp/lib1cat_sm70.so
  OUT_DIR = ./dist

Options:
  --thin, --no-cuda-libs   Omit NVIDIA CUDA 12 shared libraries (pure Apache-2.0 bundle)
  --bundle-cuda            Bundle CUDA 12 runtime shared libraries (default; subject to NVIDIA CUDA EULA)
  -h, --help               Show this help message
EOF
}

BUNDLE_CUDA=1
POS_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --thin|--no-cuda-libs)
      BUNDLE_CUDA=0
      ;;
    --bundle-cuda)
      BUNDLE_CUDA=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      ;;
    -*)
      echo "ERROR: unknown option: $arg" >&2
      usage >&2
      exit 2
      ;;
    *)
      POS_ARGS+=("$arg")
      ;;
  esac
done

BIN_SRC="crates/target/release/onecat"
LIB_SRC="build/cpp/lib1cat_sm70.so"
OUT_DIR="./dist"
if [[ "${#POS_ARGS[@]}" -ge 1 ]]; then
  BIN_SRC="${POS_ARGS[0]}"
fi
if [[ "${#POS_ARGS[@]}" -ge 2 ]]; then
  LIB_SRC="${POS_ARGS[1]}"
fi
if [[ "${#POS_ARGS[@]}" -ge 3 ]]; then
  OUT_DIR="${POS_ARGS[2]}"
fi
if [[ "${#POS_ARGS[@]}" -gt 3 ]]; then
  echo "ERROR: expected at most 3 positional arguments" >&2
  usage >&2
  exit 2
fi

if [[ ! -x "$BIN_SRC" ]]; then
  echo "ERROR: executable onecat binary not found at $BIN_SRC" >&2
  exit 1
fi
if [[ ! -f "$LIB_SRC" ]]; then
  echo "ERROR: lib1cat_sm70.so not found at $LIB_SRC" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/bundle/bin" "$STAGE/bundle/lib" "$OUT_DIR"
install -m 0755 "$BIN_SRC" "$STAGE/bundle/bin/onecat"
install -m 0755 "$LIB_SRC" "$STAGE/bundle/lib/lib1cat_sm70.so"
install -m 0644 "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/bundle/"

# Check the staged pair, even when another build is on the caller's library path.
VERSION="$(LD_LIBRARY_PATH="$STAGE/bundle/lib:${LD_LIBRARY_PATH:-}" "$STAGE/bundle/bin/onecat" --version)"
VERSION="${VERSION#onecat }"
if [[ "$BUNDLE_CUDA" -eq 1 ]]; then
  PKG_NAME="onecat-v2-${VERSION}-linux-x86_64-sm70"
else
  PKG_NAME="onecat-v2-${VERSION}-linux-x86_64-sm70-thin"
fi
mv "$STAGE/bundle" "$STAGE/$PKG_NAME"

if [[ "$BUNDLE_CUDA" -eq 1 ]]; then
  # Bundle CUDA 12 runtime shared libraries so hosts with only the NVIDIA driver run out of the box.
  for soname in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    resolved="$(ldd "$LIB_SRC" | awk -v s="$soname" '$1 == s && $3 ~ /^\// {print $3}')"
    if [[ -n "$resolved" && -f "$resolved" ]]; then
      cp -L "$resolved" "$STAGE/$PKG_NAME/lib/$soname"
      chmod 0644 "$STAGE/$PKG_NAME/lib/$soname"
      echo "[package] bundled $soname <- $resolved"
    else
      echo "[package] missing $soname required for a portable bundle (use --thin to omit CUDA libs)" >&2
      exit 1
    fi
  done

  cat > "$STAGE/$PKG_NAME/CUDA_EULA_NOTICE.txt" <<'EOF'
NVIDIA CUDA Toolkit Redistributable Runtime Libraries Notice
============================================================

This portable archive bundles NVIDIA CUDA 12 runtime shared libraries:
  - lib/libcudart.so.12
  - lib/libcublas.so.12
  - lib/libcublasLt.so.12

These NVIDIA binary files are NOT licensed under Apache-2.0. Their use and
redistribution are governed by the NVIDIA CUDA Toolkit End User License
Agreement (EULA), including Attachment A (Redistributable Code):
  https://docs.nvidia.com/cuda/eula/index.html

If you require a pure Apache-2.0 archive without NVIDIA proprietary binaries,
build a thin bundle with `package_release.sh --thin` and install the CUDA 12
runtime libraries directly from NVIDIA on the target host.
EOF
  chmod 0644 "$STAGE/$PKG_NAME/CUDA_EULA_NOTICE.txt"
  echo "[package] NOTE: bundle includes NVIDIA CUDA 12 runtime libs (see CUDA_EULA_NOTICE.txt and NOTICE)"
else
  echo "[package] --thin mode: omitting NVIDIA CUDA 12 runtime libraries (target host must provide CUDA 12 runtime)"
fi

cat > "$STAGE/$PKG_NAME/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
PREFIX="/usr/local"
if [[ "${1:-}" == "--user" ]]; then
  PREFIX="${HOME}/.local"
elif [[ -n "${1:-}" ]]; then
  PREFIX="$1"
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
(cd "$SCRIPT_DIR" && sha256sum --check SHA256SUMS)
mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/share/licenses/onecat"
install -m 0644 "$SCRIPT_DIR/LICENSE" "$SCRIPT_DIR/NOTICE" "$PREFIX/share/licenses/onecat/"
if [[ -f "$SCRIPT_DIR/CUDA_EULA_NOTICE.txt" ]]; then
  install -m 0644 "$SCRIPT_DIR/CUDA_EULA_NOTICE.txt" "$PREFIX/share/licenses/onecat/"
fi
install -m 0755 "$SCRIPT_DIR/bin/onecat" "$PREFIX/bin/onecat"
for f in "$SCRIPT_DIR"/lib/*.so*; do
  [[ -e "$f" ]] || continue
  install -m 0644 "$f" "$PREFIX/lib/$(basename "$f")"
done
echo "Installed 1Cat-vLLM V2 to $PREFIX/bin/onecat"
"$PREFIX/bin/onecat" --version
echo "Run: $PREFIX/bin/onecat doctor"
EOF
chmod 0755 "$STAGE/$PKG_NAME/install.sh"

(
  cd "$STAGE/$PKG_NAME"
  if [[ "$BUNDLE_CUDA" -eq 1 ]]; then
    env -u LD_LIBRARY_PATH bin/onecat --version
    sha256sum bin/onecat lib/*.so* install.sh LICENSE NOTICE CUDA_EULA_NOTICE.txt > SHA256SUMS
  else
    bin/onecat --version
    sha256sum bin/onecat lib/*.so* install.sh LICENSE NOTICE > SHA256SUMS
  fi
)

TARBALL="$OUT_DIR/${PKG_NAME}.tar.gz"
tar -C "$STAGE" -czf "$TARBALL" "$PKG_NAME"
(cd "$OUT_DIR" && sha256sum "$PKG_NAME.tar.gz" > "$PKG_NAME.tar.gz.sha256")
echo "[package] DONE -> $TARBALL"
ls -lh "$TARBALL" "${TARBALL}.sha256"
