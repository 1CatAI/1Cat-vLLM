#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build zero-LD_LIBRARY_PATH Linux x86_64 SM70 release archives for 1CatRT
# (tarball `.tar.gz` + `.sha256`, and optional Debian/Ubuntu `.deb` + `.sha256`).
#
# Modes:
#   --bundle-cuda (default): bundles CUDA 12 runtime shared libraries
#       (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`) for hosts
#       with only the NVIDIA driver. Redistribution of those NVIDIA libraries
#       is governed by the NVIDIA CUDA Toolkit EULA (see NOTICE).
#   --thin / --no-cuda-libs: omits NVIDIA proprietary CUDA shared libraries so
#       public redistributions contain only Apache-2.0 1CatRT binaries (target
#       host must provide CUDA 12 runtime libraries).
#   --deb: additionally builds an Ubuntu/Debian amd64 `.deb` package alongside
#       the `.tar.gz` archive (requires `dpkg-deb`).
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: package_release.sh [--thin|--no-cuda-libs|--bundle-cuda] [--deb] [BIN_SRC] [LIB_SRC] [OUT_DIR]

Defaults:
  BIN_SRC = crates/target/release/onecat
  LIB_SRC = build/cpp/lib1cat_sm70.so
  OUT_DIR = ./dist

Options:
  --thin, --no-cuda-libs   Omit NVIDIA CUDA 12 shared libraries (pure Apache-2.0 bundle)
  --bundle-cuda            Bundle CUDA 12 runtime shared libraries (default; subject to NVIDIA CUDA EULA)
  --deb                    Also build a Debian/Ubuntu amd64 `.deb` installer package
  -h, --help               Show this help message
EOF
}

BUNDLE_CUDA=1
BUILD_DEB=0
POS_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --thin|--no-cuda-libs)
      BUNDLE_CUDA=0
      ;;
    --bundle-cuda)
      BUNDLE_CUDA=1
      ;;
    --deb)
      BUILD_DEB=1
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
if [[ "$BUILD_DEB" -eq 1 ]] && ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "ERROR: --deb requested but dpkg-deb is not installed" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/bundle/bin" "$STAGE/bundle/lib" "$OUT_DIR"
install -m 0755 "$BIN_SRC" "$STAGE/bundle/bin/onecat"
install -m 0755 "$LIB_SRC" "$STAGE/bundle/lib/lib1cat_sm70.so"
install -m 0644 "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/bundle/"

# Strip any build-host absolute RPATH/RUNPATH so distributed binaries resolve strictly via $ORIGIN.
if command -v patchelf >/dev/null 2>&1; then
  patchelf --set-rpath '$ORIGIN:$ORIGIN/../lib' "$STAGE/bundle/bin/onecat"
  patchelf --set-rpath '$ORIGIN' "$STAGE/bundle/lib/lib1cat_sm70.so"
fi

if command -v readelf >/dev/null 2>&1; then
  bin_rpath="$(readelf -d "$STAGE/bundle/bin/onecat" 2>/dev/null | awk '/\((RUNPATH|RPATH)\)/ {print $NF}' | tr -d '[]' || true)"
  if [[ -n "$bin_rpath" ]]; then
    IFS=':' read -r -a rpath_entries <<< "$bin_rpath"
    for entry in "${rpath_entries[@]}"; do
      case "$entry" in
        '$ORIGIN'|'$ORIGIN/../lib')
          ;;
        *)
          echo "ERROR: build-host path leaked into bin/onecat RUNPATH: '$entry'" >&2
          echo "Hint: rebuild with ONECAT_RELEASE_BUILD=1 or install patchelf before packaging." >&2
          exit 1
          ;;
      esac
    done
  fi
fi

# Check the staged pair, even when another build is on the caller's library path.
VERSION="$(LD_LIBRARY_PATH="$STAGE/bundle/lib:${LD_LIBRARY_PATH:-}" "$STAGE/bundle/bin/onecat" --version)"
VERSION="${VERSION#onecat }"
if [[ "$BUNDLE_CUDA" -eq 1 ]]; then
  PKG_NAME="1catrt-${VERSION}-linux-x86_64-sm70"
else
  PKG_NAME="1catrt-${VERSION}-linux-x86_64-sm70-thin"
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
RUNTIME_DIR="$PREFIX/lib/1catrt"
mkdir -p "$PREFIX/bin" "$RUNTIME_DIR/bin" "$RUNTIME_DIR/lib" "$PREFIX/share/licenses/1catrt"
install -m 0644 "$SCRIPT_DIR/LICENSE" "$SCRIPT_DIR/NOTICE" "$PREFIX/share/licenses/1catrt/"
if [[ -f "$SCRIPT_DIR/CUDA_EULA_NOTICE.txt" ]]; then
  install -m 0644 "$SCRIPT_DIR/CUDA_EULA_NOTICE.txt" "$PREFIX/share/licenses/1catrt/"
fi
install -m 0755 "$SCRIPT_DIR/bin/onecat" "$RUNTIME_DIR/bin/onecat"
rm -f "$RUNTIME_DIR"/lib/*.so*
for f in "$SCRIPT_DIR"/lib/*.so*; do
  [[ -e "$f" ]] || continue
  install -m 0644 "$f" "$RUNTIME_DIR/lib/$(basename "$f")"
done
chmod 0755 "$RUNTIME_DIR/lib/lib1cat_sm70.so"
ln -sfn "../lib/1catrt/bin/onecat" "$PREFIX/bin/onecat"
echo "Installed 1CatRT to $PREFIX/bin/onecat (runtime: $RUNTIME_DIR)"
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

if [[ "$BUILD_DEB" -eq 1 ]]; then
  if [[ "$BUNDLE_CUDA" -eq 1 ]]; then
    DEB_PKG="1catrt"
    DEB_CONFLICTS="1catrt-thin"
    DEB_DESC="1CatRT SM70 (Tesla V100) LLM inference engine (bundled CUDA 12 runtime)"
  else
    DEB_PKG="1catrt-thin"
    DEB_CONFLICTS="1catrt"
    DEB_DESC="1CatRT SM70 (Tesla V100) LLM inference engine (Apache-2.0 thin; host CUDA 12)"
  fi
  DEB_ROOT="$STAGE/deb-${DEB_PKG}"
  mkdir -p "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/lib/1catrt/bin" \
    "$DEB_ROOT/usr/lib/1catrt/lib" \
    "$DEB_ROOT/usr/share/doc/1catrt"

  install -m 0755 "$STAGE/$PKG_NAME/bin/onecat" "$DEB_ROOT/usr/lib/1catrt/bin/onecat"
  for f in "$STAGE/$PKG_NAME"/lib/*.so*; do
    [[ -e "$f" ]] || continue
    install -m 0644 "$f" "$DEB_ROOT/usr/lib/1catrt/lib/$(basename "$f")"
  done
  chmod 0755 "$DEB_ROOT/usr/lib/1catrt/lib/lib1cat_sm70.so"
  ln -sfn "../lib/1catrt/bin/onecat" "$DEB_ROOT/usr/bin/onecat"
  install -m 0644 "$STAGE/$PKG_NAME/LICENSE" "$STAGE/$PKG_NAME/NOTICE" "$DEB_ROOT/usr/share/doc/1catrt/"
  if [[ -f "$STAGE/$PKG_NAME/CUDA_EULA_NOTICE.txt" ]]; then
    install -m 0644 "$STAGE/$PKG_NAME/CUDA_EULA_NOTICE.txt" "$DEB_ROOT/usr/share/doc/1catrt/"
  fi

  INSTALLED_KB="$(du -sk "$DEB_ROOT/usr" | awk '{print $1}')"
  cat > "$DEB_ROOT/DEBIAN/control" <<EOF
Package: ${DEB_PKG}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Maintainer: 1CatAI <dev@1catai.com>
Homepage: https://github.com/1CatAI/1CatRT
Conflicts: ${DEB_CONFLICTS}
Replaces: ${DEB_CONFLICTS}
Description: ${DEB_DESC}
 Pure-Rust 2024 + ahead-of-time SM70 CUDA 12.8 LLM inference engine engineered
 for NVIDIA Tesla V100 GPUs. Zero Python, zero PyTorch runtime required.
EOF
  chmod 0644 "$DEB_ROOT/DEBIAN/control"

  DEB_FILE="${DEB_PKG}_${VERSION}_amd64.deb"
  DEB_OUT="$OUT_DIR/$DEB_FILE"
  if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
    dpkg-deb --root-owner-group --build "$DEB_ROOT" "$DEB_OUT" >/dev/null
  else
    dpkg-deb --build "$DEB_ROOT" "$DEB_OUT" >/dev/null
  fi
  (cd "$OUT_DIR" && sha256sum "$DEB_FILE" > "${DEB_FILE}.sha256")
  echo "[package] DONE -> $DEB_OUT"
  ls -lh "$DEB_OUT" "${DEB_OUT}.sha256"
fi
