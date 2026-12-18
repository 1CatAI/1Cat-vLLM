#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-line prebuilt binary installer for 1CatRT (Linux x86_64, NVIDIA Tesla V100 SM70).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash
#   curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | bash -s -- --user
#   curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --thin --version 2.0.0
set -euo pipefail

REPO="${ONECAT_RELEASE_REPO:-1CatAI/1CatRT}"
VERSION="${ONECAT_VERSION:-2.0.0}"
VARIANT="bundle"
PREFIX="/usr/local"

usage() {
  cat <<'EOF'
Usage: install.sh [--version <ver>] [--thin] [--user | --prefix <dir>]

Options:
  --version <ver>  Release version without leading 'v' (default: 2.0.0)
  --thin           Install pure Apache-2.0 thin archive (requires host CUDA 12 runtime)
  --user           Install into ~/.local (no root required)
  --prefix <dir>   Install into a custom prefix directory (default: /usr/local)
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      [[ $# -ge 2 ]] || { echo "ERROR: --version requires an argument" >&2; exit 2; }
      VERSION="${2#v}"
      shift 2
      ;;
    --thin)
      VARIANT="thin"
      shift
      ;;
    --user)
      PREFIX="${HOME}/.local"
      shift
      ;;
    --prefix)
      [[ $# -ge 2 ]] || { echo "ERROR: --prefix requires an argument" >&2; exit 2; }
      PREFIX="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Linux" || "$ARCH" != "x86_64" ]]; then
  echo "ERROR: 1CatRT prebuilt binaries target Linux x86_64 (detected: ${OS} ${ARCH})." >&2
  exit 1
fi

for tool in curl tar sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found on PATH." >&2
    exit 1
  fi
done

if [[ "$VARIANT" == "thin" ]]; then
  PKG_NAME="1catrt-${VERSION}-linux-x86_64-sm70-thin"
else
  PKG_NAME="1catrt-${VERSION}-linux-x86_64-sm70"
fi
ARCHIVE="${PKG_NAME}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/v${VERSION}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[1catrt] Downloading ${ARCHIVE} (v${VERSION})..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ARCHIVE}" -o "$TMP/$ARCHIVE"
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ARCHIVE}.sha256" -o "$TMP/${ARCHIVE}.sha256"

echo "[1catrt] Verifying SHA-256 checksum..."
(cd "$TMP" && sha256sum --check "${ARCHIVE}.sha256")

echo "[1catrt] Extracting and installing to ${PREFIX}..."
tar -C "$TMP" -xzf "$TMP/$ARCHIVE"
bash "$TMP/$PKG_NAME/install.sh" "$PREFIX"

if [[ ":$PATH:" != *":${PREFIX}/bin:"* ]]; then
  echo "NOTE: Add ${PREFIX}/bin to PATH:"
  echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
fi
