#!/usr/bin/env bash
set -euo pipefail

# Pinned OSQP C solver (Apache-2.0, v0.6.3) built into gnc_cpp/third_party/osqp/install.
# Shared by corridor_qp, scp_gusto, and astrobee_qp.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OSQP_ROOT="$ROOT_DIR/gnc_cpp/third_party/osqp"
OSQP_SRC="$OSQP_ROOT/src"
OSQP_BUILD="$OSQP_ROOT/build"
OSQP_INSTALL="$OSQP_ROOT/install"
OSQP_TAG="v0.6.3"

if [[ -f "$OSQP_INSTALL/include/osqp/osqp.h" ]] && { [[ -f "$OSQP_INSTALL/lib/libosqp.a" ]] || [[ -f "$OSQP_INSTALL/lib64/libosqp.a" ]]; }; then
  echo "[osqp] Already installed at $OSQP_INSTALL"
  exit 0
fi

mkdir -p "$OSQP_ROOT"
if [[ ! -d "$OSQP_SRC/.git" ]]; then
  git clone --recursive --depth 1 --branch "$OSQP_TAG" https://github.com/osqp/osqp.git "$OSQP_SRC"
fi

cmake -S "$OSQP_SRC" -B "$OSQP_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_INSTALL_PREFIX="$OSQP_INSTALL" \
  -DUNITTESTS=OFF \
  -DENABLE_MKL_PARDISO=OFF \
  -DDLONG=OFF \
  -DPRINTING=OFF
cmake --build "$OSQP_BUILD" -j"$(nproc)"
cmake --install "$OSQP_BUILD"
echo "[osqp] Installed $OSQP_TAG to $OSQP_INSTALL"
