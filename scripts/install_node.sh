#!/usr/bin/env bash
# Set up Python venv + pinned mlx-vlm (v0.8.1) + oMLX qwen4_exp compat overlay on one Apple Silicon Mac.
# Run on each of the 4 nodes (or via `./scripts/cluster_ctl.sh install-all`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="$REPO_ROOT/.venv"
VENDOR_DIR="$REPO_ROOT/vendor"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qwen4-vendor.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

MLX_VLM_REPO="https://github.com/Neywa-Labs/mlx-vlm.git"
MLX_VLM_REF="v0.8.1"
OMLX_REPO="https://github.com/jundot/omlx.git"
OMLX_COMMIT="4586239"

echo "=== 1/5 Creating venv ($VENV_DIR) ==="
if command -v uv >/dev/null 2>&1; then
  echo "  Using uv ($(uv --version))"
  if [ ! -d "$VENV_DIR" ]; then
    uv venv --python "$PYTHON_BIN" "$VENV_DIR"
  fi
  uv pip install --python "$VENV_DIR/bin/python" -r "$REPO_ROOT/requirements.txt"
else
  echo "  uv not found; falling back to $PYTHON_BIN -m venv + pip"
  if [ ! -d "$VENV_DIR" ]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/python" -m pip install --upgrade pip wheel >/dev/null
  "$VENV_DIR/bin/python" -m pip install -r "$REPO_ROOT/requirements.txt"
fi

echo "=== 2/5 Fetching pinned mlx-vlm ($MLX_VLM_REF) ==="
git clone --depth 1 --branch "$MLX_VLM_REF" "$MLX_VLM_REPO" "$TMP_DIR/mlx-vlm"
mkdir -p "$VENDOR_DIR"
rm -rf "$VENDOR_DIR/mlx_vlm"
cp -R "$TMP_DIR/mlx-vlm/mlx_vlm" "$VENDOR_DIR/mlx_vlm"

echo "=== 3/5 Overlaying verbatim oMLX qwen4_exp kernels ($OMLX_COMMIT) ==="
git clone --depth 1 --filter=blob:none --sparse "$OMLX_REPO" "$TMP_DIR/omlx"
git -C "$TMP_DIR/omlx" sparse-checkout set src/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp
if ! git -C "$TMP_DIR/omlx" checkout "$OMLX_COMMIT" 2>/dev/null; then
  git -C "$TMP_DIR/omlx" fetch --depth 1 origin "$OMLX_COMMIT"
  git -C "$TMP_DIR/omlx" checkout "$OMLX_COMMIT"
fi
rm -rf "$VENDOR_DIR/mlx_vlm/models/qwen4_exp"
cp -R "$TMP_DIR/omlx/src/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp" \
      "$VENDOR_DIR/mlx_vlm/models/qwen4_exp"

echo "=== 4/5 Building native ARM64 NEON + GCD fast_wire & ANE offload libraries ==="
/usr/bin/clang -isysroot "$(xcrun --show-sdk-path)" -O3 -arch arm64 -dynamiclib -fblocks \
  -o "$REPO_ROOT/src/libfast_wire.dylib" \
  "$REPO_ROOT/src/fast_wire.c" -lm -lcompression
codesign -s - --force "$REPO_ROOT/src/libfast_wire.dylib"
/usr/bin/clang -isysroot "$(xcrun --show-sdk-path)" -O3 -arch arm64 -fobjc-arc -dynamiclib \
  -framework Foundation -framework IOSurface -ldl \
  -o "$REPO_ROOT/src/libane_bridge.dylib" \
  "$REPO_ROOT/src/ane_bridge.m"
codesign -s - --force "$REPO_ROOT/src/libane_bridge.dylib"

echo "=== 5/5 Verifying MLX Metal + runtime imports ==="
PYTHONPATH="$VENDOR_DIR:$REPO_ROOT/src" "$VENV_DIR/bin/python" -c '
import mlx.core as mx
import protocol, prefix_disk, ane_offload, gathered_qkv, ple_store, sampling, http_server, stage_model, zinc_kernels
from mlx_vlm.models.qwen4_exp import qsa_fast, hc_fused
print("OK: mlx", mx.__version__, "| device:", mx.default_device(), "| fast_wire:", protocol._FAST_WIRE_LIB is not None, "| ane:", ane_offload._load_ane_lib() is not None)
'
echo "Node setup complete."
