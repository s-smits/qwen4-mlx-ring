#!/usr/bin/env bash
# Distribute sharded stage weights from the sharding host (Rank 1) to Ranks 0, 2, and 3.
# Run this on Rank 1 after running `src/shard_qwen4.py --src ./hf-raw --out ./shards --ple-interleaved`.
# Rank 1 keeps `./shards/weights` locally (avoiding transferring the 11.9 GiB PLE table over Wi-Fi).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${CLUSTER_ENV:-$REPO_ROOT/cluster.env}"
SHARD_BASE="${1:-$REPO_ROOT/shards}"

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Copy cluster.env.example to cluster.env first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"
REMOTE_DIR="${REMOTE_DIR:-\$HOME/qwen4-mlx-ring}"

if [ ! -d "$SHARD_BASE/weights" ] || [ ! -d "$SHARD_BASE/stage-0" ]; then
  echo "Expected sharded directories under $SHARD_BASE (weights/, stage-0/, stage-2/, stage-3/)." >&2
  exit 1
fi

echo "=== Linking Rank 1 weights locally ($REPO_ROOT/weights) ==="
if [ "$SHARD_BASE/weights" != "$REPO_ROOT/weights" ]; then
  rm -rf "$REPO_ROOT/weights"
  mv "$SHARD_BASE/weights" "$REPO_ROOT/weights"
fi

send_stage() {
  local stage_dir="$1"
  local host="$2"
  local label="$3"
  echo "=== Sending $label ($stage_dir) -> $host:$REMOTE_DIR/weights ==="
  ssh -o BatchMode=yes "$host" "mkdir -p $REMOTE_DIR/weights"
  rsync -avP --delete "$stage_dir/" "$host:$REMOTE_DIR/weights/"
}

send_stage "$SHARD_BASE/stage-0" "$R0_SSH" "Rank 0 (10L coda + lm_head + MTP)"
send_stage "$SHARD_BASE/stage-2" "$R2_SSH" "Rank 2 (8L / 2 QSA)"
send_stage "$SHARD_BASE/stage-3" "$R3_SSH" "Rank 3 (8L / 2 QSA)"

echo "All 4 stage weight directories distributed."
