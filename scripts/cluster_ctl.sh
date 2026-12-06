#!/usr/bin/env bash
# Config-driven controller for the 4-node Qwen4-35B-A3B MLX pipeline ring.
# Reads node SSH aliases, LAN IPs, and runtime defaults from ./cluster.env.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${CLUSTER_ENV:-$REPO_ROOT/cluster.env}"
PID_DIR="$REPO_ROOT/pids"
mkdir -p "$PID_DIR"

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Copy cluster.env.example to cluster.env and fill in your 4 nodes." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

HTTP_PORT="${HTTP_PORT:-8127}"
TOPOLOGY="${TOPOLOGY:-F}"
WIRE_MODE="${WIRE_MODE:-wht665}"
KV_BITS="${KV_BITS:-8}"
R2_KV_BITS="${R2_KV_BITS:-4}"
R3_KV_BITS="${R3_KV_BITS:-8}"
DRAFT_LM_HEAD_BITS="${DRAFT_LM_HEAD_BITS:-4}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
MAX_RING_INFLIGHT="${MAX_RING_INFLIGHT:-16}"
MAX_ACTIVE_TOKENS="${MAX_ACTIVE_TOKENS:-540672}"
PLE_INTERLEAVED="${PLE_INTERLEAVED:-1}"
PLE_CACHE_ROWS="${PLE_CACHE_ROWS:-524288}"
QWEN4_TCP_CONNS="${QWEN4_TCP_CONNS:-4}"
QWEN4_TCP_QOS="${QWEN4_TCP_QOS:-vo}"
QWEN4_TCP_BUF_KB="${QWEN4_TCP_BUF_KB:-2048}"
QWEN4_ZINC_MOE="${QWEN4_ZINC_MOE:-1}"
QWEN4_ASYNC_EVAL_STRIDE="${QWEN4_ASYNC_EVAL_STRIDE:-2}"
REMOTE_DIR="${REMOTE_DIR:-\$HOME/qwen4-mlx-ring}"
REMOTE_PYTHON="${REMOTE_PYTHON:-\$HOME/qwen4-mlx-ring/.venv/bin/python}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8)

ssh_node() {
  local host="$1"; shift
  ssh "${SSH_OPTS[@]}" "$host" "$@"
}

stop_host() {
  local host="$1"
  ssh_node "$host" "
    mkdir -p $REMOTE_DIR/pids
    for r in rank0 rank1 rank2 rank3; do
      pf=\"$REMOTE_DIR/pids/\$r.pid\"
      if [ -f \"\$pf\" ]; then
        pid=\$(cat \"\$pf\")
        if [ -n \"\$pid\" ] && kill -0 \"\$pid\" 2>/dev/null; then
          kids=\$(pgrep -P \"\$pid\" 2>/dev/null || true)
          kill \$kids \"\$pid\" 2>/dev/null || true
          sleep 0.4
          kill -9 \$kids \"\$pid\" 2>/dev/null || true
        fi
        rm -f \"\$pf\"
        echo \"[$host] stopped \$r pid \$pid\"
      fi
    done
  "
}

cmd="${1:-status}"
shift || true

case "$cmd" in
  sync)
    for host in "$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH"; do
      echo "Syncing code to $host..."
      ssh_node "$host" "mkdir -p $REMOTE_DIR/src $REMOTE_DIR/scripts $REMOTE_DIR/benchmarks/refs $REMOTE_DIR/pids $REMOTE_DIR/logs"
      rsync -az --delete \
        --exclude '.git' --exclude '.venv' --exclude 'vendor' --exclude 'weights' \
        --exclude 'shards' --exclude 'hf-raw' --exclude 'pids' --exclude 'logs' \
        --exclude 'cluster.env' --exclude '__pycache__' --exclude '*.dylib' \
        "$REPO_ROOT/" "$host:$REMOTE_DIR/"
    done
    echo "Sync complete."
    ;;

  install-all)
    "$0" sync
    for host in "$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH"; do
      echo "=== Installing dependencies on $host ==="
      ssh_node "$host" "bash $REMOTE_DIR/scripts/install_node.sh"
    done
    ;;

  start)
    EXTRA_COORD=" --fast-verify --compile-mlp --micro-batch-max 4 --pipeline-slots 4 --adaptive-k0-at 5 --batch-draft-k 1 --wire-mode $WIRE_MODE"
    EXTRA_WORKER=" --compile-mlp --async-unpack"
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --wire-mode) WIRE_MODE="$2"; EXTRA_COORD="$EXTRA_COORD --wire-mode $2"; shift 2 ;;
        --kv-bits) KV_BITS="$2"; shift 2 ;;
        --r2-kv-bits) R2_KV_BITS="$2"; shift 2 ;;
        --r3-kv-bits) R3_KV_BITS="$2"; shift 2 ;;
        --draft-lm-head-bits) DRAFT_LM_HEAD_BITS="$2"; shift 2 ;;
        --http-port) HTTP_PORT="$2"; shift 2 ;;
        --no-mtp) EXTRA_COORD="$EXTRA_COORD --no-mtp"; shift ;;
        *) echo "Unknown start flag: $1" >&2; exit 2 ;;
      esac
    done

    PLE_FLAGS=""
    if [ "$PLE_INTERLEAVED" -eq 1 ]; then
      PLE_FLAGS="--ple-interleaved --ple-cache-rows $PLE_CACHE_ROWS"
    fi

    echo "Starting 4-node Qwen4-35B-A3B MLX ring [Topology $TOPOLOGY, wire=$WIRE_MODE, conns=$QWEN4_TCP_CONNS, qos=$QWEN4_TCP_QOS, buf=${QWEN4_TCP_BUF_KB}KB, kv=$KV_BITS/$KV_BITS/$R2_KV_BITS/$R3_KV_BITS]..."
    echo "  R0=$R0_SSH ($R0_IP) -> R1=$R1_SSH ($R1_IP) -> R2=$R2_SSH ($R2_IP) -> R3=$R3_SSH ($R3_IP) -> R0"

    HOSTS=("$R0_SSH" "$R3_SSH" "$R2_SSH" "$R1_SSH")
    RANKS=(rank0 rank3 rank2 rank1)
    CMDS=(
      "src/coordinator.py --rank1-host listen --rank1-port 19201 --r3-port 19204 --http-port $HTTP_PORT --max-concurrency $MAX_CONCURRENCY --max-ring-inflight $MAX_RING_INFLIGHT --max-active-tokens $MAX_ACTIVE_TOKENS --draft-lm-head-bits $DRAFT_LM_HEAD_BITS --kv-bits $KV_BITS $PLE_FLAGS$EXTRA_COORD"
      "src/worker.py --rank 3 --port 19203 --next-host $R0_IP --next-port 19204 --kv-bits $R3_KV_BITS$EXTRA_WORKER"
      "src/worker.py --rank 2 --port 19202 --next-host $R3_IP --next-port 19203 --kv-bits $R2_KV_BITS$EXTRA_WORKER"
      "src/worker.py --rank 1 --upstream-host $R0_IP --port 19201 --next-host $R2_IP --next-port 19202 --kv-bits $KV_BITS $PLE_FLAGS$EXTRA_WORKER"
    )

    for i in "${!HOSTS[@]}"; do
      host="${HOSTS[$i]}"
      rank="${RANKS[$i]}"
      cmd_args="${CMDS[$i]}"
      WIRED_CMD="RAM_MB=\$(( \$(sysctl -n hw.memsize) / 1048576 )); W_MB=\$(( RAM_MB - ${QWEN4_OS_RESERVE_MB:-2048} )); [ \"\$W_MB\" -lt 2048 ] && W_MB=2048; if sudo -n sysctl -w iogpu.wired_limit_mb=\$W_MB >/dev/null 2>&1; then ACTUAL_W=\$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?); echo \"[$rank] iogpu.wired_limit_mb=\$ACTUAL_W (requested=\$W_MB, RAM=\$RAM_MB MiB)\"; else echo \"[$rank] WARNING: failed to set iogpu.wired_limit_mb=\$W_MB\"; fi;"
      nohup ssh -n "${SSH_OPTS[@]}" -o ServerAliveInterval=30 -o ServerAliveCountMax=6 "$host" \
        "{ mkdir -p $REMOTE_DIR/pids $REMOTE_DIR/logs; echo \$\$ > $REMOTE_DIR/pids/$rank.pid; sudo -n renice -n -10 \$\$ >/dev/null 2>&1 || true; sudo -n sysctl -w net.inet.tcp.local_slowstart_flightsize=32 >/dev/null 2>&1 || true; $WIRED_CMD exec caffeinate -i -s env QWEN4_OS_RESERVE_MB=${QWEN4_OS_RESERVE_MB:-2048} QWEN4_ANE=${QWEN4_ANE:-auto} QWEN4_ANE_DECODE=${QWEN4_ANE_DECODE:-auto} QWEN4_ZINC_MOE=$QWEN4_ZINC_MOE QWEN4_TCP_CONNS=$QWEN4_TCP_CONNS QWEN4_TCP_QOS=$QWEN4_TCP_QOS QWEN4_TCP_BUF_KB=$QWEN4_TCP_BUF_KB QWEN4_ASYNC_EVAL_STRIDE=$QWEN4_ASYNC_EVAL_STRIDE PYTHONPATH=$REMOTE_DIR/vendor:$REMOTE_DIR/src $REMOTE_PYTHON -u $REMOTE_DIR/$cmd_args; } > $REMOTE_DIR/logs/$rank.log 2>&1" \
        >/dev/null 2>&1 < /dev/null &
      echo $! > "$PID_DIR/ssh_$rank.pid"
      printf "[%-10s %s] ssh_pid=%s\n" "$host" "$rank" "$!"
    done
    echo "All 4 nodes launched. Health endpoint: http://$R0_IP:$HTTP_PORT/health"
    ;;

  stop)
    for f in ssh_rank0.pid ssh_rank1.pid ssh_rank2.pid ssh_rank3.pid; do
      if [ -f "$PID_DIR/$f" ]; then
        p=$(cat "$PID_DIR/$f")
        [ -n "$p" ] && kill "$p" 2>/dev/null || true
        rm -f "$PID_DIR/$f"
      fi
    done
    for host in "$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH"; do
      stop_host "$host"
    done
    ;;

  restart)
    "$0" stop
    "$0" start "$@"
    ;;

  status)
    PAIRS=("$R0_SSH rank0" "$R1_SSH rank1" "$R2_SSH rank2" "$R3_SSH rank3")
    for pair in "${PAIRS[@]}"; do
      h=$(echo "$pair" | awk '{print $1}')
      r=$(echo "$pair" | awk '{print $2}')
      echo "=== $h ($r) ==="
      ssh_node "$h" "
        if [ -f $REMOTE_DIR/pids/$r.pid ]; then
          p=\$(cat $REMOTE_DIR/pids/$r.pid)
          ps -o pid,pcpu,pmem,rss,etime,comm -p \"\$p\" 2>/dev/null || echo \"dead pid \$p\"
        else
          echo \"no pidfile\"
        fi
        tail -n 6 $REMOTE_DIR/logs/$r.log 2>/dev/null || true
      "
    done
    echo "=== /health ($R0_IP:$HTTP_PORT) ==="
    curl -sS --max-time 6 "http://$R0_IP:$HTTP_PORT/health" || echo "not ready yet"
    echo ""
    ;;

  health)
    curl -sS --max-time 8 "http://$R0_IP:$HTTP_PORT/health"
    echo ""
    ;;

  disable-awdl)
    echo "Disabling passive AirDrop, Handoff, AirPlay Receiver, and Universal Control across all 4 nodes..."
    for host in "$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH"; do
      echo "--- $host ---"
      ssh_node "$host" '
        defaults write com.apple.sharingd DiscoverableMode -string "Off"
        defaults write com.apple.NetworkBrowser DisableAirDrop -bool true
        defaults -currentHost write com.apple.coreservices.useractivityd ActivityAdvertisingAllowed -bool false
        defaults -currentHost write com.apple.coreservices.useractivityd ActivityReceivingAllowed -bool false
        defaults write com.apple.controlcenter AirplayRecieverEnabled -bool false
        defaults write com.apple.universalcontrol Disable -bool true
        defaults write com.apple.universalcontrol DisableMagicEdges -bool true
        for proc in sharingd useractivityd rapportd AirPlayUIAgent; do
          pid=$(pgrep -x "$proc" | head -n 1 || true)
          [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
        done
        sudo -n wdutil info 2>/dev/null | grep -E "AWDL Enabled|Channel Sequence|Tx Rate" || true
      '
    done
    echo "Done. Verify AWDL Enabled: No on all nodes (do not use an ifconfig awdl0 down polling loop)."
    ;;

  enable-awdl)
    echo "Re-enabling AirDrop, Handoff, and Universal Control defaults across all 4 nodes..."
    for host in "$R0_SSH" "$R1_SSH" "$R2_SSH" "$R3_SSH"; do
      ssh_node "$host" '
        defaults delete com.apple.sharingd DiscoverableMode 2>/dev/null || true
        defaults delete com.apple.NetworkBrowser DisableAirDrop 2>/dev/null || true
        defaults -currentHost delete com.apple.coreservices.useractivityd ActivityAdvertisingAllowed 2>/dev/null || true
        defaults -currentHost delete com.apple.coreservices.useractivityd ActivityReceivingAllowed 2>/dev/null || true
        defaults delete com.apple.controlcenter AirplayRecieverEnabled 2>/dev/null || true
        defaults delete com.apple.universalcontrol Disable 2>/dev/null || true
        defaults delete com.apple.universalcontrol DisableMagicEdges 2>/dev/null || true
      '
    done
    ;;

  *)
    echo "Usage: $0 {sync|install-all|start [--wire-mode wht665|wht5|int8|bf16] [--kv-bits 8|0]|stop|restart|status|health|disable-awdl|enable-awdl}"
    exit 1
    ;;
esac
