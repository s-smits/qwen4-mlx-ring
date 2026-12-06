# Installation & Cluster Setup Guide

This guide walks through setting up a 4-node Apple Silicon MLX ring for `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` from scratch.

## 1. Hardware & OS Requirements

- **4 Apple Silicon Macs** (tested on M1 MacBook Airs; works on M1/M2/M3/M4):
  - **Rank 0 (`16 GB+` RAM, `>= 10 GB` free disk):** Coordinator HTTP API, coda layers (`30–39` in `10/12/9/9` or `10/14/8/8`, `31–39` in `9/14/9/8`), `lm_head`, MTP head.
  - **Rank 1 (`16 GB+` RAM, `>= 60 GB` free disk during sharding, `~22 GB` steady-state):** Prelude layers (`0–11` in `10/12/9/9`, `0–13` in `10/14/8/8`) + `11.9 GiB` SSD-mmap PLE table.
  - **Rank 2 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers (`12–20` in `10/12/9/9`, `14–21` in `10/14/8/8`; 2 QSA layers, `kv4`).
  - **Rank 3 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers (`21–29` in `10/12/9/9` with `kv84` K8/V4, or `22–29` in `10/14/8/8` with `kv8`; 2 QSA layers).
- **macOS 15+** with Xcode Command Line Tools (`clang`, `codesign`), `uv` (recommended; automatic `pip` fallback), Python `3.12` or `3.13`, and `git` / `rsync`.
- **Network:** Any flat LAN. On 2.4 GHz `20 MHz` Wi-Fi (`~30 Mbps` real TCP), `pure_wire` is `~42–50 ms/round` and the ring reaches **`66.16 tok/s`** (`wht665`, `CONNS=4`). Moving to 5 GHz (`80 MHz`) Wi-Fi or an inexpensive 8-port 1 Gbit/s Ethernet switch drops `pure_wire` to `~1 ms` (unlocking `~85–95 tok/s` and allowing `--wire-mode bf16` for zero wire quantization loss).

> If all four nodes have `16 GB` RAM, you can run `--custom-split 10,10,10,10` in `src/shard_qwen4.py` and `--kv-bits 0` (`bf16` KV) on all ranks.

## 2. Passwordless SSH & Power Settings

Enable Remote Login (`System Settings -> General -> Sharing -> Remote Login`) on all 4 Macs, and add passwordless SSH keys and aliases in `~/.ssh/config` on your control machine (and on Rank 1 so `distribute_shards.sh` can push shards directly):

```sshconfig
Host node0
  HostName 192.168.1.10
  User youruser

Host node1
  HostName 192.168.1.11
  User youruser

Host node2
  HostName 192.168.1.12
  User youruser

Host node3
  HostName 192.168.1.13
  User youruser
```

Prevent headless laptops from sleeping on AC power (run on each node):

```bash
sudo pmset -a disablesleep 1
```

## 3. Configure `cluster.env` & Install Dependencies

On your control machine (or Rank 0):

```bash
cp cluster.env.example cluster.env
# Edit cluster.env with your SSH aliases (R0_SSH..R3_SSH) and LAN IPs (R0_IP..R3_IP)
```

Sync the repo, install `.venv` + pinned `mlx-vlm` (`v0.8.1`) + verbatim `omlx` `qwen4_exp` kernels, and compile the native ARM64 NEON + GCD wire codec (`src/libfast_wire.dylib`) on all four nodes:

```bash
./scripts/cluster_ctl.sh install-all
```

What `scripts/install_node.sh` does on each Mac:
1. Creates `.venv` and installs `requirements.txt` (`mlx>=0.32.5`, `fastapi`, `uvicorn`, `transformers`, `safetensors`, etc.).
2. Clones `Neywa-Labs/mlx-vlm` at tag `v0.8.1` into `vendor/mlx_vlm`.
3. Overlays the verbatim `qwen4_exp` kernel directory (`qsa_fast.py`, `hc_fused.py`, `cache.py`, `ple_storage.py`) from `jundot/omlx` commit `4586239`.
4. Compiles and ad-hoc signs the native NEON + GCD wire codec:
   ```bash
   clang -O3 -mcpu=apple-m1 -shared -fPIC -o src/libfast_wire.dylib src/fast_wire.c -lm
   codesign -s - --force src/libfast_wire.dylib
   ```
5. Runs a live Metal import check (`import mlx.core, protocol, gathered_qkv, stage_model, zinc_kernels`) and confirms `libfast_wire.dylib` loaded cleanly.

> `scripts/cluster_ctl.sh sync` excludes `*.dylib` so each node keeps its own locally compiled `src/libfast_wire.dylib`. If you edit `src/fast_wire.c`, rebuild it on each node (or re-run `./scripts/cluster_ctl.sh install-all`).

## 4. Download & Shard the Checkpoint

Run sharding on **Rank 1** (the node with the most free SSD space) so the `11.92 GiB` PLE table stays local and never crosses Wi-Fi:

```bash
ssh node1
cd ~/qwen4-mlx-ring

# Download checkpoint (~28 GiB)
./.venv/bin/huggingface-cli download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw

# Stream-shard into Topology F 9/14/9/8 (<2 GiB RAM, drops 0.83 GiB vision tower)
# Keeps both 8 GB nodes at 2 QSA layers while balancing R0+MTP (44.9 ms) and R1 (42.7 ms).
# (Omit --custom-split for the original 10/14/8/8 split.)
./.venv/bin/python src/shard_qwen4.py \
  --src ./hf-raw \
  --out ./shards \
  --topology F \
  --custom-split 9,14,9,8 \
  --ple-interleaved

# Copy cluster.env to Rank 1 if not present, then push stage-0, stage-2, stage-3
./scripts/distribute_shards.sh ./shards

# Once verified, you can remove ./hf-raw and ./shards to reclaim disk space
```

## 5. Wi-Fi Tuning (Disable Passive macOS AWDL)

On Wi-Fi, macOS AirDrop, Handoff, and Universal Control periodically enable AWDL (`awdl0`), hopping the Broadcom radio off-channel to 5 GHz channel 44. On 2.4 GHz Wi-Fi this caused `20%` packet loss and dropped ring throughput from `53.5 tok/s` to `30.0 tok/s`.

Disable it cleanly via passive preferences (reversible via `enable-awdl`):

```bash
./scripts/cluster_ctl.sh disable-awdl
```

Verify that every node reports `AWDL Enabled: No` and `Channel Sequence: n/a` in `sudo wdutil info`.

> **Do not** run a 1-second `ifconfig awdl0 down` polling loop. Actively bringing `awdl0` down fights macOS `airportd` and regressed throughput by `-7.3 tok/s` (`+38 ms` ring latency).

## 6. Start, Verify, and Monitor

```bash
# Start all 4 nodes with locked defaults
# (wht665, CONNS=4, WMM VO, 2048 KB buffers, Zinc MoE, kv8/kv8/kv4/kv8, 3-bit draft head)
./scripts/cluster_ctl.sh start

# Wait ~15-25s for Metal warmup, then verify health and ring ping latency
./scripts/cluster_ctl.sh status
./scripts/cluster_ctl.sh health
```

Attach the zero-dependency live multi-stream TUI monitor from any terminal (supports rolling 3-second per-stream TPS, aggregate cluster TPS, RSS per rank, and prefill progress bars):

```bash
# Inline in the current terminal
QWEN4_URL="http://<RANK0_IP>:8127" python3 src/watch_cluster.py --inline

# Or inside a persistent tmux session (`qwen4-live`) with automatic SSH tunneling via node0
python3 src/watch_cluster.py --ssh-host node0
```

Running on 1 Gbit/s Ethernet? Pass `--wire-mode bf16` (or set `WIRE_MODE="bf16"` in `cluster.env`) to eliminate wire quantization completely:

```bash
./scripts/cluster_ctl.sh restart --wire-mode bf16
```

Stop the cluster cleanly at any time:

```bash
./scripts/cluster_ctl.sh stop
```
