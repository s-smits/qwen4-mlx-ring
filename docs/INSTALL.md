# Installation & Cluster Setup Guide

This guide walks through setting up a 4-node Apple Silicon MLX ring for `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` from scratch.

## 1. Hardware & OS Requirements

- **4 Apple Silicon Macs** (tested on M1 MacBook Airs; works on M1/M2/M3/M4):
  - **Rank 0 (`16 GB+` RAM, `>= 10 GB` free disk):** Coordinator HTTP API, coda layers 30–39, `lm_head`, MTP head.
  - **Rank 1 (`16 GB+` RAM, `>= 60 GB` free disk during sharding, `~22 GB` steady-state):** Prelude layers 0–13 + 11.9 GiB SSD-mmap PLE table.
  - **Rank 2 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers 14–21 (2 QSA layers, `kv4`).
  - **Rank 3 (`8 GB+` RAM, `>= 6 GB` free disk):** Middle layers 22–29 (2 QSA layers, `kv8`).
- **macOS 15+** with Python `3.12` or `3.13` and `git` / `rsync`.
- **Network:** Any flat LAN (2.4 GHz Wi-Fi reaches `52.9–57.1 tok/s`; 5 GHz predicts `64–70 tok/s`; 1 Gbit/s Ethernet switch predicts `~71 tok/s` and allows `--wire-mode bf16` for zero wire quantization loss).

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

Sync the repo and install `.venv` + pinned `mlx-vlm` (`v0.8.1`) + verbatim `omlx` `qwen4_exp` kernels on all four nodes:

```bash
./scripts/cluster_ctl.sh install-all
```

What `scripts/install_node.sh` does on each Mac:
1. Creates `.venv` and installs `requirements.txt` (`mlx>=0.32.5`, `fastapi`, `uvicorn`, `transformers`, `safetensors`, etc.).
2. Clones `Neywa-Labs/mlx-vlm` at tag `v0.8.1` into `vendor/mlx_vlm`.
3. Overlays the verbatim `qwen4_exp` kernel directory (`qsa_fast.py`, `hc_fused.py`, `cache.py`, `ple_storage.py`) from `jundot/omlx` commit `4586239`.
4. Runs a live Metal import check (`import mlx.core, protocol, gathered_qkv, stage_model`).

## 4. Download & Shard the Checkpoint

Run sharding on **Rank 1** (the node with the most free SSD space) so the `11.92 GiB` PLE table stays local and never crosses Wi-Fi:

```bash
ssh node1
cd ~/qwen4-mlx-ring

# Download checkpoint (~28 GiB)
./.venv/bin/huggingface-cli download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw

# Stream-shard into Topology F 10/14/8/8 (<2 GiB RAM, drops 0.83 GiB vision tower)
# Materializes the interleaved single-page-fault PLE store alongside ple_ngram.safetensors
./.venv/bin/python src/shard_qwen4.py \
  --src ./hf-raw \
  --out ./shards \
  --topology F \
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

## 6. Start, Verify, and Benchmark

```bash
# Start all 4 nodes with locked defaults (wht5, kv8/kv8/kv4/kv8, 3-bit draft head)
./scripts/cluster_ctl.sh start

# Wait ~15-25s for Metal warmup, then verify health and ring ping latency
./scripts/cluster_ctl.sh status
./scripts/cluster_ctl.sh health
```

Running on 1 Gbit/s Ethernet? Pass `--wire-mode bf16` (or set `WIRE_MODE="bf16"` in `cluster.env`) to eliminate wire quantization completely within the `47 ms` hidden pipeline slack:

```bash
./scripts/cluster_ctl.sh restart --wire-mode bf16
```

Stop the cluster cleanly at any time:

```bash
./scripts/cluster_ctl.sh stop
```
