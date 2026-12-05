# qwen4-mlx-ring

Distributed 4-node MLX pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1` speculative MTP drafting, `WHT64-int5` activation wire compression, and `O(1)` sparse gathered quantized KV caches supporting **`8 x 64k` (`518k` active tokens)** and **`2 x 128k` (`262k` active tokens)** within `48 GB` aggregate unified RAM.

![Throughput progression and network ceiling](assets/01_throughput_and_network_ceiling.png)

## Headline Measured Results (4 M1 MacBook Airs, 2.4 GHz Wi-Fi)

| Benchmark (`concurrency=8`, Topology F `10/14/8/8`) | True Common-Window | Whole-Request Wall | Quality / Memory vs `K=0 bf16 B=1` Baseline (`PPL = 1.1165`) |
| --- | ---: | ---: | --- |
| **Default (`WHT64-int5`, `R0/R1/R3 kv8`, `R2 kv4`, `1,024` tok)** | **52.9 tok/s** | **50.4 tok/s** | `97.5%` greedy top-1 match, `+0.0105 PPL`, `0.0368 nats` |
| **`WHT64-int5` + `R0/R1 bf16` KV (`1,024` tok)** | **53.5 tok/s** | 49.7 tok/s | `97.9%` greedy top-1 match, `+0.0061 PPL`, `0.0308 nats` |
| **Short-prompt peak (`256` tok, default)** | **57.1 tok/s** | 46.1 tok/s | `6.73x` scaling from `c=1` (`8.5`) to `c=8` (`57.1 tok/s`) |
| **Full `8 x 64k` (`518,248` active tokens, `1,024` decode)** | **42.8 tok/s** | 1.73 tok/s (`75.9 min` prefill) | Flat vs `16.8k` (`42.5 tok/s`); `+137 / +141 MiB` swap on the 8 GB Airs |
| **Predicted 1 Gbit/s Ethernet ceiling** | **~71 tok/s** | — | `47 ms` hidden pipeline slack lets you run uncompressed `bf16` wire for free |

## Architecture: Topology F (`10 / 14 / 8 / 8`)

Equal layer splits (`10/10/10/10`) run out of memory on 8 GB Macs at `8 x 64k`. Decoupling the language-model head and MTP onto Rank 0 while keeping both 8 GB nodes at 8 layers (2 QSA layers each) balances stage latency and passes all four 8 GB survival gates (`< 6.20 GiB` peak MLX memory, `< 100 MiB` swap):

```text
  HTTP Client (/v1/chat/completions)
         │
         ▼
  ┌─────────────────────────────────────────┐
  │ Rank 0 (16 GB): Coordinator + Coda 30-39│
  │ 10L + lm_head + 3-bit draft MTP         │◄───────────────────────────┐
  └───────────────────┬─────────────────────┘                            │
                      │ token IDs (int32)                                │ WHT64-int5
                      ▼                                                  │ (21.5 KiB/hop)
  ┌─────────────────────────────────────────┐    ┌───────────────────────┴──┐
  │ Rank 1 (16 GB): Prelude 0-13 + SSD PLE  │───►│ Rank 2 (8 GB): L14-21    │
  │ 14L + 11.9 GiB mmap PLE (kv8)           │    │ 8L / 2 QSA (kv4)         │
  └─────────────────────────────────────────┘    └────────────┬─────────────┘
                                                              │ WHT64-int5
                                                              ▼
                                                 ┌──────────────────────────┐
                                                 │ Rank 3 (8 GB): L22-29    │
                                                 │ 8L / 2 QSA (kv8)         │
                                                 └──────────────────────────┘
```

Key mechanisms:
- **4-slot micro-batched pipeline (`src/coordinator.py`):** Packs 8 concurrent requests into four `B=2` micro-batches circulating continuously so all four M1 GPUs stay busy in parallel.
- **`WHT64-int5` activation wire codec (`src/protocol.py`):** Applies a 64-point Walsh-Hadamard rotation before 5-bit group-64 quantization, smoothing outliers and cutting hop payloads by 36% (`33.8 -> 21.5 KiB`) for `+0.0004 nats` over `int8`.
- **Zero-vendor-patch `O(1)` sparse gathered quantized KV (`src/gathered_qkv.py`):** Runs exact top-`2,048` QSA block indexing on `QSAQuantizedKVCache` (`kv8` / `kv4`), gathering and dequantizing only the selected ~2,048 rows instead of scanning all 64k–128k tokens.
- **Lossless 3-bit draft `lm_head` (`src/stage_model.py`):** Cuts Rank 0 MTP draft latency (`+4.6 tok/s`) while verifying every drafted token against the exact 6-bit `lm_head`.

![Layer placement and 8 GB survival](assets/02_layer_placement_and_resharding.png)

## Quick Start

Full step-by-step instructions (including SSH setup, macOS AWDL tuning, sharding, and Ethernet notes) are in [docs/INSTALL.md](docs/INSTALL.md).

```bash
# 1. Clone and configure your 4 Macs
git clone https://github.com/s-smits/qwen4-mlx-ring.git && cd qwen4-mlx-ring
cp cluster.env.example cluster.env
# Edit cluster.env with your 4 SSH aliases and LAN IPs

# 2. Sync code and install Python venv + pinned mlx-vlm/oMLX kernels on all 4 nodes
./scripts/cluster_ctl.sh install-all

# 3. On Rank 1 (the 16 GB node with >= 50 GB free disk), download & shard the checkpoint
./.venv/bin/huggingface-cli download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./.venv/bin/python src/shard_qwen4.py --src ./hf-raw --out ./shards --topology F --ple-interleaved
./scripts/distribute_shards.sh ./shards

# 4. (Recommended on Wi-Fi) Disable passive macOS AWDL channel-hopping
./scripts/cluster_ctl.sh disable-awdl

# 5. Start the 4-node ring and verify health
./scripts/cluster_ctl.sh start
./scripts/cluster_ctl.sh health
```

Query the OpenAI-compatible endpoint on Rank 0:

```bash
curl http://<RANK0_IP>:8127/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "messages": [{"role": "user", "content": "Explain pipeline parallelism in 3 sentences."}],
    "max_tokens": 256
  }'
```

## Controlled Ablation Summary

![What worked vs what regressed](assets/04_what_worked_vs_what_failed.png)

Full benchmark tables, quality/PPL Pareto analysis, `8 x 64k` telemetry, and reproduction commands are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## License & Upstream Credits

- Code in this repository is MIT-licensed ([LICENSE](LICENSE)).
- Runtime model kernels are fetched verbatim during `scripts/install_node.sh` from [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (`v0.8.1`) and [jundot/omlx](https://github.com/jundot/omlx) (`qwen4_exp` compatibility layer).
- Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
