# qwen4-mlx-ring

Distributed 4-node MLX pipeline-parallel inference server for **Qwen4-35B-A3B** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) across heterogeneous Apple Silicon Macs (tested on two 16 GB + two 8 GB fanless M1 MacBook Airs, `~50 W` total wall draw).

Serves an OpenAI-compatible `/v1/chat/completions` API with streaming `<think>` and `<tool_call>` parsing, distributed prefix caching, `K=1` speculative MTP drafting, asymmetric `wht665` (`wht6 → wht6 → wht5`) activation wire compression over 4-socket striped TCP, custom Metal Zinc MoE and `TILE_T=4` Split-K sparse gathered KV kernels, a reusable VRAM/wired-memory calculator (`scripts/vram_calc.py`), and a zero-dependency live TUI monitor (`src/watch_cluster.py`). Supports **`8 × 64k` (`518k` active tokens)** and **`4 × 128k` (`512k+` active tokens)** within `48 GB` aggregate unified RAM.

![Throughput progression and network ceiling](assets/01_throughput_and_network_ceiling.png)

## Headline Measured Results (4 M1 MacBook Airs, 2.4 GHz `20 MHz` Wi-Fi)

| Benchmark (`concurrency=8`) | True Common-Window | Whole-Request Wall | Quality / Telemetry vs `K=0 bf16 B=1` Baseline (`PPL = 1.11655`) |
| --- | ---: | ---: | --- |
| **High-concurrency 5-slot + Full-248k ANE decode (`conc=20`, `5×B=4`, `10/12/9/9`)** | **100.07 tok/s** | **78.50 tok/s** | **Full `248,320` vocab (all languages)**, `84.2%` MTP accept, `4.02 / 4.14 GiB` peak RSS on 8 GB nodes; paired `6`-slot A/B: `+8.4%` (`conc=12`), `+7.8%` (`conc=18`), `+5.8%` (`conc=24`) live TPS gain from ANE decode |
| **Short-prompt default (`wht665`, `CONNS=4`, `VO`, `BUF=2048`, `9/14/9/8`)** | **66.16 tok/s** | **56.58 tok/s** | **PASS all 4 strict 1,024-tok limits**: `98.05%` top-1 (`1,004/1,024`), `+0.0093 PPL`, `0.03648` mean / `0.21626` p95 nats; `net = 87.0 ms`, `TTFT p50 = 2,982 ms` |
| **Matched `2,445`-tok sparse-QSA (`TILE_T=4` Split-K Gather-SDPA)** | **54.91 tok/s** | — | `0.98–1.36 ms/layer` kernel latency across `64k–132k` context |
| **Prior `1,024`-tok baseline (`wht5`, `10/14/8/8`, single-socket)** | **52.9 tok/s** | **50.4 tok/s** | `97.46%` greedy top-1 match, `+0.0105 PPL`, `0.0368 nats` |
| **Full `8 × 64k` (`518,248` active tokens, `1,024` decode)** | **42.83 tok/s** | 1.73 tok/s (`75.9 min` prefill) | Flat vs `16.8k` (`42.47 tok/s`); `+137 / +141 MiB` swap on the 8 GB Airs |
| **Full `4 × 127k + 1k` (`conc=4`, `512,060` active tokens)** | — (`26.38` sum dec) | `126.02 tok/s` agg prefill (`67.2 min`) | `4/4` complete, zero OOM/stalls (`peak RSS 3.60 / 3.80 GiB` on 8 GB nodes), `78.98%` MTP accept *(note: `sum_decode_tps`, mid-soak `iogpu.wired_limit_mb` change, no pre-soak swap delta)* |
| **Predicted 5 GHz (`80 MHz`) / 1 Gbit/s Ethernet ceiling** | **~85–95 tok/s** | — | Drops `pure_wire` from `~42–50 ms/round` on 2.4 GHz (`~30 Mbps`) to `~1 ms` |

## Architecture: Topology F (`10 / 12 / 9 / 9`, `9 / 14 / 9 / 8`, or `10 / 14 / 8 / 8`)

Equal layer splits (`10/10/10/10`) run out of memory on 8 GB Macs at `8 × 64k` / `4 × 128k`. Decoupling the language-model head and MTP onto Rank 0 while keeping both 8 GB nodes at **2 QSA layers each** balances stage latency and keeps peak VRAM inside the `6,144 MiB` (`RAM − 2,048 MiB`) wired cap. With the uniform wired cap and linear `step=2048` QSA indexer, the **`10 / 12 / 9 / 9`** split (`R0=30..39`, `R1=0..11`, `R2=12..20` Q4, `R3=21..29` K8/V4) drops Rank 1 to the minimum 12 layers while preserving 2 QSA layers per 8 GB node — balancing all four Airs to **`36.5 / 35.6 / 28.8 / 28.0 ms`** (`conc=8, K=1`) and **`39.2 / 39.4 / 31.3 / 32.1 ms`** (`conc=4`) while still fitting `4 × 128 Ki` (`5.38 / 5.63 GiB` vs `6.00 GiB` wired):

```text
  HTTP Client (/v1/chat/completions)
         │
         ▼
  ┌─────────────────────────────────────────┐
  │ Rank 0 (16 GB): Coordinator + Coda      │
  │ 9L/10L + lm_head + draft MTP            │◄───────────────────────────┐
  └───────────────────┬─────────────────────┘                            │
                      │ token IDs (int32)                                │ wht5 (R3→R0)
                      ▼                                                  │ (wht665: 71.2 KB/loop)
  ┌─────────────────────────────────────────┐    ┌───────────────────────┴──┐
  │ Rank 1 (16 GB): Prelude 0-13 + SSD PLE  │───►│ Rank 2 (8 GB): 2 QSA     │
  │ 14L + 11.9 GiB mmap PLE (kv8)           │wht6│ 8L/9L (kv4)              │
  └─────────────────────────────────────────┘    └────────────┬─────────────┘
                                                              │ wht6 (R2→R3)
                                                              ▼
                                                 ┌──────────────────────────┐
                                                 │ Rank 3 (8 GB): 2 QSA     │
                                                 │ 8L (kv8)                 │
                                                 └──────────────────────────┘
```

Key mechanisms (all GPU and C micro-optimizations verified bit-exact):
- **4-slot micro-batched pipeline (`src/coordinator.py`):** Packs 8 concurrent requests into four `B=2` micro-batches circulating continuously so all four M1 GPUs stay busy in parallel.
- **Asymmetric `wht665` wire codec + ARM64 NEON/GCD sampler (`src/protocol.py`, `src/sampling.py`, `src/fast_wire.c`):** Applies `wht6 → wht6 → wht5` across the three activation hops (`71.2 KB/loop`), passing all 4 strict teacher-forced quality limits (`98.05%` top-1, `ΔPPL = +0.0093`). Native ARM64 NEON SIMD + GCD executes WHT-64 encode/decode in `~24–35 µs` (`p99 -38%` at 1,024-group GCD threshold), runs default chat sampling (`DRY` + rep/pres/freq + `top_k`/`min_p`/`top_p` across 248k BF16 logits) **`116×` faster** (`35.41 → 0.305 ms` end-to-end for `B=2, L=2`, `0.034 ms` in C), detects thinking loops in `2.84 µs`, and pairs with an `O(1)` incremental UTF-8 stream decoder (`src/coordinator.py`).
- **4-socket parallel TCP striping & zero-copy transport (`src/protocol.py`, `src/worker.py`, `src/coordinator.py`):** Strips traffic across `QWEN4_TCP_CONNS=4` sockets (`WMM VO`, `2048 KB` buffers) lane-hashed by `step_id % N` for decode and `req_id % N` for prefill FIFO, paired with zero-copy Unified Memory `h_out` handoff and zero-copy `bytearray` `recv_exact` (`+4.19 tok/s` combined over single-socket `61.97 → 66.16 tok/s`).
- **Custom Metal Zinc MoE, 4-way input fusion & deferred GDN rollback (`src/zinc_kernels.py`, `src/stage_model.py`):** Vectorized `ushort4` (bf16×4) Metal Zinc MoE router (`1.79×` faster: `0.473 → 0.264 ms/layer`, `max_diff = 0.0`), 4-way GDN input fusion (`in_proj_qkv+z+b+a`), 4-way QSA input fusion (`q+k+v+indexer.index_qk_proj`), zero-copy paired-slot GDN `ssm_state`/`conv_state` reuse, and **deferred speculative GDN rollback** using the packed Metal `gated_delta_update` kernel (`1.43×` faster at `B=2, S=2`, `-4.90 ms` across 30L; `1.82×` faster at `B=1, S=5`, `-5.54 ms` across 30L; `0.000000` bit-exact; eliminates `4–8 MiB/layer` of dead intermediate state writes every verify step).
- **C NEON + GCD cold PLE `pread` + Q4→BF16 dequant (`src/fast_wire.c`, `src/ple_store.py`):** Parallel GCD `pread` + non-FMA ARM64 NEON Q4→BF16 dequantization (`0`-ULP bit-exact vs NumPy) eliminates Python `ThreadPoolExecutor` / NumPy overhead on cold SSD PLE misses.
- **Native C CPU prompt-lookup hybrid drafter (`src/fast_wire.c`, `src/coordinator.py`):** `prompt_lookup_draft` scans the recent 65,536 tokens + first 8,192 header tokens in `72.9 µs` (`@ 80k`), skipping the GPU MTP draft head on verbatim code/RAG/editing turns while keeping MTP KV state aligned via `mtp_prime_cache` — **`1.86×` (`+86.5%`) faster single-user decode** on live code editing (`10.13 → 18.89 tok/s`, `avg_mtp_draft_ms: 34.66 → 4.14 ms`, `4.76 tok/round`, 100% bit-exact greedy parity).
- **Async CPU-compressed NVMe warm prefix-cache tier (`src/prefix_disk.py`, `src/fast_wire.c`, `src/worker.py`, `src/coordinator.py`):** Spills evicted RAM prefix snapshots (QSA quantized/BF16 KV + indexer + GDN/PLE `ArraysCache` + Rank-0 MTP) to local SSD on background CPU threads via Apple `-lcompression` SIMD LZ4 (`331 / 2,044 MB/s`) with CRC-32 + ring-wide `FLAG_RESTORE_OK` fail-closed multi-hit reuse — cutting multi-turn 2,906-token wall latency from **`22.9 s → 4.5–5.4 s` (`4.2–5.1×` faster)** across repeated hits (`31.5 ms` SSD reload, zero RAM held while evicted).
- **Direct Apple Neural Engine (ANE) prefill + 4-bit `LUT4+scale` decode offload (`src/ane_bridge.m`, `src/ane_offload.py`, `src/stage_model.py`, `src/coordinator.py`):**
  - **Prefill (all 4 nodes, `40/40` layers, `QWEN4_ANE=auto`, `min_tokens=256`):** Compiles SRAM-resident (`≤ 32 MiB`) `S=256` FP16 MIL graphs directly via `AppleNeuralEngine.framework` (`_ANEInMemoryModel` + `IOSurface` + ARM64 NEON 8×8 tiled BF16↔FP16 transpose) with zero extra GPU sync barriers: **`ANE(GDN in_proj_qkv 32 MiB) ‖ GPU(in_proj_z+b+a)`**, **`ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+index_qk)`** (wired into both standard QSA and long-context/asymmetric `gathered_qkv`), and **`ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)`** (`cos = 0.999789` single-layer, `0.9950–0.9952` across 12 layers). Keeping `L=128` on Metal GPU (`-22` to `-24 ms`) and `mx.eval(self.parameters())` before `compile_mlp` avoids lazy weight duplication (`+0.00 GB` active memory, `4.53 GiB` active / `4.66 GiB` peak on 8 GB nodes, `1.9–3.1 s` compile). Wins **`30/30`** paired interleaved A/B trials over both GPU and `V1` across macOS `15.7` / `26.7 (8 GB)` / `27.2`: R0 **`-57.2 ms` (`+10.9%`) @ `L=256`**, **`-122.1 ms` (`+14.6%`, `614 tok/s`) @ `L=512`**; R1 **`-69.2 ms` (`+11.2%`) @ `L=256`**, **`-144.7 ms` (`+13.6%`, `483 tok/s`) @ `L=512`**; 8 GB R3 **`-75.0 ms` (`+15.8%`) @ `L=256`**, **`-144.4 ms` (`+19.7%`, `697 tok/s`) @ `L=512`**.
  - **Decode (Rank 0 cross-micro-batch overlap, full `248,320` all-language vocab, `QWEN4_ANE_DECODE=auto`):** Uses hardware-native 4-bit `constexpr_lut_to_dense` (`uint4` + 16-centroid 1D k-means LUT + per-channel FP16 `row_scale`, single-dispatch `1×248k` on macOS 27 [`8.05 ms` standalone / `11.90 ms` under GPU load, `0.86 s` compile] or `1×16×16k` with zero-padded `y%02d` MIL output ordering + multi-core GCD parallel FP16 argmax on macOS 15/26 [`12.41 ms` ANE]), paired with an off-GIL async sender thread (`_ane_send_loop`) and a bit-exact last-position MTP batch slice (`-0.72` to `-4.83 ms` on `B=2..4`, `max_err = 0.000000`). Beats MLX 4-bit GPU `draft_lm_head` in live MTP acceptance (`84.6%–85.7%` vs `83.3%–84.3%`, 100% losslessly verified by 6-bit Metal `lm_head`), cuts full Rank-0 round time by **`-5.36 ms` (`+12.9%`, `5/5`) @ `B=2`**, **`-4.76 ms` (`+9.2%`, `5/5`) @ `B=3`**, and **`-4.44 ms` (`+7.5%`, `5/5`) @ `B=4`**, and lifts live 4-Air 2.4 GHz Wi-Fi cluster throughput by **`+5.8%` to `+8.4%`** across saturated 6-slot decode (`conc=12: 66.83 → 72.42`, `conc=18: 83.23 → 89.76`, `conc=24: 86.67 → 91.66 tok/s`, `1,103` live ANE calls), reaching **`100.07 tok/s`** (`78.50 tok/s` wall) at `conc=20` (`5×B=4`, `--pipeline-slots 5 --micro-batch-max 4`). `auto` engages automatically on macOS 27+, low-latency Ethernet (`net < 35 ms`), or saturated Rank-0 pipelines (`≥ 5` batches in flight or `r0_q ≥ 45 ms`), while staying on GPU at under-saturated 4-slot Wi-Fi (`conc=8`) to avoid RTT inflation.
- **Zero-vendor-patch `O(1)` sparse gathered quantized KV (`src/gathered_qkv.py`):** Exact top-`2,048` QSA block indexing with single-PK-load small-`L` scoring (`4.17×` faster at 127k, `0.00` bit-exact), tiled FP32 matmul prefill scoring (`12.6×` faster at 127k, `0.00` bit-exact), `TILE_T=4` single-pass (`L≥16`) and `fast::exp2` Split-K (`L<16`) Gather-SDPA (`127k` Q8 end-to-end: **`L=128: 118.5 → 36.2 ms` (`3.27×`)**, **`L=2: 2.64 → 1.53 ms` (`1.73×`)**, **`L=1: 1.50 → 0.96 ms` (`1.55×`)**; live `1 × 16k` prefill reaches **`205.2 tok/s`** on 2.4 GHz Wi-Fi).
- **Lossless 3-bit draft `lm_head` (`src/stage_model.py`):** Cuts Rank 0 MTP draft latency (`+4.6 tok/s`) while verifying every drafted token against the exact 6-bit `lm_head`.
- **Modular, hardened runtime (`-51.6%` LOC):** Cleanly split into `src/{coordinator,http_server,sampling,worker,stage_model,ple_store,gathered_qkv,protocol,zinc_kernels,watch_cluster}.py` + `src/fast_wire.c` (`~5,500` total lines) with inference-mode fused Metal GDN (`self.eval()`), per-layer prefill `mx.eval`, linear `step=2048` QSA indexer growth (eliminating the `131,073 → 262,144` power-of-2 cliff), uniform `RAM − 2,048 MiB` wired caps (`6,144 MiB` on 8 GB, `14,336 MiB` on 16 GB), exact dense→sparse crossing verification, ring-wide `FLAG_RESTORE_OK` prefix restore acknowledgement, session `MSG_RESET(0)` isolation, fail-closed wire bounds, and zero-sync PLE + KV-only MTP prefill priming (`187.1 tok/s` single-stream `8k` prefill over 2.4 GHz Wi-Fi).
- **Reusable VRAM & wired-cap calculator (`scripts/vram_calc.py`):** Stdlib-only CLI calibrated to exact safetensors bytes, GDN states, QSA quantized KV (`step=2048`), and QSA indexer buffers; supports arbitrary splits (`--split`), RAM/KV configs, `--compare`, and `--solve-max` (projects up to `4 × 186k` / `8 × 90k` under the `6.00 GiB` wired cap on `10/14/8/8`; calculator projection, not yet soak-measured past `4 × 127k` / `8 × 64k`).
- **Two built-in transport/sharding profiles (`configs/wifi.json`, `configs/ethernet.json`, `src/cluster_config.py`):** Single source of truth loaded automatically across `coordinator.py`, `worker.py`, `protocol.py`, `ane_offload.py`, `stage_model.py`, `http_server.py`, `shard_qwen4.py`, `scripts/vram_calc.py`, `watch_cluster.py`, and `scripts/cluster_ctl.sh` via `--profile wifi|ethernet` (or `QWEN4_PROFILE` / `PROFILE` in `cluster.env`). Compare both profiles anytime with `./scripts/cluster_ctl.sh config compare`.
- **Ethernet simplification playbook:** See [docs/ETHERNET_PLAYBOOK.md](docs/ETHERNET_PLAYBOOK.md) for everything that changes in `configs/ethernet.json` (`9/13/9/9` Pareto A split, raw `bf16` zero-loss wire, 1 TCP socket, 4 pipeline slots, `prefill_chunk=512`, `mtp_prime_tail_tokens=4096`, `~128.3+ tok/s` decode, `~446 tok/s` prefill) on wired 1 GbE / 2.5 GbE.
- **Live TUI monitor (`src/watch_cluster.py`):** Zero-dependency ANSI grid connected to `/tap` and `/health` with rolling 3-second per-stream TPS and prefill progress bars.

![Layer placement and 8 GB survival](assets/02_layer_placement_and_resharding.png)

## Quick Start

Full step-by-step instructions (including SSH setup, native `libfast_wire.dylib` compilation, macOS AWDL tuning, sharding, and Ethernet notes) are in [docs/INSTALL.md](docs/INSTALL.md).

```bash
# 1. Clone and configure your 4 Macs
git clone https://github.com/s-smits/qwen4-mlx-ring.git && cd qwen4-mlx-ring
cp cluster.env.example cluster.env
# Edit cluster.env with your 4 SSH aliases and LAN IPs

# 2. Sync code, install Python venv + pinned mlx-vlm/oMLX kernels, and build libfast_wire.dylib on all 4 nodes
./scripts/cluster_ctl.sh install-all

# 3. On Rank 1 (the 16 GB node with >= 50 GB free disk), download & shard for your profile (wifi=10/12/9/9, ethernet=9/13/9/9)
./.venv/bin/huggingface-cli download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ./hf-raw
./.venv/bin/python src/shard_qwen4.py --src ./hf-raw --out ./shards --profile wifi --ple-interleaved
./scripts/distribute_shards.sh ./shards

# 4. (Recommended on Wi-Fi only; skipped automatically by --profile ethernet) Disable passive macOS AWDL channel-hopping
./scripts/cluster_ctl.sh disable-awdl

# 5. Start the 4-node ring with your chosen profile and verify health
./scripts/cluster_ctl.sh start --profile wifi       # or: --profile ethernet
./scripts/cluster_ctl.sh health

# 6. Optional: attach the live multi-stream TUI monitor
QWEN4_URL="http://<RANK0_IP>:8127" python3 src/watch_cluster.py --inline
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

Full benchmark tables, strict 4-metric quality/PPL Pareto analysis, `8 × 64k` telemetry, honest negative results, and reproduction commands are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## License & Upstream Credits

- Code in this repository is MIT-licensed ([LICENSE](LICENSE)).
- Runtime model kernels are fetched verbatim during `scripts/install_node.sh` from [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (`v0.8.1`) and [jundot/omlx](https://github.com/jundot/omlx) (`qwen4_exp` compatibility layer).
- MoE Metal kernel architecture adapted from [zolotukhin/zinc](https://github.com/zolotukhin/zinc) to MLX's native affine 4-bit `group_size=64` layout.
- Weights: [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp).
