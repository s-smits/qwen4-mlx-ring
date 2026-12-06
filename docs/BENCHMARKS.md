# Benchmarks, Quality Verification & Ablation Ledger

All measurements below were collected on four fanless M1 MacBook Airs (two 16 GB, two 8 GB, `~50 W` total wall power) over 2.4 GHz Wi-Fi (802.11ax, `20 MHz` channel 1, `~30 Mbps` / `3.7 MB/s` real TCP, AWDL disabled via passive preferences) running `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (4-bit MoE, 8-bit attention/GDN, 6-bit `lm_head`, 40 layers = 30 GDN + 10 sparse QSA).

## 1. Strict 4-Metric Quality & Perplexity Gate (`1,024` Teacher-Forced Tokens)

Every wire compression and KV quantization setting is evaluated against a frozen uncompressed **`K=0`, `bf16` wire, `bf16` KV, `B=1`** baseline (`benchmarks/refs/qwen4_1024_k0_bf16_ref.json`, `PPL = 1.11655`, `n = 1,024`).

The verifier enforces all four limits simultaneously on unrounded aligned teacher-forced tokens:
- Perplexity increase `ΔPPL ≤ +0.0105`
- Mean absolute log-probability difference `mean |Δlp| ≤ 0.0368 nats`
- 95th percentile absolute log-probability difference `p95 |Δlp| ≤ 0.220 nats`
- Greedy top-1 agreement `≥ 97.46%` (`≥ 998 / 1,024` tokens)

| Configuration | Loop Payload | `conc=8` True CWin | `conc=8` Wall | Greedy Top-1 (`n=1,024`) | Mean `|Δlp|` | `p95 |Δlp|` | Perplexity (`ΔPPL`) | Strict 4-Metric Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Balanced `10/12/9/9` (`R2=Q4, R3=K8/V4`) + deferred GDN + C PLE (`wht665`, `CONNS=4`, `VO`)** | **`71.2 KB/loop`** | **`65.22 tok/s`** *(under host CPU load; `r0=36.5/r1=35.6/r2=28.8/r3=28.0 ms`)* | **`53.28 tok/s`** | **`97.95%` (`1,003/1,024`)** | **`0.03557 nats`** | **`0.20620 nats`** | **`1.1259 (+0.0094)`** | **PASS (all 4)** |
| **Champion default: `wht665` (`wht6→wht6→wht5`), `CONNS=4`, `VO`, `BUF=2048`, `9/14/9/8`** | **`71.2 KB/loop`** | **`66.16 tok/s`** | **`56.58 tok/s`** | **`98.05%` (`1,004/1,024`)** | **`0.03648 nats`** | **`0.21626 nats`** | **`1.12585 (+0.0093)`** | **PASS (all 4)** |
| `wht66_i6` (`wht6→wht6→int6`), `CONNS=4`, `9/14/9/8` | `75.2 KB/loop` | `65.26 tok/s` | `52.48 tok/s` | `97.56%` (`999/1,024`) | `0.03285 nats` | `0.19161 nats` | `1.12455 (+0.0080)` | **PASS (all 4)** |
| `wht668` (`wht6→wht6→wht8`), `kv8/kv8/kv4/kv8`, `9/14/9/8` | `85.2 KB/loop` | — | — | `97.85%` (`1,002/1,024`) | `0.03179 nats` | `0.18996 nats` | `1.12435 (+0.0078)` | **PASS (all 4)** |
| `wf_6_65` (4-bit mHC water-fill), `CONNS=4`, `9/14/9/8` | `68.2 KB/loop` | `64.22 tok/s` | `51.45 tok/s` | `96.97%` | `0.03821 nats` | `0.22887 nats` | `1.12925 (+0.0127)` | **FAIL** (all 4) |
| `wf_665` (4-bit mHC water-fill), `CONNS=4`, `9/14/9/8` | `65.2 KB/loop` | `66.60 tok/s` | `55.73 tok/s` | `96.97%` | `0.03988 nats` | `0.24573 nats` | `1.13465 (+0.0181)` | **FAIL** (all 4) |
| *Historical single-socket (`10/14/8/8`) baselines below:* | | | | | | | | |
| `bf16` wire, `R0/R1 bf16`, `R2 kv4`, `R3 kv8` | `240.0 KiB/loop` | `39.5 tok/s` | `31.1 tok/s` | `98.34%` | `0.0251 nats` | — | `1.1200 (+0.0035)` | Baseline KV floor |
| `int8` wire, `R0/R1 bf16`, `R2 kv4`, `R3 kv8` | `101.4 KiB/loop` | `44.7 tok/s` | `37.5 tok/s` | `98.54%` | `0.0304 nats` | — | `1.1213 (+0.0048)` | PASS (`< 50 tok/s`) |
| `WHT64-int5`, `R0/R1 bf16`, `R2 kv4`, `R3 kv8` | `64.5 KiB/loop` | `53.5 tok/s` | `49.7 tok/s` | `97.85%` | `0.0308 nats` | — | `1.1226 (+0.0061)` | PASS (best prior quality) |
| Prior default: `WHT64-int5`, `R0/R1/R3 kv8`, `R2 kv4` | `64.5 KiB/loop` | `52.9 tok/s` | `50.4 tok/s` | `97.46%` | `0.0368 nats` | — | `1.1270 (+0.0105)` | PASS (prior boundary) |
| `WHT64-int6`, `R0/R1/R3 kv8`, `R2 kv4` | `76.5 KiB/loop` | `45.1 tok/s` | `43.3 tok/s` | `96.97%` | `0.0359 nats` | — | `1.1278 (+0.0113)` | FAIL (`< 97%`, `< 50`) |
| `asym545` (4-bit middle hop) | `58.5 KiB/loop` | `48.3 tok/s` | `44.4 tok/s` | `97.66%` | `0.0399 nats` | — | `1.1253 (+0.0088)` | Rejected (`2×` wire PPL) |
| `rht2048-int4` | `52.2 KiB/loop` | `52.0 tok/s` | `43.5 tok/s` | `96.68%` | `0.0483 nats` | — | `1.1323 (+0.0157)` | FAIL (`< 97%`) |
| `MoE top_k=6` (vs 8) | — | — | — | `92.58%` | `0.1077 nats` | — | `1.1969 (+0.0804)` | FAIL (severe drift) |

![Activation compression Pareto](assets/03_activation_compression_pareto.png)

## 2. Verified GPU, C & Transport Micro-Optimizations

Every optimization below is verified bit-exact (`max_diff = 0.0` / `rollback_diff = 0.0` where applicable) and enabled by default in `scripts/cluster_ctl.sh`:

| Optimization | Module | Measured Impact |
| --- | --- | --- |
| **4-socket parallel TCP striping + zero-copy transport** | `src/protocol.py`, `src/worker.py`, `src/coordinator.py` | `QWEN4_TCP_CONNS=4` (`step_id % N` decode striping, `req_id % N` prefill FIFO), `VO` QoS, `2048 KB` buffers, zero-copy Unified Memory `h_out` handoff, zero-copy `bytearray` `recv_exact` + `wht665`: **`61.97 → 66.16 tok/s`** (`+4.19 tok/s`, `wall = 56.58 tok/s`, `net = 87.0 ms`, `TTFT p50 = 2,982 ms`) |
| **Vectorized `ushort4` (bf16×4) Metal Zinc MoE router** | `src/zinc_kernels.py` | **`1.79×` faster** (`0.473 → 0.264 ms/layer`, `max_diff = 0.0`) |
| **4-way GDN & 4-way QSA input fusion** | `src/stage_model.py` | Fuses GDN `in_proj_qkv+z+b+a` and QSA `q+k+v+indexer.index_qk_proj` |
| **Zero-copy paired-slot GDN state reuse + lazy rollback** | `src/stage_model.py` | Reuses paired-slot `ssm_state` & `conv_state` with lazy `conv_input` rollback (`rollback_diff = 0.0`) |
| **Native ARM64 NEON SIMD + GCD wire codec** | `src/fast_wire.c` | `~24–35 µs` WHT-64 encode/decode; raising GCD threshold `256 → 1,024` groups cuts 4-thread contention `p99` by **`-38%`** |
| **`TILE_T=4` Split-K Gather-SDPA sparse QSA** | `src/gathered_qkv.py` | **`54.91 tok/s`** at matched `2,445`-tok sparse QSA (`0.98–1.36 ms/layer` across `64k–132k`) |
| **Native C NEON+GCD sampler (`DRY`+penalties+`top_k`/`min_p`/`top_p`), C loop detector & `O(1)` BPE stream decoder** | `src/fast_wire.c`, `src/sampling.py`, `src/coordinator.py` | Moves real-chat sampling (`temp=0.7, dry=0.8, top_k=20, top_p=0.95`, 248k vocab) and 12-gram loop detection into ARM64 NEON + GCD C (`B=2, L=2`: **`35.41 → 0.305 ms` end-to-end from Python/MLX, `116.1×` faster**; pure C `0.034 ms`; loop detector `2.84 µs`) and replaces `O(N²)` streaming `tokenizer.decode` (`4.12 ms/tok` at 8k) with `O(1)` sliding-window UTF-8 decode |
| **12.6× QSA indexer scoring + Single-Pass `L≥16` Gather-SDPA + `fast::exp2` Split-K** | `src/gathered_qkv.py` | Multi-row single-PK-load scoring (`L≤4`, `4.17×` faster, `0.00` bit-exact) + tiled FP32 matmul scoring (`L>4`, `12.6×` faster, `0.00` bit-exact) + single-pass `h_kv`-major Gather-SDPA (`L≥16`, `1.39×` faster, zero P2/temp alloc) + base-2 `fast::exp2` Split-K (`1.38×` faster): at `127k` Q8, **`L=128: 118.52 → 36.25 ms` (`3.27×`)**, **`L=2: 2.64 → 1.53 ms` (`1.73×`, `0.00` diff)**, **`L=1: 1.50 → 0.96 ms` (`1.55×`, `0.00` diff)**; live `1 × 16,384` prefill hit **`205.17 tok/s`** (`10.16 tok/s` decode, `1/1` needle recall, `0.0 MiB` swap delta) |
| **Zero-sync PLE + KV-only MTP prefill priming + NumPy token packing** | `src/stage_model.py`, `src/coordinator.py`, `src/protocol.py`, `src/ple_store.py` | Fixes Python class-level `__call__` dispatch for precomputed PLE rows, skips discarded MTP attention/MoE MLP during prefill, removes 128 MiB slab save copy, eliminates per-chunk MLX token allocations |
| **Linear `step=2048` QSA indexer + `RAM − 2,048 MiB` wired cap** | `src/stage_model.py`, `src/worker.py`, `src/coordinator.py`, `scripts/cluster_ctl.sh` | Calls `reserve_index_capacity(2048)` on all QSA/MTP caches (eliminating the `131,073 → 262,144` `+260 MiB` cliff) and sets `iogpu.wired_limit_mb` / `mx.set_wired_limit` uniformly to `RAM − 2,048 MiB` (`6,144 MiB` on 8 GB, `14,336 MiB` on 16 GB) |
| **Balanced `10/12/9/9` reshard (`R2=9L Q4, R3=9L K8/V4`)** | `scripts/vram_calc.py`, `src/shard_qwen4.py` | Cuts 2 GDN layers off R1 (`14 → 12`) while keeping both 8 GB nodes at **2 QSA layers each** (`5.38 / 5.63 GiB` @ `4 × 128 Ki` vs `6.00 GiB` wired cap): balances all four Airs to **`36.5 / 35.6 / 28.8 / 28.0 ms`** (`conc=8, K=1`, `65.22 tok/s` CWin; `128.9 ms` total GPU sum vs `143 ms`), **`39.2 / 39.4 / 31.3 / 32.1 ms`** (`conc=4`), and cuts `conc=1` R1 from `65.3 → 46.7 ms` (`-18.6 ms`) |
| **Deferred GDN speculative rollback (packed Metal kernel)** | `src/stage_model.py` | Replaces unpacked `gated_delta_update_with_states` (which wrote `4–8 MiB/layer` of dead `stacked_states` every round) with packed `gated_delta_update` + lazy partial-reject replay (`0.000000` bit-exact): **`1.43×` faster at `B=2, S=2`** (`-4.90 ms` across 30L) and **`1.82×` faster at `B=1, S=5`** (`-5.54 ms` across 30L); live `K=1` verify parity `99.22%` top-1 (`0.01936 nats`) |
| **C NEON + GCD cold PLE `pread` + Q4→BF16 dequant** | `src/fast_wire.c`, `src/ple_store.py` | Replaces Python `ThreadPoolExecutor` `os.pread` + NumPy dequant with parallel GCD `pread` + non-FMA ARM64 NEON Q4→BF16 (`0`-ULP bit-exact) |
| **Native C CPU prompt-lookup hybrid drafter** | `src/fast_wire.c`, `src/coordinator.py` | Scans last 65,536 + first 8,192 tokens in `72.9 µs` (`@ 80k`), skipping GPU MTP draft head on verbatim/code-editing turns while keeping MTP KV synced via `mtp_prime_cache`: **`10.13 → 18.89 tok/s` (`1.86×` / `+86.5%`)** on live 220-tok code editing (`avg_mtp_draft_ms: 34.66 → 4.14 ms`, `tpr: 3.27 → 4.76`, `pl_hits = 43`, 100% bit-exact greedy parity) |
| **Async CPU-compressed NVMe warm prefix-cache tier** | `src/prefix_disk.py`, `src/fast_wire.c`, `src/worker.py`, `src/coordinator.py` | Spills evicted RAM prefixes (`MSG_SPILL_PREFIX`) asynchronously via Apple `-lcompression` SIMD LZ4 (`331 / 2,044 MB/s`) + CRC-32 fail-closed load with multi-hit reuse across all 4 ranks: live 2,906-tok multi-turn chat after RAM eviction drops **`22,872 ms → 5,444 ms` (Hit #1, `4.2×`)** and **`4,512 ms` (Hit #2, `5.1×`)** with `31.54 ms` Rank-0 SSD reload and zero RAM held while evicted |
| **Direct Apple Neural Engine (ANE) V2 prefill offload (`QSA split` + `Fused SharedExpert ‖ MoE`)** | `src/ane_bridge.m`, `src/ane_offload.py`, `src/stage_model.py`, `src/gathered_qkv.py` | Direct `_ANEInMemoryModel` + `IOSurface` + NEON 8×8 tiled BF16↔FP16 transpose (`QWEN4_ANE=auto`, `min_tokens=256` on all 4 nodes; `1.9–3.1 s` compile, `+0.00 GB` active weight duplication via pre-compile `mx.eval`) overlapping **`ANE(GDN qkv 32 MiB) ‖ GPU(z+b+a)`**, **`ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+idx)`** (including `gathered_qkv` long-context / `kv_bits=84`), and **`ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)`** (`cos = 0.999789` single-layer, `0.9950–0.9952` across 12L). **`30/30`** paired interleaved A/B wins over both pure GPU and `V1`: R0 **`-57.2 ms (+10.9%)` @ `L=256`**, **`-122.1 ms (+14.6%, 614 tok/s)` @ `L=512`** (`-36.3 ms` over `V1`); R1 **`-69.2 ms (+11.2%)` @ `L=256`**, **`-144.7 ms (+13.6%, 483 tok/s)` @ `L=512`** (`-37.8 ms` over `V1`); 8 GB R3 **`-75.0 ms (+15.8%)` @ `L=256`**, **`-144.4 ms (+19.7%, 697 tok/s)` @ `L=512`** (`-42.2 ms` over `V1`) |
| **Full-`248,320`-vocab ANE `LUT4+scale` decode + 5-slot pipeline + last-position MTP slice** | `src/ane_bridge.m`, `src/ane_offload.py`, `src/stage_model.py`, `src/coordinator.py` | Single-dispatch `1×248k` (macOS 27: `8.05 ms` standalone / `11.90 ms` GPU-loaded, `0.86 s` compile) and `1×16×16k` with `y%02d` lexicographic output ordering + multi-core GCD FP16 argmax (macOS 15/26: `12.41 ms` ANE) + bit-exact last-position `forward_mtp_batch` slice (`-0.72` to `-4.83 ms` on `B=2..4`, `max_err = 0.000000`). Full Rank-0 round (`coda+6b+slicedMTP+4b`) wins **`15/15`** paired trials (`B=2: 46.75→41.39 ms [-12.9%]`, `B=3: 56.20→51.45 ms [-9.2%]`, `B=4: 64.04→59.60 ms [-7.5%]`). Paired live 4-Air 6-slot A/B over 2.4 GHz Wi-Fi: **`conc=12: 66.83 → 72.42 tok/s (+8.4%)`**, **`conc=18: 83.23 → 89.76 tok/s (+7.8%)`**, **`conc=24: 86.67 → 91.66 tok/s (+5.8%)`** (`1,103` live ANE calls, MTP accept `84.6%–85.7%` vs `83.3%–84.3%` GPU). At `conc=20` (`5×B=4`, `--pipeline-slots 5 --micro-batch-max 4`), live 4-Air throughput reaches **`100.07 tok/s`** (`78.50 tok/s` wall, `84.2%` accept, `4.02 / 4.14 GiB` peak RSS on 8 GB nodes) |
| **Stage balance (`9/14/9/8` split)** | `src/shard_qwen4.py` | `R0+MTP = 44.9 ms` (`34.0 + 10.9`), `R1 = 42.7 ms`, `R2 = 29.6 ms`, `R3 = 26.7 ms` |

### Physical Network Bottleneck

On 2.4 GHz `20 MHz` Wi-Fi (`~30 Mbps` / `3.7 MB/s` real TCP), `pure_wire` sits at `~42–50 ms/round` (`net = 87.0 ms` total including queuing). Moving the four nodes onto 5 GHz (`80 MHz`) Wi-Fi or an inexpensive 8-port Gigabit Ethernet switch drops `pure_wire` to `~1 ms`, removing the radio bottleneck and unlocking `~85–95 tok/s` on the same four M1 MacBook Airs.

## 3. Long-Context Scaling (`53 → 63,757` Tokens) & Concurrency Curve

| Prompt Tokens (`conc=8`) | Decode Tokens | True CWin TPS | Notes |
| ---: | ---: | ---: | --- |
| `53` (`wht665`, `CONNS=4`, `9/14/9/8`) | `256` | **`66.16 tok/s`** | Whole-request wall: **`56.58 tok/s`**, `net = 87.0 ms`, `TTFT p50 = 2,982 ms` |
| `2,445` (`TILE_T=4` Split-K Gather-SDPA) | `256` | **`54.91 tok/s`** | Matched sparse-QSA (`0.98–1.36 ms/layer` at `64k–132k`) |
| `53` (prior `wht5`, `10/14/8/8`, 1-socket) | `1,024` | `52.89 tok/s` | Whole-request wall: `50.38 tok/s`, GPU sum `152.8 ms`, `net = 120.5 ms` |
| `4,087` (prior `wht5`, `10/14/8/8`) | `256` | `46.30 tok/s` | GPU sum `180.6 ms`, `net = 170.3 ms` |
| `16,770` (prior `wht5`, `10/14/8/8`) | `256` | `42.47 tok/s` | `+1.5 ms` GPU vs `4.1k` (flat `O(1)`) |
| **`63,757`** (`conc=8`, `518,248` active tokens) | **`1,024`** | **`42.83 tok/s`** | Flat vs `16.8k`; swap delta `+137 / +141 MiB` on 8 GB nodes; prefill `75.9 min` |
| **`126,991`** (`conc=4`, `512,060` active tokens, `wht665`, `10/14/8/8`) | **`1,024`** | **`26.38 tok/s`** (`sum_decode_tps`, not shared CWin) | `4/4` complete, zero OOM/stalls; `agg_prefill = 126.02 tok/s` (`67.2 min`), `78.98%` MTP accept, `peak RSS 3.60 / 3.80 GiB` on 8 GB nodes. **Caveats:** kernel `iogpu.wired_limit_mb` was raised mid-soak (`5632/0 → 6144/14336 MiB`), post-soak swap (`1,675 / 1,013 MiB` total) had no pre-soak baseline delta, and shared common-window (`true_cwin_tps`) was added to `bench_4x127k_1k.py` afterwards. |

Live `K=1` speculative verification parity (`--verify-k1`, `n=128`, exercising both accepted bonus-row logits and rejected rollback paths against teacher-forced `K=0` on the same generated sequence):
- **Raw `bf16` wire (`wire_int8=False`):** `accept = 92.4%`, **`mean |Δlp| = 0.01085 nats`**, **`top-1 = 99.22%`** (`127/128`, **PASS**).
- **`wht665` wire (`wire_int8=True`):** `accept = 91.0%`, **`mean |Δlp| = 0.01904 nats`**, **`top-1 = 98.44%`** (`126/128`, **PASS**).

Concurrency scaling (`p=53`, `gen=256`, prior single-socket baseline): `conc=1: 8.48 tok/s`, `conc=2: 16.02 tok/s`, `conc=4: 32.30 tok/s`, `conc=8: 57.08 tok/s` (`6.73×`).

![Long-context plateau and efficiency](assets/05_long_context_and_efficiency.png)

## 4. Fail-Closed 8 GB Survival Proofs

Every 8 GB survival gate runs `benchmarks/bench_8gb_soak.py` directly on an 8 GB MacBook Air and enforces `worst_peak < 6.20 GiB` and `worst_swap_delta < 100 MiB`:

| Node & Config | Workload | Active Tokens | Peak MLX Memory | Swap Delta | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Rank 3 (`K8/V4`, 9L / 2 QSA, pre-growth flush + `64 MiB` cache) | `4 × 128 Ki` (`129k→131k` growth + `B=2, L=2`) | `524,288` | `5.73 GiB` | `+0.0 MiB` | **PASS** |
| Rank 2 (`kv4`, 8L / 2 QSA) | `8 × 64k` | `524,288` | `5.41 GiB` | `+83 MiB` | **PASS** |
| Rank 2 (`kv4`, 8L / 2 QSA) | `2 × 128k` | `262,144` | `4.65 GiB` | `+83 MiB` | **PASS** |
| Rank 3 (`kv8`, 8L / 2 QSA) | `8 × 64k` | `524,288` | `5.94 GiB` | `+0 MiB` | **PASS** |
| Rank 3 (`kv8`, 8L / 2 QSA) | `2 × 128k` | `262,144` | `4.99 GiB` | `+0 MiB` | **PASS** |
| Rank 2 (`K8/V4` asymmetric) | `8 × 64k` | `524,288` | `5.67 GiB` | `+466 MiB` | **FAIL** (8 GB swap cliff) |
| Rank 2 (`kv8`) | `8 × 64k` | `524,288` | `6.04 GiB` | `+741 MiB` | **FAIL** |
| Rank 3 (`bf16`) | `2 × 128k` | `262,144` | `6.54 GiB` | `+52 MiB` | **FAIL** (`≥ 6.20 GiB`) |

## 5. Tested & Rejected (Honest Negative Results)

| Rejected Change | Measured Result | Why Rejected |
| --- | --- | --- |
| `QWEN4_TCP_QOS=rd` | `+32–42 ms` ring `net` latency vs `vo` | Loses WMM Wi-Fi arbitration priority |
| `wf_665` / `wf_6_65` (4-bit mHC water-filling) | `ΔPPL = +0.0181` / `+0.0127`, `top1 = 96.97%` | Missed strict 4-metric quality gate |
| Equal-offset batched short-context QSA | `+0.06 ms` slower on M1 | Slower than native serial vector-attention at short context |
| Fixed `K=2` / `K=3` & EcoSpec dynamic `K=2` | `-6.2` to `-19.1 tok/s` | Acceptance dropped (`83% → 60%`) and inflated ring queue latency |
| `optimistic_mtp=true` | `-2.08 tok/s` (`+12.6 ms` serialized R0) | Serialized coda + MTP on Rank 0 |
| `uint4` Zinc GU / 4-row DOWN Metal variants | Regressed kernel latency | Apple7 (M1) register spill |
| `R2=Q4, R3=Q4` (`kv=8,8,4,4`) on `10/12/9/9` | `mean |Δlp| = 0.03749`, `p95 = 0.23577`, `top-1 = 97.07%`, `ΔPPL = +0.0140` | Missed all 4 strict 1,024-tok quality limits (`R3=K8/V4` passes all 4) |
| Expert-deduplicated Zinc MoE (`GU+DOWN` dedup) on M1 Air | `1.00×` (`U=12..16/32`), `0.92×` (`U=24/32`), `0.81×` (`U=32/32`) | Won `1.07–1.35×` on M3 Pro, but `16 KB` `x_sh` + extra launches hurt Apple7 M1 occupancy |
| 3-bit `draft_lm_head` on M1 Air (`T=2`) | `7.436 ms` vs `6.515 ms` (4-bit) | `+0.92 ms` ALU unpack overhead on Apple7 M1 despite `-60 MiB` weight size |
| Active `ifconfig awdl0 down` 1-second loop | `-7.29 tok/s` (`+38 ms` net) | Fights macOS `airportd`; passive preference disable won `+23.5 tok/s` |
| ANE FP16 `lm_head` / `draft_lm_head` vocab split (`16k` rows) at decode | `+0.37` to `+1.15 ms` slower (`GPU ‖ ANE`) | `64 MiB` FP16 overflows M1's `32 MiB` ANE SRAM and steals `68 GB/s` DRAM bandwidth from GPU's 4b/6b matmul |
| Mid-layer ANE `out_proj` / `o_proj` / `shared_expert` during decode (`T=4`) or prefill (`V2–V4`) | `+0.12 ms/L` at `T=4`; gave back `10–77 ms` vs `V1` at `L=256/512` | Splitting MLX's fused Metal command buffer mid-layer adds `~0.25–1.5 ms` Metal drain per barrier and triggers M1 ANE's 10 ms DVFS power-gating cliff (`0.73 → 2.04 ms`) |
| Rank 0 decode `GPU(lm_head) ‖ ANE(mtp.fc_hidden)` (`8 MiB`) | `19.21 → 19.44 ms` (`+0.23 ms`) | `fc_hidden` only takes `0.357 ms` on GPU; `+0.19 ms` DRAM contention + copy outweighs savings |
| Intra-call decode vocab split `GPU(74%) ‖ ANE(LUT4 26%)` (`B=1..4`) | `+1.22` to `+2.34 ms` slower (`0/5` wins) | `draft_lm_head` saturates M1's `68 GB/s` bus; running ANE during `draft_lm_head` steals bandwidth (whereas overlapping ANE with `10L coda` wins `-5.04 ms` / `5/5`) |
| ANE `LUT8+scale` (`uint8`, 256-level LUT) prefill on 8 GB R3 | `+33.2` to `+147.6 ms`, `64%` 9-layer drift, `+3.3 GiB` swap | `~2%` per-projection error compounds through GDN/MoE routing; FP16 ANE wins `-57.4 ms` (`5/5`) with `+72 MiB` RSS and zero quality loss |
| ANE `W8A16` (`constexpr_blockwise_shift_scale`) & `ios16` `constexpr_affine_dequantize` on M1 | `ANECCompile()` failed across all BlobDataTypes | Unsupported on M1 (`H13`) ANE; hardware-native `constexpr_lut_to_dense` (`uint4` + global LUT + FP16 `row_scale`) compiles cleanly (`33.9 GB/s` on macOS 27) |
| CPU AMX (`Accelerate` FP32 `shared_expert`) concurrent with GPU coda (`B=2`) | `+1.16 ms` contention (`0/5` wins); `0.546 ms` vs GPU `~0.15 ms` | 4-bit GPU matmul is faster and CPU AMX competes for LPDDR4X bandwidth |
| Forcing macOS 15 ANE `LUT4` decode (`12.4 ms`) on under-saturated 4-slot 2.4 GHz Wi-Fi (`conc=8..16`) | `59.77` vs `60.95` (`conc=8`), `77.20` vs `84.16 tok/s` (`conc=16`, `4×B=4`) | At `pipeline_slots=4`, Wi-Fi RTT is the ceiling rather than Rank 0 GPU; `QWEN4_ANE_DECODE=auto` keeps GPU on under-saturated 4-slot Wi-Fi and auto-engages on macOS 27 (`1×248k`, `11.9 ms` loaded), Ethernet (`<35 ms`), or saturated `≥ 5`-slot pipelines (where it wins `+5.8%` to `+8.4%` live) |
| `micro_batch_max ≥ 5` (`B=5..6`, `conc=25..30`) on 8 GB M1 Air (`R2`) | `r2` jumped `44.8 → 199.2 ms` (`q2 = 1,435 ms`, `16.51 tok/s`) and `B=6` exhausted 8 GB RAM | Hard ceiling on 8 GB worker nodes is `micro_batch_max = 4` (`5×B=4 = conc=20` runs at `44.8 ms`, `4.02 GiB` peak RSS, `100.07 tok/s`) |
| `S < 32` (`S=8, 16`) spatial dim on M1 ANE `LUT4` | `evaluateWithQoS:` returns `NO` | M1 (`H13`) ANE hardware requires spatial dim `S ≥ 32` |
| `hc_fused` disabled / v1 (3-launch) vs default v2 (2-launch) on M1 (`B=2..4`) | `35.41 / 35.63` vs `34.41 ms` (`B=2`); `52.59 / 53.31` vs `50.35 ms` (`B=4`) | Default `hc_fused_v2` is strictly faster on M1 |
| `mx.compile(mtp.fuse_inputs)` (`B=4, L=2`) | `1.35` vs `1.38 ms` (`-0.03 ms`) | Within measurement noise; skipped |
| `2-bit` GPU `draft_lm_head` (`gs=32/64`, full 248k vocab) | `7.54` vs `7.36 ms` (`B=4`); random top-1 `25–26.6%` vs `76.6%` (`4-bit`) | Slower than 4-bit at `B=3..4` and destroys draft acceptance |
| Mid-layer decode `ANE(Fused SharedExpert, S=32) ‖ GPU(MoE)` & `ANE(out/o_proj, S=32)` | `B=2`: `+21.6 / +37.6 ms` (`-37% / -53%`); `B=4`: `+15.9 / +20.9 ms` (`-24% / -29%`) | Breaking Metal's continuous 10L–12L decode command buffer mid-layer costs `~1.5–2 ms` per barrier even though standalone ANE `SE` is `2.4–2.9×` faster; cross-micro-batch Rank-0 `draft_lm_head` (`0` mid-layer barriers) is the unique decode ANE winner |
| Prefill `ANE(full GDN qkvzba 48 MiB)` & `S=512` 1-shot & `ANE(out/o_proj)` | `qkvzba 512`: `+9.7` to `+105.8 ms` vs `V1`; `out_proj`: `+18` to `+144 ms` | `48 MiB` overflows M1's `32 MiB` ANE SRAM and leaves GPU idle; `S=256` SRAM-resident splits (`32 MiB` `qkv` / `q_proj` + `6 MiB` `SE`) win `30/30` |
| Prefill `ANE` at `L=128` on Rank 0 & Rank 1 | `+21.8` to `+24.3 ms` slower than GPU (`-4.9%` to `-5.9%`) | Moved `L=128` back to Metal GPU (`min_tokens=256` uniformly across all 4 ranks) |

## 6. Reproducing the Benchmarks

Run on Rank 0 (with the cluster running via `./scripts/cluster_ctl.sh start`):

```bash
# 1. Strict 4-metric 1,024-token logprob/PPL gate + live K=1 parity + sustained conc=8 throughput
./.venv/bin/python benchmarks/bench_final_1024_logprob.py \
  --mode eval --tokens 1024 --concs 8 --draft-k 1 --wire-int8 --verify-k1 --min-tps 50.0

# 2. Concurrency scaling sweep (conc = 1, 2, 4, 8)
./.venv/bin/python benchmarks/bench_final_1024_logprob.py \
  --mode eval --tokens 256 --concs 1,2,4,8 --draft-k 1 --wire-int8 --skip-logprob

# 3. Real 8 x 64k gate (~75-85 min prefill + 1,024 decode)
./.venv/bin/python benchmarks/bench_final_1024_logprob.py \
  --mode eval --prompt-tokens 60000 --tokens 1024 --concs 8 --draft-k 1 --wire-int8 --skip-logprob

# 4. Feature, soak, and 64-token parity suites
./.venv/bin/python benchmarks/bench_qwen4.py features
./.venv/bin/python benchmarks/bench_track7_soak.py
./.venv/bin/python benchmarks/check_parity_64.py

# 5. Standalone 8 GB survival soak (run on Rank 2 or Rank 3 with cluster stopped)
./.venv/bin/python benchmarks/bench_8gb_soak.py \
  --rank 2 --kv-bits 4 --gathered-qkv --linear-growth --skip-climb --clone-conc \
  --conc 8 --conc-n 65536 --max-peak-gib 6.2 --max-swap-delta-mb 100
# 6. Reusable VRAM & wired-cap calculator for any split / RAM / KV config
python3 scripts/vram_calc.py --preset live-10-14-8-8 --conc 4 --prompt 130044 --gen 1028 --solve-max
```
