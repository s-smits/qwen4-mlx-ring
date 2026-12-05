# Benchmarks, Quality Verification & Ablation Ledger

All measurements below were collected on four fanless M1 MacBook Airs (two 16 GB, two 8 GB, `~50 W` total wall power) over 2.4 GHz Wi-Fi (802.11ax, 20 MHz channel 1, AWDL disabled via passive preferences) running `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (4-bit MoE, 8-bit attention/GDN, 6-bit `lm_head`, 40 layers = 30 GDN + 10 sparse QSA).

## 1. Quality & Perplexity Gate (`1,024` Teacher-Forced Tokens)

Every wire compression and KV quantization setting was evaluated against a frozen uncompressed **`K=0`, `bf16` wire, `bf16` KV, `B=1`** baseline (`benchmarks/refs/qwen4_1024_k0_bf16_ref.json`, `PPL = 1.1165`):

The current verifier applies four limits to the unrounded measurements on the frozen reference. Mean absolute log-probability difference must be at most 0.0368 nats, its 95th percentile at most 0.220 nats, perplexity increase at most 0.0105, and top-1 agreement at least 97.46% (998 of 1,024 tokens). The table records the verdicts used when those runs were made.

| Configuration | Wire Payload | `conc=8` True CWin (`1,024`t) | `conc=8` Wall (`1,024`t) | Greedy Top-1 Match (`n=1,024`) | Mean `|Δ logprob|` | Perplexity (`ΔPPL`) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `bf16` wire, `R0/R1 bf16`, `R2 kv4`, `R3 kv8` | `80.0 KiB/hop` | `39.5 tok/s` | `31.1 tok/s` | `98.34%` | `0.0251 nats` | `1.1200 (+0.0035)` | Baseline KV floor |
| `int8` wire, `R0/R1 bf16`, `R2 kv4`, `R3 kv8` | `33.8 KiB/hop` | `44.7 tok/s` | `37.5 tok/s` | `98.54%` | `0.0304 nats` | `1.1213 (+0.0048)` | PASS (`< 50 tok/s`) |
| **`WHT64-int5`, `R0/R1 bf16`, `R2 kv4`, `R3 kv8`** | **`21.5 KiB/hop`** | **`53.5 tok/s`** | `49.7 tok/s` | **`97.85%`** | **`0.0308 nats`** | **`1.1226 (+0.0061)`** | **PASS (best quality)** |
| **Default: `WHT64-int5`, `R0/R1/R3 kv8`, `R2 kv4`** | **`21.5 KiB/hop`** | **`52.9 tok/s`** | **`50.4 tok/s`** | **`97.46%`** | **`0.0368 nats`** | **`1.1270 (+0.0105)`** | **PASS (swap-safe `8x64k`)** |
| `WHT64-int6`, `R0/R1/R3 kv8`, `R2 kv4` | `25.5 KiB/hop` | `45.1 tok/s` | `43.3 tok/s` | `96.97%` | `0.0359 nats` | `1.1278 (+0.0113)` | FAIL (`< 97%`, `< 50`) |
| `asym545` (4-bit middle hop) | `19.5 KiB/hop` | `48.3 tok/s` | `44.4 tok/s` | `97.66%` | `0.0399 nats` | `1.1253 (+0.0088)` | Rejected (2x wire PPL) |
| `rht2048-int4` | `17.4 KiB/hop` | `52.0 tok/s` | `43.5 tok/s` | `96.68%` | `0.0483 nats` | `1.1323 (+0.0157)` | FAIL (`< 97%`) |
| `MoE top_k=6` (vs 8) | — | — | — | `92.58%` | `0.1077 nats` | `1.1969 (+0.0804)` | FAIL (severe drift) |

![Activation compression Pareto](assets/03_activation_compression_pareto.png)

## 2. Long-Context Scaling (`53 -> 63,757` Tokens) & Concurrency Curve

Measured on the locked default (`WHT64-int5`, `R0/R1/R3 kv8`, `R2 kv4`, `3`-bit draft `lm_head`):

| Prompt Tokens (`conc=8`) | Decode Tokens | True CWin TPS | GPU Sum (`R0+R1+R2+R3`) | Net (`ms`) | Notes |
| ---: | ---: | ---: | ---: | ---: | --- |
| `53` | `256` | **`57.08 tok/s`** | `150.0 ms` | `107.8 ms` | Dense QSA (`< 2,048` tokens) |
| `53` | `1,024` | **`52.89 tok/s`** | `152.8 ms` | `120.5 ms` | Whole-request wall: **`50.38 tok/s`** |
| `4,087` | `256` | `46.30 tok/s` | `180.6 ms` | `170.3 ms` | One-time `+30.6 ms` sparse QSA activation |
| `16,770` | `256` | `42.47 tok/s` | `182.1 ms` | `176.1 ms` | `+1.5 ms` GPU vs `4.1k` (flat $O(1)$) |
| **`63,757`** (`518,248` active) | **`1,024`** | **`42.83 tok/s`** | `208.3 ms` | `127.4 ms` | Flat vs `16.8k`; swap delta `+137/+141 MiB` on 8 GB nodes; prefill `75.9 min` |

Concurrency scaling (`p=53`, `gen=256`): `conc=1: 8.48 tok/s`, `conc=2: 16.02 tok/s`, `conc=4: 32.30 tok/s`, `conc=8: 57.08 tok/s` (`6.73x`).

![Long-context plateau and efficiency](assets/05_long_context_and_efficiency.png)

## 3. Fail-Closed 8 GB Survival Proofs

Every 8 GB survival gate runs `benchmarks/bench_8gb_soak.py` directly on an 8 GB MacBook Air and enforces `worst_peak < 6.20 GiB` and `worst_swap_delta < 100 MiB`:

| Node & Config | Workload | Active Tokens | Peak MLX Memory | Swap Delta | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Rank 2 (`kv4`, 8L / 2 QSA) | `8 x 64k` | `524,288` | `5.41 GiB` | `+83 MiB` | **PASS** |
| Rank 2 (`kv4`, 8L / 2 QSA) | `2 x 128k` | `262,144` | `4.65 GiB` | `+83 MiB` | **PASS** |
| Rank 3 (`kv8`, 8L / 2 QSA) | `8 x 64k` | `524,288` | `5.94 GiB` | `+0 MiB` | **PASS** |
| Rank 3 (`kv8`, 8L / 2 QSA) | `2 x 128k` | `262,144` | `4.99 GiB` | `+0 MiB` | **PASS** |
| Rank 2 (`K8/V4` asymmetric) | `8 x 64k` | `524,288` | `5.67 GiB` | `+466 MiB` | **FAIL** (8 GB swap cliff) |
| Rank 2 (`kv8`) | `8 x 64k` | `524,288` | `6.04 GiB` | `+741 MiB` | **FAIL** |
| Rank 3 (`bf16`) | `2 x 128k` | `262,144` | `6.54 GiB` | `+52 MiB` | **FAIL** (`>= 6.20 GiB`) |

## 4. Reproducing the Benchmarks

Run on Rank 0 (with the cluster running via `./scripts/cluster_ctl.sh start`):

```bash
# 1. 1,024-token logprob/PPL gate + sustained conc=8 throughput
./.venv/bin/python benchmarks/bench_final_1024_logprob.py \
  --mode eval --tokens 1024 --concs 8 --draft-k 1 --wire-int8 --min-tps 50.0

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
```
