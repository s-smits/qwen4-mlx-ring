# Ethernet (`~3 ms` Comms) Simplification, Resharding & Speedup Playbook

What changes when the 4-node Qwen4-35B-A3B Apple Silicon MLX ring (two 16 GB + two 8 GB M1 MacBook Airs, Topology F) moves from 2.4 GHz `20 MHz` Wi-Fi (`~3.7 MB/s` half-duplex shared, `~48–74 ms` radio airtime / `~87–153 ms` ring `net`) to wired **1 GbE or 2.5 GbE switched Ethernet** (`~115–290 MB/s` full-duplex per link = `~345–870 MB/s` aggregate across the 3 ring hops, **`~3 ms` total ring comms** for raw `bf16` decode batches).

All numbers below are calibrated against our current **ANE V2 prefill + full-`248,320`-vocab ANE decode + bit-exact sliced MTP** stack (`10/12/9/9`, `R2=Q4`, `R3=K8/V4`) and hardware-measured per-layer `GDN`/`QSA` timings on M1 Air.

---

## 1. What We Remove vs What We Keep

### Remove (Wi-Fi-only overhead; zero `sudo` for networking)
1. **Drop wire quantization (`--wire-mode raw`, delete WHT-64 / `wht665` / `wht6` / `wht5` codecs):**
   - On switched Ethernet, a raw `bf16` decode step (`B=2, K=1`: `65.5 KB/hop`; `B=4, K=1`: `131 KB/hop`) transfers in **`~0.6–1.1 ms/hop`** on 1 GbE (`~0.25–0.45 ms/hop` on 2.5 GbE) — **`~1.8–3.3 ms` total across all 3 hops**.
   - Eliminates **100% of wire compression drift** (`0.0000` wire `ΔPPL` vs `+0.0094` for `wht665`), lifting quality straight to the pure KV-quantization floor (`~98.5%+` top-1, `ΔPPL ≤ +0.004`) and nudging live `K=1` MTP acceptance up (`~84% → ~91–92%` on raw `bf16`).
   - Removes wire encode/decode CPU time on every hop. *(Keep optional `int8` only if you want `2×` smaller `L=512` prefill frames on 1 GbE; on 2.5 GbE even raw `bf16` `L=512` takes only `28 ms`, completely hidden behind `735–1,146 ms` compute.)*
2. **Drop 4-socket TCP striping (`QWEN4_TCP_CONNS=1`, single plain `TCP_NODELAY` socket per hop):**
   - Removes multi-lane `AsyncSender` ordering complexity, `3×` kernel socket buffers, and cross-lane `MSG_STEP`/`MSG_RESET` hazards while guaranteeing strict global FIFO.
3. **Drop all Wi-Fi / AWDL / WMM `sudo` hacks (`awdl_killer`, `ifconfig awdl0/llw0 down`, `SO_NET_SERVICE_TYPE_VO`, `local_slowstart_flightsize=32`):**
   - Put USB-C Ethernet adapters on a dedicated static `/24` (`10.10.10.{10..13}/24`, optional **MTU `9000`** jumbo frames) and leave `en0` Wi-Fi untouched for internet/SSH. Zero `sudo` needed for networking.

### Keep (GPU / CPU / ANE / SSD wins that remain valuable on Ethernet)
- **Keep `src/fast_wire.c` (minus the WHT-64 codec paths):** it still owns the `116×` faster ARM64 NEON+GCD chat sampler (`35.41 → 0.305 ms`), `2.84 µs` 12-gram loop detector, `72.9 µs` C prompt-lookup hybrid drafter (`1.86×` code-editing decode), C NEON+GCD cold PLE `pread`+Q4→BF16 dequant, and SIMD LZ4 NVMe warm prefix-cache spill (`331 / 2,044 MB/s`).
- **Keep ANE V2 prefill (`QWEN4_ANE=auto`, `min_tokens=256`):** `ANE(GDN qkv 32 MiB) ‖ GPU(z+b+a)`, `ANE(QSA q_proj 32 MiB) ‖ GPU(k+v+idx)`, and `ANE(Fused SharedExpert 6 MiB) ‖ GPU(256-expert routed MoE)` remain **`+11%` to `+19.7%` faster** across all 4 nodes on Ethernet (where chunk transfer no longer hides GPU prefill time).
- **Keep full-`248,320`-vocab ANE decode (`QWEN4_ANE_DECODE=auto`, `4-bit LUT4+scale`):** on `3 ms` Ethernet, ANE decode becomes *more* valuable, not less (Section 3). **Do not switch to 3-bit or 2-bit GPU `draft_lm_head`** — both were tested and rejected on M1 (`3-bit` ran slower at `7.44` vs `6.52 ms`; `2-bit` destroyed top-1 agreement at `25–26.6%` vs `76.6%`).

---

## 2. Stage Balance & Pareto-Optimal Layer Splits at `3 ms` Comms

On 2.4 GHz Wi-Fi, shared half-duplex radio airtime (`~48–73.5 ms`/loop) sits slower than Rank 0's GPU (`41.8–61.7 ms`), so resharding `10/12/9/9` gains only `+0.1%` to `+1.1%` (noise).

At **`3 ms` switched Ethernet**, the network ceiling disappears and saturated throughput is governed strictly by the single slowest stage:
$$\text{TPS}_{\max} = \frac{B \times \text{tok/round}}{\max(T_{R0},\; T_{R1},\; T_{R2},\; T_{R3})}$$

Current `10/12/9/9` stage times (`B=4, K=1`, ANE decode ON, sliced MTP):
- `R0` (`10L + 6b lm_head + sliced MTP`, 16 GB): **`61.7 ms`** ← **decode bottleneck** (`+9.0 ms` over R1, `+18.9 ms` over R3)
- `R1` (`12L + embed + PLE`, 16 GB): **`52.7 ms`** (prefill bottleneck at `L=512`: `1,060 ms`)
- `R2` (`9L`, 2 QSA, 8 GB, `Q4` KV): **`44.8 ms`**
- `R3` (`9L`, 2 QSA, 8 GB, `K8/V4` KV): **`42.8 ms`**

The `~13–19 ms` gap between the two 16 GB nodes and the two 8 GB nodes is driven by the **8 GB RAM + QSA ceiling**: each layer adds `477.6 MiB` of permanent weights, and QSA full-attention sits on every 4th layer (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`). Moving a 10th layer onto 8 GB `R3` pulls layer `31` (a 3rd QSA layer) onto `R3` and breaks `4 × 128k` (`6.74 GiB` vs `6.00 GiB` wired cap).

### Exact `3 ms` Ethernet Pareto Frontier (`K=1`, conservative `1.842 tok/round`, ANE decode ON)

| Split (`R0/R1/R2/R3`) | QSA per rank | `B=4` stage times (`R0/R1/R2/R3`, ms) | `4×B=2` (`conc=8`) | `4×B=3` (`conc=12`) | `4×B=4` (`conc=16`) | `5×B=4` (`conc=20`) | Prefill `L=512` (ANE V2) | `4×128k` RAM (`R2/R3`, cap `6.00 GiB`) | `16×4k` RAM (`R2/R3`) | When to choose |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **`10/12/9/9`** *(Wi-Fi default)* | `3/3/2/2` | `61.7 / 52.7 / 44.8 / 42.8` | `88.2 tok/s` | `107.3 tok/s` | `119.4 tok/s` (`247 ms` RTT) | `119.4 tok/s` (`309 ms` RTT) | **`482 tok/s`** (`1,060 ms`) | `5.46 / 5.71 GiB` (**OK**) | `4.86 / 4.89 GiB` | Keep on 2.4 GHz Wi-Fi or if peak prefill matters most |
| **`9/13/9/9`** *(Pareto A — recommended Ethernet default)* | `3/3/2/2` | **`57.4 / 57.0`** `/ 44.8 / 42.8` | **`95.2 tok/s`** (`+7.9%`) | **`113.9 tok/s`** (`+6.2%`) | **`128.3 tok/s`** (`+7.5%`, `230 ms` RTT) | `128.3 tok/s` (`287 ms` RTT) | `446 tok/s` (`1,146 ms`, `-7.5%`) | **`5.46 / 5.71 GiB` (OK)** | `4.86 / 4.89 GiB` | **Best all-round `3 ms` Ethernet split:** matches the two 16 GB Airs within `0.4 ms` with **zero extra 8 GB RAM** |
| **`9/12/10/9`** *(Pareto B)* | `3/3/2/2` | `57.4 / 52.7 / 49.9 / 42.8` | `95.2 tok/s` (`+7.9%`) | `116.1 tok/s` (`+8.2%`) | `128.3 tok/s` (`+7.5%`) | `128.3 tok/s` | **`482 tok/s`** (`1,060 ms`) | `5.93 / 5.71 GiB` (**TIGHT**) | `5.36 / 4.89 GiB` | Zero prefill loss, but leaves only `70 MiB` headroom on 8 GB `R2` at `4×128k` (above `5.75 GiB` soft cap) |
| **`8/12/10/10`** *(Equalized ring)* | `2/3/2/3` | **`53.4 / 52.7 / 49.9 / 47.3`** | **`98.7 tok/s`** (`+11.9%`) | **`119.7 tok/s`** (`+11.6%`) | **`134.4 tok/s`** (`+12.6%`, `219 ms` RTT) | **`138.0 tok/s`** (`+15.6%`, `267 ms` RTT) | **`482 tok/s`** (`1,060 ms`) | `5.93 / 6.74 GiB` (**OOM**) | `5.36 / 5.43 GiB` | **Only if capped to `≤ 4×64k` / `16×4k` OR on four 16 GB Macs** (puts 3rd QSA layer `L31` on `R3`) |

*(Note: raw `bf16` wire also lifts live `K=1` acceptance from `~84%` to `~91%`, adding another `~+3–4%` tok/s across every row above. Earlier drafts proposed `8/14/9/9` and `8/13/9/10` assuming 2 QSA on `R3`; exact layer indexing proves both put 3 QSA layers `{23, 27, 31}` on `R3` and OOM at `4×128k`.)*

---

## 3. Four Additional `3 ms` Ethernet Changes

1. **Drop `--pipeline-slots` from `5` back to `4` (`--max-concurrency 16`, `4 × B=4`):**
   - On 2.4 GHz Wi-Fi, a 5th in-flight slot was needed to keep GPUs busy while packets waited on `~73 ms` of radio airtime.
   - On `3 ms` Ethernet, `4` slots saturate `10/12/9/9` (`119.4` vs `119.4 tok/s`) and `9/13/9/9` (`128.3` vs `128.3 tok/s`) identically while cutting per-request round-trip latency by **`-20%`** (`309 → 247 ms` / `287 → 230 ms`) and cutting KV/GDN RAM by **`-20%`** on the 8 GB Airs.
   - Only `8/12/10/10` gains slightly from a 5th slot (`134.4 → 138.0 tok/s`, `+2.7%`) because all 4 stages are balanced within `6 ms` and ANE's `11.9 ms` async dispatch slightly extends ring RTT beyond `4 × 53.4 ms`.

2. **ANE decode (`QWEN4_ANE_DECODE=auto`) engages at EVERY multi-user concurrency (`conc ≥ 8`), and macOS 27 belongs on Rank 0:**
   - Because `net_ms < 35 ms`, `QWEN4_ANE_DECODE=auto` turns on automatically even at `4×B=2` (`conc=8`): on `9/13/9/9`, ANE decode lifts `4×B=2` from **`83.6 → 95.2 tok/s` (`+13.9%`)** and `4×B=4` from **`119.2 → 128.3 tok/s` (`+7.6%`)**.
   - Place a **macOS 27** 16 GB node on **Rank 0** (or upgrade Rank 0 to macOS 27): macOS 27 compiles the full `1×248,320` `LUT4+scale` `draft_lm_head` as a single ANE convolution (`8.05 ms` standalone / `11.9 ms` under GPU load, `0.86 s` compile, zero 16-chunk CPU argmax) vs macOS 15's `14.0 ms`.

3. **Prefill (`chunk=512`, ANE V2, tail-only MTP priming, preemptable chunks):**
   - Switch default `prefill_chunk` from `128 → 512` (already verified at `4.78 GiB` peak on 8 GB `R3` with ANE V2 + per-layer `mx.eval` + tiled `gathered_qkv`).
   - Sustained cluster prefill rises from **`~168 tok/s` (Wi-Fi) → `446–482 tok/s` (`2.7–2.9×` faster)**, dropping `4 × 127k` (`508k` tokens) from `~50+ min → ~18–19 min`.
   - Prime Rank 0's MTP cache only on the **final `4,096` prompt tokens** (zero quality impact; saves `~12–15%` R0 prefill compute and cuts R0 MTP KV from `~500 MB → 16 MB`) and interleave active decode batches between `512`-tok prefill chunks so interactive chat never stalls behind long prompts.

4. **Single-user decode (`conc=1`): re-enable `K=2..3` / dynamic `K`:**
   - Dropping `net` from `65 ms → 3 ms` immediately raises `conc=1, K=1` from `~9.6 → ~14.5–15.1 tok/s`.
   - Verifying `L=3..4` (`K=2..3`) adds `< 1.5 ms` of Ethernet wire while reusing the same 256 MoE expert reads once, targeting **`~18–21 tok/s`** single-user (and `~35+ tok/s` on code editing with C prompt-lookup).

---

## 4. Hardware & Day-1 Flip Checklist

- **Hardware:** Four USB-C **2.5 GbE (RTL8156B)** or **1 GbE (AX88179A / Belkin)** adapters + an unmanaged **5-port 1 GbE (~$25) or 2.5 GbE (~$50) switch**.
- **Day-1 Checklist:**
  1. Assign static IPs `10.10.10.{10..13}/24` on the USB-C Ethernet interfaces (optional `mtu 9000`) and verify `< 0.5 ms` ping between adjacent ranks.
  2. Put macOS 27 on Rank 0 (or upgrade Rank 0 to macOS 27) for single-conv `1×248,320` ANE decode (`11.9 ms` loaded).
  3. Launch with the built-in Ethernet profile (`./scripts/cluster_ctl.sh start --profile ethernet` or `PROFILE="ethernet"` in `cluster.env`), which loads [configs/ethernet.json](../configs/ethernet.json) across `coordinator.py`, `worker.py`, `protocol.py`, `ane_offload.py`, `stage_model.py`, `http_server.py`, `shard_qwen4.py`, and `vram_calc.py` (`--wire-mode raw`, `QWEN4_TCP_CONNS=1`, `QWEN4_TCP_QOS=be`, `--pipeline-slots 4 --micro-batch-max 4 --max-concurrency 16`, `prefill_chunk=512`, `mtp_prime_tail_tokens=4096`, `default_draft_k=3`, `awdl_killer=false`, and `9/13/9/9` sharding). Inspect side-by-side differences anytime via `./scripts/cluster_ctl.sh config compare`.
  4. Reshard `10/12/9/9 → 9/13/9/9` (`src/shard_qwen4.py --profile ethernet` or 1-layer contiguous delta staging; zero 8 GB RAM increase) for **`~128+ tok/s`** with full `4×128k` safety — or `8/12/10/10` (`~134–138+ tok/s`) only if you cap context to `≤ 4×64k` / `16×4k` or run four 16 GB Macs.
  5. Run a 2-minute live sweep over `batch_draft_k ∈ {1, 2, 3}`, `pipeline_slots ∈ {4, 5}`, and `micro_batch_max ∈ {2, 3, 4}` to lock exact Ethernet defaults.

---

## 5. Before vs After Summary

| Metric | 2.4 GHz Wi-Fi (`10/12/9/9`, `wht665`, `CONNS=4`, `5` slots) | `~3 ms` Ethernet (`9/13/9/9`, `raw bf16`, `1` socket, `4` slots) | `~3 ms` Ethernet (`8/12/10/10`, short/med-ctx or all-16 GB) |
| --- | --- | --- | --- |
| Wire quality loss (`ΔPPL`) | `+0.0094` (`97.95%` top-1) | **`0.0000`** (`~98.5%+` top-1) | **`0.0000`** (`~98.5%+` top-1) |
| Wi-Fi C codecs / 4-socket / AWDL `sudo` | Required | **Removed** (keep C sampler / PLE / PL / LZ4) | **Removed** |
| Single-user decode (`conc=1`) | `~9.6 tok/s` (`K=1`) | **`~15 tok/s` (`K=1`) / `~18–21 tok/s` (`K=2..3`)** | **`~15 tok/s` (`K=1`) / `~18–21 tok/s` (`K=2..3`)** |
| `conc=8` decode (`4×B=2`, ANE ON) | `65.22 tok/s` (ANE OFF on 4-slot Wi-Fi) | **`~95.2 tok/s`** (`+13.9%` from ANE) | **`~98.7 tok/s`** |
| Saturated decode (`B=4`, ANE ON) | **`100.07 tok/s`** (`5×B=4`, `conc=20`) | **`~128.3+ tok/s`** (`4×B=4`, `conc=16`, `-20%` RTT & KV) | **`~134.4–138.0+ tok/s`** (`4–5×B=4`) |
| Sustained prefill (ANE V2, `chunk=512`) | `~168 tok/s` | **`~446 tok/s`** (`4×127k` in `~19 min`) | **`~482 tok/s`** (`4×127k` in `~18 min`) |
| `4 × 128k` survival on 8 GB `R2/R3` | **PASS** (`5.46 / 5.71 GiB`) | **PASS** (`5.46 / 5.71 GiB`, identical) | **OOM on 8 GB R3** (`6.74 GiB`; cap `≤ 4×64k` / `16×4k`) |
