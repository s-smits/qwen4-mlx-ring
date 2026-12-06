# Ethernet (`≤ 5 ms` Comms) Simplification & Speedup Playbook

What changes when the 4-node Qwen4-35B-A3B Apple Silicon MLX ring moves from 2.4 GHz `20 MHz` Wi-Fi (`~3.7 MB/s` half-duplex shared, `~87 ms` round-trip `net`) to wired **1 GbE or 2.5 GbE Ethernet** (`~115–290 MB/s` full-duplex per link = `~345–870 MB/s` aggregate across the 3 ring hops, `~1–2 ms` real round-trip, conservatively budgeted here at `≤ 5 ms`).

---

## 1. Wi-Fi Fuzz We Can Delete Completely (~850 Lines + Zero `sudo`)

Every one of these mechanisms existed solely to fight a half-duplex `~30 Mbps` 2.4 GHz radio:

1. **Delete `src/fast_wire.c`, `libfast_wire.dylib`, `clang`/`codesign` build steps, and all WHT-64 / `wht665` / `wht6` / `wht5` codecs (~700 lines):**
   - For a `B=2, K=1` decode step (`4` tokens × `8,192` bf16 elements = `65.5 KB/hop`), **raw `bf16`** takes **`0.57 ms/hop`** on 1 GbE (`~1.7 ms` total across 3 hops) — well inside a `5 ms` budget.
   - Eliminates **100% of wire quantization loss** (`0.0000` wire `ΔPPL` vs `+0.0093` for `wht665`), lifting accuracy straight to the pure KV-quantization floor (`~98.5%+` top-1, `ΔPPL ≤ +0.004`).
   - Removes all NEON encode/decode CPU overhead and ctypes `bytearray` lifetime management.
   - For prefill, raw `bf16` on 1 GbE transfers `115 MB/s ÷ 16,384 B/tok` = **`7,019 tok/s` per full-duplex link** (all 3 hops run simultaneously on a switched fabric), so raw `bf16` never bottlenecks prefill. *(Optional: keep a minimal 15-line `int8` mode only if you want `2×` smaller `1,024`-tok prefill frames.)*

2. **Delete `QWEN4_TCP_CONNS=4` 4-socket striping & multi-lane `AsyncSender` (`src/worker.py`, `src/protocol.py`, ~150 lines):**
   - Return to **1 plain TCP socket per hop** with `TCP_NODELAY=1`.
   - Removes all cross-lane ordering hazards (`MSG_RESTORE_PREFIX` lane hashing, `MSG_STEP` vs `MSG_RESET` races), drops `3×` kernel socket buffers (`~6 MB/host`), and guarantees strict global FIFO across all message types.

3. **Delete Wi-Fi / AWDL / WMM `sudo` workarounds (`awdl_killer`, `ifconfig awdl0/llw0 down`, `SO_NET_SERVICE_TYPE_VO`, `net.inet.tcp.local_slowstart_flightsize=32`):**
   - USB-C Ethernet interfaces (`enX`) never touch AWDL or Wi-Fi WMM airtime arbitration.
   - Assign a dedicated static `/24` subnet on the Ethernet interfaces (`10.10.10.{10,11,12,13}/24`), optionally enable **MTU `9000` jumbo frames** (`6×` fewer TCP packets/IRQs during prefill), and leave `en0` Wi-Fi untouched for internet/SSH/Tailscale.
   - Zero `sudo` required for networking on startup.

---

## 2. Architecture & Performance Unlocks (GPU-Bound Regime)

Measured per-stage GPU latencies on Topology F (`9/14/9/8`, `B=2, K=1`):
- `R0` (`9L + lm_head + MTP`): **`44.9 ms`** (`34.0 ms` coda + `10.9 ms` MTP)
- `R1` (`14L + embed + PLE`): **`42.7 ms`**
- `R2` (`9L`, 2 QSA, 8 GB, `kv4`): **`29.6 ms`**
- `R3` (`8L`, 2 QSA, 8 GB, `kv8`): **`26.7 ms`**
- GPU sum: **`143.9 ms`** (vs `87.0 ms` current Wi-Fi `net` → **`≤ 5 ms`** Ethernet `net`).

Once `net` drops from `87 ms → ≤ 5 ms`, the cluster shifts from network-bound to 100% GPU-bound:

### A. Prefill: `4×–6×` Faster (`~199 tok/s → ~750–1,150+ tok/s`)
- **Raise `prefill_chunk` from `128 → 512` (or `1024` on 16 GB):**
  - On 2.4 GHz Wi-Fi, `chunk=256` regressed (`198.9 → 155.1 tok/s`) due to half-duplex burst bubbles; `chunk=128` sat at `98%` of the `203.6 tok/s` radio ceiling.
  - On switched Ethernet (`1–4 ms` per chunk transfer), `chunk=512` reads the exact same 256 MoE experts (`~6.0 GB` on `R1`) over **4× more tokens**, yielding **`~2.8–3.5×` higher GPU prefill throughput**.
  - Our tiled `fused_sparse_quantized_qsa_rows` (128-row tiles) + per-layer prefill `mx.eval` already keeps 8 GB peak Metal memory flat at `L=512`.
- **Tail-only MTP priming for long prompts (`> 8k`):**
  - Prime Rank 0's MTP cache only on the **final `4,096` prompt tokens** instead of all `127,000` tokens.
  - Zero output quality effect (MTP only proposes drafts; the 40-layer target verifies every token against the full `127k` KV), saves `~12–15%` Rank 0 prefill compute, and reduces Rank 0 MTP KV cache from `~500 MB → 16 MB`.
- **Preemptable chunked prefill:**
  - Interleave active decode micro-batches between `512`-tok prefill chunks in `coordinator.py` so interactive chat tokens never stall behind a long prefill.
- **Expected `4 × 127k` (`508k` tokens) prefill time:** **`~7–11 minutes`** (down from `~42 min` on 2.4 GHz Wi-Fi).

### B. Single-User Interactive Decode (`conc=1`): `~2.5×` Faster (`7.2 → ~18–20 tok/s`)
- With `K=1`, dropping `net` from `65 ms → 5 ms` alone raises `B=1` decode from `~9.6 → ~14.1 tok/s` (`+47%`).
- **Re-enable `K=3` / `K=4` (and `EcoSpec` dynamic `K`):**
  - On 2.4 GHz Wi-Fi, `K=2/3` failed because `+50–100%` wire payload saturated the radio.
  - On Ethernet, verifying `L=4` (`K=3`) adds `< 1 ms` of wire while reading the 256 MoE experts once (`~135 ms GPU + 5 ms net + 18 ms MTP ≈ 158 ms` for `~2.9` accepted tokens → **`~18–20 tok/s` single-user**).

### C. Multi-User Decode (`conc=8` & `conc=16`): `66 → ~95–130+ tok/s`
- **Out of the box (`conc=8, B=2, K=1, 4 slots`):** Cycle time drops from `~57.8 ms` (Wi-Fi) to **`44.9 ms`** (`R0` GPU) → **`~81.5 tok/s`**.
- **With `K=2` (`conc=8, B=2, 4 slots`):** Verifying `L=3` adds `~6–8 ms` (`~52 ms` cycle) while accepted tokens jump `1.83 → ~2.45/req` → **`~94 tok/s`**.
- **With `B=4` micro-batches (`conc=16, K=1, 4 slots`):** `131 KB/hop` raw `bf16` transfers in `1.1 ms` on 1 GbE while GPU time scales sub-linearly (`~60–65 ms` on `R0/R1`) → **`~115–120+ tok/s` aggregate**.

### D. Re-Balance Topology F Split (`9/14/9/8 → 8/14/9/9` or `8/13/9/10`)
- On Ethernet, `R0` (`44.9 ms`) and `R1` (`42.7 ms`) are 100% of the throughput ceiling while `R2` (`29.6 ms`) and `R3` (`26.7 ms`) sit **35–40% idle**.
- Shifting 1 GDN layer from `R0 → R3` (`8/14/9/9`) keeps `R3` at **2 QSA layers** (zero extra KV RAM, `+0.43 GiB` weights → `~4.1 GiB`, safely inside 8 GB) and drops `R0` from `44.9 → ~41.5 ms` (**`+8%` cluster throughput**).
- If `R3` passes the 8 GB survival soak at 10 layers (`8/13/9/10`, still 2 QSA layers), the bottleneck drops to `~39 ms` (**`~100–135+ tok/s`**).

### E. Lossless 3-Bit Draft `lm_head` on `R0`
- Switch `--draft-lm-head-bits` from `4 → 3` (100% lossless via exact 6-bit target verification). Because `R0` (`coda + MTP`) is the GPU bottleneck on Ethernet, saving `~3 ms` at `K=1` (`~6 ms` at `K=2`) directly raises cluster tok/s.

---

## 3. Recommended Hardware & Day-1 Flip Checklist

- **Hardware:** Four **USB-C 2.5 GbE (Realtek RTL8156B)** or **1 GbE (Apple/Belkin/AX88179A)** adapters + an unmanaged **5-port 1 GbE (~$25) or 2.5 GbE (~$50) switch**. Real RTT is `~0.8–1.5 ms` total round-trip with zero Thunderbolt bridge routing tables.
- **Day-1 Checklist:**
  1. Configure static IPs `10.10.10.{10..13}/24` on the USB-C Ethernet adapters (optional `mtu 9000`) and verify `< 0.5 ms` ping between adjacent ranks.
  2. Switch `cluster_ctl.sh` to `--wire-mode raw`, `QWEN4_TCP_CONNS=1`, `QWEN4_TCP_QOS=default`, skip `awdl_killer`, and set default `prefill_chunk=512`.
  3. Run a 2-minute sweep over `batch_draft_k ∈ {1, 2, 3}`, `micro_batch_max ∈ {2, 4}`, `draft_lm_head_bits ∈ {3, 4}`, and `prefill_chunk ∈ {256, 512, 1024}`.
  4. Reshard `R0`/`R3` to `8/14/9/9` (verified with `benchmarks/bench_8gb_soak.py`), add tail-only MTP priming (`last 4,096` tokens), and delete the dead Wi-Fi C codec / multi-socket / AWDL code on the Ethernet branch.

---

## 4. Before vs After Summary

| Metric | 2.4 GHz Wi-Fi (`wht665`, `CONNS=4`) | Wired Ethernet (`raw bf16`, `1` socket, `≤ 5 ms`) |
| --- | --- | --- |
| Wire quality loss (`ΔPPL`) | `+0.0093` (`98.05%` top-1) | **`0.0000`** (bit-exact `bf16` activations) |
| Custom C codec / AWDL / 4-socket code | Required (~850 lines + `sudo`) | **Deleted** (plain 1-socket `TCP_NODELAY`) |
| Prefill (`4 × 127k`, `508k` tok) | `~199 tok/s` (`~42 min`, `chunk=128`) | **`~750–1,150 tok/s` (`~7–11 min`, `chunk=512`)** |
| Single-user decode (`conc=1`) | `~7.2–9.6 tok/s` (`K=1`) | **`~18–20 tok/s` (`K=3` / dynamic `K`)** |
| `conc=8` decode (`B=2`, `4 slots`) | `66.16 tok/s` (`K=1`) | **`~81–95+ tok/s` (`K=1..2`, `8/14/9/9`)** |
| `conc=16` decode (`B=4`, `4 slots`) | Radio-choked | **`~115–130+ tok/s`** |
