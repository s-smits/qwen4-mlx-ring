#!/usr/bin/env python3
"""Exact VRAM & wired-memory calculator for distributed Qwen4-35B-A3B-oQ4e-mtp MLX ring clusters.

Models every resident and transient allocation from the actual Qwen4 MLX runtime:
  - Per-stage quantized weights (calibrated to real 4-bit oQ4e shards, or custom --weights-gb)
  - Layer-0 interleaved PLE LRU slab (bf16 rows + int64 index)
  - GDN (linear_attention) recurrent conv + fp32 SSM states (O(1) in context length)
  - QSA (full_attention) KV cache (bf16 / Q8 / Q84 / Q4, step=2048 linear or geometric; layer 39 stays bf16)
  - QSA auxiliary indexer cache (_index_keys bf16 + _index_position_ids int32 + _pooled_index_keys bf16)
    with exact power-of-2 geometric capacity ladder (flags the 131,072 -> 131,073 doubling cliff)
  - Transient Metal prefill/decode workspace (1-layer vs 3-layer eval) + MLX allocator cache
  - Soft MLX cap & macOS iogpu.wired_limit_mb headroom + total physical RAM check

Examples:
  # Current live 4-Air setup (10/14/8/8, R2=4-bit KV, R3=8-bit KV) at 4 x (130,044 + 1,028 = 131,072)
  ./vram_calc.py --conc 4 --prompt 130044 --gen 1028

  # Compare current 10/14/8/8 vs 10/14/8/8 (R3=Q84 or Q4) vs 9/14/9/8 vs 12/14/7/7
  ./vram_calc.py --conc 4 --ctx 131072 --compare

  # Custom arbitrary cluster: 4 nodes with 24/16/8/8 GB RAM and 14/14/6/6 layers
  ./vram_calc.py --split 14/14/6/6 --ram 24,16,8,8 --kv-bits 8,8,8,8 --conc 8 --ctx 65536

  # Solve max context per slot & max concurrency for any setup
  ./vram_calc.py --split 10/14/8/8 --ram 16,16,8,8 --kv-bits 8,8,4,8 --solve-max
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

for _cp in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "src")):
    if _cp not in sys.path:
        sys.path.insert(0, _cp)
try:
    from cluster_config import load_cluster_config
except Exception:
    load_cluster_config = None  # type: ignore[assignment]

# ---------------- Qwen4-35B-A3B-oQ4e-mtp Ground-Truth Constants ---------------- #

NUM_LAYERS = 40
FULL_ATTN_INTERVAL = 4  # Full attention (QSA) at layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
NUM_KV_HEADS = 2
HEAD_DIM = 256
KV_GROUP_SIZE = 64

# QSA auxiliary indexer (always bf16 / int32, NEVER quantized by kv_bits)
INDEXER_HEAD_DIM = 128
INDEXER_COMPRESS_RATIO = 4
INDEXER_STEP = 1024

# GDN recurrent state per linear layer per request
GDN_NUM_K_HEADS = 16
GDN_NUM_V_HEADS = 32
GDN_K_HEAD_DIM = 128
GDN_V_HEAD_DIM = 128
GDN_CONV_KERNEL = 4
GDN_CONV_DIM = GDN_NUM_K_HEADS * GDN_K_HEAD_DIM * 2 + GDN_NUM_V_HEADS * GDN_V_HEAD_DIM  # 8192
GDN_CONV_BYTES = (GDN_CONV_KERNEL - 1) * GDN_CONV_DIM * 2  # 49,152 B (bf16)
GDN_SSM_BYTES = GDN_NUM_V_HEADS * GDN_V_HEAD_DIM * GDN_K_HEAD_DIM * 4  # 2,097,152 B (fp32)
GDN_STATE_BYTES_PER_LAYER_REQ = GDN_CONV_BYTES + GDN_SSM_BYTES  # 2,146,304 B (~2.05 MiB)

# Calibrated oQ4e-mtp shard weight sizes (exact bytes / 1024^2 from rank0..3 safetensors):
#   rank2 (8 layers: 14..21) = 4,006,291,080 B = 3,820.7 MiB (477.6 MiB/layer)
#   rank2 (9 layers: 14..22) = 4,508,451,392 B = 4,299.6 MiB (477.7 MiB/layer)
#   rank3 (8 layers: 22..29) = 4,006,291,080 B = 3,820.7 MiB (477.6 MiB/layer)
#   rank1 (14 layers: 0..13 + embed + Layer-0 PLE proj) = 7,576,500,720 B = 7,225.5 MiB (14*477.6 + 539.1 MiB)
#   rank0 (9 layers + lm_head + MTP) = 5,971,050,856 B = 5,694.4 MiB (9*477.6 + 1,396.0 MiB)
WEIGHT_MB_PER_LAYER = 477.6
PRELUDE_EXTRA_MB = 539.1   # embed_tokens + Layer-0 PLE projection/gating
CODA_EXTRA_MB = 1396.0     # lm_head + MTP layer + norms (excl. 4-bit draft head)
DRAFT_HEAD_4BIT_MB = 272.8 # lossless 4-bit draft lm_head built on Rank 0

# PLE interleaved LRU slab on Prelude rank (row_width=128 bf16 + int64 id map)
PLE_ROW_WIDTH = 128
PLE_BYTES_PER_ROW = PLE_ROW_WIDTH * 2 + 8  # 264 B (~132 MiB @ 524,288 rows)

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

PRESETS: Dict[str, dict] = {
    "live-10-14-8-8": {
        "desc": "Live 4-Air cluster (Topology F: 10/14/8/8, R2=Q4, R3=Q8)",
        "split": [10, 14, 8, 8],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 8],
    },
    "live-10-14-8-8-r3q84": {
        "desc": "4-Air 10/14/8/8 with asymmetric K8/V4 on R3 (saves 256 MiB @ 4x128Ki)",
        "split": [10, 14, 8, 8],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 84],
    },
    "live-10-14-8-8-r3q4": {
        "desc": "4-Air 10/14/8/8 with Q4 KV on both 8 GB Airs (R2=Q4, R3=Q4)",
        "split": [10, 14, 8, 8],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 4],
    },
    "balanced-10-12-9-9-q84": {
        "desc": "Wi-Fi default 10/12/9/9 (R2=9L Q4, R3=9L K8/V4; 2 QSA/8G Air, 5.46/5.71 GiB @ 4x128Ki)",
        "split": [10, 12, 9, 9],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 84],
    },
    "ethernet-9-13-9-9-q84": {
        "desc": "Ethernet Pareto A default 9/13/9/9 (R0/R1 balanced within 0.4 ms; 5.46/5.71 GiB @ 4x128Ki, 128.3+ tok/s)",
        "split": [9, 13, 9, 9],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 84],
    },
    "ethernet-9-12-10-9-q84": {
        "desc": "Ethernet Pareto B 9/12/10/9 (peak prefill 482 tok/s + 128.3 tok/s dec; tight 5.93 GiB on 8G R2 @ 4x128Ki)",
        "split": [9, 12, 10, 9],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 84],
    },
    "ethernet-8-12-10-10-q84": {
        "desc": "Ethernet equalized 8/12/10/10 (134-138 tok/s; 3 QSA on R3 -> cap <=4x64k on 8G or use 4x16G)",
        "split": [8, 12, 10, 10],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 84],
    },
    "balanced-10-12-9-9-q4": {
        "desc": "4-Air balanced 10/12/9/9 (R2=9L Q4, R3=9L Q4; 2 QSA/8G Air, 5.38/6.00 GiB @ 4x128Ki)",
        "split": [10, 12, 9, 9],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 4],
    },
    "topo-f-9-14-9-8": {
        "desc": "4-Air 9/14/9/8 reshard (R2=9 layers Q4, R3=8 layers Q8)",
        "split": [9, 14, 9, 8],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 8],
    },
    "safe-12-14-7-7": {
        "desc": "4-Air 12/14/7/7 (lighter 8 GB stages for 8x128Ki or higher headroom)",
        "split": [12, 14, 7, 7],
        "ram_gb": [16, 16, 8, 8],
        "kv_bits": [8, 8, 4, 8],
    },
    "all16-10-10-10-10": {
        "desc": "Four 16 GB Macs balanced 10/10/10/10 (all Q8 KV)",
        "split": [10, 10, 10, 10],
        "ram_gb": [16, 16, 16, 16],
        "kv_bits": [8, 8, 8, 8],
    },
}


def is_full_attn(layer_idx: int) -> bool:
    return (layer_idx + 1) % FULL_ATTN_INTERVAL == 0


def should_quantize_kv(layer_idx: int, num_layers: int = NUM_LAYERS) -> bool:
    if num_layers <= 2:
        return True
    return layer_idx < num_layers - 1


def kv_bytes_per_token(bits: int) -> int:
    """Exact K+V bytes per token per QSA layer for group_size=64 affine quantization."""
    # Scales + biases per K or V: NUM_KV_HEADS * (HEAD_DIM // KV_GROUP_SIZE) * 2 (scale+bias) * 2 (bf16) = 32 B
    aux_per_tensor = NUM_KV_HEADS * (HEAD_DIM // KV_GROUP_SIZE) * 2 * 2  # 32 B
    if bits in (0, 16):
        return 2 * NUM_KV_HEADS * HEAD_DIM * 2  # 2048 B
    if bits == 8:
        return 2 * (NUM_KV_HEADS * HEAD_DIM * 1 + aux_per_tensor)  # 1088 B
    if bits == 4:
        return 2 * (NUM_KV_HEADS * HEAD_DIM // 2 + aux_per_tensor)  # 576 B
    if bits == 84:
        k_b = NUM_KV_HEADS * HEAD_DIM * 1 + aux_per_tensor       # 544 B
        v_b = NUM_KV_HEADS * HEAD_DIM // 2 + aux_per_tensor      # 288 B
        return k_b + v_b                                          # 832 B
    raise ValueError(f"Unsupported kv_bits={bits}; expected one of 0, 4, 8, 16, 84")


def kv_allocated_capacity(tokens: int, step: int = 2048, geometric: bool = False) -> int:
    if tokens <= 0:
        return 0
    if not geometric:
        return ((tokens + step - 1) // step) * step
    cap = step
    while cap < tokens:
        cap *= 2
    return cap


def indexer_allocated_capacity(tokens: int, step: int = INDEXER_STEP, geometric: bool = True) -> int:
    """Exact _QSAIndexerCache._growth_capacity ladder: 1024 -> 2048 -> ... -> 131072 -> 262144."""
    if tokens <= 0:
        return 0
    if not geometric:
        return ((tokens + step - 1) // step) * step
    cap = step
    while cap < tokens:
        cap *= 2
    return cap


def indexer_bytes_for_tokens(tokens: int, geometric: bool = False) -> Tuple[int, int]:
    """Return (total_bytes, allocated_capacity) for one QSA layer's auxiliary indexer state."""
    step = INDEXER_STEP if geometric else 2048
    cap = indexer_allocated_capacity(tokens, step, geometric=geometric)
    # _index_keys: [1, cap, 128] bf16 (256 B/tok)
    # _index_position_ids: [1, cap] int32 (4 B/tok)
    idx_keys_bytes = cap * INDEXER_HEAD_DIM * 2
    idx_pos_bytes = cap * 4
    # _pooled_index_keys: [1, pooled_cap, 128] bf16; grows on block_step = step // 4
    blocks = tokens // INDEXER_COMPRESS_RATIO
    block_step = max(1, step // INDEXER_COMPRESS_RATIO)
    pooled_cap = indexer_allocated_capacity(blocks, block_step, geometric=geometric) if blocks > 0 else 0
    pooled_bytes = pooled_cap * INDEXER_HEAD_DIM * 2
    return idx_keys_bytes + idx_pos_bytes + pooled_bytes, cap


def default_caps_mib(ram_gb: int, os_reserve_gb: Optional[float] = None) -> Tuple[float, float, float]:
    """Return (mlx_soft_cap_mib, wired_limit_mib, mlx_cache_mib) matching worker.py/coordinator.py.

    Default OS reserve = 2.0 GiB (2,048 MiB -> 25% on 8 GB, 12.5% on 16 GB):
      - 8 GB  -> 6,144 MiB (6.00 GiB) wired cap, 5,888 MiB (5.75 GiB) soft target, 128 MiB cache
      - 16 GB -> 14,336 MiB (14.00 GiB) wired cap, 13,824 MiB (13.50 GiB) soft target, 512 MiB cache
    """
    reserve_mib = (os_reserve_gb if os_reserve_gb is not None else 2.0) * 1024.0
    wired_cap = max(2048.0, ram_gb * 1024.0 - reserve_mib)
    if ram_gb <= 8:
        mlx_cap = max(1536.0, wired_cap - 256.0)
        cache_mib = 128.0
    else:
        mlx_cap = max(2048.0, wired_cap - 512.0)
        cache_mib = 512.0
    return mlx_cap, wired_cap, cache_mib


def build_topology_f_layers(split: List[int]) -> List[List[int]]:
    """Map Topology F split [r0_coda, r1_prelude, r2_mid, r3_mid] -> exact layer ID lists.

    In Topology F:
      Rank 1 owns layers [0 .. r1-1]
      Rank 2 owns layers [r1 .. r1+r2-1]
      Rank 3 owns layers [r1+r2 .. r1+r2+r3-1]
      Rank 0 owns coda layers [r1+r2+r3 .. total-1] (+ MTP full-attn layer)
    Supports arbitrary N >= 2 ranks (Rank 0 = coda+head+MTP, Rank 1 = prelude+PLE, Ranks 2..N-1 = middle).
    """
    if len(split) < 2:
        raise ValueError("Need at least 2 ranks in --split")
    total = sum(split)
    if total != NUM_LAYERS:
        # Still allow arbitrary total layer counts for what-if modeling!
        pass
    out: List[List[int]] = [[] for _ in split]
    cursor = 0
    for r in range(1, len(split)):
        n = split[r]
        out[r] = list(range(cursor, cursor + n))
        cursor += n
    out[0] = list(range(cursor, cursor + split[0]))
    return out


def transient_workspace_mib(chunk: int, per_layer_eval: bool = True, has_head: bool = False) -> float:
    """Estimated transient Metal activation/MoE scratch during prefill (calibrated to live M1 Airs)."""
    # Measured: chunk=128 with per-layer mx.eval uses ~95-140 MiB peak transient on 8-layer stage;
    # without per-layer eval (3 consecutive unevaluated GDN+MoE layers) spikes to ~360-520 MiB.
    base_per_layer = 42.0 + 0.65 * chunk  # ~125 MiB @ chunk=128, ~375 MiB @ chunk=512
    mult = 1.0 if per_layer_eval else 3.0
    head_extra = 64.0 if has_head else 0.0
    return base_per_layer * mult + head_extra


@dataclass
class RankEstimate:
    rank: int
    role: str
    ram_gb: int
    layer_count: int
    gdn_layers: int
    qsa_layers: int
    qsa_bf16_layers: int
    has_mtp: bool
    kv_bits: int
    weights_gib: float
    ple_gib: float
    gdn_gib: float
    kv_gib: float
    indexer_gib: float
    prefix_cache_gib: float
    cache_and_scratch_gib: float
    mlx_peak_gib: float
    mlx_cap_gib: float
    wired_cap_gib: float
    headroom_mlx_gib: float
    headroom_wired_gib: float
    est_os_wired_gib: float
    est_total_wired_gib: float
    kv_cap_tokens: int
    indexer_cap_tokens: int
    status: str  # OK / TIGHT / OOM


def estimate_cluster(
    split: List[int],
    ram_gb: List[int],
    kv_bits: List[int],
    conc: int,
    ctx_tokens: int,
    *,
    chunk: int = 128,
    ple_rows: int = 524288,
    prefix_slots: int = 0,
    prefix_len: int = 0,
    draft_head_bits: int = 4,
    kv_step: int = 2048,
    kv_geometric: bool = False,
    indexer_geometric: bool = False,
    per_layer_eval: bool = True,
    os_wired_gb: Optional[List[float]] = None,
    os_reserve_gb: Optional[float] = None,
    weights_override_gb: Optional[List[Optional[float]]] = None,
) -> List[RankEstimate]:
    n_ranks = len(split)
    total_layers = sum(split)
    layer_lists = build_topology_f_layers(split)
    kv_cap = kv_allocated_capacity(ctx_tokens, step=kv_step, geometric=kv_geometric)
    idx_bytes_one, idx_cap = indexer_bytes_for_tokens(ctx_tokens, geometric=indexer_geometric)

    prefix_kv_cap = kv_allocated_capacity(prefix_len, step=kv_step, geometric=kv_geometric) if prefix_slots > 0 and prefix_len > 0 else 0
    prefix_idx_bytes, _ = indexer_bytes_for_tokens(prefix_len, geometric=indexer_geometric) if prefix_slots > 0 and prefix_len > 0 else (0, 0)

    estimates: List[RankEstimate] = []
    for r in range(n_ranks):
        lids = layer_lists[r]
        qsa_lids = [i for i in lids if is_full_attn(i)]
        gdn_count = len(lids) - len(qsa_lids)
        has_mtp = r == 0
        has_ple = r == 1

        # Static weights
        if weights_override_gb and weights_override_gb[r] is not None:
            weights_mb = float(weights_override_gb[r]) * 1024.0
        else:
            weights_mb = len(lids) * WEIGHT_MB_PER_LAYER
            if r == 0:
                weights_mb += CODA_EXTRA_MB + (DRAFT_HEAD_4BIT_MB if draft_head_bits == 4 else 0.0)
            elif r == 1:
                weights_mb += PRELUDE_EXTRA_MB

        ple_bytes = (ple_rows * PLE_BYTES_PER_ROW) if has_ple else 0
        gdn_bytes = gdn_count * conc * GDN_STATE_BYTES_PER_LAYER_REQ

        # QSA KV + Indexer across this rank's full-attention layers (+ MTP on Rank 0)
        kv_bytes_total = 0
        idx_bytes_total = 0
        prefix_bytes_total = 0
        bf16_qsa = 0
        bits = kv_bits[r]

        for li in qsa_lids:
            eff_bits = bits if (bits in (4, 8, 84) and should_quantize_kv(li, total_layers)) else 16
            if eff_bits in (0, 16):
                bf16_qsa += 1
            bpt = kv_bytes_per_token(eff_bits)
            kv_bytes_total += conc * kv_cap * bpt
            idx_bytes_total += conc * idx_bytes_one
            if prefix_slots > 0 and prefix_len > 0:
                prefix_bytes_total += prefix_slots * (prefix_kv_cap * bpt + prefix_idx_bytes)

        if has_mtp:
            mtp_bits = 8 if bits > 0 else 16
            mtp_bpt = kv_bytes_per_token(mtp_bits)
            kv_bytes_total += conc * kv_cap * mtp_bpt
            idx_bytes_total += conc * idx_bytes_one
            if prefix_slots > 0 and prefix_len > 0:
                prefix_bytes_total += prefix_slots * (prefix_kv_cap * mtp_bpt + prefix_idx_bytes)

        # Prefix cache also keeps GDN recurrent states per cached prefix
        if prefix_slots > 0 and prefix_len > 0:
            prefix_bytes_total += prefix_slots * gdn_count * GDN_STATE_BYTES_PER_LAYER_REQ

        mlx_cap_mib, wired_cap_mib, mlx_cache_mib = default_caps_mib(ram_gb[r], os_reserve_gb=os_reserve_gb)
        scratch_mib = transient_workspace_mib(chunk, per_layer_eval=per_layer_eval, has_head=(r == 0))

        mlx_peak_bytes = (
            int(weights_mb * MIB)
            + ple_bytes
            + gdn_bytes
            + kv_bytes_total
            + idx_bytes_total
            + prefix_bytes_total
            + int((mlx_cache_mib + scratch_mib) * MIB)
        )
        mlx_peak_gib = mlx_peak_bytes / GIB
        mlx_cap_gib = mlx_cap_mib / 1024.0
        wired_cap_gib = wired_cap_mib / 1024.0
        headroom_mlx = mlx_cap_gib - mlx_peak_gib
        headroom_wired = wired_cap_gib - mlx_peak_gib

        default_os_w = 1.65 if ram_gb[r] <= 8 else 2.60
        os_w = os_wired_gb[r] if (os_wired_gb and r < len(os_wired_gb)) else default_os_w
        est_total_wired = mlx_peak_gib + os_w

        if headroom_wired < 0.0:
            status = "OOM"
        elif headroom_mlx < 0.15:
            status = "TIGHT"
        else:
            status = "OK"

        role = "Coda+Head+MTP" if r == 0 else ("Prelude+PLE" if r == 1 else f"Middle-{r}")
        estimates.append(
            RankEstimate(
                rank=r,
                role=role,
                ram_gb=ram_gb[r],
                layer_count=len(lids),
                gdn_layers=gdn_count,
                qsa_layers=len(qsa_lids) + (1 if has_mtp else 0),
                qsa_bf16_layers=bf16_qsa,
                has_mtp=has_mtp,
                kv_bits=bits,
                weights_gib=round(weights_mb / 1024.0, 3),
                ple_gib=round(ple_bytes / GIB, 3),
                gdn_gib=round(gdn_bytes / GIB, 3),
                kv_gib=round(kv_bytes_total / GIB, 3),
                indexer_gib=round(idx_bytes_total / GIB, 3),
                prefix_cache_gib=round(prefix_bytes_total / GIB, 3),
                cache_and_scratch_gib=round((mlx_cache_mib + scratch_mib) / 1024.0, 3),
                mlx_peak_gib=round(mlx_peak_gib, 3),
                mlx_cap_gib=round(mlx_cap_gib, 3),
                wired_cap_gib=round(wired_cap_gib, 3),
                headroom_mlx_gib=round(headroom_mlx, 3),
                headroom_wired_gib=round(headroom_wired, 3),
                est_os_wired_gib=round(os_w, 2),
                est_total_wired_gib=round(est_total_wired, 3),
                kv_cap_tokens=kv_cap,
                indexer_cap_tokens=idx_cap,
                status=status,
            )
        )
    return estimates


def solve_max_context(
    split: List[int],
    ram_gb: List[int],
    kv_bits: List[int],
    conc: int,
    *,
    use_wired_cap: bool = False,
    **kwargs,
) -> Tuple[int, int]:
    """Binary-search max context per slot (tokens) such that every rank fits its cap.

    Returns (max_ctx_tokens, bottleneck_rank).
    """
    lo, hi = 0, 1_048_576
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        ests = estimate_cluster(split, ram_gb, kv_bits, conc, mid, **kwargs)
        ok = all((e.headroom_wired_gib >= 0.0 if use_wired_cap else e.headroom_mlx_gib >= 0.0) for e in ests)
        if ok:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    ests_at_best = estimate_cluster(split, ram_gb, kv_bits, conc, best + 1, **kwargs)
    bneck = min(ests_at_best, key=lambda e: e.headroom_wired_gib if use_wired_cap else e.headroom_mlx_gib).rank
    return best, bneck


def print_table(
    title: str,
    ests: List[RankEstimate],
    conc: int,
    ctx_tokens: int,
    prompt_tokens: Optional[int] = None,
    gen_tokens: Optional[int] = None,
) -> None:
    tot_tokens = conc * ctx_tokens
    print(f"\n=== {title} ===")
    if prompt_tokens is not None and gen_tokens is not None:
        print(
            f"Workload: conc={conc} x ({prompt_tokens:,} prompt + {gen_tokens:,} gen = {ctx_tokens:,} tok/slot) "
            f"| total active={tot_tokens:,} tok"
        )
    else:
        print(f"Workload: conc={conc} x {ctx_tokens:,} tok/slot | total active={tot_tokens:,} tok")

    e0 = ests[0]
    cliff_note = ""
    if ctx_tokens > 0 and e0.indexer_cap_tokens > ctx_tokens:
        slack = e0.indexer_cap_tokens - ctx_tokens
        if slack > 32768:
            cliff_note = f"  [WARN: indexer doubled to {e0.indexer_cap_tokens:,}!]"
    elif ctx_tokens == e0.indexer_cap_tokens and ctx_tokens >= 65536:
        cliff_note = f"  [EXACT power-of-2 sweet spot! +1 tok doubles indexer -> {e0.indexer_cap_tokens * 2:,}]"
    print(f"Alloc caps: KV={e0.kv_cap_tokens:,} tok | QSA Indexer={e0.indexer_cap_tokens:,} tok{cliff_note}")
    print()

    hdr = (
        f"{'Rank':<4} {'Role':<13} {'RAM':>4} {'L(QSA)':>7} {'KVb':>4} "
        f"{'Wgt':>5} {'PLE':>5} {'GDN':>5} {'KV':>5} {'Idx':>5} {'Scr':>5} | "
        f"{'Peak':>5} {'Cap':>5} {'Wired':>5} {'Margin':>7} {'Status':<6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for e in ests:
        qsa_str = f"{e.layer_count}({e.qsa_layers})"
        kv_str = f"Q{e.kv_bits}" if e.kv_bits not in (0, 16) else "bf16"
        margin_s = f"{e.headroom_mlx_gib:+.2f}G"
        print(
            f"R{e.rank:<3} {e.role:<13} {e.ram_gb:>3}G {qsa_str:>7} {kv_str:>4} "
            f"{e.weights_gib:>5.2f} {e.ple_gib:>5.2f} {e.gdn_gib:>5.2f} {e.kv_gib:>5.2f} {e.indexer_gib:>5.2f} {e.cache_and_scratch_gib:>5.2f} | "
            f"{e.mlx_peak_gib:>5.2f} {e.mlx_cap_gib:>5.2f} {e.wired_cap_gib:>5.2f} {margin_s:>7} {e.status:<6}"
        )

    bneck = min(ests, key=lambda e: e.headroom_mlx_gib)
    overall = "FAIL (OOM)" if any(e.status == "OOM" for e in ests) else (
        "TIGHT (borderline MLX cap)" if any(e.status == "TIGHT" for e in ests) else "PASS"
    )
    print(
        f"\nVerdict: {overall} | Bottleneck: R{bneck.rank} ({bneck.role}, {bneck.ram_gb}G) "
        f"peak={bneck.mlx_peak_gib:.2f} GiB vs MLX cap {bneck.mlx_cap_gib:.2f} GiB "
        f"(wired cap {bneck.wired_cap_gib:.2f} GiB, margin vs wired={bneck.headroom_wired_gib:+.2f} GiB)"
    )


def parse_csv_ints(val: str) -> List[int]:
    return [int(x.strip()) for x in val.replace("/", ",").split(",") if x.strip()]


def parse_csv_floats(val: str) -> List[float]:
    return [float(x.strip()) for x in val.replace("/", ",").split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reusable VRAM & wired-memory calculator for Qwen4 distributed MLX ring setups.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--profile", type=str, default=None, help="Load split/RAM/KV/chunk/PLE directly from configs/<profile>.json (wifi | ethernet).")
    ap.add_argument("--config", type=str, default=None, help="Load split/RAM/KV/chunk/PLE directly from an explicit JSON profile config.")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="balanced-10-12-9-9-q84", help="Named cluster preset.")
    ap.add_argument("--split", type=str, default=None, help="Topology F layer split R0/R1/R2/R3 (e.g. 10/12/9/9 or 9/13/9/9).")
    ap.add_argument("--ram", type=str, default=None, help="Node RAM in GiB per rank (e.g. 16,16,8,8).")
    ap.add_argument("--kv-bits", type=str, default=None, help="KV bits per rank (0/16=bf16, 8, 84=K8/V4, 4), e.g. 8,8,4,84.")
    ap.add_argument("--weights-gb", type=str, default=None, help="Optional exact weight shard sizes in GiB per rank (e.g. 6.0,7.1,3.7,3.7).")
    ap.add_argument("--conc", type=int, default=4, help="Concurrent active requests (default: 4).")
    ap.add_argument("--ctx", type=int, default=None, help="Total context tokens per slot (prompt + gen). Overrides --prompt/--gen.")
    ap.add_argument("--prompt", type=int, default=130044, help="Prompt tokens per slot (default: 130,044 = 131,072 - 1,028).")
    ap.add_argument("--gen", type=int, default=1028, help="Generated tokens per slot (default: 1,028).")
    ap.add_argument("--chunk", type=int, default=None, help="Prefill chunk size (default: from --profile or 128).")
    ap.add_argument("--ple-rows", type=int, default=None, help="PLE LRU slab rows on Rank 1 (default: from --profile or 524,288).")
    ap.add_argument("--prefix-slots", type=int, default=0, help="Extra cached prefix slots held alongside active requests.")
    ap.add_argument("--prefix-len", type=int, default=0, help="Average tokens per cached prefix slot.")
    ap.add_argument("--no-per-layer-eval", action="store_true", help="Model legacy 3-layer unevaluated Metal graph spike.")
    ap.add_argument("--geometric-indexer", action="store_true", help="Model legacy power-of-2 QSA indexer doubling (131,073 -> 262,144 cliff).")
    ap.add_argument("--linear-indexer", action="store_true", help="(Default) Linear step=2048 QSA indexer growth.")
    ap.add_argument("--os-reserve-gb", type=float, default=None, help="Override OS RAM reserve (GiB) used to derive wired cap.")
    ap.add_argument("--compare", action="store_true", help="Compare all built-in presets side by side for this workload.")
    ap.add_argument("--solve-max", action="store_true", help="Solve max context per slot for conc=1,2,4,8,12,16 on this setup.")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of formatted tables.")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    cfg = None
    if args.profile or args.config:
        if load_cluster_config is None:
            sys.exit("Error: cluster_config module not found; cannot load --profile/--config")
        cfg = load_cluster_config(profile=args.profile, config_path=args.config, activate=False)
        p = {
            "desc": f"Profile '{cfg.profile}' ({cfg.source_path.name}): {cfg.sharding.split_label}",
            "split": list(cfg.sharding.split),
            "ram_gb": [int(x) for x in cfg.sharding.ram_gb],
            "kv_bits": list(cfg.sharding.kv_bits),
        }
    eff_chunk = args.chunk if args.chunk is not None else (cfg.pipeline.prefill_chunk if cfg is not None else 128)
    eff_ple_rows = args.ple_rows if args.ple_rows is not None else (cfg.model.ple_cache_rows if cfg is not None else 524288)
    eff_os_res = args.os_reserve_gb if args.os_reserve_gb is not None else ((cfg.model.os_reserve_mb / 1024.0) if cfg is not None else None)
    split = parse_csv_ints(args.split) if args.split else list(p["split"])
    ram_gb = parse_csv_ints(args.ram) if args.ram else list(p["ram_gb"])
    kv_bits = parse_csv_ints(args.kv_bits) if args.kv_bits else list(p["kv_bits"])
    if len(ram_gb) == 1:
        ram_gb = ram_gb * len(split)
    if len(kv_bits) == 1:
        kv_bits = kv_bits * len(split)
    if not (len(split) == len(ram_gb) == len(kv_bits)):
        sys.exit(f"Error: rank count mismatch: split={len(split)}, ram={len(ram_gb)}, kv_bits={len(kv_bits)}")

    weights_override: Optional[List[Optional[float]]] = None
    if args.weights_gb:
        vals = parse_csv_floats(args.weights_gb)
        if len(vals) != len(split):
            sys.exit(f"Error: --weights-gb length ({len(vals)}) != rank count ({len(split)})")
        weights_override = list(vals)

    ctx_tokens = args.ctx if args.ctx is not None else (args.prompt + args.gen)
    prompt_tok = None if args.ctx is not None else args.prompt
    gen_tok = None if args.ctx is not None else args.gen

    common_kw = dict(
        chunk=eff_chunk,
        ple_rows=eff_ple_rows,
        prefix_slots=args.prefix_slots,
        prefix_len=args.prefix_len,
        per_layer_eval=not args.no_per_layer_eval,
        indexer_geometric=bool(args.geometric_indexer) and not bool(args.linear_indexer),
        os_reserve_gb=eff_os_res,
        weights_override_gb=weights_override,
    )

    if args.compare:
        rows = []
        for name, cfg in PRESETS.items():
            ests = estimate_cluster(cfg["split"], cfg["ram_gb"], cfg["kv_bits"], args.conc, ctx_tokens, **common_kw)
            bneck = min(ests, key=lambda e: e.headroom_mlx_gib)
            max_soft, _ = solve_max_context(cfg["split"], cfg["ram_gb"], cfg["kv_bits"], args.conc, use_wired_cap=False, **common_kw)
            max_wired, _ = solve_max_context(cfg["split"], cfg["ram_gb"], cfg["kv_bits"], args.conc, use_wired_cap=True, **common_kw)
            rows.append((name, cfg, ests, bneck, max_soft, max_wired))
        if args.json:
            print(json.dumps({
                "conc": args.conc,
                "ctx_tokens": ctx_tokens,
                "presets": {
                    n: {
                        "split": c["split"],
                        "kv_bits": c["kv_bits"],
                        "bottleneck_rank": b.rank,
                        "bottleneck_peak_gib": b.mlx_peak_gib,
                        "margin_mlx_gib": b.headroom_mlx_gib,
                        "margin_wired_gib": b.headroom_wired_gib,
                        "max_ctx_soft": ms,
                        "max_ctx_wired": mw,
                        "status": b.status,
                    }
                    for n, c, _, b, ms, mw in rows
                },
            }, indent=2))
            return
        print(f"\n=== PRESET COMPARISON @ conc={args.conc} x {ctx_tokens:,} tok/slot ({args.conc * ctx_tokens:,} total) ===")
        hdr = f"{'Preset':<22} {'Split':<11} {'KV':<11} {'Bneck':<5} {'Peak':>6} {'MLX Cap':>7} {'Wired':>6} {'Margin(W)':>9} {'MaxCtx(Soft/Wired)':>20} {'Status':<6}"
        print(hdr)
        print("-" * len(hdr))
        for name, cfg, _, b, ms, mw in rows:
            sp = "/".join(str(x) for x in cfg["split"])
            kv = ",".join(str(x) for x in cfg["kv_bits"])
            print(
                f"{name:<22} {sp:<11} {kv:<11} R{b.rank:<4} {b.mlx_peak_gib:>5.2f}G {b.mlx_cap_gib:>6.2f}G "
                f"{b.wired_cap_gib:>5.2f}G {b.headroom_wired_gib:>+8.2f}G {ms:>9,}/{mw:<9,} {b.status:<6}"
            )
        return

    ests = estimate_cluster(split, ram_gb, kv_bits, args.conc, ctx_tokens, **common_kw)

    if args.json:
        out = {
            "split": split,
            "ram_gb": ram_gb,
            "kv_bits": kv_bits,
            "conc": args.conc,
            "ctx_tokens": ctx_tokens,
            "ranks": [asdict(e) for e in ests],
        }
        if args.solve_max:
            out["max_context_by_conc"] = {}
            for c in (1, 2, 4, 8, 12, 16):
                ms, bs = solve_max_context(split, ram_gb, kv_bits, c, use_wired_cap=False, **common_kw)
                mw, bw = solve_max_context(split, ram_gb, kv_bits, c, use_wired_cap=True, **common_kw)
                out["max_context_by_conc"][str(c)] = {
                    "soft_cap_tokens": ms, "soft_bottleneck_rank": bs,
                    "wired_cap_tokens": mw, "wired_bottleneck_rank": bw,
                }
        print(json.dumps(out, indent=2))
        return

    label = f"profile:{cfg.profile}" if cfg is not None else args.preset
    title = (
        f"Custom ({'/'.join(map(str, split))} | RAM={','.join(map(str, ram_gb))}G | KV={','.join(map(str, kv_bits))})"
        if (args.split or args.ram or args.kv_bits)
        else f"{label}: {p['desc']}"
    )
    print_table(title, ests, args.conc, ctx_tokens, prompt_tok, gen_tok)

    if args.solve_max:
        print("\n=== MAX CONTEXT SOLVER (per slot) ===")
        print(f"{'Conc':>4} | {'Max Ctx (MLX Soft Cap)':>24} {'Bneck':>6} | {'Max Ctx (Wired Cap)':>22} {'Bneck':>6} | {'Total Active (Wired)':>20}")
        print("-" * 92)
        for c in (1, 2, 4, 8, 12, 16):
            ms, bs = solve_max_context(split, ram_gb, kv_bits, c, use_wired_cap=False, **common_kw)
            mw, bw = solve_max_context(split, ram_gb, kv_bits, c, use_wired_cap=True, **common_kw)
            print(f"{c:>4} | {ms:>20,} tok    R{bs:<4} | {mw:>18,} tok    R{bw:<4} | {c * mw:>16,} tok")


if __name__ == "__main__":
    main()
