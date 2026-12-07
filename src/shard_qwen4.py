#!/usr/bin/env python3
"""Shard Qwen4-35B-A3B-oQ4e-mtp cleanly across 4 Apple Silicon Macs with SSD-mmap PLE.

Supports two topologies (plus custom layer splits via `--custom-split`):

Topology F (DEFAULT — Decoupled Head/MTP, 10/14/8/8 for 16/16/8/8 GB RAM):
  Rank 0 (16 GB): Coda layers 30..39 (10L) + embed copy + mixer + lm_head + MTP (~5.9 GiB)
  Rank 1 (16 GB): Prelude embed + layers 0..13 (14L, ~6.8 GiB) + SSD PLE (11.92 GiB)
  Rank 2 ( 8 GB): layers 14..21 (8L, 2 QSA, ~3.73 GiB)
  Rank 3 ( 8 GB): layers 22..29 (8L, 2 QSA, ~3.73 GiB)

Topology A (Co-located Prelude + Coda on Rank 0):
  Rank 0 (16 GB): Prelude 0..2 + Coda 27..39 (16L) + embed + mixer + lm_head + MTP + SSD PLE
  Rank 1 ( 8 GB): layers  3..10 (8L, ~3.73 GiB)
  Rank 2 ( 8 GB): layers 11..18 (8L, ~3.73 GiB)
  Rank 3 (16 GB): layers 19..26 (8L, ~3.73 GiB)

Drops vision_tower (0.83 GiB). Streams safetensors sequentially via raw byte-range copy (<2 GiB peak RAM),
computes checkpoint-wide RMSNorm centering across all 40 layers, and optionally materializes an interleaved
single-page-fault PLE store (`--ple-interleaved`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
_VENDOR_DIR = Path(os.environ.get("QWEN4_VENDOR_DIR", str(_REPO_ROOT / "vendor")))
for _p in (str(_SRC_DIR), str(_VENDOR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cluster_config import load_cluster_config  # noqa: E402

METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "qwen4_detector.py",
)

NUM_LAYERS = 40


def build_stage_specs(topology: str, custom_split: Optional[str] = None) -> Dict[int, dict]:
    topo = topology.upper()
    if topo == "A":
        if custom_split:
            n_pre, n_r1, n_r2, n_r3, n_coda = [int(x) for x in custom_split.split(",")]
            if n_pre + n_r1 + n_r2 + n_r3 + n_coda != NUM_LAYERS:
                raise ValueError(f"Custom A split must sum to {NUM_LAYERS}: {custom_split}")
        else:
            n_pre, n_r1, n_r2, n_r3, n_coda = 3, 8, 8, 8, 13
        c0 = 0
        pre = list(range(c0, c0 + n_pre)); c0 += n_pre
        r1 = list(range(c0, c0 + n_r1)); c0 += n_r1
        r2 = list(range(c0, c0 + n_r2)); c0 += n_r2
        r3 = list(range(c0, c0 + n_r3)); c0 += n_r3
        coda = list(range(c0, c0 + n_coda))
        return {
            0: {
                "topology": "A",
                "prelude": pre,
                "coda": coda,
                "has_embed": True,
                "has_head": True,
                "has_mtp": True,
                "has_ple": True,
            },
            1: {"topology": "A", "layers": r1, "has_embed": False, "has_ple": False},
            2: {"topology": "A", "layers": r2, "has_embed": False, "has_ple": False},
            3: {"topology": "A", "layers": r3, "has_embed": False, "has_ple": False},
        }
    if topo == "F":
        if custom_split:
            n_r0_coda, n_r1, n_r2, n_r3 = [int(x) for x in custom_split.split(",")]
            if n_r0_coda + n_r1 + n_r2 + n_r3 != NUM_LAYERS:
                raise ValueError(f"Custom F split must sum to {NUM_LAYERS}: {custom_split}")
        else:
            n_r0_coda, n_r1, n_r2, n_r3 = 10, 14, 8, 8
        c0 = 0
        r1 = list(range(c0, c0 + n_r1)); c0 += n_r1
        r2 = list(range(c0, c0 + n_r2)); c0 += n_r2
        r3 = list(range(c0, c0 + n_r3)); c0 += n_r3
        coda = list(range(c0, c0 + n_r0_coda))
        return {
            0: {
                "topology": "F",
                "prelude": [],
                "coda": coda,
                "has_embed": True,   # shared by MTP on Rank 0
                "has_head": True,
                "has_mtp": True,
                "has_ple": False,
            },
            1: {
                "topology": "F",
                "layers": r1,
                "has_embed": True,   # Prelude embed + layers 0..n_r1-1 + SSD PLE
                "has_ple": True,
            },
            2: {"topology": "F", "layers": r2, "has_embed": False, "has_ple": False},
            3: {"topology": "F", "layers": r3, "has_embed": False, "has_ple": False},
        }
    raise ValueError(f"Unsupported topology: {topology} (expected A or F)")


def read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def detect_rmsnorm_ones_centered(
    src_dir: Path,
    weight_map: Dict[str, str],
    headers: Dict[str, Tuple[dict, int]],
) -> Tuple[bool, float, float]:
    """Check checkpoint-wide RMSNorm centering across all 40 layers (matches qwen4_exp.py)."""
    means: List[float] = []
    for li in range(NUM_LAYERS):
        key = f"language_model.model.layers.{li}.attn_hyper_connection.hc_norm.weight"
        fn = weight_map.get(key)
        if not fn:
            continue
        hdr, data_base = headers[fn]
        meta = hdr[key]
        s, e = meta["data_offsets"]
        dtype = meta["dtype"]
        with (src_dir / fn).open("rb") as f:
            f.seek(data_base + s)
            raw = f.read(e - s)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            vals = (u16 << 16).view(np.float32)
        elif dtype == "F16":
            vals = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dtype == "F32":
            vals = np.frombuffer(raw, dtype=np.float32)
        else:
            continue
        means.append(float(np.mean(vals)))
    if len(means) < 8:
        return False, 0.0, 0.0
    arr = np.array(means, dtype=np.float32)
    med = float(np.median(arr))
    vote = float(np.mean(arr > 0.5))
    ones_centered = vote >= 0.9 and (0.75 <= med <= 1.5)
    return ones_centered, med, vote


def write_safetensors_stream(
    out_path: Path,
    entries: List[Tuple[str, Path, int, int, str, List[int]]],
) -> int:
    """Write a safetensors file by streaming raw tensor bytes directly from source files (zero RAM bloat)."""
    header: Dict[str, dict] = {}
    cursor = 0
    for key, _src_path, _src_off, nbytes, dtype, shape in entries:
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    handles: Dict[Path, object] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    buf_size = 8 * 1024 * 1024
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_bytes)))
            out_f.write(hdr_bytes)
            for _key, src_path, src_off, nbytes, _dtype, _shape in entries:
                src_f = handles.get(src_path)
                if src_f is None:
                    src_f = src_path.open("rb")
                    handles[src_path] = src_f
                src_f.seek(src_off)
                rem = nbytes
                while rem > 0:
                    chunk = src_f.read(min(rem, buf_size))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {src_path}")
                    out_f.write(chunk)
                    rem -= len(chunk)
        tmp_path.replace(out_path)
    finally:
        for h in handles.values():
            h.close()
    return 8 + len(hdr_bytes) + cursor


def classify_tensor(key: str, stage_specs: Dict[int, dict]) -> List[str]:
    """Return list of target buckets (may return >1 for shared embed_tokens in Topology F)."""
    if key.startswith("vision_tower."):
        return []
    if ".ngram_embedding." in key:
        return ["ple"]
    if key.startswith("mtp."):
        return ["rank0"]
    if ".layers." in key:
        li = int(key.split(".layers.")[1].split(".")[0])
        if li in stage_specs[0]["prelude"] or li in stage_specs[0]["coda"]:
            return ["rank0"]
        for r in (1, 2, 3):
            if li in stage_specs[r]["layers"]:
                return [f"rank{r}"]
        raise ValueError(f"Unassigned layer index {li} for {key}")
    if key.startswith("language_model.model.embed_tokens."):
        targets = ["rank0"]
        if stage_specs[1].get("has_embed"):
            targets.append("rank1")
        return targets
    if key.startswith("language_model."):
        return ["rank0"]
    return []


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=str, required=True, help="Downloaded HF checkpoint dir")
    p.add_argument("--out", type=str, required=True, help="Output base directory (e.g. ./shards)")
    p.add_argument("--profile", type=str, default=None, help="Cluster profile config (wifi | ethernet) to supply topology & split")
    p.add_argument("--config", type=str, default=None, help="Explicit JSON cluster config path")
    p.add_argument("--topology", type=str, default=None, choices=["A", "F", "a", "f"])
    p.add_argument(
        "--custom-split",
        type=str,
        default=None,
        help="Optional layer counts: F='r0_coda,r1,r2,r3' (e.g. 10,12,9,9 or 9,13,9,9) or A='pre,r1,r2,r3,coda'",
    )
    p.add_argument(
        "--ple-interleaved",
        action="store_true",
        help="Also materialize single-page-fault interleaved PLE store alongside ple_ngram.safetensors",
    )
    p.add_argument("--ple-cache-rows", type=int, default=None, help="LRU cache_rows for interleaved PLE manifest")
    p.add_argument("--ranks", type=str, default="0,1,2,3", help="Comma-separated ranks to write (default: 0,1,2,3)")
    p.add_argument("--skip-ple", action="store_true", help="Skip rewriting 11.92 GiB PLE table (reuse existing)")
    args = p.parse_args()

    cfg = load_cluster_config(profile=args.profile, config_path=args.config, activate=False) if (args.profile or args.config) else None
    topo = (args.topology or (cfg.topology if cfg is not None else "F")).upper()
    custom_split = args.custom_split if args.custom_split is not None else (cfg.sharding.custom_split if cfg is not None else None)
    if args.ple_cache_rows is None:
        args.ple_cache_rows = cfg.model.ple_cache_rows if cfg is not None else 524288
    if cfg is not None:
        print(f"Loaded profile '{cfg.profile}' ({cfg.source_path}): topology={topo}, split={custom_split}", flush=True)
    stage_specs = build_stage_specs(topo, custom_split)
    src_dir = Path(args.src).expanduser().resolve()
    out_base = Path(args.out).expanduser().resolve()
    t0 = time.perf_counter()

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text())
    weight_map: Dict[str, str] = idx["weight_map"]
    files = sorted(set(weight_map.values()))

    headers: Dict[str, Tuple[dict, int]] = {}
    for fn in files:
        headers[fn] = read_safetensors_header(src_dir / fn)

    ones_centered, hc_med, hc_vote = detect_rmsnorm_ones_centered(src_dir, weight_map, headers)
    print(
        f"RMSNorm centering check (40 layers): ones_centered={ones_centered} "
        f"(median={hc_med:.4f}, vote={hc_vote:.2f})",
        flush=True,
    )

    buckets: Dict[str, List[Tuple[str, Path, int, int, str, List[int]]]] = defaultdict(list)
    skipped_vision = 0
    for key in sorted(weight_map.keys()):
        targets = classify_tensor(key, stage_specs)
        if not targets:
            skipped_vision += 1
            continue
        fn = weight_map[key]
        hdr, data_base = headers[fn]
        meta = hdr[key]
        s, e = meta["data_offsets"]
        entry = (key, src_dir / fn, data_base + s, e - s, meta["dtype"], meta["shape"])
        for b in targets:
            buckets[b].append(entry)

    print(f"Topology {topo} classified tensors (dropped {skipped_vision} vision tensors):")
    for b in ("rank0", "ple", "rank1", "rank2", "rank3"):
        total_mb = sum(x[3] for x in buckets[b]) / (1024 ** 2)
        print(f"  {b:6s}: {len(buckets[b]):4d} tensors, {total_mb:8.1f} MiB ({total_mb/1024:.3f} GiB)")

    # Determine which rank owns PLE (Rank 0 in Topo A, Rank 1 in Topo F).
    # Keep the PLE-owning rank directly in `out_base / "weights"` so the sharding host never transfers 11.92 GiB over Wi-Fi.
    ple_rank = 0 if stage_specs[0].get("has_ple") else 1

    def stage_out_dir(rank: int) -> Path:
        if rank == ple_rank:
            return out_base / "weights"
        return out_base / f"stage-{rank}"

    target_ranks = [int(x) for x in args.ranks.split(",") if x.strip()]
    for rank in target_ranks:
        sdir = stage_out_dir(rank)
        sdir.mkdir(parents=True, exist_ok=True)
        meta_list = METADATA_FILES if rank == 0 else ("config.json",)
        for fn in meta_list:
            src_f = src_dir / fn
            if src_f.is_file():
                shutil.copy2(src_f, sdir / fn)

        print(f"Writing Rank {rank} weights -> {sdir / f'rank{rank}_weights.safetensors'} ...", flush=True)
        sz = write_safetensors_stream(sdir / f"rank{rank}_weights.safetensors", buckets[f"rank{rank}"])
        print(f"  wrote {sz / (1024**3):.3f} GiB", flush=True)

        manifest = {
            "rank": rank,
            "rmsnorm_ones_centered": ones_centered,
            "hc_norm_median": round(hc_med, 4),
            **stage_specs[rank],
        }
        if rank == ple_rank and not args.skip_ple:
            print(f"Writing SSD-mmap PLE table on Rank {rank} -> {sdir / 'ple_ngram.safetensors'} ...", flush=True)
            sz_ple = write_safetensors_stream(sdir / "ple_ngram.safetensors", buckets["ple"])
            print(f"  wrote {sz_ple / (1024**3):.3f} GiB", flush=True)
            ple_index = {
                "metadata": {"total_size": sz_ple},
                "weight_map": {x[0]: "ple_ngram.safetensors" for x in buckets["ple"]},
            }
            (sdir / "model.safetensors.index.json").write_text(json.dumps(ple_index, indent=2))
            if args.ple_interleaved:
                from mlx_vlm.models.qwen4_exp.ple_storage import materialize_interleaved_ple_store

                print(f"Materializing interleaved PLE store (cache_rows={args.ple_cache_rows}) ...", flush=True)
                ti0 = time.perf_counter()
                inter_dir = sdir / "ple_interleaved"
                inter_dir.mkdir(parents=True, exist_ok=True)
                materialize_interleaved_ple_store(
                    sdir,
                    inter_dir / "ple_manifest.json",
                    cache_rows=args.ple_cache_rows,
                )
                print(f"  interleaved PLE ready in {time.perf_counter() - ti0:.1f}s -> {inter_dir}", flush=True)
                manifest["ple_interleaved_dir"] = "ple_interleaved"
        elif rank == ple_rank and args.skip_ple and args.ple_interleaved:
            manifest["ple_interleaved_dir"] = "ple_interleaved"
        (sdir / "stage_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(
        f"Topology {topo} sharding complete in {time.perf_counter() - t0:.1f}s! "
        f"(PLE owner Rank {ple_rank} kept locally in {out_base / 'weights'})"
    )


if __name__ == "__main__":
    main()
