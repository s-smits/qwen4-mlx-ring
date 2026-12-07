#!/usr/bin/env python3
"""Single-source-of-truth profile configuration loader (`wifi` / `ethernet`) for Qwen4-35B-A3B.

Loads `configs/<profile>.json` (or an explicit JSON path) so coordinator, workers, socket tuning,
ANE prefill/decode offload, stage model, sharding, VRAM calculator, watcher, and shell scripts all
read the exact same transport, sharding, pipeline, and hardware-calibrated parameters.

Resolution order:
  1. Explicit `config_path` argument or `QWEN4_CONFIG` env var (JSON file path)
  2. Explicit `profile` argument or `QWEN4_PROFILE` env var (`wifi` | `ethernet`)
  3. `active_profile` file next to the runtime directory (written by `cluster_ctl.sh start`)
  4. Default: `wifi`
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NUM_LAYERS = 40
VALID_PROFILES = ("wifi", "ethernet")
VALID_WIRE_MODES = ("raw", "int8", "wht6", "wht5", "wht668", "wht665")
VALID_KV_BITS = (0, 4, 8, 16, 84)
VALID_TCP_QOS = ("vo", "vi", "rd", "be", "default")


@dataclass(frozen=True)
class ShardingConfig:
    split: Tuple[int, int, int, int]
    split_label: str
    custom_split: str
    stage_dir_suffix: str
    r1_stage_dir_suffix: str
    qsa_per_rank: Tuple[int, int, int, int]
    ram_gb: Tuple[float, float, float, float]
    kv_bits: Tuple[int, int, int, int]
    alternative_splits: Dict[str, List[int]]


@dataclass(frozen=True)
class TransportConfig:
    wire_mode: str
    default_wire_int8: bool
    tcp_conns: int
    tcp_qos: str
    tcp_buf_kb: int
    tcp_local_slowstart_flightsize: int
    awdl_killer: bool


@dataclass(frozen=True)
class PipelineConfig:
    pipeline_slots: int
    micro_batch_max: int
    max_concurrency: int
    max_ring_inflight: int
    max_active_tokens: int
    prefill_chunk: int
    default_draft_k: int
    adaptive_k0_at: int
    batch_draft_k: int
    mtp_prime_tail_tokens: int
    fast_verify: bool


@dataclass(frozen=True)
class AneConfig:
    prefill_mode: str
    prefill_min_tokens: int
    decode_mode: str
    decode_net_threshold_ms: float
    decode_min_inflight_batches: int
    decode_r0_q_threshold_ms: float


@dataclass(frozen=True)
class ModelConfig:
    draft_lm_head_bits: int
    ple_interleaved: bool
    ple_cache_rows: int
    compile_mlp: bool
    async_unpack: bool
    zinc_moe: bool
    async_eval_stride: int
    os_reserve_mb: int


@dataclass(frozen=True)
class ClusterConfig:
    profile: str
    description: str
    topology: str
    source_path: Path
    sharding: ShardingConfig
    transport: TransportConfig
    pipeline: PipelineConfig
    ane: AneConfig
    model: ModelConfig
    expected_metrics: Dict[str, Any]

    def kv_bits_for_rank(self, rank: int) -> int:
        if 0 <= rank < len(self.sharding.kv_bits):
            return int(self.sharding.kv_bits[rank])
        return int(self.sharding.kv_bits[0])

    def stage_suffix_for_rank(self, rank: int) -> str:
        return self.sharding.r1_stage_dir_suffix if rank == 1 else self.sharding.stage_dir_suffix

    def default_stage_dir(self, base_dir: Path, rank: int) -> Path:
        suffix = self.stage_suffix_for_rank(rank)
        cand = base_dir / f"weights{suffix}" if suffix else base_dir / "weights"
        if cand.is_dir():
            return cand
        return base_dir / "weights"

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "topology": self.topology,
            "split": self.sharding.split_label,
            "kv_bits": list(self.sharding.kv_bits),
            "wire_mode": self.transport.wire_mode,
            "tcp_conns": self.transport.tcp_conns,
            "tcp_qos": self.transport.tcp_qos,
            "pipeline_slots": self.pipeline.pipeline_slots,
            "micro_batch_max": self.pipeline.micro_batch_max,
            "max_concurrency": self.pipeline.max_concurrency,
            "prefill_chunk": self.pipeline.prefill_chunk,
            "default_draft_k": self.pipeline.default_draft_k,
            "mtp_prime_tail_tokens": self.pipeline.mtp_prime_tail_tokens,
            "ane_prefill_min_tokens": self.ane.prefill_min_tokens,
            "ane_decode_min_inflight": self.ane.decode_min_inflight_batches,
            "config_path": str(self.source_path),
        }


_ACTIVE_CONFIG: Optional[ClusterConfig] = None


def _candidate_config_dirs() -> List[Path]:
    here = Path(__file__).resolve().parent
    cands = [
        here / "configs",
        here.parent / "configs",
        Path.home() / ".qwen4-cluster" / "configs",
        Path.home() / ".local" / "share" / "qwen4-cluster" / "configs",
    ]
    out: List[Path] = []
    seen: set[Path] = set()
    for d in cands:
        try:
            rd = d.resolve()
        except Exception:
            rd = d
        if rd not in seen:
            seen.add(rd)
            out.append(d)
    return out


def _read_active_profile_file() -> Optional[str]:
    here = Path(__file__).resolve().parent
    for p in (here / "active_profile", here.parent / "active_profile", Path.home() / ".qwen4-cluster" / "active_profile"):
        try:
            if p.is_file():
                val = p.read_text().strip().lower()
                if val:
                    return val
        except Exception:
            pass
    return None


def resolve_config_path(profile: Optional[str] = None, config_path: Optional[str] = None) -> Path:
    if config_path:
        p = Path(config_path).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Cluster config file not found: {p}")

    if not profile and os.environ.get("QWEN4_CONFIG"):
        p = Path(os.environ["QWEN4_CONFIG"]).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Cluster config file not found: {p}")

    prof = (profile or os.environ.get("QWEN4_PROFILE") or _read_active_profile_file() or "wifi").strip().lower()
    if prof in ("eth", "gbe", "wired", "lan"):
        prof = "ethernet"
    elif prof in ("wi-fi", "wlan", "wireless"):
        prof = "wifi"

    as_path = Path(prof).expanduser()
    if as_path.suffix == ".json" and as_path.is_file():
        return as_path.resolve()

    for d in _candidate_config_dirs():
        cand = d / f"{prof}.json"
        if cand.is_file():
            return cand.resolve()

    searched = ", ".join(str(d) for d in _candidate_config_dirs())
    raise FileNotFoundError(f"Could not find profile '{prof}.json' in: {searched}")


def _parse_config(raw: Dict[str, Any], source_path: Path) -> ClusterConfig:
    prof = str(raw["profile"]).strip().lower()
    topo = str(raw.get("topology", "F")).strip().upper()
    if topo not in ("A", "F"):
        raise ValueError(f"Unsupported topology '{topo}' in {source_path}")

    sh = raw["sharding"]
    split = tuple(int(x) for x in sh["split"])
    if len(split) != 4 or sum(split) != NUM_LAYERS or any(x <= 0 for x in split):
        raise ValueError(f"sharding.split must be 4 positive ints summing to {NUM_LAYERS}, got {split} in {source_path}")
    qsa = tuple(int(x) for x in sh.get("qsa_per_rank", (3, 3, 2, 2)))
    ram_gb = tuple(float(x) for x in sh.get("ram_gb", (16, 16, 8, 8)))
    kv_bits = tuple(int(x) for x in sh["kv_bits"])
    if len(kv_bits) != 4 or any(b not in VALID_KV_BITS for b in kv_bits):
        raise ValueError(f"Invalid sharding.kv_bits={kv_bits} in {source_path}")

    tr = raw["transport"]
    wire_mode = str(tr["wire_mode"]).strip().lower()
    if wire_mode not in VALID_WIRE_MODES:
        raise ValueError(f"Invalid transport.wire_mode='{wire_mode}' in {source_path}")
    tcp_conns = int(tr["tcp_conns"])
    if not (1 <= tcp_conns <= 8):
        raise ValueError(f"Invalid transport.tcp_conns={tcp_conns} in {source_path}")
    tcp_qos = str(tr["tcp_qos"]).strip().lower()
    if tcp_qos not in VALID_TCP_QOS:
        raise ValueError(f"Invalid transport.tcp_qos='{tcp_qos}' in {source_path}")

    pl = raw["pipeline"]
    prefill_chunk = int(pl["prefill_chunk"])
    if not (1 <= prefill_chunk <= 2048):
        raise ValueError(f"Invalid pipeline.prefill_chunk={prefill_chunk} in {source_path}")

    an = raw["ane"]
    md = raw["model"]

    return ClusterConfig(
        profile=prof,
        description=str(raw.get("description", "")),
        topology=topo,
        source_path=source_path,
        sharding=ShardingConfig(
            split=(split[0], split[1], split[2], split[3]),
            split_label=str(sh.get("split_label") or "/".join(str(x) for x in split)),
            custom_split=str(sh.get("custom_split") or ",".join(str(x) for x in split)),
            stage_dir_suffix=str(sh.get("stage_dir_suffix", "")),
            r1_stage_dir_suffix=str(sh.get("r1_stage_dir_suffix", sh.get("stage_dir_suffix", ""))),
            qsa_per_rank=(qsa[0], qsa[1], qsa[2], qsa[3]),
            ram_gb=(ram_gb[0], ram_gb[1], ram_gb[2], ram_gb[3]),
            kv_bits=(kv_bits[0], kv_bits[1], kv_bits[2], kv_bits[3]),
            alternative_splits={k: [int(v) for v in vs] for k, vs in (sh.get("alternative_splits") or {}).items()},
        ),
        transport=TransportConfig(
            wire_mode=wire_mode,
            default_wire_int8=bool(tr.get("default_wire_int8", wire_mode != "raw")),
            tcp_conns=tcp_conns,
            tcp_qos=tcp_qos,
            tcp_buf_kb=int(tr.get("tcp_buf_kb", 2048)),
            tcp_local_slowstart_flightsize=int(tr.get("tcp_local_slowstart_flightsize", 0)),
            awdl_killer=bool(tr.get("awdl_killer", False)),
        ),
        pipeline=PipelineConfig(
            pipeline_slots=max(1, min(8, int(pl["pipeline_slots"]))),
            micro_batch_max=max(1, min(8, int(pl["micro_batch_max"]))),
            max_concurrency=max(1, min(32, int(pl["max_concurrency"]))),
            max_ring_inflight=max(1, min(32, int(pl["max_ring_inflight"]))),
            max_active_tokens=int(pl.get("max_active_tokens", 540672)),
            prefill_chunk=prefill_chunk,
            default_draft_k=max(0, min(6, int(pl.get("default_draft_k", 4)))),
            adaptive_k0_at=max(0, int(pl.get("adaptive_k0_at", 5))),
            batch_draft_k=max(0, min(4, int(pl.get("batch_draft_k", 1)))),
            mtp_prime_tail_tokens=max(0, int(pl.get("mtp_prime_tail_tokens", 0))),
            fast_verify=bool(pl.get("fast_verify", True)),
        ),
        ane=AneConfig(
            prefill_mode=str(an.get("prefill_mode", "auto")).strip().lower(),
            prefill_min_tokens=max(8, int(an.get("prefill_min_tokens", 256))),
            decode_mode=str(an.get("decode_mode", "auto")).strip().lower(),
            decode_net_threshold_ms=float(an.get("decode_net_threshold_ms", 35.0)),
            decode_min_inflight_batches=max(1, int(an.get("decode_min_inflight_batches", 5))),
            decode_r0_q_threshold_ms=float(an.get("decode_r0_q_threshold_ms", 45.0)),
        ),
        model=ModelConfig(
            draft_lm_head_bits=int(md.get("draft_lm_head_bits", 4)),
            ple_interleaved=bool(md.get("ple_interleaved", True)),
            ple_cache_rows=int(md.get("ple_cache_rows", 524288)),
            compile_mlp=bool(md.get("compile_mlp", True)),
            async_unpack=bool(md.get("async_unpack", True)),
            zinc_moe=bool(md.get("zinc_moe", True)),
            async_eval_stride=max(1, int(md.get("async_eval_stride", 2))),
            os_reserve_mb=max(512, int(md.get("os_reserve_mb", 2048))),
        ),
        expected_metrics=dict(raw.get("expected_metrics") or {}),
    )


def load_cluster_config(
    profile: Optional[str] = None,
    config_path: Optional[str] = None,
    *,
    activate: bool = True,
) -> ClusterConfig:
    global _ACTIVE_CONFIG
    path = resolve_config_path(profile=profile, config_path=config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = _parse_config(raw, path)
    if activate:
        _ACTIVE_CONFIG = cfg
        os.environ["QWEN4_PROFILE"] = cfg.profile
        os.environ["QWEN4_CONFIG"] = str(cfg.source_path)
    return cfg


def get_cluster_config() -> ClusterConfig:
    global _ACTIVE_CONFIG
    if _ACTIVE_CONFIG is not None:
        return _ACTIVE_CONFIG
    return load_cluster_config(activate=True)


def env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val.strip() if (val is not None and val.strip() != "") else default


def env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return int(default)
    return int(val.strip())


def env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val.strip() == "":
        return bool(default)
    return val.strip().lower() not in ("0", "false", "no", "off")


def to_shell_exports(cfg: ClusterConfig) -> str:
    kv = cfg.sharding.kv_bits
    pairs = [
        ("CFG_PROFILE", cfg.profile),
        ("CFG_CONFIG_PATH", str(cfg.source_path)),
        ("CFG_TOPOLOGY", cfg.topology),
        ("CFG_SPLIT", cfg.sharding.split_label),
        ("CFG_CUSTOM_SPLIT", cfg.sharding.custom_split),
        ("CFG_STAGE_SUFFIX", cfg.sharding.stage_dir_suffix),
        ("CFG_R1_STAGE_SUFFIX", cfg.sharding.r1_stage_dir_suffix),
        ("CFG_R0_KV_BITS", str(kv[0])),
        ("CFG_R1_KV_BITS", str(kv[1])),
        ("CFG_R2_KV_BITS", str(kv[2])),
        ("CFG_R3_KV_BITS", str(kv[3])),
        ("CFG_WIRE_MODE", cfg.transport.wire_mode),
        ("CFG_DEFAULT_WIRE_INT8", "1" if cfg.transport.default_wire_int8 else "0"),
        ("CFG_TCP_CONNS", str(cfg.transport.tcp_conns)),
        ("CFG_TCP_QOS", cfg.transport.tcp_qos),
        ("CFG_TCP_BUF_KB", str(cfg.transport.tcp_buf_kb)),
        ("CFG_TCP_SLOWSTART", str(cfg.transport.tcp_local_slowstart_flightsize)),
        ("CFG_AWDL_KILLER", "1" if cfg.transport.awdl_killer else "0"),
        ("CFG_PIPELINE_SLOTS", str(cfg.pipeline.pipeline_slots)),
        ("CFG_MICRO_BATCH_MAX", str(cfg.pipeline.micro_batch_max)),
        ("CFG_MAX_CONCURRENCY", str(cfg.pipeline.max_concurrency)),
        ("CFG_MAX_RING_INFLIGHT", str(cfg.pipeline.max_ring_inflight)),
        ("CFG_MAX_ACTIVE_TOKENS", str(cfg.pipeline.max_active_tokens)),
        ("CFG_PREFILL_CHUNK", str(cfg.pipeline.prefill_chunk)),
        ("CFG_DEFAULT_DRAFT_K", str(cfg.pipeline.default_draft_k)),
        ("CFG_ADAPTIVE_K0_AT", str(cfg.pipeline.adaptive_k0_at)),
        ("CFG_BATCH_DRAFT_K", str(cfg.pipeline.batch_draft_k)),
        ("CFG_MTP_PRIME_TAIL_TOKENS", str(cfg.pipeline.mtp_prime_tail_tokens)),
        ("CFG_FAST_VERIFY", "1" if cfg.pipeline.fast_verify else "0"),
        ("CFG_ANE_MODE", cfg.ane.prefill_mode),
        ("CFG_ANE_MIN_TOKENS", str(cfg.ane.prefill_min_tokens)),
        ("CFG_ANE_DECODE_MODE", cfg.ane.decode_mode),
        ("CFG_DRAFT_LM_HEAD_BITS", str(cfg.model.draft_lm_head_bits)),
        ("CFG_PLE_INTERLEAVED", "1" if cfg.model.ple_interleaved else "0"),
        ("CFG_PLE_CACHE_ROWS", str(cfg.model.ple_cache_rows)),
        ("CFG_COMPILE_MLP", "1" if cfg.model.compile_mlp else "0"),
        ("CFG_ASYNC_UNPACK", "1" if cfg.model.async_unpack else "0"),
        ("CFG_ZINC_MOE", "1" if cfg.model.zinc_moe else "0"),
        ("CFG_ASYNC_EVAL_STRIDE", str(cfg.model.async_eval_stride)),
        ("CFG_OS_RESERVE_MB", str(cfg.model.os_reserve_mb)),
    ]
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in pairs)


def _print_compare() -> None:
    w = load_cluster_config("wifi", activate=False)
    e = load_cluster_config("ethernet", activate=False)
    rows = [
        ("Layer split (R0/R1/R2/R3)", w.sharding.split_label, e.sharding.split_label),
        ("Stage dir suffix", w.sharding.stage_dir_suffix, e.sharding.stage_dir_suffix),
        ("QSA layers / rank", "/".join(map(str, w.sharding.qsa_per_rank)), "/".join(map(str, e.sharding.qsa_per_rank))),
        ("KV bits (R0/R1/R2/R3)", "/".join(map(str, w.sharding.kv_bits)), "/".join(map(str, e.sharding.kv_bits))),
        ("Wire mode / default_wire_int8", f"{w.transport.wire_mode} / {w.transport.default_wire_int8}", f"{e.transport.wire_mode} / {e.transport.default_wire_int8}"),
        ("TCP sockets / QoS / slowstart", f"{w.transport.tcp_conns} / {w.transport.tcp_qos} / {w.transport.tcp_local_slowstart_flightsize}", f"{e.transport.tcp_conns} / {e.transport.tcp_qos} / {e.transport.tcp_local_slowstart_flightsize}"),
        ("AWDL killer", str(w.transport.awdl_killer), str(e.transport.awdl_killer)),
        ("Pipeline slots x micro-batch", f"{w.pipeline.pipeline_slots} x B={w.pipeline.micro_batch_max} (conc={w.pipeline.max_concurrency})", f"{e.pipeline.pipeline_slots} x B={e.pipeline.micro_batch_max} (conc={e.pipeline.max_concurrency})"),
        ("Prefill chunk / MTP tail prime", f"{w.pipeline.prefill_chunk} / {w.pipeline.mtp_prime_tail_tokens}", f"{e.pipeline.prefill_chunk} / {e.pipeline.mtp_prime_tail_tokens}"),
        ("Draft K (single / batch)", f"{w.pipeline.default_draft_k} / {w.pipeline.batch_draft_k} (@>={w.pipeline.adaptive_k0_at})", f"{e.pipeline.default_draft_k} / {e.pipeline.batch_draft_k} (@>={e.pipeline.adaptive_k0_at})"),
        ("ANE prefill min_tokens", str(w.ane.prefill_min_tokens), str(e.ane.prefill_min_tokens)),
        ("ANE decode trigger (net/inf/q)", f"<{w.ane.decode_net_threshold_ms:.0f}ms / >={w.ane.decode_min_inflight_batches} / >={w.ane.decode_r0_q_threshold_ms:.0f}ms", f"<{e.ane.decode_net_threshold_ms:.0f}ms / >={e.ane.decode_min_inflight_batches} / >={e.ane.decode_r0_q_threshold_ms:.0f}ms"),
        ("Expected saturated decode", str(w.expected_metrics.get("saturated_decode_tps", "")), str(e.expected_metrics.get("saturated_decode_tps", ""))),
        ("Expected sustained prefill", str(w.expected_metrics.get("sustained_prefill_tps", "")), str(e.expected_metrics.get("sustained_prefill_tps", ""))),
    ]
    print(f"{'Setting':<32} | {'wifi.json':<38} | {'ethernet.json'}")
    print("-" * 112)
    for k, wv, ev in rows:
        print(f"{k:<32} | {wv:<38} | {ev}")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect or export Qwen4 cluster profile configs (wifi / ethernet).")
    p.add_argument("--profile", type=str, default=None, help="Profile name: wifi or ethernet")
    p.add_argument("--config", type=str, default=None, help="Explicit path to a JSON profile config")
    p.add_argument("--shell", action="store_true", help="Emit shell variable assignments for cluster_ctl.sh")
    p.add_argument("--json", action="store_true", help="Emit summary JSON")
    p.add_argument("--compare", action="store_true", help="Compare wifi.json vs ethernet.json side by side")
    a = p.parse_args()
    if a.compare:
        _print_compare()
        return
    cfg = load_cluster_config(profile=a.profile, config_path=a.config, activate=False)
    if a.shell:
        print(to_shell_exports(cfg))
    elif a.json:
        print(json.dumps(cfg.to_summary_dict(), indent=2))
    else:
        print(f"Profile: {cfg.profile} ({cfg.source_path})")
        print(f"  {cfg.description}")
        print(json.dumps(cfg.to_summary_dict(), indent=2))


if __name__ == "__main__":
    main()
