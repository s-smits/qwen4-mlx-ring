#!/usr/bin/env python3
"""Minimal, rock-solid live token grid watcher for the 4-node Qwen4 MLX ring (`tmux attach -t qwen4-live`)."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

TUNNEL_LOCAL, TUNNEL_REMOTE = 18127, 8127
RST, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
CYAN, GREEN, YELLOW, RED, MAGENTA, WHITE, BG_BAR = "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[35m", "\033[97m", "\033[48;5;236m"


def _default_target() -> Tuple[str, List[str]]:
    urls = [u.rstrip("/") for u in (os.environ.get("QWEN4_URL"), "http://127.0.0.1:8127", "http://127.0.0.1:18127") if u]
    return os.environ.get("QWEN4_SSH_HOST", ""), urls


def _sanitize_text(text: str) -> str:
    out = []
    for ch in text.replace("\r", "").replace("\t", "  "):
        if ch == "\n":
            out.append(ch)
        elif 32 <= ord(ch) != 127 and not unicodedata.combining(ch):
            out.append(" " if unicodedata.east_asian_width(ch) in ("W", "F") else ch)
    return "".join(out)


def _wrap_lines(text: str, width: int, max_lines: int) -> List[str]:
    if width <= 0 or max_lines <= 0:
        return []
    wrapped: List[str] = []
    for rl in _sanitize_text(text).split("\n")[-max_lines * 3 :]:
        if not rl:
            wrapped.append("")
            continue
        while len(rl) > width:
            cut = rl.rfind(" ", 0, width + 1)
            if cut > width // 3:
                wrapped.append(rl[:cut]); rl = rl[cut + 1 :]
            else:
                wrapped.append(rl[:width]); rl = rl[width:]
        wrapped.append(rl)
    return wrapped[-max_lines:]


def _reachable(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _stop_tunnel(tun: Optional[subprocess.Popen]) -> None:
    if tun is None:
        return
    try:
        if tun.poll() is None:
            tun.terminate()
            tun.wait(timeout=1.0)
    except Exception:
        try:
            tun.kill()
        except Exception:
            pass


def _ensure_url(explicit: Optional[str], ssh_host_override: Optional[str], tun: Optional[subprocess.Popen]) -> Tuple[str, Optional[subprocess.Popen]]:
    if explicit:
        return explicit.rstrip("/"), tun
    default_host, urls = _default_target()
    ssh_host = ssh_host_override if ssh_host_override is not None else default_host
    for u in urls:
        if _reachable(u, 0.5):
            return u, tun
    local_url = f"http://127.0.0.1:{TUNNEL_LOCAL}"
    if not ssh_host:
        return urls[0], tun
    if tun is not None:
        _stop_tunnel(tun)
        tun = None
    tun = subprocess.Popen(
        [
            "ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
            "-L", f"127.0.0.1:{TUNNEL_LOCAL}:127.0.0.1:{TUNNEL_REMOTE}", ssh_host,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(25):
        if tun.poll() is not None or _reachable(local_url, 0.5):
            break
        time.sleep(0.2)
    return local_url, tun


class StreamCard:
    __slots__ = (
        "req_id", "active", "t0", "t_first", "t_done", "tokens", "max_tok", "prompt_tok",
        "prefill_done", "prefill_total", "cache_tag", "loop_breaks", "done_msg", "done_tps", "buf", "recent",
    )

    def __init__(self, req_id: int, prompt_tok: int = 0, max_tok: int = 0) -> None:
        self.req_id, self.active, self.t0 = req_id, True, time.monotonic()
        self.t_first = self.t_done = self.done_tps = 0.0
        self.tokens = self.prefill_done = self.loop_breaks = 0
        self.prompt_tok = self.prefill_total = prompt_tok
        self.max_tok, self.cache_tag, self.done_msg, self.buf = max_tok, "", "", ""
        self.recent: collections.deque = collections.deque()

    def append(self, text: str, tok_hint: int = 0) -> int:
        now = time.monotonic()
        if self.t_first == 0.0:
            self.t_first = now
        self.prefill_done, prev = self.prefill_total, self.tokens
        if tok_hint > self.tokens:
            self.tokens = tok_hint
            dt = max(1, (len(text) + 3) // 4) if (prev == 0 and tok_hint > 4) else max(1, self.tokens - prev)
        else:
            dt = max(1, (len(text) + 3) // 4); self.tokens += dt
        self.recent.append((now, dt)); self.buf = (self.buf + text)[-3200:]
        return dt

    def live_tps(self, now: float) -> float:
        if not self.active:
            if self.done_tps > 0.0:
                return self.done_tps
            return (self.tokens - 1) / max(0.05, self.t_done - self.t_first) if (self.t_first > 0 and self.t_done > self.t_first and self.tokens > 1) else 0.0
        while self.recent and (now - self.recent[0][0]) > 3.0:
            self.recent.popleft()
        if not self.recent:
            return 0.0
        span = max(0.5, now - self.t_first) if len(self.recent) == 1 else max(0.5, min(3.0, now - self.recent[0][0]))
        return sum(d for _, d in self.recent) / span


class LiveGridApp:
    def __init__(self, explicit_url: Optional[str], ssh_host: Optional[str], max_cards: int = 20) -> None:
        self.explicit_url, self.ssh_host, self.max_cards = explicit_url, ssh_host, max_cards
        _, urls = _default_target()
        self.url = explicit_url.rstrip("/") if explicit_url else urls[0]
        self.tun: Optional[subprocess.Popen] = None
        self.cards: Dict[int, StreamCard] = {}
        self.order: List[int] = []
        self.recent_toks: collections.deque = collections.deque()
        self.wave_t0, self.health, self.connected, self._zero_polls = 0.0, {}, False, 0
        self._disconnected_since: float = 0.0
        self.stop_ev, self.redraw_ev, self._need_clear, self.lock = threading.Event(), threading.Event(), True, threading.Lock()

    def _reset_stale(self) -> None:
        self.cards.clear(); self.order.clear(); self.recent_toks.clear(); self.wave_t0 = 0.0

    def _mark_all_inactive(self, tag: str) -> None:
        now = time.monotonic()
        for c in self.cards.values():
            if c.active:
                c.active, c.t_done = False, now
                if not c.done_msg:
                    c.done_msg = tag

    def _card(self, rid: int, pt: int = 0, mt: int = 0) -> StreamCard:
        if self.order and rid < min(self.order) and all(not c.active for c in self.cards.values()):
            self._reset_stale()
        if (c := self.cards.get(rid)) is None:
            if len(self.order) >= self.max_cards or (self.cards and all(not x.active for x in self.cards.values())):
                for k in [k for k in self.order if not self.cards[k].active]:
                    self.cards.pop(k, None); self.order.remove(k)
                if not self.cards:
                    self.recent_toks.clear(); self.wave_t0 = 0.0
            c = StreamCard(rid, pt, mt); self.cards[rid] = c; self.order.append(rid)
            while len(self.order) > self.max_cards:
                self.cards.pop(self.order.pop(0), None)
        else:
            if pt and not c.prompt_tok:
                c.prompt_tok = pt; c.prefill_total = c.prefill_total or pt
            if mt and not c.max_tok:
                c.max_tok = mt
        return c

    def _on_event(self, ev: Dict[str, Any]) -> None:
        et = ev.get("type", "")
        if et == "connected":
            with self.lock:
                self._mark_all_inactive("stale")
            return
        if (rid := ev.get("req_id")) is None:
            return
        rid, now = int(rid), time.monotonic()
        with self.lock:
            if et == "start":
                if self.order and rid in self.cards and not self.cards[rid].active:
                    self._reset_stale()
                self._card(rid, int(ev.get("prompt_tokens", 0)), int(ev.get("max_tokens", 0)))
            elif et == "prefix_hit":
                cached = int(ev.get("cached_tokens", 0))
                total = cached + int(ev.get("new_tokens", 0))
                tier = "SSD" if str(ev.get("tier", "")).lower() == "disk" else "RAM"
                c = self._card(rid, total)
                c.prefill_done = max(c.prefill_done, cached)
                c.prefill_total = max(c.prefill_total, total)
                c.cache_tag = f"{tier} {cached/1000:.1f}k" if cached >= 1000 else f"{tier} {cached}t"
            elif et == "prefill":
                c = self._card(rid, int(ev.get("total", 0)))
                c.prefill_done = int(ev.get("done", c.prefill_done))
                c.prefill_total = max(c.prefill_total, int(ev.get("total", c.prefill_total)))
            elif et == "loop_break":
                if (c := self.cards.get(rid)) is not None:
                    c.loop_breaks = max(c.loop_breaks + 1, int(ev.get("count", 1)))
            elif et in ("content", "reasoning", "tool_call"):
                txt = ev.get("text", "") if et != "tool_call" else f"\n[tool] {json.dumps(ev.get('tool_call', {}), ensure_ascii=False)}\n"
                if txt:
                    dt = self._card(rid).append(txt, int(ev.get("tokens", 0)) if et != "tool_call" else 0)
                    if self.wave_t0 == 0.0:
                        self.wave_t0 = now
                    self.recent_toks.append((now, dt))
            elif et == "done" and (c := self.cards.get(rid)) is not None:
                c.active, c.t_done = False, now
                c.tokens = int(ev.get("generated_tokens", c.tokens))
                c.done_tps = float(ev.get("tok_per_sec", c.live_tps(now)))
                acc = ev.get("mtp_accept_rate")
                c.done_msg = f"DONE {c.tokens}t @ {c.done_tps:.1f}t/s" + (f" acc={acc*100:.0f}%" if isinstance(acc, (int, float)) else "")

    def _sse_thread(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.url, self.tun = _ensure_url(self.explicit_url, self.ssh_host, self.tun)
                req = urllib.request.Request(f"{self.url}/tap", headers={"Accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    with self.lock:
                        self.connected = True
                        self._disconnected_since = 0.0
                    while not self.stop_ev.is_set() and (raw := resp.readline()):
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line.startswith("data:") and (p := line[5:].strip()):
                            try:
                                self._on_event(json.loads(p))
                            except Exception:
                                pass
            except Exception:
                with self.lock:
                    was_conn = self.connected
                    self.connected = False
                    if self._disconnected_since == 0.0:
                        self._disconnected_since = time.monotonic()
                    if was_conn or (time.monotonic() - self._disconnected_since) > 4.0:
                        self._mark_all_inactive("offline")
                        self.recent_toks.clear()
                self.stop_ev.wait(1.5)

    def _health_thread(self) -> None:
        while not self.stop_ev.is_set():
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2.0) as r:
                    h = json.loads(r.read())
                with self.lock:
                    self.health = h
                    if h.get("active_requests") == 0:
                        self._zero_polls += 1
                        if self._zero_polls >= 2:
                            self._mark_all_inactive("idle")
                    else:
                        self._zero_polls = 0
            except Exception:
                with self.lock:
                    if not self.connected and self._disconnected_since > 0.0 and (time.monotonic() - self._disconnected_since) > 8.0:
                        self.health = {}
            self.stop_ev.wait(2.5)

    def _term_size(self) -> Tuple[int, int]:
        try:
            sz = os.get_terminal_size(sys.stdout.fileno())
        except Exception:
            sz = shutil.get_terminal_size((160, 48))
        return max(24, sz.columns), max(8, sz.lines)

    def _render(self) -> str:
        cols, rows = self._term_size(); now = time.monotonic()
        with self.lock:
            while self.recent_toks and (now - self.recent_toks[0][0]) > 3.0:
                self.recent_toks.popleft()
            agg_tps = (sum(d for _, d in self.recent_toks) / max(0.5, min(3.0, now - max(self.wave_t0, self.recent_toks[0][0])))) if (self.connected and self.recent_toks) else 0.0
            cards, h, conn = [self.cards[k] for k in self.order if k in self.cards], dict(self.health), self.connected

        active_n = sum(1 for c in cards if c.active) if conn else 0
        prefill_n = sum(1 for c in cards if c.active and c.tokens == 0) if conn else 0
        max_c = int(h.get("max_concurrency", 0) or 0)
        parts = [f"Qwen4 Ring [{'LIVE' if conn else 'OFFLINE'}]"]
        conc_s = f"conc={active_n}/{max_c}" if max_c else f"conc={active_n}"
        parts.append(conc_s + (f" ({prefill_n} pref)" if prefill_n else ""))
        if conn and h.get("profile"):
            p_lbl = str(h["profile"]).upper()
            sp_lbl = str(h.get("layer_split") or "")
            parts.append(f"{p_lbl} {sp_lbl}".strip())
        if conn and h.get("wire_mode"):
            parts.append(str(h["wire_mode"]))
        parts.append(f"agg={agg_tps:5.1f} tok/s")
        if conn and isinstance((ane := h.get("ane")), dict):
            pf_on = bool(ane.get("enabled"))
            dv = ane.get("decode_vocab") if isinstance(ane.get("decode_vocab"), dict) else {}
            dv_on = bool(dv.get("enabled"))
            if pf_on or dv_on:
                ane_bits = []
                if pf_on:
                    ane_bits.append(f"pf:{int(ane.get('calls', 0))}")
                if dv_on:
                    ane_bits.append(f"dec:{int(dv.get('calls', 0))}")
                parts.append("ANE " + "/".join(ane_bits))
        if conn and "hit_rate" in (ple := h.get("ple_cache_stats") or {}):
            parts.append(f"PLE {ple['hit_rate']*100:.1f}%")
        if conn and (pl_hits := int(h.get("prompt_lookup_hits", 0) or 0)) > 0:
            parts.append(f"PL {pl_hits}")
        if conn and (dp := int(h.get("disk_prefixes", 0) or 0)) > 0:
            dh = int((h.get("prefix_disk_stats") or {}).get("hits", 0) or 0)
            parts.append(f"SSD {dp}({dh}h)" if dh else f"SSD {dp}")
        if conn and (rss := (h.get("rank_peak_rss_gb") or {})):
            parts.append(f"RSS {rss.get('r0',0):.1f}/{rss.get('r1',0):.1f}/{rss.get('r2',0):.1f}/{rss.get('r3',0):.1f}G")
        if conn and (sw := (h.get("rank_swap_used_mb") or {})):
            parts.append(f"SW8G {sw.get('r2',0):.0f}/{sw.get('r3',0):.0f}M")
        parts.append("Ctrl-b d")
        plain_hdr = (" " + " | ".join(parts) + " ")[:cols].ljust(cols)
        badge = "LIVE" if conn else "OFFLINE"
        screen = [f"{BG_BAR}{BOLD}{plain_hdr.replace(f'[{badge}]', f'[{GREEN if conn else RED}{badge}{RST}{BG_BAR}]', 1)}{RST}"]

        body_rows = max(1, rows - 1)
        if not cards:
            if not conn:
                msg = f"  Cluster offline — waiting for {self.url}/tap (auto-reconnecting)..."
            else:
                act_h = int(h.get("active_requests", 0) or 0)
                msg = f"  Connected to {self.url}/tap — {act_h} active request(s) in flight..." if act_h > 0 else f"  Connected to {self.url}/tap — idle, waiting for requests..."
            screen.append(f"{DIM}{msg[:cols]}{RST}")
        else:
            n = len(cards)
            if n == 1 or cols < 44:
                gcols = 1
            elif n <= 4 or cols < 96:
                gcols = 2
            elif n <= 6:
                gcols = 3
            elif n <= 16 or cols < 140:
                gcols = 4
            else:
                gcols = 5
            while math.ceil(n / gcols) * 3 > body_rows and gcols < n and cols // (gcols + 1) >= 16:
                gcols += 1
            vis = cards[: max(1, (body_rows // 3) * gcols)]; n = len(vis); grows = max(1, math.ceil(n / gcols))
            gap = 1 if gcols > 1 else 0
            cw, ch = max(12, (cols - gap * (gcols - 1)) // gcols), max(3, body_rows // grows)
            iw, ih = max(8, cw - 2), max(1, ch - 2)

            def fmt_card(c: Optional[StreamCard]) -> List[str]:
                if c is None:
                    return [" " * cw] * ch
                is_pref = c.active and c.tokens == 0
                tag = f" [{c.cache_tag}]" if c.cache_tag else ""
                ltag = f" [L{c.loop_breaks}]" if c.loop_breaks else ""
                if c.done_msg:
                    title = f"#{c.req_id} {c.done_msg}{tag}{ltag}"
                    bc = DIM if c.done_msg in ("offline", "stale", "idle") else GREEN
                elif is_pref:
                    if c.prefill_total > 0 and c.prefill_done > 0:
                        title = f"#{c.req_id} pref {c.prefill_done}/{c.prefill_total} ({min(100, int(100*c.prefill_done/c.prefill_total))}%){tag}"
                    else:
                        title = f"#{c.req_id} pref {f'{c.prompt_tok}t ' if c.prompt_tok else ''}({now - c.t0:.0f}s){tag}"
                    bc = YELLOW
                else:
                    title, bc = f"#{c.req_id} {c.live_tps(now):4.1f}t/s {c.tokens}{f'/{c.max_tok}' if c.max_tok else ''}{tag}{ltag}", CYAN
                tt = title[: max(1, iw - 1)]
                lines = [f"{bc}┌─{BOLD}{tt}{RST}{bc}" + "─" * max(0, iw - len(tt) - 1) + f"┐{RST}"]
                if is_pref and not c.buf:
                    if c.prefill_total > 0 and iw >= 14:
                        frac = min(1.0, c.prefill_done / max(1, c.prefill_total)); bw = max(6, min(iw - 10, 24)); fl = int(round(frac * bw))
                        body = [f"[{'#'*fl}{'-'*(bw-fl)}] {int(frac*100):3d}%", f"Prompt: {c.prefill_total:,} tok | {now - c.t0:.1f}s"]
                    else:
                        body = [f"Prefilling... ({now - c.t0:.1f}s)"]
                else:
                    body = _wrap_lines(c.buf, iw, ih)
                body += [""] * max(0, ih - len(body))
                bcol = DIM if (c.done_msg in ("offline", "stale")) else (YELLOW if (is_pref and not c.buf) else WHITE)
                for ln in body[:ih]:
                    lc = ln[:iw]; lines.append(f"{bc}│{RST}{bcol}{lc}{RST}{' ' * max(0, iw - len(lc))}{bc}│{RST}")
                lines.append(f"{bc}└{'─' * iw}┘{RST}")
                return lines

            sep = " " * gap
            for gr in range(grows):
                rc = [fmt_card(vis[gr * gcols + gc] if (gr * gcols + gc) < n else None) for gc in range(gcols)]
                for y in range(ch):
                    if len(screen) >= rows:
                        break
                    screen.append(sep.join(card[y] for card in rc))

        screen = (screen + [""] * rows)[:rows]
        prefix = "\033[2J\033[H" if self._need_clear else "\033[H"; self._need_clear = False
        return "\033[?2026h" + prefix + "\r\n".join(ln + "\033[K" for ln in screen) + "\033[?2026l"

    def run(self) -> None:
        if hasattr(signal, "SIGWINCH"):
            signal.signal(signal.SIGWINCH, lambda *_: (setattr(self, "_need_clear", True), self.redraw_ev.set()))
        threading.Thread(target=self._sse_thread, daemon=True).start()
        threading.Thread(target=self._health_thread, daemon=True).start()
        sys.stdout.write("\033[?1049h\033[?25l\033[?7l"); sys.stdout.flush()
        try:
            while not self.stop_ev.is_set():
                try:
                    sys.stdout.write(self._render()); sys.stdout.flush()
                except Exception:
                    self._need_clear = True
                self.redraw_ev.wait(0.20); self.redraw_ev.clear()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_ev.set(); sys.stdout.write("\033[?7h\033[?25h\033[0m\033[?1049l"); sys.stdout.flush()
            _stop_tunnel(self.tun)


def main() -> None:
    p = argparse.ArgumentParser(description="Live multi-request ANSI grid watcher for the 4-node Qwen4 MLX ring.")
    p.add_argument("--url", type=str, default=None); p.add_argument("--ssh-host", type=str, default=None)
    p.add_argument("--session", type=str, default="qwen4-live"); p.add_argument("--max-panes", type=int, default=20)
    p.add_argument("--no-attach", action="store_true"); p.add_argument("--restart", action="store_true"); p.add_argument("--inline", action="store_true")
    a = p.parse_args()
    if a.inline:
        signal.signal(signal.SIGINT, lambda *_: None)
        LiveGridApp(a.url, a.ssh_host, a.max_panes).run(); return
    tb = shutil.which("tmux") or "/opt/zerobrew/bin/tmux"
    inner = (
        f"{sys.executable} -u {os.path.abspath(__file__)} --inline --max-panes {a.max_panes}"
        + (f" --ssh-host {a.ssh_host}" if a.ssh_host else "")
        + (f" --url {a.url}" if a.url else "")
    )
    exists = subprocess.run([tb, "has-session", "-t", a.session], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if exists and a.restart:
        subprocess.run([tb, "respawn-pane", "-k", "-t", f"{a.session}:0.0", inner], check=True)
    elif not exists:
        subprocess.run([tb, "new-session", "-d", "-x", "220", "-y", "56", "-s", a.session, "-n", "qwen4", inner], check=True)
    for opt, val in (("status", "off"), ("window-size", "latest")):
        subprocess.run([tb, "set-option", "-t", a.session, opt, val], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if a.no_attach:
        print(f"Live grid watcher running in tmux session '{a.session}'. Attach with: tmux attach -t {a.session}"); return
    os.execv(tb, [tb, "attach-session", "-t", a.session])


if __name__ == "__main__":
    main()
