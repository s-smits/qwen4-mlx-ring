#!/usr/bin/env python3
"""Minimal, zero-dependency live token grid watcher for the 4-node Qwen4 MLX ring.

Runs a single ANSI TUI directly inside one tmux session (`qwen4-live`) or inline (`--inline`).
No split-window/kill-pane churn, no tail -F files, no background daemon PID races.
Auto-reconnects across cluster restarts without dropping live cards, and dynamically tiles
1..16 active streams with rolling 3s per-stream TPS and prefill progress bars.

Usage:
  python3 src/watch_cluster.py --inline               # Run directly in current terminal
  python3 src/watch_cluster.py --url http://HOST:8127 # Connect to explicit coordinator URL
  python3 src/watch_cluster.py --ssh-host node0       # Auto-tunnel via SSH if localhost is unreachable
  python3 src/watch_cluster.py --restart              # Reload tmux watcher in-place
  python3 src/watch_cluster.py --no-attach            # Start tmux session in background
"""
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

DEFAULT_URLS = [
    "http://127.0.0.1:8127",
    "http://127.0.0.1:18127",
]
DEFAULT_SSH_HOST = os.environ.get("QWEN4_SSH_HOST", "node0")
TUNNEL_LOCAL_PORT = 18127
TUNNEL_REMOTE_PORT = 8127

RST = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RED = "\033[31m"
WHITE = "\033[97m"
BG_BAR = "\033[48;5;236m"


def _char_width(ch: str) -> int:
    if ord(ch) < 32 or ord(ch) == 127:
        return 0
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _sanitize_text(text: str) -> str:
    out: List[str] = []
    for ch in text.replace("\r", "").replace("\t", "  "):
        if ch == "\n":
            out.append(ch)
        elif ord(ch) >= 32 and ord(ch) != 127 and not unicodedata.combining(ch):
            # Keep printable ASCII + single-width Unicode (arrows, dashes, math, accents); replace wide/emoji
            # so box borders stay pixel-aligned in every terminal emulator.
            out.append(ch if _char_width(ch) == 1 else " ")
    return "".join(out)


def _wrap_lines(text: str, width: int, max_lines: int) -> List[str]:
    if width <= 0 or max_lines <= 0:
        return []
    clean = _sanitize_text(text)
    raw_lines = clean.split("\n")[-max_lines * 3 :]
    wrapped: List[str] = []
    for rl in raw_lines:
        if not rl:
            wrapped.append("")
            continue
        cur = rl
        while len(cur) > width:
            cut = cur.rfind(" ", 0, width + 1)
            if cut > width // 3:
                wrapped.append(cur[:cut])
                cur = cur[cut + 1 :]
            else:
                wrapped.append(cur[:width])
                cur = cur[width:]
        wrapped.append(cur)
    return wrapped[-max_lines:]


def reachable(url: str, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_url(
    explicit: Optional[str],
    ssh_host: str,
    tun: Optional[subprocess.Popen],
) -> Tuple[str, Optional[subprocess.Popen]]:
    if explicit:
        return explicit.rstrip("/"), tun
    for u in DEFAULT_URLS:
        if reachable(u, timeout=0.6):
            return u, tun
    local_url = f"http://127.0.0.1:{TUNNEL_LOCAL_PORT}"
    if tun is None or tun.poll() is not None:
        tun = subprocess.Popen(
            [
                "ssh", "-N",
                "-o", "BatchMode=yes",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=20",
                "-L", f"127.0.0.1:{TUNNEL_LOCAL_PORT}:127.0.0.1:{TUNNEL_REMOTE_PORT}",
                ssh_host,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(25):
            if tun.poll() is not None or reachable(local_url, timeout=0.6):
                break
            time.sleep(0.2)
    return local_url, tun


class StreamCard:
    __slots__ = (
        "req_id",
        "active",
        "t0",
        "t_first",
        "t_done",
        "tokens",
        "max_tok",
        "prompt_tok",
        "prefill_done",
        "prefill_total",
        "done_msg",
        "done_tps",
        "buf",
        "recent",
    )

    def __init__(self, req_id: int, prompt_tok: int = 0, max_tok: int = 0) -> None:
        self.req_id = req_id
        self.active = True
        self.t0 = time.monotonic()
        self.t_first = 0.0
        self.t_done = 0.0
        self.tokens = 0
        self.prompt_tok = prompt_tok
        self.max_tok = max_tok
        self.prefill_done = 0
        self.prefill_total = prompt_tok
        self.done_msg = ""
        self.done_tps = 0.0
        self.buf = ""
        self.recent: collections.deque = collections.deque()

    def append(self, text: str, tok_hint: int = 0) -> int:
        now = time.monotonic()
        if self.t_first == 0.0:
            self.t_first = now
        self.prefill_done = self.prefill_total
        prev = self.tokens
        if tok_hint > self.tokens:
            self.tokens = tok_hint
            # If we joined an already-running stream mid-decode, do not count pre-join backlog as 1 step's TPS.
            dt = max(1, (len(text) + 3) // 4) if (prev == 0 and tok_hint > 4) else max(1, self.tokens - prev)
        else:
            dt = max(1, (len(text) + 3) // 4)
            self.tokens += dt
        self.recent.append((now, dt))
        self.buf = (self.buf + text)[-3200:]
        return dt

    def live_tps(self, now: Optional[float] = None) -> float:
        if not self.active:
            if self.done_tps > 0.0:
                return self.done_tps
            if self.t_first > 0.0 and self.t_done > self.t_first and self.tokens > 1:
                return (self.tokens - 1) / max(0.05, self.t_done - self.t_first)
            return 0.0
        if now is None:
            now = time.monotonic()
        while self.recent and (now - self.recent[0][0]) > 3.0:
            self.recent.popleft()
        if not self.recent:
            return 0.0
        tot = sum(d for _, d in self.recent)
        if len(self.recent) == 1:
            span = max(0.5, now - self.t_first)
        else:
            span = max(0.5, min(3.0, now - self.recent[0][0]))
        return tot / span


class LiveGridApp:
    def __init__(self, explicit_url: Optional[str], ssh_host: str, max_cards: int = 16) -> None:
        self.explicit_url = explicit_url
        self.ssh_host = ssh_host
        self.max_cards = max_cards
        self.url = explicit_url.rstrip("/") if explicit_url else DEFAULT_URLS[0]
        self.tun: Optional[subprocess.Popen] = None
        self.cards: Dict[int, StreamCard] = {}
        self.order: List[int] = []
        self.recent_toks: collections.deque = collections.deque()
        self.wave_t0: float = 0.0
        self.health: Dict[str, Any] = {}
        self.connected = False
        self.stop_ev = threading.Event()
        self.redraw_ev = threading.Event()
        self._need_clear = True
        self.lock = threading.Lock()
        self._zero_polls = 0

    def _card(self, rid: int, pt: int = 0, mt: int = 0) -> StreamCard:
        # Detect server restart (req_id reset back to low numbers)
        if self.order and rid < min(self.order) and all(not c.active for c in self.cards.values()):
            self._reset_stale()
        c = self.cards.get(rid)
        if c is None:
            # Drop completed cards from prior waves once a fresh wave begins
            if len(self.order) >= self.max_cards or (self.cards and all(not x.active for x in self.cards.values())):
                dead = [k for k in self.order if not self.cards[k].active]
                for k in dead:
                    self.cards.pop(k, None)
                    self.order.remove(k)
                if not self.cards:
                    self.recent_toks.clear()
                    self.wave_t0 = 0.0
            c = StreamCard(rid, prompt_tok=pt, max_tok=mt)
            self.cards[rid] = c
            self.order.append(rid)
            while len(self.order) > self.max_cards:
                old = self.order.pop(0)
                self.cards.pop(old, None)
        else:
            if pt and not c.prompt_tok:
                c.prompt_tok = pt
                if not c.prefill_total:
                    c.prefill_total = pt
            if mt and not c.max_tok:
                c.max_tok = mt
        return c

    def _reset_stale(self) -> None:
        self.cards.clear()
        self.order.clear()
        self.recent_toks.clear()
        self.wave_t0 = 0.0

    def _on_event(self, ev: Dict[str, Any]) -> None:
        rid = ev.get("req_id")
        if rid is None:
            return
        rid = int(rid)
        et = ev.get("type", "")
        now = time.monotonic()
        with self.lock:
            if et == "start":
                # If a fresh server started with req_id <= existing active ids, reset cleanly
                if self.order and rid in self.cards and not self.cards[rid].active:
                    self._reset_stale()
                self._card(rid, int(ev.get("prompt_tokens", 0)), int(ev.get("max_tokens", 0)))
            elif et == "prefill":
                c = self._card(rid, int(ev.get("total", 0)), 0)
                c.prefill_done = int(ev.get("done", c.prefill_done))
                c.prefill_total = max(c.prefill_total, int(ev.get("total", c.prefill_total)))
            elif et in ("content", "reasoning"):
                txt = ev.get("text", "")
                if txt:
                    c = self._card(rid)
                    dt = c.append(txt, int(ev.get("tokens", 0)))
                    if self.wave_t0 == 0.0:
                        self.wave_t0 = now
                    self.recent_toks.append((now, dt))
            elif et == "tool_call":
                c = self._card(rid)
                dt = c.append(f"\n[tool] {json.dumps(ev.get('tool_call', {}), ensure_ascii=False)}\n")
                if self.wave_t0 == 0.0:
                    self.wave_t0 = now
                self.recent_toks.append((now, dt))
            elif et == "done":
                c = self.cards.get(rid)
                if c is not None:
                    c.active = False
                    c.t_done = now
                    gen = int(ev.get("generated_tokens", c.tokens))
                    tps = float(ev.get("tok_per_sec", c.live_tps(now)))
                    acc = ev.get("mtp_accept_rate")
                    acc_s = f" acc={acc*100:.0f}%" if isinstance(acc, (int, float)) else ""
                    c.tokens = gen
                    c.done_tps = tps
                    c.done_msg = f"DONE {gen}t @ {tps:.1f}t/s{acc_s}"

    def _sse_thread(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.url, self.tun = ensure_url(self.explicit_url, self.ssh_host, self.tun)
                req = urllib.request.Request(f"{self.url}/tap", headers={"Accept": "text/event-stream"})
                # Server sends `: keepalive` every 15s -> 45s read timeout prevents spurious idle reconnects.
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    self.connected = True
                    while not self.stop_ev.is_set():
                        raw = resp.readline()
                        if not raw:
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line.startswith("data:"):
                            p = line[5:].strip()
                            if p:
                                try:
                                    self._on_event(json.loads(p))
                                except Exception:
                                    pass
            except Exception:
                self.connected = False
                self.stop_ev.wait(1.0)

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
                            for c in self.cards.values():
                                if c.active:
                                    c.active = False
                                    c.t_done = time.monotonic()
                                    if not c.done_msg:
                                        c.done_msg = "idle"
                    else:
                        self._zero_polls = 0
            except Exception:
                pass
            self.stop_ev.wait(2.5)

    def _term_size(self) -> Tuple[int, int]:
        try:
            sz = os.get_terminal_size(sys.stdout.fileno())
            return max(24, sz.columns), max(8, sz.lines)
        except Exception:
            sz = shutil.get_terminal_size((160, 48))
            return max(24, sz.columns), max(8, sz.lines)

    def _render(self) -> str:
        cols, rows = self._term_size()
        now = time.monotonic()
        with self.lock:
            while self.recent_toks and (now - self.recent_toks[0][0]) > 3.0:
                self.recent_toks.popleft()
            if self.recent_toks:
                span = max(0.5, min(3.0, now - max(self.wave_t0, self.recent_toks[0][0])))
                agg_tps = sum(d for _, d in self.recent_toks) / span
            else:
                agg_tps = 0.0
            cards = [self.cards[k] for k in self.order if k in self.cards]
            h = dict(self.health)
            conn = self.connected

        active_n = sum(1 for c in cards if c.active)
        prefill_n = sum(1 for c in cards if c.active and c.tokens == 0)
        wire = h.get("wire_mode") or ""
        wire_s = f" | {wire}" if wire else ""
        ple = h.get("ple_cache_stats") or {}
        ple_s = f"PLE {ple['hit_rate']*100:.1f}%" if "hit_rate" in ple else "PLE --"
        rss = h.get("rank_peak_rss_gb") or {}
        rss_s = f"RSS {rss.get('r0',0):.1f}/{rss.get('r1',0):.1f}/{rss.get('r2',0):.1f}/{rss.get('r3',0):.1f}G" if rss else ""
        conc_s = f"conc={active_n}" + (f" ({prefill_n} pref)" if prefill_n else "")
        badge_txt = "LIVE" if conn else "RECONNECTING"
        badge_col = GREEN if conn else RED
        plain_hdr = f" Qwen4 4-Node Ring [{badge_txt}] | {conc_s}{wire_s} | agg={agg_tps:5.1f} tok/s | {ple_s} | {rss_s} | Ctrl-b d "
        plain_hdr = plain_hdr[:cols].ljust(cols)
        hdr_colored = plain_hdr.replace(f"[{badge_txt}]", f"[{badge_col}{badge_txt}{RST}{BG_BAR}]", 1)
        screen_lines: List[str] = [f"{BG_BAR}{BOLD}{hdr_colored}{RST}"]

        body_rows = max(1, rows - 1)
        if not cards:
            act_h = int(h.get("active_requests", 0) or 0)
            if act_h > 0:
                msg = f"  Connected to {self.url}/tap — {act_h} active request(s) in flight (waiting for next token/wave)..."
            else:
                msg = f"  Connected to {self.url}/tap — idle, waiting for requests..."
            screen_lines.append(f"{DIM}{msg[:cols]}{RST}")
        else:
            n = len(cards)
            if n == 1 or cols < 44:
                grid_cols = 1
            elif n <= 4 or cols < 96:
                grid_cols = 2
            else:
                grid_cols = 4
            grid_rows = max(1, math.ceil(n / grid_cols))
            while grid_rows * 3 > body_rows and grid_cols < n and cols // (grid_cols + 1) >= 16:
                grid_cols += 1
                grid_rows = max(1, math.ceil(n / grid_cols))
            max_visible = max(1, (body_rows // 3) * grid_cols)
            vis_cards = cards[:max_visible]
            n = len(vis_cards)
            grid_rows = max(1, math.ceil(n / grid_cols))
            gap = 1 if grid_cols > 1 else 0
            cell_w = max(12, (cols - gap * (grid_cols - 1)) // grid_cols)
            cell_h = max(3, body_rows // grid_rows)
            inner_w = max(8, cell_w - 2)
            inner_h = max(1, cell_h - 2)

            def fmt_card(c: Optional[StreamCard]) -> List[str]:
                if c is None:
                    return [" " * cell_w] * cell_h
                is_prefilling = c.active and c.tokens == 0
                if c.done_msg:
                    title = f"#{c.req_id} {c.done_msg}"
                    bc = GREEN
                elif is_prefilling:
                    if c.prefill_total > 0 and c.prefill_done > 0:
                        pct = min(100, int(100 * c.prefill_done / c.prefill_total))
                        title = f"#{c.req_id} prefill {c.prefill_done}/{c.prefill_total} ({pct}%)"
                    elif c.prompt_tok > 0:
                        title = f"#{c.req_id} prefill {c.prompt_tok}t ({now - c.t0:.0f}s)"
                    else:
                        title = f"#{c.req_id} prefill ({now - c.t0:.0f}s)"
                    bc = YELLOW
                else:
                    lim = f"/{c.max_tok}" if c.max_tok else ""
                    title = f"#{c.req_id} {c.live_tps(now):4.1f}t/s {c.tokens}{lim}"
                    bc = CYAN
                t_trim = title[: max(1, inner_w - 1)]
                top = f"{bc}┌─{BOLD}{t_trim}{RST}{bc}" + "─" * max(0, inner_w - len(t_trim) - 1) + f"┐{RST}"
                bot = f"{bc}└" + "─" * inner_w + f"┘{RST}"

                if is_prefilling and not c.buf:
                    vis = []
                    if c.prefill_total > 0 and inner_w >= 14:
                        frac = min(1.0, c.prefill_done / max(1, c.prefill_total))
                        bar_w = max(6, min(inner_w - 10, 24))
                        filled = int(round(frac * bar_w))
                        bar = "#" * filled + "-" * (bar_w - filled)
                        vis.append(f"[{bar}] {int(frac*100):3d}%")
                        vis.append(f"Prompt: {c.prefill_total:,} tok | {now - c.t0:.1f}s")
                    else:
                        vis.append(f"Prefilling... ({now - c.t0:.1f}s)")
                else:
                    vis = _wrap_lines(c.buf, inner_w, inner_h)
                while len(vis) < inner_h:
                    vis.append("")
                lines = [top]
                body_col = YELLOW if (is_prefilling and not c.buf) else WHITE
                for ln in vis[:inner_h]:
                    ln_c = ln[:inner_w]
                    pad = inner_w - len(ln_c)
                    lines.append(f"{bc}│{RST}{body_col}{ln_c}{RST}" + (" " * max(0, pad)) + f"{bc}│{RST}")
                lines.append(bot)
                return lines

            sep = " " * gap
            for gr in range(grid_rows):
                row_cards = [
                    fmt_card(vis_cards[gr * grid_cols + gc] if (gr * grid_cols + gc) < n else None)
                    for gc in range(grid_cols)
                ]
                for y in range(cell_h):
                    if len(screen_lines) >= rows:
                        break
                    screen_lines.append(sep.join(rc[y] for rc in row_cards))

        while len(screen_lines) < rows:
            screen_lines.append("")
        screen_lines = screen_lines[:rows]
        prefix = "\033[2J\033[H" if self._need_clear else "\033[H"
        self._need_clear = False
        # DEC Mode 2026 synchronized update + in-place \033[H overwrite -> zero flicker/jitter on every frame.
        return "\033[?2026h" + prefix + "\r\n".join(ln + "\033[K" for ln in screen_lines) + "\033[?2026l"

    def run(self) -> None:
        def _on_winch(_sig, _frame) -> None:
            self._need_clear = True
            self.redraw_ev.set()

        if hasattr(signal, "SIGWINCH"):
            signal.signal(signal.SIGWINCH, _on_winch)
        threading.Thread(target=self._sse_thread, daemon=True).start()
        threading.Thread(target=self._health_thread, daemon=True).start()
        # Alternate screen + disable autowrap (\033[?7l) so resizes never scroll or corrupt borders.
        sys.stdout.write("\033[?1049h\033[?25l\033[?7l")
        sys.stdout.flush()
        try:
            while not self.stop_ev.is_set():
                try:
                    frame = self._render()
                    sys.stdout.write(frame)
                    sys.stdout.flush()
                except Exception:
                    self._need_clear = True
                self.redraw_ev.wait(0.20)
                self.redraw_ev.clear()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_ev.set()
            sys.stdout.write("\033[?7h\033[?25h\033[0m\033[?1049l")
            sys.stdout.flush()
            if self.tun is not None:
                try:
                    self.tun.terminate()
                except Exception:
                    pass


def tmux_bin() -> str:
    return shutil.which("tmux") or "tmux"


def _session_exists(tb: str, session: str) -> bool:
    r = subprocess.run([tb, "has-session", "-t", session], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def main() -> None:
    p = argparse.ArgumentParser(description="Live multi-request ANSI grid watcher for the 4-node Qwen4 MLX ring.")
    p.add_argument("--url", type=str, default=os.environ.get("QWEN4_URL") or None)
    p.add_argument("--ssh-host", type=str, default=DEFAULT_SSH_HOST)
    p.add_argument("--session", type=str, default="qwen4-live")
    p.add_argument("--max-panes", type=int, default=16)
    p.add_argument("--no-attach", action="store_true")
    p.add_argument("--restart", action="store_true", help="Reload watcher in-place without disconnecting clients")
    p.add_argument("--inline", action="store_true")
    args = p.parse_args()

    if args.inline:
        signal.signal(signal.SIGINT, lambda *_: None)  # Keep session alive on stray Ctrl-C; detach with Ctrl-b d
        LiveGridApp(args.url, args.ssh_host, args.max_panes).run()
        return

    tb = tmux_bin()
    script = os.path.abspath(__file__)
    inner_cmd = f"{sys.executable} -u {script} --inline --ssh-host {args.ssh_host} --max-panes {args.max_panes}"
    if args.url:
        inner_cmd += f" --url {args.url}"

    exists = _session_exists(tb, args.session)
    if exists and args.restart:
        # Reload in-place so attached terminals stay connected without interruption.
        subprocess.run([tb, "respawn-pane", "-k", "-t", f"{args.session}:0.0", inner_cmd], check=True)
        subprocess.run([tb, "set-option", "-t", args.session, "status", "off"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([tb, "set-option", "-t", args.session, "window-size", "latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif not exists:
        subprocess.run(
            [tb, "new-session", "-d", "-x", "220", "-y", "56", "-s", args.session, "-n", "qwen4", inner_cmd],
            check=True,
        )
        subprocess.run([tb, "set-option", "-t", args.session, "status", "off"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([tb, "set-option", "-t", args.session, "window-size", "latest"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if args.no_attach:
        print(f"Live grid watcher running in tmux session '{args.session}'.")
        print(f"Attach anytime with:  tmux attach -t {args.session}")
        return
    os.execv(tb, [tb, "attach-session", "-t", args.session])


if __name__ == "__main__":
    main()
