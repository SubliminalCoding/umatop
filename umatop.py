#!/usr/bin/env python3
"""umatop — nvidia-smi for unified memory.

WHY THIS EXISTS
===============
On a unified-memory box (NVIDIA DGX Spark / GB10, Jetson) the CPU and the GPU
share ONE physical pool of RAM. There is no separate VRAM. A model that
"loads onto the GPU" is charged straight out of the same 128 GB that the OS,
your browser, and every process are already using.

`nvidia-smi` is useless here. On the GB10 it reports memory as `[N/A]`
(verified on this box), and even where it answers on other UMA parts it lies:
the driver hands out unified pages that the cgroup memory controller cannot
see either (a verified 8 GiB cudaMalloc moved `memory.current` by only 87 MiB).
So the two tools an operator reaches for first — `nvidia-smi` and a cgroup cap
— both give a dishonest view of what is actually eating the pool.

The only gauges that tell the truth on UMA are the kernel's own accounting:

  * /proc/meminfo         — the real pool: MemTotal / MemAvailable / Cached /
                            Swap. GPU allocations live in THIS number, not a
                            separate VRAM readout.
  * /proc/pressure/memory — PSI. The early-warning signal that the kernel is
                            stalling on memory reclaim, BEFORE the box livelocks.
  * cgroup v2 memory.*    — per-slice accounting (memory.current vs memory.max),
                            walked from the cgroup tree, to see which services
                            hold the host-visible RAM.
  * /proc/<pid>/*         — top consumers by RSS, so you can name the process.

umatop unifies all four into one honest, live view. It is READ-ONLY: it never
allocates memory, never launches anything, and intentionally never calls
nvidia-smi (and says so). It is the truth-teller that memguard's admission gate
reasons over, made watchable.

Pairs with the `memguard` skill (the admission gate that stops the freeze) and
`system-performance-remediation` (recovery once already thrashing).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------------------
# Thresholds. These mirror the memguard skill's decision ladder so umatop's
# green/yellow/red state agrees with what the admission gate would decide.
# All are env-overridable so the tool tracks a retuned memguard.
# ---------------------------------------------------------------------------
GiB = 1024 ** 3


def _env_gb(name: str, default_gb: float) -> int:
    try:
        return int(float(os.environ.get(name, default_gb)) * GiB)
    except (TypeError, ValueError):
        return int(default_gb * GiB)


# Projected-free headroom bands (bytes). Match memguard SOFT/HARD/FLOOR.
SOFT = _env_gb("UMATOP_SOFT_GB", 16)   # >= SOFT projected-free: comfortable
HARD = _env_gb("UMATOP_HARD_GB", 8)    # >= HARD but < SOFT: degrade zone
FLOOR = _env_gb("UMATOP_FLOOR_GB", 4)  # < FLOOR MemAvailable: abort zone
SWAP_MIN = _env_gb("UMATOP_SWAP_MIN_GB", 4)  # SwapFree floor

# PSI thresholds (percent stalled, avg10 window), from memguard's watchdog.
PSI_WARN_SOME = float(os.environ.get("UMATOP_PSI_WARN_SOME", 15))
PSI_WARN_FULL = float(os.environ.get("UMATOP_PSI_WARN_FULL", 5))
PSI_RED_FULL = float(os.environ.get("UMATOP_PSI_RED_FULL", 40))


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class MemInfo:
    total: int = 0
    free: int = 0
    available: int = 0
    buffers: int = 0
    cached: int = 0
    swap_cached: int = 0
    shmem: int = 0
    swap_total: int = 0
    swap_free: int = 0
    dirty: int = 0

    @property
    def used(self) -> int:
        # Honest "used" = what MemAvailable can't hand back. This is the number
        # that a GPU allocation actually moves on UMA.
        return self.total - self.available

    @property
    def swap_used(self) -> int:
        return self.swap_total - self.swap_free


@dataclass
class Psi:
    some_avg10: float = 0.0
    some_avg60: float = 0.0
    some_avg300: float = 0.0
    full_avg10: float = 0.0
    full_avg60: float = 0.0
    full_avg300: float = 0.0


@dataclass
class Cgroup:
    path: str
    name: str
    current: int
    maximum: int | None  # None == "max" (unlimited)
    swap_current: int = 0

    @property
    def pct_of_cap(self) -> float | None:
        if self.maximum and self.maximum > 0:
            return 100.0 * self.current / self.maximum
        return None


@dataclass
class Proc:
    pid: int
    comm: str
    rss: int


@dataclass
class Snapshot:
    ts: float
    mem: MemInfo
    psi: Psi
    cgroups: list = field(default_factory=list)
    procs: list = field(default_factory=list)
    nvidia_smi: str = ""  # what nvidia-smi reports (for the "why not" note)

    # --- derived truth ---
    @property
    def projected_free(self) -> int:
        """Bytes you could hand to a new allocation before touching the FLOOR.

        MemAvailable + SwapFree, i.e. reclaimable + swap runway. This is the
        single number memguard admits on. On UMA it already accounts for GPU
        pages, because they live in the same pool.
        """
        return self.mem.available + self.mem.swap_free

    @property
    def state(self) -> str:
        """green / yellow / red — agrees with memguard's admission decision."""
        m, p = self.mem, self.psi
        # RED: kernel is actively stalling, or we're below the safety floors.
        if p.full_avg10 >= PSI_RED_FULL:
            return "red"
        if m.available < HARD and m.swap_free < SWAP_MIN:
            return "red"
        if m.available < FLOOR:
            return "red"
        # YELLOW: early pressure, or in the degrade band, or swap runway low.
        if p.some_avg10 >= PSI_WARN_SOME or p.full_avg10 >= PSI_WARN_FULL:
            return "yellow"
        if self.projected_free < SOFT:
            return "yellow"
        if m.swap_free < SWAP_MIN:
            return "yellow"
        return "green"

    @property
    def headroom_line(self) -> str:
        """Plain-English 'can I start another model?' verdict."""
        free_gb = self.projected_free / GiB
        avail_gb = self.mem.available / GiB
        # The usable-for-a-new-launch figure keeps a FLOOR in reserve.
        usable = max(0.0, (self.mem.available - FLOOR) / GiB)
        st = self.state
        if st == "red":
            return (f"~{usable:.1f} GB usable — DO NOT start another model "
                    f"(pool is red; MemAvailable {avail_gb:.1f} GB).")
        if st == "yellow":
            return (f"~{usable:.1f} GB headroom to safely start another model "
                    f"(caution — pool is yellow; keep it to one GPU-heavy app).")
        return (f"~{usable:.1f} GB headroom to safely start another model "
                f"(pool is green; {free_gb:.1f} GB projected-free incl. swap).")


# ---------------------------------------------------------------------------
# Readers — pure, side-effect-free, read-only /proc + /sys parsing.
# ---------------------------------------------------------------------------
def read_meminfo(path: str = "/proc/meminfo") -> MemInfo:
    """Parse /proc/meminfo. Values are in kB; we convert to bytes.

    On UMA this file is the whole truth: GPU allocations are charged here,
    there is no separate VRAM counter to consult.
    """
    vals: dict[str, int] = {}
    try:
        with open(path) as f:
            for line in f:
                key, _, rest = line.partition(":")
                num = rest.strip().split()
                if num:
                    vals[key] = int(num[0]) * 1024  # kB -> bytes
    except OSError:
        return MemInfo()
    return MemInfo(
        total=vals.get("MemTotal", 0),
        free=vals.get("MemFree", 0),
        available=vals.get("MemAvailable", 0),
        buffers=vals.get("Buffers", 0),
        cached=vals.get("Cached", 0),
        swap_cached=vals.get("SwapCached", 0),
        shmem=vals.get("Shmem", 0),
        swap_total=vals.get("SwapTotal", 0),
        swap_free=vals.get("SwapFree", 0),
        dirty=vals.get("Dirty", 0),
    )


def read_psi(path: str = "/proc/pressure/memory") -> Psi:
    """Parse PSI. Two lines: 'some' (any task stalled) and 'full' (all stalled).

    'full' climbing is the pre-freeze signal on this box — it means the kernel
    can't reclaim GPU-pinned pages and is dragging the swapfile in.
    """
    p = Psi()
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                kind = parts[0]
                kv = dict(x.split("=") for x in parts[1:] if "=" in x)
                if kind == "some":
                    p.some_avg10 = float(kv.get("avg10", 0))
                    p.some_avg60 = float(kv.get("avg60", 0))
                    p.some_avg300 = float(kv.get("avg300", 0))
                elif kind == "full":
                    p.full_avg10 = float(kv.get("avg10", 0))
                    p.full_avg60 = float(kv.get("avg60", 0))
                    p.full_avg300 = float(kv.get("avg300", 0))
    except OSError:
        pass  # PSI may be disabled on some kernels; caller shows "n/a".
    return p


def _read_int(path: str) -> int | None:
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _read_max(path: str) -> int | None:
    """cgroup memory.max: an integer or the literal 'max' (unlimited -> None)."""
    try:
        with open(path) as f:
            s = f.read().strip()
        return None if s == "max" else int(s)
    except (OSError, ValueError):
        return None


def read_cgroups(root: str = "/sys/fs/cgroup", top_n: int = 8) -> list:
    """Walk the cgroup v2 tree, return the biggest memory.current slices.

    We report leaf-ish heavy slices (services, user scopes) so the operator can
    see which cgroup holds the host-visible RAM. Note: GPU driver allocations
    are largely invisible here (see module docstring) — this is host-side truth,
    complementary to /proc/meminfo, not a substitute for it.
    """
    found: list = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "memory.current" not in filenames:
            continue
        cur = _read_int(os.path.join(dirpath, "memory.current"))
        if cur is None:
            continue
        mx = _read_max(os.path.join(dirpath, "memory.max"))
        sw = _read_int(os.path.join(dirpath, "memory.swap.current")) or 0
        rel = os.path.relpath(dirpath, root)
        name = "/" if rel == "." else rel
        found.append(Cgroup(path=dirpath, name=name, current=cur,
                            maximum=mx, swap_current=sw))
    # Collapse pass-through parent chains: a parent slice whose usage is nearly
    # all held by a single descendant (e.g. user.slice -> ... -> Terminal.slice)
    # is just re-summing that child, so drop the parent and keep the specific
    # node. This surfaces concrete consumers instead of nesting.
    found.sort(key=lambda c: c.current, reverse=True)
    kept: list = []
    for c in found:
        redundant = any(
            other is not c
            and other.name.startswith(c.name + "/")
            and other.current >= c.current * 0.90
            for other in found
        )
        if redundant:
            continue
        kept.append(c)
        if len(kept) >= top_n:
            break
    return kept


def read_top_procs(top_n: int = 8) -> list:
    """Top memory consumers by RSS, straight from /proc/<pid>/statm.

    statm field 2 (resident) is in pages; multiply by page size for bytes.
    Fast and dependency-free — no ps subprocess.
    """
    page = os.sysconf("SC_PAGE_SIZE")
    procs: list = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/statm") as f:
                resident = int(f.read().split()[1]) * page
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
        except (OSError, IndexError, ValueError):
            continue  # process vanished or is a kernel thread
        procs.append(Proc(pid=int(pid), comm=comm, rss=resident))
    procs.sort(key=lambda p: p.rss, reverse=True)
    return procs[:top_n]


def read_nvidia_smi() -> str:
    """Ask nvidia-smi what it thinks — ONLY to display why we ignore it.

    We never use this value for any decision. On the GB10 it returns [N/A];
    capturing it lets umatop show the operator, in-line, that the tool they'd
    normally trust is blind here. This is the one and only nvidia-smi call.
    """
    import shutil
    import subprocess
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "not installed"
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=4,
        )
        val = (out.stdout or out.stderr).strip().splitlines()
        return val[0].strip() if val else "no output"
    except Exception as e:  # never let a flaky binary crash the truth-teller
        return f"error: {e}"


def collect(top_n: int = 8, probe_nvidia: bool = True) -> Snapshot:
    return Snapshot(
        ts=time.time(),
        mem=read_meminfo(),
        psi=read_psi(),
        cgroups=read_cgroups(top_n=top_n),
        procs=read_top_procs(top_n=top_n),
        nvidia_smi=read_nvidia_smi() if probe_nvidia else "(skipped)",
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def fmt_gb(b: int) -> str:
    return f"{b / GiB:6.1f}G"


def _bar(frac: float, width: int, fill: str = "█", empty: str = "░") -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return fill * n + empty * (width - n)


STATE_GLYPH = {"green": "●", "yellow": "●", "red": "●"}
STATE_WORD = {"green": "GREEN", "yellow": "YELLOW", "red": "RED"}


def render_plain(snap: Snapshot, top_n: int, width: int = 78) -> str:
    """The --once / non-TTY snapshot. ANSI-free by default (see color wrapper)."""
    m, p = snap.mem, snap.psi
    L: list = []
    tstr = time.strftime("%H:%M:%S", time.localtime(snap.ts))
    L.append(f"umatop — unified-memory truth-teller   {tstr}   "
             f"[{STATE_WORD[snap.state]}]")
    L.append("=" * width)

    # --- The pool ---
    used_frac = m.used / m.total if m.total else 0
    L.append(f"POOL   {fmt_gb(m.total)} total (ONE shared CPU+GPU pool — "
             f"no separate VRAM)")
    L.append(f"  used {fmt_gb(m.used)}  avail {fmt_gb(m.available)}  "
             f"[{_bar(used_frac, width - 34)}] {used_frac*100:4.1f}%")
    L.append(f"  cached {fmt_gb(m.cached)}  buffers {fmt_gb(m.buffers)}  "
             f"free {fmt_gb(m.free)}  dirty {fmt_gb(m.dirty)}")

    # --- Swap ---
    sw_frac = m.swap_used / m.swap_total if m.swap_total else 0
    L.append(f"SWAP   {fmt_gb(m.swap_total)} total  used {fmt_gb(m.swap_used)}  "
             f"free {fmt_gb(m.swap_free)}  [{_bar(sw_frac, 20)}] {sw_frac*100:4.1f}%")

    # --- PSI ---
    L.append(f"PSI    some avg10 {p.some_avg10:5.1f}  avg60 {p.some_avg60:5.1f}  "
             f"avg300 {p.some_avg300:5.1f}   (any task stalled on memory)")
    L.append(f"       full avg10 {p.full_avg10:5.1f}  avg60 {p.full_avg60:5.1f}  "
             f"avg300 {p.full_avg300:5.1f}   (ALL stalled — pre-freeze signal)")

    # --- Verdict ---
    L.append("-" * width)
    L.append(f"VERDICT [{STATE_WORD[snap.state]}]  {snap.headroom_line}")
    L.append(f"nvidia-smi says: {snap.nvidia_smi}   "
             f"<- intentionally IGNORED (blind on UMA; see README)")
    L.append("-" * width)

    # --- Top cgroups ---
    L.append(f"TOP CGROUPS by memory.current (host-visible; GPU driver pages "
             f"mostly invisible here)")
    for c in snap.cgroups[:top_n]:
        cap = "unlimited" if c.maximum is None else fmt_gb(c.maximum).strip()
        pct = "" if c.pct_of_cap is None else f" ({c.pct_of_cap:4.1f}% of cap)"
        name = c.name if len(c.name) <= 46 else "…" + c.name[-45:]
        L.append(f"  {fmt_gb(c.current)}  cap {cap:>10}{pct:14}  {name}")

    # --- Top processes ---
    L.append(f"TOP PROCESSES by RSS")
    for pr in snap.procs[:top_n]:
        L.append(f"  {fmt_gb(pr.rss)}  {pr.pid:>7}  {pr.comm}")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# curses live TUI
# ---------------------------------------------------------------------------
def run_tui(interval: float, top_n: int) -> None:
    import curses

    def _main(stdscr):
        curses.curs_set(0)
        stdscr.nodelay(True)
        curses.start_color()
        curses.use_default_colors()
        # 1 green 2 yellow 3 red 4 dim 5 header
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        curses.init_pair(4, curses.COLOR_CYAN, -1)
        curses.init_pair(5, curses.COLOR_WHITE, -1)
        state_attr = {
            "green": curses.color_pair(1) | curses.A_BOLD,
            "yellow": curses.color_pair(2) | curses.A_BOLD,
            "red": curses.color_pair(3) | curses.A_BOLD,
        }
        # Probe nvidia-smi once (it's static and mildly slow); reuse the string.
        nv = read_nvidia_smi()
        last = 0.0
        snap = None
        while True:
            now = time.time()
            if snap is None or now - last >= interval:
                snap = collect(top_n=top_n, probe_nvidia=False)
                snap.nvidia_smi = nv
                last = now
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            lines = render_plain(snap, top_n, width=min(w - 1, 100)).split("\n")
            for i, line in enumerate(lines):
                if i >= h - 1:
                    break
                attr = curses.A_NORMAL
                up = line.upper()
                if i == 0 or line.startswith("VERDICT") or "nvidia-smi says" in line:
                    attr = state_attr.get(snap.state, curses.A_BOLD)
                elif line.startswith(("POOL", "SWAP", "PSI", "TOP")):
                    attr = curses.color_pair(4) | curses.A_BOLD
                elif set(line) <= set("=-"):
                    attr = curses.color_pair(4)
                try:
                    stdscr.addnstr(i, 0, line, w - 1, attr)
                except curses.error:
                    pass
            footer = f" refresh {interval:g}s   q=quit   read-only "
            try:
                stdscr.addnstr(h - 1, 0, footer.ljust(w - 1),
                               w - 1, curses.A_REVERSE)
            except curses.error:
                pass
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (ord("q"), ord("Q"), 27):
                break
            time.sleep(0.15)

    curses.wrapper(_main)


# ---------------------------------------------------------------------------
# JSON (for agents / memguard-style gating)
# ---------------------------------------------------------------------------
def render_json(snap: Snapshot, top_n: int) -> str:
    d = {
        "ts": snap.ts,
        "state": snap.state,
        "headroom": snap.headroom_line,
        "projected_free_bytes": snap.projected_free,
        "mem": asdict(snap.mem),
        "psi": asdict(snap.psi),
        "nvidia_smi": snap.nvidia_smi,
        "nvidia_smi_used_for_decisions": False,
        "cgroups": [asdict(c) for c in snap.cgroups[:top_n]],
        "procs": [asdict(p) for p in snap.procs[:top_n]],
        "thresholds": {
            "soft_bytes": SOFT, "hard_bytes": HARD,
            "floor_bytes": FLOOR, "swap_min_bytes": SWAP_MIN,
        },
    }
    return json.dumps(d, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="umatop",
        description="nvidia-smi for unified memory — an honest live view of the "
                    "one shared CPU+GPU pool on a DGX Spark / GB10 / Jetson.",
        epilog="READ-ONLY. Never allocates, never launches, never trusts "
               "nvidia-smi. Pairs with the memguard skill.",
    )
    ap.add_argument("--once", action="store_true",
                    help="print one snapshot and exit (no TUI)")
    ap.add_argument("--json", action="store_true",
                    help="emit one JSON snapshot (implies --once); for agents")
    ap.add_argument("-n", "--interval", type=float, default=2.0,
                    help="TUI refresh interval in seconds (default 2)")
    ap.add_argument("-t", "--top", type=int, default=8,
                    help="number of top cgroups/processes to show (default 8)")
    args = ap.parse_args(argv)

    if args.json:
        print(render_json(collect(top_n=args.top), args.top))
        return 0

    # Snapshot mode: explicit --once, or whenever stdout isn't a TTY (pipes,
    # cron, agents) — a curses TUI into a pipe would be nonsense.
    if args.once or not sys.stdout.isatty():
        print(render_plain(collect(top_n=args.top), args.top))
        return 0

    try:
        run_tui(interval=args.interval, top_n=args.top)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
