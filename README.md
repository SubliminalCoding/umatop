# umatop — `nvidia-smi` for unified memory

A single-purpose, read-only truth-teller for **unified-memory** boxes (NVIDIA
DGX Spark / GB10, Jetson) where the CPU and GPU share **one** physical RAM pool
and `nvidia-smi` cannot tell you what is eating it.

```
python3 umatop.py            # live auto-refreshing TUI
python3 umatop.py --once     # one snapshot to stdout (great for logs/SSH)
python3 umatop.py --json     # one JSON snapshot (for agents / gating)
```

No dependencies. Python 3.10+ stdlib only (`curses` for the TUI). arm64/aarch64
native. Nothing to install.

---

## Why this tool has to exist on a unified-memory box

On a normal server the GPU has its own VRAM, and `nvidia-smi` gives you an
honest gauge of it. **The DGX Spark (GB10) has no separate VRAM.** The 128 GB is
one pool, shared by the OS, your browser, every process, *and* every model you
load onto the "GPU." A model that "loads onto the GPU" is charged straight out
of the same pool as everything else.

That breaks the two tools an operator reaches for first:

1. **`nvidia-smi` is blind.** On the GB10 it reports memory as `[N/A]` —
   verified on this box, right in umatop's output. There is no honest VRAM
   readout because there is no VRAM.

2. **The cgroup memory controller is half-blind.** The driver hands out unified
   pages that `memory.current` largely does not see. A verified 8 GiB
   `cudaMalloc` moved `memory.current` by only **87 MiB**. So you cannot *cap*
   your way to safety, and you cannot read a cgroup to learn the GPU footprint.

The result is a specific, nasty failure mode: start a heavy model on a
near-full pool, the kernel can't reclaim the GPU-pinned pages, it drags the slow
swapfile in, PSI `full` climbs, and the whole box **livelocks before any clean
GPU-OOM ever fires.** (This is the freeze the `memguard` skill exists to
prevent.)

### The only gauges that tell the truth

| Source | What it honestly reports on UMA |
|---|---|
| `/proc/meminfo` | The real pool. `MemTotal` / `MemAvailable` / `Cached` / `Swap`. **GPU allocations live in this number** — there is no other place to look. |
| `/proc/pressure/memory` | PSI. `some`/`full` × avg10/60/300. `full` climbing is the *pre-freeze* signal — the kernel stalling on reclaim. |
| cgroup v2 `memory.current` / `memory.max` | Per-slice **host-visible** accounting — which service/scope holds the RAM the cgroup *can* see. Complements meminfo; does not replace it. |
| `/proc/<pid>/statm` | Top consumers by RSS, so you can name the process. |

`umatop` unifies all four into one live view, and computes the one number that
actually governs whether you can start another model:

> **projected-free = `MemAvailable` + `SwapFree`**

with a plain-English verdict like *"~62 GB headroom to safely start another
model (pool is green)."*

---

## What you see

```
umatop — unified-memory truth-teller   16:31:37   [GREEN]
==============================================================================
POOL    121.7G total (ONE shared CPU+GPU pool — no separate VRAM)
  used   56.1G  avail   65.6G  [████████████████████░░░░░░░░░░░░░░░░░░░] 46.1%
  cached   38.4G  buffers    2.2G  free   24.9G  dirty    0.0G
SWAP     16.0G total  used   11.3G  free    4.7G  [██████████████░░░░░░] 70.5%
PSI    some avg10   0.0  avg60   0.0  avg300   0.0   (any task stalled on memory)
       full avg10   0.0  avg60   0.0  avg300   0.0   (ALL stalled — pre-freeze signal)
------------------------------------------------------------------------------
VERDICT [GREEN]  ~61.6 GB headroom to safely start another model (green; 70.3G free)
nvidia-smi says: [N/A], [N/A]   <- intentionally IGNORED (blind on UMA; see README)
------------------------------------------------------------------------------
TOP CGROUPS by memory.current (host-visible; GPU driver pages mostly invisible here)
    57.4G  cap  unlimited      …-1000.slice/user@1000.service/app.slice
    25.7G  cap  unlimited      system.slice
    14.9G  cap  unlimited      system.slice/ollama.service
     3.9G  cap      24.0G (16.1% of cap)  system.slice/hq-turboscribe.service
TOP PROCESSES by RSS
     7.2G   483531  Isolated Web Co
     4.3G   682655  firefox
     2.3G     2789  uvicorn
```

The header, `VERDICT`, and the `nvidia-smi` line are colored green / yellow /
red by the pool's live state.

## Green / yellow / red

The state agrees with `memguard`'s admission ladder so the two never disagree:

- **RED** — `full` PSI avg10 ≥ 40 (kernel actively stalling), **or**
  `MemAvailable < 8 GB` while `SwapFree < 4 GB`, **or** `MemAvailable < 4 GB`.
  *Do not start anything.*
- **YELLOW** — early PSI pressure (`some` avg10 ≥ 15 or `full` avg10 ≥ 5),
  **or** projected-free < 16 GB, **or** `SwapFree < 4 GB`. *Caution; one
  GPU-heavy app at a time.*
- **GREEN** — comfortable headroom, no pressure.

All thresholds are env-overridable (`UMATOP_SOFT_GB`, `UMATOP_HARD_GB`,
`UMATOP_FLOOR_GB`, `UMATOP_SWAP_MIN_GB`, `UMATOP_PSI_*`) so umatop tracks a
retuned memguard.

## Why `nvidia-smi` is intentionally NOT used

umatop calls `nvidia-smi` **exactly once**, and **only to display what it
claims** — so you can see, in-line, that the tool you'd normally trust returns
`[N/A]` here. That value is never used for any decision (`--json` exposes
`"nvidia_smi_used_for_decisions": false`). Every number that drives the verdict
comes from `/proc` and cgroup v2. If `nvidia-smi` isn't installed, umatop says
so and carries on — nothing depends on it.

## Safety

Strictly **read-only observability**. umatop never allocates memory, never
starts a process, never loads a model, and never writes to `/sys` or `/proc`.
It parses kernel accounting files and displays them.

## Flags

```
--once             one snapshot, then exit (auto-selected when stdout isn't a TTY)
--json             one JSON snapshot (implies --once) — for agents / gating
-n, --interval S   TUI refresh interval, seconds (default 2)
-t, --top N        how many top cgroups / processes to show (default 8)
```

In the TUI: `q` / `Esc` quits.

## Companions

- **`memguard`** skill — the admission gate that *acts* on this truth (refuses /
  queues / degrades a launch that won't fit, enforces the one-GPU-heavy-app
  mutex). umatop is the watchable gauge behind that gate.
- **`system-performance-remediation`** skill — recovery once the box is
  *already* thrashing.

## How it works (one file)

Everything is in [`umatop.py`](umatop.py), heavily commented:

- `read_meminfo` / `read_psi` / `read_cgroups` / `read_top_procs` — pure,
  side-effect-free `/proc` + `/sys/fs/cgroup` parsers.
- `Snapshot` — derives `projected_free`, the green/yellow/red `state`, and the
  plain-English `headroom_line`.
- `render_plain` (snapshot / non-TTY), `run_tui` (curses live view),
  `render_json` (agents).
```
