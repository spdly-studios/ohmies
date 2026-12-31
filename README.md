# Ohmies — Resistance is Futile

> Source-available, GPU-accelerated PCB auto-placement, 1–4 layer routing, silkscreen, SI/PI, and DFM studio for **KiCad 10**

Ohmies automates the tedious parts of PCB layout directly inside KiCad 10 (and via standalone CLI/GUI): **circuit-aware placement, universal GPU/CPU routing, copper pouring, collision-free silkscreen, controlled impedance, signal/power integrity analysis, IPC standards audits, and JLCPCB / PCBWay / Custom DFM configs**.

Ohmies is source-available under the PolyForm Noncommercial License 1.0.0, not open source. You may read it, run it, change it and share it for any noncommercial purpose, including use by charities, educational institutions, public research organisations, public safety or health organisations, environmental protection organisations and government institutions. Commercial use needs a separate licence from the licensor. One file, `ohmies/kicad_swig.py`, is licensed GPL-3.0-or-later because it imports KiCad's `pcbnew`. The terms are in [LICENCE](LICENCE).

The plugin exposes two KiCad toolbar actions: **Ohmies** for placement, routing,
pour, silkscreen, and audits, and **Ohmies 3D RT** for the standalone GPU
path-traced PCB viewer.

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Installation (Windows/Linux/macOS), CLI reference, design config sets, universal GPU/CPU fallback chain, architecture, and troubleshooting |
| [labels.html](labels.html) | Interactive web Net Labels Reference (for GitHub Pages / HTTP preview) |
| [net-labels.html](net-labels.html) | Offline Net Labels Guide opened by the KiCad plugin |
| [index.html](index.html) | Project website (published by GitHub Pages from `main` / repository root to https://ohmies.spdly.ro.to/) |
| [SPEC.md](SPEC.md) | Product & technical specification |
| [todo.md](todo.md) | The build list: what is next, why, and how to know it is done |
| [LICENCE](LICENCE) | PolyForm Noncommercial License 1.0.0 (source-available, not open source) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | What a contribution means, and how to send one |

---

## Key Capabilities

### 1. Circuit-Aware Auto-Placement (`ohmies/placer.py`)
- **True `Edge.Cuts` polygon containment**: Handles rectangles, chained segments, arcs, circles, and chamfered/L-shaped polygons so every unlocked footprint stays strictly inside your configured edge margin.
- **Exact asymmetric courtyards**: Uses real KiCad `F.CrtYd` / `B.CrtYd` bounds to prevent overlapping courtyards and merged drill holes.
- **Functional floorplanning**: Netlist-driven edge connectors ordered by the pins they connect to, protection devices beside connectors, power-stage flow (`regulator → inductor → bulk caps`), `anchor_ic` selection (NPTH-safe so modules like ESP32 DevKit are never misclassified as mounting holes), crystals/load caps against the clock pins, and 1-to-1 decoupling caps that report the loop inductance of each pair in nH.
- **Multi-objective refine**: weighted HPWL (clock 3.0, high-speed 2.4, analog 1.8, power 1.5, ground 0.8) plus shared `mst_edges` ratsnest crossings (skipping GND and `>20`-pad global rails), a four-orientation search per footprint, zero-drift snapshot/restore (`_snapshot_fp`, `_restore_fp`), and a deterministic annealing pass (`_anneal_refine`) with move-delta-scaled temperature, incremental per-net HPWL caching, tethered decoupling/load caps (`max(4.5, dist + 1.0)`), and role-safe swaps that never displace decoupling/load caps, crystals, regulators, switches, connectors, mounting holes, or the anchor IC. Every accepted move stays inside Edge.Cuts with no courtyard overlap and no drill conflict; Step 16 nudges passives off locked anchor ICs/keepouts and Step 22 verifies residuals across all footprints at the caller's edge margin.
- **Rigid keepout synchronization**: Footprint-embedded keepout polygons (e.g., ESP32 RF antenna zones) move and rotate rigidly with their parent footprint during placement, preview, routing, pouring, and silkscreen.

### 2. Universal GPU + CPU 1–4 Layer Router (`ohmies/router.py`, `ohmies/gpu_backend.py`)
- **Hardware fallback chain** (no vendor lock-in):
  1. **WebGPU / WGSL (`wgpu`)** — tries every discovered hardware adapter in priority order: Discrete GPUs (NVIDIA, AMD, Intel Arc) via Vulkan / Metal / D3D12 → Integrated GPUs (Intel, AMD, Apple Silicon) → OpenGL / GLES.
  2. **CUDA (`cupy`)** — optional fallback if installed and no WebGPU adapter initializes.
  3. **Vectorized NumPy CPU fallback** — guaranteed universal on Windows, Linux, and macOS (x86/ARM) with zero GPU drivers required.
- **Negotiated-congestion rip-up & reroute**: MST decomposition (decoupling-first), inward pad escape bridges for border-hugging headers, surgical rip-up/reroute rescue passes (`scipy.ndimage.label` excludes the target pad's full connected copper island), neutral direction penalties on 1L/2L (`1.28×` H/V discipline only on 3L+ with reference planes), and strict **0-via enforcement in 1L mode**.
- **Via discipline & layer rules**: keeps the configured via cost consistent across primary passes (rescue uses `max(12.0, via_cost * 0.65)`), compares 0-via single-layer routes against mixed-layer routes (accepting single-layer when `len <= mixed * 1.15 + 1.0 mm`, or `1.25 + 1.5 mm` for primary diff-pair legs), honors `NetRule.preferred_layers` (soft `+2.0` penalty) and `NetRule.max_vias == 0` (no vias on primary passes), performs `cost_grid`-aware backtracking with full-span keepout checks, and collapses consecutive multi-layer hops at the same `(x, y)` into one through-hole via. Polish reroutes up to 40 via-using or detoured connections.
- **Cost fields per expansion**: clearance/keepout block mask, crosstalk proximity field scaled by an SI weight that decays across passes, via cost, and bend cost, computed directly in NumPy without dead congestion arrays. Connections that fail a pass move to the front of the next one and raise the history cost around them (excluding pad cells).
- **Length matching**: trombone meanders on the shorter side of differential pairs and matched bus groups, using chamfer-compensated height bisection (targeting `≤ 0.03 mm` error), edge margins, post-chamfer clearance checks, and grid rebuilds after each accepted meander.
- **Differential pairs routed as pairs**: the second side is laid beside the first at the gap the impedance solver chose, offset sideways and verified with exact segment-segment clearance (`_seg_seg_distance_mm`) plus self-intersection checks instead of double-quantized grid masking, so the run stays parallel and the meander pass has almost no skew left to fix. Coupled pairs are protected during polish and rescue, winning-pass coupled/fallback counts are committed accurately, and when the offset has no room the pair falls back to independent routing and says so (`--no-diff-coupling` turns it off).
- **Re-routes a board that already has copper**: tracks and vias already on the board are kept, treated as obstacles for every other net and as connection targets for their own, so a second run only fills the gaps and never throws away a hand edit (`ohmies/connectivity.py`). `--reroute <NET>` names a net to replace anyway.
- **A DRC fix pass**: width and clearance findings are repaired in bounded rounds - a narrow track is widened to its rule, a clearance violation is cleared by re-routing the shorter of the two nets on its own - and each repair is re-checked before it is kept (`ohmies/drc_fix.py`). Anything it cannot repair is reported with the reason, never silently dropped.
- **Per-project intent file**: `ohmies.intent.json` beside the board sets net width, clearance, layers, diff pairing and gap, keepouts, fixed parts, and which nets a run may touch (`ohmies/intent.py`). Unknown keys and unknown net names are errors, not silent no-ops.
- **Clean 45° geometry**: Bend-aware backtracking, full-span octilinear shortcutting, iterative double-turn collapse, chamfering, and collinear merging.
- **3D-model-safe KiCad Apply & S-expr safety**: On `kipy` 0.9.3, live IPC updates skip untouched footprints/silkscreen, restore any `Footprint3DModel` (library or local) or extra definition items stripped by `orientation.setter`, verify serialized model payloads before `push_commit` (dropping the commit on any loss), preserve locked tracks/vias and real via spans, track per-stage dirty flags, and apply all dirty stages in one undoable commit (`apply_all_via_ipc`). Standalone `.kicad_pcb` writes use quote-aware S-expression parsing, KiCad 10 inline `(net "name")` preservation, atomic temp-file replacement, idempotent `Ohmies_*`/`ViaPath_*` pours, and `save_silkscreen_kicad_pcb`.

### 3. Design Config Sets (`ohmies/fab_presets.py`, `ohmies/jlcpcb.py`)
Select presets directly from the **CONFIG SET** dropdown on the **Board** tab without silently overwriting manual edits:

| Family | Presets | Key Defaults |
| :--- | :--- | :--- |
| **Custom** | `Custom (0.30mm Sig / 0.50mm Pwr)` (default) | `0.30 mm` signal · `0.50 mm` power · `0.20 mm` clearance · `2.00 mm` edge — live-editable and saved via **Save as Custom** (`~/.ohmies_custom_config.json`) |
| **Adaptive** | `Adaptive Auto (Smart IPC + DFM)` | Profiles area, pad density, minimum pad pitch, SMD ratio, highest rail, and mixed-signal/high-speed/switching content, then sets the routing grid (0.10–0.175 mm), IPC-2221B clearance, via cost, rip-up budget, and IPC-7351B density tier |
| **JLCPCB Set** | `1L_STD_1OZ`, `2L_STD_1OZ`, `2L_STD_2OZ`, `2L_THIN_08`, `4L_7628_1OZ`, `4L_3313_1OZ`, `4L_1080_1OZ`, `4L_7628_2OZ` | Zero-fee standard tolerances, controlled-impedance stackups, and `0–100` cost-tier auditor (`Standard ($2 Promo)`, `Standard`, `Extra Fee`, `CAM Fail`) |
| **PCBWay Set** | `PCBW_2L_1OZ` (6/6 mil), `PCBW_2L_2OZ` (2 oz), `PCBW_2L_ADV` (4/4 mil), `PCBW_4L_STD` | Real PCBWay trace/space, via, and stackup limits |

### 4. Copper Pour, Keepouts & Silkscreen
- **Copper pours** (`ohmies/copper_pour.py`): Perpendicular miter-clamped inward polygon offsets for 1L–4L GND/power zones matching your configured edge margin and auto-refilled in KiCad.
- **Silkscreen placement** (`ohmies/silkscreen.py`):
  - Separate `F.SilkS` and `B.SilkS` collision sets (only THT/NPTH holes, vias, and component-forbidding keepouts block both sides).
  - Glyph-aware stroke widths + `0.25 mm` pad clearance + hard zero-under-body enforcement (never hides `J1` under soldered `R1`).
  - Soft copper-only keepout penalty and soft top-track nudge so labels stay tightly paired to their own component.
  - Constrained-first ordering, owner-clarity scoring, font stepping (`1.0 → 0.85 → 0.80 mm`), and Pass-2 blocker swap/relaxation.
  - Matches KiCad scale accurately in preview (including rotated `90°` labels).

### 5. Impedance, SI/PI & IPC Standards
- **Net classification** (`ohmies/net_classifier.py`, `ohmies/label_spec.json`): 17 semantic net classes feeding 13 engineering wire profiles.
- **Impedance solvers** (`ohmies/impedance.py`): Microstrip, stripline, elliptic-integral CPWG, and edge-coupled differential pairs (`50 Ω`, `75 Ω`, `90 Ω`, `100 Ω`, `120 Ω`).
- **SI/PI analyzer** (`ohmies/si_analyzer.py`) & **IPC standards engine** (`ohmies/standards_engine.py`): Aligned plain-text reports, Markdown/JSON exports, target vs achieved `Z0`/`Zdiff`, skew in mm and ps, 3W/5W crosstalk with parallel-run length and edge gap, return-path continuity, via count with parasitic estimate, IR drop and current density, IPC-2221B voltage clearance, IPC-2152 thermal derating, IPC-2141 Z0 tolerance, IPC-6012 corner geometry, IPC-7351B courtyards, loop inductance estimates, and one-click `kicad-cli` DRC.

### 6. Dark Studio UI (`ohmies/ui/`)
- **Ohmies Palette**: Void `#0B0B0B`, Panel `#151820`, Cream `#F5EDE3`, Copper `#FF7A00` — with green for success/`PASS`, red for errors/`FAIL`, and blue/cyan for layer visualization.
- **4-tab layout**: `Board` · `Rules` · `Design Data` · `Audit & Reports`.
- **Two-row Full Flow widget**: Clickable stage cards (`01 PLACE`, `02 ROUTE`, `03 POUR`, `04 SILK`) above the Copper `EXECUTE FULL FLOW` button.
- **Readable reports**: Color-coded rich-text rendering matching `Signal Integrity` and `Standards · DRC`.
- **Transparent Omega logo** integrated cleanly in the header and toolbar icon (`resources/ohmies_icon.png`).
- **Shortcuts**: `F` fit · `P` auto-place · `R` auto-route · `G` toggle ratsnest · `C` toggle courtyards.

### 7. 3D RT Viewer (`ohmies/raytracer/`, `ohmies/ui/viewer3d_window.py`)
- **Separate KiCad action**: **Ohmies 3D RT** opens the current PCB through the IPC API.
- **Standalone mode**: `ohmies view3d <PATH>` loads a `.kicad_pcb` or `.glb`.
- **GPU visualization**: progressive WGPU path tracing uses the raytracer mesh/BVH scene pipeline, with orbit, pan, zoom, lighting, mask, and camera controls.
- **Collision-free GLB cache & fallback indicator**: exported GLBs are cached by SHA-1 of resolved board path, `mtime_ns`, and file size (`glb_cache_path_for_board`), stale target files are cleared before `kicad-cli` export, and an amber `FALLBACK · N TRIS` badge / `WARNING:` status appears whenever the viewer falls back to procedural 3D boxes.

---

## Verified Performance Snapshot

Measured on a workstation with `NVIDIA GeForce RTX 5060` (results vary by hardware and board density):

| Benchmark | Backend | Result |
| :--- | :--- | :--- |
| `256×256×4` distance field (`261,632` cells) | WGPU (Vulkan) | `6.29–6.69 ms` · `39,176–41,660 cells/ms` |
| `256×256×4` distance field (`261,632` cells) | CPU (NumPy) | `513.59 ms` · `510 cells/ms` |
| `simple_1layer` (2L, `2.0 mm` edge) | WGPU (Vulkan) | `12/12` (100%) · `114.5 mm` · `2` vias · `7/7` silk · `385.4 ms` |
| `complex_1layer` (2L, `2.0 mm` edge) | WGPU (Vulkan) | `37/37` (100%) · `422.7 mm` · `10` vias · `20/20` silk · `1,195.7 ms` |

---

## Quick Start (Generic Paths)

Set `<KICAD_PYTHON>` to the Python interpreter bundled with your KiCad 10 installation (or any Python 3.11+ environment with `requirements.txt` installed):

- **Windows (typical):** `%PROGRAMFILES%\KiCad\10.0\bin\python.exe` (or `<KICAD_INSTALL_DIR>\bin\python.exe`)
- **Linux:** `python3`
- **macOS:** `/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3`

### 1. Install the KiCad 10/11 Plugin (IPC API)

```bash
cd <REPO_DIR>
<KICAD_PYTHON> install_plugin.py
```

This installs Ohmies to `<KICAD_USER_DIR>/plugins/ohmies` and removes any legacy `viapath` / `viapath_swig` plugin folders so KiCad lists only one **Ohmies** entry.

In KiCad 10 PCB Editor:
1. Enable **Preferences → Plugins → Enable KiCad API**.
2. Restart KiCad if already open.
3. Click the **Ohmies** toolbar icon (or **Tools → External Plugins → Ohmies**).

*(Optional legacy SWIG ActionPlugin: `<KICAD_PYTHON> install_plugin.py --with-swig`.)*

### 2. CLI Commands

```bash
# Check GPU/CUDA/CPU fallback chain and run benchmark
<KICAD_PYTHON> -m ohmies gpu-info --size 256 --layers 4

# Auto-place footprints inside Edge.Cuts
<KICAD_PYTHON> -m ohmies place <PCB_FILE> -o <OUTPUT_PCB>

# Route a 1L-4L board and emit .si.md / .si.json reports
<KICAD_PYTHON> -m ohmies route <PCB_FILE> -o <OUTPUT_PCB> --layers 2

# Run JLCPCB DFM & cost-tier audit
<KICAD_PYTHON> -m ohmies jlc-audit <PCB_FILE> --layers 2

# Repair width and clearance findings and report the rest
<KICAD_PYTHON> -m ohmies drc-fix <PCB_FILE> -o <OUTPUT_PCB>

# Validate ohmies.intent.json beside a board
<KICAD_PYTHON> -m ohmies intent <PCB_FILE>

# Launch interactive Ohmies GUI directly on a board file
<KICAD_PYTHON> -m ohmies gui <PCB_FILE>

# Open the standalone GPU path-traced 3D PCB viewer
<KICAD_PYTHON> -m ohmies view3d [<PCB_FILE_OR_GLB>]
```

### 3. Run the Test Suite

```bash
<KICAD_PYTHON> -m pytest -v
```

Current pytest coverage contains **105 test functions** and **107 collected
cases** across **20 test files** (the 3-layer E2E route test is parametrized
over 2, 3, and 4 layers). Coverage includes auto-placement and placer hygiene,
NPTH-safe IC detection, keepout rigid transforms, IPC 3D-model preservation and
locked-item safety, router cost-model and via-discipline guarantees, diff-pair
coupling, existing-copper re-routing, DRC repair, intent files, GPU/CPU parity,
the raytracer, impedance solvers, JLCPCB/PCBWay/Custom config sets, single-bend
& border-margin routing, silkscreen clearance & IPC angle types, IPC standards,
and end-to-end KiCad DRC checks.

---

## Project Structure

```text
<REPO_DIR>/
├── ipc_entry.py                 # KiCad 10/11 IPC API plugin entrypoint
├── ipc_entry_3d.py              # Separate KiCad 10/11 3D RT toolbar entrypoint
├── __init__.py                  # Legacy SWIG ActionPlugin entrypoint
├── plugin.json                  # KiCad IPC plugin manifest (com.ohmies.router)
├── install_plugin.py            # Installs plugins/ohmies and cleans legacy viapath
├── pyproject.toml               # Package metadata & ohmies CLI entrypoint
├── requirements.txt             # Runtime dependencies
├── SPEC.md                      # Product & technical specification
├── resources/ohmies_icon.png    # Transparent segmented Omega logo
├── index.html                   # GitHub Pages landing website (site root)
├── labels.html                  # Interactive web Net Labels Reference
├── net-labels.html              # Offline Net Labels Guide for KiCad plugin
├── styles.css                   # Website stylesheet
├── app.js                       # Website interactions & GSAP choreography
├── DOCUMENTATION.md             # Full install, CLI, presets & architecture docs
├── LICENCE                      # PolyForm Noncommercial License 1.0.0
├── CONTRIBUTING.md              # Contribution terms and pull request rules
├── CNAME                        # GitHub Pages custom domain (ohmies.spdly.ro.to)
├── .nojekyll                    # Serve the site as-is, no Jekyll build
├── assets/                      # Transparent logo, screenshots & label_spec.json
├── ohmies/
│   ├── __main__.py              # CLI (gpu-info, place, route, drc-fix, intent, jlc-audit, gui, view3d)
│   ├── models.py                # Decoupled BoardModel, Pad, Footprint, Track, Via
│   ├── connectivity.py          # Pad/track/via union-find & shared mst_edges helper
│   ├── drc_fix.py               # Bounded width & clearance repair pass
│   ├── intent.py                # ohmies.intent.json schema parser & validator
│   ├── placer.py                # Auto-placer, Edge.Cuts legalizer & keepout sync
│   ├── router.py                # 1-4L router, border escape & bend smoothing
│   ├── router_accel.py          # Vectorized rasterizer & parallel EDT helpers
│   ├── gpu_backend.py           # Universal WebGPU -> CUDA -> NumPy fallback engine
│   ├── fab_presets.py           # Custom 0.3/0.5, Adaptive, JLCPCB & PCBWay sets
│   ├── jlcpcb.py                # JLCPCB profiles, rule optimizer & cost auditor
│   ├── stackup.py               # 1L-4L FR-4 & controlled-impedance stackups
│   ├── net_classifier.py        # Semantic + topology net classification
│   ├── design_rules_db.py       # 13 wire profiles & routing strategy modes
│   ├── impedance.py             # Microstrip, stripline, CPWG & diff solvers
│   ├── power.py                 # IPC-2221 trace sizing & DC IR drop calculator
│   ├── copper_pour.py           # Polygon-inset GND/power pour generator
│   ├── silkscreen.py            # Per-side silkscreen engine + Pass-2 relaxation
│   ├── si_analyzer.py           # SI/PI analyzer + text/Markdown/JSON export
│   ├── standards_engine.py      # IPC-2221B / 2152 / 2141 / 6012 / 7351B audit
│   ├── adaptive_advisor.py      # Density/congestion profiler & rule adapter
│   ├── kicad_ipc.py             # KiCad 10/11 IPC API adapter (kipy)
│   ├── kicad_swig.py            # Legacy KiCad 10 SWIG adapter (pcbnew); GPL-3.0-or-later
│   ├── kicad_sexpr.py           # Headless .kicad_pcb S-expression reader/writer
│   ├── label_spec.json          # 17-class net-label specification (schema v2)
│   ├── raytracer/               # WGPU 3D PCB mesh loading, BVH & path-tracing engine
│   └── ui/                      # theme.py, preview_canvas.py, main_dialog.py
├── test_boards/                 # Synthetic verification boards
└── tests/                       # 105 test functions / 107 collected cases (20 files)
```

---

## Licence

Ohmies is source-available under the PolyForm Noncommercial License 1.0.0 ([LICENCE](LICENCE)). It is not open source.

- Noncommercial use is allowed: personal use, study, hobby projects, and use by charities, educational institutions, public research organisations, public safety or health organisations, environmental protection organisations and government institutions.
- You may change the software and share copies of it, provided the licence terms travel with every copy.
- Commercial use needs a separate licence from the licensor, Shivaprasad V.
- Contributions are accepted under the same terms and are licensed to Shivaprasad V so they can be relicensed, including commercially; see [CONTRIBUTING.md](CONTRIBUTING.md).
- Credit is required when you redistribute: the LICENCE carries `Required Notice: Copyright Shivaprasad V (2026)`, and the licence's Notices clause obliges anyone who passes on a copy to carry that notice with it. When you write about Ohmies, name Ohmies and Shivaprasad V.

`ohmies/kicad_swig.py` is the one exception. It imports `pcbnew`, the KiCad Python module, which is GPL-3.0-or-later code, so that file is licensed GPL-3.0-or-later and carries a GPL SPDX header. Every other file carries `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`.

The package metadata names the same licence: `license = {text = "PolyForm-Noncommercial-1.0.0"}` in [pyproject.toml](pyproject.toml) and `"license": "PolyForm-Noncommercial-1.0.0"` in [plugin.json](plugin.json).
