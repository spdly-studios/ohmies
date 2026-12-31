# Ohmies Documentation

Complete reference for installing, configuring, running, and extending **Ohmies** (KiCad 10/11 IPC plugin, standalone GUI, and headless CLI).

All commands use generic placeholders:
- `<REPO_DIR>` — path to your cloned Ohmies repository
- `<KICAD_PYTHON>` — Python interpreter bundled with KiCad 10 (or a Python 3.11+ venv with `requirements.txt`)
- `<KICAD_USER_DIR>` — KiCad 10 user directory (contains `plugins/`)
- `<PCB_FILE>` — input `.kicad_pcb` path
- `<OUTPUT_PCB>` — output `.kicad_pcb` path

---

## 1. Installation

### Typical Paths by OS

| OS | `<KICAD_PYTHON>` | `<KICAD_USER_DIR>` |
| :--- | :--- | :--- |
| Windows | `<KICAD_INSTALL_DIR>\bin\python.exe` | `%USERPROFILE%\Documents\KiCad\10.0` (or `%USERPROFILE%\OneDrive\Documents\KiCad\10.0`) |
| Linux | `python3` | `~/.local/share/kicad/10.0` |
| macOS | `/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3` | `~/Documents/KiCad/10.0` |

### Install Dependencies (if using a standalone Python venv)

```bash
cd <REPO_DIR>
<KICAD_PYTHON> -m pip install -r requirements.txt
```

Optional accelerators/tooling:
- `pytest>=8.0` for running the test suite
- `cupy-cuda13x>=13.0` (or matching CUDA version) for optional CUDA fallback when WebGPU is unavailable

### Install into KiCad 10 / 11

```bash
cd <REPO_DIR>
<KICAD_PYTHON> install_plugin.py
```

What `install_plugin.py` does:
1. Installs the IPC API plugin into `<KICAD_USER_DIR>/plugins/ohmies`.
2. Copies `plugin.json`, `ipc_entry.py`, `ipc_entry_3d.py`, `requirements.txt`, `README.md`, `ohmies/`, `resources/`, and `net-labels.html`.
3. Removes legacy plugin directories (`plugins/viapath`, `scripting/plugins/viapath`, `scripting/plugins/viapath_swig`, `scripting/plugins/ohmies`, `scripting/plugins/ohmies_swig`) so KiCad shows a single **Ohmies** entry.

Enable in KiCad 10:
1. **Preferences → Plugins → Enable KiCad API**
2. Restart KiCad PCB Editor
3. Launch **Ohmies** for the layout studio or **Ohmies 3D RT** for the path-traced viewer from the toolbar or **Tools → External Plugins**.

### Uninstall

Remove `<KICAD_USER_DIR>/plugins/ohmies` (and `<KICAD_USER_DIR>/scripting/plugins/ohmies_swig` if you installed with `--with-swig`).

---

## 2. Universal GPU & CPU Fallback Chain

`ohmies/gpu_backend.py` picks the fastest working compute backend automatically:

1. **WebGPU / WGSL (`wgpu`)** — enumerates all adapters and attempts each hardware adapter in score order:
   - Discrete GPU (NVIDIA, AMD, Intel Arc)
   - Integrated GPU (Intel Iris/UHD, AMD Radeon iGPU, Apple Silicon)
   - Preferred API order: Vulkan → Metal → D3D12 → OpenGL/GLES
2. **CUDA (`cupy`)** — tried automatically if installed and no WebGPU adapter initializes.
3. **NumPy CPU (vectorized)** — always available on x86/ARM across Windows, Linux, and macOS with no GPU drivers required.

Inspect your machine's selected backend and full fallback chain:

```bash
<KICAD_PYTHON> -m ohmies gpu-info --size 256 --layers 4
```

To force CPU mode on a routing run, pass `--cpu` to `ohmies route`.

---

## 3. Design Config Sets & Adaptive Rules

Presets live in `ohmies/fab_presets.py` and are selectable from **CONFIG SET** on the **Board** tab:

- **Custom (`CUSTOM_03_05`)** — default baseline (`0.30 mm` signal, `0.50 mm` power, `0.20 mm` clearance, `2.00 mm` edge margin). Edit steppers on the **Board** or **Rules** tab and click **Save as Custom** to persist to `~/.ohmies_custom_config.json`.
- **Adaptive (`ADAPTIVE_AUTO`)** — `ohmies/adaptive_advisor.py` profiles the open board and adapts the rules from the measurement: area, pad count and density, minimum pad pitch between different-net pads, SMD ratio, highest net voltage, and whether the design is mixed-signal, high-speed, or switching. It then sets the routing grid (0.10 mm at fine pitch or extreme density up to 0.175 mm on roomy through-hole boards), IPC-2221B clearance for the highest rail, via cost (raised on high-speed boards, 999 on 1 layer), and the rip-up budget, and reports the IPC-7351B density tier and courtyard margin. Each decision is printed with the measurement behind it, so the values are auditable rather than hidden.
- **JLCPCB Set (`JLC_*`)** — 8 profiles across 1L, 2L (1 oz / 2 oz / 0.8 mm thin), and 4L (`7628`, `3313`, `1080`, `7628 2 oz`). Includes `0–100` DFM scoring and cost-tier classification.
- **PCBWay Set (`PCBW_*`)** — `PCBW_2L_1OZ` (6/6 mil), `PCBW_2L_2OZ` (2 oz), `PCBW_2L_ADV` (4/4 mil fine pitch), and `PCBW_4L_STD` (4-layer).

Manual overrides on **Min Clearance**, **Power Trace Width**, **Signal Trace Width**, and **Edge Margin** are preserved during Auto-Place, Auto-Route, and Full Flow (no silent resets).

---

## 4. CLI Reference

```bash
# GPU/CPU backend check & benchmark
<KICAD_PYTHON> -m ohmies gpu-info --size 256 --layers 4

# Auto-place inside Edge.Cuts (keeps owned keepouts synced with rotated footprints)
<KICAD_PYTHON> -m ohmies place <PCB_FILE> -o <OUTPUT_PCB>

# Route a 1L-4L board and generate SI Markdown + JSON reports
<KICAD_PYTHON> -m ohmies route <PCB_FILE> -o <OUTPUT_PCB> --layers 2

# Audit against JLCPCB capabilities and cost tiers
<KICAD_PYTHON> -m ohmies jlc-audit <PCB_FILE> --layers 2

# Launch interactive GUI on any .kicad_pcb file
<KICAD_PYTHON> -m ohmies gui <PCB_FILE>

# Open the standalone 3D RT path-tracing viewer
<KICAD_PYTHON> -m ohmies view3d [<PCB_FILE_OR_GLB>]

# Check the intent file beside a board and print what it sets
<KICAD_PYTHON> -m ohmies intent <PCB_FILE>

# Repair width and clearance findings and report the rest
<KICAD_PYTHON> -m ohmies drc-fix <PCB_FILE> -o <OUTPUT_PCB>
```

### `route` Flags

| Flag | Purpose |
| :--- | :--- |
| `--layers {1,2,3,4}` | Override copper layer count |
| `--er <FLOAT>` | Dielectric constant override |
| `--copper-oz <FLOAT>` | Outer copper weight (oz) |
| `--grid <MM>` | Routing grid step (mm) |
| `--iterations <N>` | Max rip-up & reroute iterations |
| `--clearance <MM>` | Minimum copper-to-copper clearance |
| `--signal-width <MM>` | Default signal trace width |
| `--power-width <MM>` | Default power trace width |
| `--temp-rise <C>` | IPC-2221 target temperature rise (°C) |
| `--via-cost <FLOAT>` | Cost penalty for via transitions |
| `--no-match` | Disable diff/bus length matching meanders |
| `--no-diff-coupling` | Route each side of a differential pair independently and equalise skew with meanders (old behaviour) |
| `--cpu` | Force vectorized NumPy CPU fallback |
| `--reroute <NET>` | Re-route this net from scratch even if the board already has copper on it (repeatable) |
| `--ignore-existing-copper` | Throw away the tracks and vias already on the board and route the whole board again |
| `--intent <FILE>` | Intent file to apply (default: `ohmies.intent.json` beside the board, if present) |
| `--no-intent` | Ignore any intent file beside the board |

### Routing a board that already has copper

A run keeps the tracks and vias already on the board. They are treated as real copper: an
obstacle for every other net, a connection target for their own. Nets already joined by that
copper are not re-routed, and a net that is only partly routed has its islands bridged, so a
board someone has laid out by hand keeps its hand edits. `--reroute <NET>` names a net whose
copper should be replaced anyway, and `--ignore-existing-copper` restores the old
route-the-whole-board behaviour.

Connectivity is decided by `ohmies/connectivity.py`: a union-find over pads, tracks and vias that
joins them only where the copper actually touches, on a layer the pad or via reaches.

### The intent file

`ohmies.intent.json` beside the board (or `<board>.ohmies.intent.json` for a single board) records
what cannot be inferred from net names and board measurements:

```json
{
  "schema": 1,
  "layers": 2,
  "grid_step_mm": 0.125,
  "route_nets": ["USB_D+", "USB_D-"],
  "reroute_nets": ["SPI_CLK"],
  "nets": {
    "USB_D+": { "width_mm": 0.2, "clearance_mm": 0.2, "diff_partner": "USB_D-", "diff_gap_mm": 0.15, "max_vias": 2 }
  },
  "keepouts": [
    { "name": "ANT", "points_mm": [[2, 2], [12, 2], [12, 8], [2, 8]], "layers": ["*.Cu"], "vias": false }
  ],
  "place": { "J1": { "x_mm": 4.0, "y_mm": 15.0, "rotation_deg": 90, "lock": true } }
}
```

Unknown keys, nets that are not on the board, and footprint references that do not exist are
errors that name the closest match, so a typo cannot be silently ignored. Validate a file with
`python -m ohmies intent <PCB_FILE>`.

### `drc-fix` Command

`drc-fix` repairs the findings a tool can fix safely and reports the ones it cannot. It runs in
bounded rounds (`--rounds`, default 3) and stops as soon as a round changes nothing.

* **Minimum trace width** - a track narrower than its net rule (or the fab floor, `--min-width`)
  is widened to the width it should have been.
* **Clearance** - two tracks of different nets closer than the rules allow (`--clearance`): the
  shorter of the two nets is re-routed on its own with the clearance raised, which needs the router
  to leave the rest of the board alone.

Every repair is re-checked before it is kept; one that does not clear its violation is reverted and
listed as unfixed with the reason, so a run never leaves a silent partial edit. Return-path breaks
and silk over copper are not repaired here: they are reported as unfixed, because the first needs a
reference plane the board has to declare and the second belongs to the silkscreen pass. The command
exits 0 when the board ends clean and 1 when findings remain.

| Flag | Purpose |
| :--- | :--- |
| `-o, --output <PCB>` | Write the repaired board here |
| `--layers {1,2,3,4}` | Override copper layer count |
| `--grid <MM>` | Routing grid for a re-route |
| `--clearance <MM>` | Clearance the repairs must reach |
| `--min-width <MM>` | Fab floor for trace width |
| `--rounds <N>` | Repair rounds before giving up (default 3) |

### Differential pairs

A pair declared in the net rules (`diff_partner` plus `diff_gap_mm`, or the same keys in the intent
file) is routed as a pair: the first side routes normally, then the second is laid beside it by
offsetting the first side's run sideways by the trace width plus the gap. The offset keeps the two
parallel for the whole run, and it grows in small steps until exact segment-segment clearance
checks (`_seg_seg_distance_mm`, without double-quantizing the partner track on the grid) and
self-intersection checks clear every other net, so the gap achieved is the declared one or the
smallest the clearance rules allow. Coupled pairs are protected during polish and rescue, and the
winning pass's coupled and fallback counts are committed accurately, so a pair that quietly routed
independently cannot pass for a coupled one.

When the offset cannot be expressed - the partner changes layer, or every offset is blocked, which
happens when the pads are not already at the pair's pitch - that pair falls back to independent
routing plus chamfer-compensated trombone meanders (targeting `≤ 0.03 mm` error). `--no-diff-coupling`
forces independent routing for the whole board.

### 3D Viewer Command

`view3d` opens the standalone Ohmies 3D RT window. It accepts an optional
`.kicad_pcb` or `.glb` path; without a path, use
**Open .kicad_pcb / .glb...** to load a scene.

---

## 5. Architecture Overview

```text
KiCad 10 IPC (kipy)  ─┐
Legacy SWIG (pcbnew) ─┼─> BoardModel (ohmies/models.py)
Headless S-expr      ─┘         │
                                ├─> Auto-Placer (ohmies/placer.py) + Keepout rigid sync
                                ├─> Net Classifier (ohmies/net_classifier.py) + Config Sets
                                ├─> 1-4L Router (ohmies/router.py) + GPU/CPU Backend
                                ├─> Copper Pour (ohmies/copper_pour.py)
                                ├─> Silkscreen Engine (ohmies/silkscreen.py)
                                ├─> Impedance / SI / PI (impedance.py, si_analyzer.py)
                                ├─> Standards & DFM (standards_engine.py, jlcpcb.py)
                                └─> 3D RT Viewer (raytracer/*, ui/viewer3d_window.py)
```

All live KiCad 10 modifications (placement, routing, copper pours, silkscreen) execute through a
single IPC `begin_commit` / `push_commit` transaction (`apply_all_via_ipc`) so one `Ctrl+Z` undoes
the entire run. The UI tracks per-stage dirty flags so applying a single stage never overwrites
unrelated copper, and snapshots/restores full board state on cancel or error. Because `kipy` 0.9.3's
`FootprintInstance.orientation.setter` strips `Footprint3DModel` and extra definition items even on
zero-degree writes, `ohmies/kicad_ipc.py` skips untouched footprints and silkscreen, snapshots full
serialized model bytes before mutation, restores missing extras, and verifies every model survives
before committing (raising and calling `drop_commit` on any drop or mutation). Locked footprints,
tracks, and vias plus non-default via layer spans are preserved in both IPC and SWIG adapters;
SWIG Apply runs on the main wx thread.

Standalone `.kicad_pcb` writes (`ohmies/kicad_sexpr.py`) use quote- and escape-aware parenthesis
depth scanning, preserve KiCad 10 inline `(net "name")` syntax, skip locked top-level tracks/vias,
replace `Ohmies_*`/`ViaPath_*` copper pours idempotently, write silkscreen via
`save_silkscreen_kicad_pcb`, and commit files atomically via temp-file replace.

The separate 3D action (`Ohmies 3D RT`) uses `ipc_entry_3d.py` to open the
current board in `Ohmies3DWindow` or fall back to standalone loading when the
IPC API is unavailable. Exported GLBs are cached under a SHA-1 key of resolved
board path, `mtime_ns`, and file size (`glb_cache_path_for_board`), stale target
`.glb` files are unlinked before `kicad-cli` export, and an amber
`FALLBACK · N TRIS` badge / `WARNING:` status is shown whenever the viewer falls
back to procedural 3D boxes.

### Placement engine (`ohmies/placer.py`)

`auto_place_board` runs a fixed sequence, so a placement can be explained after the fact:

1. Footprints outside Edge.Cuts are pulled inside; every unlocked footprint is clamped to the edge margin.
2. The largest non-regulator IC becomes the `anchor_ic` and is centred. NPTH-only parts and single-pad `H`/`MH` references are treated as mounting holes and locked.
3. Connectors are assigned to perimeter edges from the netlist and ordered along each edge by the pins they connect to, so ratsnest wires run parallel with few crossings.
4. Protection devices go beside their connector, the regulator beside the power input, switching inductors beside the regulator, bulk caps beside the power stage.
5. Crystals are placed against the clock pins, then their load caps beside the crystal (tethered in `critical_pin_pairs` at `max(4.5, dist + 1.0)`).
6. Decoupling caps are paired one-to-one with IC power pins (main IC first, then sensor ICs, then regulators), tethered at `max(4.5, dist + 1.0)` and reporting distance and loop inductance in nH.
7. Switches move to an accessible edge; LEDs sit near their driver; remaining passives land at net-weighted centroids, and Step 16 nudges passives off locked anchor ICs and keepouts toward the nearest perimeter side.
8. Legalization resolves overlaps, drill conflicts, and out-of-outline parts, relaxing the edge margin only if the full margin cannot fit.
9. A seeded annealing pass minimises weighted HPWL (using incremental per-net HPWL caching) plus shared `mst_edges` ratsnest crossings (skipping GND and `>20`-pad global rails). Temperature scales from sampled positive move deltas (`T0 = max(1.5, min(60.0, med_delta / ln(1.6)))`, cooling geometrically to `0.025 × T0`). Role-safe swaps protect `decoupling_cap`, `load_cap`, `crystal`, `power_reg`, `switch`, `connector`, `mounting_hole`, and `anchor_ic` parts; legality is checked on every candidate and rejected moves use zero-drift `_snapshot_fp` / `_restore_fp`.
10. A four-orientation search per footprint (also using zero-drift snapshot/restore), a 0.25 mm grid snap, and a rigid transform of footprint-owned keepouts finish the pass. Step 22 verifies residual overlaps, drill conflicts, and out-of-outline parts across all footprints (`fps_all`) against the caller's edge margin (`max(0.45, edge_margin_mm - 0.05)`) and reports them in `PlacementStats`.

### Routing engine (`ohmies/router.py`)

Each net is decomposed into an MST connection list, with decoupling-cap connections favoured so their loop stays short. Tasks are ordered by net priority, then length. Every pass routes the full task list against a fresh copper grid: the wave expansion pays the clearance/keepout block mask, a crosstalk proximity field scaled by an SI weight that decays across passes, the via cost, and the bend cost (computed in NumPy without dead congestion arrays). Direction penalties are neutral `(1.0, 1.0)` on 1L/2L and apply the `1.28×` H/V discipline only on 3L+ with reference planes. Connections that fail are moved to the front of the next pass and raise the history cost around them (excluding pad cells). Primary passes hold the configured via cost steady instead of collapsing it mid-run, honor `NetRule.preferred_layers` (soft `+2.0` penalty) and `NetRule.max_vias == 0` (no vias on primary passes, fallback only during rescue), and compare eligible 0-via single-layer routes against mixed-layer routes (accepting the single-layer route when `len <= mixed * 1.15 + 1.0 mm`, or `1.25 + 1.5 mm` for primary diff-pair legs). `_backtrack` accepts `cost_grid` and `allow_vias`, uses unit-consistent edge costs with full-span keepout checks, and `_cells_to_geometry` collapses consecutive multi-layer hops at the same `(x, y)` into one through-hole via. Whatever is still unrouted gets a rescue phase (at `max(12.0, via_cost * 0.65)` when vias are allowed): a tight exact-clearance retry that uses `scipy.ndimage.label` to exclude the target pad's entire connected copper island, then a blocker-drop attempt that rips up one or two non-coupled blocking connections, routes the failed net, and reroutes the blockers. A final polish reroutes up to 40 via-using or heavily detoured non-coupled connections to cut vias or length. The best pass by (routed connections, fewest vias, shortest length) is kept along with its diff-pair coupled/fallback counts, then geometry is cleaned to octilinear segments and chamfer-compensated meanders (targeting `≤ 0.03 mm` error with edge margin, post-chamfer clearance checks, and grid rebuilds) are added to short sides of differential pairs and matched groups.

---

## 6. GitHub Pages Website

The site is served from the repository root, so `https://ohmies.spdly.ro.to/` is the site itself, with no `/docs/` path:
- `index.html` — main landing page (no build step required)
- `labels.html` — interactive web Net Labels Reference backed by `assets/label_spec.json`
- `net-labels.html` — offline plugin guide (separate from the website's `labels.html`)
- `CNAME` — the custom domain, `ohmies.spdly.ro.to`
- `.nojekyll` — tells Pages to serve the files as-is instead of running Jekyll

To publish:
1. Commit and push to `main`. GitHub Pages builds from `main` / repository root; there is no separate site workflow.
2. In GitHub **Settings → Pages**, the source is **Deploy from a branch → `main` / `/`** and the custom domain is `ohmies.spdly.ro.to`; enable **Enforce HTTPS** once the certificate for the hostname has been issued.

---

## 7. Troubleshooting

- **Old `ViaPath` plugin still visible in KiCad**: Re-run `<KICAD_PYTHON> install_plugin.py` and restart KiCad. Check `<KICAD_USER_DIR>/plugins` and `<KICAD_USER_DIR>/scripting/plugins` contain only `ohmies`.
- **No GPU detected**: Run `<KICAD_PYTHON> -m ohmies gpu-info` to inspect `fallback_chain`. Ohmies automatically runs on NumPy CPU when Vulkan/Metal/D3D12/OpenGL/CUDA are unavailable.
- **`kicad-cli` DRC unavailable**: Ensure KiCad's `bin` directory is on your system `PATH`.
- **Silkscreen labels missing or close on dense boards**: Lower **Edge Margin (mm)** on the **Board** tab (default `2.00 mm`) and re-run step `04 SILK`.
- **Keepouts look offset after placement**: Ensure you are running the latest `ohmies` install (`ohmies/placer.py` rigidly syncs `owner_ref` keepout polygons with moved/rotated footprints).
- **3D models disappeared after running a stage, or 3D RT shows `FALLBACK · N TRIS`**: Re-run `<KICAD_PYTHON> install_plugin.py` and restart KiCad PCB Editor so the `kipy` 0.9.3 model-preserving single-commit Apply is active. If 3D RT shows the amber fallback badge, verify `kicad-cli` is on `PATH` and the board's footprint 3D model paths resolve.
- **The 3D RT window does not open**: Install wxPython and WGPU support, then
  verify that a WebGPU-compatible adapter is available. Use
  `<KICAD_PYTHON> -m ohmies view3d <PCB_FILE_OR_GLB>` to test a standalone path.

---

## 8. Licence and Contributing

Ohmies is source-available under the PolyForm Noncommercial License 1.0.0, not open source. `LICENCE` holds the terms in full. In short:

- You may read the source, run it, change it and share it for any noncommercial purpose, including use by charities, educational institutions, public research organisations, public safety or health organisations, environmental protection organisations and government institutions.
- Commercial use needs a separate licence from the licensor, Shivaprasad V.
- Credit is required when you pass a copy on: the `LICENCE` carries `Required Notice: Copyright Shivaprasad V (2026)`, and the Notices clause requires every copy you redistribute to carry it.
- Contributions are accepted under the same terms and licensed to Shivaprasad V on a perpetual, irrevocable basis that allows relicensing, including commercially. `CONTRIBUTING.md` states what a contribution means and the pull request rules.

Every file carries `SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` except `ohmies/kicad_swig.py`. That file imports `pcbnew`, the KiCad Python module, which is GPL-3.0-or-later code, so it is licensed `GPL-3.0-or-later` and its header says so. Keep any new `pcbnew` use out of the other modules: use `ohmies/kicad_ipc.py` (IPC) or `ohmies/kicad_sexpr.py` (headless) instead.
