# Ohmies — Product & Technical Specification (v1.0)

## 1. Who It Is For
Hardware engineers, PCB designers, and KiCad 10.0 users who want placement, routing, copper pour, silkscreen, impedance control, power/signal trace width sizing, and signal integrity verification inside KiCad, without exporting the board to a separate tool.

## 2. The One Job It Does
Take a KiCad 10.0 PCB whose parts are scattered inside or outside the outline and whose nets are unrouted or half-routed. Place every unlocked footprint legally inside Edge.Cuts with circuit-aware floorplanning. Classify the nets (power, ground, differential pairs, high-speed impedance-controlled signals, buses, analog, standard signals) and compute per-net trace widths and clearances. Route 1 to 4 layers with negotiated-congestion rip-up and reroute. Pour GND and power zones. Place collision-free silkscreen. Verify signal integrity and KiCad DRC. Commit tracks, vias, zones, and silkscreen text back into KiCad as one undoable action.

## 3. Core Capabilities (v1.0)

### 3.1 Circuit-Aware Auto-Placement (`ohmies/placer.py`, `auto_place_board`)
- **Outline containment**: every unlocked footprint's world courtyard and pads are kept inside the Edge.Cuts polygon for rectangular, chained-segment, arc, circular, chamfered, and L-shaped outlines, with the configured edge margin (`_fp_inside_edge`, `_clamp_to_board`).
- **Real courtyards**: asymmetric `F.CrtYd` / `B.CrtYd` bounds, so pin-1-origin headers and modules do not overlap courtyards or merge drill holes (`_sync_fp_courtyard`, `_drill_or_pad_conflict`).
- **Functional floorplanning**: connectors are assigned to perimeter edges from the netlist and ordered along each edge by the pins they connect to; protection devices sit beside their connector; the regulator sits beside the power input; switching inductors sit beside the regulator; bulk caps sit beside the power stage; crystals and their load caps sit against the clock pins; decoupling caps are paired one-to-one with IC power pins, nearest first, with the loop inductance of each pair reported (`estimate_loop_inductance_nh`); switches move to an accessible edge; LEDs sit near their driver; remaining passives land at net-weighted centroids.
- **Multi-objective refine**: weighted HPWL with clock, high-speed, analog, power, and ground weights (`compute_hpwl`), shared `mst_edges` ratsnest crossing count (`_count_ratsnest_crossings`, skipping GND and `>20`-pad global rails), a four-orientation search per footprint (`_optimize_rotation_for_hpwl`), zero-drift snapshot/restore (`_snapshot_fp`, `_restore_fp`), and a deterministic annealing pass (`_anneal_refine`, fixed seed) with move-delta-scaled temperature (`T0 = max(1.5, min(60.0, med_delta / ln(1.6)))`, cooling geometrically to `0.025 × T0`), incremental per-net HPWL caching, tethered decoupling/load caps (`max(4.5, dist + 1.0)`), and role-safe swaps protecting decoupling/load caps, crystals, regulators, switches, connectors, mounting holes, and the anchor IC. Every accepted move must stay legal: inside the outline, no courtyard overlap, no drill conflict.
- **Keepouts**: footprint-owned keepout polygons (for example RF antenna zones) are transformed rigidly with their footprint (`_sync_owned_keepouts`); board-level `no_footprints` / `no_pads` keepouts act as locked obstacles.
- **Legalization and grid**: escalating legalization passes (`_legalize_overlaps`), Step-16 passive nudging off locked anchor ICs and keepouts, an edge-margin relaxation that only runs when the full margin cannot fit, a final 0.25 mm manufacturing grid snap, and residual overlap, drill-conflict, and outside-edge counts checked across all footprints (`fps_all`) at the caller's edge margin (`max(0.45, edge_margin_mm - 0.05)`) and reported in `PlacementStats`.

### 3.2 Board-Adaptive Rules (`ohmies/adaptive_advisor.py`, `profile_board`)
The advisor measures the board it is handed: area, pad count and pad density, minimum pad pitch between different-net pads, SMD ratio, highest net voltage, and whether the design is mixed-signal, high-speed, or switching. From that profile it selects:
- IPC-7351B courtyard density tier and margin,
- routing grid from 0.10 mm at fine pitch or extreme density up to 0.175 mm on roomy through-hole boards,
- IPC-2221B clearance for the highest rail,
- via cost (raised on high-speed boards, 999 on a 1-layer board),
- SI weight and rip-up budget,
- a layer-count advisory when a 4-layer stackup would serve the density better.

Every decision is reported with the measurement behind it.

### 3.3 Layer Support (1L–4L)
1-layer (single-sided, 0 vias), 2-layer, 3-layer, and 4-layer boards, with standard Sig–GND–PWR–Sig or custom stackups (`ohmies/stackup.py`).

### 3.4 GPU Acceleration
- Primary backend: **WebGPU / WGSL compute shaders** (`wgpu`) on the user's GPU (verified on NVIDIA GeForce RTX 5060 via Vulkan/DX12), with no CUDA toolkit install required.
- Optional CUDA acceleration auto-detect (`cupy` if installed).
- Vectorized NumPy/SciPy CPU fallback so the router runs on machines without a usable adapter.
- GPU kernels: parallel clearance/keepout dilation, crosstalk/proximity cost fields, and parallel multi-layer 8-direction (octilinear 45°/90°) wave-propagation distance relaxation.

### 3.5 Impedance Control & Matching
- Solvers for **microstrip**, **embedded/symmetric stripline**, **coplanar waveguide with ground (CPWG)** (the practical option on 1L and 2L), and **edge-coupled differential** microstrip, stripline, and CPWG.
- Presets: `50 Ω` single-ended, `75 Ω` single-ended, `90 Ω` USB diff pair, `100 Ω` high-speed diff pair, plus custom target impedance and stackup (`Er`, `H`, copper weight, solder mask).
- Length matching: trombone meanders added to the shorter side of a differential pair or a matched signal group, within the configured tolerance.

### 3.6 Power vs. Signal Trace Widths
- **IPC-2221** external/internal conductor sizing from net current (A), allowed temperature rise (`ΔT`), and copper thickness (oz/μm).
- Net-role classification by net name pattern, with manual override in the UI and in JSON rules (`ohmies/net_classifier.py`, `ohmies/label_spec.json`: 17 label classes feeding 13 wire profiles).
- No single global trace width for all nets.

### 3.7 Negotiated-Congestion Routing (`ohmies/router.py`)
- **Net decomposition**: per-net MST connection list, with decoupling-cap connections favoured so their loop stays short; routing tasks ordered by net priority, then by length.
- **Rip-up and reroute**: each pass routes the full task list; connections that failed are moved to the front of the next pass, and cells near a failed connection take a rising history cost (`_bump_history_near`).
- **Cost fields**: clearance and keepout block mask, crosstalk proximity penalty scaled by an SI weight that decays over passes so dense boards still reach completion, via cost, and bend cost (computed in NumPy without dead congestion arrays). Direction penalties are neutral `(1.0, 1.0)` on 1L/2L and apply the `1.28×` H/V discipline only on 3L+ with reference planes.
- **Via behaviour and layer rules**: strict 0-via on 1 layer. On 2L–4L primary passes hold the configured via cost steady (rescue uses `max(12.0, via_cost * 0.65)`), honor `NetRule.preferred_layers` (soft `+2.0` penalty) and `NetRule.max_vias == 0` (no vias on primary passes), compare eligible 0-via single-layer routes against mixed-layer routes (accepting single-layer when `len <= mixed * 1.15 + 1.0 mm`, or `1.25 + 1.5 mm` for primary diff-pair legs), backtrack with unit-consistent `cost_grid` edge costs and full-span keepout checks, and collapse consecutive multi-layer hops at the same `(x, y)` into one through-hole via. The best-scoring pass is kept along with its diff-pair coupled/fallback counts.
- **Differential pairs**: routed back-to-back by sideways offset with exact segment-segment clearance (`_seg_seg_distance_mm`, without double-quantizing the partner track on the grid) and self-intersection checks; coupled pairs are protected in polish and rescue, falling back to independent routing plus meanders when no offset fits.
- **Rescue and polish**: connections still unrouted after the passes get a tight exact-clearance retry that uses `scipy.ndimage.label` to exclude the target pad's full connected copper island, then a blocker-drop attempt that rips up one or two non-coupled blocking connections, routes the failed net, and reroutes the blockers. Afterwards up to 40 via-using or heavily detoured non-coupled connections are rerouted to cut vias or length.
- **Octilinear cleanup**: global lookahead shortcutting, double-turn collapse, 90° chamfering, collinear merging, inward pad-escape bridges for border-hugging headers, and H/V discipline that protects inner planes on 3L–4L.
- **Length matching**: chamfer-compensated trombone meanders (targeting `≤ 0.03 mm` error with edge margin, post-chamfer clearance checks, and grid rebuilds) for differential pairs and matched bus groups (see 3.5).

### 3.8 Copper Pour (`ohmies/copper_pour.py`)
GND and power zone generation for 1L–4L by inward polygon offset with perpendicular miter clamping, inset to the configured edge margin, refilled by KiCad on apply.

### 3.9 Silkscreen (`ohmies/silkscreen.py`)
- Separate `F.SilkS` and `B.SilkS` collision sets; only through-hole/NPTH holes, vias, and component-forbidding keepouts block both sides.
- Glyph-aware text bounding boxes, 0.25 mm pad clearance, and hard zero-under-body enforcement, so a reference designator never lands under a soldered part.
- Constrained-first ordering, owner-clarity scoring, font stepping (for example 1.0 → 0.85 → 0.80 mm), and a Pass-2 swap/relaxation for labels that land dirty or drift from their owner.

### 3.10 Signal Integrity (`ohmies/si_analyzer.py`)
- Target vs achieved `Z0` / `Zdiff` per net, with deviation past 15% flagged.
- Differential pair and matched-group skew in `mm` and `ps`.
- Crosstalk: parallel-run length and minimum edge gap against the net's 3W / 5W spacing multiplier.
- Return-path continuity against the reference plane layers, including the 1-layer CPWG case.
- Via count on high-speed nets with an estimated parasitic inductance.
- DC resistance, current density, and IR drop for power and ground nets, against the IPC-2221 limit.
- An SI score with warnings and errors, exported as text, Markdown (`.si.md`), and JSON (`.si.json`).

### 3.11 Standards and DFM (`ohmies/standards_engine.py`, `ohmies/jlcpcb.py`, `ohmies/fab_presets.py`)
- IPC-2221B voltage clearance, IPC-2152 bundle derating, IPC-2141 impedance tolerance, IPC-6012 corner geometry, and IPC-7351B courtyard audit with an overall score.
- JLCPCB config sets (8 profiles across 1L, 2L 1 oz / 2 oz / 0.8 mm thin, and 4L 7628 / 3313 / 1080 / 7628 2 oz) with a DFM score and cost-tier result.
- PCBWay config sets (6/6 mil, 2 oz, 4/4 mil fine pitch, 4-layer).
- A Custom set saved to `~/.ohmies_custom_config.json`.

### 3.12 KiCad Integration
- **IPC API plugin** (`plugin.json` + `ipc_entry.py` + `kicad-python`/`kipy`).
- **Legacy SWIG `ActionPlugin`** (`__init__.py` + `pcbnew`). This adapter lives in `ohmies/kicad_swig.py`, which is the only file that imports `pcbnew` and is therefore licensed GPL-3.0-or-later rather than under the PolyForm Noncommercial License 1.0.0.
- **Standalone CLI and GUI** (`python -m ohmies`): `place`, `route`, `drc-fix`, `intent`, `jlc-audit`, `gpu-info`, `gui`, and `view3d`, operating on `.kicad_pcb` files directly and verifying through `kicad-cli pcb drc`. The IPC plugin also exposes a separate **Ohmies 3D RT** action through `ipc_entry_3d.py`, caching exported GLBs by SHA-1 of resolved path, `mtime_ns`, and size, unlinking stale targets before export, and flagging procedural fallback with an amber `FALLBACK · N TRIS` badge.
- **Model-safe single-commit Apply & S-expr safety**: Live KiCad edits execute through a single `apply_all_via_ipc` (`begin_commit` / `push_commit`) undo transaction covering only dirty stages. Because `kipy` 0.9.3's `orientation.setter` strips `Footprint3DModel` and extra definition items even on zero-degree writes, `ohmies/kicad_ipc.py` skips untouched footprints/silkscreen, restores missing extras, and verifies serialized model payloads before committing (dropping the commit on any drop or mutation). Locked footprints, tracks, and vias plus non-default via spans are preserved. Standalone `.kicad_pcb` saves (`ohmies/kicad_sexpr.py`) use quote-aware parsing, inline `(net "name")` preservation, atomic temp-file writes, idempotent `Ohmies_*`/`ViaPath_*` pours, and `save_silkscreen_kicad_pcb`.

## 4. Screens (Interactive wxPython Dialog)
Four tabs, plus the Full Flow widget on the Board tab.

1. **Board**: priority mode, config set, edge margin, and Allow Vias; a KPI strip (completion, length, vias, SI score, JLCPCB DFM, runtime); layer and overlay toggles; the board canvas with zoom/pan, per-layer copper colours, pads, ratsnest, routed traces, vias, courtyards, and a hover readout; SI Report, KiCad DRC, and Fit buttons; and the two-row Full Flow widget with clickable `01 PLACE`, `02 ROUTE`, `03 POUR`, `04 SILK` stages above `EXECUTE FULL FLOW`.
2. **Rules**: Full Flow stage toggles (grid snap, copper pour, silkscreen), the auto-detected net summary, Optimize All Rules for JLCPCB, min clearance / power width / signal width steppers, and utilities (Save as Custom, Re-classify Nets, Label Guide, Benchmark GPU).
3. **Design Data**: `Nets & Wire Classes` (filterable table of net, type, width, clearance, isolation, `Z0`, max vias, standard, notes) and `Component Placement` (ref, value, role, Edge.Cuts state, X, Y, angle, placement reason).
4. **Audit & Reports**: `JLCPCB DFM` (metric table plus Optimize Rules for JLCPCB and Re-Audit), `Signal Integrity` (report with Export Markdown and Export JSON), and `Standards · DRC` (audit plus Run KiCad DRC).

A persistent footer shows the progress bar and the last action's status line.

## 5. Data Model
Pure Python dataclasses in `ohmies/models.py`: `BoardModel`, `Stackup`, `StackupLayer`, `DesignRules`, `NetRule`, `Pad`, `Track`, `Via`, `Zone`, `KeepoutZone`, `CopperPourZone`, `Footprint`, `PlacementStats`, `RoutingStats`, `SIIssue`, `NetSIMetrics`, `SIReport`, plus the `NetRole` and `TraceTopology` enums. Serialization to and from:
- KiCad `.kicad_pcb` S-expressions (standalone headless mode)
- KiCad 10 IPC API (`kipy.board_types`)
- KiCad 10 SWIG API (`pcbnew`)

## 6. Verification Boards and Tests
1. **Simple 1-Layer Board (`test_boards/simple_1layer`)**: single-layer power, LED, regulator, and MCU/header board demonstrating distinct power and signal widths, an impedance-controlled clock/RF line (CPWG), 0 vias, and 0 DRC errors.
2. **Complex Hard 1-Layer Board (`test_boards/complex_1layer`)**: dense planar-routable single-layer board with multi-IC pinout crossings, narrow escape channels, power rail distribution (`VIN`, `5V`, `3V3`, `GND`), a matched signal bus, a 50 Ω clock/RF trace, and tight obstacles. Designed to stress rip-up/reroute, length minimization, and SI analysis on 1 layer with 0 vias.
3. **Test suite (`tests/`)**: 105 test functions, 107 collected cases with the multilayer parametrization, across 20 files. Covers auto-placement and placer hygiene, NPTH-safe IC detection, keepout rigid transforms, IPC 3D-model preservation and locked-item safety, router cost-model and via-discipline guarantees, diff-pair coupling, existing-copper re-routing, DRC fix, intent files, GPU/CPU parity, raytracer internals, impedance solvers, IPC sizing, silkscreen clearance and angle types, config sets, standards audit, and end-to-end routing with `kicad-cli pcb drc`.

## 7. What Stays Out of Version 1.0
- Full 3D EM field-solver (FDTD/MoM/FEM) simulation.
- Blind, buried, and microvia stackup routing. Vias are through-hole.
- Boards with more than 4 copper layers.
- Push-and-shove interactive trace editing.
- BGA escape fanout generation.
- Interactive length tuning. Meanders are generated automatically.
- Cloud routing or remote server execution. Everything runs locally.

## 8. Licence

Ohmies is source-available under the PolyForm Noncommercial License 1.0.0, not open source. It is published so it can be read, run, changed and shared for any noncommercial purpose, including use by charities, educational institutions, public research organisations, public safety or health organisations, environmental protection organisations and government institutions. Commercial use needs a separate licence from the licensor, Shivaprasad V. The full terms are in `LICENCE`, which carries `Required Notice: Copyright Shivaprasad V (2026)`; the Notices clause makes that notice binding, so any copy passed on must carry it.

Every file is covered by the PolyForm Noncommercial License 1.0.0 (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`) except `ohmies/kicad_swig.py`, which imports `pcbnew`, the GPL-3.0-or-later KiCad Python module, and is licensed GPL-3.0-or-later (`SPDX-License-Identifier: GPL-3.0-or-later`).

Contributions are accepted under the same terms and licensed to Shivaprasad V so they can be relicensed, including commercially; `CONTRIBUTING.md` states the terms.
