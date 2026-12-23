# ViaPath — Product & Technical Specification (v1.0)

## 1. Who It Is For
Hardware engineers, PCB designers, and KiCad 10.0 users who want fast, GPU-accelerated autorouting with built-in impedance control, power/signal trace width sizing, minimum trace length & via count, and signal integrity (SI) verification—without leaving KiCad or switching to external proprietary routers.

## 2. The One Job It Does
Take an unrouted or partially routed **1-layer to 4-layer KiCad 10.0 PCB**, automatically classify its nets (power, ground, differential pairs, high-speed impedance-controlled signals, standard signals), compute proper per-net trace widths and clearances, route all nets on the GPU with minimal trace length and minimal vias, perform post-route smoothing/length matching, verify signal integrity and KiCad DRC, and commit the routed tracks and vias cleanly back into KiCad.

## 3. Core Capabilities (v1.0)
- **Layer Support (1L–4L)**: Seamless support for 1-layer (single-sided, 0 vias), 2-layer, 3-layer, and 4-layer (standard Sig–GND–PWR–Sig or customizable stackups) boards.
- **GPU Acceleration**:
  - Primary GPU backend: **WebGPU / WGSL compute shaders** (`wgpu`) executing directly on the user's GPU (verified on NVIDIA GeForce RTX 5060 via Vulkan/DX12), with zero CUDA toolkit installation required.
  - Optional CUDA acceleration auto-detect (`cupy` if installed).
  - Automatic vectorized NumPy/SciPy CPU fallback so ViaPath works on every machine.
  - GPU-accelerated kernels: parallel clearance/keepout dilation, crosstalk/proximity cost fields, and parallel multi-layer 8-direction (octilinear 45°/90°) wave-propagation distance relaxation.
- **Impedance Control & Matching**:
  - Solvers for **Microstrip**, **Embedded/Symmetric Stripline**, **Coplanar Waveguide with Ground (CPWG)** (ideal for 1-layer/2-layer impedance routing), and **Edge-Coupled Differential** microstrip/stripline/CPWG.
  - Presets: `50 Ω` single-ended, `75 Ω` single-ended, `90 Ω` USB diff pair, `100 Ω` high-speed diff pair, plus custom target impedance and stackup (`Er`, `H`, copper weight, solder mask).
  - Length-matching / skew tuning (trombone meanders) for differential pairs and matched signal groups within user tolerance.
- **Power vs. Signal Trace Widths**:
  - **IPC-2221** external/internal conductor sizing based on net current (A), allowed temperature rise (`ΔT`), and copper thickness (oz/μm).
  - Automatic net-role classification by net name pattern (with manual override in UI and JSON rules).
  - Never uses a single global trace width for all nets.
- **Lowest Trace Length & Vias**:
  - Negotiated-congestion (PathFinder-style) rip-up and reroute loop with strict net ordering (power trunks/short-critical first, diff pairs & impedance-controlled next, general signals after, congestion escalation per iteration).
  - High via penalty + 0-via enforcement in 1-layer mode.
  - Post-route octilinear straightening, collinear merging, staircase reduction, and 45° corner chamfering.
- **Signal Integrity (SI) Verification**:
  - Impedance accuracy report (target vs achieved `Z0` / `Zdiff`).
  - Differential pair & matched-group skew report (`mm` and `ps`).
  - Crosstalk aggressor/victim analysis (parallel-run length & spacing vs `3W` / `5W` rule).
  - Return-path continuity check across reference copper layers (2L–4L).
  - Via transition & stub check.
  - DC resistance & IR drop estimate for power nets.
  - Full interactive report in UI plus exported Markdown (`.si.md`) and JSON (`.si.json`).
- **Dual KiCad 10 Integration (Future-Proof for KiCad 11)**:
  - **IPC API Plugin** (`plugin.json` + `ipc_entry.py` + `kicad-python`/`kipy`).
  - **Legacy SWIG `ActionPlugin`** (`__init__.py` + `pcbnew`).
  - **Standalone CLI & GUI** (`python -m viapath`) operating directly on `.kicad_pcb` files and verifying via `kicad-cli pcb drc`.

## 4. Screens (Interactive wxPython Dialog)
1. **Stackup & Hardware**: GPU backend indicator & benchmark, layer count (1–4), stackup preset (JLCPCB 1L/2L/4L FR-4, custom), dielectric `Er`/`H`, copper weight, grid resolution, routing effort/rip-up iterations, via rules.
2. **Net Classes & Rules**: Editable table of every net with auto-detected role (`power`, `ground`, `diff_pair`, `impedance`, `signal`), target current (A), target `Z0` (`Ω`), diff partner, computed width (`mm`), clearance (`mm`), and match group.
3. **Live Board Preview**: Embedded 2D interactive canvas with zoom/pan, per-layer copper colors, pads, ratsnest, routed traces, vias, and SI hotspot overlay.
4. **Signal Integrity & DRC Report**: Summary KPIs (completion %, total length, via count, runtime, GPU device, SI score, max skew, max IR drop, crosstalk warnings) plus detailed tables and Export Markdown/JSON buttons.
5. **Bottom Action Bar**: `Auto-Classify`, `Route Now`, `Re-Analyze SI`, `Run KiCad DRC`, `Apply to KiCad / Save`, and `Close`.

## 5. Data Model
- Pure Python dataclasses in `viapath/models.py`: `BoardModel`, `Stackup`, `StackupLayer`, `Pad`, `Track`, `Via`, `Net`, `NetRule`, `Zone`, `RoutingResult`, `SIReport`.
- Serialization to/from:
  - KiCad `.kicad_pcb` S-expressions (standalone headless mode)
  - KiCad 10 IPC API (`kipy.board_types`)
  - KiCad 10 SWIG API (`pcbnew`)

## 6. Verification Boards
1. **Simple 1-Layer Board (`test_boards/simple_1layer`)**: Clean single-layer power + LED + regulator + MCU/header demo board demonstrating distinct power vs signal widths, impedance-controlled clock/RF line (CPWG), 0 vias, and 0 DRC errors.
2. **Complex Hard 1-Layer Board (`test_boards/complex_1layer`)**: Dense planar-routable single-layer board with multi-IC pinout crossings, narrow escape channels, power rail distribution (`VIN`, `5V`, `3V3`, `GND`), matched signal bus, 50 Ω clock/RF trace, and tight obstacles—solvable on 1 layer with 0 vias, designed to stress rip-up/reroute, length minimization, and SI analysis.
3. **Unit & Multi-layer Tests**: Automated test suite verifying 1L, 2L, 3L, and 4L routing, impedance equations, IPC-2221 sizing, SI checks, GPU shader execution, and `kicad-cli pcb drc`.

## 7. What Stays Out of Version 1.0
- Full 3D EM field-solver (FDTD/MoM/FEM) simulation.
- Blind, buried, and microvia stackup routing (through-hole vias only for 2L–4L).
- Automated component placement / floorplanning (assumes user-placed footprints).
- Copper zone polygon pouring engine (tracks/vias only; existing zones respected as references/obstacles).
- Boards with more than 4 copper layers.
- Cloud routing or remote server execution (100% local GPU execution).
