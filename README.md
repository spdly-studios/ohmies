# ViaPath — GPU-Accelerated PCB Router for KiCad 10

ViaPath is a Python plugin and standalone tool for **KiCad 10.0** (future-proof for KiCad 11) that routes **1-layer to 4-layer** PCBs using hardware **GPU compute shaders (WGSL / Vulkan / D3D12 via `wgpu`)**, with built-in:

- **Impedance Control & Matching**: Hammerstad–Jensen microstrip, Wadell/IPC-2141 stripline, exact elliptic-integral **CPWG** (for 1L/2L boards), and edge-coupled differential pairs (50Ω SE, 75Ω SE, 90Ω USB diff, 100Ω diff).
- **IPC-2221 Power vs. Signal Sizing**: Automatically classifies power rails (`VIN`, `5V`, `3V3`, `VCC`, `VDD`, `GND`), differential pairs, clocks/RF, and standard signals — never using a single width for all nets.
- **Lowest Trace Length & Vias**: MST multi-pin decomposition, GPU-accelerated multi-layer 8-direction wave propagation, negotiated-congestion rip-up/reroute, line-of-sight smoothing, collinear merging, and strict 0-via enforcement in 1-layer mode.
- **Signal Integrity (SI) Analysis**: Impedance error %, diff/group skew (`mm` & `ps`), 3W crosstalk parallel-run detection, return-path continuity, via discontinuity estimates, power IR drop, SI health score (0–100), and Markdown/JSON export.
- **Dual KiCad 10 Integration**:
  - Modern **IPC API plugin** (`plugin.json` + `ipc_entry.py` + `kicad-python`/`kipy`) — future-proof for KiCad 11.
  - Legacy **SWIG ActionPlugin** (`__init__.py` + `pcbnew`) — works inside KiCad 10 immediately.
  - **Standalone CLI & GUI** (`python -m viapath`).

## Quick Start

### 1. Check GPU Acceleration
```powershell
& "D:\Programs\Kicad\bin\python.exe" -m viapath gpu-info --size 256 --layers 2
```

### 2. Install into KiCad 10.0 (Both IPC + SWIG)
```powershell
& "D:\Programs\Kicad\bin\python.exe" install_plugin.py
```
Then open KiCad 10 PCB Editor:
- **Preferences → Plugins → Enable KiCad API** (already enabled on this system)
- Launch **ViaPath GPU Router** from the PCB Editor toolbar or **Tools → External Plugins**.

### 3. Route a `.kicad_pcb` from CLI
```powershell
& "D:\Programs\Kicad\bin\python.exe" -m viapath route path\to\board.kicad_pcb -o routed.kicad_pcb
```

### 4. Launch Interactive wxPython GUI Standalone
```powershell
& "D:\Programs\Kicad\bin\python.exe" -m viapath gui path\to\board.kicad_pcb
```

### 5. Run Full Test Suite (Including KiCad 10 DRC)
```powershell
& "D:\Programs\Kicad\bin\python.exe" -m pytest -v
```

## Architecture
- `viapath/gpu_backend.py` — WGSL compute shaders (`_WAVE_RELAX_WGSL`, `_COST_FIELD_WGSL`) running on discrete GPUs (verified on NVIDIA GeForce RTX 5060) with NumPy CPU fallback.
- `viapath/router.py` — Multi-layer 1–4L negotiated-congestion router, MST ordering, dynamic per-net clearance masks, smoothing, and length-matching meanders.
- `viapath/impedance.py` — Microstrip, stripline, CPWG, and differential pair impedance solvers.
- `viapath/power.py` — IPC-2221 trace width & DC IR drop calculator.
- `viapath/si_analyzer.py` — Signal & power integrity analyzer + Markdown/JSON report generators.
- `viapath/kicad_ipc.py` — KiCad 10/11 IPC API (`kipy`) adapter.
- `viapath/kicad_swig.py` — Legacy KiCad 10 SWIG (`pcbnew`) ActionPlugin adapter.
- `viapath/kicad_sexpr.py` — Headless `.kicad_pcb` reader/writer.
- `viapath/ui/` — Interactive wxPython dialog and zoomable 2D PCB preview canvas.
