# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Standalone CLI & GUI entrypoint for Ohmies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adaptive_advisor import apply_adaptive_profile, format_adaptive_profile_text
from .gpu_backend import ComputeBackend
from .jlcpcb import apply_jlcpcb_rules, audit_jlcpcb, format_jlcpcb_report_text
from .kicad_sexpr import load_kicad_pcb, save_placed_kicad_pcb, save_routed_kicad_pcb
from .models import DesignRules
from .net_classifier import classify_nets
from .placer import auto_place_board
from .router import OhmiesRouter
from .si_analyzer import analyze_signal_integrity, format_si_report_markdown, si_report_to_json
from .stackup import stackup_for_layers
from .standards_engine import audit_board_standards, format_standards_audit_text


def _cmd_gpu_info(args: argparse.Namespace) -> int:
    backend = ComputeBackend(prefer_gpu=True)
    bench = backend.benchmark(width=args.size, height=args.size, layers=args.layers)
    print(json.dumps(bench, indent=2))
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    board = load_kicad_pcb(args.input)
    layer_count = args.layers or len(board.copper_layers)
    stackup = stackup_for_layers(layer_count, er=args.er, copper_oz=args.copper_oz)
    rules = DesignRules(
        grid_step_mm=args.grid,
        max_ripup_iterations=args.iterations,
        allow_vias=(layer_count > 1),
        prefer_gpu=(not args.cpu),
        default_clearance_mm=args.clearance,
        default_signal_width_mm=args.signal_width,
        default_power_width_mm=args.power_width,
        temp_rise_c=args.temp_rise,
        via_cost=args.via_cost,
        enable_length_matching=(not args.no_match),
    )
    classify_nets(board, stackup, rules)
    prof = apply_adaptive_profile(board, stackup, rules)
    router = OhmiesRouter(board, stackup, rules)
    tracks, vias, stats = router.route()
    report = analyze_signal_integrity(board, stackup, rules)
    audit = audit_board_standards(board, stackup, rules)

    out_path = Path(args.output) if args.output else Path(args.input).with_name(Path(args.input).stem + "_routed.kicad_pcb")
    save_routed_kicad_pcb(args.input, out_path, board, tracks, vias)

    md_path = out_path.with_suffix(".si.md")
    json_path = out_path.with_suffix(".si.json")
    md_path.write_text(format_si_report_markdown(report), encoding="utf-8")
    json_path.write_text(si_report_to_json(report), encoding="utf-8")

    print(f"Ohmies routed: {out_path}")
    print(f"  Backend:     {stats.backend_name} ({stats.gpu_device})")
    print(f"  Completion:  {stats.routed_connections}/{stats.total_connections} ({stats.completion_pct:.1f}%)")
    print(f"  Length:      {stats.total_length_mm:.2f} mm ({len(tracks)} segments)")
    print(f"  Vias:        {stats.total_vias}")
    print(f"  Runtime:     {stats.runtime_ms:.1f} ms (GPU kernels: {stats.gpu_kernel_ms:.1f} ms)")
    print(f"  SI Score:    {report.score}/100  |  Standards: {audit.overall_score}/100")
    print(f"  Congestion:  {prof.congestion_level} ({prof.pad_density_per_cm2:.1f} pads/cm²)  |  IPC-7351B: {prof.recommended_density_tier}")
    print(f"  Reports:     {md_path}, {json_path}")
    return 0 if stats.routed_connections == stats.total_connections else 2


def _cmd_place(args: argparse.Namespace) -> int:
    board = load_kicad_pcb(args.input)
    pstats = auto_place_board(board)
    out_path = Path(args.output) if args.output else Path(args.input).with_name(Path(args.input).stem + "_placed.kicad_pcb")
    save_placed_kicad_pcb(args.input, out_path, board.footprints)
    print(f"Ohmies auto-placed: {out_path}")
    print(f"  Components:       {pstats.components_placed}")
    print(f"  Decoupling caps:  {pstats.decoupling_caps_paired} paired next to IC power pins")
    print(f"  Crystals/osc:     {pstats.crystals_anchored} anchored next to clock pins")
    print(f"  Edge connectors:  {pstats.connectors_edged}")
    print(f"  HPWL:             {pstats.hpwl_before_mm:.1f} -> {pstats.hpwl_after_mm:.1f} mm ({pstats.improvement_pct:+.1f}%)")
    print(f"  Runtime:          {pstats.runtime_ms:.1f} ms")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    import wx
    from .ui.main_dialog import OhmiesDialog

    board = load_kicad_pcb(args.input)
    app = wx.App(False)
    dlg = OhmiesDialog(None, board=board, mode_label="Standalone CLI")
    dlg.ShowModal()
    dlg.Destroy()
    return 0


def _cmd_view3d(args: argparse.Namespace) -> int:
    import wx
    from .ui.viewer3d_window import Ohmies3DWindow

    app = wx.App(False)
    in_path = Path(args.input) if args.input else None
    win = Ohmies3DWindow(None, board_path=in_path)
    win.Show()
    app.MainLoop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ohmies", description="Ohmies GPU-accelerated PCB router for KiCad 10")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gpu = sub.add_parser("gpu-info", help="Show detected GPU and run benchmark")
    p_gpu.add_argument("--size", type=int, default=256)
    p_gpu.add_argument("--layers", type=int, default=2)
    p_gpu.set_defaults(func=_cmd_gpu_info)

    p_route = sub.add_parser("route", help="Headlessly route a .kicad_pcb file")
    p_route.add_argument("input")
    p_route.add_argument("-o", "--output", default=None)
    p_route.add_argument("--layers", type=int, choices=[1, 2, 3, 4], default=None)
    p_route.add_argument("--er", type=float, default=4.4)
    p_route.add_argument("--copper-oz", type=float, default=1.0)
    p_route.add_argument("--grid", type=float, default=0.125)
    p_route.add_argument("--iterations", type=int, default=12)
    p_route.add_argument("--clearance", type=float, default=0.20)
    p_route.add_argument("--signal-width", type=float, default=0.25)
    p_route.add_argument("--power-width", type=float, default=0.60)
    p_route.add_argument("--temp-rise", type=float, default=10.0)
    p_route.add_argument("--via-cost", type=float, default=18.0)
    p_route.add_argument("--no-match", action="store_true")
    p_route.add_argument("--cpu", action="store_true")
    p_route.set_defaults(func=_cmd_route)

    p_place = sub.add_parser("place", help="Circuit-aware auto-placement of footprints in a .kicad_pcb file")
    p_place.add_argument("input")
    p_place.add_argument("-o", "--output", default=None)
    p_place.set_defaults(func=_cmd_place)

    p_gui = sub.add_parser("gui", help="Open interactive Ohmies wxPython dialog on a .kicad_pcb file")
    p_gui.add_argument("input")
    p_gui.set_defaults(func=_cmd_gui)

    p_v3d = sub.add_parser("view3d", help="Open standalone Ohmies 3D RT GPU path-tracing viewer")
    p_v3d.add_argument("input", nargs="?", default=None)
    p_v3d.set_defaults(func=_cmd_view3d)

    def _cmd_jlc_audit(args: argparse.Namespace) -> int:
        board = load_kicad_pcb(args.input)
        layer_count = args.layers or len(board.copper_layers)
        stackup = stackup_for_layers(layer_count)
        rules = DesignRules(allow_vias=(layer_count > 1))
        apply_jlcpcb_rules(rules, stackup)
        classify_nets(board, stackup, rules)
        report = audit_jlcpcb(board, stackup, rules)
        print(format_jlcpcb_report_text(report))
        return 0 if report.cost_tier != "CAM Fail" else 1

    p_jlc = sub.add_parser("jlc-audit", help="Run JLCPCB DFM & cost-tier audit on a .kicad_pcb file")
    p_jlc.add_argument("input")
    p_jlc.add_argument("--layers", type=int, choices=[1, 2, 3, 4], default=None)
    p_jlc.set_defaults(func=_cmd_jlc_audit)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
