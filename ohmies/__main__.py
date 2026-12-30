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
from .drc_fix import fix_board, format_drc_fix_text
from .intent import IntentError, apply_intent, describe_intent, find_intent, load_intent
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
    intent = None
    intent_path = None
    if not args.no_intent:
        intent_path = Path(args.intent) if args.intent else find_intent(Path(args.input))
    if intent_path is not None:
        try:
            intent = load_intent(intent_path)
        except IntentError as exc:
            print(f"Ohmies: {exc}", file=sys.stderr)
            return 2
    layer_count = args.layers or (intent.layers if intent and intent.layers else len(board.copper_layers))
    stackup = stackup_for_layers(layer_count, er=args.er, copper_oz=args.copper_oz)
    grid_step = args.grid if args.grid is not None else (intent.grid_step_mm if intent and intent.grid_step_mm else 0.125)
    rules = DesignRules(
        grid_step_mm=grid_step,
        max_ripup_iterations=args.iterations,
        allow_vias=(layer_count > 1),
        prefer_gpu=(not args.cpu),
        default_clearance_mm=args.clearance,
        default_signal_width_mm=args.signal_width,
        default_power_width_mm=args.power_width,
        temp_rise_c=args.temp_rise,
        via_cost=args.via_cost,
        enable_length_matching=(not args.no_match),
        enable_diff_pair_coupling=(not args.no_diff_coupling),
    )
    classify_nets(board, stackup, rules)
    prof = apply_adaptive_profile(board, stackup, rules)
    intent_notes: list[str] = []
    if intent is not None:
        try:
            intent_notes = apply_intent(board, intent)
        except IntentError as exc:
            print(f"Ohmies: {exc}  ({intent_path})", file=sys.stderr)
            return 2
    reroute = list(args.reroute or [])
    if intent is not None:
        reroute += [n for n in intent.reroute_nets if n not in reroute]
    router = OhmiesRouter(
        board,
        stackup,
        rules,
        preserve_existing_copper=(not args.ignore_existing_copper),
        reroute_nets=reroute,
        route_nets=(intent.route_nets if intent is not None else None),
    )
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
    if stats.diff_pairs_coupled or stats.diff_pairs_fallback:
        gaps = ", ".join(f"{n} {g:g} mm" for n, g in sorted(stats.achieved_diff_gaps_mm.items()))
        print(
            f"  Diff pairs:  {stats.diff_pairs_coupled} coupled"
            + (f" ({gaps})" if gaps else "")
            + f" · {stats.diff_pairs_fallback} fell back to independent routing"
        )
    if stats.existing_tracks_kept or stats.existing_vias_kept or stats.preserved_nets:
        print(
            f"  Existing:    {stats.existing_tracks_kept} track(s), {stats.existing_vias_kept} via(s) kept"
            f" ({stats.existing_length_mm:.2f} mm) · {len(stats.preserved_nets)} net(s) already routed"
            + (f" · re-routed: {', '.join(stats.rerouted_nets)}" if stats.rerouted_nets else "")
        )
    print(f"  Reports:     {md_path}, {json_path}")
    if intent is not None:
        print(f"  Intent:      {describe_intent(intent)}  ({intent_path})")
        for note in intent_notes:
            print(f"    - {note}")
    return 0 if stats.routed_connections == stats.total_connections else 2


def _cmd_drc_fix(args: argparse.Namespace) -> int:
    board = load_kicad_pcb(args.input)
    layer_count = args.layers or len(board.copper_layers)
    stackup = stackup_for_layers(layer_count)
    rules = DesignRules(
        grid_step_mm=args.grid if args.grid is not None else 0.125,
        allow_vias=(layer_count > 1),
        prefer_gpu=False,
        default_clearance_mm=args.clearance,
        min_trace_width_mm=args.min_width,
    )
    classify_nets(board, stackup, rules)

    report = fix_board(board, stackup, rules, max_rounds=args.rounds)
    print(format_drc_fix_text(report))

    if args.output:
        out_path = Path(args.output)
        save_routed_kicad_pcb(args.input, out_path, board, board.tracks, board.vias)
        print(f"\nWritten: {out_path}")
    elif report.fixes:
        print("\nNothing written: pass -o to save the repaired board.")
    return 0 if report.clean else 1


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
    p_route.add_argument("--grid", type=float, default=None)
    p_route.add_argument("--iterations", type=int, default=12)
    p_route.add_argument("--clearance", type=float, default=0.20)
    p_route.add_argument("--signal-width", type=float, default=0.25)
    p_route.add_argument("--power-width", type=float, default=0.60)
    p_route.add_argument("--temp-rise", type=float, default=10.0)
    p_route.add_argument("--via-cost", type=float, default=18.0)
    p_route.add_argument("--no-match", action="store_true")
    p_route.add_argument(
        "--no-diff-coupling",
        action="store_true",
        help="Route each side of a differential pair independently and equalise skew with meanders "
        "(the old behaviour).",
    )
    p_route.add_argument("--cpu", action="store_true")
    p_route.add_argument(
        "--reroute",
        action="append",
        default=None,
        metavar="NET",
        help="Re-route this net from scratch even if the board already has copper on it (repeatable). "
        "Copper on every other net is kept as it is.",
    )
    p_route.add_argument(
        "--intent",
        default=None,
        metavar="FILE",
        help="Intent file to apply (default: ohmies.intent.json beside the board, if there is one).",
    )
    p_route.add_argument(
        "--no-intent",
        action="store_true",
        help="Ignore any intent file beside the board.",
    )
    p_route.add_argument(
        "--ignore-existing-copper",
        action="store_true",
        help="Throw away the tracks and vias already on the board and route the whole board again (old behaviour).",
    )
    p_route.set_defaults(func=_cmd_route)

    p_drc = sub.add_parser("drc-fix", help="Repair the width and clearance findings on a board and report the rest")
    p_drc.add_argument("input")
    p_drc.add_argument("-o", "--output", default=None, help="Write the repaired board here")
    p_drc.add_argument("--layers", type=int, choices=[1, 2, 3, 4], default=None)
    p_drc.add_argument("--grid", type=float, default=None)
    p_drc.add_argument("--clearance", type=float, default=0.20)
    p_drc.add_argument("--min-width", type=float, default=0.15)
    p_drc.add_argument("--rounds", type=int, default=3, help="Repair rounds before giving up (default 3)")
    p_drc.set_defaults(func=_cmd_drc_fix)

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

    def _cmd_intent_check(args: argparse.Namespace) -> int:
        board = load_kicad_pcb(args.input)
        path = Path(args.intent) if args.intent else find_intent(Path(args.input))
        if path is None:
            print(f"Ohmies: no intent file beside {args.input} (looked for {Path(args.input).stem}.ohmies.intent.json and ohmies.intent.json)")
            return 1
        try:
            intent = load_intent(path)
            notes = apply_intent(board, intent)
        except IntentError as exc:
            print(f"Ohmies: {exc}", file=sys.stderr)
            return 1
        print(f"Intent OK: {path}")
        print(f"  {describe_intent(intent)}")
        for note in notes:
            print(f"  - {note}")
        return 0

    p_intent = sub.add_parser("intent", help="Validate the intent file beside a board and show what it sets")
    p_intent.add_argument("input")
    p_intent.add_argument("--intent", default=None, metavar="FILE")
    p_intent.set_defaults(func=_cmd_intent_check)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
