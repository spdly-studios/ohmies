# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Multi-layer (1L, 2L, 3L, 4L) routing & end-to-end KiCad 10 DRC tests."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ohmies.board_generator import (
    generate_complex_1layer_board,
    generate_simple_1layer_board,
    make_synthetic_multilayer_board,
)
from ohmies.kicad_sexpr import load_kicad_pcb, save_routed_kicad_pcb
from ohmies.models import DesignRules
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter
from ohmies.si_analyzer import analyze_signal_integrity, format_si_report_markdown, si_report_to_json
from ohmies.stackup import stackup_for_layers

ROOT = Path(__file__).resolve().parent.parent
TEST_BOARDS_DIR = ROOT / "test_boards"
KICAD_CLI = shutil.which("kicad-cli") or r"D:\Programs\Kicad\bin\kicad-cli.exe"


def _run_drc(pcb_path: Path) -> tuple[int, int, dict]:
    json_path = pcb_path.with_suffix(".drc.json")
    proc = subprocess.run(
        [KICAD_CLI, "pcb", "drc", "--format", "json", "--output", str(json_path), str(pcb_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert json_path.exists(), f"kicad-cli drc failed: {proc.stderr}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    # Ignore non-electrical silkscreen/courtyard cosmetic warnings; check copper/shorts/clearance/unconnected
    viols = [
        v for v in data.get("violations", [])
        if v.get("type") not in ("silk_over_copper", "silk_edge_clearance", "lib_footprint_mismatch", "lib_footprint_issues", "text_height", "text_thickness")
    ]
    unconn = data.get("unconnected_items", [])
    return len(viols), len(unconn), data


@pytest.mark.parametrize("layers", [2, 3, 4])
def test_multilayer_crossing_boards_route_100pct(layers: int):
    board = make_synthetic_multilayer_board(layers=layers)
    stackup = stackup_for_layers(layers)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, max_ripup_iterations=8, prefer_gpu=True)
    classify_nets(board, stackup, rules)
    router = OhmiesRouter(board, stackup, rules)
    tracks, vias, stats = router.route()
    assert stats.routed_connections == stats.total_connections
    assert stats.total_length_mm > 0
    assert len(tracks) > 0
    # Verify distinct widths (power vs signal)
    assert board.net_rules["VCC"].trace_width_mm > board.net_rules["SIG_A"].trace_width_mm


def test_simple_1layer_board_e2e_drc():
    bdir = TEST_BOARDS_DIR / "simple_1layer"
    src_pcb = generate_simple_1layer_board(bdir)
    routed_pcb = bdir / "simple_1layer_routed.kicad_pcb"

    board = load_kicad_pcb(src_pcb)
    stackup = stackup_for_layers(1)
    rules = DesignRules(grid_step_mm=0.20, allow_vias=False, max_ripup_iterations=12, prefer_gpu=True)
    classify_nets(board, stackup, rules)
    router = OhmiesRouter(board, stackup, rules)
    tracks, vias, stats = router.route()
    report = analyze_signal_integrity(board, stackup, rules)

    save_routed_kicad_pcb(src_pcb, routed_pcb, board, tracks, vias)
    routed_pcb.with_suffix(".si.md").write_text(format_si_report_markdown(report), encoding="utf-8")
    routed_pcb.with_suffix(".si.json").write_text(si_report_to_json(report), encoding="utf-8")

    assert stats.total_vias == 0
    assert stats.routed_connections == stats.total_connections, f"Failed: {stats.failed_connections}"
    assert all(t.layer == "F.Cu" for t in tracks)
    # Power wider than signal
    assert board.net_rules["VIN"].trace_width_mm > board.net_rules["LED_A"].trace_width_mm

    if Path(KICAD_CLI).exists():
        n_viols, n_unconn, data = _run_drc(routed_pcb)
        assert n_unconn == 0, f"Unconnected items: {n_unconn}"
        assert n_viols == 0, f"DRC violations: {[(v['type'], v['description']) for v in data.get('violations', [])]}"


def test_complex_1layer_board_e2e_drc():
    bdir = TEST_BOARDS_DIR / "complex_1layer"
    src_pcb = generate_complex_1layer_board(bdir)
    routed_pcb = bdir / "complex_1layer_routed.kicad_pcb"

    board = load_kicad_pcb(src_pcb)
    stackup = stackup_for_layers(1)
    rules = DesignRules(grid_step_mm=0.20, allow_vias=False, max_ripup_iterations=16, prefer_gpu=True)
    classify_nets(board, stackup, rules)
    router = OhmiesRouter(board, stackup, rules)
    tracks, vias, stats = router.route()
    report = analyze_signal_integrity(board, stackup, rules)

    save_routed_kicad_pcb(src_pcb, routed_pcb, board, tracks, vias)
    routed_pcb.with_suffix(".si.md").write_text(format_si_report_markdown(report), encoding="utf-8")
    routed_pcb.with_suffix(".si.json").write_text(si_report_to_json(report), encoding="utf-8")

    assert stats.total_vias == 0
    assert stats.routed_connections == stats.total_connections, f"Failed: {stats.failed_connections}"
    assert all(t.layer == "F.Cu" for t in tracks)
    # Power nets strictly wider than standard signal nets
    assert board.net_rules["VIN"].trace_width_mm > board.net_rules["UART_TX"].trace_width_mm

    if Path(KICAD_CLI).exists():
        n_viols, n_unconn, data = _run_drc(routed_pcb)
        assert n_unconn == 0, f"Unconnected items: {n_unconn}"
        assert n_viols == 0, f"DRC violations: {[(v['type'], v['description']) for v in data.get('violations', [])]}"
