# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""The DRC fix pass: repair what can be repaired, report the rest."""

from ohmies.drc_fix import check_board, fix_board, format_drc_fix_text
from ohmies.models import BoardModel, DesignRules, KeepoutZone, NetRule, Pad, Track
from ohmies.net_classifier import classify_nets
from ohmies.stackup import stackup_for_layers


def _board(pads, tracks=None, keepouts=None) -> BoardModel:
    return BoardModel(
        name="DrcFix",
        width_mm=40.0,
        height_mm=30.0,
        outline_mm=[(0, 0), (40, 0), (40, 30), (0, 30)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=list(pads),
        tracks=list(tracks or []),
        keepouts=list(keepouts or []),
    )


def _rules(board: BoardModel, widths=None) -> tuple:
    stackup = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, default_clearance_mm=0.20, min_trace_width_mm=0.15)
    classify_nets(board, stackup, rules)
    for net, width in (widths or {}).items():
        rule = board.net_rules.get(net) or NetRule(net_name=net)
        rule.trace_width_mm = width
        board.net_rules[net] = rule
    return stackup, rules


def test_a_narrow_track_is_widened_to_its_rule():
    board = _board(
        pads=[Pad("J1", "1", "SIG", 6.0, 10.0, 0.8, 0.8), Pad("J2", "1", "SIG", 34.0, 10.0, 0.8, 0.8)],
        tracks=[Track("SIG", "F.Cu", 6.0, 10.0, 34.0, 10.0, 0.10)],
    )
    stackup, rules = _rules(board, {"SIG": 0.25})

    before = check_board(board, rules)
    assert [v.kind for v in before] == ["min_width"]

    report = fix_board(board, stackup, rules)

    assert report.clean
    assert len(report.fixes) == 1
    assert report.fixes[0].action == "widen_track"
    assert abs(board.tracks[0].width_mm - 0.25) < 1e-9
    assert "widened" in report.fixes[0].detail


def test_a_clearance_violation_is_repaired_by_re_routing_the_shorter_net():
    # STRAY carries a stray segment that runs too close to the long SIG run. STRAY is the shorter
    # net, so the pass re-routes it between its own pads, which drops the stray segment.
    board = _board(
        pads=[
            Pad("J1", "1", "SIG", 6.0, 10.0, 0.8, 0.8),
            Pad("J2", "1", "SIG", 34.0, 10.0, 0.8, 0.8),
            Pad("U1", "1", "STRAY", 10.0, 22.0, 0.8, 0.8),
            Pad("U1", "2", "STRAY", 30.0, 22.0, 0.8, 0.8),
        ],
        tracks=[
            Track("SIG", "F.Cu", 6.0, 10.0, 34.0, 10.0, 0.25),
            Track("STRAY", "F.Cu", 12.0, 10.35, 20.0, 10.35, 0.25),
        ],
    )
    stackup, rules = _rules(board, {"SIG": 0.25, "STRAY": 0.25})

    before = check_board(board, rules)
    assert any(v.kind == "clearance" for v in before), "the fixture must start with a violation"

    report = fix_board(board, stackup, rules)

    assert report.fixes, "the pass must repair something"
    assert all(f.action == "reroute_net" for f in report.fixes)
    assert report.clean, format_drc_fix_text(report)
    # The stray segment is gone and STRAY is routed between its pads instead
    assert not any(t.net_name == "STRAY" and abs(t.y1_mm - 10.35) < 0.1 for t in board.tracks)
    assert any(t.net_name == "STRAY" for t in board.tracks)


def test_a_violation_it_cannot_repair_is_reported_with_the_reason():
    # STRAY's pads sit under a keepout, so re-routing it cannot succeed. The pass must leave the
    # board as it found it and say why, not drop the finding.
    keepout = KeepoutZone(
        name="NO_ROUTE",
        points_mm=[(8.0, 20.0), (32.0, 20.0), (32.0, 24.0), (8.0, 24.0)],
        no_tracks=True,
        no_vias=True,
    )
    board = _board(
        pads=[
            Pad("J1", "1", "SIG", 6.0, 10.0, 0.8, 0.8),
            Pad("J2", "1", "SIG", 34.0, 10.0, 0.8, 0.8),
            Pad("U1", "1", "STRAY", 10.0, 22.0, 0.8, 0.8),
            Pad("U1", "2", "STRAY", 30.0, 22.0, 0.8, 0.8),
        ],
        tracks=[
            Track("SIG", "F.Cu", 6.0, 10.0, 34.0, 10.0, 0.25),
            Track("STRAY", "F.Cu", 12.0, 10.35, 20.0, 10.35, 0.25),
        ],
        keepouts=[keepout],
    )
    stackup, rules = _rules(board, {"SIG": 0.25, "STRAY": 0.25})

    tracks_before = [(t.net_name, t.x1_mm, t.y1_mm, t.x2_mm, t.y2_mm) for t in board.tracks]
    report = fix_board(board, stackup, rules)

    assert not report.clean
    assert report.fixes == []
    assert report.unfixed, "an unfixable finding must be reported"
    assert all(reason for _, reason in report.unfixed)
    assert [(t.net_name, t.x1_mm, t.y1_mm, t.x2_mm, t.y2_mm) for t in board.tracks] == tracks_before, (
        "a failed repair must not leave a partial edit behind"
    )


def test_a_clean_board_reports_nothing_and_changes_nothing():
    board = _board(
        pads=[Pad("J1", "1", "SIG", 6.0, 10.0, 0.8, 0.8), Pad("J2", "1", "SIG", 34.0, 10.0, 0.8, 0.8)],
        tracks=[Track("SIG", "F.Cu", 6.0, 10.0, 34.0, 10.0, 0.25)],
    )
    stackup, rules = _rules(board, {"SIG": 0.25})

    report = fix_board(board, stackup, rules)

    assert report.clean
    assert report.fixes == []
    assert report.unfixed == []
    assert report.rounds == 0
    assert "already clean" in report.summary()


def test_the_round_budget_is_respected():
    board = _board(
        pads=[Pad("J1", "1", "SIG", 6.0, 10.0, 0.8, 0.8), Pad("J2", "1", "SIG", 34.0, 10.0, 0.8, 0.8)],
        tracks=[Track("SIG", "F.Cu", 6.0, 10.0, 34.0, 10.0, 0.10)],
    )
    stackup, rules = _rules(board, {"SIG": 0.25})

    report = fix_board(board, stackup, rules, max_rounds=1)
    assert report.rounds == 1
    assert report.clean
