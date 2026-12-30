# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Routing a differential pair as a pair.

Before this, each side of a pair was routed as if it were alone and the shorter side got
trombone meanders afterwards to equalise the skew. The second side now follows the first at
the gap the impedance solver chose, and the meander pass has almost nothing left to fix.
"""

import math

from ohmies.models import BoardModel, DesignRules, KeepoutZone, NetRule, Pad
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter, _offset_polyline
from ohmies.stackup import stackup_for_layers

PAIR = ("USB_D+", "USB_D-")


def _point_to_track_mm(px: float, py: float, tr) -> float:
    ax, ay, bx, by = tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


def _board(pitch_mm: float = 0.45, keepouts=None) -> BoardModel:
    """A connector pair at ``pitch_mm`` on the left, another on the right, plus a VBUS net."""
    return BoardModel(
        name="Diff_Pair",
        width_mm=40.0,
        height_mm=24.0,
        outline_mm=[(0, 0), (40, 0), (40, 24), (0, 24)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("J1", "1", "USB_D+", 6.0, 10.0, 0.25, 0.25),
            Pad("J1", "2", "USB_D-", 6.0, 10.0 + pitch_mm, 0.25, 0.25),
            Pad("J2", "1", "USB_D+", 34.0, 10.0, 0.25, 0.25),
            Pad("J2", "2", "USB_D-", 34.0, 10.0 + pitch_mm, 0.25, 0.25),
            Pad("J3", "1", "VBUS", 6.0, 18.0, 0.8, 0.8),
            Pad("J3", "2", "VBUS", 34.0, 18.0, 0.8, 0.8),
        ],
        keepouts=list(keepouts or []),
    )


def _route(board: BoardModel, coupling: bool = True, width_mm: float = 0.25, gap_mm: float = 0.20):
    stackup = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, enable_diff_pair_coupling=coupling)
    classify_nets(board, stackup, rules)
    for net in PAIR:
        partner = PAIR[1] if net == PAIR[0] else PAIR[0]
        board.net_rules[net] = NetRule(
            net_name=net,
            trace_width_mm=width_mm,
            clearance_mm=0.20,
            diff_partner=partner,
            diff_gap_mm=gap_mm,
        )
    return OhmiesRouter(board, stackup, rules).route()


def _centre_gaps(tracks, net_a: str, net_b: str):
    """Centre-to-centre distance from net B's run to net A, sampled along B."""
    a = [t for t in tracks if t.net_name == net_a]
    b = [t for t in tracks if t.net_name == net_b]
    gaps = []
    for tr in b:
        for frac in (0.25, 0.5, 0.75):
            px = tr.x1_mm + (tr.x2_mm - tr.x1_mm) * frac
            py = tr.y1_mm + (tr.y2_mm - tr.y1_mm) * frac
            if a:
                gaps.append(min(_point_to_track_mm(px, py, other) for other in a))
    gaps.sort()
    return gaps


def _skew(tracks) -> float:
    la = sum(t.length_mm for t in tracks if t.net_name == PAIR[0])
    lb = sum(t.length_mm for t in tracks if t.net_name == PAIR[1])
    return abs(la - lb)


def test_a_declared_pair_is_routed_side_by_side_at_the_declared_gap():
    board = _board(pitch_mm=0.45)
    tracks, vias, stats = _route(board, coupling=True, width_mm=0.25, gap_mm=0.20)

    assert stats.routed_connections == stats.total_connections
    assert stats.diff_pairs_coupled == 1, "the second side should have been laid beside the first"
    assert stats.diff_pairs_fallback == 0
    assert stats.achieved_diff_gaps_mm.get(PAIR[1]) == 0.2

    gaps = _centre_gaps(tracks, PAIR[0], PAIR[1])
    assert gaps, "both sides must have copper"
    centre = 0.25 + 0.20
    assert abs(gaps[len(gaps) // 2] - centre) <= 0.02, f"median centre distance {gaps[len(gaps) // 2]:.3f} mm"
    assert gaps[0] >= 0.25 + 0.20 - 0.02, "the sides must not come closer than the pair's gap"
    assert _skew(tracks) <= 0.02, "a coupled pair needs no length correction"


def test_coupling_cuts_the_skew_the_meander_pass_has_to_fix():
    # A keepout in the middle forces both sides to detour; routed independently they detour
    # differently, which is exactly the skew the meanders then have to chase.
    keepout = KeepoutZone(
        name="DETOUR",
        points_mm=[(18.0, 4.0), (22.0, 4.0), (22.0, 13.0), (18.0, 13.0)],
        no_tracks=True,
        no_vias=True,
    )
    tracks_on, _, stats_on = _route(_board(0.45, [keepout]), coupling=True)
    tracks_off, _, stats_off = _route(_board(0.45, [keepout]), coupling=False)

    assert stats_on.routed_connections == stats_on.total_connections
    assert stats_off.routed_connections == stats_off.total_connections
    assert stats_on.diff_pairs_coupled == 1
    assert stats_off.diff_pairs_coupled == 0

    skew_on = _skew(tracks_on)
    skew_off = _skew(tracks_off)
    assert skew_on < skew_off, f"coupled skew {skew_on:.3f} mm vs independent {skew_off:.3f} mm"


def test_every_pair_attempt_ends_in_exactly_one_counter():
    # Coupled or fallen back, never both and never neither: the run has to say what it did with
    # a pair, otherwise a pair that quietly routed independently looks like a coupled one.
    corridor = KeepoutZone(
        name="NO_COUPLING",
        points_mm=[(10.0, 10.3), (30.0, 10.3), (30.0, 11.0), (10.0, 11.0)],
        no_tracks=True,
        no_vias=True,
    )
    for keepouts in ([], [corridor]):
        tracks, vias, stats = _route(_board(pitch_mm=0.45, keepouts=keepouts), coupling=True)
        assert stats.routed_connections == stats.total_connections
        assert stats.diff_pairs_coupled + stats.diff_pairs_fallback == 1


def test_a_partner_that_changes_layer_is_not_coupled():
    # A coupled side can only follow its partner on one layer. A partner with vias must come back
    # as "route independently" rather than as a broken parallel path.
    from ohmies.models import Track
    from ohmies.router import RoutedConnection

    board = _board(pitch_mm=0.45)
    stackup = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, stackup, rules)
    rule = NetRule("USB_D-", trace_width_mm=0.25, clearance_mm=0.2, diff_partner="USB_D+", diff_gap_mm=0.2)
    board.net_rules["USB_D-"] = rule
    router = OhmiesRouter(board, stackup, rules)
    partner = RoutedConnection(
        net_name="USB_D+",
        pad_a=board.pads[0],
        pad_b=board.pads[2],
        tracks=[
            Track("USB_D+", "F.Cu", 6.0, 10.0, 20.0, 10.0, 0.25),
            Track("USB_D+", "B.Cu", 20.0, 10.0, 34.0, 10.0, 0.25),
        ],
        vias=[],
    )
    conn, gap = router._coupled_pair_connection(
        "USB_D-", board.pads[1], board.pads[3], partner, router._base_grid, rule
    )
    assert conn is None and gap == 0.0


def test_a_pair_with_coupling_switched_off_routes_the_old_way():
    board = _board(pitch_mm=0.45)
    tracks, vias, stats = _route(board, coupling=False)

    assert stats.routed_connections == stats.total_connections
    assert stats.diff_pairs_coupled == 0
    assert stats.diff_pairs_fallback == 0
    assert stats.achieved_diff_gaps_mm == {}


def test_offset_polyline_keeps_a_straight_run_parallel():
    line = [(0.0, 0.0), (10.0, 0.0)]
    assert _offset_polyline(line, 0.5) == [(0.0, 0.5), (10.0, 0.5)]
    assert _offset_polyline(line, -0.5) == [(0.0, -0.5), (10.0, -0.5)]

    # A right-angle corner is mitred, so both legs keep the offset distance
    corner = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    offset = _offset_polyline(corner, 1.0)
    assert abs(offset[0][1] - 1.0) < 1e-9
    assert abs(offset[1][0] - 9.0) < 1e-9 and abs(offset[1][1] - 1.0) < 1e-9
    assert abs(offset[2][0] - 9.0) < 1e-9
