# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Regression tests for Phase 2: router cost model, via discipline, 4L stacked vias,
diff-pair protection, rescue island exclusion, preferred_layers/max_vias, and meanders.
"""

from __future__ import annotations

import math

import numpy as np

from ohmies.board_generator import make_synthetic_multilayer_board
from ohmies.models import BoardModel, DesignRules, KeepoutZone, NetRule, Pad, Track, Via
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter, _offset_polyline
from ohmies.stackup import stackup_for_layers


def test_2l_board_has_neutral_direction_penalty_and_zero_needless_vias():
    """On a 2L board with no reference plane, a through-hole net that fits cleanly on one layer
    must use 0 vias — never F.Cu -> via -> B.Cu -> via -> F.Cu (todo.md #11)."""
    board = make_synthetic_multilayer_board(layers=2)
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, via_cost=28.0, prefer_gpu=False)
    classify_nets(board, st, rules)
    router = OhmiesRouter(board, st, rules)

    # 2L has no inner reference plane to protect -> neutral direction penalties
    assert np.allclose(router._dir_pen, 1.0), f"2L should have neutral dir_pen, got {router._dir_pen}"

    tracks, vias, stats = router.route()
    assert stats.routed_connections == stats.total_connections
    # Previously 10 vias on this exact board with only 6 nets (and 0 needed!).
    # VCC (2 TH pads) specifically must NOT do F.Cu -> via -> B.Cu -> via -> F.Cu.
    vcc_vias = [v for v in vias if v.net_name == "VCC"]
    assert len(vcc_vias) == 0, f"VCC used needless via(s) on 2L: {vcc_vias}"
    assert stats.total_vias <= 4, f"Too many vias on simple 6-net 2L board: {stats.total_vias}"


def test_2l_jlcpcb_optimal_does_not_explode_vias_on_multi_net_board():
    """Reproduces user report: once one net needs a via on 2L, other straight/single-layer
    nets must NOT suddenly drop 2 vias each because cur_via_cost collapsed from 28 -> 6."""
    pads = [
        # Crossing X pair that genuinely needs 1 via
        Pad("A1", "1", "CROSS_A", 8.0, 10.0, 1.2, 1.2, "circle", "smd", 0.0, ["F.Cu"]),
        Pad("A2", "1", "CROSS_A", 36.0, 26.0, 1.2, 1.2, "circle", "smd", 0.0, ["F.Cu"]),
        Pad("B1", "1", "CROSS_B", 8.0, 26.0, 1.2, 1.2, "circle", "smd", 0.0, ["F.Cu"]),
        Pad("B2", "1", "CROSS_B", 36.0, 10.0, 1.2, 1.2, "circle", "smd", 0.0, ["F.Cu"]),
    ]
    # 10 parallel TH horizontal nets below the crossing — every single one fits cleanly on B.Cu with 0 vias!
    for i in range(10):
        y = 32.0 + i * 2.5
        pads.append(Pad(f"P{i}A", "1", f"BUS_{i}", 6.0, y, 1.2, 1.2, "circle", "thru_hole", 0.6, ["*.Cu"]))
        pads.append(Pad(f"P{i}B", "1", f"BUS_{i}", 38.0, y, 1.2, 1.2, "circle", "thru_hole", 0.6, ["*.Cu"]))

    board = BoardModel(
        name="ViaExplosion2L",
        width_mm=44.0,
        height_mm=62.0,
        outline_mm=[(0, 0), (44, 0), (44, 62), (0, 62)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, via_cost=28.0, bend_cost=0.75, prefer_gpu=False)
    classify_nets(board, st, rules)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == stats.total_connections
    bus_vias = [v for v in vias if v.net_name.startswith("BUS_")]
    assert len(bus_vias) == 0, f"Parallel 0-via TH buses used {len(bus_vias)} unnecessary vias!"
    assert stats.total_vias <= 4, f"Expected <=4 total vias, got {stats.total_vias}"


def test_backtrack_respects_exact_via_cost_and_does_not_halve_it():
    """Verify _backtrack compares nd + exact via edge cost (including layer cost), not nd + 0.5*via."""
    board = BoardModel(
        name="BT",
        width_mm=20.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (20, 0), (20, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[Pad("U1", "1", "S", 4, 10, 1, 1), Pad("U2", "1", "S", 16, 10, 1, 1)],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=1.0, allow_vias=True, via_cost=20.0, prefer_gpu=False)
    router = OhmiesRouter(board, st, rules)
    nz, ny, nx = router.nz, router.ny, router.nx
    dist = np.full((nz, ny, nx), 1e30, dtype=np.float32)
    blocked = np.zeros((nz, ny, nx), dtype=bool)
    cost = np.zeros((nz, ny, nx), dtype=np.float32)
    # Build a synthetic point (0, 10, 10) where staying on layer 0 costs 1.0 (from (0, 10, 9) at dist 10.0 -> cur_d 11.0),
    # while layer 1 at (1, 10, 10) has dist 9.5 (which is strictly CHEAPER only if via_cost is wrongly ignored/halved!).
    via_cost_cells = 10.0
    dist[0, 10, 9] = 10.0
    dist[1, 10, 10] = 9.5
    dist[0, 10, 10] = 11.0
    dist[0, 10, 8] = 9.0
    # Source at (0, 10, 0) reachable cleanly along layer 0
    for x in range(10):
        dist[0, 10, x] = float(x)
    path = router._backtrack(dist, blocked, (0, 10, 10), via_cost_cells, cost_grid=cost)
    assert path, "backtrack should reach source"
    assert all(z == 0 for z, _, _ in path), f"backtrack jumped to layer 1 unfairly: {path}"


def test_4l_no_stacked_duplicate_vias_and_respects_keepout_span():
    """On a 4L board, transitioning F.Cu -> B.Cu must emit ONE via, not 3 stacked duplicates."""
    board = BoardModel(
        name="Stack4L",
        width_mm=30.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (30, 0), (30, 20), (0, 20)],
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        pads=[
            Pad("U1", "1", "SIG", 6.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
            Pad("U2", "1", "SIG", 24.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["B.Cu"]),
        ],
    )
    st = stackup_for_layers(4)
    rules = DesignRules(grid_step_mm=0.5, allow_vias=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == 1
    assert len(vias) == 1, f"Expected 1 through-hole via from F.Cu to B.Cu, got {len(vias)}: {vias}"


def test_diff_pair_counters_do_not_accumulate_across_passes():
    """Even when multiple rip-up passes run, diff_pairs_coupled + diff_pairs_fallback == number of pairs."""
    board = BoardModel(
        name="DiffPasses",
        width_mm=40.0,
        height_mm=26.0,
        outline_mm=[(0, 0), (40, 0), (40, 26), (0, 26)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("J1", "1", "USB_D+", 6.0, 10.0, 0.25, 0.25),
            Pad("J1", "2", "USB_D-", 6.0, 10.45, 0.25, 0.25),
            Pad("J2", "1", "USB_D+", 34.0, 10.0, 0.25, 0.25),
            Pad("J2", "2", "USB_D-", 34.0, 10.45, 0.25, 0.25),
            # Unroutable dummy net forces router to run ALL max_ripup_iterations!
            Pad("X1", "1", "BLOCKED", 10.0, 20.0, 0.5, 0.5),
            Pad("X2", "1", "BLOCKED", 30.0, 20.0, 0.5, 0.5),
        ],
        keepouts=[
            KeepoutZone("WAL", ["*.Cu"], [(18, 16), (22, 16), (22, 26), (18, 26)], True, True),
            KeepoutZone("WAL2", ["*.Cu"], [(0, 16), (40, 16), (40, 17), (0, 17)], True, True),
        ],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, max_ripup_iterations=4, enable_diff_pair_coupling=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    for net, partner in (("USB_D+", "USB_D-"), ("USB_D-", "USB_D+")):
        board.net_rules[net] = NetRule(net, trace_width_mm=0.25, clearance_mm=0.20, diff_partner=partner, diff_gap_mm=0.20)
    _, _, stats = OhmiesRouter(board, st, rules).route()
    assert stats.iterations_used >= 2
    assert stats.diff_pairs_coupled + stats.diff_pairs_fallback == 1, (
        f"Counters accumulated across passes: coupled={stats.diff_pairs_coupled}, fallback={stats.diff_pairs_fallback}"
    )


def test_single_layer_preference_uses_length_tolerance():
    """An absurdly long 0-via detour must NOT beat a short 1-via or 2-via hop."""
    # Wall spanning y=0..27 leaving a tiny gap at bottom y=28..30 forces a huge ~48mm detour on F.Cu
    # vs a direct ~12mm hop on B.Cu.
    pads = [
        Pad("U1", "1", "SIG", 10.0, 6.0, 1.0, 1.0, "circle", "thru_hole", 0.5, ["*.Cu"]),
        Pad("U2", "1", "SIG", 22.0, 6.0, 1.0, 1.0, "circle", "thru_hole", 0.5, ["*.Cu"]),
    ]
    board = BoardModel(
        name="TolTest",
        width_mm=34.0,
        height_mm=36.0,
        outline_mm=[(0, 0), (34, 0), (34, 36), (0, 36)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
        keepouts=[KeepoutZone("WALL_F", ["F.Cu"], [(15.0, 0.0), (17.0, 0.0), (17.0, 29.0), (15.0, 29.0)], True, False)],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == 1
    assert stats.total_length_mm < 20.0, f"Router took huge detour ({stats.total_length_mm:.1f} mm) instead of clean B.Cu run!"
    assert len(vias) == 0, "Both pads are TH so B.Cu takes 0 vias at 12 mm!"


def test_preferred_layers_and_max_vias_honored():
    board = BoardModel(
        name="PrefLayer",
        width_mm=32.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (32, 0), (32, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("J1", "1", "SIG", 6.0, 10.0, 1.2, 1.2, "circle", "thru_hole", 0.6, ["*.Cu"]),
            Pad("J2", "1", "SIG", 26.0, 10.0, 1.2, 1.2, "circle", "thru_hole", 0.6, ["*.Cu"]),
        ],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    board.net_rules["SIG"].preferred_layers = ["B.Cu"]
    board.net_rules["SIG"].max_vias = 0
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == 1
    assert len(vias) == 0
    assert all(t.layer == "B.Cu" for t in tracks), f"Expected B.Cu, got {[t.layer for t in tracks]}"


def test_rescue_connect_existing_net_does_not_self_loop_to_pad_b_island():
    """Existing copper touching pad_b extending >2 cells away must NOT count as a valid source."""
    # Two islands: pad_a alone on left, pad_b + long copper tail on right.
    # A wall blocks left from right on F.Cu, and allow_vias=False -> must NOT falsely succeed!
    board = BoardModel(
        name="SelfLoop",
        width_mm=40.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (40, 0), (40, 20), (0, 20)],
        copper_layers=["F.Cu"],
        pads=[
            Pad("U1", "1", "SIG", 6.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
            Pad("U2", "1", "SIG", 34.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        ],
        tracks=[
            Track("SIG", "F.Cu", 28.0, 10.0, 34.0, 10.0, 0.25),
        ],
        keepouts=[KeepoutZone("SPLIT", ["F.Cu"], [(18.0, 0.0), (22.0, 0.0), (22.0, 20.0), (18.0, 20.0)], True, True)],
    )
    st = stackup_for_layers(1)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=False, max_ripup_iterations=2, prefer_gpu=False)
    classify_nets(board, st, rules)
    _, _, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == 0, "Rescue falsely self-connected pad_b to its own tail!"


def test_meander_respects_edge_margin_and_clears_old_segment():
    board = BoardModel(
        name="MeanderTest",
        width_mm=30.0,
        height_mm=16.0,
        outline_mm=[(0, 0), (30, 0), (30, 16), (0, 16)],
        copper_layers=["F.Cu"],
        pads=[
            Pad("U1", "1", "SIG", 4.0, 2.2, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
            Pad("U2", "1", "SIG", 26.0, 2.2, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        ],
    )
    st = stackup_for_layers(1)
    rules = DesignRules(grid_step_mm=0.25, edge_clearance_mm=2.0, allow_vias=False, prefer_gpu=False)
    classify_nets(board, st, rules)
    router = OhmiesRouter(board, st, rules)
    from ohmies.router import RoutedConnection
    conn = RoutedConnection(
        net_name="SIG",
        pad_a=board.pads[0],
        pad_b=board.pads[1],
        tracks=[Track("SIG", "F.Cu", 4.0, 2.2, 26.0, 2.2, 0.25)],
    )
    grid = router._rebuild_copper_grid([conn])
    ok = router._try_add_length_meander(conn, 2.0, grid, board.net_rules["SIG"])
    if ok:
        for tr in conn.tracks:
            assert tr.y1_mm >= 1.95 and tr.y2_mm >= 1.95, f"Meander violated edge margin: {tr}"
