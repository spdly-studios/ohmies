# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Regression tests for Phase 3: placer MST crossings, zero-drift snapshot/restore,
adaptive SA temperature scaling, tethered load caps, owner keepouts, and edge verification.
"""

from __future__ import annotations

import math

from ohmies.models import BoardModel, Footprint, KeepoutZone, Pad
from ohmies.placer import (
    _count_ratsnest_crossings,
    _drill_or_pad_conflict,
    _optimize_rotation_for_hpwl,
    auto_place_board,
    compute_hpwl,
)


def test_optimize_rotation_zero_drift_when_keeping_zero_deg():
    """Reverting from 90/180/270 trials must restore exact original floats with zero rounding drift."""
    pads = [
        Pad("U1", "1", "A", 10.1234, 12.0, 1.0, 1.0, angle_deg=0.0),
        Pad("U1", "2", "B", 16.9876, 12.0, 1.0, 1.0, angle_deg=0.0),
        Pad("J1", "1", "A", 4.0, 12.0, 1.0, 1.0),
        Pad("J1", "2", "B", 24.0, 12.0, 1.0, 1.0),
    ]
    fp = Footprint(
        "U1", "IC", 13.5555, 12.0, angle_deg=17.25, pad_indices=[0, 1],
        crtyd_min_x_mm=-4.0, crtyd_min_y_mm=-2.0, crtyd_max_x_mm=4.0, crtyd_max_y_mm=2.0,
        has_real_courtyard=True,
    )
    b = BoardModel(
        "Drift", 30.0, 25.0, outline_mm=[(0, 0), (30, 0), (30, 25), (0, 25)],
        pads=pads, footprints=[fp],
    )
    orig_fp = (fp.x_mm, fp.y_mm, fp.angle_deg, fp.crtyd_min_x_mm, fp.crtyd_min_y_mm, fp.crtyd_max_x_mm, fp.crtyd_max_y_mm)
    orig_pads = [(pads[0].x_mm, pads[0].y_mm, pads[0].angle_deg), (pads[1].x_mm, pads[1].y_mm, pads[1].angle_deg)]

    delta = _optimize_rotation_for_hpwl(fp, [], b, [], {}, 0.25, 1.0)
    assert delta == 0.0
    assert (fp.x_mm, fp.y_mm, fp.angle_deg, fp.crtyd_min_x_mm, fp.crtyd_min_y_mm, fp.crtyd_max_x_mm, fp.crtyd_max_y_mm) == orig_fp
    assert [(pads[0].x_mm, pads[0].y_mm, pads[0].angle_deg), (pads[1].x_mm, pads[1].y_mm, pads[1].angle_deg)] == orig_pads


def test_ratsnest_crossings_uses_mst_not_arbitrary_pad_order():
    """Two parallel horizontal nets with interleaved pad list order must report 0 MST crossings."""
    pads = [
        # NET_A pads listed out of left-to-right order: (5,10), (25,10), (15,10)
        Pad("P1", "1", "NET_A", 5.0, 10.0, 1.0, 1.0),
        Pad("P2", "1", "NET_A", 25.0, 10.0, 1.0, 1.0),
        Pad("P3", "1", "NET_A", 15.0, 10.0, 1.0, 1.0),
        # NET_B crosses nothing — wait: put NET_B vertically between x=15 and x=25? No, horizontal at y=14!
        # Wait: list NET_A zigzagging across NET_B in arbitrary pad order!
        Pad("P4", "1", "NET_A", 5.0, 18.0, 1.0, 1.0),
        Pad("P5", "1", "NET_A", 15.0, 18.0, 1.0, 1.0),
        # NET_B horizontal middle separator from (5,14) to (25,14) — crosses arbitrary list P3(15,10)->P4(5,18)
        # Wait: shortest MST connects P1(5,10)->P4(5,18) directly (crossing once), whereas list order connects
        # P1->P2->P3->P4->P5. Use two separate clusters instead:
        # Put NET_A: (5,10), (25,10), (6,10), (24,10) — zero crossings with NET_B: (5,14), (25,14)!
    ]
    # Clean deterministic case: NET_A strictly collinear along y=10, shuffled order, vs NET_B along y=14
    pads = [
        Pad("A1", "1", "NET_A", 5.0, 10.0, 1.0, 1.0),
        Pad("A2", "1", "NET_A", 25.0, 10.0, 1.0, 1.0),
        Pad("A3", "1", "NET_A", 15.0, 10.0, 1.0, 1.0),
        Pad("B1", "1", "NET_B", 5.0, 14.0, 1.0, 1.0),
        Pad("B2", "1", "NET_B", 25.0, 14.0, 1.0, 1.0),
        # Add A4 at (15, 18) and B3 at (15, 14): in list order A2->A3->A4->A5 jumps unnecessarily;
        # even simpler: list order P(5,10), P(25,20), P(5,20), P(25,10) forms an X (self-cross)
        # and intersects a vertical NET_B at x=15 (12..18)!
        Pad("C1", "1", "NET_X", 5.0, 10.0, 1.0, 1.0),
        Pad("C2", "1", "NET_X", 25.0, 20.0, 1.0, 1.0),
        Pad("C3", "1", "NET_X", 5.0, 20.0, 1.0, 1.0),
        Pad("C4", "1", "NET_X", 25.0, 10.0, 1.0, 1.0),
        # NET_M sits cleanly horizontally inside the rectangle (10,15)->(20,15):
        # MST of NET_X is perimeter sides (x=5, x=25, y=10 or y=20) => 0 crossings with NET_M!
        # Arbitrary pad order connects (5,10)->(25,20) and (5,20)->(25,10) => 2 FALSE crossings!
        Pad("M1", "1", "NET_M", 10.0, 15.0, 1.0, 1.0),
        Pad("M2", "1", "NET_M", 20.0, 15.0, 1.0, 1.0),
    ]
    b = BoardModel("MSTCross", 35.0, 30.0, outline_mm=[(0, 0), (35, 0), (35, 30), (0, 30)], pads=pads)
    assert _count_ratsnest_crossings(b) == 0


def test_anneal_handles_large_scale_board_and_keeps_load_cap_tethered():
    """Large board (high HPWL) must improve placement without freezing and keep crystal + load caps tight."""
    pads = [
        Pad("U1", "1", "3V3", 60.0, 45.0, 1.2, 1.2),
        Pad("U1", "2", "GND", 60.0, 48.0, 1.2, 1.2),
        Pad("U1", "3", "XTAL_IN", 68.0, 45.0, 1.2, 1.2),
        Pad("U1", "4", "XTAL_OUT", 68.0, 48.0, 1.2, 1.2),
        Pad("U1", "5", "S1", 64.0, 40.0, 1.2, 1.2),
        Pad("U1", "6", "S2", 64.0, 52.0, 1.2, 1.2),
        Pad("Y1", "1", "XTAL_IN", 10.0, 80.0, 1.2, 1.2),
        Pad("Y1", "2", "XTAL_OUT", 13.0, 80.0, 1.2, 1.2),
        Pad("C2", "1", "XTAL_IN", 110.0, 10.0, 1.0, 1.0),
        Pad("C2", "2", "GND", 112.0, 10.0, 1.0, 1.0),
        Pad("R1", "1", "S1", 115.0, 85.0, 1.0, 1.0),
        Pad("R1", "2", "OUT1", 117.0, 85.0, 1.0, 1.0),
        Pad("R2", "1", "S2", 8.0, 8.0, 1.0, 1.0),
        Pad("R2", "2", "OUT2", 10.0, 8.0, 1.0, 1.0),
        Pad("J1", "1", "OUT1", 10.0, 45.0, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "OUT2", 10.0, 47.5, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
    ]
    b = BoardModel("LargeScale", 130.0, 100.0, outline_mm=[(0, 0), (130, 0), (130, 100), (0, 100)], pads=pads)
    hpwl_before = compute_hpwl(b)
    stats = auto_place_board(b, edge_margin_mm=2.0)
    by_ref = {fp.ref: fp for fp in b.footprints}
    assert stats.hpwl_after_mm < hpwl_before * 0.55
    assert stats.overlaps_remaining == 0
    assert stats.outside_edge_remaining == 0
    # Load cap C2 must stay tightly paired next to crystal Y1
    d_c2_y1 = math.hypot(by_ref["C2"].x_mm - by_ref["Y1"].x_mm, by_ref["C2"].y_mm - by_ref["Y1"].y_mm)
    assert d_c2_y1 < 8.0, f"Load cap drifted away from crystal: {d_c2_y1:.1f} mm"


def test_auto_place_reports_real_edge_margin_and_respects_keepout_in_stats():
    """Step 22 must check caller's actual edge_margin_mm (not hardcoded 0.45) and include keepouts."""
    pads = [
        Pad("U1", "1", "3V3", 10.0, 10.0, 1.2, 1.2),
        Pad("U1", "2", "GND", 12.0, 10.0, 1.2, 1.2),
        Pad("J1", "1", "3V3", 20.0, 10.0, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "GND", 20.0, 12.5, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
    ]
    ko = KeepoutZone("NO_FP", ["*.Cu"], [(0.0, 0.0), (50.0, 0.0), (50.0, 10.0), (0.0, 10.0)], no_footprints=True)
    b = BoardModel("EdgeVerify", 50.0, 40.0, outline_mm=[(0, 0), (50, 0), (50, 40), (0, 40)], pads=pads, keepouts=[ko])
    stats = auto_place_board(b, edge_margin_mm=2.0)
    assert stats.overlaps_remaining == 0
    assert stats.outside_edge_remaining == 0
    for fp in b.footprints:
        bx0, by0, bx1, by1 = fp.world_bbox()
        assert b.is_bbox_inside_outline(bx0, by0, bx1, by1, margin_mm=1.9)


def test_board_rect_bounds_matches_polygon_and_rejects_non_rect():
    """Axis-aligned rect fast path must match general polygon queries and reject non-rect shapes."""
    rect_poly = [(10.0, 20.0), (60.0, 20.0), (60.0, 50.0), (10.0, 50.0)]
    rect = BoardModel("Rect", 50.0, 30.0, outline_mm=rect_poly)
    assert rect._rect_bounds() == (10.0, 20.0, 60.0, 50.0)
    assert rect.bounds() == (10.0, 20.0, 60.0, 50.0)

    # Compare against an equivalent 5-vertex collinear polygon that bypasses _rect_bounds()
    poly_eq = BoardModel(
        "RectPoly5", 50.0, 30.0,
        outline_mm=[(10.0, 20.0), (35.0, 20.0), (60.0, 20.0), (60.0, 50.0), (10.0, 50.0)],
    )
    assert poly_eq._rect_bounds() is None
    for x, y in [(12.0, 22.0), (35.0, 35.0), (59.5, 49.5), (8.0, 25.0), (62.0, 55.0)]:
        assert math.isclose(rect.distance_to_outline_mm(x, y), poly_eq.distance_to_outline_mm(x, y), abs_tol=1e-9)
        for m in (0.0, 1.0, 3.0):
            assert rect.is_point_inside_outline(x, y, m) == poly_eq.is_point_inside_outline(x, y, m)
    for box in [(12.0, 22.0, 20.0, 30.0), (10.5, 20.5, 59.5, 49.5), (9.0, 22.0, 20.0, 30.0)]:
        for m in (0.0, 0.5, 2.0):
            assert rect.is_bbox_inside_outline(*box, margin_mm=m) == poly_eq.is_bbox_inside_outline(*box, margin_mm=m)

    # Reject chamfered / trapezoid / degenerate outlines
    assert BoardModel("Chamfer", 50.0, 30.0, outline_mm=[(2, 0), (50, 0), (50, 30), (0, 30)])._rect_bounds() is None
    assert BoardModel("Bowtie", 50.0, 30.0, outline_mm=[(0, 0), (50, 0), (50, 0), (0, 30)])._rect_bounds() is None
    assert BoardModel("Flat", 50.0, 0.0, outline_mm=[(0, 0), (50, 0), (50, 0), (0, 0)])._rect_bounds() is None


def test_drill_or_pad_conflict_skips_stencil_pads_and_uses_broad_phase():
    """Non-copper stencil pads must not trigger conflicts; distant pairs stay False; real overlap is True."""
    pads = [
        # Stencil-only pad (F.Paste, drill_mm == 0) overlapping U2's copper pad at (10, 10)
        Pad("U1", "S1", "", 10.0, 10.0, 1.2, 1.2, layers=["F.Paste"]),
        # Copper pad on U1 far away at (40, 40)
        Pad("U1", "1", "A", 40.0, 40.0, 1.0, 1.0, layers=["F.Cu"]),
        # Copper pad on U2 at (10, 10)
        Pad("U2", "1", "B", 10.0, 10.0, 1.0, 1.0, layers=["F.Cu"]),
        # Copper pad on U3 right next to U2 (edge gap 0.1 mm < 0.25 mm default)
        Pad("U3", "1", "C", 11.1, 10.0, 1.0, 1.0, layers=["F.Cu"]),
        # Copper pad on U4 well clear of U2
        Pad("U4", "1", "D", 30.0, 10.0, 1.0, 1.0, layers=["F.Cu"]),
    ]
    u1 = Footprint("U1", "IC", 25.0, 25.0, pad_indices=[0, 1])
    u2 = Footprint("U2", "IC", 10.0, 10.0, pad_indices=[2])
    u3 = Footprint("U3", "IC", 11.1, 10.0, pad_indices=[3])
    u4 = Footprint("U4", "IC", 30.0, 10.0, pad_indices=[4])
    cache = {}
    assert _drill_or_pad_conflict(u1, u2, pads, env_cache=cache) is False
    assert _drill_or_pad_conflict(u2, u4, pads, env_cache=cache) is False
    assert _drill_or_pad_conflict(u2, u3, pads, env_cache=cache) is True

    # Moving U4 onto U2 must auto-invalidate env_cache and detect the conflict
    u4.x_mm = 10.2
    pads[4].x_mm = 10.2
    assert _drill_or_pad_conflict(u2, u4, pads, env_cache=cache) is True
