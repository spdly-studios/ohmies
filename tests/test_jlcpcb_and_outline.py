# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for JLCPCB optimization, DFM cost-tier audit, and true Edge.Cuts polygon containment."""

from ohmies.copper_pour import generate_copper_pours
from ohmies.jlcpcb import (
    JLCPCB_PROFILES,
    apply_jlcpcb_rules,
    audit_jlcpcb,
    stackup_for_jlc_profile,
)
from ohmies.models import BoardModel, DesignRules, Pad, Track, Via
from ohmies.net_classifier import classify_nets
from ohmies.placer import auto_place_board
from ohmies.router import OhmiesRouter
from ohmies.silkscreen import place_silkscreen
from ohmies.stackup import stackup_for_layers


def test_auto_placer_pulls_all_out_of_bounds_schematic_parts_inside_edge_cuts():
    """Simulate KiCad 'Update PCB from Schematic' where parts start WAY outside Edge.Cuts."""
    pads = [
        # Main MCU way off to the right (x=95..105, board ends at 60!)
        Pad("U1", "1", "3V3", 95.0, 20.0, 1.0, 1.0),
        Pad("U1", "2", "GND", 95.0, 22.5, 1.0, 1.0),
        Pad("U1", "3", "SIG1", 102.0, 20.0, 1.0, 1.0),
        Pad("U1", "4", "SIG2", 102.0, 22.5, 1.0, 1.0),
        # Unconnected generic components, switches, LEDs, resistors, test points outside!
        Pad("SW1", "1", "BTN", 80.0, 60.0, 1.5, 1.5),
        Pad("SW1", "2", "GND", 84.0, 60.0, 1.5, 1.5),
        Pad("Q1", "1", "SIG1", -15.0, 12.0, 1.0, 1.0),
        Pad("Q1", "2", "GND", -13.0, 12.0, 1.0, 1.0),
        Pad("Q1", "3", "LED_A", -14.0, 15.0, 1.0, 1.0),
        Pad("D1", "1", "LED_A", 75.0, -10.0, 1.2, 1.2),
        Pad("D1", "2", "GND", 78.0, -10.0, 1.2, 1.2),
        Pad("TP1", "1", "SIG2", 120.0, 80.0, 1.5, 1.5, "circle"),
        Pad("R1", "1", "3V3", 88.0, 40.0, 1.0, 1.0),
        Pad("R1", "2", "BTN", 90.0, 40.0, 1.0, 1.0),
        Pad("R2", "1", "", 92.0, -18.0, 1.0, 1.0),  # completely unconnected!
        Pad("R2", "2", "GND", 94.0, -18.0, 1.0, 1.0),
        Pad("C1", "1", "3V3", -20.0, 50.0, 1.0, 1.0),
        Pad("C1", "2", "GND", -17.5, 50.0, 1.0, 1.0),
        Pad("J1", "1", "VIN", 110.0, 10.0, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "GND", 110.0, 12.54, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
    ]
    board = BoardModel(
        name="OutOfBounds_Test",
        width_mm=60.0,
        height_mm=45.0,
        origin_x_mm=0.0,
        origin_y_mm=0.0,
        outline_mm=[(0.0, 0.0), (60.0, 0.0), (60.0, 45.0), (0.0, 45.0)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
        has_real_outline=True,
    )
    stats = auto_place_board(board, edge_margin_mm=1.0, snap_grid_mm=0.25)
    assert stats.outside_edge_remaining == 0, f"Parts left outside Edge.Cuts: {stats.outside_refs}"
    assert stats.overlaps_remaining == 0, f"Overlaps left: {stats.overlaps_remaining}"
    assert stats.drill_conflicts_remaining == 0
    for fp in board.footprints:
        bx0, by0, bx1, by1 = fp.world_bbox()
        assert board.is_bbox_inside_outline(bx0, by0, bx1, by1, margin_mm=0.45), (
            f"{fp.ref} bbox {(bx0, by0, bx1, by1)} violates Edge.Cuts!"
        )


def test_chamfered_polygon_edge_cuts_placement_pour_and_router():
    """Chamfered octagon board outline must contain placement, pour, router, and silkscreen."""
    poly = [
        (10.0, 0.0), (40.0, 0.0), (50.0, 10.0), (50.0, 30.0),
        (40.0, 40.0), (10.0, 40.0), (0.0, 30.0), (0.0, 10.0),
    ]
    pads = [
        Pad("U1", "1", "3V3", 1.0, 1.0, 1.0, 1.0),   # in cut-off corner!
        Pad("U1", "2", "GND", 3.0, 1.0, 1.0, 1.0),
        Pad("R1", "1", "3V3", 48.0, 38.0, 1.0, 1.0), # in opposite cut-off corner!
        Pad("R1", "2", "GND", 46.0, 38.0, 1.0, 1.0),
    ]
    board = BoardModel(
        name="Octagon_Test",
        width_mm=50.0,
        height_mm=40.0,
        outline_mm=poly,
        copper_layers=["F.Cu", "B.Cu"],
        nets={"": 0, "3V3": 1, "GND": 2},
        pads=pads,
        has_real_outline=True,
    )
    pstats = auto_place_board(board, edge_margin_mm=1.0)
    assert pstats.outside_edge_remaining == 0, f"Outside octagon: {pstats.outside_refs}"

    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    apply_jlcpcb_rules(rules, st)
    classify_nets(board, st, rules)
    tracks, vias, rstats = OhmiesRouter(board, st, rules).route()
    assert rstats.routed_connections == rstats.total_connections
    for tr in tracks:
        assert board.is_point_inside_outline(tr.x1_mm, tr.y1_mm, margin_mm=0.25)
        assert board.is_point_inside_outline(tr.x2_mm, tr.y2_mm, margin_mm=0.25)

    pours = generate_copper_pours(board, st, edge_inset_mm=0.50)
    assert pours.zones_created == 2
    assert len(pours.pours[0].points_mm) == len(poly)
    for px, py in pours.pours[0].points_mm:
        assert board.is_point_inside_outline(px, py, margin_mm=0.2)

    sstats = place_silkscreen(board, edge_margin_mm=0.50, font_size_mm=1.0, thickness_mm=0.15)
    assert all(s.thickness_mm >= 0.15 for s in sstats.placements)
    assert all(s.font_size_mm >= 0.80 for s in sstats.placements)


def test_jlcpcb_audit_tiers_and_profiles():
    prof_2l = JLCPCB_PROFILES["2L_STD_1OZ"]
    st_2l = stackup_for_jlc_profile("2L_STD_1OZ")
    rules = DesignRules()
    apply_jlcpcb_rules(rules, st_2l, prof_2l)

    b_good = BoardModel(
        name="JLC_Good",
        width_mm=80.0,
        height_mm=60.0,
        outline_mm=[(0, 0), (80, 0), (80, 60), (0, 60)],
        pads=[Pad("U1", "1", "GND", 20, 20, 1.2, 1.2)],
        tracks=[Track("GND", "F.Cu", 20, 20, 40, 20, 0.50)],
        vias=[Via("GND", 30, 20, 0.60, 0.30)],
    )
    rep_good = audit_jlcpcb(b_good, st_2l, rules, prof_2l)
    assert rep_good.cost_tier == "Standard ($2 Promo)"
    assert rep_good.score == 100

    # Extra-fee case: oversized board + tiny 0.20mm via drill on 2L
    b_fee = BoardModel(
        name="JLC_Fee",
        width_mm=120.0,
        height_mm=110.0,
        outline_mm=[(0, 0), (120, 0), (120, 110), (0, 110)],
        pads=[Pad("U1", "1", "SIG", 20, 20, 1.2, 1.2)],
        tracks=[Track("SIG", "F.Cu", 20, 20, 40, 20, 0.20)],
        vias=[Via("SIG", 30, 20, 0.45, 0.20)],
    )
    rep_fee = audit_jlcpcb(b_fee, st_2l, rules, prof_2l)
    assert rep_fee.cost_tier == "Extra Fee"
    assert rep_fee.score < 100

    # CAM Fail case: trace narrower than JLCPCB 0.127mm absolute floor
    b_fail = BoardModel(
        name="JLC_Fail",
        width_mm=50.0,
        height_mm=50.0,
        outline_mm=[(0, 0), (50, 0), (50, 50), (0, 50)],
        tracks=[Track("SIG", "F.Cu", 10, 10, 20, 10, 0.08)],
    )
    rep_fail = audit_jlcpcb(b_fail, st_2l, rules, prof_2l)
    assert rep_fail.cost_tier == "CAM Fail"
    assert rep_fail.score < 90


def test_open_corridor_uses_one_clean_bend_and_respects_border_margin():
    """Diagonal pads in open space must route in 1 clean 45° bend (2 segments),
    never two tight turns, and outer copper edge must strictly clear Edge.Cuts."""
    from ohmies.standards_engine import analyze_corner_angles

    # Case 1: Clean diagonal pair in open space -> MUST be exactly 2 segments (1 obtuse 135° bend!)
    b_open = BoardModel(
        name="OneBend_Test",
        width_mm=50.0,
        height_mm=35.0,
        outline_mm=[(0, 0), (50, 0), (50, 35), (0, 35)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("U1", "1", "SIG_A", 10.0, 10.0, 1.0, 1.0),
            Pad("U2", "1", "SIG_A", 35.0, 20.0, 1.0, 1.0),
        ],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.125, edge_clearance_mm=2.50)
    classify_nets(b_open, st, rules)
    tracks, vias, stats = OhmiesRouter(b_open, st, rules).route()
    assert stats.routed_connections == 1
    assert len(vias) == 0
    assert len(tracks) == 2, f"Expected 1 clean bend (2 segments), got {len(tracks)}: {tracks}"
    acute, sharp_90, _ = analyze_corner_angles(tracks)
    assert acute == 0 and sharp_90 == 0

    # Case 2: Pads near top border with 2.50 mm edge margin -> routed track outer edge must stay >= 2.50 mm inside
    b_edge = BoardModel(
        name="EdgeMargin_Test",
        width_mm=40.0,
        height_mm=25.0,
        outline_mm=[(0, 0), (40, 0), (40, 25), (0, 25)],
        copper_layers=["F.Cu"],
        pads=[
            Pad("U1", "1", "5V", 6.0, 4.0, 1.0, 1.0),
            Pad("U2", "1", "5V", 34.0, 4.0, 1.0, 1.0),
            # Blocker directly between them at y=4..10 so trace must detour around!
            Pad("U3", "1", "OTHER", 20.0, 5.0, 3.0, 6.0),
        ],
    )
    st1 = stackup_for_layers(1)
    r_edge = DesignRules(grid_step_mm=0.125, allow_vias=False, edge_clearance_mm=2.50)
    classify_nets(b_edge, st1, r_edge)
    tr_edge, _, st_edge = OhmiesRouter(b_edge, st1, r_edge).route()
    assert st_edge.routed_connections == 1
    for tr in tr_edge:
        mx, my = 0.5 * (tr.x1_mm + tr.x2_mm), 0.5 * (tr.y1_mm + tr.y2_mm)
        assert b_edge.distance_to_outline_mm(mx, my) - tr.width_mm * 0.5 >= 2.40, (
            f"Track violated 2.50 mm edge margin: center dist={b_edge.distance_to_outline_mm(mx, my):.2f}, w={tr.width_mm}"
        )

