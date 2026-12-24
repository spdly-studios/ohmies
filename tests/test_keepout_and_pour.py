# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for keepout/rule-area enforcement and automatic copper pour generation."""

from pathlib import Path

from ohmies.copper_pour import generate_copper_pours, point_in_polygon
from ohmies.kicad_sexpr import load_kicad_pcb, save_copper_pours_kicad_pcb
from ohmies.models import BoardModel, DesignRules, Footprint, KeepoutZone, Pad
from ohmies.net_classifier import classify_nets
from ohmies.placer import auto_place_board
from ohmies.router import OhmiesRouter
from ohmies.stackup import stackup_for_layers


def test_router_respects_keepout_zone():
    # Dead-center keepout block directly between left and right pads
    ko = KeepoutZone(
        name="ANT_KEEPOUT",
        layers=["*.Cu"],
        points_mm=[(16.0, 8.0), (24.0, 8.0), (24.0, 22.0), (16.0, 22.0)],
        no_tracks=True,
        no_vias=True,
        no_copper_pour=True,
        no_footprints=True,
    )
    b = BoardModel(
        name="KO_Test",
        width_mm=40.0,
        height_mm=30.0,
        outline_mm=[(0, 0), (40, 0), (40, 30), (0, 30)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("U1", "1", "SIG_A", 8.0, 15.0, 1.2, 1.2),
            Pad("U2", "1", "SIG_A", 32.0, 15.0, 1.2, 1.2),
        ],
        keepouts=[ko],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(b, st, rules)
    tracks, vias, stats = OhmiesRouter(b, st, rules).route()

    assert stats.routed_connections == 1
    # Verify NO segment midpoint or endpoint enters the keepout polygon!
    for tr in tracks:
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            px = tr.x1_mm + (tr.x2_mm - tr.x1_mm) * t
            py = tr.y1_mm + (tr.y2_mm - tr.y1_mm) * t
            assert not point_in_polygon(px, py, ko.points_mm), f"Track entered keepout at ({px:.2f}, {py:.2f})"
    for v in vias:
        assert not point_in_polygon(v.x_mm, v.y_mm, ko.points_mm)


def test_placer_respects_keepout_zone():
    ko = KeepoutZone(
        name="NO_PARTS",
        layers=["*.Cu"],
        points_mm=[(15.0, 10.0), (25.0, 10.0), (25.0, 20.0), (15.0, 20.0)],
        no_footprints=True,
    )
    b = BoardModel(
        name="KO_Place",
        width_mm=45.0,
        height_mm=30.0,
        outline_mm=[(0, 0), (45, 0), (45, 30), (0, 30)],
        pads=[
            Pad("U1", "1", "3V3", 20.0, 15.0, 1.2, 1.2),
            Pad("U1", "2", "GND", 22.0, 15.0, 1.2, 1.2),
        ],
        keepouts=[ko],
    )
    auto_place_board(b)
    u1 = b.footprints[0]
    cx, cy = u1.bbox_center()
    assert not point_in_polygon(cx, cy, ko.points_mm), f"U1 placed inside keepout at ({cx:.2f}, {cy:.2f})"


def test_copper_pour_generation_1l_to_4l(tmp_path: Path):
    for nlayers, expected_zones in ((1, 1), (2, 2), (3, 2), (4, 4)):
        st = stackup_for_layers(nlayers)
        b = BoardModel(
            name=f"Pour_{nlayers}L",
            width_mm=40.0,
            height_mm=30.0,
            outline_mm=[(0, 0), (40, 0), (40, 30), (0, 30)],
            nets={"": 0, "GND": 1, "+3V3": 2},
            pads=[Pad("U1", "1", "GND", 5, 5, 1, 1), Pad("U1", "2", "+3V3", 10, 5, 1, 1)],
        )
        res = generate_copper_pours(b, st)
        assert res.zones_created == expected_zones
        assert all(p.clearance_mm >= 0.25 for p in res.pours)
