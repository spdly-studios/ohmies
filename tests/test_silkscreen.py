# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for intelligent silkscreen placement and end-to-end PCB design flow."""

from ohmies.models import BoardModel, DesignRules, Footprint, Pad
from ohmies.net_classifier import classify_nets
from ohmies.placer import auto_place_board
from ohmies.router import OhmiesRouter
from ohmies.silkscreen import _rects_overlap, _text_bbox, place_silkscreen
from ohmies.stackup import stackup_for_layers


def test_silkscreen_avoids_pads_vias_edges_and_other_labels():
    pads = [
        Pad("U1", "1", "3V3", 15.0, 15.0, 1.4, 1.4, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U1", "2", "GND", 15.0, 18.0, 1.4, 1.4, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U1", "3", "SIG", 25.0, 15.0, 1.4, 1.4, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U1", "4", "SIG2", 25.0, 18.0, 1.4, 1.4, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("R1", "1", "3V3", 32.0, 15.0, 1.2, 1.2, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("R1", "2", "SIG", 35.0, 15.0, 1.2, 1.2, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("C1", "1", "3V3", 10.0, 15.0, 1.2, 1.2, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("C1", "2", "GND", 10.0, 18.0, 1.2, 1.2, "rect", "smd", 0.0, ["F.Cu"]),
    ]
    b = BoardModel(
        name="Silk_Test",
        width_mm=50.0,
        height_mm=35.0,
        outline_mm=[(0, 0), (50, 0), (50, 35), (0, 35)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    auto_place_board(b)
    st = stackup_for_layers(2)
    rules = DesignRules()
    classify_nets(b, st, rules)
    OhmiesRouter(b, st, rules).route()
    sstats = place_silkscreen(b)

    assert sstats.labels_placed == 3
    assert sstats.collisions_remaining == 0

    # Verify upright angles (0 or 90) and strictly inside board outline
    boxes = []
    for sp in sstats.placements:
        assert sp.angle_deg in (0.0, 90.0)
        tb = _text_bbox(sp.ref, sp.x_mm, sp.y_mm, sp.angle_deg, sp.font_size_mm, pad_mm=0.05)
        assert tb[0] >= 0.0 and tb[2] <= 50.0 and tb[1] >= 0.0 and tb[3] <= 35.0
        for prev in boxes:
            assert not _rects_overlap(tb, prev), f"Silkscreen overlap for {sp.ref}"
        boxes.append(tb)


def test_apply_silkscreen_via_ipc_uses_float_angle():
    """Regression test: kipy TextAttributes.angle expects float degrees, NOT Angle."""
    from types import SimpleNamespace
    from kipy.board_types import TextAttributes
    from kipy.geometry import Vector2
    from ohmies.kicad_ipc import apply_silkscreen_via_ipc
    from ohmies.silkscreen import SilkscreenPlacement

    attrs = TextAttributes()
    txt = SimpleNamespace(position=Vector2.from_xy(0, 0), attributes=attrs)
    ref_field = SimpleNamespace(text=SimpleNamespace(value="U1"))
    # Mimic kipy: reference_field.text has .value (read) and .position/.attributes (write)
    ref_field.text = txt
    txt.value = "U1"
    kfp = SimpleNamespace(reference_field=ref_field)

    committed = {}

    class FakeBoard:
        def get_footprints(self):
            return [kfp]

        def begin_commit(self):
            return "c1"

        def update_items(self, items):
            committed["items"] = items

        def push_commit(self, commit, msg):
            committed["pushed"] = msg

        def drop_commit(self, commit):
            committed["dropped"] = True

    sp = SilkscreenPlacement(ref="U1", x_mm=12.5, y_mm=8.0, angle_deg=90.0, font_size_mm=1.0, thickness_mm=0.15)
    n = apply_silkscreen_via_ipc(FakeBoard(), [sp])
    assert n == 1
    assert abs(attrs.angle - 90.0) < 1e-4
    assert "dropped" not in committed


def test_silkscreen_never_placed_under_own_or_neighbor_component_body():
    """Extreme case: J1 tightly surrounded on 3 sides by R1, R2, and U1 must still
    place its label strictly outside ALL component bodies (never under R1!)."""
    from ohmies.silkscreen import _build_body_keepout_box

    pads = [
        # J1 (connector) in middle-right
        Pad("J1", "1", "VIN", 20.0, 20.0, 1.6, 1.6, "rect", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "GND", 20.0, 22.54, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        # R1 directly above J1 (blocking North!)
        Pad("R1", "1", "VIN", 19.0, 16.0, 1.2, 1.2),
        Pad("R1", "2", "3V3", 21.5, 16.0, 1.2, 1.2),
        # R2 directly below J1 (blocking South!)
        Pad("R2", "1", "3V3", 19.0, 26.5, 1.2, 1.2),
        Pad("R2", "2", "GND", 21.5, 26.5, 1.2, 1.2),
        # U1 directly to the left of J1 (blocking West!)
        Pad("U1", "1", "3V3", 12.0, 18.0, 1.2, 1.2),
        Pad("U1", "2", "GND", 12.0, 24.0, 1.2, 1.2),
        Pad("U1", "3", "SIG", 16.0, 18.0, 1.2, 1.2),
        Pad("U1", "4", "SIG2", 16.0, 24.0, 1.2, 1.2),
    ]
    fps = [
        Footprint("J1", "HDR", 20.0, 20.0, pad_indices=[0, 1], role="connector",
                  crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-1.5, crtyd_max_x_mm=1.5, crtyd_max_y_mm=4.0, has_real_courtyard=True),
        Footprint("R1", "10k", 20.25, 16.0, pad_indices=[2, 3], role="resistor",
                  crtyd_min_x_mm=-2.2, crtyd_min_y_mm=-1.2, crtyd_max_x_mm=2.2, crtyd_max_y_mm=1.2, has_real_courtyard=True),
        Footprint("R2", "10k", 20.25, 26.5, pad_indices=[4, 5], role="resistor",
                  crtyd_min_x_mm=-2.2, crtyd_min_y_mm=-1.2, crtyd_max_x_mm=2.2, crtyd_max_y_mm=1.2, has_real_courtyard=True),
        Footprint("U1", "MCU", 14.0, 21.0, pad_indices=[6, 7, 8, 9], role="anchor_ic",
                  crtyd_min_x_mm=-3.2, crtyd_min_y_mm=-4.5, crtyd_max_x_mm=3.2, crtyd_max_y_mm=4.5, has_real_courtyard=True),
    ]
    b = BoardModel(
        name="Silk_UnderBody_Test",
        width_mm=45.0,
        height_mm=40.0,
        outline_mm=[(0, 0), (45, 0), (45, 40), (0, 40)],
        pads=pads,
        footprints=fps,
    )
    sstats = place_silkscreen(b, edge_margin_mm=2.0)
    assert sstats.under_body_remaining == 0
    assert sstats.collisions_remaining == 0

    body_boxes = {fp.ref: _build_body_keepout_box(fp, b.pads) for fp in fps}
    for sp in sstats.placements:
        assert not sp.under_body
        tb = _text_bbox(sp.ref, sp.x_mm, sp.y_mm, sp.angle_deg, sp.font_size_mm, pad_mm=0.05, thickness_mm=sp.thickness_mm)
        # Strictly inside 2.0 mm edge margin
        assert b.is_bbox_inside_outline(tb[0], tb[1], tb[2], tb[3], margin_mm=2.0)
        # Strictly outside EVERY component body (own AND every neighbor!)
        for ref, bb in body_boxes.items():
            assert not _rects_overlap(tb, bb), f"Silkscreen {sp.ref} landed under component {ref}!"
