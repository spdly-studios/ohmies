"""Tests for intelligent silkscreen placement and end-to-end PCB design flow."""

from viapath.models import BoardModel, DesignRules, Footprint, Pad
from viapath.net_classifier import classify_nets
from viapath.placer import auto_place_board
from viapath.router import ViaPathRouter
from viapath.silkscreen import _rects_overlap, _text_bbox, place_silkscreen
from viapath.stackup import stackup_for_layers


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
    ViaPathRouter(b, st, rules).route()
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
