# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for circuit-aware intelligent PCB auto-placement."""

import math

from ohmies.models import BoardModel, Footprint, Pad
from ohmies.placer import _overlaps, auto_place_board, compute_hpwl


def _make_scattered_mcu_board() -> BoardModel:
    """Create a deliberately scattered schematic-update board with MCU, decoupling cap,
    crystal + load cap, regulator + bulk cap, LED + resistor, power connector, and mounting holes.
    """
    pads = [
        # Mounting holes (corners — must stay locked)
        Pad("H1", "1", "", 4.0, 4.0, 2.7, 2.7, "circle", "np_thru_hole", 2.7, ["*.Cu"]),
        Pad("H2", "1", "", 66.0, 4.0, 2.7, 2.7, "circle", "np_thru_hole", 2.7, ["*.Cu"]),
        # Main MCU U1 (scattered far right)
        Pad("U1", "1", "3V3", 52.0, 38.0, 1.0, 1.0),
        Pad("U1", "2", "GND", 52.0, 40.5, 1.0, 1.0),
        Pad("U1", "3", "XTAL_IN", 58.0, 38.0, 1.0, 1.0),
        Pad("U1", "4", "XTAL_OUT", 58.0, 40.5, 1.0, 1.0),
        Pad("U1", "5", "LED_DRV", 55.0, 44.0, 1.0, 1.0),
        Pad("U1", "6", "UART_TX", 52.0, 44.0, 1.0, 1.0),
        # Decoupling cap C1 (scattered far away top-left!)
        Pad("C1", "1", "3V3", 12.0, 10.0, 1.0, 1.0),
        Pad("C1", "2", "GND", 14.5, 10.0, 1.0, 1.0),
        # Crystal Y1 (scattered far away bottom-left!)
        Pad("Y1", "1", "XTAL_IN", 12.0, 44.0, 1.2, 1.2),
        Pad("Y1", "2", "XTAL_OUT", 15.5, 44.0, 1.2, 1.2),
        # Crystal load cap C2 (scattered far top-right!)
        Pad("C2", "1", "XTAL_IN", 60.0, 10.0, 1.0, 1.0),
        Pad("C2", "2", "GND", 62.5, 10.0, 1.0, 1.0),
        # Power input connector J1 (scattered center)
        Pad("J1", "1", "VIN", 34.0, 26.0, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "GND", 34.0, 28.5, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        # Voltage regulator U2 (scattered bottom-right)
        Pad("U2", "1", "VIN", 55.0, 20.0, 1.4, 1.4),
        Pad("U2", "2", "GND", 55.0, 22.5, 1.4, 1.4),
        Pad("U2", "3", "3V3", 58.0, 20.0, 1.4, 1.4),
        # Resistor + LED
        Pad("R1", "1", "LED_DRV", 20.0, 20.0, 1.0, 1.0),
        Pad("R1", "2", "LED_A", 22.5, 20.0, 1.0, 1.0),
        Pad("D1", "1", "LED_A", 45.0, 10.0, 1.2, 1.2),
        Pad("D1", "2", "GND", 47.5, 10.0, 1.2, 1.2),
    ]
    b = BoardModel(
        name="Scattered_MCU",
        width_mm=70.0,
        height_mm=50.0,
        origin_x_mm=0.0,
        origin_y_mm=0.0,
        outline_mm=[(0, 0), (70, 0), (70, 50), (0, 50)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    # Give footprints realistic values
    stats_pre = auto_place_board(
        BoardModel(name="tmp", width_mm=70, height_mm=50, pads=[])
    )
    assert stats_pre.components_placed == 0
    return b


def test_auto_placer_understands_circuit_roles():
    b = _make_scattered_mcu_board()
    hpwl_before = compute_hpwl(b)

    stats = auto_place_board(b)
    by_ref = {fp.ref: fp for fp in b.footprints}

    assert stats.decoupling_caps_paired >= 1
    assert stats.crystals_anchored == 1
    assert stats.connectors_edged == 1
    # HPWL must shrink significantly compared to scattered initial positions!
    assert stats.hpwl_after_mm < hpwl_before * 0.65

    # Mounting holes must stay locked at original corners
    assert abs(by_ref["H1"].x_mm - 4.0) < 0.01 and abs(by_ref["H1"].y_mm - 4.0) < 0.01
    assert abs(by_ref["H2"].x_mm - 66.0) < 0.01 and abs(by_ref["H2"].y_mm - 4.0) < 0.01

    # Power input connector J1 placed on left edge
    assert by_ref["J1"].x_mm < 12.0

    # Anchor MCU U1 placed centrally
    assert 22.0 < by_ref["U1"].x_mm < 48.0
    assert 15.0 < by_ref["U1"].y_mm < 35.0

    # Decoupling cap C1 placed close to MCU U1 power pin
    u1_pwr = next(p for p in b.pads if p.ref == "U1" and p.net_name == "3V3")
    d_c1 = math.hypot(by_ref["C1"].x_mm - u1_pwr.x_mm, by_ref["C1"].y_mm - u1_pwr.y_mm)
    assert d_c1 < 10.0, f"Decoupling cap too far from U1 power pin: {d_c1:.1f} mm"

    # Crystal Y1 placed close to MCU U1 clock pins, and load cap C2 close to Y1
    u1_xtal = next(p for p in b.pads if p.ref == "U1" and p.net_name == "XTAL_IN")
    d_y1 = math.hypot(by_ref["Y1"].x_mm - u1_xtal.x_mm, by_ref["Y1"].y_mm - u1_xtal.y_mm)
    d_c2 = math.hypot(by_ref["C2"].x_mm - by_ref["Y1"].x_mm, by_ref["C2"].y_mm - by_ref["Y1"].y_mm)
    assert d_y1 < 10.0, f"Crystal Y1 too far from U1 clock pin: {d_y1:.1f} mm"
    assert d_c2 < 10.0, f"Load cap C2 too far from crystal Y1: {d_c2:.1f} mm"

    # Zero footprint overlaps across all placed parts
    fps = b.footprints
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            assert not _overlaps(fps[i], fps[j], margin_mm=0.2), f"Overlap between {fps[i].ref} and {fps[j].ref}"


def test_auto_placer_pin1_origin_courtyard_and_no_merged_drills():
    """Regression test: Pin-1-origin thru-hole headers & large modules must NEVER
    overlap courtyards or merge drill holes.
    """
    from ohmies.placer import _drill_or_pad_conflict

    # U1 is a large Pin-1-origin DIP/module extending +20mm right and +30mm down
    pads = [
        Pad("U1", "1", "3V3", 10.0, 10.0, 1.7, 1.7, "rect", "thru_hole", 1.0, ["*.Cu"]),
        Pad("U1", "2", "GND", 10.0, 12.54, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        Pad("U1", "3", "SDA", 28.0, 10.0, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        Pad("U1", "4", "SCL", 28.0, 38.0, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        # Two thru-hole headers with Pin-1 origin (extending +0..+10mm downward)
        Pad("J1", "1", "VIN", 10.0, 10.0, 1.7, 1.7, "rect", "thru_hole", 1.0, ["*.Cu"]),
        Pad("J1", "2", "GND", 10.0, 12.54, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        Pad("J1", "3", "3V3", 10.0, 15.08, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        Pad("J2", "1", "SDA", 12.0, 12.0, 1.7, 1.7, "rect", "thru_hole", 1.0, ["*.Cu"]),
        Pad("J2", "2", "SCL", 12.0, 14.54, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
        Pad("J2", "3", "GND", 12.0, 17.08, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]),
    ]
    fps = [
        Footprint("U1", "ESP32", 10.0, 10.0, pad_indices=[0, 1, 2, 3],
                  crtyd_min_x_mm=-2.0, crtyd_min_y_mm=-2.0, crtyd_max_x_mm=20.0, crtyd_max_y_mm=30.0,
                  has_real_courtyard=True),
        Footprint("J1", "HDR_PWR", 10.0, 10.0, pad_indices=[4, 5, 6],
                  crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-1.5, crtyd_max_x_mm=1.5, crtyd_max_y_mm=6.6,
                  has_real_courtyard=True),
        Footprint("J2", "HDR_I2C", 12.0, 12.0, pad_indices=[7, 8, 9],
                  crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-1.5, crtyd_max_x_mm=1.5, crtyd_max_y_mm=6.6,
                  has_real_courtyard=True),
    ]
    b = BoardModel(
        name="Asym_Test",
        width_mm=65.0,
        height_mm=55.0,
        outline_mm=[(0, 0), (65, 0), (65, 55), (0, 55)],
        pads=pads,
        footprints=fps,
    )
    stats = auto_place_board(b)
    assert stats.overlaps_remaining == 0, f"Courtyard overlaps remained: {stats.overlaps_remaining}"
    assert stats.drill_conflicts_remaining == 0, f"Drill conflicts remained: {stats.drill_conflicts_remaining}"
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            assert not _overlaps(fps[i], fps[j], margin_mm=0.2)
            assert not _drill_or_pad_conflict(fps[i], fps[j], b.pads)


def test_module_with_npth_holes_is_not_classified_as_mounting_hole():
    """A multi-pin module/IC with NPTH mounting holes (e.g. ESP32 DevKit) must be anchor_ic, not mounting_hole."""
    pads = [
        Pad("U1", "", "", 10.0, 10.0, 3.0, 3.0, "circle", "np_thru_hole", 3.0, ["*.Cu"]),
        Pad("U1", "", "", 35.0, 10.0, 3.0, 3.0, "circle", "np_thru_hole", 3.0, ["*.Cu"]),
        Pad("U1", "1", "3V3", 10.0, 14.0, 1.6, 1.6, "circle", "thru_hole", 0.9, ["*.Cu"]),
        Pad("U1", "2", "GND", 10.0, 16.54, 1.6, 1.6, "circle", "thru_hole", 0.9, ["*.Cu"]),
        Pad("U1", "3", "SDA", 35.0, 14.0, 1.6, 1.6, "circle", "thru_hole", 0.9, ["*.Cu"]),
        Pad("U1", "4", "SCL", 35.0, 16.54, 1.6, 1.6, "circle", "thru_hole", 0.9, ["*.Cu"]),
        Pad("H1", "", "", 3.0, 3.0, 2.7, 2.7, "circle", "np_thru_hole", 2.7, ["*.Cu"]),
    ]
    b = BoardModel(
        name="ESP_NPTH_Test",
        width_mm=55.0,
        height_mm=50.0,
        outline_mm=[(0, 0), (55, 0), (55, 50), (0, 50)],
        pads=pads,
    )
    auto_place_board(b, edge_margin_mm=2.0)
    by_ref = {fp.ref: fp for fp in b.footprints}
    assert by_ref["U1"].role == "anchor_ic"
    assert not by_ref["U1"].locked
    assert by_ref["H1"].role == "mounting_hole"
    assert by_ref["H1"].locked
