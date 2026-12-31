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


def test_kicad10_name_only_nets_and_metadata_parsing(tmp_path):
    """KiCad 10 stores (net "name") without a top-level net table and embeds lib_id/descr/tags."""
    from ohmies.kicad_sexpr import load_kicad_pcb, save_placed_kicad_pcb

    pcb_text = """(kicad_pcb
\t(version 20260206)
\t(generator "pcbnew")
\t(generator_version "10.0")
\t(layers (0 "F.Cu" signal) (2 "B.Cu" signal))
\t(gr_rect (start 0 0) (end 80 70) (layer "Edge.Cuts"))
\t(footprint "arduino_uno:USB_B_OST_USB-B1HSxx_Horizontal"
\t\t(layer "F.Cu")
\t\t(at 40 30 0)
\t\t(descr "USB B receptacle, Horizontal, through-hole")
\t\t(tags "USB-B receptacle horizontal")
\t\t(property "Reference" "X2")
\t\t(property "Value" "USB-B_TH")
\t\t(fp_rect (start -1.99 -7.02) (end 15.51 9.52) (layer "F.CrtYd"))
\t\t(pad "1" thru_hole roundrect (at 0 0) (size 1.7 1.7) (drill 0.92) (layers "*.Cu") (net "/USBVCC"))
\t\t(pad "2" thru_hole circle (at 0 2.5) (size 1.7 1.7) (drill 0.92) (layers "*.Cu") (net "/D-"))
\t\t(pad "3" thru_hole circle (at 2 2.5) (size 1.7 1.7) (drill 0.92) (layers "*.Cu") (net "/D+"))
\t\t(pad "SH" thru_hole circle (at 4.71 -4.77) (size 3.5 3.5) (drill 2.33) (layers "*.Cu") (net "/USHIELD"))
\t)
\t(footprint "Connector_BarrelJack:BarrelJack_Horizontal"
\t\t(layer "F.Cu")
\t\t(at 50 50 0)
\t\t(descr "DC Barrel Jack")
\t\t(tags "Power Jack")
\t\t(property "Reference" "X1")
\t\t(property "Value" "DC_2.1mm")
\t\t(fp_rect (start -14 -4.75) (end 2 6.75) (layer "F.CrtYd"))
\t\t(pad "1" thru_hole rect (at 0 0) (size 3.5 3.5) (drill 1.5) (layers "*.Cu") (net "/PWRIN"))
\t\t(pad "2" thru_hole roundrect (at -6 0) (size 3 3.5) (drill 1.5) (layers "*.Cu") (net "GND"))
\t\t(pad "3" thru_hole roundrect (at -3 4.7) (size 3.5 3.5) (drill 1.5) (layers "*.Cu") (net "GND"))
\t)
\t(footprint "arduino_uno:Fuse_1812_4532Metric"
\t\t(layer "F.Cu")
\t\t(at 20 20 0)
\t\t(descr "Fuse SMD 1812")
\t\t(property "Reference" "F1")
\t\t(property "Value" "500mA")
\t\t(pad "1" smd roundrect (at -2.1 0) (size 1.1 3.4) (layers "F.Cu") (net "unconnected-(F1-Pad1)"))
\t)
\t(footprint "Capacitor_SMD:CP_Elec_6.3x5.4"
\t\t(layer "F.Cu")
\t\t(at 10 10 0)
\t\t(descr "SMD aluminum electrolytic capacitor")
\t\t(property "Reference" "PC1")
\t\t(property "Value" "47u")
\t\t(fp_circle (center 0 0) (end 3.5 0) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -2.5 0) (size 2.0 1.6) (layers "F.Cu") (net "/VIN"))
\t\t(pad "2" smd rect (at 2.5 0) (size 2.0 1.6) (layers "F.Cu") (net "GND"))
\t)
\t(segment (start 1 1) (end 2 2) (width 0.25) (layer "F.Cu") (net "/D+"))
\t(via (at 3 3) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "GND"))
)
"""
    pcb_file = tmp_path / "k10.kicad_pcb"
    pcb_file.write_text(pcb_text, encoding="utf-8")
    b = load_kicad_pcb(pcb_file)

    assert b.nets[""] == 0
    assert "/USBVCC" in b.nets and b.nets["/USBVCC"] >= 1
    assert "/PWRIN" in b.nets and "/D+" in b.nets and "GND" in b.nets
    assert not any(n.startswith("unconnected-") for n in b.nets)
    assert len(b.tracks) == 1 and b.tracks[0].net_name == "/D+"
    assert len(b.vias) == 1 and b.vias[0].net_name == "GND"

    by_ref = {fp.ref: fp for fp in b.footprints}
    assert by_ref["X2"].lib_id == "arduino_uno:USB_B_OST_USB-B1HSxx_Horizontal"
    assert "Horizontal" in by_ref["X2"].descr
    assert by_ref["PC1"].has_real_courtyard and by_ref["PC1"].width_mm >= 6.9
    f1_pad = next(p for p in b.pads if p.ref == "F1")
    assert f1_pad.net_name == ""

    # save_placed_kicad_pcb must skip locked footprints
    by_ref["X1"].x_mm = 11.11
    by_ref["X1"].locked = True
    by_ref["X2"].x_mm = 22.22
    by_ref["X2"].locked = False
    out_file = tmp_path / "k10_out.kicad_pcb"
    save_placed_kicad_pcb(pcb_file, out_file, b.footprints)
    reloaded = load_kicad_pcb(out_file)
    r_by_ref = {fp.ref: fp for fp in reloaded.footprints}
    assert abs(r_by_ref["X1"].x_mm - 50.0) < 0.01  # locked: untouched
    assert abs(r_by_ref["X2"].x_mm - 22.22) < 0.01  # unlocked: moved


def test_arduino_style_horizontal_ports_outward_and_unblocked():
    """USB-B (X2) and DC barrel jack (X1) must face outward on the board edge with zero headers blocking them."""
    from ohmies.placer import _check_blocked_connectors

    pads = [
        # X2 USB-B (pads on -X rear, courtyard extends +15.51 -> mating opening +X at angle 0)
        Pad("X2", "1", "/USBVCC", 40.0, 30.0, 1.7, 1.7, "roundrect", "thru_hole", 0.92, ["*.Cu"]),
        Pad("X2", "2", "/D-", 40.0, 32.5, 1.7, 1.7, "circle", "thru_hole", 0.92, ["*.Cu"]),
        Pad("X2", "3", "/D+", 42.0, 32.5, 1.7, 1.7, "circle", "thru_hole", 0.92, ["*.Cu"]),
        Pad("X2", "SH", "/USHIELD", 44.71, 25.23, 3.5, 3.5, "circle", "thru_hole", 2.33, ["*.Cu"]),
        # X1 DC barrel jack (pin 1 at 0, courtyard extends -14 -> mating opening -X at angle 0)
        Pad("X1", "1", "/PWRIN", 55.0, 50.0, 3.5, 3.5, "rect", "thru_hole", 1.5, ["*.Cu"]),
        Pad("X1", "2", "GND", 49.0, 50.0, 3.0, 3.5, "roundrect", "thru_hole", 1.5, ["*.Cu"]),
        Pad("X1", "3", "GND", 52.0, 54.7, 3.5, 3.5, "roundrect", "thru_hole", 1.5, ["*.Cu"]),
        # ZU4 DIP-28 main MCU (36x11mm)
        Pad("ZU4", "1", "/RESET", 20.0, 10.0, 1.6, 1.6, "rect", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "7", "+5V", 27.6, 25.24, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "8", "GND", 27.6, 27.78, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "9", "/XTAL1", 27.6, 30.32, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "10", "/XTAL2", 27.6, 32.86, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "20", "/AVCC", 20.0, 30.32, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "21", "/AREF", 20.0, 27.78, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "22", "GND", 20.0, 25.24, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("ZU4", "28", "/AD5", 20.0, 12.54, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        # U3 USB bridge QFN (more raw pads w/ thermal vias than ZU4, fewer real nets!)
        Pad("U3", "1", "/D+", 60.0, 20.0, 0.4, 0.8),
        Pad("U3", "2", "/D-", 60.0, 21.0, 0.4, 0.8),
        Pad("U3", "3", "+5V", 60.0, 22.0, 0.4, 0.8),
        *[Pad("U3", "33", "GND", 61.0 + (k % 3) * 0.5, 21.0 + (k // 3) * 0.5, 0.3, 0.3) for k in range(12)],
        # POWER1 vertical socket header (originally right in front of X2!)
        *[Pad("POWER1", str(k + 1), "+5V" if k == 0 else "GND", 62.0, 15.0 + k * 2.54, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]) for k in range(8)],
        # IOH1 vertical socket header
        *[Pad("IOH1", str(k + 1), "/AD5" if k == 0 else "GND", 68.0, 15.0 + k * 2.54, 1.7, 1.7, "circle", "thru_hole", 1.0, ["*.Cu"]) for k in range(8)],
        # PC1 electrolytic bulk cap (must NOT be classified as connector!)
        Pad("PC1", "1", "/VIN", 5.0, 5.0, 2.0, 1.6),
        Pad("PC1", "2", "GND", 9.0, 5.0, 2.0, 1.6),
        # L3 LED (must NOT be classified as inductor!)
        Pad("L3", "1", "/D+", 35.0, 55.0, 1.2, 1.2),
        Pad("L3", "2", "GND", 37.0, 55.0, 1.2, 1.2),
        # RESET1 tactile switch (must NOT be classified as resistor!)
        Pad("RESET1", "1", "/RESET", 12.0, 45.0, 1.5, 1.3),
        Pad("RESET1", "2", "GND", 18.0, 45.0, 1.5, 1.3),
        # Y2 resonator & C10 AVCC decoupling cap
        Pad("Y2", "1", "/XTAL1", 70.0, 55.0, 0.8, 0.8),
        Pad("Y2", "2", "GND", 71.2, 55.0, 0.8, 0.8),
        Pad("Y2", "3", "/XTAL2", 72.4, 55.0, 0.8, 0.8),
        Pad("C10", "1", "/AVCC", 10.0, 60.0, 1.0, 1.0),
        Pad("C10", "2", "GND", 12.0, 60.0, 1.0, 1.0),
    ]
    fps = [
        Footprint("X2", "USB-B_TH", 40.0, 30.0, pad_indices=[0, 1, 2, 3],
                  crtyd_min_x_mm=-1.99, crtyd_min_y_mm=-7.02, crtyd_max_x_mm=15.51, crtyd_max_y_mm=9.52,
                  has_real_courtyard=True, lib_id="arduino_uno:USB_B_OST_USB-B1HSxx_Horizontal",
                  descr="USB B receptacle, Horizontal, through-hole"),
        Footprint("X1", "DC_2.1mm", 55.0, 50.0, pad_indices=[4, 5, 6],
                  crtyd_min_x_mm=-14.0, crtyd_min_y_mm=-4.75, crtyd_max_x_mm=2.0, crtyd_max_y_mm=6.75,
                  has_real_courtyard=True, lib_id="Connector_BarrelJack:BarrelJack_Horizontal",
                  descr="DC Barrel Jack"),
        Footprint("ZU4", "ATMEGA328P-PU", 20.0, 10.0, pad_indices=list(range(7, 16)),
                  crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-1.5, crtyd_max_x_mm=9.16, crtyd_max_y_mm=34.7,
                  has_real_courtyard=True, lib_id="Package_DIP:DIP-28_W7.62mm_Socket"),
        Footprint("U3", "ATmega16U2-MU", 61.0, 21.0, pad_indices=list(range(16, 31)),
                  crtyd_min_x_mm=-3.13, crtyd_min_y_mm=-3.13, crtyd_max_x_mm=3.13, crtyd_max_y_mm=3.13,
                  has_real_courtyard=True, lib_id="Package_DFN_QFN:QFN-32-1EP_5x5mm_P0.5mm"),
        Footprint("POWER1", "8x1F-H8.5", 62.0, 15.0, pad_indices=list(range(31, 39)),
                  crtyd_min_x_mm=-1.77, crtyd_min_y_mm=-1.77, crtyd_max_x_mm=1.77, crtyd_max_y_mm=19.55,
                  has_real_courtyard=True, lib_id="Connector_PinSocket_2.54mm:PinSocket_1x08_P2.54mm_Vertical"),
        Footprint("IOH1", "8x1F-H8.5", 68.0, 15.0, pad_indices=list(range(39, 47)),
                  crtyd_min_x_mm=-1.77, crtyd_min_y_mm=-1.77, crtyd_max_x_mm=1.77, crtyd_max_y_mm=19.55,
                  has_real_courtyard=True, lib_id="Connector_PinSocket_2.54mm:PinSocket_1x08_P2.54mm_Vertical"),
        Footprint("PC1", "47u", 7.0, 5.0, pad_indices=[47, 48],
                  crtyd_min_x_mm=-4.8, crtyd_min_y_mm=-3.55, crtyd_max_x_mm=4.8, crtyd_max_y_mm=3.55,
                  has_real_courtyard=True, lib_id="Capacitor_SMD:CP_Elec_6.3x5.4"),
        Footprint("L3", "YELLOW", 36.0, 55.0, pad_indices=[49, 50],
                  crtyd_min_x_mm=-1.68, crtyd_min_y_mm=-0.95, crtyd_max_x_mm=1.68, crtyd_max_y_mm=0.95,
                  has_real_courtyard=True, lib_id="LED_SMD:LED_0805_2012Metric"),
        Footprint("RESET1", "TS42031-160R", 15.0, 45.0, pad_indices=[51, 52],
                  crtyd_min_x_mm=-5.0, crtyd_min_y_mm=-3.4, crtyd_max_x_mm=5.0, crtyd_max_y_mm=3.4,
                  has_real_courtyard=True, lib_id="Button_Switch_SMD:SW_SPST_PTS645Sx43SMTR92"),
        Footprint("Y2", "CSTCE16M0V53-R0", 71.2, 55.0, pad_indices=[53, 54, 55],
                  crtyd_min_x_mm=-1.75, crtyd_min_y_mm=-1.2, crtyd_max_x_mm=1.75, crtyd_max_y_mm=1.2,
                  has_real_courtyard=True, lib_id="Crystal:Resonator_SMD_Murata_CSTxExxV-3Pin_3.0x1.1mm"),
        Footprint("C10", "100n", 11.0, 60.0, pad_indices=[56, 57],
                  crtyd_min_x_mm=-1.48, crtyd_min_y_mm=-0.73, crtyd_max_x_mm=1.48, crtyd_max_y_mm=0.73,
                  has_real_courtyard=True, lib_id="Capacitor_SMD:C_0603_1608Metric"),
    ]
    b = BoardModel(
        name="Arduino_Mini",
        width_mm=80.0,
        height_mm=70.0,
        outline_mm=[(0, 0), (80, 0), (80, 70), (0, 70)],
        pads=pads,
        footprints=fps,
    )
    stats = auto_place_board(b)
    by_ref = {fp.ref: fp for fp in b.footprints}

    # Metadata-driven classifications
    assert by_ref["X2"].role == "connector" and by_ref["X2"].connector_kind == "edge_horizontal"
    assert by_ref["X1"].role == "connector" and by_ref["X1"].connector_kind == "edge_horizontal"
    assert by_ref["PC1"].role == "bulk_cap"
    assert by_ref["L3"].role == "led"
    assert by_ref["RESET1"].role == "switch"
    assert by_ref["ZU4"].role == "anchor_ic"
    assert by_ref["U3"].role == "sensor_ic"
    assert by_ref["C10"].role == "decoupling_cap"

    # Mechanical & DRC guarantees
    assert stats.overlaps_remaining == 0
    assert stats.drill_conflicts_remaining == 0
    assert stats.outside_edge_remaining == 0
    assert stats.blocked_connectors == 0, f"Blocked ports: {stats.blocked_connector_refs}"
    assert _check_blocked_connectors(b.footprints, b) == (0, [])

    # Both ports sit flush on left edge facing strictly outward (-1, 0), NOT locked (so KiCad applies them!)
    for ref in ("X1", "X2"):
        p = by_ref[ref]
        assert not p.locked
        assert p.edge_pinned and p.edge_side == "left"
        assert (p.mating_dx, p.mating_dy) == (-1.0, 0.0)
        assert p.world_bbox()[0] <= 1.0

    # C10 AVCC cap stays tightly paired to ZU4.20 (middle of elongated DIP, NOT thrown past its end!)
    z_avcc = next(p for p in b.pads if p.ref == "ZU4" and p.pad_number == "20")
    c10_cx, c10_cy = by_ref["C10"].bbox_center()
    assert math.hypot(c10_cx - z_avcc.x_mm, c10_cy - z_avcc.y_mm) < 8.0

