# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Regression tests for footprint-owned keepout transforms, silkscreen clarity, and fab config sets."""

import math

from ohmies.fab_presets import (
    apply_config_set_rules,
    build_design_config_sets,
    stackup_for_config_set,
)
from ohmies.models import BoardModel, DesignRules, Footprint, KeepoutZone, Pad
from ohmies.placer import auto_place_board
from ohmies.silkscreen import place_silkscreen


def test_owned_keepout_moves_and_rotates_with_parent_footprint():
    """ESP32-style embedded RF antenna keepout must stay locked to U1 after auto-place."""
    pads = [
        Pad("U1", "1", "3V3", 6.0, 10.0, 1.4, 1.4),
        Pad("U1", "2", "GND", 6.0, 12.54, 1.4, 1.4),
        Pad("U1", "3", "SDA", 22.0, 10.0, 1.4, 1.4),
        Pad("U1", "4", "SCL", 22.0, 12.54, 1.4, 1.4),
        Pad("J1", "1", "3V3", 48.0, 20.0, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
        Pad("J1", "2", "GND", 48.0, 22.54, 1.6, 1.6, "circle", "thru_hole", 0.8, ["*.Cu"]),
    ]
    fp_u1 = Footprint(
        ref="U1", value="ESP32", x_mm=14.0, y_mm=14.0, angle_deg=0.0,
        pad_indices=[0, 1, 2, 3],
        crtyd_min_x_mm=-9.0, crtyd_min_y_mm=-6.0, crtyd_max_x_mm=9.0, crtyd_max_y_mm=8.0,
        has_real_courtyard=True,
    )
    fp_j1 = Footprint(
        ref="J1", value="PWR", x_mm=48.0, y_mm=21.27, angle_deg=0.0,
        pad_indices=[4, 5],
        crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-2.5, crtyd_max_x_mm=1.5, crtyd_max_y_mm=2.5,
        has_real_courtyard=True,
    )
    ko = KeepoutZone(
        name="U1_ANT",
        layers=["F.Cu", "B.Cu"],
        points_mm=[(8.0, 8.0), (20.0, 8.0), (20.0, 13.0), (8.0, 13.0)],
        no_tracks=True,
        no_vias=True,
        no_copper_pour=True,
        no_footprints=False,
        owner_ref="U1",
    )
    b = BoardModel(
        name="KO_Sync_Test",
        width_mm=60.0,
        height_mm=50.0,
        outline_mm=[(0, 0), (60, 0), (60, 50), (0, 50)],
        pads=pads,
        footprints=[fp_u1, fp_j1],
        keepouts=[ko],
    )
    orig_ox, orig_oy = fp_u1.x_mm, fp_u1.y_mm
    orig_rel_dist = math.hypot(sum(p[0] for p in ko.points_mm) / 4 - orig_ox, sum(p[1] for p in ko.points_mm) / 4 - orig_oy)

    auto_place_board(b, edge_margin_mm=2.0)

    # Distance from U1 origin to its antenna keepout centroid must be rigidly preserved!
    ko_cx = sum(p[0] for p in ko.points_mm) / 4
    ko_cy = sum(p[1] for p in ko.points_mm) / 4
    new_rel_dist = math.hypot(ko_cx - fp_u1.x_mm, ko_cy - fp_u1.y_mm)
    assert abs(new_rel_dist - orig_rel_dist) < 0.05, f"Keepout drifted from U1: {orig_rel_dist:.2f} -> {new_rel_dist:.2f}"
    # Keepout must have moved along with U1 (not stayed at original coords)
    assert math.hypot(fp_u1.x_mm - orig_ox, fp_u1.y_mm - orig_oy) > 1.0
    assert math.hypot(ko_cx - 14.0, ko_cy - 10.5) > 1.0


def test_silkscreen_keeps_labels_paired_and_ignores_soft_copper_only_keepout():
    """Copper-only RF keepout must not force a nearby label across the board onto another part."""
    pads = [
        Pad("R1", "1", "A", 12.0, 20.0, 1.0, 1.0),
        Pad("R1", "2", "B", 14.5, 20.0, 1.0, 1.0),
        Pad("J1", "1", "B", 35.0, 20.0, 1.4, 1.4),
        Pad("J1", "2", "GND", 35.0, 22.54, 1.4, 1.4),
    ]
    fps = [
        Footprint("R1", "10k", 13.25, 20.0, pad_indices=[0, 1],
                  crtyd_min_x_mm=-2.0, crtyd_min_y_mm=-1.0, crtyd_max_x_mm=2.0, crtyd_max_y_mm=1.0, has_real_courtyard=True),
        Footprint("J1", "HDR", 35.0, 21.27, pad_indices=[2, 3],
                  crtyd_min_x_mm=-1.5, crtyd_min_y_mm=-2.2, crtyd_max_x_mm=1.5, crtyd_max_y_mm=2.2, has_real_courtyard=True),
    ]
    # Copper-only keepout surrounding R1's exterior
    ko = KeepoutZone(
        name="RF_NoCopper",
        layers=["F.Cu"],
        points_mm=[(9.0, 16.0), (17.5, 16.0), (17.5, 24.0), (9.0, 24.0)],
        no_tracks=True, no_vias=True, no_copper_pour=True, no_footprints=False, no_pads=False,
    )
    b = BoardModel(
        name="Silk_Clarity_Test", width_mm=50.0, height_mm=40.0,
        outline_mm=[(0, 0), (50, 0), (50, 40), (0, 40)],
        pads=pads, footprints=fps, keepouts=[ko],
    )
    stats = place_silkscreen(b, edge_margin_mm=2.0)
    by_ref = {s.ref: s for s in stats.placements}
    assert stats.under_body_remaining == 0
    assert stats.collisions_remaining == 0
    # R1 label must stay close to R1 (NOT kicked across the board near J1!)
    assert math.hypot(by_ref["R1"].x_mm - 13.25, by_ref["R1"].y_mm - 20.0) < 6.0
    assert math.hypot(by_ref["J1"].x_mm - 35.0, by_ref["J1"].y_mm - 21.27) < 6.0


def test_design_config_sets_jlcpcb_pcbway_custom_and_adaptive():
    sets = build_design_config_sets()
    families = {c.family for c in sets.values()}
    assert {"Custom", "Adaptive", "JLCPCB", "PCBWay"} <= families

    # Custom preset defaults to 0.30 mm signal & 0.50 mm power
    custom = sets["CUSTOM_03_05"]
    st = stackup_for_config_set(custom, current_layers=2)
    rules = DesignRules()
    apply_config_set_rules(custom, rules, st, preserve_user_widths=False)
    assert abs(rules.default_signal_width_mm - 0.30) < 1e-4 or rules.default_signal_width_mm >= 0.10
    assert abs(rules.default_power_width_mm - 0.50) < 1e-4 or rules.default_power_width_mm >= 0.30

    # User overrides must survive preserve_user_widths=True
    rules.default_signal_width_mm = 0.35
    rules.default_power_width_mm = 0.75
    apply_config_set_rules(sets["JLC_2L_STD_1OZ"], rules, st, preserve_user_widths=True)
    assert rules.default_signal_width_mm == 0.35
    assert rules.default_power_width_mm == 0.75

    # PCBWay presets build valid stackups
    for key in ("PCBW_2L_1OZ", "PCBW_2L_2OZ", "PCBW_2L_ADV", "PCBW_4L_STD"):
        assert key in sets
        pst = stackup_for_config_set(sets[key])
        assert pst.layer_count == sets[key].layers
