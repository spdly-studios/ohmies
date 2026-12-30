# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for executable IPC/EMC/DFM standards engine and adaptive board advisor."""

from ohmies.adaptive_advisor import apply_adaptive_profile, profile_board
from ohmies.models import BoardModel, DesignRules, Pad, Track
from ohmies.net_classifier import classify_nets
from ohmies.stackup import stackup_for_layers
from ohmies.standards_engine import (
    analyze_corner_angles,
    audit_board_standards,
    estimate_loop_inductance_nh,
    format_standards_audit_text,
    ipc2152_bundle_derating_factor,
    ipc2221b_min_clearance_mm,
    ipc7351b_courtyard_margin_mm,
)


def test_ipc2221b_voltage_clearances():
    assert ipc2221b_min_clearance_mm(5.0) == 0.10
    assert ipc2221b_min_clearance_mm(48.0, coated=False) == 0.60
    assert ipc2221b_min_clearance_mm(120.0, coated=True) == 0.40
    assert ipc2221b_min_clearance_mm(250.0, coated=False) == 1.25
    assert ipc2221b_min_clearance_mm(400.0, coated=False) > 1.25


def test_ipc7351b_and_ipc2152():
    assert ipc7351b_courtyard_margin_mm("least") < ipc7351b_courtyard_margin_mm("nominal") < ipc7351b_courtyard_margin_mm("most")
    assert ipc2152_bundle_derating_factor(6, 4) < ipc2152_bundle_derating_factor(1, 2)
    assert estimate_loop_inductance_nh(5.0) > estimate_loop_inductance_nh(2.0)


def test_corner_angle_audit_detects_acute_and_90():
    tracks = [
        # Sharp 90° bend
        Track("SIG1", "F.Cu", 0, 0, 5, 0, 0.3),
        Track("SIG1", "F.Cu", 5, 0, 5, 5, 0.3),
        # Acute acid trap (~45° internal angle)
        Track("SIG2", "F.Cu", 10, 0, 15, 0, 0.3),
        Track("SIG2", "F.Cu", 15, 0, 12, 3, 0.3),
        # Clean 45° chamfered obtuse bend (135° internal angle)
        Track("SIG3", "F.Cu", 20, 0, 25, 0, 0.3),
        Track("SIG3", "F.Cu", 25, 0, 28, 3, 0.3),
    ]
    acute, sharp_90, total = analyze_corner_angles(tracks)
    assert acute == 1
    assert sharp_90 == 1
    assert total == 3


def test_adaptive_advisor_detects_mixed_signal_and_high_speed():
    b = BoardModel(
        name="Mixed_HS",
        width_mm=40.0,
        height_mm=30.0,
        pads=[
            Pad("U1", "1", "24V_IN", 5, 5, 1.0, 1.0),
            Pad("U2", "1", "24V_IN", 15, 5, 1.0, 1.0),
            Pad("U1", "2", "ADC_SENSE", 5, 10, 0.8, 0.8),
            Pad("U2", "2", "ADC_SENSE", 15, 10, 0.8, 0.8),
            Pad("U1", "3", "CLK_50R", 5, 15, 0.8, 0.8),
            Pad("U2", "3", "CLK_50R", 15, 15, 0.8, 0.8),
            Pad("U1", "4", "SW_LX", 5, 20, 0.8, 0.8),
            Pad("L1", "1", "SW_LX", 10, 20, 0.8, 0.8),
        ],
    )
    st = stackup_for_layers(2)
    rules = DesignRules()
    classify_nets(b, st, rules)
    prof = apply_adaptive_profile(b, st, rules)

    assert prof.is_mixed_signal
    assert prof.has_high_speed
    assert prof.has_switching
    assert prof.recommended_si_weight >= 2.0
    assert prof.recommended_via_cost >= 30.0

    audit = audit_board_standards(b, st, rules)
    assert 0 <= audit.overall_score <= 100
    assert f"STANDARDS & DRC AUDIT  {audit.overall_score}/100" in format_standards_audit_text(audit)
