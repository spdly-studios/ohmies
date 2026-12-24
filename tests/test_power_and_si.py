# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for IPC-2221 power trace sizing and SI analyzer."""

from ohmies.models import BoardModel, DesignRules, NetRole, NetRule, Pad, Track, Via
from ohmies.net_classifier import classify_nets
from ohmies.power import analyze_power_trace, ipc2221_max_current_a, ipc2221_trace_width_mm
from ohmies.si_analyzer import analyze_signal_integrity, format_si_report_markdown, si_report_to_json
from ohmies.stackup import make_1layer_stackup, make_4layer_stackup


def test_ipc2221_power_scaling():
    w_1a = ipc2221_trace_width_mm(1.0, temp_rise_c=10.0)
    w_2a = ipc2221_trace_width_mm(2.0, temp_rise_c=10.0)
    assert w_2a > w_1a
    i_max = ipc2221_max_current_a(w_1a, temp_rise_c=10.0)
    assert i_max >= 0.95

    m = analyze_power_trace(length_mm=40.0, width_mm=w_1a, current_a=1.0)
    assert m.resistance_ohm > 0
    assert m.ir_drop_mv > 0
    assert m.current_density_a_mm2 > 0


def test_net_classification_distinct_widths():
    b = BoardModel(
        name="TestCls",
        width_mm=40.0,
        height_mm=30.0,
        copper_layers=["F.Cu"],
        pads=[
            Pad("U1", "1", "VIN", 5, 5, 1, 1),
            Pad("U2", "1", "VIN", 20, 5, 1, 1),
            Pad("U1", "2", "GND", 5, 10, 1, 1),
            Pad("U2", "2", "GND", 20, 10, 1, 1),
            Pad("U1", "3", "USB_D+", 5, 15, 1, 1),
            Pad("U2", "3", "USB_D+", 20, 15, 1, 1),
            Pad("U1", "4", "USB_D-", 5, 17, 1, 1),
            Pad("U2", "4", "USB_D-", 20, 17, 1, 1),
            Pad("U1", "5", "RF_CLK", 5, 22, 1, 1),
            Pad("U2", "5", "RF_CLK", 20, 22, 1, 1),
            Pad("U1", "6", "LED_CTRL", 5, 26, 1, 1),
            Pad("U2", "6", "LED_CTRL", 20, 26, 1, 1),
        ],
    )
    rules = DesignRules()
    nr = classify_nets(b, make_1layer_stackup(), rules)
    assert nr["VIN"].role == NetRole.POWER
    assert nr["GND"].role == NetRole.GROUND
    assert nr["USB_D+"].role == NetRole.DIFF_PAIR
    assert nr["USB_D+"].diff_partner == "USB_D-"
    assert nr["USB_D+"].wire_profile == "DIFF_USB"
    assert nr["RF_CLK"].role in (NetRole.IMPEDANCE, NetRole.CLOCK)
    assert nr["RF_CLK"].wire_profile in ("RF_50R", "CLOCK")
    assert nr["LED_CTRL"].role == NetRole.SIGNAL
    # Power must be strictly wider than standard signal
    assert nr["VIN"].trace_width_mm > nr["LED_CTRL"].trace_width_mm


def test_si_analyzer_detects_crosstalk_and_skew():
    st = make_4layer_stackup()
    rules = DesignRules(diff_skew_tolerance_mm=0.15)
    b = BoardModel(
        name="SI_Test",
        width_mm=50.0,
        height_mm=30.0,
        copper_layers=st.copper_layer_names,
        tracks=[
            # Diff pair with deliberate 2mm skew
            Track("USB_D+", "F.Cu", 5, 10, 25, 10, 0.25),
            Track("USB_D-", "F.Cu", 5, 10.5, 27, 10.5, 0.25),
            # Parallel aggressor close to USB_D+
            Track("CLK_50R", "F.Cu", 5, 9.6, 25, 9.6, 0.25),
        ],
        net_rules={
            "USB_D+": NetRule("USB_D+", NetRole.DIFF_PAIR, 0.25, 0.2, target_zdiff_ohm=90.0, diff_partner="USB_D-"),
            "USB_D-": NetRule("USB_D-", NetRole.DIFF_PAIR, 0.25, 0.2, target_zdiff_ohm=90.0, diff_partner="USB_D+"),
            "CLK_50R": NetRule("CLK_50R", NetRole.CLOCK, 0.25, 0.2, target_z0_ohm=50.0),
        },
    )
    report = analyze_signal_integrity(b, st, rules)
    assert report.score < 100
    assert any(i.category == "skew" for i in report.issues)
    assert any(i.category == "crosstalk" for i in report.issues)
    assert "# Ohmies Signal Integrity Report" in format_si_report_markdown(report)
    assert '"si_score"' in si_report_to_json(report)
