# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for PCB impedance calculators and inverse trace-width solvers."""

from ohmies.impedance import (
    cpwg_z0,
    diff_microstrip_z0,
    diff_stripline_z0,
    microstrip_z0,
    recommended_width_for_stackup,
    solve_trace_width,
    stripline_z0,
)
from ohmies.models import TraceTopology
from ohmies.stackup import make_1layer_stackup, make_2layer_stackup, make_4layer_stackup


def test_microstrip_50ohm_solver():
    res = solve_trace_width(50.0, TraceTopology.MICROSTRIP, h_mm=0.21, t_mm=0.035, er=4.4)
    assert abs(res.z0_ohm - 50.0) < 0.5
    assert 0.25 < res.width_mm < 0.55
    assert 5.0 < res.delay_ps_per_mm < 7.5


def test_stripline_50ohm_solver():
    res = solve_trace_width(50.0, TraceTopology.STRIPLINE, h_mm=0.21, t_mm=0.017, er=4.4)
    assert abs(res.z0_ohm - 50.0) < 0.5
    assert 0.12 < res.width_mm < 0.45


def test_cpwg_1layer_50ohm_solver():
    st1 = make_1layer_stackup()
    res = recommended_width_for_stackup(st1, 0, target_z_ohm=50.0, gap_mm=0.20, min_width_mm=0.15, max_width_mm=2.5)
    assert res.topology == TraceTopology.CPWG.value
    assert abs(res.z0_ohm - 50.0) < 1.0


def test_differential_90_and_100_ohm():
    d90 = solve_trace_width(90.0, TraceTopology.DIFF_MICROSTRIP, h_mm=0.21, gap_mm=0.20, er=4.4)
    assert abs(d90.z0_ohm - 90.0) < 1.0
    assert d90.is_differential

    d100 = diff_stripline_z0(w_mm=0.18, gap_mm=0.20, b_mm=0.50, t_mm=0.017, er=4.4)
    assert 60.0 < d100.z0_ohm < 140.0

    # 2L & 4L recommended widths differ appropriately due to dielectric height
    st2 = make_2layer_stackup()
    st4 = make_4layer_stackup()
    r2 = recommended_width_for_stackup(st2, 0, 50.0)
    r4 = recommended_width_for_stackup(st4, 0, 50.0)
    assert r2.width_mm > r4.width_mm
