# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Comprehensive PCB Design Guidelines & Rules Knowledge Base for Ohmies.

Encodes industry-standard engineering rules (IPC-2221, IPC-2141, IPC-2152,
high-speed SI/EMC spacing, DFM manufacturability, and professional 45-degree
routing discipline) so Ohmies makes expert layout decisions automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class WireProfile:
    """Complete electrical, geometric, SI, and DFM policy for one wire class."""
    code: str
    display_name: str
    color_rgb: tuple[int, int, int]
    priority: int  # Lower routes first
    base_width_mm: float
    min_width_mm: float
    max_width_mm: float
    clearance_mm: float
    isolation_mult_w: float  # 3W / 5W crosstalk spacing rule
    target_z0_ohm: float | None = None
    is_differential: bool = False
    diff_gap_mm: float = 0.20
    default_current_a: float = 0.05
    max_vias_per_conn: int = 2
    via_penalty_mult: float = 1.0
    prefer_single_layer: bool = False
    strict_45_deg: bool = True
    require_orthogonal_exit: bool = True
    match_group_hint: str | None = None
    match_tol_mm: float = 0.5
    guideline_ref: str = "IPC-2221"
    rationale: str = ""


WIRE_PROFILES: Dict[str, WireProfile] = {
    "DIFF_USB": WireProfile(
        code="DIFF_USB",
        display_name="USB Diff (90Ω)",
        color_rgb=(255, 196, 61),
        priority=5,
        base_width_mm=0.25,
        min_width_mm=0.15,
        max_width_mm=0.60,
        clearance_mm=0.22,
        isolation_mult_w=4.0,
        target_z0_ohm=90.0,
        is_differential=True,
        diff_gap_mm=0.20,
        max_vias_per_conn=0,
        via_penalty_mult=4.5,
        prefer_single_layer=True,
        match_tol_mm=0.15,
        guideline_ref="USB 2.0 / IPC-2141",
        rationale="90Ω diff pair • ≤0.15mm skew • 4W isolation • 0-via preference",
    ),
    "DIFF_HS": WireProfile(
        code="DIFF_HS",
        display_name="HS Diff (100Ω)",
        color_rgb=(255, 179, 71),
        priority=6,
        base_width_mm=0.22,
        min_width_mm=0.15,
        max_width_mm=0.55,
        clearance_mm=0.22,
        isolation_mult_w=4.5,
        target_z0_ohm=100.0,
        is_differential=True,
        diff_gap_mm=0.20,
        max_vias_per_conn=0,
        via_penalty_mult=5.0,
        prefer_single_layer=True,
        match_tol_mm=0.12,
        guideline_ref="IEEE 802.3 / IPC-2141",
        rationale="100Ω diff pair • ≤0.12mm skew • 4.5W isolation • 0-via preference",
    ),
    "DIFF_BUS": WireProfile(
        code="DIFF_BUS",
        display_name="CAN/485 Diff (120Ω)",
        color_rgb=(245, 158, 11),
        priority=12,
        base_width_mm=0.25,
        min_width_mm=0.18,
        max_width_mm=0.60,
        clearance_mm=0.25,
        isolation_mult_w=3.0,
        target_z0_ohm=120.0,
        is_differential=True,
        diff_gap_mm=0.22,
        max_vias_per_conn=1,
        via_penalty_mult=2.5,
        match_tol_mm=0.25,
        guideline_ref="ISO 11898 / TIA-485",
        rationale="120Ω rugged diff pair • 3W isolation • minimal vias",
    ),
    "RF_50R": WireProfile(
        code="RF_50R",
        display_name="RF / 50Ω",
        color_rgb=(56, 226, 245),
        priority=8,
        base_width_mm=0.45,
        min_width_mm=0.18,
        max_width_mm=0.95,
        clearance_mm=0.28,
        isolation_mult_w=5.0,
        target_z0_ohm=50.0,
        max_vias_per_conn=0,
        via_penalty_mult=8.0,
        prefer_single_layer=True,
        guideline_ref="IPC-2141 / CPWG",
        rationale="50Ω controlled Z0 • 5W isolation • 0 vias • shortest 45° path",
    ),
    "CLOCK": WireProfile(
        code="CLOCK",
        display_name="Clock / XTAL",
        color_rgb=(76, 201, 240),
        priority=10,
        base_width_mm=0.35,
        min_width_mm=0.18,
        max_width_mm=0.90,
        clearance_mm=0.26,
        isolation_mult_w=5.0,
        target_z0_ohm=50.0,
        max_vias_per_conn=0,
        via_penalty_mult=6.0,
        prefer_single_layer=True,
        guideline_ref="EMC / 5W Rule",
        rationale="50Ω clock/osc • 5W isolation from analog/IO • avoid vias & stubs",
    ),
    "SWITCHING": WireProfile(
        code="SWITCHING",
        display_name="Switching / PWM",
        color_rgb=(255, 107, 107),
        priority=11,
        base_width_mm=0.55,
        min_width_mm=0.35,
        max_width_mm=1.40,
        clearance_mm=0.30,
        isolation_mult_w=5.0,
        default_current_a=1.0,
        max_vias_per_conn=0,
        via_penalty_mult=4.0,
        prefer_single_layer=True,
        guideline_ref="SMPS Layout / EMC",
        rationale="High dV/dt node • compact low-loop trace • 5W EMI keep-away",
    ),
    "PWR_HIGH": WireProfile(
        code="PWR_HIGH",
        display_name="Power High-I",
        color_rgb=(255, 128, 64),
        priority=14,
        base_width_mm=0.50,
        min_width_mm=0.50,
        max_width_mm=2.20,
        clearance_mm=0.22,
        isolation_mult_w=2.2,
        default_current_a=1.0,
        max_vias_per_conn=2,
        via_penalty_mult=2.2,
        guideline_ref="IPC-2221 / IPC-2152",
        rationale="0.50mm+ power rail • auto-widens above 1.1A per IPC-2221",
    ),
    "PWR_LOGIC": WireProfile(
        code="PWR_LOGIC",
        display_name="Power Rail",
        color_rgb=(255, 159, 67),
        priority=16,
        base_width_mm=0.50,
        min_width_mm=0.50,
        max_width_mm=1.60,
        clearance_mm=0.20,
        isolation_mult_w=2.0,
        default_current_a=0.8,
        max_vias_per_conn=2,
        via_penalty_mult=1.8,
        guideline_ref="IPC-2221",
        rationale="0.50mm logic power trunk • decoupling-first • low IR drop",
    ),
    "GND": WireProfile(
        code="GND",
        display_name="Ground Return",
        color_rgb=(56, 224, 160),
        priority=18,
        base_width_mm=0.50,
        min_width_mm=0.50,
        max_width_mm=1.80,
        clearance_mm=0.20,
        isolation_mult_w=2.0,
        default_current_a=1.0,
        max_vias_per_conn=3,
        via_penalty_mult=1.4,
        guideline_ref="IPC-2221 / EMC Return",
        rationale="0.50mm low-inductance return • shortest loop to supply & caps",
    ),
    "ANALOG": WireProfile(
        code="ANALOG",
        display_name="Analog / Sensor",
        color_rgb=(192, 132, 252),
        priority=22,
        base_width_mm=0.30,
        min_width_mm=0.20,
        max_width_mm=0.45,
        clearance_mm=0.22,
        isolation_mult_w=3.5,
        max_vias_per_conn=1,
        via_penalty_mult=3.0,
        prefer_single_layer=True,
        guideline_ref="Mixed-Signal SI",
        rationale="0.30mm low-noise analog • 3.5W isolation from clocks & PWR",
    ),
    "BUS_MATCH": WireProfile(
        code="BUS_MATCH",
        display_name="Matched Bus",
        color_rgb=(96, 165, 250),
        priority=28,
        base_width_mm=0.30,
        min_width_mm=0.18,
        max_width_mm=0.40,
        clearance_mm=0.20,
        isolation_mult_w=3.0,
        max_vias_per_conn=2,
        via_penalty_mult=1.6,
        match_group_hint="BUS_MATCH",
        match_tol_mm=0.5,
        guideline_ref="Sync Digital Bus",
        rationale="0.30mm matched bus • ≤0.5mm skew • 3W spacing",
    ),
    "I2C_OD": WireProfile(
        code="I2C_OD",
        display_name="I2C / Open-Drain",
        color_rgb=(129, 140, 248),
        priority=34,
        base_width_mm=0.30,
        min_width_mm=0.18,
        max_width_mm=0.40,
        clearance_mm=0.20,
        isolation_mult_w=3.0,
        max_vias_per_conn=2,
        via_penalty_mult=1.3,
        guideline_ref="UM10204 I2C Spec",
        rationale="0.30mm open-drain I2C • 3W low-cap spacing",
    ),
    "UART_IO": WireProfile(
        code="UART_IO",
        display_name="Signal / IO",
        color_rgb=(244, 114, 148),
        priority=48,
        base_width_mm=0.30,
        min_width_mm=0.18,
        max_width_mm=0.40,
        clearance_mm=0.20,
        isolation_mult_w=2.2,
        max_vias_per_conn=3,
        via_penalty_mult=1.0,
        guideline_ref="IPC-2221 / DFM",
        rationale="0.30mm general signal • 45° chamfered • DFM safe",
    ),
}


# Global engineering guidelines enforced during routing & SI audit
DESIGN_GUIDELINES: Dict[str, object] = {
    "no_90_degree_bends": True,
    "no_acute_angles_lt_90": True,  # Prevents acid traps & EMI reflections
    "pad_center_orthogonal_exit": True,
    "decoupling_cap_first": True,
    "min_annular_ring_mm": 0.13,
    "min_hole_to_copper_mm": 0.25,
    "min_edge_clearance_mm": 0.35,
    "dfm_min_track_mm": 0.15,
    "dfm_min_space_mm": 0.15,
    "default_temp_rise_c": 10.0,
    "max_ir_drop_warn_mv": 100.0,
    "max_power_current_density_a_mm2": 40.0,
    "crosstalk_warn_overlap_mm": 3.0,
    "hs_max_vias_recommended": 2,
    "rf_max_vias_recommended": 0,
    "modes": {
        "auto": {
            "label": "Balanced",
            "via_cost": 22.0,
            "si_weight": 1.35,
            "bend_cost": 0.75,
            "max_ripup": 14,
            "grid_step": 0.15,
        },
        "lowest_vias": {
            "label": "Fewest vias",
            "via_cost": 48.0,
            "si_weight": 1.0,
            "bend_cost": 0.65,
            "max_ripup": 16,
            "grid_step": 0.15,
        },
        "max_si": {
            "label": "Signal integrity",
            "via_cost": 30.0,
            "si_weight": 2.4,
            "bend_cost": 0.90,
            "max_ripup": 16,
            "grid_step": 0.125,
        },
        "high_density": {
            "label": "High density",
            "via_cost": 14.0,
            "si_weight": 0.65,
            "bend_cost": 0.50,
            "max_ripup": 20,
            "grid_step": 0.125,
        },
        "jlcpcb": {
            "label": "JLCPCB optimal",
            "via_cost": 28.0,
            "si_weight": 1.35,
            "bend_cost": 0.75,
            "max_ripup": 16,
            "grid_step": 0.125,
        },
    },
}


def get_wire_profile(code: str) -> WireProfile:
    return WIRE_PROFILES.get(code, WIRE_PROFILES["UART_IO"])


def summary_guidelines_text() -> List[str]:
    return [
        "IPC-2221 / IPC-2152 automatic copper width sizing (per-rail current & ΔT)",
        "IPC-2141 / CPWG controlled impedance (50Ω SE, 90Ω USB, 100Ω HS, 120Ω CAN)",
        "Strict 45° octilinear corners — zero acute acid traps, zero sharp 90° bends",
        "Pad-center orthogonal escape & shortest-length MST multi-pin decomposition",
        "5W isolation for RF / Clocks / Switching; 4W for Analog / Diff; 3W for Buses",
        "Decoupling-first routing for minimum power loop inductance",
        "Cross-layer H/V plane discipline on 2L–4L protecting inner GND/PWR planes",
        "DFM safety margins for annular rings, edge clearance, and KiCad DRC",
    ]
