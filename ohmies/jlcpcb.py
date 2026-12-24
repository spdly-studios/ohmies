# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""JLCPCB manufacturing capabilities, impedance stackups, and cost-tier DFM auditor.

Encodes real JLCPCB 1L / 2L / 4L PCB & SMT assembly (PCBA) capabilities so Ohmies
routes, places, pours, and places silkscreen strictly inside manufacturable,
zero-surcharge sweet-spot tolerances whenever physically possible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import BoardModel, DesignRules, Stackup, Track
from .stackup import make_1layer_stackup, make_2layer_stackup, make_4layer_stackup


@dataclass(frozen=True)
class JLCPCBProfile:
    """Exact JLCPCB fabrication profile (dimensions in mm)."""
    key: str
    label: str
    layers: int
    thickness_mm: float
    outer_oz: float
    inner_oz: float
    # Recommended zero-extra-fee limits (sweet spot)
    std_min_track_mm: float
    std_min_space_mm: float
    std_min_via_drill_mm: float
    std_min_via_diam_mm: float
    std_min_annular_mm: float
    std_min_edge_mm: float
    std_min_fp_edge_mm: float
    std_min_hole_gap_mm: float
    # Absolute manufacturing limits (below std may incur fee or fail CAM)
    abs_min_track_mm: float
    abs_min_space_mm: float
    abs_min_via_drill_mm: float
    abs_min_via_diam_mm: float
    abs_min_annular_mm: float
    abs_min_edge_mm: float
    # Silkscreen / solder mask / pour
    min_silk_height_mm: float = 0.80
    rec_silk_height_mm: float = 1.00
    min_silk_width_mm: float = 0.15
    min_silk_to_pad_mm: float = 0.15
    min_solder_mask_dam_mm: float = 0.10
    min_pour_clearance_mm: float = 0.30
    min_pour_thickness_mm: float = 0.25
    promo_max_size_mm: float = 100.0
    max_board_x_mm: float = 500.0
    max_board_y_mm: float = 400.0
    min_board_dim_mm: float = 10.0
    notes: str = ""


JLCPCB_PROFILES: Dict[str, JLCPCBProfile] = {
    "1L_STD_1OZ": JLCPCBProfile(
        key="1L_STD_1OZ",
        label="JLCPCB 1L FR-4 (1.6mm, 1oz)",
        layers=1,
        thickness_mm=1.6,
        outer_oz=1.0,
        inner_oz=0.0,
        std_min_track_mm=0.15,
        std_min_space_mm=0.15,
        std_min_via_drill_mm=0.30,
        std_min_via_diam_mm=0.60,
        std_min_annular_mm=0.13,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.127,
        abs_min_space_mm=0.127,
        abs_min_via_drill_mm=0.30,
        abs_min_via_diam_mm=0.50,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Single-sided FR-4, 0 vias, lowest cost",
    ),
    "2L_STD_1OZ": JLCPCBProfile(
        key="2L_STD_1OZ",
        label="JLCPCB 2L FR-4 (1.6mm, 1oz) ★",
        layers=2,
        thickness_mm=1.6,
        outer_oz=1.0,
        inner_oz=0.0,
        std_min_track_mm=0.15,
        std_min_space_mm=0.15,
        std_min_via_drill_mm=0.30,
        std_min_via_diam_mm=0.60,
        std_min_annular_mm=0.13,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.127,
        abs_min_space_mm=0.127,
        abs_min_via_drill_mm=0.20,
        abs_min_via_diam_mm=0.45,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Best value: $2 promo ≤100×100mm, no via fee ≥0.30/0.60mm",
    ),
    "2L_STD_2OZ": JLCPCBProfile(
        key="2L_STD_2OZ",
        label="JLCPCB 2L FR-4 (1.6mm, 2oz Power)",
        layers=2,
        thickness_mm=1.6,
        outer_oz=2.0,
        inner_oz=0.0,
        std_min_track_mm=0.20,
        std_min_space_mm=0.20,
        std_min_via_drill_mm=0.30,
        std_min_via_diam_mm=0.60,
        std_min_annular_mm=0.15,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.152,
        abs_min_space_mm=0.152,
        abs_min_via_drill_mm=0.25,
        abs_min_via_diam_mm=0.50,
        abs_min_annular_mm=0.10,
        abs_min_edge_mm=0.30,
        notes="2oz heavy copper for motor/power stages (extra fee over 1oz)",
    ),
    "2L_THIN_08": JLCPCBProfile(
        key="2L_THIN_08",
        label="JLCPCB 2L FR-4 Thin (0.8mm, 1oz)",
        layers=2,
        thickness_mm=0.8,
        outer_oz=1.0,
        inner_oz=0.0,
        std_min_track_mm=0.15,
        std_min_space_mm=0.15,
        std_min_via_drill_mm=0.30,
        std_min_via_diam_mm=0.60,
        std_min_annular_mm=0.13,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.127,
        abs_min_space_mm=0.127,
        abs_min_via_drill_mm=0.20,
        abs_min_via_diam_mm=0.45,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Compact low-profile 0.8mm boards",
    ),
    "4L_7628_1OZ": JLCPCBProfile(
        key="4L_7628_1OZ",
        label="JLCPCB 4L JLC04161H-7628 (1oz/0.5oz) ★",
        layers=4,
        thickness_mm=1.6,
        outer_oz=1.0,
        inner_oz=0.5,
        std_min_track_mm=0.127,
        std_min_space_mm=0.127,
        std_min_via_drill_mm=0.20,
        std_min_via_diam_mm=0.45,
        std_min_annular_mm=0.10,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.09,
        abs_min_space_mm=0.09,
        abs_min_via_drill_mm=0.15,
        abs_min_via_diam_mm=0.30,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Standard controlled-impedance stackup (Sig-GND-PWR-Sig, Er=4.4)",
    ),
    "4L_3313_1OZ": JLCPCBProfile(
        key="4L_3313_1OZ",
        label="JLCPCB 4L JLC04161H-3313 (1oz/0.5oz)",
        layers=4,
        thickness_mm=1.6,
        outer_oz=1.0,
        inner_oz=0.5,
        std_min_track_mm=0.127,
        std_min_space_mm=0.127,
        std_min_via_drill_mm=0.20,
        std_min_via_diam_mm=0.45,
        std_min_annular_mm=0.10,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.09,
        abs_min_space_mm=0.09,
        abs_min_via_drill_mm=0.15,
        abs_min_via_diam_mm=0.30,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Thin 0.099mm prepreg (Er=4.05) — fine 50Ω / 90Ω USB / 100Ω Diff",
    ),
    "4L_1080_1OZ": JLCPCBProfile(
        key="4L_1080_1OZ",
        label="JLCPCB 4L JLC04161H-1080 (1oz/0.5oz)",
        layers=4,
        thickness_mm=1.6,
        outer_oz=1.0,
        inner_oz=0.5,
        std_min_track_mm=0.127,
        std_min_space_mm=0.127,
        std_min_via_drill_mm=0.20,
        std_min_via_diam_mm=0.45,
        std_min_annular_mm=0.10,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.09,
        abs_min_space_mm=0.09,
        abs_min_via_drill_mm=0.15,
        abs_min_via_diam_mm=0.30,
        abs_min_annular_mm=0.075,
        abs_min_edge_mm=0.30,
        notes="Ultra-thin 0.076mm prepreg (Er=3.9) for high-density RF & USB/MIPI",
    ),
    "4L_7628_2OZ": JLCPCBProfile(
        key="4L_7628_2OZ",
        label="JLCPCB 4L JLC04161H-7628 (2oz/0.5oz Power)",
        layers=4,
        thickness_mm=1.6,
        outer_oz=2.0,
        inner_oz=0.5,
        std_min_track_mm=0.20,
        std_min_space_mm=0.20,
        std_min_via_drill_mm=0.30,
        std_min_via_diam_mm=0.60,
        std_min_annular_mm=0.15,
        std_min_edge_mm=0.50,
        std_min_fp_edge_mm=1.00,
        std_min_hole_gap_mm=0.50,
        abs_min_track_mm=0.152,
        abs_min_space_mm=0.152,
        abs_min_via_drill_mm=0.25,
        abs_min_via_diam_mm=0.50,
        abs_min_annular_mm=0.10,
        abs_min_edge_mm=0.30,
        notes="Heavy outer copper 4-layer power + clean inner planes",
    ),
}


def stackup_for_jlc_profile(key: str) -> Stackup:
    """Build the exact physical Stackup matching a JLCPCB profile."""
    prof = JLCPCB_PROFILES.get(key, JLCPCB_PROFILES["2L_STD_1OZ"])
    if prof.key == "1L_STD_1OZ":
        return make_1layer_stackup(name=prof.label, er=4.4, thickness_mm=1.6, copper_oz=prof.outer_oz)
    if prof.key == "2L_THIN_08":
        return make_2layer_stackup(name=prof.label, er=4.4, thickness_mm=0.8, copper_oz=prof.outer_oz)
    if prof.key.startswith("2L_"):
        return make_2layer_stackup(name=prof.label, er=4.4, thickness_mm=1.6, copper_oz=prof.outer_oz)
    if prof.key == "4L_3313_1OZ":
        return make_4layer_stackup(
            name=prof.label, er=4.4, prepreg_er=4.05, prepreg_mm=0.0994, core_mm=1.265,
            outer_oz=prof.outer_oz, inner_oz=prof.inner_oz,
        )
    if prof.key == "4L_1080_1OZ":
        return make_4layer_stackup(
            name=prof.label, er=4.4, prepreg_er=3.9, prepreg_mm=0.0762, core_mm=1.312,
            outer_oz=prof.outer_oz, inner_oz=prof.inner_oz,
        )
    return make_4layer_stackup(
        name=prof.label, er=4.4, prepreg_er=4.4, prepreg_mm=0.2104, core_mm=1.065,
        outer_oz=prof.outer_oz, inner_oz=prof.inner_oz,
    )


def default_jlc_profile_for_layers(layer_count: int) -> JLCPCBProfile:
    if layer_count <= 1:
        return JLCPCB_PROFILES["1L_STD_1OZ"]
    if layer_count == 2:
        return JLCPCB_PROFILES["2L_STD_1OZ"]
    return JLCPCB_PROFILES["4L_7628_1OZ"]


def apply_jlcpcb_rules(rules: DesignRules, stackup: Stackup, profile: Optional[JLCPCBProfile] = None) -> JLCPCBProfile:
    """Clamp/upgrade DesignRules to JLCPCB zero-extra-fee standard capabilities."""
    prof = profile or default_jlc_profile_for_layers(stackup.layer_count)
    rules.min_trace_width_mm = max(rules.min_trace_width_mm, prof.std_min_track_mm)
    rules.default_clearance_mm = max(rules.default_clearance_mm, prof.std_min_space_mm, 0.20 if prof.outer_oz >= 2.0 else 0.15)
    rules.default_signal_width_mm = max(rules.default_signal_width_mm, prof.std_min_track_mm)
    rules.default_power_width_mm = max(rules.default_power_width_mm, 0.50)
    # Use 0.30/0.60mm on 1L-2L (no fee); 0.30/0.60mm or >=0.20/0.45mm on 4L
    rules.via_drill_mm = max(rules.via_drill_mm, prof.std_min_via_drill_mm)
    min_vd = max(prof.std_min_via_diam_mm, rules.via_drill_mm + 2.0 * prof.std_min_annular_mm)
    rules.via_diameter_mm = max(rules.via_diameter_mm, round(min_vd, 2))
    rules.edge_clearance_mm = max(rules.edge_clearance_mm, prof.std_min_edge_mm)
    rules.allow_vias = stackup.layer_count > 1 and rules.allow_vias
    return prof


@dataclass
class JLCPCBCheck:
    metric: str
    current: str
    jlc_std: str
    jlc_abs: str
    status: str  # "PASS", "FEE", "FAIL"
    note: str = ""


@dataclass
class JLCPCBAuditReport:
    profile_key: str
    profile_label: str
    score: int
    cost_tier: str  # "Standard ($2 Promo)", "Standard", "Extra Fee", "CAM Fail"
    checks: List[JLCPCBCheck] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    outside_edge_parts: List[str] = field(default_factory=list)


def _min_edge_dist_to_outline(x: float, y: float, board: BoardModel) -> float:
    return board.distance_to_outline_mm(x, y)


def _check_min_track_width(tracks: List[Track], default_w: float) -> float:
    if not tracks:
        return default_w
    return min(t.width_mm for t in tracks)


def audit_jlcpcb(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    profile: Optional[JLCPCBProfile] = None,
    silk_placements=None,
) -> JLCPCBAuditReport:
    """Run a comprehensive JLCPCB manufacturability, PCBA, and cost-tier audit."""
    prof = profile or default_jlc_profile_for_layers(stackup.layer_count)
    checks: List[JLCPCBCheck] = []
    recs: List[str] = []
    outside_parts: List[str] = []
    has_fee = False
    has_fail = False

    def add(metric: str, cur: str, std: str, ab: str, status: str, note: str = "", rec: str = "") -> None:
        nonlocal has_fee, has_fail
        if status == "FEE":
            has_fee = True
        elif status == "FAIL":
            has_fail = True
        checks.append(JLCPCBCheck(metric, cur, std, ab, status, note))
        if rec:
            recs.append(rec)

    # 1. Board Dimensions & Promo Pricing
    bw, bh = board.width_mm, board.height_mm
    if bw < prof.min_board_dim_mm or bh < prof.min_board_dim_mm or bw > prof.max_board_x_mm or bh > prof.max_board_y_mm:
        add("Board Size", f"{bw:.1f} × {bh:.1f} mm", f"≤ {prof.promo_max_size_mm:.0f} × {prof.promo_max_size_mm:.0f} mm", f"{prof.min_board_dim_mm:.0f}..{prof.max_board_x_mm:.0f} mm", "FAIL", "Outside JLCPCB bounds", "Resize board outline within JLCPCB fabrication range.")
    elif bw <= prof.promo_max_size_mm and bh <= prof.promo_max_size_mm:
        add("Board Size", f"{bw:.1f} × {bh:.1f} mm", f"≤ {prof.promo_max_size_mm:.0f} × {prof.promo_max_size_mm:.0f} mm", f"≤ {prof.max_board_x_mm:.0f} mm", "PASS", "Eligible for promo pricing tier")
    else:
        add("Board Size", f"{bw:.1f} × {bh:.1f} mm", f"≤ {prof.promo_max_size_mm:.0f} × {prof.promo_max_size_mm:.0f} mm", f"≤ {prof.max_board_x_mm:.0f} mm", "FEE", "Exceeds 100×100 mm promo bracket", "Keep board ≤ 100 × 100 mm if eligible for promo pricing.")

    # 2. Layer Count & Copper Weight
    if prof.outer_oz > 1.0:
        add("Copper Weight", f"{prof.outer_oz:.0f} oz outer", "1 oz", "2 oz+", "FEE", "Heavy copper surcharge applies")
    else:
        add("Copper Weight", f"{prof.outer_oz:.0f} oz outer", "1 oz", "2 oz+", "PASS", "Standard zero-fee copper")

    # 3. Minimum Trace Width
    min_tw = _check_min_track_width(board.tracks, rules.min_trace_width_mm)
    if min_tw < prof.abs_min_track_mm - 1e-4:
        add("Min Trace Width", f"{min_tw:.3f} mm", f"≥ {prof.std_min_track_mm:.3f} mm", f"≥ {prof.abs_min_track_mm:.3f} mm", "FAIL", "Below JLCPCB etch floor", f"Widen traces to ≥ {prof.std_min_track_mm:.2f} mm.")
    elif min_tw < prof.std_min_track_mm - 1e-4:
        add("Min Trace Width", f"{min_tw:.3f} mm", f"≥ {prof.std_min_track_mm:.3f} mm", f"≥ {prof.abs_min_track_mm:.3f} mm", "FEE", "Tight trace width incurs extra fee", f"Use ≥ {prof.std_min_track_mm:.2f} mm to eliminate surcharge.")
    else:
        add("Min Trace Width", f"{min_tw:.3f} mm", f"≥ {prof.std_min_track_mm:.3f} mm", f"≥ {prof.abs_min_track_mm:.3f} mm", "PASS", "Zero-fee high-yield etch")

    # 4. Trace Spacing / Clearance
    clr = rules.default_clearance_mm
    if clr < prof.abs_min_space_mm - 1e-4:
        add("Min Clearance", f"{clr:.3f} mm", f"≥ {prof.std_min_space_mm:.3f} mm", f"≥ {prof.abs_min_space_mm:.3f} mm", "FAIL", "Below JLCPCB spacing floor", f"Set clearance ≥ {prof.std_min_space_mm:.2f} mm.")
    elif clr < prof.std_min_space_mm - 1e-4:
        add("Min Clearance", f"{clr:.3f} mm", f"≥ {prof.std_min_space_mm:.3f} mm", f"≥ {prof.abs_min_space_mm:.3f} mm", "FEE", "Tight spacing incurs surcharge")
    else:
        add("Min Clearance", f"{clr:.3f} mm", f"≥ {prof.std_min_space_mm:.3f} mm", f"≥ {prof.abs_min_space_mm:.3f} mm", "PASS", "Standard solder-mask safe clearance")

    # 5. Via Drill, Outer Diameter & Annular Ring
    if stackup.layer_count > 1:
        min_vd = min((v.drill_mm for v in board.vias), default=rules.via_drill_mm)
        min_vo = min((v.diameter_mm for v in board.vias), default=rules.via_diameter_mm)
        ann = 0.5 * (min_vo - min_vd)
        if min_vd < prof.abs_min_via_drill_mm - 1e-4:
            add("Via Drill", f"{min_vd:.2f} mm", f"≥ {prof.std_min_via_drill_mm:.2f} mm", f"≥ {prof.abs_min_via_drill_mm:.2f} mm", "FAIL", "Below min CNC drill", f"Use via drill ≥ {prof.std_min_via_drill_mm:.2f} mm.")
        elif min_vd < prof.std_min_via_drill_mm - 1e-4:
            add("Via Drill", f"{min_vd:.2f} mm", f"≥ {prof.std_min_via_drill_mm:.2f} mm", f"≥ {prof.abs_min_via_drill_mm:.2f} mm", "FEE", "Small drill incurs JLCPCB fee", f"Use {prof.std_min_via_drill_mm:.2f}/{prof.std_min_via_diam_mm:.2f} mm vias to save cost.")
        else:
            add("Via Drill", f"{min_vd:.2f} mm", f"≥ {prof.std_min_via_drill_mm:.2f} mm", f"≥ {prof.abs_min_via_drill_mm:.2f} mm", "PASS", f"{len(board.vias)} via(s), zero drill surcharge")

        if min_vo < prof.abs_min_via_diam_mm - 1e-4 or ann < prof.abs_min_annular_mm - 1e-4:
            add("Via Annular Ring", f"{ann:.3f} mm (Ø{min_vo:.2f})", f"≥ {prof.std_min_annular_mm:.2f} mm", f"≥ {prof.abs_min_annular_mm:.3f} mm", "FAIL", "Risk of breakout", f"Increase via diameter to ≥ {min_vd + 2 * prof.std_min_annular_mm:.2f} mm.")
        elif ann < prof.std_min_annular_mm - 1e-4:
            add("Via Annular Ring", f"{ann:.3f} mm (Ø{min_vo:.2f})", f"≥ {prof.std_min_annular_mm:.2f} mm", f"≥ {prof.abs_min_annular_mm:.3f} mm", "FEE", "Tight annular ring", f"Prefer ≥ {prof.std_min_annular_mm:.2f} mm annular ring.")
        else:
            add("Via Annular Ring", f"{ann:.3f} mm (Ø{min_vo:.2f})", f"≥ {prof.std_min_annular_mm:.2f} mm", f"≥ {prof.abs_min_annular_mm:.3f} mm", "PASS", "Robust drill registration")
    else:
        add("Vias (1-Layer)", "0 vias", "0 vias", "0 vias", "PASS", "Single-sided — zero drilling fee")

    # 6. Component Placement Inside Edge.Cuts (exact polygon!)
    edge_bad = []
    edge_tight = []
    for fp in board.footprints:
        if fp.role == "mounting_hole":
            continue
        bx0, by0, bx1, by1 = fp.world_bbox()
        corners = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]
        inside_all = all(board.is_point_inside_outline(cx, cy, margin_mm=0.0) for cx, cy in corners)
        if not inside_all:
            edge_bad.append(fp.ref)
            outside_parts.append(fp.ref)
            continue
        min_d = min(board.distance_to_outline_mm(cx, cy) for cx, cy in corners)
        if min_d < prof.abs_min_edge_mm:
            edge_bad.append(fp.ref)
            outside_parts.append(fp.ref)
        elif min_d < prof.std_min_edge_mm:
            edge_tight.append(fp.ref)

    if edge_bad:
        preview = ", ".join(edge_bad[:6]) + ("..." if len(edge_bad) > 6 else "")
        add("Footprints vs Edge", f"{len(edge_bad)} outside/clipping", f"All inside (≥{prof.std_min_edge_mm:.2f} mm)", f"≥ {prof.abs_min_edge_mm:.2f} mm", "FAIL", preview, f"Run Auto-Place to move {preview} inside Edge.Cuts.")
    elif edge_tight:
        preview = ", ".join(edge_tight[:6]) + ("..." if len(edge_tight) > 6 else "")
        add("Footprints vs Edge", f"{len(edge_tight)} tight (<{prof.std_min_edge_mm:.2f} mm)", f"≥ {prof.std_min_edge_mm:.2f} mm", f"≥ {prof.abs_min_edge_mm:.2f} mm", "FEE", preview, "Increase edge margin slightly for safer V-cut / depaneling.")
    else:
        add("Footprints vs Edge", "All inside", f"≥ {prof.std_min_edge_mm:.2f} mm", f"≥ {prof.abs_min_edge_mm:.2f} mm", "PASS", "All footprints safely inside Edge.Cuts")

    # 7. Copper / Track Edge Clearance
    if board.tracks:
        min_tr_edge = 999.0
        for tr in board.tracks:
            hw = tr.width_mm * 0.5
            for px, py in ((tr.x1_mm, tr.y1_mm), (tr.x2_mm, tr.y2_mm), (0.5 * (tr.x1_mm + tr.x2_mm), 0.5 * (tr.y1_mm + tr.y2_mm))):
                if not board.is_point_inside_outline(px, py):
                    min_tr_edge = -1.0
                    break
                min_tr_edge = min(min_tr_edge, board.distance_to_outline_mm(px, py) - hw)
            if min_tr_edge < 0:
                break
        if min_tr_edge < prof.abs_min_edge_mm:
            add("Track Edge Clear", f"{min_tr_edge:.2f} mm", f"≥ {prof.std_min_edge_mm:.2f} mm", f"≥ {prof.abs_min_edge_mm:.2f} mm", "FAIL", "Copper risks routing burr", f"Increase edge clearance to ≥ {prof.std_min_edge_mm:.2f} mm.")
        elif min_tr_edge < prof.std_min_edge_mm:
            add("Track Edge Clear", f"{min_tr_edge:.2f} mm", f"≥ {prof.std_min_edge_mm:.2f} mm", f"≥ {prof.abs_min_edge_mm:.2f} mm", "FEE", "Tight for V-cut panels", "Recommended ≥ 0.50 mm for V-cut/routed edges.")
        else:
            add("Track Edge Clear", f"{min_tr_edge:.2f} mm", f"≥ {prof.std_min_edge_mm:.2f} mm", f"≥ {prof.abs_min_edge_mm:.2f} mm", "PASS", "Safe for routed & V-cut panels")

    # 8. Hole-to-Hole Clearance (Different-Net PTH & Vias)
    holes: List[Tuple[str, float, float, float]] = []
    for p in board.pads:
        if p.drill_mm > 0:
            holes.append((p.net_name, p.x_mm, p.y_mm, p.drill_mm * 0.5))
    for v in board.vias:
        holes.append((v.net_name, v.x_mm, v.y_mm, v.drill_mm * 0.5))
    min_hgap = 999.0
    for i in range(len(holes)):
        n1, x1, y1, r1 = holes[i]
        for j in range(i + 1, len(holes)):
            n2, x2, y2, r2 = holes[j]
            if n1 and n1 == n2:
                continue
            g = math.hypot(x2 - x1, y2 - y1) - (r1 + r2)
            if g < min_hgap:
                min_hgap = g
    if holes and min_hgap < 900.0:
        if min_hgap < 0.25:
            add("Hole-to-Hole", f"{min_hgap:.2f} mm", f"≥ {prof.std_min_hole_gap_mm:.2f} mm", "≥ 0.25 mm", "FAIL", "Merged/weak drill wall", "Separate components/vias to preserve ≥0.50 mm FR-4 wall.")
        elif min_hgap < prof.std_min_hole_gap_mm:
            add("Hole-to-Hole", f"{min_hgap:.2f} mm", f"≥ {prof.std_min_hole_gap_mm:.2f} mm", "≥ 0.25 mm", "FEE", "Close drills reduce reliability")
        else:
            add("Hole-to-Hole", f"{min_hgap:.2f} mm", f"≥ {prof.std_min_hole_gap_mm:.2f} mm", "≥ 0.25 mm", "PASS", "Strong FR-4 web between drills")

    # 9. Silkscreen Stroke Width & Height
    if silk_placements:
        min_sh = min(s.font_size_mm for s in silk_placements)
        min_sw = min(s.thickness_mm for s in silk_placements)
        if min_sw < prof.min_silk_width_mm - 1e-4 or min_sh < prof.min_silk_height_mm - 1e-4:
            add("Silkscreen", f"{min_sh:.2f}h / {min_sw:.2f}w mm", f"≥ {prof.rec_silk_height_mm:.2f}h / {prof.min_silk_width_mm:.2f}w", f"≥ {prof.min_silk_height_mm:.2f}h / {prof.min_silk_width_mm:.2f}w", "FEE", "May clip or blur in silk print", f"Use ≥ {prof.min_silk_height_mm:.2f} mm height & ≥ {prof.min_silk_width_mm:.2f} mm line width.")
        else:
            add("Silkscreen", f"{min_sh:.2f}h / {min_sw:.2f}w mm", f"≥ {prof.min_silk_height_mm:.2f}h / {prof.min_silk_width_mm:.2f}w", f"≥ {prof.min_silk_height_mm:.2f}h / {prof.min_silk_width_mm:.2f}w", "PASS", "Crisp legible legend printing")

    # 10. Copper Pour Clearance
    if board.copper_pours:
        min_pc = min(p.clearance_mm for p in board.copper_pours)
        min_pt = min(p.min_thickness_mm for p in board.copper_pours)
        if min_pc < prof.abs_min_space_mm or min_pt < 0.20:
            add("Copper Pour", f"clr {min_pc:.2f} / web {min_pt:.2f}", f"≥ {prof.min_pour_clearance_mm:.2f} / {prof.min_pour_thickness_mm:.2f}", "≥ 0.15 / 0.20", "FAIL", "Thin copper sliver risk")
        else:
            add("Copper Pour", f"clr {min_pc:.2f} / web {min_pt:.2f}", f"≥ {prof.min_pour_clearance_mm:.2f} / {prof.min_pour_thickness_mm:.2f}", "≥ 0.15 / 0.20", "PASS", "Clean thermal reliefs & isolation")

    # Score & cost tier
    score = 100
    for c in checks:
        if c.status == "FAIL":
            score -= 18
        elif c.status == "FEE":
            score -= 6
    score = max(0, min(100, score))

    if has_fail:
        tier = "CAM Fail"
    elif has_fee:
        tier = "Extra Fee"
    elif bw <= prof.promo_max_size_mm and bh <= prof.promo_max_size_mm and prof.outer_oz <= 1.0:
        tier = "Standard ($2 Promo)"
    else:
        tier = "Standard"

    return JLCPCBAuditReport(
        profile_key=prof.key,
        profile_label=prof.label,
        score=score,
        cost_tier=tier,
        checks=checks,
        recommendations=recs,
        outside_edge_parts=outside_parts,
    )


def format_jlcpcb_report_text(report: JLCPCBAuditReport) -> str:
    lines = [
        f"JLCPCB DFM  {report.score}/100  ·  Tier: {report.cost_tier}",
        f"Profile: {report.profile_label}",
        "",
    ]
    for c in report.checks:
        tag = "[PASS]" if c.status == "PASS" else ("[FEE ]" if c.status == "FEE" else "[FAIL]")
        lines.append(f"  {tag} {c.metric:20s}  {c.current:24s}  (std {c.jlc_std})  {c.note}")
    if report.recommendations:
        lines.extend(["", "Actions"])
        for r in report.recommendations:
            lines.append(f"  - {r}")
    return "\n".join(lines)
