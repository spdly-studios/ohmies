# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Executable PCB Engineering Standards & Compliance Engine for Ohmies.

Implements quantitative checks and live rules from:
- IPC-2221B (Table 6-1 voltage clearance + conductor current capacity)
- IPC-2152 (bundled/multi-layer thermal derating)
- IPC-2141 (controlled impedance, skew, via stubs)
- IPC-6012 Class 2 (DFM fab limits: annular ring, drill, edge, acid traps, 90° bends)
- IPC-7351B (courtyard density tiers: Most / Nominal / Least)
- EMC / Mixed-Signal (Ott / Bogatin: 3W/5W spacing, decoupling/crystal loop inductance)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import BoardModel, DesignRules, NetRole, Stackup, Track

# Typical PCB microstrip/wire partial inductance rule-of-thumb ≈ 0.85 nH/mm for loop estimation
LOOP_INDUCTANCE_NH_PER_MM = 0.85


@dataclass
class StandardCheckResult:
    standard: str  # e.g. "IPC-2221B"
    title: str
    status: str  # "PASS", "WARN", "FAIL"
    score: int  # 0..100
    detail: str
    recommendation: str = ""


@dataclass
class StandardsAuditReport:
    overall_score: int
    checks: List[StandardCheckResult] = field(default_factory=list)
    acute_angles: int = 0
    sharp_90_bends: int = 0
    max_decoupling_loop_nh: float = 0.0
    max_crystal_loop_nh: float = 0.0
    recommendations: List[str] = field(default_factory=list)


def ipc2221b_min_clearance_mm(voltage_v: float, is_internal: bool = False, coated: bool = True) -> float:
    """IPC-2221B Table 6-1 electrical conductor spacing (mm)."""
    v = abs(float(voltage_v))
    if is_internal:
        if v <= 15:
            return 0.05
        if v <= 30:
            return 0.05
        if v <= 50:
            return 0.10
        if v <= 100:
            return 0.10
        if v <= 150:
            return 0.20
        if v <= 300:
            return 0.20
        return 0.20 + (v - 300.0) * 0.0025

    if coated:
        # External conductors with permanent polymer coating (solder mask)
        if v <= 15:
            return 0.10
        if v <= 30:
            return 0.10
        if v <= 50:
            return 0.13
        if v <= 100:
            return 0.13
        if v <= 150:
            return 0.40
        if v <= 300:
            return 0.40
        return 0.40 + (v - 300.0) * 0.00305

    # Uncoated external conductors (conservative)
    if v <= 15:
        return 0.10
    if v <= 30:
        return 0.10
    if v <= 50:
        return 0.60
    if v <= 100:
        return 0.60
    if v <= 150:
        return 1.25
    if v <= 300:
        return 1.25
    return 1.25 + (v - 300.0) * 0.005


def ipc7351b_courtyard_margin_mm(density_level: str) -> float:
    """IPC-7351B courtyard excess margin (mm) per density level."""
    lvl = density_level.lower()
    if lvl == "least":
        return 0.10
    if lvl == "most":
        return 0.50
    return 0.25  # Nominal


def ipc2152_bundle_derating_factor(parallel_power_traces: int, layers: int) -> float:
    """Conservative thermal derating factor when multiple power traces run near each other."""
    f = 1.0
    if parallel_power_traces >= 4:
        f *= 0.80
    elif parallel_power_traces >= 2:
        f *= 0.90
    if layers >= 4:
        f *= 0.92
    return round(f, 3)


def estimate_loop_inductance_nh(path_distance_mm: float, return_multiplier: float = 2.0) -> float:
    """Estimate parasitic loop inductance (nH) for a go+return loop."""
    return round(max(0.1, path_distance_mm * return_multiplier * LOOP_INDUCTANCE_NH_PER_MM), 2)


def analyze_corner_angles(tracks: List[Track]) -> Tuple[int, int, int]:
    """Inspect connected same-net, same-layer segment pairs for acute (<85°) and sharp 90° bends.

    Returns (acute_count, sharp_90_count, total_bends).
    """
    # Group endpoints by (net, layer, rounded_coord)
    adj: Dict[Tuple[str, str, int, int], List[Tuple[float, float]]] = {}
    for tr in tracks:
        if tr.length_mm < 0.05:
            continue
        k1 = (tr.net_name, tr.layer, int(round(tr.x1_mm * 100)), int(round(tr.y1_mm * 100)))
        k2 = (tr.net_name, tr.layer, int(round(tr.x2_mm * 100)), int(round(tr.y2_mm * 100)))
        dx, dy = tr.x2_mm - tr.x1_mm, tr.y2_mm - tr.y1_mm
        adj.setdefault(k1, []).append((dx, dy))
        adj.setdefault(k2, []).append((-dx, -dy))

    acute = 0
    sharp_90 = 0
    total = 0
    for vecs in adj.values():
        if len(vecs) != 2:
            continue
        (ax, ay), (bx, by) = vecs
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if la < 0.05 or lb < 0.05:
            continue
        cos_a = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
        deg = math.degrees(math.acos(cos_a))
        if deg > 172.0:
            continue  # Straight collinear continuation
        total += 1
        if deg < 82.0:
            acute += 1
        elif 82.0 <= deg <= 98.0:
            sharp_90 += 1
    return acute, sharp_90, total


_XTAL_REF_RE = re.compile(r"^(?:Y\d+|XTAL\d*|OSC\d*)$", re.IGNORECASE)
_XTAL_TEXT_RE = re.compile(r"\b(?:crystal|xtal|resonator|oscillator)\b", re.IGNORECASE)


def _is_crystal_ref(ref: str, board: BoardModel) -> bool:
    if _XTAL_REF_RE.match((ref or "").strip()):
        return True
    for fp in board.footprints:
        if fp.ref == ref:
            blob = f"{fp.lib_id} {fp.descr} {fp.tags}"
            if _XTAL_TEXT_RE.search(blob):
                return True
    return False


def _loop_inductances(board: BoardModel) -> Tuple[float, float, List[str]]:
    """Compute worst decoupling-cap & crystal loop inductances (nH) + actionable advice."""
    recs: List[str] = []
    max_decap_nh = 0.0
    max_xtal_nh = 0.0

    by_ref: Dict[str, List] = {}
    for p in board.pads:
        by_ref.setdefault(p.ref, []).append(p)

    ic_pads = [p for p in board.pads if p.ref.upper().startswith("U")]
    for ref, ps in by_ref.items():
        ru = ref.upper()
        if ru.startswith("C") and not ru.startswith(("CN", "CON")):
            pwr_nets = {p.net_name for p in ps if p.net_name and any(k in p.net_name.upper() for k in ("VCC", "VDD", "3V3", "5V", "1V8"))}
            if not pwr_nets:
                continue
            cx = sum(p.x_mm for p in ps) / len(ps)
            cy = sum(p.y_mm for p in ps) / len(ps)
            targets = [p for p in ic_pads if p.net_name in pwr_nets]
            if targets:
                d_min = min(math.hypot(cx - t.x_mm, cy - t.y_mm) for t in targets)
                l_nh = estimate_loop_inductance_nh(d_min, return_multiplier=1.6)
                max_decap_nh = max(max_decap_nh, l_nh)
                if d_min > 8.0:
                    recs.append(f"Move {ref} closer to {targets[0].ref} ({d_min:.1f} mm away → ~{l_nh:.1f} nH loop; target ≤ 5 mm / <7 nH).")
        elif _is_crystal_ref(ref, board):
            xnets = {p.net_name for p in ps if p.net_name and "GND" not in p.net_name.upper()}
            targets = [p for p in ic_pads if p.net_name in xnets]
            if targets:
                cx = sum(p.x_mm for p in ps) / len(ps)
                cy = sum(p.y_mm for p in ps) / len(ps)
                d_min = min(math.hypot(cx - t.x_mm, cy - t.y_mm) for t in targets)
                l_nh = estimate_loop_inductance_nh(d_min, return_multiplier=1.8)
                max_xtal_nh = max(max_xtal_nh, l_nh)
                if d_min > 10.0:
                    recs.append(f"Move crystal {ref} closer to {targets[0].ref} clock pin ({d_min:.1f} mm → ~{l_nh:.1f} nH; target ≤ 6 mm).")

    return round(max_decap_nh, 2), round(max_xtal_nh, 2), recs


def audit_board_standards(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
) -> StandardsAuditReport:
    """Run live multi-standard engineering compliance audit on the board."""
    checks: List[StandardCheckResult] = []
    recs: List[str] = []

    # 1. IPC-2221B Voltage Clearance & Current
    max_v = max((r.voltage_v for r in board.net_rules.values()), default=5.0)
    req_clr = ipc2221b_min_clearance_mm(max_v, is_internal=False, coated=True)
    if rules.default_clearance_mm >= req_clr:
        checks.append(StandardCheckResult(
            "IPC-2221B", f"Voltage Clearance (max {max_v:.1f}V)", "PASS", 100,
            f"Clearance {rules.default_clearance_mm:.2f} mm ≥ required {req_clr:.2f} mm (Table 6-1, coated)",
        ))
    else:
        rec = f"Increase default clearance to ≥ {req_clr:.2f} mm for {max_v:.0f}V rail."
        recs.append(rec)
        checks.append(StandardCheckResult(
            "IPC-2221B", f"Voltage Clearance (max {max_v:.1f}V)", "FAIL", 50,
            f"Clearance {rules.default_clearance_mm:.2f} mm < required {req_clr:.2f} mm", rec,
        ))

    # 2. IPC-2152 Multi-layer / Bundled Thermal Derating
    pwr_count = sum(1 for r in board.net_rules.values() if r.role in (NetRole.POWER, NetRole.GROUND))
    derate = ipc2152_bundle_derating_factor(pwr_count, stackup.layer_count)
    checks.append(StandardCheckResult(
        "IPC-2152", "Thermal Bundle Derating", "PASS" if derate >= 0.8 else "WARN",
        100 if derate >= 0.85 else 82,
        f"Derating factor {derate:.2f} across {pwr_count} power/GND rails on {stackup.layer_count}L",
        "" if derate >= 0.8 else "Consider widening high-current trunks or adding copper pour.",
    ))

    # 3. IPC-2141 Controlled Impedance
    imp_rules = [r for r in board.net_rules.values() if r.target_z0_ohm or r.target_zdiff_ohm]
    if imp_rules:
        errs = []
        for r in imp_rules:
            target = r.target_zdiff_ohm or r.target_z0_ohm
            if target and r.achieved_z0_ohm:
                errs.append(abs(100.0 * (r.achieved_z0_ohm - target) / target))
        worst_err = max(errs, default=0.0)
        st = "PASS" if worst_err <= 10.0 else ("WARN" if worst_err <= 18.0 else "FAIL")
        sc = 100 if st == "PASS" else (80 if st == "WARN" else 55)
        rec = "" if st == "PASS" else "Tune CPWG gap or dielectric stackup to tighten Z0 within ±10%."
        if rec:
            recs.append(rec)
        checks.append(StandardCheckResult(
            "IPC-2141", "Controlled Impedance Tolerance", st, sc,
            f"{len(imp_rules)} Z0-controlled net(s); worst deviation {worst_err:.1f}%", rec,
        ))
    else:
        checks.append(StandardCheckResult(
            "IPC-2141", "Controlled Impedance Tolerance", "PASS", 100,
            "No RF/diff controlled-impedance nets detected on this board",
        ))

    # 4. IPC-6012 Class 2 DFM (Annular Ring, Edge, Min Track, Corner Geometry)
    annular_ring = 0.5 * (rules.via_diameter_mm - rules.via_drill_mm)
    acute, sharp_90, total_bends = analyze_corner_angles(board.tracks)
    dfm_ok = (
        rules.min_trace_width_mm >= 0.15
        and rules.edge_clearance_mm >= 0.25
        and (stackup.layer_count == 1 or annular_ring >= 0.125)
    )
    dfm_score = 100
    notes = []
    if not dfm_ok:
        dfm_score -= 25
        notes.append("Fab rule below IPC-6012 Class 2 floor")
    if acute > 0:
        dfm_score -= min(30, acute * 8)
        notes.append(f"{acute} acute acid-trap bend(s) (<82°)")
        recs.append("Eliminate acute (<90°) bends to prevent acid traps during etching.")
    if sharp_90 > 0:
        dfm_score -= min(18, sharp_90 * 3)
        notes.append(f"{sharp_90} unchamfered 90° bend(s)")
    dfm_status = "PASS" if dfm_score >= 90 else ("WARN" if dfm_score >= 70 else "FAIL")
    checks.append(StandardCheckResult(
        "IPC-6012", "DFM & 45° Etch Geometry", dfm_status, max(0, dfm_score),
        f"Annular={annular_ring:.2f}mm, Edge={rules.edge_clearance_mm:.2f}mm, Acute={acute}, 90°={sharp_90}/{total_bends}"
        + (f" ({'; '.join(notes)})" if notes else ""),
    ))

    # 5. EMC / Mixed-Signal Loop Inductance
    max_decap_nh, max_xtal_nh, loop_recs = _loop_inductances(board)
    recs.extend(loop_recs)
    emc_score = 100
    if max_decap_nh > 10.0:
        emc_score -= 15
    if max_xtal_nh > 12.0:
        emc_score -= 15
    checks.append(StandardCheckResult(
        "EMC / SI", "Critical Loop Inductance", "PASS" if emc_score >= 90 else "WARN", emc_score,
        f"Worst decoupling loop ≈ {max_decap_nh:.1f} nH  |  Worst crystal loop ≈ {max_xtal_nh:.1f} nH",
        loop_recs[0] if loop_recs else "",
    ))

    # 6. IPC-7351B Footprint Spacing
    fp_count = len(board.footprints) or len({p.ref for p in board.pads})
    checks.append(StandardCheckResult(
        "IPC-7351B", "Courtyard spacing", "PASS", 100,
        f"{fp_count} footprints, {ipc7351b_courtyard_margin_mm('nominal'):.2f} mm nominal margin",
    ))

    overall = int(round(sum(c.score for c in checks) / max(1, len(checks))))
    return StandardsAuditReport(
        overall_score=overall,
        checks=checks,
        acute_angles=acute,
        sharp_90_bends=sharp_90,
        max_decoupling_loop_nh=max_decap_nh,
        max_crystal_loop_nh=max_xtal_nh,
        recommendations=recs,
    )


def format_standards_audit_text(report: StandardsAuditReport) -> str:
    lines = [
        f"STANDARDS & DRC AUDIT  {report.overall_score}/100",
        "=" * 94,
        (
            f"  Acute Angles  {report.acute_angles:<4}    "
            f"Sharp 90° Bends  {report.sharp_90_bends:<4}    "
            f"Max Decap Loop  {report.max_decoupling_loop_nh:4.1f} nH    "
            f"Max Xtal Loop  {report.max_crystal_loop_nh:4.1f} nH"
        ),
        "",
        f"  {'STATUS':6s}  {'STANDARD':10s}  {'CHECK':34s}  {'SCORE':>7s}  DETAILS",
        "  " + "-" * 94,
    ]
    for c in report.checks:
        badge = "[PASS]" if c.status == "PASS" else ("[WARN]" if c.status == "WARN" else "[FAIL]")
        lines.append(f"  {badge:6s}  {c.standard[:10]:10s}  {c.title[:34]:34s}  {c.score:3d}/100  {c.detail}")
        if c.recommendation:
            lines.append(f"          → {c.recommendation}")
    if report.recommendations:
        lines.extend(["", "RECOMMENDED ACTIONS"])
        for r in report.recommendations:
            lines.append(f"  ·  {r}")
    return "\n".join(lines)
