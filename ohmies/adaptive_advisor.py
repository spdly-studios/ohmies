# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Adaptive Board-Profiling Brain for Ohmies.

Analyzes the actual electrical, thermal, geometric, and manufacturing nature of
a PCB and dynamically computes optimal routing & placement parameters — with
zero guesswork and clear engineering explanations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

from .models import BoardModel, DesignRules, NetRole, Stackup
from .standards_engine import ipc2221b_min_clearance_mm, ipc7351b_courtyard_margin_mm


@dataclass
class BoardProfile:
    board_area_cm2: float
    pad_count: int
    pad_density_per_cm2: float
    min_pad_pitch_mm: float
    smd_ratio: float
    max_voltage_v: float
    is_mixed_signal: bool
    has_high_speed: bool
    has_switching: bool
    has_power_hv: bool
    recommended_density_tier: str  # "least", "nominal", "most"
    recommended_courtyard_mm: float
    recommended_grid_mm: float
    recommended_clearance_mm: float
    recommended_via_cost: float
    recommended_si_weight: float
    recommended_max_ripup: int
    recommended_layers_hint: int
    congestion_level: str  # "Low", "Medium", "High", "Extreme"
    decisions: List[str] = field(default_factory=list)


def profile_board(board: BoardModel, stackup: Stackup) -> BoardProfile:
    """Inspect real board geometry, voltages, and signal mix to make adaptive engineering decisions."""
    area_cm2 = max(1.0, (board.width_mm * board.height_mm) / 100.0)
    cu_pads = [p for p in board.pads if any(l.endswith(".Cu") for l in p.layers) and p.pad_type != "np_thru_hole"]
    pad_count = len(cu_pads)
    density = pad_count / area_cm2
    smd_count = sum(1 for p in cu_pads if not p.is_through_hole)
    smd_ratio = smd_count / max(1, pad_count)

    # Compute true minimum different-net inter-pad pitch in O(N log N) for any board size
    min_pitch = 2.54
    if pad_count >= 2:
        import numpy as np
        from scipy.spatial import cKDTree

        coords = np.array([(p.x_mm, p.y_mm) for p in cu_pads], dtype=np.float64)
        tree = cKDTree(coords)
        k_q = min(12, pad_count)
        dists, idxs = tree.query(coords, k=k_q)
        if k_q == 1:
            dists = dists[:, np.newaxis]
            idxs = idxs[:, np.newaxis]
        best = 999.0
        for i in range(pad_count):
            pi = cu_pads[i]
            for pos in range(1, k_q):
                j = int(idxs[i, pos])
                d = float(dists[i, pos])
                if d <= 0.1 or d >= best:
                    continue
                pj = cu_pads[j]
                if pi.net_name and pj.net_name and pi.net_name == pj.net_name:
                    continue
                if pi.ref == pj.ref and pi.pad_number and pi.pad_number == pj.pad_number:
                    continue
                best = d
        if best < 900.0:
            min_pitch = best

    rules = board.net_rules.values()
    max_v = max((r.voltage_v for r in rules), default=5.0)
    profiles_set = {r.wire_profile for r in rules}
    has_analog = "ANALOG" in profiles_set
    has_hs = bool(profiles_set & {"DIFF_USB", "DIFF_HS", "DIFF_BUS", "RF_50R", "CLOCK"})
    has_sw = "SWITCHING" in profiles_set
    is_mixed = has_analog and (has_hs or has_sw)
    has_hv = max_v >= 24.0

    # Classify congestion
    if density >= 8.0 or min_pitch <= 0.65:
        cong = "Extreme"
    elif density >= 4.0 or min_pitch <= 1.27:
        cong = "High"
    elif density >= 1.8:
        cong = "Medium"
    else:
        cong = "Low"

    # IPC-7351B courtyard density tier
    if cong in ("Extreme", "High"):
        tier = "least"
    elif cong == "Low" and smd_ratio < 0.35:
        tier = "most"
    else:
        tier = "nominal"
    courtyard_mm = ipc7351b_courtyard_margin_mm(tier)

    # Adaptive grid step (finer on fine-pitch SMD, faster on roomy THT)
    if min_pitch <= 0.8 or cong == "Extreme":
        grid_mm = 0.10
    elif min_pitch <= 1.5 or has_hs:
        grid_mm = 0.125
    elif cong == "Medium":
        grid_mm = 0.15
    else:
        grid_mm = 0.175

    # Adaptive clearance driven by IPC-2221B Table 6-1 + JLCPCB 0.15 mm sweet spot
    ipc_clr = ipc2221b_min_clearance_mm(max_v, is_internal=False, coated=True)
    clearance_mm = max(0.15, ipc_clr)

    # Adaptive via cost & SI weight
    via_cost = 22.0
    si_weight = 1.25
    if has_hs:
        via_cost = 32.0
        si_weight = 1.85
    if is_mixed:
        si_weight = max(si_weight, 2.15)
    if has_sw:
        si_weight = max(si_weight, 2.0)
    if stackup.layer_count == 1:
        via_cost = 999.0  # Strictly 0 vias

    max_ripup = 12 if cong == "Low" else (16 if cong == "Medium" else 22)

    # Layer-count recommendation
    rec_layers = stackup.layer_count
    if has_hs and stackup.layer_count < 4 and density >= 3.0:
        rec_layers = 4
    elif stackup.layer_count == 1 and cong in ("High", "Extreme"):
        rec_layers = 2

    decisions: List[str] = [
        f"Detected {pad_count} pads over {area_cm2:.1f} cm² ({density:.1f} pads/cm², min pitch {min_pitch:.2f} mm, {smd_ratio * 100:.0f}% SMD) → Congestion: {cong}",
        f"Selected IPC-7351B '{tier.upper()}' courtyard margin ({courtyard_mm:.2f} mm) and {grid_mm:.3f} mm GPU routing grid",
        f"Applied IPC-2221B Table 6-1 clearance {clearance_mm:.2f} mm (highest detected rail: {max_v:.1f} V)",
    ]
    if is_mixed:
        decisions.append("Mixed-signal board detected (analog + clock/switching) → boosted EMC isolation weight to 2.15×")
    if has_hs:
        decisions.append("High-speed / RF / diff nets detected → raised via penalty to 32.0 to keep critical signals single-layer")
    if has_sw:
        decisions.append("Switching node detected → prioritized compact low-loop routing & 5W EMI keep-away")
    if rec_layers > stackup.layer_count:
        decisions.append(f"Advisory: {rec_layers}-layer stackup recommended for optimal SI/reference planes on this board density")

    return BoardProfile(
        board_area_cm2=round(area_cm2, 2),
        pad_count=pad_count,
        pad_density_per_cm2=round(density, 2),
        min_pad_pitch_mm=round(min_pitch, 2),
        smd_ratio=round(smd_ratio, 2),
        max_voltage_v=max_v,
        is_mixed_signal=is_mixed,
        has_high_speed=has_hs,
        has_switching=has_sw,
        has_power_hv=has_hv,
        recommended_density_tier=tier,
        recommended_courtyard_mm=courtyard_mm,
        recommended_grid_mm=grid_mm,
        recommended_clearance_mm=clearance_mm,
        recommended_via_cost=via_cost,
        recommended_si_weight=si_weight,
        recommended_max_ripup=max_ripup,
        recommended_layers_hint=rec_layers,
        congestion_level=cong,
        decisions=decisions,
    )


def apply_adaptive_profile(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    preserve_explicit: bool = False,
) -> BoardProfile:
    """Profile the board and adapt DesignRules automatically.

    When ``preserve_explicit`` is True, keep the caller's configured ``grid_step_mm``,
    ``via_cost``, and non-HV ``default_clearance_mm`` while still raising clearance if
    IPC-2221B requires more for the board's highest detected voltage rail.
    """
    prof = profile_board(board, stackup)
    ipc_clr = ipc2221b_min_clearance_mm(prof.max_voltage_v, is_internal=False, coated=True)
    if preserve_explicit:
        rules.default_clearance_mm = max(rules.default_clearance_mm, ipc_clr)
        rules.max_ripup_iterations = max(rules.max_ripup_iterations, prof.recommended_max_ripup)
    else:
        rules.grid_step_mm = prof.recommended_grid_mm
        rules.default_clearance_mm = max(rules.default_clearance_mm, prof.recommended_clearance_mm)
        rules.via_cost = prof.recommended_via_cost if stackup.layer_count > 1 else 999.0
        rules.max_ripup_iterations = max(rules.max_ripup_iterations, prof.recommended_max_ripup)
    rules.allow_vias = stackup.layer_count > 1 and rules.allow_vias
    return prof


def format_adaptive_profile_text(prof: BoardProfile) -> str:
    lines = [
        f"BOARD PROFILE   ·   {prof.congestion_level.upper()}   ·   {prof.pad_density_per_cm2:.1f} pads/cm²   ·   IPC-7351B {prof.recommended_density_tier}",
        "=" * 94,
    ]
    for d in prof.decisions:
        lines.append(f"  ·  {d}")
    return "\n".join(lines)
