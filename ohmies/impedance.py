# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Accurate PCB transmission-line impedance calculators and inverse width solvers.

Supports:
- Microstrip (Hammerstad-Jensen with thickness correction)
- Symmetric Stripline (Wadell / IPC-2141)
- Coplanar Waveguide with Ground (CPWG / CBCPW via exact elliptic integrals)
- Edge-coupled differential microstrip, stripline, and CPWG
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from scipy.optimize import brentq
from scipy.special import ellipk

from .models import Stackup, TraceTopology

SPEED_OF_LIGHT_MM_PS = 0.299792458  # mm / ps
ETA_0 = 119.9169832 * math.pi  # free-space wave impedance (~376.73 ohm)


@dataclass
class ImpedanceResult:
    z0_ohm: float
    er_eff: float
    delay_ps_per_mm: float
    velocity_mm_per_ps: float
    topology: str
    width_mm: float
    gap_mm: float = 0.0
    is_differential: bool = False


def _ellipk_ratio(k: float) -> float:
    """Compute K(k) / K'(k) with numerical stability for 0 < k < 1."""
    k = max(1e-7, min(1.0 - 1e-7, k))
    m = k * k
    mp = 1.0 - m
    return float(ellipk(m) / ellipk(mp))


def microstrip_z0(
    w_mm: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
    with_soldermask: bool = False,
    sm_er: float = 3.8,
    sm_t_mm: float = 0.02,
) -> ImpedanceResult:
    """Hammerstad-Jensen microstrip impedance with finite conductor thickness."""
    w = max(1e-4, w_mm)
    h = max(1e-4, h_mm)
    t = max(0.0, t_mm)

    # Effective width accounting for copper thickness
    if t > 0:
        dw = (t / math.pi) * math.log(1.0 + (4.0 * math.e) / (t / h * (1.0 / math.tanh(math.sqrt(6.517 * w / h))) ** 2))
        we = w + 0.5 * dw * (1.0 + 1.0 / math.cosh(math.sqrt(er - 1.0)))
    else:
        we = w

    u = we / h
    # Hammerstad-Jensen effective permittivity
    a = 1.0 + (1.0 / 49.0) * math.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) + (1.0 / 18.7) * math.log(1.0 + (u / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u) ** (-a * b)

    # Optional solder mask coating adjustment
    if with_soldermask and sm_t_mm > 0:
        er_eff = er_eff + (sm_er - 1.0) * 0.08 * min(1.0, sm_t_mm / max(0.02, h * 0.1))

    # Free-space characteristic impedance
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    z0_air = (ETA_0 / (2.0 * math.pi)) * math.log(f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2))
    z0 = z0_air / math.sqrt(er_eff)

    vp = SPEED_OF_LIGHT_MM_PS / math.sqrt(er_eff)
    return ImpedanceResult(
        z0_ohm=z0,
        er_eff=er_eff,
        delay_ps_per_mm=1.0 / vp,
        velocity_mm_per_ps=vp,
        topology=TraceTopology.MICROSTRIP.value,
        width_mm=w,
    )


def stripline_z0(
    w_mm: float,
    b_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    """Symmetric stripline impedance (total plane-to-plane spacing b_mm)."""
    w = max(1e-4, w_mm)
    b = max(t_mm + 1e-3, b_mm)
    t = max(0.0, t_mm)

    # Wadell / IPC-2141 effective width
    w_eff = w
    if w / (b - t) < 0.35:
        w_eff = w - ((0.35 - w / (b - t)) ** 2) * (b - t)

    z0 = (60.0 / math.sqrt(er)) * math.log((4.0 * b) / (0.67 * math.pi * (0.8 * w_eff + t)))
    z0 = max(1.0, z0)
    vp = SPEED_OF_LIGHT_MM_PS / math.sqrt(er)
    return ImpedanceResult(
        z0_ohm=z0,
        er_eff=er,
        delay_ps_per_mm=1.0 / vp,
        velocity_mm_per_ps=vp,
        topology=TraceTopology.STRIPLINE.value,
        width_mm=w,
    )


def cpwg_z0(
    w_mm: float,
    gap_mm: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    """Conductor-backed Coplanar Waveguide (CPWG) using exact elliptic integrals.

    When ground plane is far (e.g., 1-layer board with FR-4 thickness h=1.6mm),
    smoothly models coplanar waveguide impedance controlled by (w, gap).
    """
    w = max(1e-4, w_mm)
    s = max(1e-4, gap_mm)
    h = max(1e-4, h_mm)
    t = max(0.0, t_mm)

    # Slight effective width thickening from finite copper
    w_eff = w + (t * 0.45 if t > 0 else 0.0)
    s_eff = max(1e-4, s - (t * 0.45 if t > 0 else 0.0))

    a = w_eff
    b = w_eff + 2.0 * s_eff

    k0 = a / b
    k1 = math.tanh(math.pi * a / (4.0 * h)) / math.tanh(math.pi * b / (4.0 * h))

    r0 = _ellipk_ratio(k0)
    r1 = _ellipk_ratio(k1)

    denom = r0 + r1
    er_eff = (1.0 + er * r1 / max(1e-9, r0)) / (1.0 + r1 / max(1e-9, r0))
    z0 = (60.0 * math.pi / math.sqrt(er_eff)) / max(1e-9, denom)

    vp = SPEED_OF_LIGHT_MM_PS / math.sqrt(er_eff)
    return ImpedanceResult(
        z0_ohm=z0,
        er_eff=er_eff,
        delay_ps_per_mm=1.0 / vp,
        velocity_mm_per_ps=vp,
        topology=TraceTopology.CPWG.value,
        width_mm=w,
        gap_mm=s,
    )


def diff_microstrip_z0(
    w_mm: float,
    gap_mm: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    """Edge-coupled differential microstrip impedance (IPC-2141 / Waddell approx)."""
    single = microstrip_z0(w_mm, h_mm, t_mm=t_mm, er=er)
    s = max(1e-4, gap_mm)
    h = max(1e-4, h_mm)
    coupling = 0.48 * math.exp(-0.96 * (s / h))
    z_diff = 2.0 * single.z0_ohm * (1.0 - coupling)
    # Odd mode sees slightly lower er_eff
    er_eff_odd = single.er_eff * (1.0 - 0.06 * math.exp(-s / h))
    vp = SPEED_OF_LIGHT_MM_PS / math.sqrt(er_eff_odd)
    return ImpedanceResult(
        z0_ohm=z_diff,
        er_eff=er_eff_odd,
        delay_ps_per_mm=1.0 / vp,
        velocity_mm_per_ps=vp,
        topology=TraceTopology.DIFF_MICROSTRIP.value,
        width_mm=w_mm,
        gap_mm=s,
        is_differential=True,
    )


def diff_stripline_z0(
    w_mm: float,
    gap_mm: float,
    b_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    """Edge-coupled symmetric differential stripline impedance."""
    single = stripline_z0(w_mm, b_mm, t_mm=t_mm, er=er)
    s = max(1e-4, gap_mm)
    b = max(1e-4, b_mm)
    coupling = 0.347 * math.exp(-2.9 * (s / b))
    z_diff = 2.0 * single.z0_ohm * (1.0 - coupling)
    vp = SPEED_OF_LIGHT_MM_PS / math.sqrt(er)
    return ImpedanceResult(
        z0_ohm=z_diff,
        er_eff=er,
        delay_ps_per_mm=1.0 / vp,
        velocity_mm_per_ps=vp,
        topology=TraceTopology.DIFF_STRIPLINE.value,
        width_mm=w_mm,
        gap_mm=s,
        is_differential=True,
    )


def diff_cpwg_z0(
    w_mm: float,
    gap_mm: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    """Edge-coupled differential CPWG impedance approximation."""
    single = cpwg_z0(w_mm, gap_mm * 1.25, h_mm, t_mm=t_mm, er=er)
    s = max(1e-4, gap_mm)
    w = max(1e-4, w_mm)
    coupling = 0.42 * math.exp(-1.1 * (s / max(0.08, w + 0.5 * h_mm)))
    z_diff = 2.0 * single.z0_ohm * (1.0 - coupling)
    return ImpedanceResult(
        z0_ohm=z_diff,
        er_eff=single.er_eff,
        delay_ps_per_mm=single.delay_ps_per_mm,
        velocity_mm_per_ps=single.velocity_mm_per_ps,
        topology=TraceTopology.DIFF_CPWG.value,
        width_mm=w_mm,
        gap_mm=s,
        is_differential=True,
    )


def compute_impedance(
    topology: TraceTopology | str,
    width_mm: float,
    h_mm: float,
    gap_mm: float = 0.20,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> ImpedanceResult:
    topo = topology.value if isinstance(topology, TraceTopology) else str(topology)
    if topo == TraceTopology.STRIPLINE.value:
        return stripline_z0(width_mm, 2.0 * h_mm + t_mm, t_mm=t_mm, er=er)
    if topo == TraceTopology.CPWG.value:
        return cpwg_z0(width_mm, gap_mm, h_mm, t_mm=t_mm, er=er)
    if topo == TraceTopology.DIFF_MICROSTRIP.value:
        return diff_microstrip_z0(width_mm, gap_mm, h_mm, t_mm=t_mm, er=er)
    if topo == TraceTopology.DIFF_STRIPLINE.value:
        return diff_stripline_z0(width_mm, gap_mm, 2.0 * h_mm + t_mm, t_mm=t_mm, er=er)
    if topo == TraceTopology.DIFF_CPWG.value:
        return diff_cpwg_z0(width_mm, gap_mm, h_mm, t_mm=t_mm, er=er)
    return microstrip_z0(width_mm, h_mm, t_mm=t_mm, er=er)


def solve_trace_width(
    target_z_ohm: float,
    topology: TraceTopology | str,
    h_mm: float,
    gap_mm: float = 0.20,
    t_mm: float = 0.035,
    er: float = 4.4,
    min_width_mm: float = 0.12,
    max_width_mm: float = 5.0,
) -> ImpedanceResult:
    """Solve for trace width (mm) that achieves target Z0 or Zdiff."""
    def objective(w: float) -> float:
        return compute_impedance(topology, w, h_mm, gap_mm=gap_mm, t_mm=t_mm, er=er).z0_ohm - target_z_ohm

    f_lo = objective(min_width_mm)
    f_hi = objective(max_width_mm)

    # Higher width -> lower impedance, so normally f_lo > 0 > f_hi
    if f_lo <= 0:
        w_best = min_width_mm
    elif f_hi >= 0:
        w_best = max_width_mm
    else:
        w_best = float(brentq(objective, min_width_mm, max_width_mm, xtol=1e-4, maxiter=80))

    return compute_impedance(topology, round(w_best, 4), h_mm, gap_mm=gap_mm, t_mm=t_mm, er=er)


def recommended_width_for_stackup(
    stackup: Stackup,
    layer_idx: int,
    target_z_ohm: float,
    is_differential: bool = False,
    gap_mm: float = 0.20,
    min_width_mm: float = 0.15,
    max_width_mm: float = 1.5,
) -> ImpedanceResult:
    """Compute recommended trace width and topology for a specific stackup layer."""
    layer_idx = max(0, min(stackup.layer_count - 1, layer_idx))
    layer = stackup.layers[layer_idx]
    h_mm, topo_hint, er = stackup.reference_height_for_layer(layer_idx)

    if is_differential:
        if topo_hint == TraceTopology.STRIPLINE.value:
            topo = TraceTopology.DIFF_STRIPLINE
        elif topo_hint == TraceTopology.CPWG.value:
            topo = TraceTopology.DIFF_CPWG
        else:
            topo = TraceTopology.DIFF_MICROSTRIP
    else:
        if topo_hint == TraceTopology.STRIPLINE.value:
            topo = TraceTopology.STRIPLINE
        elif topo_hint == TraceTopology.CPWG.value:
            topo = TraceTopology.CPWG
        else:
            topo = TraceTopology.MICROSTRIP

    return solve_trace_width(
        target_z_ohm=target_z_ohm,
        topology=topo,
        h_mm=h_mm,
        gap_mm=gap_mm,
        t_mm=layer.thickness_mm,
        er=er,
        min_width_mm=min_width_mm,
        max_width_mm=max_width_mm,
    )


def impedance_preset_targets() -> dict[str, tuple[float, bool]]:
    """Named target impedance presets: name -> (ohms, is_differential)."""
    return {
        "50Ω Single-Ended (RF / CLK / GPIO)": (50.0, False),
        "75Ω Single-Ended (Video / Coax)": (75.0, False),
        "90Ω Differential (USB 2.0/3.x)": (90.0, True),
        "100Ω Differential (Ethernet / LVDS / PCIe)": (100.0, True),
        "120Ω Differential (RS-485 / CAN)": (120.0, True),
    }


def propagation_delay_ps(length_mm: float, er_eff: float) -> float:
    return length_mm * math.sqrt(max(1.0, er_eff)) / SPEED_OF_LIGHT_MM_PS
