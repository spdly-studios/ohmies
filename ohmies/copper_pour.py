# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Automatic GND/Power copper pour zone generator & polygon helpers for Ohmies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .models import BoardModel, CopperPourZone, Stackup


def point_in_polygon(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)):
            dy = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
            if x < (xj - xi) * (y - yi) / dy + xi:
                inside = not inside
        j = i
    return inside


def rasterize_polygon_mask(
    poly: List[Tuple[float, float]],
    x0_origin: float,
    y0_origin: float,
    step: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Fast vectorized polygon rasterization returning bool mask (ny, nx)."""
    mask = np.zeros((ny, nx), dtype=bool)
    if len(poly) < 3:
        return mask
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    gx0 = max(0, int(np.floor((min(xs) - x0_origin) / step)))
    gx1 = min(nx - 1, int(np.ceil((max(xs) - x0_origin) / step)))
    gy0 = max(0, int(np.floor((min(ys) - y0_origin) / step)))
    gy1 = min(ny - 1, int(np.ceil((max(ys) - y0_origin) / step)))
    if gx1 < gx0 or gy1 < gy0:
        return mask

    px = x0_origin + np.arange(gx0, gx1 + 1, dtype=np.float32) * step
    py = y0_origin + np.arange(gy0, gy1 + 1, dtype=np.float32) * step
    xx, yy = np.meshgrid(px, py)
    inside = np.zeros_like(xx, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = (yi > yy) != (yj > yy)
        dy = (yj - yi) if abs(yj - yi) > 1e-9 else 1e-9
        cross_x = (xj - xi) * (yy - yi) / dy + xi
        inside ^= cond & (xx < cross_x)
        j = i
    mask[gy0 : gy1 + 1, gx0 : gx1 + 1] = inside
    return mask


def _find_net_name(board: BoardModel, candidates: Tuple[str, ...]) -> Optional[str]:
    names = list(board.nets.keys()) or sorted({p.net_name for p in board.pads if p.net_name})
    lookup = {n.upper(): n for n in names if n}
    for cand in candidates:
        if cand.upper() in lookup:
            return lookup[cand.upper()]
    for n in names:
        nu = n.upper()
        if any(c.upper() in nu for c in candidates):
            return n
    return None


@dataclass
class CopperPourStats:
    zones_created: int = 0
    layers_poured: List[str] = field(default_factory=list)
    pours: List[CopperPourZone] = field(default_factory=list)


def _inset_polygon(poly: List[Tuple[float, float]], inset_mm: float) -> List[Tuple[float, float]]:
    """Compute a true perpendicular inward-offset polygon (miter-clamped) for any board outline."""
    if len(poly) < 3:
        return poly
    n = len(poly)
    # Signed area determines winding (KiCad Y-down: positive area => CW visually, interior is to the LEFT of edge)
    area2 = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    sign = 1.0 if area2 >= 0 else -1.0

    import math
    # Compute inward offset lines for every edge
    offset_lines: List[Tuple[float, float, float, float]] = []
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        ux, uy = dx / length, dy / length
        # Inward unit normal
        nx, ny = -uy * sign, ux * sign
        offset_lines.append((x1 + nx * inset_mm, y1 + ny * inset_mm, ux, uy))

    m = len(offset_lines)
    if m < 3:
        return poly

    cx = sum(p[0] for p in poly) / n
    cy = sum(p[1] for p in poly) / n
    out: List[Tuple[float, float]] = []
    for i in range(m):
        p1x, p1y, u1x, u1y = offset_lines[i - 1]
        p2x, p2y, u2x, u2y = offset_lines[i]
        denom = u1x * u2y - u1y * u2x
        if abs(denom) < 1e-6:
            # Nearly parallel edges — use offset vertex directly
            ix, iy = p2x, p2y
        else:
            t = ((p2x - p1x) * u2y - (p2y - p1y) * u2x) / denom
            ix, iy = p1x + u1x * t, p1y + u1y * t
            # Clamp extreme miter spikes on very acute corners
            orig_x, orig_y = poly[i % n]
            if math.hypot(ix - orig_x, iy - orig_y) > inset_mm * 4.0:
                dx, dy = cx - orig_x, cy - orig_y
                d = max(1e-6, math.hypot(dx, dy))
                ix, iy = orig_x + dx * (inset_mm / d), orig_y + dy * (inset_mm / d)
        out.append((round(ix, 3), round(iy, 3)))
    return out


def generate_copper_pours(
    board: BoardModel,
    stackup: Stackup,
    edge_inset_mm: float = 0.50,
    clearance_mm: float = 0.30,
    min_thickness_mm: float = 0.25,
) -> CopperPourStats:
    """Generate clean JLCPCB-safe GND/Power copper pour zones tailored to 1L-4L stackups.

    - 1L: GND pour on F.Cu
    - 2L: GND pour on B.Cu (primary return plane) and F.Cu
    - 3L: GND plane on In1.Cu, GND pour on B.Cu
    - 4L: GND plane on In1.Cu, primary power rail on In2.Cu (GND fallback), GND on F.Cu/B.Cu
    KiCad automatically subtracts all `keepout_copper` rule areas when filling!
    """
    gnd_net = _find_net_name(board, ("GND", "DGND", "AGND", "PGND", "VSS", "0V"))
    pwr_net = _find_net_name(board, ("+3V3", "3V3", "3.3V", "+5V", "5V", "VCC", "VDD"))
    if not gnd_net:
        return CopperPourStats()

    x0, y0, x1, y1 = board.bounds()
    if (x1 - x0) <= 2.0 * edge_inset_mm + 1.0 or (y1 - y0) <= 2.0 * edge_inset_mm + 1.0:
        return CopperPourStats()

    outline_pts = board.outline_polygon()
    rect_pts = _inset_polygon(outline_pts, edge_inset_mm)

    pours: List[CopperPourZone] = []
    n = stackup.layer_count
    if n <= 1:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            name="Ohmies_GND_F.Cu",
        ))
    elif n == 2:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=1, name="Ohmies_GND_B.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="Ohmies_GND_F.Cu",
        ))
    elif n == 3:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="In1.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=2, name="Ohmies_GND_In1.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=1, name="Ohmies_GND_B.Cu",
        ))
    else:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="In1.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=3, name="Ohmies_GND_In1.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=pwr_net or gnd_net, layer="In2.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=2, name=f"Ohmies_{'PWR' if pwr_net else 'GND'}_In2.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="Ohmies_GND_F.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="Ohmies_GND_B.Cu",
        ))

    board.copper_pours = pours
    return CopperPourStats(
        zones_created=len(pours),
        layers_poured=[p.layer for p in pours],
        pours=pours,
    )
