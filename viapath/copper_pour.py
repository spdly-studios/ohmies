"""Automatic GND/Power copper pour zone generator & polygon helpers for ViaPath."""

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
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / max(1e-12, (yj - yi)) + xi):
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


def generate_copper_pours(
    board: BoardModel,
    stackup: Stackup,
    edge_inset_mm: float = 0.40,
    clearance_mm: float = 0.30,
    min_thickness_mm: float = 0.25,
) -> CopperPourStats:
    """Generate clean GND/Power copper pour zones tailored to 1L-4L stackups.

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
    ix0, iy0 = x0 + edge_inset_mm, y0 + edge_inset_mm
    ix1, iy1 = x1 - edge_inset_mm, y1 - edge_inset_mm
    if ix1 <= ix0 + 1.0 or iy1 <= iy0 + 1.0:
        return CopperPourStats()

    rect_pts = [(round(ix0, 3), round(iy0, 3)), (round(ix1, 3), round(iy0, 3)),
                (round(ix1, 3), round(iy1, 3)), (round(ix0, 3), round(iy1, 3))]

    pours: List[CopperPourZone] = []
    n = stackup.layer_count
    if n <= 1:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            name="ViaPath_GND_F.Cu",
        ))
    elif n == 2:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=1, name="ViaPath_GND_B.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="ViaPath_GND_F.Cu",
        ))
    elif n == 3:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="In1.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=2, name="ViaPath_GND_In1.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=1, name="ViaPath_GND_B.Cu",
        ))
    else:
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="In1.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=3, name="ViaPath_GND_In1.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=pwr_net or gnd_net, layer="In2.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=2, name=f"ViaPath_{'PWR' if pwr_net else 'GND'}_In2.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="F.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="ViaPath_GND_F.Cu",
        ))
        pours.append(CopperPourZone(
            net_name=gnd_net, layer="B.Cu", points_mm=rect_pts,
            clearance_mm=clearance_mm, min_thickness_mm=min_thickness_mm,
            priority=0, name="ViaPath_GND_B.Cu",
        ))

    board.copper_pours = pours
    return CopperPourStats(
        zones_created=len(pours),
        layers_poured=[p.layer for p in pours],
        pours=pours,
    )
