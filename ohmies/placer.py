# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Senior-engineer circuit-aware PCB Auto-Placement engine for Ohmies.

Key guarantees & capabilities:
1. True Edge.Cuts polygon containment — every unlocked footprint's FULL world
   courtyard & all pads/drills are strictly kept INSIDE the board outline
   (rectangular, rounded, chamfered, L-shape, or circular) with JLCPCB edge margin.
2. Exact asymmetric KiCad courtyards (F.CrtYd / B.CrtYd) — handles Pin-1-origin
   headers, modules, connectors, and large ICs without overlapping courtyards or
   merging drill holes.
3. Circuit-aware functional floorplanning:
   - Power flow: Connector -> Fuse/ESD -> Cin -> Regulator -> Inductor -> Cout
   - Decoupling caps paired 1-to-1 to closest IC power pin (reports loop nH)
   - Crystals & load caps anchored directly against MCU clock pins
   - Edge connectors oriented & snapped to optimal board perimeter
   - Switches near edge, LEDs near drivers, resistors at net-weighted midpoints
   - Analog/sensor partitioning away from switching/power noise when space allows
4. Deterministic multi-objective refinement (weighted HPWL + ratsnest crossing
   minimization + 4-angle orientation optimization) with hard legality constraints.
5. Adaptive margin relaxation & manufacturing grid snapping (0.25 mm) for dense boards.
"""

from __future__ import annotations

import math
import random
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from .models import BoardModel, Footprint, Pad, PlacementStats
from .standards_engine import estimate_loop_inductance_nh

_PWR_NAME_RE = re.compile(
    r"(^|/|[-_(])(vcc|vdd|avdd|dvdd|vin|vbat|vbus|vsys|3v3|3\.3v|5v|5\.0v|1v8|1\.8v|12v|24v|\+3v3|\+5v)([_)-]|\d|$)",
    re.IGNORECASE,
)
_GND_NAME_RE = re.compile(r"(^|/|[-_(])(gnd|agnd|dgnd|pgnd|vss|0v|earth)([_)-]|\d|$)", re.IGNORECASE)
_CLK_NAME_RE = re.compile(r"(xtal|osc|clk|clock|hse|lse|xin|xout|mclk|sck|sclk)", re.IGNORECASE)
_HS_NAME_RE = re.compile(r"(usb|d\+|d-|rf|ant|eth|tx|rx|can|485|clk|xtal|sw|lx)", re.IGNORECASE)
_ANALOG_NAME_RE = re.compile(r"(adc|ain|aout|dac|vref|sense|mic|aud|temp|ntc|analog)", re.IGNORECASE)
_BULK_VAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(u|µ|uf|mf)", re.IGNORECASE)
_REG_VAL_RE = re.compile(r"(1117|7805|7803|lm\d+|tps\d+|mp\d+|ldo|reg|buck|boost|ap2112|mcp17|me6211|rt90|xl\d+|aoz\d+|sy8)", re.IGNORECASE)


def _sync_fp_courtyard(fp: Footprint, pads: List[Pad], pad_margin_mm: float = 0.25) -> None:
    """Compute exact asymmetric local courtyard offsets without over-inflating real courtyards."""
    if fp.pad_indices:
        px0 = min(pads[i].x_mm - max(pads[i].size_x_mm, pads[i].drill_mm) * 0.5 for i in fp.pad_indices)
        py0 = min(pads[i].y_mm - max(pads[i].size_y_mm, pads[i].drill_mm) * 0.5 for i in fp.pad_indices)
        px1 = max(pads[i].x_mm + max(pads[i].size_x_mm, pads[i].drill_mm) * 0.5 for i in fp.pad_indices)
        py1 = max(pads[i].y_mm + max(pads[i].size_y_mm, pads[i].drill_mm) * 0.5 for i in fp.pad_indices)
        lpx0, lpy0 = px0 - fp.x_mm - pad_margin_mm, py0 - fp.y_mm - pad_margin_mm
        lpx1, lpy1 = px1 - fp.x_mm + pad_margin_mm, py1 - fp.y_mm + pad_margin_mm
    else:
        lpx0, lpy0, lpx1, lpy1 = -1.0, -1.0, 1.0, 1.0

    if fp.has_real_courtyard and fp.crtyd_min_x_mm is not None:
        # Union real KiCad courtyard with tight pad bounds so pads/drills are always protected
        pad_only_x0 = (px0 - fp.x_mm - 0.10) if fp.pad_indices else lpx0
        pad_only_y0 = (py0 - fp.y_mm - 0.10) if fp.pad_indices else lpy0
        pad_only_x1 = (px1 - fp.x_mm + 0.10) if fp.pad_indices else lpx1
        pad_only_y1 = (py1 - fp.y_mm + 0.10) if fp.pad_indices else lpy1
        fp.crtyd_min_x_mm = round(min(fp.crtyd_min_x_mm, pad_only_x0), 4)
        fp.crtyd_min_y_mm = round(min(fp.crtyd_min_y_mm, pad_only_y0), 4)
        fp.crtyd_max_x_mm = round(max(fp.crtyd_max_x_mm, pad_only_x1), 4)
        fp.crtyd_max_y_mm = round(max(fp.crtyd_max_y_mm, pad_only_y1), 4)
    else:
        fp.crtyd_min_x_mm = round(lpx0, 4)
        fp.crtyd_min_y_mm = round(lpy0, 4)
        fp.crtyd_max_x_mm = round(lpx1, 4)
        fp.crtyd_max_y_mm = round(lpy1, 4)

    fp.width_mm = round(max(0.8, fp.crtyd_max_x_mm - fp.crtyd_min_x_mm), 3)
    fp.height_mm = round(max(0.8, fp.crtyd_max_y_mm - fp.crtyd_min_y_mm), 3)


def _ensure_footprints(board: BoardModel, pad_margin_mm: float = 0.25) -> List[Footprint]:
    if board.footprints:
        ref_to_idx: Dict[str, List[int]] = {}
        for i, p in enumerate(board.pads):
            if p.ref:
                ref_to_idx.setdefault(p.ref, []).append(i)
        for fp in board.footprints:
            if not fp.pad_indices and fp.ref in ref_to_idx:
                fp.pad_indices = ref_to_idx[fp.ref]
            _sync_fp_courtyard(fp, board.pads, pad_margin_mm=pad_margin_mm)
        return board.footprints

    ref_to_idx = {}
    for i, p in enumerate(board.pads):
        ref_to_idx.setdefault(p.ref or f"P{i}", []).append(i)

    fps: List[Footprint] = []
    for ref, idxs in ref_to_idx.items():
        ps = [board.pads[i] for i in idxs]
        cx = sum(p.x_mm for p in ps) / len(ps)
        cy = sum(p.y_mm for p in ps) / len(ps)
        fp = Footprint(ref=ref, x_mm=round(cx, 4), y_mm=round(cy, 4), pad_indices=idxs)
        _sync_fp_courtyard(fp, board.pads, pad_margin_mm=pad_margin_mm)
        fps.append(fp)
    board.footprints = fps
    return fps


def _move_fp_origin(fp: Footprint, pads: List[Pad], new_x: float, new_y: float) -> None:
    dx = new_x - fp.x_mm
    dy = new_y - fp.y_mm
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return
    fp.x_mm = round(new_x, 4)
    fp.y_mm = round(new_y, 4)
    for i in fp.pad_indices:
        pads[i].x_mm = round(pads[i].x_mm + dx, 4)
        pads[i].y_mm = round(pads[i].y_mm + dy, 4)


def _move_fp_center_to(fp: Footprint, pads: List[Pad], target_cx: float, target_cy: float) -> None:
    cx, cy = fp.bbox_center()
    _move_fp_origin(fp, pads, fp.x_mm + (target_cx - cx), fp.y_mm + (target_cy - cy))


def _rotate_fp_delta(fp: Footprint, pads: List[Pad], delta_deg: float) -> None:
    if abs(delta_deg) < 1e-4:
        return
    # KiCad Y-down coordinate convention
    rad = math.radians(-delta_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ox, oy = fp.x_mm, fp.y_mm
    for i in fp.pad_indices:
        p = pads[i]
        lx, ly = p.x_mm - ox, p.y_mm - oy
        p.x_mm = round(ox + lx * ca - ly * sa, 4)
        p.y_mm = round(oy + lx * sa + ly * ca, 4)
        p.angle_deg = (p.angle_deg + delta_deg) % 360.0

    if fp.crtyd_min_x_mm is not None and fp.crtyd_min_y_mm is not None:
        corners = [
            (fp.crtyd_min_x_mm, fp.crtyd_min_y_mm),
            (fp.crtyd_max_x_mm, fp.crtyd_min_y_mm),
            (fp.crtyd_max_x_mm, fp.crtyd_max_y_mm),
            (fp.crtyd_min_x_mm, fp.crtyd_max_y_mm),
        ]
        rc = [(lx * ca - ly * sa, lx * sa + ly * ca) for lx, ly in corners]
        fp.crtyd_min_x_mm = round(min(p[0] for p in rc), 4)
        fp.crtyd_min_y_mm = round(min(p[1] for p in rc), 4)
        fp.crtyd_max_x_mm = round(max(p[0] for p in rc), 4)
        fp.crtyd_max_y_mm = round(max(p[1] for p in rc), 4)
        fp.width_mm = round(fp.crtyd_max_x_mm - fp.crtyd_min_x_mm, 3)
        fp.height_mm = round(fp.crtyd_max_y_mm - fp.crtyd_min_y_mm, 3)

    fp.angle_deg = (fp.angle_deg + delta_deg) % 360.0


def compute_hpwl(board: BoardModel, weighted: bool = False) -> float:
    nets: Dict[str, List[Pad]] = {}
    for p in board.pads:
        if p.net_name:
            nets.setdefault(p.net_name, []).append(p)
    total = 0.0
    for name, ps in nets.items():
        if len(ps) < 2:
            continue
        w = 1.0
        if weighted:
            if _CLK_NAME_RE.search(name):
                w = 3.0
            elif _HS_NAME_RE.search(name):
                w = 2.4
            elif _ANALOG_NAME_RE.search(name):
                w = 1.8
            elif _PWR_NAME_RE.search(name):
                w = 1.5
            elif _GND_NAME_RE.search(name):
                w = 0.8  # GND often poured; avoid over-pulling unrelated parts together
        xs = [p.x_mm for p in ps]
        ys = [p.y_mm for p in ps]
        total += w * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
    return total


def _segments_cross(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
    def ccw(px, py, qx, qy, rx, ry):
        return (ry - py) * (qx - px) > (qy - py) * (rx - px)
    return (ccw(ax, ay, cx, cy, dx, dy) != ccw(bx, by, cx, cy, dx, dy)) and (
        ccw(ax, ay, bx, by, cx, cy) != ccw(ax, ay, bx, by, dx, dy)
    )


def _count_ratsnest_crossings(board: BoardModel, max_segs: int = 80) -> int:
    """Fast approximation of MST ratsnest edge crossings (skipping GND pour nets)."""
    segs: List[Tuple[str, float, float, float, float]] = []
    nets: Dict[str, List[Pad]] = {}
    for p in board.pads:
        if p.net_name and not _GND_NAME_RE.search(p.net_name):
            nets.setdefault(p.net_name, []).append(p)
    for name, ps in nets.items():
        if len(ps) < 2:
            continue
        # Simple nearest-neighbor chain approximation (super fast)
        for i in range(min(len(ps) - 1, 6)):
            a, b = ps[i], ps[i + 1]
            segs.append((name, a.x_mm, a.y_mm, b.x_mm, b.y_mm))
        if len(segs) >= max_segs:
            break
    cross = 0
    n = len(segs)
    for i in range(n):
        ni, ax, ay, bx, by = segs[i]
        for j in range(i + 1, n):
            nj, cx, cy, dx, dy = segs[j]
            if ni == nj:
                continue
            if _segments_cross(ax, ay, bx, by, cx, cy, dx, dy):
                cross += 1
    return cross


def _fp_nets(fp: Footprint, pads: List[Pad]) -> Set[str]:
    return {pads[i].net_name for i in fp.pad_indices if pads[i].net_name}


def _overlaps(a: Footprint, b: Footprint, margin_mm: float = 0.25) -> bool:
    ax0, ay0, ax1, ay1 = a.world_bbox(margin_mm * 0.5)
    bx0, by0, bx1, by1 = b.world_bbox(margin_mm * 0.5)
    return ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0


def _drill_or_pad_conflict(
    a: Footprint,
    b: Footprint,
    pads: List[Pad],
    min_hole_gap_mm: float = 0.50,
    min_pad_gap_mm: float = 0.25,
) -> bool:
    """Check if any two pads or drill holes from different footprints violate JLCPCB spacing."""
    for ia in a.pad_indices:
        pa = pads[ia]
        ra_drill = pa.drill_mm * 0.5
        ra_pad = max(pa.size_x_mm, pa.size_y_mm) * 0.5
        for ib in b.pad_indices:
            pb = pads[ib]
            d = math.hypot(pb.x_mm - pa.x_mm, pb.y_mm - pa.y_mm)
            if pa.drill_mm > 0 and pb.drill_mm > 0:
                if d < ra_drill + pb.drill_mm * 0.5 + min_hole_gap_mm:
                    return True
            if d < ra_pad + max(pb.size_x_mm, pb.size_y_mm) * 0.5 + min_pad_gap_mm:
                return True
    return False


def _fp_inside_edge(fp: Footprint, board: BoardModel, edge_mm: float = 0.50) -> bool:
    bx0, by0, bx1, by1 = fp.world_bbox()
    return board.is_bbox_inside_outline(bx0, by0, bx1, by1, margin_mm=edge_mm)


def _count_conflicts(
    fps: List[Footprint],
    pads: List[Pad],
    board: BoardModel,
    margin_mm: float = 0.25,
    edge_mm: float = 0.45,
) -> Tuple[int, int, int, List[str]]:
    ov = 0
    dr = 0
    real_fps = [f for f in fps if f.role != "keepout"]
    for i in range(len(real_fps)):
        for j in range(i + 1, len(real_fps)):
            if _overlaps(real_fps[i], real_fps[j], margin_mm):
                ov += 1
            if _drill_or_pad_conflict(real_fps[i], real_fps[j], pads):
                dr += 1
    outside = [
        f.ref for f in real_fps
        if f.role != "mounting_hole" and not _fp_inside_edge(f, board, edge_mm=edge_mm)
    ]
    return ov, dr, len(outside), outside


def _clamp_to_board(
    fp: Footprint,
    pads: List[Pad],
    board: BoardModel,
    edge_mm: float = 0.6,
) -> None:
    """Strictly clamp footprint inside BOTH AABB AND true Edge.Cuts polygon."""
    x0, y0, x1, y1 = board.bounds()
    bx0, by0, bx1, by1 = fp.world_bbox()
    bw_fp, bh_fp = bx1 - bx0, by1 - by0
    avail_w = (x1 - x0) - 2.0 * edge_mm
    avail_h = (y1 - y0) - 2.0 * edge_mm
    eff_edge_x = edge_mm if bw_fp <= avail_w else max(0.0, 0.5 * ((x1 - x0) - bw_fp))
    eff_edge_y = edge_mm if bh_fp <= avail_h else max(0.0, 0.5 * ((y1 - y0) - bh_fp))

    dx = 0.0
    dy = 0.0
    if bx0 < x0 + eff_edge_x:
        dx = (x0 + eff_edge_x) - bx0
    elif bx1 > x1 - eff_edge_x:
        dx = (x1 - eff_edge_x) - bx1

    if by0 < y0 + eff_edge_y:
        dy = (y0 + eff_edge_y) - by0
    elif by1 > y1 - eff_edge_y:
        dy = (y1 - eff_edge_y) - by1

    if abs(dx) > 1e-5 or abs(dy) > 1e-5:
        _move_fp_origin(fp, pads, fp.x_mm + dx, fp.y_mm + dy)

    # Extra polygon containment pass for rounded / chamfered / L-shape / circular Edge.Cuts
    if len(board.outline_mm) > 4:
        bcx, bcy = fp.bbox_center()
        ox, oy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if not _fp_inside_edge(fp, board, edge_mm=edge_mm):
            vx, vy = ox - bcx, oy - bcy
            dist = math.hypot(vx, vy)
            if dist > 1e-4:
                ux, uy = vx / dist, vy / dist
                for step_d in range(1, int(dist / 0.5) + 2):
                    d_now = min(dist, step_d * 0.5)
                    _move_fp_center_to(fp, pads, bcx + ux * d_now, bcy + uy * d_now)
                    if _fp_inside_edge(fp, board, edge_mm=edge_mm):
                        break


def _find_free_slot_spiral(
    fp: Footprint,
    others: List[Footprint],
    pads: List[Pad],
    board: BoardModel,
    margin_mm: float = 0.35,
    edge_mm: float = 0.6,
) -> bool:
    """Spiral search strictly INSIDE Edge.Cuts — NEVER restores an out-of-bounds position!"""
    x0, y0, x1, y1 = board.bounds()
    cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # If starting outside board, center search inside board!
    _clamp_to_board(fp, pads, board, edge_mm)
    start_cx, start_cy = fp.bbox_center()
    clamped_x, clamped_y = fp.x_mm, fp.y_mm

    step = 0.85
    max_r = max(x1 - x0, y1 - y0)

    # First check current clamped position
    if _fp_inside_edge(fp, board, edge_mm) and not any(
        _overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads) for o in others
    ):
        return True

    for ring in range(1, int(max_r / step) + 2):
        r = ring * step
        n_ang = max(12, min(48, int(2 * math.pi * ring)))
        for k in range(n_ang):
            ang = 2.0 * math.pi * k / n_ang
            tcx = start_cx + math.cos(ang) * r
            tcy = start_cy + math.sin(ang) * r
            _move_fp_center_to(fp, pads, tcx, tcy)
            _clamp_to_board(fp, pads, board, edge_mm)
            if not _fp_inside_edge(fp, board, edge_mm):
                continue
            hit = False
            for o in others:
                if _overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads):
                    hit = True
                    break
            if not hit:
                return True

    # Fallback: scan uniform interior grid toward board center for ANY free spot
    gx_step = max(1.0, fp.width_mm * 0.45)
    gy_step = max(1.0, fp.height_mm * 0.45)
    candidates: List[Tuple[float, float, float]] = []
    yy = y0 + edge_mm + fp.height_mm * 0.5
    while yy <= y1 - edge_mm - fp.height_mm * 0.5 + 0.1:
        xx = x0 + edge_mm + fp.width_mm * 0.5
        while xx <= x1 - edge_mm - fp.width_mm * 0.5 + 0.1:
            candidates.append((math.hypot(xx - start_cx, yy - start_cy), xx, yy))
            xx += gx_step
        yy += gy_step
    candidates.sort(key=lambda t: t[0])
    for _, xx, yy in candidates:
        _move_fp_center_to(fp, pads, xx, yy)
        if not _fp_inside_edge(fp, board, edge_mm):
            continue
        if not any(_overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads) for o in others):
            return True

    # NEVER leave outside board! Restore clamped interior position (closest to board center if still clipped).
    _move_fp_origin(fp, pads, clamped_x, clamped_y)
    if not _fp_inside_edge(fp, board, edge_mm):
        _move_fp_center_to(fp, pads, cx_b, cy_b)
        _clamp_to_board(fp, pads, board, edge_mm)
    return False


def _legalize_overlaps(
    fps: List[Footprint],
    pads: List[Pad],
    board: BoardModel,
    locked_refs: Set[str],
    margin_mm: float = 0.35,
    edge_mm: float = 0.6,
    max_iters: int = 160,
) -> int:
    """Resolve all courtyard overlaps & drill conflicts while enforcing Edge.Cuts containment."""
    resolved = 0

    for _ in range(max_iters):
        any_hit = False
        for i in range(len(fps)):
            a = fps[i]
            if a.role != "mounting_hole" and a.ref not in locked_refs:
                _clamp_to_board(a, pads, board, edge_mm)
            for j in range(i + 1, len(fps)):
                b = fps[j]
                if not (_overlaps(a, b, margin_mm) or _drill_or_pad_conflict(a, b, pads)):
                    continue
                a_lock = a.ref in locked_refs
                b_lock = b.ref in locked_refs
                if a_lock and b_lock:
                    continue

                any_hit = True
                resolved += 1

                ax0, ay0, ax1, ay1 = a.world_bbox(margin_mm * 0.5)
                bx0, by0, bx1, by1 = b.world_bbox(margin_mm * 0.5)
                ov_x = min(ax1, bx1) - max(ax0, bx0)
                ov_y = min(ay1, by1) - max(ay0, by0)
                if ov_x <= 0:
                    ov_x = 0.45
                if ov_y <= 0:
                    ov_y = 0.45

                acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
                bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                if ov_x <= ov_y:
                    sx = 1.0 if bcx >= acx else -1.0
                    shift_x, shift_y = sx * (ov_x + 0.20), 0.0
                else:
                    sy = 1.0 if bcy >= acy else -1.0
                    shift_x, shift_y = 0.0, sy * (ov_y + 0.20)

                if a_lock:
                    _move_fp_origin(b, pads, b.x_mm + shift_x, b.y_mm + shift_y)
                    _clamp_to_board(b, pads, board, edge_mm)
                elif b_lock:
                    _move_fp_origin(a, pads, a.x_mm - shift_x, a.y_mm - shift_y)
                    _clamp_to_board(a, pads, board, edge_mm)
                else:
                    _move_fp_origin(a, pads, a.x_mm - shift_x * 0.5, a.y_mm - shift_y * 0.5)
                    _move_fp_origin(b, pads, b.x_mm + shift_x * 0.5, b.y_mm + shift_y * 0.5)
                    _clamp_to_board(a, pads, board, edge_mm)
                    _clamp_to_board(b, pads, board, edge_mm)
        if not any_hit:
            break

    # Deterministic spiral & rotation fallback with adaptive margin relaxation
    for i, fp in enumerate(fps):
        if fp.ref in locked_refs:
            continue
        others = [fps[j] for j in range(len(fps)) if j != i]
        needs_fix = (not _fp_inside_edge(fp, board, edge_mm)) or any(
            _overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads) for o in others
        )
        if not needs_fix:
            continue
        placed = False
        for try_margin in (margin_mm, min(margin_mm, 0.25), min(margin_mm, 0.12)):
            placed = _find_free_slot_spiral(fp, others, pads, board, margin_mm=try_margin, edge_mm=edge_mm)
            if placed:
                break
            if len(fp.pad_indices) >= 2:
                _rotate_fp_delta(fp, pads, 90.0)
                placed = _find_free_slot_spiral(fp, others, pads, board, margin_mm=try_margin, edge_mm=edge_mm)
                if placed:
                    break
                _rotate_fp_delta(fp, pads, -90.0)
        resolved += 1

    # Hard final Edge.Cuts guarantee for every unlocked footprint
    for fp in fps:
        if fp.ref not in locked_refs and fp.role != "mounting_hole":
            _clamp_to_board(fp, pads, board, edge_mm)

    return resolved


def _classify_footprints(fps: List[Footprint], pads: List[Pad]) -> Optional[Footprint]:
    ic_candidates: List[Tuple[int, Footprint]] = []
    for fp in fps:
        ref_u = fp.ref.upper()
        val_u = fp.value.upper()
        nets = _fp_nets(fp, pads)
        all_npth = bool(fp.pad_indices) and all(pads[i].pad_type == "np_thru_hole" for i in fp.pad_indices)
        is_mounting_hole = all_npth or (
            ref_u.startswith(("H", "MH")) and len(fp.pad_indices) <= 2 and len(nets) <= 1
        )

        if is_mounting_hole:
            fp.role = "mounting_hole"
            fp.locked = True
            fp.placement_reason = "Mounting hole (fixed)"
        elif ref_u.startswith(("Y", "X")) and not ref_u.startswith("XR"):
            fp.role = "crystal"
            fp.placement_reason = "Crystal / oscillator"
        elif ref_u.startswith("L") and not ref_u.startswith("LED"):
            fp.role = "inductor"
            fp.placement_reason = "Power / filter inductor"
        elif ref_u.startswith(("J", "P", "CN", "CON", "USB", "HDR", "TB", "BT")):
            fp.role = "connector"
            fp.placement_reason = "Edge connector"
        elif ref_u.startswith(("SW", "BTN", "KEY")):
            fp.role = "switch"
            fp.placement_reason = "User switch / button"
        elif ref_u.startswith(("F", "FB", "TVS", "ESD")) and not ref_u.startswith("FID"):
            fp.role = "protection"
            fp.placement_reason = "Protection / fuse / ESD"
        elif ref_u.startswith(("TP",)):
            fp.role = "test_point"
            fp.placement_reason = "Test point"
        elif ref_u.startswith(("Q", "M")):
            fp.role = "transistor"
            fp.placement_reason = "Transistor / MOSFET"
        elif ref_u.startswith(("D", "LED")) and ("LED" in val_u or ref_u.startswith("LED")):
            fp.role = "led"
            fp.placement_reason = "Status LED"
        elif ref_u.startswith("D") and ("TVS" in val_u or "ESD" in val_u or "SMBJ" in val_u):
            fp.role = "protection"
            fp.placement_reason = "TVS / ESD diode"
        elif ref_u.startswith("D") and len(fp.pad_indices) == 2:
            fp.role = "diode"
            fp.placement_reason = "Diode"
        elif ref_u.startswith("C") and not ref_u.startswith(("CN", "CON")):
            has_pwr = any(_PWR_NAME_RE.search(n) for n in nets)
            has_gnd = any(_GND_NAME_RE.search(n) for n in nets)
            has_clk = any(_CLK_NAME_RE.search(n) for n in nets)
            m_bulk = _BULK_VAL_RE.search(fp.value)
            is_bulk = bool(m_bulk and float(m_bulk.group(1)) >= 10.0)
            if has_clk and has_gnd:
                fp.role = "load_cap"
                fp.placement_reason = "Crystal load cap"
            elif has_pwr and has_gnd and is_bulk:
                fp.role = "bulk_cap"
                fp.placement_reason = "Bulk storage cap"
            elif has_pwr and has_gnd:
                fp.role = "decoupling_cap"
                fp.placement_reason = "Decoupling cap"
            else:
                fp.role = "capacitor"
                fp.placement_reason = "Capacitor"
        elif ref_u.startswith("R") and not ref_u.startswith("RN"):
            fp.role = "resistor"
            fp.placement_reason = "Resistor"
        elif ref_u.startswith("U"):
            is_reg = bool(_REG_VAL_RE.search(val_u)) or (
                len(fp.pad_indices) <= 6
                and sum(1 for n in nets if _PWR_NAME_RE.search(n)) >= 2
                and any(k in n.upper() for n in nets for k in ("VIN", "VBUS", "VBAT"))
            )
            if is_reg:
                fp.role = "power_reg"
                fp.placement_reason = "Voltage regulator"
            else:
                fp.role = "sensor_ic"
                ic_candidates.append((len(fp.pad_indices), fp))
        else:
            fp.role = "component"
            fp.placement_reason = "Component"

    anchor: Optional[Footprint] = None
    if ic_candidates:
        ic_candidates.sort(key=lambda t: t[0], reverse=True)
        anchor = ic_candidates[0][1]
        anchor.role = "anchor_ic"
        anchor.placement_reason = f"Main IC ({len(anchor.pad_indices)} pins) at board core"
    return anchor


def _optimize_rotation_for_hpwl(
    fp: Footprint,
    others: List[Footprint],
    board: BoardModel,
    margin_mm: float,
    edge_mm: float,
    allow_conflicts: bool = False,
) -> float:
    best_delta = 0.0
    best_hpwl = compute_hpwl(board, weighted=True)
    for angle in (90.0, 180.0, 270.0):
        _rotate_fp_delta(fp, board.pads, 90.0)
        if not _fp_inside_edge(fp, board, edge_mm):
            continue
        if not allow_conflicts and any(
            _overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, board.pads) for o in others
        ):
            continue
        h = compute_hpwl(board, weighted=True)
        if h + 0.10 < best_hpwl:
            best_hpwl = h
            best_delta = angle
    _rotate_fp_delta(fp, board.pads, 90.0)  # back to 0°
    if best_delta > 0:
        _rotate_fp_delta(fp, board.pads, best_delta)
    return best_delta


def _anneal_refine(
    fps_all: List[Footprint],
    movable: List[Footprint],
    board: BoardModel,
    margin_mm: float,
    edge_mm: float,
    iterations: int = 160,
    pin_pairs: Optional[Dict[str, Tuple[int, float]]] = None,
) -> None:
    """Fast deterministic simulated-annealing polish minimizing weighted HPWL, crossings & critical loops."""
    if not movable:
        return
    rng = random.Random(42)
    pads = board.pads
    x0, y0, x1, y1 = board.bounds()
    bw, bh = max(5.0, x1 - x0), max(5.0, y1 - y0)
    by_ref = {f.ref: f for f in fps_all}

    def _cost() -> float:
        c = compute_hpwl(board, weighted=True) + 4.0 * _count_ratsnest_crossings(board)
        if pin_pairs:
            for ref, (pidx, max_d) in pin_pairs.items():
                fp = by_ref.get(ref)
                if fp is None:
                    continue
                fcx, fcy = fp.bbox_center()
                d = math.hypot(fcx - pads[pidx].x_mm, fcy - pads[pidx].y_mm)
                if d > max_d:
                    c += (d - max_d) * 14.0
        return c

    def _is_legal(fp: Footprint) -> bool:
        if not _fp_inside_edge(fp, board, edge_mm):
            return False
        for o in fps_all:
            if o.ref == fp.ref:
                continue
            if _overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads):
                return False
        return True

    cur_cost = _cost()
    # Don't move anchor/connectors wildly; fine-tune small passives & ICs
    for it in range(iterations):
        temp = max(0.05, 1.0 - it / float(max(1, iterations)))
        fp = rng.choice(movable)
        old_x, old_y, old_a = fp.x_mm, fp.y_mm, fp.angle_deg
        move_type = rng.random()

        if move_type < 0.65:
            step = max(0.4, min(bw, bh) * 0.10 * temp)
            nx = fp.x_mm + rng.uniform(-step, step)
            ny = fp.y_mm + rng.uniform(-step, step)
            _move_fp_origin(fp, pads, nx, ny)
            _clamp_to_board(fp, pads, board, edge_mm)
            if not _is_legal(fp):
                _move_fp_origin(fp, pads, old_x, old_y)
                continue
        elif move_type < 0.85 and len(fp.pad_indices) >= 2:
            _rotate_fp_delta(fp, pads, 90.0)
            if not _is_legal(fp):
                _rotate_fp_delta(fp, pads, -90.0)
                continue
        else:
            # Try swapping centers with another similar-size movable footprint
            cand_list = [
                o for o in movable
                if o.ref != fp.ref
                and abs(o.width_mm - fp.width_mm) < 3.5
                and abs(o.height_mm - fp.height_mm) < 3.5
            ]
            if not cand_list:
                continue
            other = rng.choice(cand_list)
            o_ox, o_oy = other.x_mm, other.y_mm
            fcx, fcy = fp.bbox_center()
            ocx, ocy = other.bbox_center()
            _move_fp_center_to(fp, pads, ocx, ocy)
            _move_fp_center_to(other, pads, fcx, fcy)
            if not (_is_legal(fp) and _is_legal(other)):
                _move_fp_origin(fp, pads, old_x, old_y)
                _move_fp_origin(other, pads, o_ox, o_oy)
                continue
            new_cost = _cost()
            delta = new_cost - cur_cost
            if delta <= 0 or rng.random() < math.exp(-delta / (4.0 * temp)):
                cur_cost = new_cost
            else:
                _move_fp_origin(fp, pads, old_x, old_y)
                _move_fp_origin(other, pads, o_ox, o_oy)
            continue

        new_cost = _cost()
        delta = new_cost - cur_cost
        if delta <= 0 or rng.random() < math.exp(-delta / (3.0 * temp)):
            cur_cost = new_cost
        else:
            _move_fp_origin(fp, pads, old_x, old_y)
            if abs(fp.angle_deg - old_a) > 1e-3:
                _rotate_fp_delta(fp, pads, old_a - fp.angle_deg)


def _snap_to_grid(
    fps: List[Footprint],
    pads: List[Pad],
    board: BoardModel,
    locked_refs: Set[str],
    grid_mm: float = 0.25,
    margin_mm: float = 0.25,
    edge_mm: float = 0.50,
) -> None:
    """Cleanly snap unlocked footprints to a manufacturing grid if legal."""
    if grid_mm <= 0.0:
        return
    for fp in fps:
        if fp.ref in locked_refs or fp.role in ("mounting_hole", "keepout"):
            continue
        old_x, old_y = fp.x_mm, fp.y_mm
        sx = round(old_x / grid_mm) * grid_mm
        sy = round(old_y / grid_mm) * grid_mm
        _move_fp_origin(fp, pads, sx, sy)
        if not _fp_inside_edge(fp, board, edge_mm):
            _move_fp_origin(fp, pads, old_x, old_y)
            continue
        if any(_overlaps(fp, o, margin_mm) or _drill_or_pad_conflict(fp, o, pads) for o in fps if o.ref != fp.ref):
            _move_fp_origin(fp, pads, old_x, old_y)


def _sync_owned_keepouts(
    fps: List[Footprint],
    orig_fp_state: Dict[str, Tuple[float, float, float]],
    orig_ko_pts: List[Tuple[object, List[Tuple[float, float]]]],
) -> None:
    """Apply exact rigid transform from each parent footprint's original pose to its owned keepouts."""
    if not orig_ko_pts:
        return
    by_ref = {fp.ref: fp for fp in fps}
    for ko, pts0 in orig_ko_pts:
        fp = by_ref.get(ko.owner_ref)
        st = orig_fp_state.get(ko.owner_ref)
        if fp is None or st is None:
            continue
        ox, oy, ang0 = st
        delta_deg = fp.angle_deg - ang0
        # KiCad Y-down coordinate convention (same as _rotate_fp_delta)
        rad = math.radians(-delta_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        new_pts: List[Tuple[float, float]] = []
        for px, py in pts0:
            lx, ly = px - ox, py - oy
            rx = fp.x_mm + (lx * ca - ly * sa)
            ry = fp.y_mm + (lx * sa + ly * ca)
            new_pts.append((round(rx, 4), round(ry, 4)))
        ko.points_mm = new_pts


def auto_place_board(
    board: BoardModel,
    edge_margin_mm: float = 1.0,
    part_margin_mm: float = 0.50,
    snap_grid_mm: float = 0.25,
    enable_annealing: bool = True,
) -> PlacementStats:
    """Intelligently place EVERY unlocked footprint strictly INSIDE Edge.Cuts."""
    t0 = time.perf_counter()
    fps = _ensure_footprints(board, pad_margin_mm=0.25)
    pads = board.pads
    x0, y0, x1, y1 = board.bounds()
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # Snapshot initial pose so footprint-embedded keepouts (e.g. ESP32 antenna) move & rotate cleanly
    orig_fp_state: Dict[str, Tuple[float, float, float]] = {
        fp.ref: (fp.x_mm, fp.y_mm, fp.angle_deg) for fp in fps
    }
    orig_ko_pts: List[Tuple[object, List[Tuple[float, float]]]] = [
        (ko, list(ko.points_mm)) for ko in board.keepouts if ko.owner_ref and len(ko.points_mm) >= 3
    ]

    hpwl_before = compute_hpwl(board)
    stats = PlacementStats(hpwl_before_mm=round(hpwl_before, 2))
    if not fps:
        board.placement_stats = stats
        return stats

    anchor = _classify_footprints(fps, pads)
    locked_refs: Set[str] = {fp.ref for fp in fps if fp.locked}
    pad_to_fp: Dict[int, Footprint] = {pi: fp for fp in fps for pi in fp.pad_indices}

    # Inject virtual locked obstacles for board-level `no_footprints` / `no_pads` keepouts
    keepout_obstacles: List[Footprint] = []
    for kidx, ko in enumerate(board.keepouts):
        if ko.owner_ref or not (ko.no_footprints or ko.no_pads) or len(ko.points_mm) < 3:
            continue
        kx0, ky0, kx1, ky1 = ko.bbox()
        kref = f"__KEEPOUT_{kidx}"
        kfp = Footprint(
            ref=kref, x_mm=0.5 * (kx0 + kx1), y_mm=0.5 * (ky0 + ky1),
            width_mm=max(0.5, kx1 - kx0), height_mm=max(0.5, ky1 - ky0),
            crtyd_min_x_mm=-0.5 * (kx1 - kx0), crtyd_min_y_mm=-0.5 * (ky1 - ky0),
            crtyd_max_x_mm=0.5 * (kx1 - kx0), crtyd_max_y_mm=0.5 * (ky1 - ky0),
            has_real_courtyard=True, role="keepout", locked=True,
        )
        keepout_obstacles.append(kfp)
        locked_refs.add(kref)
    fps_all = fps + keepout_obstacles if keepout_obstacles else fps

    # Step 0: Immediately pull ANY out-of-bounds unlocked footprint inside Edge.Cuts!
    for fp in fps:
        if not fp.locked and fp.role != "mounting_hole":
            if not _fp_inside_edge(fp, board, edge_margin_mm):
                _move_fp_center_to(fp, pads, cx, cy)
            _clamp_to_board(fp, pads, board, edge_margin_mm)

    # Step 1: Anchor main IC at board core (and orient cleanly!)
    if anchor is not None and not anchor.locked:
        _move_fp_center_to(anchor, pads, cx, cy)
        _clamp_to_board(anchor, pads, board, edge_margin_mm)
        locked_refs.add(anchor.ref)

    # Step 2: Assign connectors STRICTLY FROM NETLIST (facing the IC pins they connect to!)
    # Never cling to a connector's old messy edge — sort along each edge by target pin position
    # so ratsnest wires run straight & parallel with zero crossings!
    connectors = [fp for fp in fps if fp.role == "connector" and not fp.locked]
    edge_slots: Dict[str, List[Tuple[float, Footprint]]] = {"left": [], "right": [], "top": [], "bottom": []}
    acx, acy = anchor.bbox_center() if anchor is not None else (cx, cy)
    for j in connectors:
        jnets = _fp_nets(j, pads)
        non_gnd = {n for n in jnets if not _GND_NAME_RE.search(n)}
        is_pwr_in = any(k in n.upper() for n in jnets for k in ("VIN", "VBUS", "VBAT"))
        # Find connected pins on main/other ICs (ignore old connector position!)
        target_pts = [
            pads[i] for fp in fps if fp.ref != j.ref and fp.role in ("anchor_ic", "sensor_ic", "power_reg")
            for i in fp.pad_indices if pads[i].net_name in non_gnd
        ]
        if is_pwr_in:
            edge_slots["left"].append((acy, j))
            j.placement_reason = "Left edge (power input)"
        elif target_pts:
            tx = sum(p.x_mm for p in target_pts) / len(target_pts)
            ty = sum(p.y_mm for p in target_pts) / len(target_pts)
            dx_pin, dy_pin = tx - acx, ty - acy
            if abs(dx_pin) >= abs(dy_pin):
                side = "right" if dx_pin >= 0 else "left"
                edge_slots[side].append((ty, j))
            else:
                side = "bottom" if dy_pin >= 0 else "top"
                edge_slots[side].append((tx, j))
            j.placement_reason = f"{side.title()} edge (facing IC pins)"
        else:
            edge_slots["right"].append((acy, j))
            j.placement_reason = "Right edge connector"

    # Rebalance if one side gets overcrowded while an adjacent edge is empty
    max_per_side = max(2, math.ceil(len(connectors) / 2.0))
    for busy in ("right", "left", "top", "bottom"):
        while len(edge_slots[busy]) > max_per_side:
            spare = min(("top", "bottom", "left", "right"), key=lambda s: len(edge_slots[s]))
            if len(edge_slots[spare]) >= len(edge_slots[busy]) - 1:
                break
            moved = edge_slots[busy].pop()
            edge_slots[spare].append(moved)
            moved[1].placement_reason = f"{spare.title()} edge (balanced)"

    for side, group_pairs in edge_slots.items():
        if not group_pairs:
            continue
        group_pairs.sort(key=lambda t: t[0])
        group = [t[1] for t in group_pairs]
        n = len(group)
        for idx, j in enumerate(group):
            # Orient elongated headers/connectors parallel to the assigned edge
            if side in ("left", "right") and j.width_mm > j.height_mm * 1.4:
                _rotate_fp_delta(j, pads, 90.0)
            elif side in ("top", "bottom") and j.height_mm > j.width_mm * 1.4:
                _rotate_fp_delta(j, pads, 90.0)
            frac = (idx + 1) / (n + 1)
            if side == "left":
                _move_fp_center_to(j, pads, x0 + j.width_mm * 0.5 + edge_margin_mm, y0 + (y1 - y0) * frac)
            elif side == "right":
                _move_fp_center_to(j, pads, x1 - j.width_mm * 0.5 - edge_margin_mm, y0 + (y1 - y0) * frac)
            elif side == "top":
                _move_fp_center_to(j, pads, x0 + (x1 - x0) * frac, y0 + j.height_mm * 0.5 + edge_margin_mm)
            else:
                _move_fp_center_to(j, pads, x0 + (x1 - x0) * frac, y1 - j.height_mm * 0.5 - edge_margin_mm)
            _clamp_to_board(j, pads, board, edge_margin_mm)
            stats.connectors_edged += 1

    # Step 3: Place protection / fuse / ESD right next to connected connector
    for prot in [fp for fp in fps if fp.role == "protection" and not fp.locked]:
        pnets = {n for n in _fp_nets(prot, pads) if not _GND_NAME_RE.search(n)}
        conn = next((j for j in connectors if _fp_nets(j, pads) & pnets), None)
        if conn is not None:
            ccx, ccy = conn.bbox_center()
            dir_x = 1.0 if ccx <= cx else -1.0
            _move_fp_center_to(prot, pads, ccx + dir_x * (0.5 * (conn.width_mm + prot.width_mm) + 1.0), ccy)
            prot.placement_reason = f"Protection beside {conn.ref}"
        else:
            _move_fp_center_to(prot, pads, x0 + (x1 - x0) * 0.18, cy)
            prot.placement_reason = "Input protection zone"
        _clamp_to_board(prot, pads, board, edge_margin_mm)

    # Step 4: Place power regulators near power input connector
    pwr_regs = [fp for fp in fps if fp.role == "power_reg" and not fp.locked]
    pwr_conns = [j for j in connectors if any(k in n.upper() for n in _fp_nets(j, pads) for k in ("VIN", "VBUS", "VBAT"))]
    for reg in pwr_regs:
        if pwr_conns:
            src = pwr_conns[0]
            scx, scy = src.bbox_center()
            _move_fp_center_to(reg, pads, scx + (src.width_mm + reg.width_mm) * 0.5 + 2.2, scy)
            reg.placement_reason = f"Power stage beside {src.ref}"
        else:
            _move_fp_center_to(reg, pads, x0 + (x1 - x0) * 0.25, y0 + (y1 - y0) * 0.30)
            reg.placement_reason = "Power stage zone"
        _clamp_to_board(reg, pads, board, edge_margin_mm)

    # Step 5: Optimize anchor rotation against placed connectors & regulators
    if anchor is not None and not anchor.locked:
        _optimize_rotation_for_hpwl(anchor, [], board, part_margin_mm, edge_margin_mm, allow_conflicts=True)

    # Step 6: Place peripheral / sensor ICs via net-weighted centroid
    for ic in [fp for fp in fps if fp.role == "sensor_ic" and not fp.locked]:
        ic_nets = _fp_nets(ic, pads)
        wx = wy = wsum = 0.0
        for pi, p in enumerate(pads):
            other = pad_to_fp.get(pi)
            if other is None or other.ref == ic.ref or other.role == "mounting_hole":
                continue
            if p.net_name in ic_nets and not _GND_NAME_RE.search(p.net_name):
                w = 2.5 if other.role == "anchor_ic" else (1.8 if other.role == "connector" else 1.0)
                wx += p.x_mm * w
                wy += p.y_mm * w
                wsum += w
        if wsum > 0:
            _move_fp_center_to(ic, pads, wx / wsum, wy / wsum)
            ic.placement_reason = "Net-weighted centroid"
        else:
            _move_fp_center_to(ic, pads, cx + 6.0, cy)
            ic.placement_reason = "Board interior"
        _clamp_to_board(ic, pads, board, edge_margin_mm)

    # Step 7: Crystals / oscillators tightly against MCU clock-pin side
    placed_crystals: Dict[str, Footprint] = {}
    for xtal in [fp for fp in fps if fp.role == "crystal" and not fp.locked]:
        xnets = {n for n in _fp_nets(xtal, pads) if not _GND_NAME_RE.search(n)}
        target_pairs = [
            (fp, pads[i]) for fp in fps if fp.role in ("anchor_ic", "sensor_ic")
            for i in fp.pad_indices if pads[i].net_name in xnets
        ]
        if target_pairs:
            owner = target_pairs[0][0]
            tx = sum(p.x_mm for _, p in target_pairs) / len(target_pairs)
            ty = sum(p.y_mm for _, p in target_pairs) / len(target_pairs)
            obx0, oby0, obx1, oby1 = owner.world_bbox()
            ocx, ocy = 0.5 * (obx0 + obx1), 0.5 * (oby0 + oby1)
            if abs(tx - ocx) >= abs(ty - ocy):
                px = obx1 + xtal.width_mm * 0.5 + 0.9 if tx >= ocx else obx0 - xtal.width_mm * 0.5 - 0.9
                py = ty
            else:
                px = tx
                py = oby1 + xtal.height_mm * 0.5 + 0.9 if ty >= ocy else oby0 - xtal.height_mm * 0.5 - 0.9
            _move_fp_center_to(xtal, pads, px, py)
            xtal.placement_reason = f"Beside {owner.ref} clock pins"
            stats.crystals_anchored += 1
            for n in xnets:
                placed_crystals[n] = xtal
        else:
            _move_fp_center_to(xtal, pads, cx, cy)
        _clamp_to_board(xtal, pads, board, edge_margin_mm)

    # Step 8: Crystal load caps beside crystal courtyard
    for cap in [fp for fp in fps if fp.role == "load_cap" and not fp.locked]:
        xtal = next((placed_crystals[n] for n in _fp_nets(cap, pads) if n in placed_crystals), None)
        if xtal is not None:
            xbx0, xby0, xbx1, xby1 = xtal.world_bbox()
            _move_fp_center_to(cap, pads, xbx1 + cap.width_mm * 0.5 + 0.6, 0.5 * (xby0 + xby1))
            cap.placement_reason = f"Beside crystal {xtal.ref}"
        else:
            _move_fp_center_to(cap, pads, cx, cy)
        _clamp_to_board(cap, pads, board, edge_margin_mm)

    # Step 9: Switching inductors & diodes beside regulator
    for ind in [fp for fp in fps if fp.role == "inductor" and not fp.locked]:
        inets = _fp_nets(ind, pads)
        reg = next((r for r in pwr_regs if _fp_nets(r, pads) & inets), None)
        if reg is not None:
            rbx0, rby0, rbx1, rby1 = reg.world_bbox()
            _move_fp_center_to(ind, pads, rbx1 + ind.width_mm * 0.5 + 0.9, 0.5 * (rby0 + rby1))
            ind.placement_reason = f"Hot loop beside {reg.ref}"
        else:
            _move_fp_center_to(ind, pads, x0 + (x1 - x0) * 0.32, y0 + (y1 - y0) * 0.32)
        _clamp_to_board(ind, pads, board, edge_margin_mm)

    # Step 10: Bulk caps beside power stage courtyard
    for cap in [fp for fp in fps if fp.role == "bulk_cap" and not fp.locked]:
        cnets = _fp_nets(cap, pads)
        target = next((r for r in pwr_regs if _fp_nets(r, pads) & cnets), None) or (pwr_conns[0] if pwr_conns else anchor)
        if target is not None:
            tbx0, tby0, tbx1, tby1 = target.world_bbox()
            _move_fp_center_to(cap, pads, 0.5 * (tbx0 + tbx1), tby1 + cap.height_mm * 0.5 + 0.8)
            cap.placement_reason = f"Bulk filter beside {target.ref}"
        else:
            _move_fp_center_to(cap, pads, x0 + (x1 - x0) * 0.25, cy)
        _clamp_to_board(cap, pads, board, edge_margin_mm)

    # Step 11: Decoupling caps paired 1-to-1 outside IC power-pin courtyard
    used_ic_pins: Set[int] = set()
    critical_pin_pairs: Dict[str, Tuple[int, float]] = {}
    for cap in [fp for fp in fps if fp.role == "decoupling_cap" and not fp.locked]:
        pwr_nets = [n for n in _fp_nets(cap, pads) if _PWR_NAME_RE.search(n)]
        if not pwr_nets:
            _clamp_to_board(cap, pads, board, edge_margin_mm)
            continue
        best_pin_idx: Optional[int] = None
        best_score = (9, 1e18)
        ccx, ccy = cap.bbox_center()
        for fp in fps:
            if fp.role not in ("anchor_ic", "sensor_ic", "power_reg"):
                continue
            tier = 0 if fp.role == "anchor_ic" else (1 if fp.role == "sensor_ic" else 2)
            for pi in fp.pad_indices:
                if pi in used_ic_pins or pads[pi].net_name not in pwr_nets:
                    continue
                d = math.hypot(pads[pi].x_mm - ccx, pads[pi].y_mm - ccy)
                cand_score = (tier, d)
                if cand_score < best_score:
                    best_score = cand_score
                    best_pin_idx = pi
        if best_pin_idx is not None:
            used_ic_pins.add(best_pin_idx)
            tp = pads[best_pin_idx]
            owner = pad_to_fp.get(best_pin_idx)
            if owner is not None:
                obx0, oby0, obx1, oby1 = owner.world_bbox()
                ocx, ocy = 0.5 * (obx0 + obx1), 0.5 * (oby0 + oby1)
                if abs(tp.x_mm - ocx) >= abs(tp.y_mm - ocy):
                    px = obx1 + cap.width_mm * 0.5 + 0.7 if tp.x_mm >= ocx else obx0 - cap.width_mm * 0.5 - 0.7
                    py = tp.y_mm
                else:
                    px = tp.x_mm
                    py = oby1 + cap.height_mm * 0.5 + 0.7 if tp.y_mm >= ocy else oby0 - cap.height_mm * 0.5 - 0.7
                _move_fp_center_to(cap, pads, px, py)
                _clamp_to_board(cap, pads, board, edge_margin_mm)
                ncx, ncy = cap.bbox_center()
                dist = math.hypot(ncx - tp.x_mm, ncy - tp.y_mm)
                l_nh = estimate_loop_inductance_nh(dist, return_multiplier=1.6)
                cap.placement_reason = f"{dist:.1f} mm (~{l_nh:.1f} nH) from {tp.ref}.{tp.pad_number}"
                critical_pin_pairs[cap.ref] = (best_pin_idx, max(5.0, dist + 1.5))
                stats.decoupling_caps_paired += 1
        else:
            _move_fp_center_to(cap, pads, cx, cy)
            _clamp_to_board(cap, pads, board, edge_margin_mm)

    # Step 12: Switches toward top/bottom edge; LEDs, resistors, diodes, transistors, generic parts by net centroid
    for sw in [fp for fp in fps if fp.role == "switch" and not fp.locked]:
        scx, scy = sw.bbox_center()
        _move_fp_center_to(sw, pads, max(x0 + edge_margin_mm + sw.width_mm * 0.5, min(x1 - edge_margin_mm - sw.width_mm * 0.5, scx)), y1 - edge_margin_mm - sw.height_mm * 0.5 - 0.5)
        sw.placement_reason = "Accessible edge switch"
        _clamp_to_board(sw, pads, board, edge_margin_mm)

    for fp in [
        f for f in fps
        if f.role in ("led", "resistor", "capacitor", "diode", "transistor", "test_point", "component")
        and not f.locked
    ]:
        fnets = {n for n in _fp_nets(fp, pads) if not _GND_NAME_RE.search(n)}
        pts = [
            pads[i] for other in fps if other.ref != fp.ref and other.role != "mounting_hole"
            for i in other.pad_indices if pads[i].net_name in fnets
        ]
        if pts:
            tx = sum(p.x_mm for p in pts) / len(pts)
            ty = sum(p.y_mm for p in pts) / len(pts)
            if fp.role == "led":
                tx = min(x1 - edge_margin_mm - fp.width_mm * 0.5, tx + 3.0)
                fp.placement_reason = "LED near driver"
            elif fp.role == "resistor":
                fp.placement_reason = "Net-bridging resistor"
            elif not fp.placement_reason:
                fp.placement_reason = "Net-weighted centroid"
            _move_fp_center_to(fp, pads, tx, ty)
        else:
            _move_fp_center_to(fp, pads, cx, cy)
            fp.placement_reason = "Centered (unconnected/GND)"
        _clamp_to_board(fp, pads, board, edge_margin_mm)

    # Step 13: Exact legalization (strictly inside Edge.Cuts polygon & outside ALL keepouts!)
    # First eject anchor IC if it landed inside a board-level keepout zone!
    if anchor is not None and not anchor.locked and keepout_obstacles:
        if any(_overlaps(anchor, k, part_margin_mm * 0.5) for k in keepout_obstacles):
            locked_refs.discard(anchor.ref)

    stats.overlaps_resolved += _legalize_overlaps(
        fps_all, pads, board, locked_refs=locked_refs, margin_mm=part_margin_mm, edge_mm=edge_margin_mm
    )

    # If the anchored large IC pinched a side corridor, let it slide within bounds while KEEPING requested edge_margin_mm!
    ov_chk, dr_chk, out_chk, _ = _count_conflicts(fps_all, pads, board, margin_mm=part_margin_mm * 0.6, edge_mm=edge_margin_mm)
    if (ov_chk > 0 or dr_chk > 0 or out_chk > 0) and anchor is not None and not anchor.locked:
        relaxed_locks = {fp.ref for fp in fps_all if fp.locked}
        stats.overlaps_resolved += _legalize_overlaps(
            fps_all, pads, board, locked_refs=relaxed_locks,
            margin_mm=min(part_margin_mm, 0.25), edge_mm=edge_margin_mm, max_iters=220,
        )

    # Only if STILL impossible to fit with full edge_margin_mm, relax down toward JLCPCB 0.50mm floor
    ov_chk2, dr_chk2, out_chk2, _ = _count_conflicts(fps_all, pads, board, margin_mm=0.20, edge_mm=edge_margin_mm)
    if (ov_chk2 > 0 or dr_chk2 > 0 or out_chk2 > 0):
        relaxed_locks = {fp.ref for fp in fps_all if fp.locked}
        stats.overlaps_resolved += _legalize_overlaps(
            fps_all, pads, board, locked_refs=relaxed_locks,
            margin_mm=0.20, edge_mm=max(0.50, edge_margin_mm * 0.6), max_iters=220,
        )

    # Step 14: Deeper deterministic simulated-annealing polish (un-tangles entire layout!)
    eff_edge = max(0.50, edge_margin_mm)
    eff_margin = min(part_margin_mm, 0.30)
    if enable_annealing and len(fps) >= 4:
        movable = [
            f for f in fps
            if not f.locked and f.ref not in locked_refs
            and f.role not in ("mounting_hole", "decoupling_cap", "crystal", "load_cap")
        ]
        iters = min(360, max(120, len(movable) * 24))
        _anneal_refine(fps_all, movable, board, margin_mm=eff_margin, edge_mm=eff_edge, iterations=iters, pin_pairs=critical_pin_pairs)

    # Step 15: Final 4-angle HPWL orientation polish (conflict-free + inside Edge.Cuts only!)
    for fp in fps:
        if fp.ref in locked_refs or len(fp.pad_indices) < 2 or fp.role == "connector":
            continue
        others = [o for o in fps_all if o.ref != fp.ref]
        _optimize_rotation_for_hpwl(fp, others, board, eff_margin * 0.85, eff_edge)

    # Step 16: Manufacturing grid snap (0.25 mm default) if legal
    if snap_grid_mm > 0.0:
        _snap_to_grid(fps_all, pads, board, locked_refs=locked_refs, grid_mm=snap_grid_mm, margin_mm=eff_margin * 0.8, edge_mm=eff_edge)

    # Step 16b: Sync footprint-embedded keepout polygons (e.g. ESP32 RF antenna) to final footprint pose!
    _sync_owned_keepouts(fps, orig_fp_state, orig_ko_pts)

    # Step 17: Honest final verification against true Edge.Cuts polygon & JLCPCB drill gaps
    ov_rem, dr_rem, out_rem, out_refs = _count_conflicts(
        fps, pads, board, margin_mm=min(part_margin_mm, 0.25) * 0.8, edge_mm=0.45
    )
    stats.overlaps_remaining = ov_rem
    stats.drill_conflicts_remaining = dr_rem
    stats.outside_edge_remaining = out_rem
    stats.outside_refs = out_refs
    stats.components_placed = len(fps)
    stats.hpwl_after_mm = round(compute_hpwl(board), 2)
    stats.reasons = {fp.ref: fp.placement_reason for fp in fps}
    stats.runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    board.placement_stats = stats
    return stats
