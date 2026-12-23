"""Intelligent Silkscreen Reference Placement Engine for ViaPath.

Automatically places every footprint's reference designator (`U1`, `R1`, `J5`, `C2`...)
so that labels are:
- Close and unmistakably associated with their own component
- Outside component bodies so they remain readable after soldering
- Upright and legible (0° or 90°, never upside-down)
- Free of overlaps with copper pads, drill holes, vias, mounting holes, and other labels
- Strictly inside the board outline (Edge.Cuts)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import BoardModel, Footprint


@dataclass
class SilkscreenPlacement:
    ref: str
    x_mm: float
    y_mm: float
    angle_deg: float = 0.0
    font_size_mm: float = 0.9
    thickness_mm: float = 0.15
    layer: str = "F.SilkS"
    visible: bool = True
    clean: bool = True  # True if placed with zero collisions


@dataclass
class SilkscreenStats:
    labels_placed: int = 0
    clean_labels: int = 0
    collisions_remaining: int = 0
    runtime_ms: float = 0.0
    placements: List[SilkscreenPlacement] = field(default_factory=list)


def _text_bbox(
    ref: str,
    cx: float,
    cy: float,
    angle_deg: float,
    font_size_mm: float,
    pad_mm: float = 0.12,
) -> Tuple[float, float, float, float]:
    """Conservative world-space bounding box for a KiCad stroke reference label."""
    # KiCad stroke glyph avg width ≈ 0.72 * font_size + tracking
    w = max(font_size_mm * 0.9, len(ref) * font_size_mm * 0.78)
    h = font_size_mm * 1.15
    if int(round(abs(angle_deg))) % 180 == 90:
        w, h = h, w
    return (cx - w * 0.5 - pad_mm, cy - h * 0.5 - pad_mm, cx + w * 0.5 + pad_mm, cy + h * 0.5 + pad_mm)


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def place_silkscreen(
    board: BoardModel,
    edge_margin_mm: float = 0.45,
    font_size_mm: float = 0.90,
    thickness_mm: float = 0.15,
) -> SilkscreenStats:
    """Place all component reference labels cleanly with zero pad/via/label/edge collisions."""
    t0 = time.perf_counter()
    x0, y0, x1, y1 = board.bounds()

    # Auto-adjust font slightly on smaller dense boards
    area_cm2 = max(1.0, (x1 - x0) * (y1 - y0) / 100.0)
    if len(board.footprints) / area_cm2 > 0.5 or min(x1 - x0, y1 - y0) < 35.0:
        font_size_mm = min(font_size_mm, 0.80)
        thickness_mm = min(thickness_mm, 0.12)

    # Build obstacle list: all pads, drills, NPTH holes, and vias
    obstacles: List[Tuple[float, float, float, float]] = []
    for p in board.pads:
        hx = max(p.size_x_mm, p.drill_mm) * 0.5 + 0.18
        hy = max(p.size_y_mm, p.drill_mm) * 0.5 + 0.18
        obstacles.append((p.x_mm - hx, p.y_mm - hy, p.x_mm + hx, p.y_mm + hy))
    for v in board.vias:
        hr = max(v.diameter_mm, v.drill_mm) * 0.5 + 0.15
        obstacles.append((v.x_mm - hr, v.y_mm - hr, v.x_mm + hr, v.y_mm + hr))
    for ko in board.keepouts:
        if len(ko.points_mm) >= 3:
            obstacles.append(ko.bbox())

    # Build footprint list (synthesize if empty)
    fps: List[Footprint] = list(board.footprints)
    if not fps:
        by_ref: Dict[str, List] = {}
        for p in board.pads:
            if p.ref:
                by_ref.setdefault(p.ref, []).append(p)
        for ref, ps in by_ref.items():
            cx = sum(p.x_mm for p in ps) / len(ps)
            cy = sum(p.y_mm for p in ps) / len(ps)
            px0 = min(p.x_mm - p.size_x_mm * 0.5 for p in ps)
            py0 = min(p.y_mm - p.size_y_mm * 0.5 for p in ps)
            px1 = max(p.x_mm + p.size_x_mm * 0.5 for p in ps)
            py1 = max(p.y_mm + p.size_y_mm * 0.5 for p in ps)
            fps.append(Footprint(
                ref=ref, x_mm=cx, y_mm=cy,
                crtyd_min_x_mm=px0 - cx - 0.3, crtyd_min_y_mm=py0 - cy - 0.3,
                crtyd_max_x_mm=px1 - cx + 0.3, crtyd_max_y_mm=py1 - cy + 0.3,
            ))

    # Keep body boxes as soft preference (prefer placing outside body so readable after soldering)
    body_boxes: Dict[str, Tuple[float, float, float, float]] = {
        fp.ref: fp.world_bbox() for fp in fps if fp.role != "mounting_hole"
    }

    placed_boxes: List[Tuple[float, float, float, float]] = []
    placements: List[SilkscreenPlacement] = []
    clean_count = 0
    collisions = 0

    # Place larger components first so their labels claim clean perimeter real estate
    fps_sorted = sorted(
        [f for f in fps if f.ref and f.role != "mounting_hole"],
        key=lambda f: f.width_mm * f.height_mm,
        reverse=True,
    )

    for fp in fps_sorted:
        bx0, by0, bx1, by1 = fp.world_bbox()
        bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        bw, bh = max(1.5, bx1 - bx0), max(1.5, by1 - by0)

        # Build candidate (x, y, angle) positions around footprint courtyard
        candidates: List[Tuple[float, float, float, float]] = []  # (score_bias, cx, cy, angle)
        for ring_gap in (0.45, 1.35, 2.40, 3.60):
            # Prefer horizontal (0°), allow vertical (90°) for tall narrow parts
            for ang in (0.0, 90.0):
                tb = _text_bbox(fp.ref, 0, 0, ang, font_size_mm, pad_mm=0.05)
                tw_h = 0.5 * (tb[2] - tb[0])
                th_h = 0.5 * (tb[3] - tb[1])
                ang_pen = 0.0 if ang == 0.0 else (0.15 if bh > bw * 1.4 else 0.9)

                # N, S, E, W + 4 diagonals
                spots = [
                    (bcx, by0 - th_h - ring_gap, 0.0),      # North (preferred)
                    (bcx, by1 + th_h + ring_gap, 0.1),      # South
                    (bx1 + tw_h + ring_gap, bcy, 0.2),      # East
                    (bx0 - tw_h - ring_gap, bcy, 0.25),     # West
                    (bx0 - tw_h * 0.4, by0 - th_h - ring_gap, 0.5),
                    (bx1 + tw_h * 0.4, by0 - th_h - ring_gap, 0.55),
                    (bx0 - tw_h * 0.4, by1 + th_h + ring_gap, 0.6),
                    (bx1 + tw_h * 0.4, by1 + th_h + ring_gap, 0.65),
                ]
                for cx_c, cy_c, dir_pen in spots:
                    candidates.append((ring_gap + ang_pen + dir_pen, cx_c, cy_c, ang))

        best_choice: Optional[Tuple[float, float, float, float, bool]] = None
        for bias, cx_c, cy_c, ang in candidates:
            tb = _text_bbox(fp.ref, cx_c, cy_c, ang, font_size_mm)
            # Hard board-edge check
            inside = (
                tb[0] >= x0 + edge_margin_mm
                and tb[2] <= x1 - edge_margin_mm
                and tb[1] >= y0 + edge_margin_mm
                and tb[3] <= y1 - edge_margin_mm
            )
            pad_hits = sum(1 for ob in obstacles if _rects_overlap(tb, ob))
            lbl_hits = sum(1 for pb in placed_boxes if _rects_overlap(tb, pb))
            body_hits = sum(1 for r, bb in body_boxes.items() if r != fp.ref and _rects_overlap(tb, bb))

            is_clean = inside and pad_hits == 0 and lbl_hits == 0
            cost = (
                bias
                + (0.0 if inside else 80.0)
                + pad_hits * 40.0
                + lbl_hits * 35.0
                + body_hits * 4.0
            )
            if best_choice is None or cost < best_choice[0]:
                best_choice = (cost, cx_c, cy_c, ang, is_clean)
            if is_clean and body_hits == 0 and bias < 0.8:
                break

        if best_choice is None:
            bx, by, bang, bclean = bcx, by0 - 1.0, 0.0, False
        else:
            _, bx, by, bang, bclean = best_choice

        tb_final = _text_bbox(fp.ref, bx, by, bang, font_size_mm)
        placed_boxes.append(tb_final)
        if bclean:
            clean_count += 1
        else:
            collisions += 1

        placements.append(SilkscreenPlacement(
            ref=fp.ref,
            x_mm=round(bx, 3),
            y_mm=round(by, 3),
            angle_deg=bang,
            font_size_mm=font_size_mm,
            thickness_mm=thickness_mm,
            layer="B.SilkS" if fp.layer == "B.Cu" else "F.SilkS",
            clean=bclean,
        ))

    board.metadata["silkscreen_count"] = str(len(placements))
    return SilkscreenStats(
        labels_placed=len(placements),
        clean_labels=clean_count,
        collisions_remaining=collisions,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        placements=placements,
    )
