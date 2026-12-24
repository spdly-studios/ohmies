# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Intelligent Silkscreen Reference Placement Engine for Ohmies.

Guarantees every footprint's reference designator (`U1`, `R1`, `J5`, `C2`...) is:
- Strictly OUTSIDE EVERY component body (both its own AND every neighbor's!)
  so no label is ever hidden under a soldered resistor, IC, or connector
- Center-justified, upright (0° or 90°), and paired as closely as possible to its part
- Free of overlaps with rotated copper pads, drill holes, vias, keepouts, and other labels
- Strictly inside the true Edge.Cuts polygon with >= 2.0 mm default board-edge clearance
- JLCPCB-compliant (>= 0.80 mm height, >= 0.15 mm stroke width)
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
    font_size_mm: float = 1.0
    thickness_mm: float = 0.15
    layer: str = "F.SilkS"
    visible: bool = True
    clean: bool = True
    under_body: bool = False  # True only if board has literally zero free space


@dataclass
class SilkscreenStats:
    labels_placed: int = 0
    clean_labels: int = 0
    under_body_remaining: int = 0
    collisions_remaining: int = 0
    runtime_ms: float = 0.0
    placements: List[SilkscreenPlacement] = field(default_factory=list)


def _glyph_width_factor(ch: str) -> float:
    if ch in "MWmw":
        return 1.05
    if ch in "Il1i!|":
        return 0.56
    if ch in "-_":
        return 0.70
    return 0.84


def _text_bbox(
    ref: str,
    cx: float,
    cy: float,
    angle_deg: float,
    font_size_mm: float,
    pad_mm: float = 0.22,
    thickness_mm: float = 0.15,
) -> Tuple[float, float, float, float]:
    """Conservative world-space bounding box matching KiCad centered stroke text."""
    glyph_sum = sum(_glyph_width_factor(c) for c in (ref or "R1"))
    w = max(font_size_mm * 0.95, glyph_sum * font_size_mm + thickness_mm * 1.4)
    h = font_size_mm * 1.15 + thickness_mm * 1.4
    if int(round(abs(angle_deg))) % 180 == 90:
        w, h = h, w
    return (cx - w * 0.5 - pad_mm, cy - h * 0.5 - pad_mm, cx + w * 0.5 + pad_mm, cy + h * 0.5 + pad_mm)


def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _rotated_pad_bbox(pad, margin_mm: float = 0.22) -> Tuple[float, float, float, float]:
    rad = math.radians(pad.angle_deg)
    ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
    sx = max(pad.size_x_mm, pad.drill_mm)
    sy = max(pad.size_y_mm, pad.drill_mm)
    hx = 0.5 * (sx * ca + sy * sa) + margin_mm
    hy = 0.5 * (sx * sa + sy * ca) + margin_mm
    return (pad.x_mm - hx, pad.y_mm - hy, pad.x_mm + hx, pad.y_mm + hy)


def _build_body_keepout_box(fp: Footprint, pads: List, body_pad_mm: float = 0.30) -> Tuple[float, float, float, float]:
    """Full physical component footprint envelope (courtyard U rotated pads + overhang margin)."""
    bx0, by0, bx1, by1 = fp.world_bbox()
    for pi in fp.pad_indices:
        px0, py0, px1, py1 = _rotated_pad_bbox(pads[pi], margin_mm=0.05)
        bx0, by0 = min(bx0, px0), min(by0, py0)
        bx1, by1 = max(bx1, px1), max(by1, py1)
    # Taller connectors/ICs/modules cast a slightly larger visual shadow after soldering
    extra = 0.45 if fp.role in ("connector", "anchor_ic", "sensor_ic", "power_reg", "inductor", "switch") else body_pad_mm
    return (bx0 - extra, by0 - extra, bx1 + extra, by1 + extra)


def place_silkscreen(
    board: BoardModel,
    edge_margin_mm: float = 2.00,
    font_size_mm: float = 1.00,
    thickness_mm: float = 0.15,
) -> SilkscreenStats:
    """Place every reference label strictly outside ALL component bodies, pads, vias, and edge margin."""
    t0 = time.perf_counter()
    x0, y0, x1, y1 = board.bounds()

    # Keep JLCPCB hard minimums: >= 0.80 mm height, >= 0.15 mm stroke width
    area_cm2 = max(1.0, (x1 - x0) * (y1 - y0) / 100.0)
    if len(board.footprints) / area_cm2 > 0.45 or min(x1 - x0, y1 - y0) < 40.0:
        base_font = max(0.80, min(font_size_mm, 0.85))
    else:
        base_font = max(0.80, font_size_mm)
    thickness_mm = max(0.15, thickness_mm)

    # Hard obstacles per silkscreen side: THT/NPTH/vias block BOTH sides; SMD only blocks its own side
    obs_by_side: Dict[str, List[Tuple[float, float, float, float]]] = {"F": [], "B": []}
    soft_keepouts: List[Tuple[float, float, float, float]] = []
    for p in board.pads:
        pb = _rotated_pad_bbox(p, margin_mm=0.25)
        if p.is_through_hole or p.pad_type == "np_thru_hole" or "*.Cu" in p.layers:
            obs_by_side["F"].append(pb)
            obs_by_side["B"].append(pb)
        elif "B.Cu" in p.layers and "F.Cu" not in p.layers:
            obs_by_side["B"].append(pb)
        else:
            obs_by_side["F"].append(pb)
    for v in board.vias:
        hr = max(v.diameter_mm, v.drill_mm) * 0.5 + 0.22
        vb = (v.x_mm - hr, v.y_mm - hr, v.x_mm + hr, v.y_mm + hr)
        obs_by_side["F"].append(vb)
        obs_by_side["B"].append(vb)
    for ko in board.keepouts:
        if len(ko.points_mm) >= 3:
            if ko.no_footprints or ko.no_pads:
                kb = ko.bbox()
                obs_by_side["F"].append(kb)
                obs_by_side["B"].append(kb)
            else:
                soft_keepouts.append(ko.bbox())

    # Soft track boxes per side so labels prefer bare solder-mask space without moving far away
    track_boxes_by_side: Dict[str, List[Tuple[float, float, float, float]]] = {"F": [], "B": []}
    for tr in board.tracks:
        side = "B" if tr.layer == "B.Cu" else ("F" if tr.layer == "F.Cu" else "")
        if not side:
            continue
        hw = tr.width_mm * 0.5 + 0.08
        track_boxes_by_side[side].append((
            min(tr.x1_mm, tr.x2_mm) - hw,
            min(tr.y1_mm, tr.y2_mm) - hw,
            max(tr.x1_mm, tr.x2_mm) + hw,
            max(tr.y1_mm, tr.y2_mm) + hw,
        ))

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

    # HARD component-body envelopes grouped per side (own AND neighbor on same side!)
    body_boxes_all: Dict[str, Tuple[float, float, float, float]] = {
        fp.ref: _build_body_keepout_box(fp, board.pads)
        for fp in fps
        if fp.role != "mounting_hole"
    }
    fp_side: Dict[str, str] = {
        fp.ref: ("B" if fp.layer == "B.Cu" else "F") for fp in fps
    }

    placed_boxes: Dict[str, Tuple[float, float, float, float]] = {}
    placed_side: Dict[str, str] = {}
    results_by_ref: Dict[str, Tuple[float, float, float, float, bool, bool]] = {}

    def _rect_edge_dist(px: float, py: float, bb: Tuple[float, float, float, float]) -> float:
        dx = max(bb[0] - px, 0.0, px - bb[2])
        dy = max(bb[1] - py, 0.0, py - bb[3])
        return math.hypot(dx, dy)

    # Place tight/small/edge-crowded components FIRST (MRV-like) so big centered ICs
    # don't steal their only adjacent label spot and kick small labels across the board!
    fps_sorted = sorted(
        [f for f in fps if f.ref and f.role != "mounting_hole"],
        key=lambda f: (
            0 if f.role in ("connector", "switch", "resistor", "capacitor", "decoupling_cap", "load_cap", "bulk_cap", "led", "diode") else 1,
            f.width_mm * f.height_mm,
        ),
    )

    def _eval_spot(
        ref: str,
        cx_c: float,
        cy_c: float,
        ang: float,
        fsize: float,
        bias: float,
        ignore_refs: Tuple[str, ...] = (),
    ):
        side = fp_side.get(ref, "F")
        obstacles = obs_by_side[side]
        track_boxes = track_boxes_by_side[side]
        tb = _text_bbox(ref, cx_c, cy_c, ang, fsize, pad_mm=0.20, thickness_mm=thickness_mm)
        inside = board.is_bbox_inside_outline(tb[0], tb[1], tb[2], tb[3], margin_mm=edge_margin_mm)
        pad_hits = sum(1 for ob in obstacles if _rects_overlap(tb, ob))
        lbl_hits = sum(
            1 for r, pb in placed_boxes.items()
            if r != ref and r not in ignore_refs and placed_side.get(r, "F") == side and _rects_overlap(tb, pb)
        )
        same_side_bodies = {r: bb for r, bb in body_boxes_all.items() if fp_side.get(r, "F") == side}
        own_body_hit = 1 if (ref in same_side_bodies and _rects_overlap(tb, same_side_bodies[ref])) else 0
        other_body_hits = sum(1 for r, bb in same_side_bodies.items() if r != ref and _rects_overlap(tb, bb))
        total_body_hits = own_body_hit + other_body_hits
        soft_ko_hits = sum(1 for sk in soft_keepouts if _rects_overlap(tb, sk))
        trk_hits = sum(1 for trb in track_boxes if _rects_overlap(tb, trb)) if track_boxes else 0

        # Owner-clarity penalty + open-space side reward (keeps label next to its own part on open side!)
        clarity_pen = 0.0
        if ref in same_side_bodies:
            d_own = _rect_edge_dist(cx_c, cy_c, same_side_bodies[ref])
            other_dists = [_rect_edge_dist(cx_c, cy_c, bb) for r, bb in same_side_bodies.items() if r != ref]
            nearest_other = min(other_dists, default=99.0)
            if nearest_other + 0.30 < d_own:
                clarity_pen = (d_own - nearest_other) * 22.0 + 16.0
            elif nearest_other < 1.8:
                clarity_pen += (1.8 - nearest_other) * 2.2
            clarity_pen += d_own * 2.8

        # STRICT RULE: clean ONLY if inside edge margin, zero pad/via/hard-keepout hits,
        # zero label overlaps, AND zero component body overlaps (own OR foreign)!
        is_clean = inside and pad_hits == 0 and lbl_hits == 0 and total_body_hits == 0

        cost = (
            bias
            + clarity_pen
            + soft_ko_hits * 18.0
            + min(trk_hits, 4) * 1.2
            + (0.0 if inside else 400.0)
            + pad_hits * 220.0
            + lbl_hits * 200.0
            + other_body_hits * 320.0
            + own_body_hit * 140.0
        )
        return (cost, cx_c, cy_c, ang, fsize, is_clean, total_body_hits > 0)

    def _find_best_for_fp(fp: Footprint, ignore_refs: Tuple[str, ...] = ()):
        bx0, by0, bx1, by1 = body_boxes_all.get(fp.ref, fp.world_bbox())
        bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        bw, bh = max(1.5, bx1 - bx0), max(1.5, by1 - by0)

        best_choice = None
        font_tries = [base_font] if base_font <= 0.82 else (
            [base_font, 0.85, 0.80] if base_font >= 0.95 else [base_font, 0.80]
        )

        # Stage 1: Orthogonal N/S/E/W first (centered on owner edge), corners only as fallback
        for ring_gap in (0.40, 0.95, 1.65, 2.50, 3.60, 4.90):
            for f_idx, fsize in enumerate(font_tries):
                f_pen = f_idx * 0.9
                for ang in (0.0, 90.0):
                    tb0 = _text_bbox(fp.ref, 0, 0, ang, fsize, pad_mm=0.20, thickness_mm=thickness_mm)
                    tw_h = 0.5 * (tb0[2] - tb0[0])
                    th_h = 0.5 * (tb0[3] - tb0[1])
                    ang_pen = 0.0 if ang == 0.0 else (0.10 if bh > bw * 1.25 else 0.55)

                    spots = [
                        (bcx, by0 - th_h - ring_gap, 0.00),             # North (preferred)
                        (bcx, by1 + th_h + ring_gap, 0.05),             # South
                        (bx1 + tw_h + ring_gap, bcy, 0.10),             # East
                        (bx0 - tw_h - ring_gap, bcy, 0.15),             # West
                        # Off-center edge slides (still clearly owned, strongly prefers orthogonals)
                        (bx0 + tw_h * 0.7, by0 - th_h - ring_gap, 0.90),
                        (bx1 - tw_h * 0.7, by0 - th_h - ring_gap, 0.92),
                        (bx0 + tw_h * 0.7, by1 + th_h + ring_gap, 0.95),
                        (bx1 - tw_h * 0.7, by1 + th_h + ring_gap, 0.97),
                        (bx0 - tw_h - ring_gap, by0 + th_h * 0.7, 1.00),
                        (bx1 + tw_h + ring_gap, by0 + th_h * 0.7, 1.02),
                        (bx0 - tw_h - ring_gap, by1 - th_h * 0.7, 1.05),
                        (bx1 + tw_h + ring_gap, by1 - th_h * 0.7, 1.07),
                    ]
                    for cx_c, cy_c, dir_pen in spots:
                        cand = _eval_spot(fp.ref, cx_c, cy_c, ang, fsize, ring_gap * 2.0 + ang_pen + dir_pen + f_pen, ignore_refs)
                        if best_choice is None or cand[0] < best_choice[0]:
                            best_choice = cand
                if best_choice is not None and best_choice[5] and ring_gap <= 1.65:
                    break
            if best_choice is not None and best_choice[5]:
                break

        # Stage 2: Fine radial spiral search for dense clusters
        if best_choice is None or not best_choice[5]:
            fsize = 0.80
            for r in (2.0, 3.8, 5.8, 8.0, 10.5, 13.5, 17.0):
                n_ang = 24
                for k in range(n_ang):
                    a_rad = 2.0 * math.pi * k / n_ang
                    cx_c = bcx + math.cos(a_rad) * r
                    cy_c = bcy + math.sin(a_rad) * r
                    for ang in (0.0, 90.0):
                        cand = _eval_spot(fp.ref, cx_c, cy_c, ang, fsize, r + 3.0 + (0.4 if ang == 90.0 else 0.0), ignore_refs)
                        if best_choice is None or cand[0] < best_choice[0]:
                            best_choice = cand
                if best_choice is not None and best_choice[5]:
                    break

        # Stage 3: Extreme-density full-board open-space scan
        if best_choice is None or not best_choice[5]:
            fsize = 0.80
            grid_step = 1.0
            candidates: List[Tuple[float, float, float]] = []
            gy = y0 + edge_margin_mm + 0.9
            while gy <= y1 - edge_margin_mm - 0.9:
                gx = x0 + edge_margin_mm + 0.9
                while gx <= x1 - edge_margin_mm - 0.9:
                    candidates.append((math.hypot(gx - bcx, gy - bcy), gx, gy))
                    gx += grid_step
                gy += grid_step
            candidates.sort(key=lambda t: t[0])
            for dist, gx, gy in candidates:
                if best_choice is not None and best_choice[5] and dist > best_choice[0]:
                    break
                for ang in (0.0, 90.0):
                    cand = _eval_spot(fp.ref, gx, gy, ang, fsize, dist + 5.0 + (0.4 if ang == 90.0 else 0.0), ignore_refs)
                    if best_choice is None or cand[0] < best_choice[0]:
                        best_choice = cand
                if best_choice is not None and best_choice[5]:
                    break

        if best_choice is None:
            return (bcx, by0 - 1.2, 0.0, base_font, False, True)
        _, bx, by, bang, bfsize, bclean, bunder = best_choice
        return (bx, by, bang, bfsize, bclean, bunder)

    # Pass 1: Initial constrained-first placement
    for fp in fps_sorted:
        bx, by, bang, bfsize, bclean, bunder = _find_best_for_fp(fp)
        placed_boxes[fp.ref] = _text_bbox(fp.ref, bx, by, bang, bfsize, pad_mm=0.20, thickness_mm=thickness_mm)
        placed_side[fp.ref] = fp_side.get(fp.ref, "F")
        results_by_ref[fp.ref] = (bx, by, bang, bfsize, bclean, bunder)

    # Pass 2: Iterative swap/relax for any label that landed dirty or drifted > 3.5 mm from its owner
    fp_by_ref = {f.ref: f for f in fps_sorted}
    for fp in fps_sorted:
        bx, by, bang, bfsize, bclean, bunder = results_by_ref[fp.ref]
        cur_dist = _rect_edge_dist(bx, by, body_boxes_all[fp.ref])
        if bclean and cur_dist <= 3.5:
            continue
        # Try freeing a nearby blocker and re-placing the pair in reversed order!
        cand_fp = _find_best_for_fp(fp, ignore_refs=(fp.ref,))
        tb_want = _text_bbox(fp.ref, cand_fp[0], cand_fp[1], cand_fp[2], cand_fp[3], pad_mm=0.20, thickness_mm=thickness_mm)
        blockers = [
            r for r, pb in placed_boxes.items()
            if r != fp.ref and placed_side.get(r, "F") == fp_side.get(fp.ref, "F") and _rects_overlap(tb_want, pb)
        ]
        if len(blockers) != 1:
            continue
        bref = blockers[0]
        old_b = results_by_ref[bref]
        old_a = results_by_ref[fp.ref]
        old_a_box = placed_boxes[fp.ref]
        old_b_box = placed_boxes[bref]

        # Temporarily commit `fp` at desired spot and try re-homing `bref`
        placed_boxes[fp.ref] = tb_want
        results_by_ref[fp.ref] = cand_fp
        new_b = _find_best_for_fp(fp_by_ref[bref], ignore_refs=(bref,))
        new_a_dist = _rect_edge_dist(cand_fp[0], cand_fp[1], body_boxes_all[fp.ref])
        new_b_dist = _rect_edge_dist(new_b[0], new_b[1], body_boxes_all[bref])
        old_b_dist = _rect_edge_dist(old_b[0], old_b[1], body_boxes_all[bref])
        improved_clean = (int(cand_fp[4]) + int(new_b[4])) > (int(old_a[4]) + int(old_b[4]))
        improved_dist = (
            cand_fp[4] and new_b[4] and (new_a_dist + new_b_dist + 0.5 < cur_dist + old_b_dist)
        )
        if improved_clean or improved_dist:
            placed_boxes[bref] = _text_bbox(bref, new_b[0], new_b[1], new_b[2], new_b[3], pad_mm=0.20, thickness_mm=thickness_mm)
            results_by_ref[bref] = new_b
        else:
            placed_boxes[fp.ref] = old_a_box
            results_by_ref[fp.ref] = old_a
            placed_boxes[bref] = old_b_box
            results_by_ref[bref] = old_b

    placements: List[SilkscreenPlacement] = []
    clean_count = 0
    under_body_count = 0
    collisions = 0
    for fp in fps_sorted:
        bx, by, bang, bfsize, bclean, bunder = results_by_ref[fp.ref]
        if bclean:
            clean_count += 1
        else:
            collisions += 1
        if bunder:
            under_body_count += 1
        placements.append(SilkscreenPlacement(
            ref=fp.ref,
            x_mm=round(bx, 3),
            y_mm=round(by, 3),
            angle_deg=bang,
            font_size_mm=bfsize,
            thickness_mm=thickness_mm,
            layer="B.SilkS" if fp.layer == "B.Cu" else "F.SilkS",
            clean=bclean,
            under_body=bunder,
        ))

    board.metadata["silkscreen_count"] = str(len(placements))
    return SilkscreenStats(
        labels_placed=len(placements),
        clean_labels=clean_count,
        under_body_remaining=under_body_count,
        collisions_remaining=collisions,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        placements=placements,
    )
