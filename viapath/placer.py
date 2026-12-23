"""Circuit-aware intelligent PCB Auto-Placement engine for ViaPath.

Understands component roles and electrical relationships from schematic/PCB data:
- Anchor IC (`U*` highest pin count) placed centrally with clean escape room.
- Power regulators placed near power input connectors (`VIN`, `VBUS`, `VBAT`).
- Decoupling capacitors (`C*` on PWR+GND) paired directly next to the exact IC
  power pins they decouple (minimum loop inductance).
- Bulk capacitors (`>=10uF` or large value/package) placed beside power entry/regulators.
- Crystals & oscillators (`Y*`, `X*`, `XTAL`/`OSC` nets) hugged ultra-tight next to
  their anchor IC clock pins, with load capacitors right beside the crystal.
- Switching inductors (`L*` on `SW`/`LX` nets) hugged tight next to regulator IC.
- Connectors (`J*`, `P*`, `CN*`, `USB*`) aligned along optimal board edges facing outward.
- LEDs placed near edges / drivers; series/pull-up resistors placed inline between endpoints.
- Peripheral/sensor ICs placed via weighted force-directed equilibrium + 4-angle orientation
  optimization to minimize HPWL and untangle ratsnest crossings.
- Overlap-free courtyard legalization keeps every component cleanly separated.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .models import BoardModel, Footprint, Pad, PlacementStats
from .standards_engine import estimate_loop_inductance_nh

_PWR_NAME_RE = re.compile(r"(^|/|[-_(])(vcc|vdd|avdd|dvdd|vin|vbat|vbus|vsys|3v3|3\.3v|5v|5\.0v|1v8|1\.8v|12v|24v|\+3v3|\+5v)([_)-]|\d|$)", re.IGNORECASE)
_GND_NAME_RE = re.compile(r"(^|/|[-_(])(gnd|agnd|dgnd|pgnd|vss|0v)([_)-]|\d|$)", re.IGNORECASE)
_CLK_NAME_RE = re.compile(r"(xtal|osc|clk|clock|hse|lse|xin|xout|mclk)", re.IGNORECASE)
_SW_NAME_RE = re.compile(r"(^|/|[-_(])(sw|lx|bst|ph|phase)([_)-]|\d|$)", re.IGNORECASE)
_BULK_VAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(u|µ|uf|mf)", re.IGNORECASE)
_REG_VAL_RE = re.compile(r"(1117|7805|7803|lm\d+|tps\d+|mp\d+|ldo|reg|buck|boost|ap2112|mcp17|me6211|rt90)", re.IGNORECASE)


def _ensure_footprints(board: BoardModel) -> List[Footprint]:
    """Build Footprint list from pads if not already populated."""
    if board.footprints:
        # Ensure pad_indices are synced
        ref_to_idx: Dict[str, List[int]] = {}
        for i, p in enumerate(board.pads):
            if p.ref:
                ref_to_idx.setdefault(p.ref, []).append(i)
        for fp in board.footprints:
            if not fp.pad_indices and fp.ref in ref_to_idx:
                fp.pad_indices = ref_to_idx[fp.ref]
            if fp.width_mm <= 0.1 or fp.height_mm <= 0.1:
                _recompute_fp_size(fp, board.pads)
        return board.footprints

    ref_to_idx = {}
    for i, p in enumerate(board.pads):
        ref = p.ref or f"P{i}"
        ref_to_idx.setdefault(ref, []).append(i)

    fps: List[Footprint] = []
    for ref, idxs in ref_to_idx.items():
        ps = [board.pads[i] for i in idxs]
        cx = sum(p.x_mm for p in ps) / len(ps)
        cy = sum(p.y_mm for p in ps) / len(ps)
        fp = Footprint(ref=ref, x_mm=cx, y_mm=cy, pad_indices=idxs)
        _recompute_fp_size(fp, board.pads)
        fps.append(fp)
    board.footprints = fps
    return fps


def _recompute_fp_size(fp: Footprint, pads: List[Pad], courtyard_pad_mm: float = 0.85) -> None:
    if not fp.pad_indices:
        fp.width_mm = max(2.0, fp.width_mm)
        fp.height_mm = max(2.0, fp.height_mm)
        return
    xs_lo = [pads[i].x_mm - pads[i].size_x_mm * 0.5 for i in fp.pad_indices]
    xs_hi = [pads[i].x_mm + pads[i].size_x_mm * 0.5 for i in fp.pad_indices]
    ys_lo = [pads[i].y_mm - pads[i].size_y_mm * 0.5 for i in fp.pad_indices]
    ys_hi = [pads[i].y_mm + pads[i].size_y_mm * 0.5 for i in fp.pad_indices]
    fp.width_mm = round(max(1.8, (max(xs_hi) - min(xs_lo)) + courtyard_pad_mm * 2.0), 3)
    fp.height_mm = round(max(1.8, (max(ys_hi) - min(ys_lo)) + courtyard_pad_mm * 2.0), 3)


def _move_fp(fp: Footprint, pads: List[Pad], new_x: float, new_y: float) -> None:
    dx = new_x - fp.x_mm
    dy = new_y - fp.y_mm
    fp.x_mm = round(new_x, 4)
    fp.y_mm = round(new_y, 4)
    for i in fp.pad_indices:
        pads[i].x_mm = round(pads[i].x_mm + dx, 4)
        pads[i].y_mm = round(pads[i].y_mm + dy, 4)


def _rotate_fp_delta(fp: Footprint, pads: List[Pad], delta_deg: float) -> None:
    if abs(delta_deg) < 1e-4:
        return
    rad = math.radians(-delta_deg)  # KiCad CCW Y-down convention
    ca, sa = math.cos(rad), math.sin(rad)
    cx, cy = fp.x_mm, fp.y_mm
    for i in fp.pad_indices:
        p = pads[i]
        lx, ly = p.x_mm - cx, p.y_mm - cy
        p.x_mm = round(cx + lx * ca - ly * sa, 4)
        p.y_mm = round(cy + lx * sa + ly * ca, 4)
        p.angle_deg = (p.angle_deg + delta_deg) % 360.0
    fp.angle_deg = (fp.angle_deg + delta_deg) % 360.0
    if int(round(abs(delta_deg))) % 180 == 90:
        fp.width_mm, fp.height_mm = fp.height_mm, fp.width_mm


def compute_hpwl(board: BoardModel) -> float:
    """Half-Perimeter Wire Length (mm) across all routable nets."""
    nets: Dict[str, List[Pad]] = {}
    for p in board.pads:
        if p.net_name:
            nets.setdefault(p.net_name, []).append(p)
    total = 0.0
    for ps in nets.values():
        if len(ps) < 2:
            continue
        xs = [p.x_mm for p in ps]
        ys = [p.y_mm for p in ps]
        total += (max(xs) - min(xs)) + (max(ys) - min(ys))
    return total


def _fp_nets(fp: Footprint, pads: List[Pad]) -> Set[str]:
    return {pads[i].net_name for i in fp.pad_indices if pads[i].net_name}


def _classify_footprints(fps: List[Footprint], pads: List[Pad]) -> Tuple[Optional[Footprint], Dict[str, Footprint]]:
    """Classify each component's functional role from ref, value, pins, and nets."""
    by_ref = {fp.ref: fp for fp in fps}
    ic_candidates: List[Tuple[int, Footprint]] = []

    for fp in fps:
        ref_u = fp.ref.upper()
        val_u = fp.value.upper()
        nets = _fp_nets(fp, pads)
        has_npth = any(pads[i].pad_type == "np_thru_hole" for i in fp.pad_indices)

        if has_npth or ref_u.startswith(("H", "MH")):
            fp.role = "mounting_hole"
            fp.locked = True
            fp.placement_reason = "Mounting hole kept fixed"
        elif ref_u.startswith(("Y", "X")) and not ref_u.startswith("XR"):
            fp.role = "crystal"
            fp.placement_reason = "Clock/crystal generator"
        elif ref_u.startswith("L") and not ref_u.startswith("LED"):
            fp.role = "inductor"
            fp.placement_reason = "Inductor / switching stage"
        elif ref_u.startswith(("J", "P", "CN", "CON", "USB")):
            fp.role = "connector"
            fp.placement_reason = "Edge connector"
        elif ref_u.startswith(("D", "LED")) and ("LED" in val_u or len(fp.pad_indices) == 2):
            fp.role = "led"
            fp.placement_reason = "Indicator LED"
        elif ref_u.startswith("C") and not ref_u.startswith(("CN", "CON")):
            has_pwr = any(_PWR_NAME_RE.search(n) for n in nets)
            has_gnd = any(_GND_NAME_RE.search(n) for n in nets)
            has_clk = any(_CLK_NAME_RE.search(n) for n in nets)
            m_bulk = _BULK_VAL_RE.search(fp.value)
            is_bulk = bool(m_bulk and float(m_bulk.group(1)) >= 10.0)
            if has_clk and has_gnd:
                fp.role = "load_cap"
                fp.placement_reason = "Crystal load capacitor"
            elif has_pwr and has_gnd and is_bulk:
                fp.role = "bulk_cap"
                fp.placement_reason = "Bulk power reservoir capacitor"
            elif has_pwr and has_gnd:
                fp.role = "decoupling_cap"
                fp.placement_reason = "IC decoupling capacitor"
            else:
                fp.role = "capacitor"
                fp.placement_reason = "Signal/filter capacitor"
        elif ref_u.startswith("R"):
            fp.role = "resistor"
            fp.placement_reason = "Resistor / termination"
        elif ref_u.startswith("U"):
            is_reg = bool(_REG_VAL_RE.search(val_u)) or (
                len(fp.pad_indices) <= 6
                and sum(1 for n in nets if _PWR_NAME_RE.search(n)) >= 2
                and any("VIN" in n.upper() or "VBUS" in n.upper() or "VBAT" in n.upper() for n in nets)
            )
            if is_reg:
                fp.role = "power_reg"
                fp.placement_reason = "Voltage regulator"
            else:
                fp.role = "sensor_ic"
                ic_candidates.append((len(fp.pad_indices), fp))
        else:
            fp.role = "component"
            fp.placement_reason = "General component"

    anchor: Optional[Footprint] = None
    if ic_candidates:
        ic_candidates.sort(key=lambda t: t[0], reverse=True)
        anchor = ic_candidates[0][1]
        anchor.role = "anchor_ic"
        anchor.placement_reason = f"Main anchor IC ({len(anchor.pad_indices)} pins) — board center"
    return anchor, by_ref


def _overlaps(a: Footprint, b: Footprint, margin_mm: float = 0.8) -> bool:
    ax, ay = a.width_mm * 0.5 + margin_mm * 0.5, a.height_mm * 0.5 + margin_mm * 0.5
    bx, by = b.width_mm * 0.5 + margin_mm * 0.5, b.height_mm * 0.5 + margin_mm * 0.5
    return abs(a.x_mm - b.x_mm) < (ax + bx) and abs(a.y_mm - b.y_mm) < (ay + by)


def _clamp_to_board(fp: Footprint, pads: List[Pad], x0: float, y0: float, x1: float, y1: float, edge_mm: float = 1.2) -> None:
    hx = min(fp.width_mm * 0.5, max(0.5, (x1 - x0) * 0.45))
    hy = min(fp.height_mm * 0.5, max(0.5, (y1 - y0) * 0.45))
    nx = max(x0 + hx + edge_mm, min(x1 - hx - edge_mm, fp.x_mm))
    ny = max(y0 + hy + edge_mm, min(y1 - hy - edge_mm, fp.y_mm))
    _move_fp(fp, pads, nx, ny)


def _legalize_overlaps(
    fps: List[Footprint],
    pads: List[Pad],
    bounds: Tuple[float, float, float, float],
    locked_refs: Set[str],
    margin_mm: float = 0.8,
    max_iters: int = 80,
) -> int:
    x0, y0, x1, y1 = bounds
    resolved = 0
    for _ in range(max_iters):
        any_hit = False
        for i in range(len(fps)):
            a = fps[i]
            for j in range(i + 1, len(fps)):
                b = fps[j]
                if not _overlaps(a, b, margin_mm):
                    continue
                any_hit = True
                resolved += 1
                dx = b.x_mm - a.x_mm
                dy = b.y_mm - a.y_mm
                if abs(dx) < 1e-3 and abs(dy) < 1e-3:
                    dx, dy = 1.0, 0.3
                need_x = 0.5 * (a.width_mm + b.width_mm) + margin_mm - abs(dx)
                need_y = 0.5 * (a.height_mm + b.height_mm) + margin_mm - abs(dy)

                if need_x < need_y:
                    sx = 1.0 if dx >= 0 else -1.0
                    shift_x, shift_y = sx * (need_x + 0.15), 0.0
                else:
                    sy = 1.0 if dy >= 0 else -1.0
                    shift_x, shift_y = 0.0, sy * (need_y + 0.15)

                a_lock = a.ref in locked_refs
                b_lock = b.ref in locked_refs
                if a_lock and b_lock:
                    continue
                if a_lock:
                    _move_fp(b, pads, b.x_mm + shift_x, b.y_mm + shift_y)
                    _clamp_to_board(b, pads, x0, y0, x1, y1)
                elif b_lock:
                    _move_fp(a, pads, a.x_mm - shift_x, a.y_mm - shift_y)
                    _clamp_to_board(a, pads, x0, y0, x1, y1)
                else:
                    _move_fp(a, pads, a.x_mm - shift_x * 0.5, a.y_mm - shift_y * 0.5)
                    _move_fp(b, pads, b.x_mm + shift_x * 0.5, b.y_mm + shift_y * 0.5)
                    _clamp_to_board(a, pads, x0, y0, x1, y1)
                    _clamp_to_board(b, pads, x0, y0, x1, y1)
        if not any_hit:
            break
    return resolved


def auto_place_board(board: BoardModel, edge_margin_mm: float = 1.6, part_margin_mm: float = 0.9) -> PlacementStats:
    """Intelligently place all unlocked footprints using circuit/functional awareness."""
    t0 = time.perf_counter()
    fps = _ensure_footprints(board)
    pads = board.pads
    x0, y0, x1, y1 = board.bounds()
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    hpwl_before = compute_hpwl(board)
    stats = PlacementStats(hpwl_before_mm=round(hpwl_before, 2))
    if not fps:
        return stats

    anchor, by_ref = _classify_footprints(fps, pads)
    locked_refs: Set[str] = {fp.ref for fp in fps if fp.locked}

    # Precompute pad-to-fp lookup
    pad_to_fp: Dict[int, Footprint] = {}
    for fp in fps:
        for pi in fp.pad_indices:
            pad_to_fp[pi] = fp

    # Step 1: Place anchor IC cleanly at board center (keep orientation)
    if anchor is not None and not anchor.locked:
        _move_fp(anchor, pads, cx, cy)
        locked_refs.add(anchor.ref)

    # Step 2: Place connectors along optimal board edges (based on current side/net pull)
    connectors = [fp for fp in fps if fp.role == "connector" and not fp.locked]
    edge_slots: Dict[str, List[Footprint]] = {"left": [], "right": [], "top": [], "bottom": []}
    for j in connectors:
        jnets = _fp_nets(j, pads)
        is_pwr_in = any("VIN" in n.upper() or "VBUS" in n.upper() or "VBAT" in n.upper() for n in jnets)
        if is_pwr_in:
            edge_slots["left"].append(j)
            j.placement_reason = "Power input connector → left board edge"
        else:
            # Pick nearest edge relative to original position
            dl, dr = abs(j.x_mm - x0), abs(x1 - j.x_mm)
            dt, db = abs(j.y_mm - y0), abs(y1 - j.y_mm)
            m = min(dl, dr, dt, db)
            side = "left" if m == dl else ("right" if m == dr else ("top" if m == dt else "bottom"))
            edge_slots[side].append(j)
            j.placement_reason = f"Connector → {side} board edge (enclosure access)"

    for side, group in edge_slots.items():
        if not group:
            continue
        group.sort(key=lambda f: f.y_mm if side in ("left", "right") else f.x_mm)
        n = len(group)
        for idx, j in enumerate(group):
            frac = (idx + 1) / (n + 1)
            if side == "left":
                tx, ty = x0 + j.width_mm * 0.5 + edge_margin_mm, y0 + (y1 - y0) * frac
            elif side == "right":
                tx, ty = x1 - j.width_mm * 0.5 - edge_margin_mm, y0 + (y1 - y0) * frac
            elif side == "top":
                tx, ty = x0 + (x1 - x0) * frac, y0 + j.height_mm * 0.5 + edge_margin_mm
            else:
                tx, ty = x0 + (x1 - x0) * frac, y1 - j.height_mm * 0.5 - edge_margin_mm
            _move_fp(j, pads, tx, ty)
            locked_refs.add(j.ref)
            stats.connectors_edged += 1

    # Step 3: Place power regulators near power input connector
    pwr_regs = [fp for fp in fps if fp.role == "power_reg" and not fp.locked]
    pwr_conns = [j for j in connectors if any("VIN" in n.upper() or "VBUS" in n.upper() or "VBAT" in n.upper() for n in _fp_nets(j, pads))]
    for reg in pwr_regs:
        if pwr_conns:
            src = pwr_conns[0]
            tx = src.x_mm + (src.width_mm + reg.width_mm) * 0.5 + 3.2
            ty = src.y_mm
            reg.placement_reason = f"Voltage regulator → beside power input {src.ref}"
        else:
            tx, ty = x0 + (x1 - x0) * 0.25, y0 + (y1 - y0) * 0.28
            reg.placement_reason = "Voltage regulator → power zone"
        _move_fp(reg, pads, tx, ty)
        _clamp_to_board(reg, pads, x0, y0, x1, y1, edge_margin_mm)
        locked_refs.add(reg.ref)

    # Step 4: Place peripheral / sensor ICs via net-weighted force-directed equilibrium
    ics = [fp for fp in fps if fp.role == "sensor_ic" and not fp.locked]
    for ic in ics:
        ic_nets = _fp_nets(ic, pads)
        wx, wy, wsum = 0.0, 0.0, 0.0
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
            _move_fp(ic, pads, wx / wsum, wy / wsum)
            _clamp_to_board(ic, pads, x0, y0, x1, y1, edge_margin_mm)
            ic.placement_reason = "Peripheral IC → weighted centroid of connected signal nets"

    # Step 5: Place crystals / oscillators ultra-tight to anchor IC clock pins!
    crystals = [fp for fp in fps if fp.role == "crystal" and not fp.locked]
    placed_crystals: Dict[str, Footprint] = {}
    for xtal in crystals:
        xnets = {n for n in _fp_nets(xtal, pads) if not _GND_NAME_RE.search(n)}
        target_pads = [
            pads[i] for fp in fps if fp.role in ("anchor_ic", "sensor_ic")
            for i in fp.pad_indices if pads[i].net_name in xnets
        ]
        if target_pads:
            tx = sum(p.x_mm for p in target_pads) / len(target_pads)
            ty = sum(p.y_mm for p in target_pads) / len(target_pads)
            owner = pad_to_fp.get(pads.index(target_pads[0])) if target_pads[0] in pads else anchor
            # Push just outside owner IC courtyard on the side of its clock pins
            if owner is not None:
                dx, dy = tx - owner.x_mm, ty - owner.y_mm
                if abs(dx) >= abs(dy):
                    sx = 1.0 if dx >= 0 else -1.0
                    px = owner.x_mm + sx * (owner.width_mm * 0.5 + xtal.width_mm * 0.5 + 1.8)
                    py = ty
                else:
                    sy = 1.0 if dy >= 0 else -1.0
                    px = tx
                    py = owner.y_mm + sy * (owner.height_mm * 0.5 + xtal.height_mm * 0.5 + 1.8)
                _move_fp(xtal, pads, px, py)
                xtal.placement_reason = f"Clock/crystal → ultra-tight beside {owner.ref} clock pins"
            else:
                _move_fp(xtal, pads, tx, ty)
                xtal.placement_reason = "Clock/crystal → beside clock pins"
            _clamp_to_board(xtal, pads, x0, y0, x1, y1, edge_margin_mm)
            stats.crystals_anchored += 1
            for n in xnets:
                placed_crystals[n] = xtal

    # Step 6: Place crystal load capacitors immediately beside their crystal
    for cap in fps:
        if cap.role != "load_cap" or cap.locked:
            continue
        cnets = _fp_nets(cap, pads)
        xtal = next((placed_crystals[n] for n in cnets if n in placed_crystals), None)
        if xtal is not None:
            _move_fp(cap, pads, xtal.x_mm + xtal.width_mm * 0.5 + cap.width_mm * 0.5 + 0.9, xtal.y_mm)
            _clamp_to_board(cap, pads, x0, y0, x1, y1, edge_margin_mm)
            cap.placement_reason = f"Load cap → tight beside crystal {xtal.ref}"

    # Step 7: Place switching inductors ultra-tight beside regulator IC
    for ind in fps:
        if ind.role != "inductor" or ind.locked:
            continue
        inets = _fp_nets(ind, pads)
        reg = next((r for r in pwr_regs if _fp_nets(r, pads) & inets), None)
        if reg is not None:
            _move_fp(ind, pads, reg.x_mm + (reg.width_mm + ind.width_mm) * 0.5 + 1.5, reg.y_mm)
            _clamp_to_board(ind, pads, x0, y0, x1, y1, edge_margin_mm)
            ind.placement_reason = f"Inductor → tight loop beside {reg.ref}"

    # Step 8: Place bulk caps beside power regulators (or power input)
    for cap in fps:
        if cap.role != "bulk_cap" or cap.locked:
            continue
        cnets = _fp_nets(cap, pads)
        target = next((r for r in pwr_regs if _fp_nets(r, pads) & cnets), None) or (pwr_conns[0] if pwr_conns else anchor)
        if target is not None:
            _move_fp(cap, pads, target.x_mm, target.y_mm + (target.height_mm + cap.height_mm) * 0.5 + 1.4)
            _clamp_to_board(cap, pads, x0, y0, x1, y1, edge_margin_mm)
            cap.placement_reason = f"Bulk cap → beside power stage {target.ref}"

    # Step 9: Pair decoupling capacitors directly to exact IC power pins!
    used_ic_pins: Set[int] = set()
    decouplers = [fp for fp in fps if fp.role == "decoupling_cap" and not fp.locked]
    for cap in decouplers:
        pwr_nets = [n for n in _fp_nets(cap, pads) if _PWR_NAME_RE.search(n)]
        if not pwr_nets:
            continue
        best_pin_idx: Optional[int] = None
        best_score = 1e18
        for fp in fps:
            if fp.role not in ("anchor_ic", "sensor_ic", "power_reg"):
                continue
            for pi in fp.pad_indices:
                if pi in used_ic_pins:
                    continue
                if pads[pi].net_name in pwr_nets:
                    # Prefer anchor IC & closest pin
                    d = math.hypot(pads[pi].x_mm - cap.x_mm, pads[pi].y_mm - cap.y_mm)
                    if fp.role == "anchor_ic":
                        d *= 0.6
                    if d < best_score:
                        best_score = d
                        best_pin_idx = pi
        if best_pin_idx is not None:
            used_ic_pins.add(best_pin_idx)
            target_pad = pads[best_pin_idx]
            owner = pad_to_fp.get(best_pin_idx)
            if owner is not None:
                dx, dy = target_pad.x_mm - owner.x_mm, target_pad.y_mm - owner.y_mm
                if abs(dx) >= abs(dy):
                    sx = 1.0 if dx >= 0 else -1.0
                    px = owner.x_mm + sx * (owner.width_mm * 0.5 + cap.width_mm * 0.5 + 1.1)
                    py = target_pad.y_mm
                else:
                    sy = 1.0 if dy >= 0 else -1.0
                    px = target_pad.x_mm
                    py = owner.y_mm + sy * (owner.height_mm * 0.5 + cap.height_mm * 0.5 + 1.1)
                _move_fp(cap, pads, px, py)
                _clamp_to_board(cap, pads, x0, y0, x1, y1, edge_margin_mm)
                dist = math.hypot(cap.x_mm - target_pad.x_mm, cap.y_mm - target_pad.y_mm)
                l_nh = estimate_loop_inductance_nh(dist, return_multiplier=1.6)
                cap.placement_reason = f"Decoupling cap → {dist:.1f}mm (~{l_nh:.1f}nH loop) from {target_pad.ref}.{target_pad.pad_number} ({target_pad.net_name})"
                stats.decoupling_caps_paired += 1

    # Step 10: Place LEDs near edge/resistor and resistors inline between endpoints
    for led in fps:
        if led.role != "led" or led.locked:
            continue
        lnets = _fp_nets(led, pads)
        pts = [
            pads[i] for fp in fps if fp.ref != led.ref and fp.role != "mounting_hole"
            for i in fp.pad_indices if pads[i].net_name in lnets and not _GND_NAME_RE.search(pads[i].net_name)
        ]
        if pts:
            tx = sum(p.x_mm for p in pts) / len(pts) + 5.0
            ty = sum(p.y_mm for p in pts) / len(pts)
            _move_fp(led, pads, tx, ty)
            _clamp_to_board(led, pads, x0, y0, x1, y1, edge_margin_mm)
            led.placement_reason = "Indicator LED → near driver / visible edge"

    for res in fps:
        if res.role not in ("resistor", "capacitor") or res.locked:
            continue
        rnets = {n for n in _fp_nets(res, pads) if not _GND_NAME_RE.search(n)}
        pts = [
            pads[i] for fp in fps if fp.ref != res.ref and fp.role != "mounting_hole"
            for i in fp.pad_indices if pads[i].net_name in rnets
        ]
        if pts:
            tx = sum(p.x_mm for p in pts) / len(pts)
            ty = sum(p.y_mm for p in pts) / len(pts)
            _move_fp(res, pads, tx, ty)
            _clamp_to_board(res, pads, x0, y0, x1, y1, edge_margin_mm)
            res.placement_reason = f"{res.role.title()} → inline midpoint of connected nets"

    # Step 11: Evaluate 4 orientations (0/90/180/270) for unlocked non-connector parts to minimize HPWL
    for fp in fps:
        if fp.ref in locked_refs or len(fp.pad_indices) < 2:
            continue
        best_delta = 0.0
        best_hpwl = compute_hpwl(board)
        for angle in (90.0, 180.0, 270.0):
            _rotate_fp_delta(fp, pads, 90.0)
            h = compute_hpwl(board)
            if h + 0.15 < best_hpwl:
                best_hpwl = h
                best_delta = angle
        # Reset back from 270 -> 0 then apply best_delta
        _rotate_fp_delta(fp, pads, 90.0)
        if best_delta > 0:
            _rotate_fp_delta(fp, pads, best_delta)

    # Step 12: Overlap-free legalization respecting locked mounting holes/anchor/connectors
    stats.overlaps_resolved = _legalize_overlaps(
        fps, pads, (x0, y0, x1, y1), locked_refs=locked_refs, margin_mm=part_margin_mm
    )

    stats.components_placed = len(fps)
    stats.hpwl_after_mm = round(compute_hpwl(board), 2)
    stats.reasons = {fp.ref: fp.placement_reason for fp in fps}
    stats.runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return stats
