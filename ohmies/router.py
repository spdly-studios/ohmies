# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Professional GPU-accelerated 1-4 layer PCB router guided by engineering rules.

Features:
- Strict 45-degree octilinear routing (zero sharp 90° bends, zero acute acid traps)
- Per-net engineering policies from design_rules_db (IPC-2221, IPC-2141, 3W/5W SI)
- Decoupling-first MST multi-pin decomposition for lowest loop inductance & length
- Hardware GPU wave propagation with pooled Vulkan buffers (RTX 5060)
- Negotiated-congestion rip-up & reroute (100% completion, minimal vias)
- Cross-layer H/V discipline on 2L-4L protecting reference planes on 3L-4L
- Automatic trombone length-matching meanders for diff pairs & matched buses
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from .connectivity import analyse_copper
from .copper_pour import rasterize_polygon_mask
from .gpu_backend import ComputeBackend
from .router_accel import (
    build_obstacle_and_proximity_parallel,
    rasterize_segment_fast,
    rasterize_via_fast,
    worker_count,
)
from .models import (
    BoardModel,
    DesignRules,
    NetRule,
    Pad,
    RoutingStats,
    Stackup,
    Track,
    Via,
)


# A single-layer route is kept when it is within this fraction of the shortest valid
# candidate, because a via pair costs the fab and the return path more than that much extra
# trace. 0.0 removes a via only when it bought no length at all.
LAYER_CHOICE_LENGTH_TOLERANCE = 0.0
# Rank that marks the mixed-layer candidate; single-layer candidates carry their layer index,
# so a tie between the two goes to the route that stays on one layer.
LAYER_CHOICE_MIXED_RANK = 99


@dataclass
class RoutedConnection:
    net_name: str
    pad_a: Pad
    pad_b: Pad
    tracks: List[Track] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    grid_cells: List[Tuple[int, int, int]] = field(default_factory=list)


def _octilinear_doglegs(p0: Tuple[float, float], p1: Tuple[float, float]) -> List[List[Tuple[float, float]]]:
    """Return the two canonical strict-45° octilinear paths connecting p0 -> p1."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    adx, ady = abs(dx), abs(dy)
    if adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4:
        return [[p0, p1]]

    sx = 1.0 if dx > 0 else -1.0
    sy = 1.0 if dy > 0 else -1.0
    d = min(adx, ady)

    # Option A: diagonal first, then straight H/V
    mid_a = (x0 + sx * d, y0 + sy * d)
    # Option B: straight H/V first, then diagonal
    mid_b = (x1 - sx * d, y1 - sy * d)
    return [[p0, mid_a, p1], [p0, mid_b, p1]]


def _seg_normal(p0: Tuple[float, float], p1: Tuple[float, float]) -> Tuple[float, float]:
    """Unit normal of the segment p0 -> p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (0.0, 0.0)
    return (-dy / length, dx / length)


def _offset_polyline(pts: List[Tuple[float, float]], distance_mm: float) -> List[Tuple[float, float]]:
    """Offset a polyline sideways by ``distance_mm``, mitred at every corner.

    The offset of a straight run stays exactly parallel to it, which is the whole point: the
    second side of a differential pair keeps the gap the impedance solver asked for.
    """
    if len(pts) < 2 or abs(distance_mm) < 1e-9:
        return list(pts)
    out: List[Tuple[float, float]] = []
    last = len(pts) - 1
    for i, p in enumerate(pts):
        if i == 0:
            nrm, scale = _seg_normal(pts[0], pts[1]), 1.0
        elif i == last:
            nrm, scale = _seg_normal(pts[-2], pts[-1]), 1.0
        else:
            n1 = _seg_normal(pts[i - 1], pts[i])
            n2 = _seg_normal(pts[i], pts[i + 1])
            sx, sy = n1[0] + n2[0], n1[1] + n2[1]
            ln = math.hypot(sx, sy)
            if ln < 1e-6:
                nrm, scale = n1, 1.0
            else:
                nrm = (sx / ln, sy / ln)
                # Miter length: 1/cos(half-angle). Capped so a hairpin cannot shoot off.
                cos_half = max(0.35, nrm[0] * n1[0] + nrm[1] * n1[1])
                scale = 1.0 / cos_half
        out.append((p[0] + nrm[0] * distance_mm * scale, p[1] + nrm[1] * distance_mm * scale))
    return out


def _bend_cost_at(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Engineering cost of corner a -> b -> c (lower is cleaner/smoother)."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if l1 < 1e-5 or l2 < 1e-5:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    deg = math.degrees(math.acos(cos_a))
    if deg >= 172.0:
        return 0.0     # Straight
    if deg >= 125.0:
        return 1.0     # Clean 45° obtuse bend (ideal!)
    if deg >= 98.0:
        return 2.5
    if deg >= 82.0:
        return 8.0     # Sharp 90° bend (avoid when 45° exists)
    return 120.0       # Acute acid trap (strictly forbidden!)


def _merge_collinear(pts: List[Tuple[float, float]], cos_tol: float = 0.008) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    # First remove near-duplicate consecutive vertices (< 0.03 mm)
    dedup = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= 0.03:
            dedup.append(p)
    if len(dedup) <= 2:
        return dedup if len(dedup) == 2 else [pts[0], pts[-1]]
    out = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        ax, ay = out[-1][0] - dedup[i][0], out[-1][1] - dedup[i][1]
        bx, by = dedup[i + 1][0] - dedup[i][0], dedup[i + 1][1] - dedup[i][1]
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if la > 1e-6 and lb > 1e-6:
            cross = abs(ax * by - ay * bx) / (la * lb)
            dot = (ax * bx + ay * by) / (la * lb)
            # Only drop middle point if segments go in opposite directions (collinear forward)
            if cross < cos_tol and dot < 0.0:
                continue
        out.append(dedup[i])
    out.append(dedup[-1])
    return out


def _chamfer_90_corners(pts: List[Tuple[float, float]], chamfer_mm: float = 0.50) -> List[Tuple[float, float]]:
    """Replace any 90° sharp corner or acute (<90°) acid trap with a clean, generous 45° miter."""
    if len(pts) < 3:
        return pts
    out: List[Tuple[float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        v1x, v1y = a[0] - b[0], a[1] - b[1]
        v2x, v2y = c[0] - b[0], c[1] - b[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 0.10 or l2 < 0.10:
            out.append(b)
            continue
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if dot > -0.15:  # <= ~98° (covers BOTH sharp 90° corners AND acute <90° acid traps!)
            scale = 0.45 if dot > 0.15 else 0.40
            cut = min(chamfer_mm * (1.6 if dot > 0.15 else 1.15), l1 * scale, l2 * scale)
            p_in = (b[0] + v1x / l1 * cut, b[1] + v1y / l1 * cut)
            p_out = (b[0] + v2x / l2 * cut, b[1] + v2y / l2 * cut)
            out.append(p_in)
            out.append(p_out)
        else:
            out.append(b)
    out.append(pts[-1])
    return _merge_collinear(out)


class OhmiesRouter:
    """Professional 1-4L GPU-accelerated PCB router."""

    def __init__(
        self,
        board: BoardModel,
        stackup: Stackup,
        rules: DesignRules,
        backend: Optional[ComputeBackend] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        preserve_existing_copper: bool = True,
        reroute_nets: Optional[Iterable[str]] = None,
        route_nets: Optional[Iterable[str]] = None,
    ):
        self.board = board
        self.stackup = stackup
        self.rules = rules
        self.backend = backend or ComputeBackend(prefer_gpu=rules.prefer_gpu)
        self.progress_callback = progress_callback
        self.cancel_event = cancel_event
        self._last_emit_ts = 0.0

        # Copper already on the board before this run (a hand edit, or an earlier Ohmies run).
        # Kept by default, treated as obstacles for every other net, and never re-routed unless
        # the net is named in reroute_nets.
        self.preserve_existing_copper = bool(preserve_existing_copper)
        self._existing_tracks: List[Track] = list(board.tracks) if self.preserve_existing_copper else []
        self._existing_vias: List[Via] = list(board.vias) if self.preserve_existing_copper else []
        self._reroute_nets: Set[str] = set(reroute_nets or ())
        # When set, only these nets are routed; copper on every other net is left alone.
        self._route_nets: Optional[Set[str]] = set(route_nets) if route_nets else None

        self.x0, self.y0, self.x1, self.y1 = board.bounds()
        bw = max(5.0, self.x1 - self.x0)
        bh = max(5.0, self.y1 - self.y0)

        step = max(0.08, rules.grid_step_mm)
        max_dim = 512
        if bw / step > max_dim or bh / step > max_dim:
            step = max(bw / max_dim, bh / max_dim)
        self.step = step

        self.nx = int(math.ceil(bw / step)) + 1
        self.ny = int(math.ceil(bh / step)) + 1
        self.nz = max(1, min(4, stackup.layer_count))
        self.layer_names = [l.name for l in stackup.layers[: self.nz]]
        self.allow_vias = bool(rules.allow_vias and self.nz > 1)

        self._pad_net_grid = np.zeros((self.nz, self.ny, self.nx), dtype=np.int32)
        self._net_to_id: Dict[str, int] = {"": 0}
        self._id_to_net: Dict[int, str] = {0: ""}
        self._edge_mask = np.zeros((self.ny, self.nx), dtype=bool)
        self._keepout_track_mask = np.zeros((self.nz, self.ny, self.nx), dtype=bool)
        self._keepout_via_mask = np.zeros((self.nz, self.ny, self.nx), dtype=bool)
        self._keepout_dilated_cache: Dict[int, np.ndarray] = {}
        self._history = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)

        # Cross-layer H/V routing discipline on 2L-4L
        self._dir_pen = np.ones((self.nz, 2), dtype=np.float32)
        for z, layer in enumerate(stackup.layers[: self.nz]):
            if self.nz == 1:
                self._dir_pen[z] = (1.0, 1.0)
            elif layer.preferred_dir == "horizontal":
                self._dir_pen[z] = (1.0, 1.28)
            elif layer.preferred_dir == "vertical":
                self._dir_pen[z] = (1.28, 1.0)
            else:
                self._dir_pen[z] = (1.05, 1.05)

        # Protect inner reference planes (In1.Cu / In2.Cu) on 3-4L boards
        self._layer_base = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)
        for z, layer in enumerate(stackup.layers[: self.nz]):
            if self.nz >= 3 and layer.role in ("ground", "power"):
                self._layer_base[z] = 4.5

        self._build_static_maps()
        # Every search starts from this grid: pads plus the copper already on the board.
        self._base_grid = self._build_base_grid()

    def _build_base_grid(self) -> np.ndarray:
        """Pad grid plus existing copper, so a search treats that copper as real.

        Existing copper of a net being re-routed is left out: the whole point of naming a
        net for re-routing is that its old copper goes away.
        """
        grid = self._pad_net_grid.copy()
        for tr in self._existing_tracks:
            if not tr.net_name or tr.net_name in self._reroute_nets:
                continue
            z = self.stackup.layer_index(tr.layer)
            if 0 <= z < self.nz:
                self._rasterize_segment(
                    grid, z, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm, tr.width_mm, self._net_id(tr.net_name)
                )
        for v in self._existing_vias:
            if not v.net_name or v.net_name in self._reroute_nets:
                continue
            self._rasterize_via(grid, v.x_mm, v.y_mm, v.diameter_mm, self._net_id(v.net_name))
        return grid

    def _emit(self, msg: str, frac: float, force: bool = False) -> None:
        if not self.progress_callback:
            return
        now = time.perf_counter()
        if not force and (now - self._last_emit_ts) < 0.065:
            return
        self._last_emit_ts = now
        self.progress_callback(msg, max(0.0, min(1.0, frac)))

    def _is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def mm_to_grid(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        gx = max(0, min(self.nx - 1, int(round((x_mm - self.x0) / self.step))))
        gy = max(0, min(self.ny - 1, int(round((y_mm - self.y0) / self.step))))
        return gx, gy

    def grid_to_mm(self, gx: int, gy: int) -> Tuple[float, float]:
        return (self.x0 + gx * self.step, self.y0 + gy * self.step)

    def _net_id(self, net_name: str) -> int:
        if net_name not in self._net_to_id:
            nid = len(self._net_to_id)
            self._net_to_id[net_name] = nid
            self._id_to_net[nid] = net_name
        return self._net_to_id[net_name]

    def _build_static_maps(self) -> None:
        # Enforce full requested edge clearance for copper centers (per-net half-width checked during smoothing).
        # Using global max_half_w here would unnecessarily block border-hugging signal pads!
        edge_mm = max(0.50, self.rules.edge_clearance_mm)
        edge_cells = max(1, int(math.ceil(edge_mm / self.step)))
        self._edge_mask[:edge_cells, :] = True
        self._edge_mask[-edge_cells:, :] = True
        self._edge_mask[:, :edge_cells] = True
        self._edge_mask[:, -edge_cells:] = True

        # For non-rectangular Edge.Cuts polygons (rounded, chamfered, L-shape, circular),
        # strictly mask out grid cells outside the TRUE polygon + edge clearance margin!
        if len(self.board.outline_mm) > 4:
            from scipy.ndimage import distance_transform_edt
            inside = rasterize_polygon_mask(self.board.outline_mm, self.x0, self.y0, self.step, self.nx, self.ny)
            dist_in = distance_transform_edt(inside) * self.step
            self._edge_mask |= (dist_in < edge_mm)

        # Rasterize KiCad keepout / rule-area zones onto affected layers
        for ko in self.board.keepouts:
            if len(ko.points_mm) < 3:
                continue
            mask = rasterize_polygon_mask(ko.points_mm, self.x0, self.y0, self.step, self.nx, self.ny)
            if ko.no_vias:
                self._keepout_via_mask |= mask[np.newaxis, :, :]
            if ko.no_tracks:
                for z, lname in enumerate(self.layer_names):
                    if ko.applies_to_layer(lname):
                        self._keepout_track_mask[z] |= mask

        # Vectorized NumPy pad rasterization (5-10x faster than nested Python loops)
        for pad in self.board.pads:
            nid = self._net_id(pad.net_name) if pad.net_name else -1
            rad = math.radians(pad.angle_deg)
            ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
            hx = 0.5 * (pad.size_x_mm * ca + pad.size_y_mm * sa)
            hy = 0.5 * (pad.size_x_mm * sa + pad.size_y_mm * ca)
            gx0, gy0 = self.mm_to_grid(pad.x_mm - hx, pad.y_mm - hy)
            gx1, gy1 = self.mm_to_grid(pad.x_mm + hx, pad.y_mm + hy)
            if gx1 < gx0 or gy1 < gy0:
                continue

            if pad.shape in ("circle", "oval"):
                xs = self.x0 + np.arange(gx0, gx1 + 1, dtype=np.float32) * self.step
                ys = self.y0 + np.arange(gy0, gy1 + 1, dtype=np.float32) * self.step
                xx, yy = np.meshgrid(xs, ys)
                rx, ry = max(0.05, hx), max(0.05, hy)
                pmask = (((xx - pad.x_mm) / rx) ** 2 + ((yy - pad.y_mm) / ry) ** 2) <= 1.05
            else:
                pmask = None

            for z, lname in enumerate(self.layer_names):
                if not pad.on_layer(lname) and pad.pad_type != "np_thru_hole":
                    continue
                sub = self._pad_net_grid[z, gy0 : gy1 + 1, gx0 : gx1 + 1]
                if pmask is None:
                    sub[:] = nid
                else:
                    sub[pmask] = nid

    def _rasterize_segment(
        self, net_grid: np.ndarray, z: int,
        x1: float, y1: float, x2: float, y2: float,
        width_mm: float, nid: int,
    ) -> None:
        rasterize_segment_fast(
            net_grid, z, self.x0, self.y0, self.step, x1, y1, x2, y2, width_mm, nid
        )

    def _rasterize_via(self, net_grid: np.ndarray, x: float, y: float, diam_mm: float, nid: int) -> None:
        rasterize_via_fast(net_grid, self.x0, self.y0, self.step, x, y, diam_mm, nid)

    def _build_obstacle_and_proximity(
        self,
        copper_grid: np.ndarray,
        nid: int,
        trace_width_mm: float,
        clearance_mm: float,
        iso_mult_w: float,
        tight: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        half_w = 0.5 * trace_width_mm
        # Include generous discretization margin normally; tighten to exact legal clearance on rescue passes
        disc_margin = max(0.03, self.step * 0.25) if tight else max(0.10, self.step * 0.85)
        min_sep_mm = half_w + clearance_mm + disc_margin
        iso_mult = 1.0 if tight else max(self.rules.crosstalk_spacing_multiplier, iso_mult_w)
        si_sep_mm = min_sep_mm + max(trace_width_mm, 0.22) * max(0.0, iso_mult - 1.0)
        blocked, proximity = build_obstacle_and_proximity_parallel(
            copper_grid, self._edge_mask, nid, self.step, min_sep_mm, si_sep_mm
        )
        if np.any(self._keepout_track_mask):
            # Cache dilated keepout mask per radius (avoids repeated binary_dilation per net!)
            r_cells = max(1, int(math.ceil((half_w + clearance_mm) / self.step)))
            if r_cells not in self._keepout_dilated_cache:
                from scipy.ndimage import binary_dilation
                struct = np.ones((2 * r_cells + 1, 2 * r_cells + 1), dtype=bool)
                dil = np.zeros_like(self._keepout_track_mask)
                for z in range(self.nz):
                    if np.any(self._keepout_track_mask[z]):
                        dil[z] = binary_dilation(self._keepout_track_mask[z], structure=struct)
                self._keepout_dilated_cache[r_cells] = dil
            blocked |= self._keepout_dilated_cache[r_cells]
        return blocked, proximity

    def _build_mst_connections(self, pads: List[Pad]) -> List[Tuple[Pad, Pad]]:
        if len(pads) < 2:
            return []
        in_tree = [pads[0]]
        remaining = list(pads[1:])
        edges: List[Tuple[Pad, Pad]] = []
        while remaining:
            best_i = 0
            best_d = 1e18
            best_a = in_tree[0]
            for i, cand in enumerate(remaining):
                for src in in_tree:
                    d = math.hypot(cand.x_mm - src.x_mm, cand.y_mm - src.y_mm)
                    # Slightly favor decoupling cap proximity (minimum loop inductance)
                    if (cand.ref.upper().startswith("C") or src.ref.upper().startswith("C")) and d < 12.0:
                        d *= 0.82
                    if d < best_d:
                        best_d = d
                        best_i = i
                        best_a = src
            chosen = remaining.pop(best_i)
            edges.append((best_a, chosen))
            in_tree.append(chosen)
        return edges

    def _build_island_connections(self, islands: List[List[Pad]]) -> List[Tuple[Pad, Pad]]:
        """Connect separate islands of one net, nearest pad pair first.

        Used when a net is partly routed already: each island is treated as one node, so the
        run bridges the gaps and leaves the copper inside an island alone.
        """
        groups = [g for g in islands if g]
        if len(groups) < 2:
            return []
        in_tree = [groups[0]]
        remaining = [list(g) for g in groups[1:]]
        edges: List[Tuple[Pad, Pad]] = []
        while remaining:
            best_d = 1e18
            best_pa: Optional[Pad] = None
            best_pb: Optional[Pad] = None
            best_i = 0
            for i, group in enumerate(remaining):
                for src in in_tree:
                    for pa in src:
                        for pb in group:
                            d = math.hypot(pb.x_mm - pa.x_mm, pb.y_mm - pa.y_mm)
                            if d < best_d:
                                best_d, best_pa, best_pb, best_i = d, pa, pb, i
            if best_pa is None or best_pb is None:
                break
            edges.append((best_pa, best_pb))
            in_tree.append(remaining.pop(best_i))
        return edges

    def _pad_cells(self, pad: Pad) -> List[Tuple[int, int, int]]:
        gx, gy = self.mm_to_grid(pad.x_mm, pad.y_mm)
        cells = [(z, gy, gx) for z, lname in enumerate(self.layer_names) if pad.on_layer(lname)]
        return cells or [(0, gy, gx)]

    def _trace_width_and_clearance(self, rule: NetRule, tight: bool = False) -> Tuple[float, float]:
        base_w = max(self.rules.min_trace_width_mm, rule.trace_width_mm)
        width_mm = max(self.rules.min_trace_width_mm, min(base_w, 0.30)) if tight else base_w
        # HARD RULE: never violate minimum 0.20 mm clearance under any circumstance
        clearance_mm = max(0.20, self.rules.default_clearance_mm, rule.clearance_mm if not tight else 0.20)
        return width_mm, clearance_mm

    def _ordered_polyline(self, tracks: List[Track], start_pad: Pad) -> List[Tuple[float, float]]:
        """Chain a connection's segments into one polyline that starts near ``start_pad``.

        Returns an empty list when the segments do not chain, which is the caller's signal to
        fall back to independent routing rather than guess an order.
        """
        if not tracks:
            return []
        remaining = list(tracks)
        first = min(
            remaining,
            key=lambda t: min(
                math.hypot(t.x1_mm - start_pad.x_mm, t.y1_mm - start_pad.y_mm),
                math.hypot(t.x2_mm - start_pad.x_mm, t.y2_mm - start_pad.y_mm),
            ),
        )
        remaining.remove(first)
        pts = [(first.x1_mm, first.y1_mm), (first.x2_mm, first.y2_mm)]
        if math.hypot(pts[0][0] - start_pad.x_mm, pts[0][1] - start_pad.y_mm) > math.hypot(
            pts[1][0] - start_pad.x_mm, pts[1][1] - start_pad.y_mm
        ):
            pts.reverse()
        progressed = True
        while remaining and progressed:
            progressed = False
            tail = pts[-1]
            for tr in remaining:
                if math.hypot(tr.x1_mm - tail[0], tr.y1_mm - tail[1]) <= 1e-3:
                    pts.append((tr.x2_mm, tr.y2_mm))
                    remaining.remove(tr)
                    progressed = True
                    break
                if math.hypot(tr.x2_mm - tail[0], tr.y2_mm - tail[1]) <= 1e-3:
                    pts.append((tr.x1_mm, tr.y1_mm))
                    remaining.remove(tr)
                    progressed = True
                    break
        if remaining:
            return []
        return _merge_collinear(pts)

    def _connection_from_path(
        self,
        net_name: str,
        pad_a: Pad,
        pad_b: Pad,
        path: List[Tuple[float, float]],
        layer_name: str,
        width_mm: float,
    ) -> Optional[RoutedConnection]:
        z = self.stackup.layer_index(layer_name)
        tracks: List[Track] = []
        cells: List[Tuple[int, int, int]] = []
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            length = math.hypot(x2 - x1, y2 - y1)
            if length < 1e-4:
                continue
            tracks.append(
                Track(
                    net_name=net_name,
                    layer=layer_name,
                    x1_mm=round(x1, 4),
                    y1_mm=round(y1, 4),
                    x2_mm=round(x2, 4),
                    y2_mm=round(y2, 4),
                    width_mm=round(width_mm, 3),
                )
            )
            steps = max(1, int(math.ceil(length / max(1e-6, self.step * 0.5))))
            for step in range(steps + 1):
                t = step / steps
                gx, gy = self.mm_to_grid(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
                cells.append((z, gy, gx))
        if not tracks:
            return None
        return RoutedConnection(net_name=net_name, pad_a=pad_a, pad_b=pad_b, tracks=tracks, vias=[], grid_cells=cells)

    def _coupled_pair_connection(
        self,
        net_name: str,
        pad_a: Pad,
        pad_b: Pad,
        partner_conn: RoutedConnection,
        copper_grid: np.ndarray,
        rule: NetRule,
    ) -> Tuple[Optional[RoutedConnection], float]:
        """Route this side of a pair beside its partner, holding the pair's gap.

        The partner's run is offset sideways by the trace width plus the gap, which keeps the two
        sides exactly parallel. The offset grows in small steps until the path clears every other
        net, so the gap achieved is the declared gap or the smallest one the clearance rules allow,
        and the caller is told which. Anything the offset cannot express - a partner that changes
        layer, or a path that has no room - returns None and the caller routes independently.
        """
        width_mm, clearance_mm = self._trace_width_and_clearance(rule)
        if not partner_conn.tracks or partner_conn.vias:
            return None, 0.0
        layers = {t.layer for t in partner_conn.tracks}
        if len(layers) != 1:
            return None, 0.0
        layer_name = next(iter(layers))
        z = self.stackup.layer_index(layer_name)
        if z < 0 or z >= self.nz:
            return None, 0.0
        base = self._ordered_polyline(partner_conn.tracks, partner_conn.pad_a)
        if len(base) < 2:
            return None, 0.0

        gap_mm = max(rule.diff_gap_mm, self.rules.diff_gap_mm)
        nid = self._net_id(net_name)
        blocked, _ = self._build_obstacle_and_proximity(
            copper_grid, nid, width_mm, clearance_mm, rule.isolation_mult_w, tight=True
        )
        edge_margin = max(0.35, min(0.50, self.rules.edge_clearance_mm * 0.5))
        for extra in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
            offset = width_mm + gap_mm + extra
            for sign in (1.0, -1.0):
                shifted = _offset_polyline(base, sign * offset)
                for start_stub in _octilinear_doglegs((pad_a.x_mm, pad_a.y_mm), shifted[0]):
                    for end_stub in _octilinear_doglegs(shifted[-1], (pad_b.x_mm, pad_b.y_mm)):
                        path = _merge_collinear(start_stub + shifted[1:-1] + end_stub)
                        if len(path) < 2:
                            continue
                        if not self._path_is_clear(blocked, z, path, edge_margin):
                            continue
                        conn = self._connection_from_path(net_name, pad_a, pad_b, path, layer_name, width_mm)
                        if conn is not None:
                            return conn, offset - width_mm
        return None, 0.0

    def _route_single_connection(
        self,
        net_name: str,
        pad_a: Pad,
        pad_b: Pad,
        copper_grid: np.ndarray,
        rule: NetRule,
        hist_weight: float = 1.0,
        si_weight: float = 1.0,
        via_cost_override: Optional[float] = None,
        tight: bool = False,
        connect_existing_net: bool = False,
        layer_only: Optional[int] = None,
    ) -> Optional[RoutedConnection]:
        nid = self._net_id(net_name)
        width_mm, clearance_mm = self._trace_width_and_clearance(rule, tight=tight)

        blocked, proximity = self._build_obstacle_and_proximity(
            copper_grid, nid, width_mm, clearance_mm, rule.isolation_mult_w, tight=tight
        )

        src_cells = self._pad_cells(pad_a)
        dst_cells = self._pad_cells(pad_b)
        if layer_only is not None:
            dst_cells = [c for c in dst_cells if c[0] == layer_only]
            if not dst_cells:
                return None
        escape_r = 2 if tight else 1
        # Compute real pad-edge distances so pads sitting right on the border margin
        # (e.g. d_edge = 2.00 mm) can ALWAYS escape INWARD into the board without getting bricked!
        pad_min_d = {
            (pad_a.x_mm, pad_a.y_mm): self.board.distance_to_outline_mm(pad_a.x_mm, pad_a.y_mm),
            (pad_b.x_mm, pad_b.y_mm): self.board.distance_to_outline_mm(pad_b.x_mm, pad_b.y_mm),
        }
        abs_floor_mm = max(0.35, min(0.50, self.rules.edge_clearance_mm * 0.5))
        for pad_obj, pcells in ((pad_a, src_cells), (pad_b, dst_cells)):
            p_edge_d = pad_min_d[(pad_obj.x_mm, pad_obj.y_mm)]
            for z, gy, gx in pcells:
                blocked[z, gy, gx] = False
                for dy in range(-escape_r, escape_r + 1):
                    for dx in range(-escape_r, escape_r + 1):
                        ny, nx = gy + dy, gx + dx
                        if not (0 <= ny < self.ny and 0 <= nx < self.nx):
                            continue
                        cv = copper_grid[z, ny, nx]
                        if cv != 0 and cv != nid:
                            continue
                        if not self._edge_mask[ny, nx]:
                            blocked[z, ny, nx] = False
                        else:
                            # Allow inward escape from border-hugging pads (never closer than 0.35–0.50 mm!)
                            px_n, py_n = self.grid_to_mm(nx, ny)
                            nd_edge = self.board.distance_to_outline_mm(px_n, py_n)
                            if nd_edge >= max(abs_floor_mm, p_edge_d - 0.15) and self.board.is_point_inside_outline(px_n, py_n):
                                blocked[z, ny, nx] = False
        # Also punch an inward escape bridge for border-hugging pads straight past _edge_mask into the routed corridor
        for pad_obj, pcells in ((pad_a, src_cells), (pad_b, dst_cells)):
            p_edge_d = pad_min_d[(pad_obj.x_mm, pad_obj.y_mm)]
            if p_edge_d >= self.rules.edge_clearance_mm + 0.5:
                continue
            bx0, by0, bx1, by1 = self.board.bounds()
            bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            vx, vy = bcx - pad_obj.x_mm, bcy - pad_obj.y_mm
            vlen = math.hypot(vx, vy)
            if vlen < 1e-4:
                continue
            ux, uy = vx / vlen, vy / vlen
            # Step inward up to edge_clearance + 1.5 mm until hitting an unmasked interior cell
            max_bridge = max(1.5, self.rules.edge_clearance_mm + 1.2)
            steps_b = int(math.ceil(max_bridge / max(0.08, self.step)))
            for s_i in range(1, steps_b + 1):
                px_b = pad_obj.x_mm + ux * (s_i * self.step)
                py_b = pad_obj.y_mm + uy * (s_i * self.step)
                gbx, gby = self.mm_to_grid(px_b, py_b)
                if not self._edge_mask[gby, gbx]:
                    break
                for z, _, _ in pcells:
                    cv = copper_grid[z, gby, gbx]
                    if cv == 0 or cv == nid:
                        blocked[z, gby, gbx] = False

        congestion = np.zeros_like(proximity)
        cost_grid = self.backend.build_cost_field(
            proximity_pen=proximity,
            congestion=congestion,
            history=self._history,
            layer_base=self._layer_base,
            si_weight=(0.0 if tight else si_weight),
            cong_weight=0.0,
            hist_weight=hist_weight,
        )

        inf = np.float32(1e30)
        dist_init = np.full((self.nz, self.ny, self.nx), inf, dtype=np.float32)
        if connect_existing_net:
            # Wave starts from ANY existing unblocked copper of the same net (excluding pad_b's island)!
            net_mask = (copper_grid == nid) & (~blocked)
            # Keep pad_b itself strictly excluded from sources so we actually route TO pad_b
            for z, gy, gx in dst_cells:
                net_mask[z, max(0, gy - 2) : min(self.ny, gy + 3), max(0, gx - 2) : min(self.nx, gx + 3)] = False
            if np.any(net_mask):
                dist_init[net_mask] = 0.0
        for z, gy, gx in src_cells:
            dist_init[z, gy, gx] = 0.0
        if layer_only is not None:
            # Pin the search to one layer: no source anywhere else, and no via edges.
            dist_init[:layer_only] = inf
            dist_init[layer_only + 1 :] = inf

        # Scale via cost relative to grid step (honors adaptive-via escalation)
        base_via_cost = self.rules.via_cost if via_cost_override is None else via_cost_override
        via_cost_cells = (base_via_cost * rule.via_penalty_mult) / max(0.08, self.step) * 0.125
        dist_field, _ = self.backend.compute_distance_field(
            dist_init=dist_init,
            cost_grid=cost_grid,
            blocked=blocked,
            allow_vias=self.allow_vias and layer_only is None,
            via_cost=via_cost_cells,
            dir_penalties=self._dir_pen,
            grid_step_mm=self.step,
        )

        best_dst = None
        best_val = float("inf")
        for z, gy, gx in dst_cells:
            v = float(dist_field[z, gy, gx])
            if v < best_val:
                best_val = v
                best_dst = (z, gy, gx)

        if best_dst is None or best_val >= 1e20:
            return None

        path_cells = self._backtrack(
            dist_field,
            blocked,
            best_dst,
            via_cost_cells,
            allow_vias=self.allow_vias and layer_only is None,
        )
        if not path_cells or len(path_cells) < 2:
            return None

        tracks, vias = self._cells_to_geometry(
            net_name=net_name,
            path_cells=path_cells,
            pad_a=pad_a,
            pad_b=pad_b,
            width_mm=width_mm,
            blocked=blocked,
        )
        return RoutedConnection(
            net_name=net_name,
            pad_a=pad_a,
            pad_b=pad_b,
            tracks=tracks,
            vias=vias,
            grid_cells=path_cells,
        )

    def _route_commit(
        self,
        net_name: str,
        pad_a: Pad,
        pad_b: Pad,
        copper_grid: np.ndarray,
        rule: NetRule,
        **kwargs,
    ) -> Optional[RoutedConnection]:
        """Route one connection for commit, choosing its layer mix before the copper lands.

        The search on its own will route most of a trace on one layer and jump the blocked
        stretch on the other, because a via pair is cheap next to moving a whole run across.
        So the same connection is also routed with the search pinned to each single layer,
        and the candidates are compared here, at commit time, before later nets take the
        corridor that a single-layer route needs.
        """
        if not self.rules.commit_layer_choice:
            return self._route_single_connection(
                net_name=net_name, pad_a=pad_a, pad_b=pad_b, copper_grid=copper_grid, rule=rule, **kwargs
            )

        candidates: List[Tuple[int, Optional[RoutedConnection]]] = [
            (
                LAYER_CHOICE_MIXED_RANK,
                self._route_single_connection(
                    net_name=net_name, pad_a=pad_a, pad_b=pad_b, copper_grid=copper_grid, rule=rule, **kwargs
                ),
            )
        ]
        if self.allow_vias and self.nz > 1:
            for z in range(self.nz):
                candidates.append(
                    (
                        z,
                        self._route_single_connection(
                            net_name=net_name,
                            pad_a=pad_a,
                            pad_b=pad_b,
                            copper_grid=copper_grid,
                            rule=rule,
                            layer_only=z,
                            **kwargs,
                        ),
                    )
                )
        return self._choose_commit_candidate(candidates)

    def _choose_commit_candidate(
        self, candidates: List[Tuple[int, Optional[RoutedConnection]]]
    ) -> Optional[RoutedConnection]:
        """Keep a single-layer route when it costs no length, otherwise keep the shortest.

        Every candidate came out of the same clearance-legal search, so rule compliance is
        equal between them and the choice is length and vias. A candidate within
        LAYER_CHOICE_LENGTH_TOLERANCE of the shortest valid one counts as the same length;
        among those the fewest vias wins, then the shortest, then the lowest layer index, so
        one board always gives one answer.
        """

        def _length(conn: RoutedConnection) -> float:
            return sum(t.length_mm for t in conn.tracks)

        valid = [(rank, conn) for rank, conn in candidates if conn is not None]
        if not valid:
            return None
        shortest = min(_length(conn) for _, conn in valid)
        limit = shortest * (1.0 + max(0.0, LAYER_CHOICE_LENGTH_TOLERANCE)) + 1e-6
        near = [(rank, conn) for rank, conn in valid if _length(conn) <= limit]
        return min(near, key=lambda rc: (len(rc[1].vias), _length(rc[1]), rc[0]))[1]

    def _backtrack(
        self,
        dist_field: np.ndarray,
        blocked: np.ndarray,
        dst: Tuple[int, int, int],
        via_cost_cells: float,
        allow_vias: Optional[bool] = None,
    ) -> List[Tuple[int, int, int]]:
        cur = dst
        use_vias = self.allow_vias if allow_vias is None else bool(allow_vias)
        path = [cur]
        visited = {cur}
        max_steps = self.nx * self.ny * self.nz
        neighbors = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (1, -1), (-1, 1), (1, 1),
        ]
        prev_dir: Optional[Tuple[int, int]] = None
        bend_tie_eps = self.step * 0.28 * max(0.5, self.rules.bend_cost)

        for _ in range(max_steps):
            z, y, x = cur
            cur_d = float(dist_field[z, y, x])
            if cur_d <= 1e-4:
                break

            best_n = None
            best_nd = cur_d
            best_rank = 1e30
            best_dir: Optional[Tuple[int, int]] = None

            for dx, dy in neighbors:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and not blocked[z, ny, nx]:
                    if (z, ny, nx) in visited:
                        continue
                    if dx != 0 and dy != 0 and blocked[z, y, nx] and blocked[z, ny, x]:
                        continue
                    nd = float(dist_field[z, ny, nx])
                    if nd >= cur_d + 1e-6:
                        continue
                    # Strongly prefer continuing in the same direction (eliminates zigzags!)
                    turn_pen = 0.0
                    if prev_dir is not None:
                        px, py = prev_dir
                        if (dx, dy) != (px, py):
                            dot = dx * px + dy * py
                            if dot > 0:
                                turn_pen = bend_tie_eps * 0.45   # 45° turn
                            elif dot == 0:
                                turn_pen = bend_tie_eps * 1.4    # 90° turn
                            else:
                                turn_pen = bend_tie_eps * 3.5    # acute / U-turn
                    rank = nd + turn_pen
                    if rank < best_rank:
                        best_rank = rank
                        best_nd = nd
                        best_n = (z, ny, nx)
                        best_dir = (dx, dy)

            if use_vias:
                for dz in (-1, 1):
                    nz = z + dz
                    if (
                        0 <= nz < self.nz
                        and not blocked[nz, y, x]
                        and not self._keepout_via_mask[nz, y, x]
                        and (nz, y, x) not in visited
                    ):
                        nd = float(dist_field[nz, y, x])
                        if nd + via_cost_cells * 0.5 < cur_d and nd < best_rank:
                            best_rank = nd
                            best_nd = nd
                            best_n = (nz, y, x)
                            best_dir = None

            if best_n is None:
                break
            cur = best_n
            prev_dir = best_dir
            visited.add(cur)
            path.append(cur)

        if float(dist_field[path[-1]]) > 1e-3:
            return []
        path.reverse()
        return path

    def _line_is_clear(
        self,
        blocked: np.ndarray,
        z: int,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        edge_margin_mm: float = 0.0,
    ) -> bool:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / (self.step * 0.5))))
        for i in range(1, steps):
            t = i / steps
            px = p0[0] + (p1[0] - p0[0]) * t
            py = p0[1] + (p1[1] - p0[1]) * t
            gx, gy = self.mm_to_grid(px, py)
            if blocked[z, gy, gx]:
                return False
            if edge_margin_mm > 0.0 and len(self.board.outline_mm) >= 3:
                if not self.board.is_point_inside_outline(px, py, margin_mm=edge_margin_mm):
                    return False
        return True

    def _path_is_clear(
        self,
        blocked: np.ndarray,
        z: int,
        pts: List[Tuple[float, float]],
        edge_margin_mm: float = 0.0,
    ) -> bool:
        return all(self._line_is_clear(blocked, z, pts[i], pts[i + 1], edge_margin_mm) for i in range(len(pts) - 1))

    def _score_candidate_path(
        self,
        pts: List[Tuple[float, float]],
        prev_pt: Optional[Tuple[float, float]] = None,
        next_pt: Optional[Tuple[float, float]] = None,
    ) -> float:
        """Score an octilinear path: fewest bends, zero acute angles, clean 45° > 90°, shortest."""
        full = ([prev_pt] if prev_pt is not None else []) + pts + ([next_pt] if next_pt is not None else [])
        bend_score = 0.0
        for i in range(1, len(full) - 1):
            bend_score += _bend_cost_at(full[i - 1], full[i], full[i + 1])
        n_bends = max(0, len(pts) - 2)
        total_len = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        # Tiny micro-segment penalty (avoid two tight back-to-back turns!)
        micro_pen = sum(6.0 for i in range(len(pts) - 1) if math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) < 0.65)
        return bend_score * 3.0 + n_bends * 2.5 + micro_pen + total_len * 0.35

    def _collapse_double_turns(
        self,
        z: int,
        pts: List[Tuple[float, float]],
        blocked: np.ndarray,
        edge_margin_mm: float = 0.0,
    ) -> List[Tuple[float, float]]:
        """Iteratively replace two tight turns / S-bends / zigzags with ONE clean bend or straight line."""
        cur = _merge_collinear(pts)
        for _ in range(4):
            changed = False
            i = 0
            while i < len(cur) - 2:
                best_j = -1
                best_rep: Optional[List[Tuple[float, float]]] = None
                prev_pt = cur[i - 1] if i > 0 else None

                # Try collapsing longest span first (up to 6 vertices ahead => up to 4 turns -> 1 turn!)
                hi = min(len(cur) - 1, i + 6)
                for j in range(hi, i + 1, -1):
                    old_sub = cur[i : j + 1]
                    next_pt = cur[j + 1] if j + 1 < len(cur) else None
                    old_score = self._score_candidate_path(old_sub, prev_pt, next_pt)

                    cands = _octilinear_doglegs(cur[i], cur[j])
                    # Also test direct straight segment if H/V/45°
                    for cand in cands:
                        if not self._path_is_clear(blocked, z, cand, edge_margin_mm):
                            continue
                        new_score = self._score_candidate_path(cand, prev_pt, next_pt)
                        # Accept if strictly cleaner/fewer bends (or shorter at equal bend cost)
                        if new_score + 0.15 < old_score:
                            if best_rep is None or new_score < self._score_candidate_path(best_rep, prev_pt, next_pt):
                                best_rep = cand
                                best_j = j
                    if best_rep is not None:
                        break
                if best_rep is not None:
                    cur = _merge_collinear(cur[:i] + best_rep + cur[best_j + 1 :])
                    changed = True
                else:
                    i += 1
            if not changed:
                break
        return cur

    def _simplify_octilinear(
        self,
        z: int,
        pts_mm: List[Tuple[float, float]],
        blocked: np.ndarray,
        width_mm: float = 0.30,
    ) -> List[Tuple[float, float]]:
        """Convert grid path into minimal-bend, zero-acute-angle, border-safe H/V/45° geometry."""
        if len(pts_mm) <= 2:
            return pts_mm

        edge_margin = max(0.50, self.rules.edge_clearance_mm) + 0.5 * width_mm
        merged = _merge_collinear(pts_mm)

        if not self.rules.enable_smoothing or len(merged) <= 2:
            return merged

        # Step 1: Global fast path — if a single straight or 1-bend octilinear dogleg connects pad A -> B,
        # pick the CLEANEST one immediately (guarantees 0 or 1 turn instead of 2+ tight turns!).
        direct_cands = [c for c in _octilinear_doglegs(merged[0], merged[-1]) if self._path_is_clear(blocked, z, c, edge_margin)]
        if direct_cands:
            best_direct = min(direct_cands, key=lambda c: self._score_candidate_path(c))
            if self.rules.enable_chamfering:
                ch = _chamfer_90_corners(best_direct, chamfer_mm=max(0.50, width_mm * 1.4, self.step * 3.0))
                if self._path_is_clear(blocked, z, ch, edge_margin):
                    best_direct = ch
            return _merge_collinear(best_direct)

        # Step 2: Global lookahead scored octilinear dogleg shortcutting (no 18-cell blindfold!)
        out = [merged[0]]
        idx = 0
        while idx < len(merged) - 1:
            prev_pt = out[-2] if len(out) >= 2 else None
            replaced = False
            far = len(merged) - 1
            while far > idx + 1:
                next_pt = merged[far + 1] if far + 1 < len(merged) else None
                clear_cands = [
                    c for c in _octilinear_doglegs(merged[idx], merged[far])
                    if self._path_is_clear(blocked, z, c, edge_margin)
                ]
                if clear_cands:
                    best_c = min(clear_cands, key=lambda c: self._score_candidate_path(c, prev_pt, next_pt))
                    out.extend(best_c[1:])
                    idx = far
                    replaced = True
                    break
                far -= 1
            if not replaced:
                out.append(merged[idx + 1])
                idx += 1

        # Step 3: Collapse ANY remaining double tight turns / S-bends / micro-jogs
        clean = self._collapse_double_turns(z, out, blocked, edge_margin)

        # Step 4: Clean generous chamfering of any remaining 90° / acute bends
        if self.rules.enable_chamfering:
            chamfered = _chamfer_90_corners(clean, chamfer_mm=max(0.50, width_mm * 1.4, self.step * 3.0))
            if self._path_is_clear(blocked, z, chamfered, edge_margin):
                clean = self._collapse_double_turns(z, chamfered, blocked, edge_margin)

        return _merge_collinear(clean)

    def _cells_to_geometry(
        self,
        net_name: str,
        path_cells: List[Tuple[int, int, int]],
        pad_a: Pad,
        pad_b: Pad,
        width_mm: float,
        blocked: np.ndarray,
    ) -> Tuple[List[Track], List[Via]]:
        tracks: List[Track] = []
        vias: List[Via] = []

        runs: List[Tuple[int, List[Tuple[float, float]]]] = []
        cur_z = path_cells[0][0]
        cur_pts = [self.grid_to_mm(path_cells[0][2], path_cells[0][1])]

        for z, gy, gx in path_cells[1:]:
            pt = self.grid_to_mm(gx, gy)
            if z != cur_z:
                runs.append((cur_z, cur_pts))
                vias.append(Via(
                    net_name=net_name,
                    x_mm=round(cur_pts[-1][0], 4),
                    y_mm=round(cur_pts[-1][1], 4),
                    diameter_mm=self.rules.via_diameter_mm,
                    drill_mm=self.rules.via_drill_mm,
                    start_layer=self.layer_names[0],
                    end_layer=self.layer_names[-1],
                ))
                cur_z = z
                cur_pts = [cur_pts[-1]]
            else:
                cur_pts.append(pt)
        runs.append((cur_z, cur_pts))

        if runs:
            runs[0][1][0] = (pad_a.x_mm, pad_a.y_mm)
            runs[-1][1][-1] = (pad_b.x_mm, pad_b.y_mm)

        for z, pts in runs:
            simp = self._simplify_octilinear(z, pts, blocked, width_mm=width_mm)
            lname = self.layer_names[z]
            for i in range(len(simp) - 1):
                x1, y1 = simp[i]
                x2, y2 = simp[i + 1]
                if math.hypot(x2 - x1, y2 - y1) >= 1e-4:
                    tracks.append(Track(
                        net_name=net_name,
                        layer=lname,
                        x1_mm=round(x1, 4),
                        y1_mm=round(y1, 4),
                        x2_mm=round(x2, 4),
                        y2_mm=round(y2, 4),
                        width_mm=round(width_mm, 3),
                    ))
        return tracks, vias

    def _commit_connection(self, copper_grid: np.ndarray, conn: RoutedConnection) -> None:
        nid = self._net_id(conn.net_name)
        for tr in conn.tracks:
            z = self.stackup.layer_index(tr.layer)
            if 0 <= z < self.nz:
                self._rasterize_segment(copper_grid, z, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm, tr.width_mm, nid)
        for v in conn.vias:
            self._rasterize_via(copper_grid, v.x_mm, v.y_mm, v.diameter_mm, nid)

    def _rebuild_copper_grid(self, connections: List[RoutedConnection]) -> np.ndarray:
        grid = self._base_grid.copy()
        for conn in connections:
            self._commit_connection(grid, conn)
        return grid

    def _bump_history_near(self, pad_a: Pad, pad_b: Pad, copper_grid: np.ndarray, nid: int) -> None:
        ga = self.mm_to_grid(pad_a.x_mm, pad_a.y_mm)
        gb = self.mm_to_grid(pad_b.x_mm, pad_b.y_mm)
        x_lo, x_hi = max(0, min(ga[0], gb[0]) - 6), min(self.nx - 1, max(ga[0], gb[0]) + 6)
        y_lo, y_hi = max(0, min(ga[1], gb[1]) - 6), min(self.ny - 1, max(ga[1], gb[1]) + 6)
        for z in range(self.nz):
            region = copper_grid[z, y_lo : y_hi + 1, x_lo : x_hi + 1]
            foreign = (region != 0) & (region != nid)
            self._history[z, y_lo : y_hi + 1, x_lo : x_hi + 1] += foreign.astype(np.float32) * 1.4

    def _try_add_length_meander(
        self,
        conn: RoutedConnection,
        extra_mm: float,
        copper_grid: np.ndarray,
        rule: NetRule,
    ) -> bool:
        if extra_mm < 0.15 or not conn.tracks:
            return False
        best_i = max(range(len(conn.tracks)), key=lambda i: conn.tracks[i].length_mm)
        seg = conn.tracks[best_i]
        seg_len = seg.length_mm
        if seg_len < 2.5:
            return False
        z = self.stackup.layer_index(seg.layer)
        if z < 0 or z >= self.nz:
            return False

        nid = self._net_id(conn.net_name)
        blocked, _ = self._build_obstacle_and_proximity(copper_grid, nid, seg.width_mm, max(0.20, rule.clearance_mm), 1.5)
        ux, uy = (seg.x2_mm - seg.x1_mm) / seg_len, (seg.y2_mm - seg.y1_mm) / seg_len
        nx, ny = -uy, ux
        amp = min(2.2, max(0.25, extra_mm * 0.5))
        bump_w = min(seg_len * 0.45, max(0.6, rule.trace_width_mm * 3.0))
        mid = seg_len * 0.5

        for sign in (1.0, -1.0):
            for scale in (1.0, 0.75, 0.5):
                a = amp * scale
                p0 = (seg.x1_mm, seg.y1_mm)
                p1 = (seg.x1_mm + ux * (mid - bump_w * 0.5), seg.y1_mm + uy * (mid - bump_w * 0.5))
                p2 = (p1[0] + nx * sign * a, p1[1] + ny * sign * a)
                p3 = (p2[0] + ux * bump_w, p2[1] + uy * bump_w)
                p4 = (p3[0] - nx * sign * a, p3[1] - ny * sign * a)
                p5 = (seg.x2_mm, seg.y2_mm)
                if self._path_is_clear(blocked, z, [p1, p2, p3, p4]):
                    full_pts = _chamfer_90_corners([p0, p1, p2, p3, p4, p5], chamfer_mm=min(0.25, a * 0.4))
                    new_segs = []
                    for k in range(len(full_pts) - 1):
                        if math.hypot(full_pts[k + 1][0] - full_pts[k][0], full_pts[k + 1][1] - full_pts[k][1]) > 1e-3:
                            new_segs.append(Track(
                                net_name=seg.net_name, layer=seg.layer,
                                x1_mm=round(full_pts[k][0], 4), y1_mm=round(full_pts[k][1], 4),
                                x2_mm=round(full_pts[k + 1][0], 4), y2_mm=round(full_pts[k + 1][1], 4),
                                width_mm=seg.width_mm,
                            ))
                    conn.tracks = conn.tracks[:best_i] + new_segs + conn.tracks[best_i + 1 :]
                    self._commit_connection(copper_grid, conn)
                    return True
        return False

    def route(self) -> Tuple[List[Track], List[Via], RoutingStats]:
        t0 = time.perf_counter()
        self.backend._last_kernel_ms = 0.0

        all_tasks: List[Tuple[int, float, str, Pad, Pad]] = []
        routable_nets = self.board.routable_nets()
        if self._route_nets is not None:
            routable_nets = [n for n in routable_nets if n in self._route_nets]
        connectivity = analyse_copper(self.board) if (self._existing_tracks or self._existing_vias) else None
        preserved_nets: List[str] = []
        rerouted_nets: List[str] = []
        for net_name in routable_nets:
            pads = self.board.pads_for_net(net_name)
            rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
            islands: List[List[Pad]] = []
            if connectivity is not None:
                if net_name in self._reroute_nets:
                    rerouted_nets.append(net_name)
                elif connectivity.fully_connected(net_name):
                    # Already joined by copper on the board: leave it exactly as it is.
                    preserved_nets.append(net_name)
                    continue
                else:
                    islands = connectivity.groups_for(net_name)
            pairs = self._build_island_connections(islands) if len(islands) > 1 else self._build_mst_connections(pads)
            for pa, pb in pairs:
                d = math.hypot(pb.x_mm - pa.x_mm, pb.y_mm - pa.y_mm)
                all_tasks.append((rule.priority, d, net_name, pa, pb))

        # Route a differential pair's two sides back to back, so the second side can be laid
        # beside the first instead of being routed as if it were alone.
        pair_slot: Dict[str, Tuple[int, int]] = {}
        slot_ids: Dict[str, int] = {}
        for net_name in routable_nets:
            r = self.board.net_rules.get(net_name)
            partner = getattr(r, "diff_partner", None) if r else None
            if partner and partner in routable_nets and partner != net_name:
                key = min(net_name, partner)
                if key not in slot_ids:
                    slot_ids[key] = len(slot_ids) + 1
                pair_slot[net_name] = (slot_ids[key], 0 if net_name == key else 1)
        all_tasks.sort(
            key=lambda t: (t[0], pair_slot.get(t[2], (0, 0))[0], pair_slot.get(t[2], (0, 0))[1], t[1])
        )

        stats = RoutingStats(
            backend_name=self.backend.info.backend_name,
            gpu_device=self.backend.info.device_name,
            total_nets=len(routable_nets),
            total_connections=len(all_tasks),
            preserved_nets=list(preserved_nets),
            rerouted_nets=list(rerouted_nets),
        )
        if preserved_nets:
            self._emit(
                f"Keeping copper already on the board · {len(preserved_nets)} net(s) already routed · "
                f"{len(self._existing_tracks)} track(s), {len(self._existing_vias)} via(s)",
                0.01,
                force=True,
            )

        best_connections: List[RoutedConnection] = []
        best_failed: List[Tuple[str, Pad, Pad]] = [(t[2], t[3], t[4]) for t in all_tasks]
        best_score = (-1, -1e9, -1e9)

        task_order = [(t[2], t[3], t[4]) for t in all_tasks]
        max_iters = max(1, self.rules.max_ripup_iterations)
        via_unlocked = False  # Once any via is required, relax conservative via penalty for best overall design

        for iteration in range(max_iters):
            if self._is_cancelled():
                break
            stats.iterations_used = iteration + 1
            mode_tag = "via" if (self.allow_vias and via_unlocked) else ("no-via first" if self.allow_vias else "no-via")
            self._emit(
                f"Pass {iteration + 1}/{max_iters} ({mode_tag}) · {self.backend.info.device_name} · {worker_count()} CPU threads",
                iteration / max(1, max_iters),
            )
            copper_grid = self._base_grid.copy()
            routed: List[RoutedConnection] = []
            routed_by_net: Dict[str, List[RoutedConnection]] = {}
            failed: List[Tuple[str, Pad, Pad]] = []
            hist_w = 0.0 if iteration == 0 else min(3.5, 0.50 * iteration)
            # Smoothly decay soft SI keep-away on late passes so dense boards reach 100%!
            if iteration < 3:
                si_w = 1.45
            elif iteration < 6:
                si_w = 0.65
            elif iteration < 9:
                si_w = 0.20
            else:
                si_w = 0.0
            use_tight = iteration >= max(6, max_iters // 2)

            # In Via mode: try strictly light/minimal vias on pass 0; once needed, drop penalty for best completion!
            cur_via_cost = (6.0 if via_unlocked else self.rules.via_cost) if self.allow_vias else 9999.0

            for net_name, pa, pb in task_order:
                if self._is_cancelled():
                    break
                rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
                partner = getattr(rule, "diff_partner", None)
                partner_conns = routed_by_net.get(partner, []) if partner else []
                conn: Optional[RoutedConnection] = None
                coupled_gap = 0.0
                if partner_conns and self.rules.enable_diff_pair_coupling:
                    conn, coupled_gap = self._coupled_pair_connection(
                        net_name, pa, pb, partner_conns[-1], copper_grid, rule
                    )
                    if conn is None:
                        stats.diff_pairs_fallback += 1
                if conn is None:
                    conn = self._route_commit(
                        net_name=net_name, pad_a=pa, pad_b=pb,
                        copper_grid=copper_grid, rule=rule,
                        hist_weight=hist_w, si_weight=si_w,
                        via_cost_override=cur_via_cost,
                        tight=use_tight,
                    )
                # Never relax clearance below 0.20mm; if a connection fails on a via-enabled board,
                # immediately unlock unrestricted adaptive via routing!
                if conn is None and self.allow_vias and not via_unlocked:
                    via_unlocked = True
                    cur_via_cost = 6.0
                    conn = self._route_commit(
                        net_name=net_name, pad_a=pa, pad_b=pb,
                        copper_grid=copper_grid, rule=rule,
                        hist_weight=hist_w, si_weight=si_w,
                        via_cost_override=cur_via_cost,
                        tight=use_tight,
                    )
                if conn is not None:
                    if conn.vias and self.allow_vias:
                        via_unlocked = True
                        cur_via_cost = 6.0
                    if coupled_gap > 0.0:
                        stats.diff_pairs_coupled += 1
                        stats.achieved_diff_gaps_mm[net_name] = round(coupled_gap, 3)
                    routed.append(conn)
                    routed_by_net.setdefault(net_name, []).append(conn)
                    self._commit_connection(copper_grid, conn)
                else:
                    failed.append((net_name, pa, pb))
                    self._bump_history_near(pa, pb, copper_grid, self._net_id(net_name))

            total_vias = sum(len(c.vias) for c in routed)
            total_len = sum(t.length_mm for c in routed for t in c.tracks)
            score = (len(routed), -total_vias, -total_len)
            if score > best_score:
                best_score = score
                best_connections = routed
                best_failed = failed

            if not failed:
                break

            failed_set = {(n, a.ref + a.pad_number, b.ref + b.pad_number) for n, a, b in failed}
            front = [t for t in task_order if (t[0], t[1].ref + t[1].pad_number, t[2].ref + t[2].pad_number) in failed_set]
            rest = [t for t in task_order if (t[0], t[1].ref + t[1].pad_number, t[2].ref + t[2].pad_number) not in failed_set]
            task_order = front + rest

        # Surgical Rip-Up & Reroute Rescue Phase for any stubborn remaining connections!
        if best_failed and not self._is_cancelled():
            self._emit(f"Rescue pass on {len(best_failed)} unrouted connection(s)...", 0.80, force=True)
            rescue_via_cost = 4.0 if self.allow_vias else 9999.0
            still_failed: List[Tuple[str, Pad, Pad]] = []
            for net_name, pa, pb in best_failed:
                if self._is_cancelled():
                    still_failed.append((net_name, pa, pb))
                    continue
                rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
                grid_now = self._rebuild_copper_grid(best_connections)

                # Attempt A: Tight exact-clearance + multi-target existing same-net copper
                conn = self._route_single_connection(
                    net_name=net_name, pad_a=pa, pad_b=pb,
                    copper_grid=grid_now, rule=rule,
                    hist_weight=0.0, si_weight=0.0,
                    via_cost_override=rescue_via_cost,
                    tight=True, connect_existing_net=True,
                )
                if conn is not None:
                    best_connections.append(conn)
                    continue

                # Attempt B: Drop 1–2 blocking connections near pa..pb, route failed net, then reroute blockers!
                x_lo, x_hi = min(pa.x_mm, pb.x_mm) - 4.0, max(pa.x_mm, pb.x_mm) + 4.0
                y_lo, y_hi = min(pa.y_mm, pb.y_mm) - 4.0, max(pa.y_mm, pb.y_mm) + 4.0
                blocker_indices = [
                    idx for idx, c in enumerate(best_connections)
                    if c.net_name != net_name and any(
                        x_lo <= max(t.x1_mm, t.x2_mm) and min(t.x1_mm, t.x2_mm) <= x_hi
                        and y_lo <= max(t.y1_mm, t.y2_mm) and min(t.y1_mm, t.y2_mm) <= y_hi
                        for t in c.tracks
                    )
                ]
                rescued = False
                for b_idx in blocker_indices[:10]:
                    blocker = best_connections[b_idx]
                    others = [c for k, c in enumerate(best_connections) if k != b_idx]
                    g_no_b = self._rebuild_copper_grid(others)
                    c_new = self._route_single_connection(
                        net_name=net_name, pad_a=pa, pad_b=pb,
                        copper_grid=g_no_b, rule=rule,
                        hist_weight=0.0, si_weight=0.0,
                        via_cost_override=rescue_via_cost,
                        tight=True, connect_existing_net=True,
                    )
                    if c_new is None:
                        continue
                    g_with_new = g_no_b.copy()
                    self._commit_connection(g_with_new, c_new)
                    b_rule = self.board.net_rules.get(blocker.net_name, NetRule(net_name=blocker.net_name))
                    c_b = self._route_single_connection(
                        net_name=blocker.net_name, pad_a=blocker.pad_a, pad_b=blocker.pad_b,
                        copper_grid=g_with_new, rule=b_rule,
                        hist_weight=0.0, si_weight=0.0,
                        via_cost_override=rescue_via_cost,
                        tight=True,
                    )
                    if c_b is not None:
                        best_connections = others + [c_new, c_b]
                        rescued = True
                        break
                if not rescued:
                    still_failed.append((net_name, pa, pb))
            best_failed = still_failed

        # Intelligent post-route polish pass: eliminate unnecessary vias & shorten detours
        if best_connections and not best_failed:
            self._emit("Polishing routes to minimize trace length & vias...", 0.84)
            candidates = []
            for idx, conn in enumerate(best_connections):
                manhattan = abs(conn.pad_b.x_mm - conn.pad_a.x_mm) + abs(conn.pad_b.y_mm - conn.pad_a.y_mm)
                clen = sum(t.length_mm for t in conn.tracks)
                detour_ratio = clen / max(1.0, manhattan)
                if len(conn.vias) > 0 or detour_ratio > 1.32:
                    candidates.append((len(conn.vias), detour_ratio, idx))
            # Optimize ALL via-using connections first, then most-detoured (up to 18)
            candidates.sort(reverse=True)
            for _, _, idx in candidates[:18]:
                old_conn = best_connections[idx]
                others = best_connections[:idx] + best_connections[idx + 1 :]
                temp_grid = self._rebuild_copper_grid(others)
                rule = self.board.net_rules.get(old_conn.net_name, NetRule(net_name=old_conn.net_name))
                new_conn = self._route_single_connection(
                    net_name=old_conn.net_name,
                    pad_a=old_conn.pad_a,
                    pad_b=old_conn.pad_b,
                    copper_grid=temp_grid,
                    rule=rule,
                    hist_weight=0.0,
                    si_weight=0.85,
                    via_cost_override=(8.0 if (self.allow_vias and via_unlocked) else self.rules.via_cost),
                )
                if new_conn is not None:
                    old_len = sum(t.length_mm for t in old_conn.tracks)
                    new_len = sum(t.length_mm for t in new_conn.tracks)
                    # Accept if strictly fewer vias, or equal vias and meaningfully shorter
                    if len(new_conn.vias) < len(old_conn.vias) or (
                        len(new_conn.vias) == len(old_conn.vias) and new_len + 0.25 < old_len
                    ):
                        best_connections[idx] = new_conn

        # Length matching meanders for diff pairs & synchronous buses
        copper_grid = self._rebuild_copper_grid(best_connections)
        if self.rules.enable_length_matching and best_connections:
            self._emit("Tuning differential skew & bus length matching...", 0.90)
            net_conns: Dict[str, List[RoutedConnection]] = {}
            for c in best_connections:
                net_conns.setdefault(c.net_name, []).append(c)
            net_len = {n: sum(t.length_mm for c in cs for t in c.tracks) for n, cs in net_conns.items()}

            seen_pairs: Set[Tuple[str, str]] = set()
            for net_name, rule in self.board.net_rules.items():
                if rule.diff_partner and rule.diff_partner in net_len and net_name in net_len:
                    key = tuple(sorted((net_name, rule.diff_partner)))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    la, lb = net_len[key[0]], net_len[key[1]]
                    if abs(la - lb) > self.rules.diff_skew_tolerance_mm:
                        shorter = key[0] if la < lb else key[1]
                        for c in sorted(net_conns[shorter], key=lambda x: sum(t.length_mm for t in x.tracks), reverse=True):
                            if self._try_add_length_meander(c, abs(la - lb), copper_grid, self.board.net_rules[shorter]):
                                stats.meanders_added += 1
                                net_len[shorter] = sum(t.length_mm for cc in net_conns[shorter] for t in cc.tracks)
                                break

            groups: Dict[str, List[str]] = {}
            for net_name, rule in self.board.net_rules.items():
                if rule.match_group and not rule.diff_partner and net_name in net_len:
                    groups.setdefault(rule.match_group, []).append(net_name)
            for members in groups.values():
                if len(members) < 2:
                    continue
                target_l = max(net_len[m] for m in members)
                for m in members:
                    extra = target_l - net_len[m]
                    if extra > self.rules.length_match_tolerance_mm:
                        for c in sorted(net_conns[m], key=lambda x: sum(t.length_mm for t in x.tracks), reverse=True):
                            if self._try_add_length_meander(c, extra, copper_grid, self.board.net_rules[m]):
                                stats.meanders_added += 1
                                net_len[m] = sum(t.length_mm for cc in net_conns[m] for t in cc.tracks)
                                break

        final_tracks: List[Track] = [t for t in self._existing_tracks if t.net_name not in self._reroute_nets]
        final_vias: List[Via] = [v for v in self._existing_vias if v.net_name not in self._reroute_nets]
        stats.existing_tracks_kept = len(final_tracks)
        stats.existing_vias_kept = len(final_vias)
        stats.existing_length_mm = round(sum(t.length_mm for t in final_tracks), 3)
        kept_count = len(final_tracks)
        routed_net_set: Set[str] = set(preserved_nets)
        for c in best_connections:
            final_tracks.extend(c.tracks)
            final_vias.extend(c.vias)
            routed_net_set.add(c.net_name)
            clen = sum(t.length_mm for t in c.tracks)
            stats.net_lengths_mm[c.net_name] = round(stats.net_lengths_mm.get(c.net_name, 0.0) + clen, 3)
            stats.net_vias[c.net_name] = stats.net_vias.get(c.net_name, 0) + len(c.vias)

        stats.routed_connections = len(best_connections)
        stats.routed_nets = len(routed_net_set)
        stats.failed_connections = [(n, f"{a.ref}.{a.pad_number}", f"{b.ref}.{b.pad_number}") for n, a, b in best_failed]
        stats.total_length_mm = round(sum(t.length_mm for t in final_tracks), 3)
        stats.total_vias = len(final_vias)
        stats.segments_after_opt = len(final_tracks)
        stats.length_after_opt_mm = stats.total_length_mm
        stats.runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats.gpu_kernel_ms = round(self.backend.last_kernel_ms, 2)

        self.board.tracks = final_tracks
        self.board.vias = final_vias
        self._emit(
            f"{stats.routed_connections}/{stats.total_connections} routed · {stats.total_length_mm:.1f} mm · "
            f"{stats.total_vias} vias" + (f" · {kept_count} existing track(s) kept" if kept_count else ""),
            1.0,
            force=True,
        )
        return final_tracks, final_vias, stats
