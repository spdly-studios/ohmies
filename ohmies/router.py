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

from .connectivity import _pads_copper_overlap, analyse_copper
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


def _segments_properly_intersect(
    a: Tuple[float, float], b: Tuple[float, float],
    c: Tuple[float, float], d: Tuple[float, float],
) -> bool:
    def orient(o, p, q) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return (o1 > 1e-6) != (o2 > 1e-6) and (o3 > 1e-6) != (o4 > 1e-6)


def _polyline_self_intersects(pts: List[Tuple[float, float]]) -> bool:
    n = len(pts) - 1
    if n < 3:
        return False
    for i in range(n):
        for j in range(i + 2, n):
            if _segments_properly_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                return True
    return False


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

        # Detect duplicate footprint references (without mutating the user's board!)
        ref_counts: Dict[str, int] = {}
        for fp in board.footprints:
            if fp.ref:
                ref_counts[fp.ref] = ref_counts.get(fp.ref, 0) + 1
        self._duplicate_refs: List[str] = sorted(r for r, c in ref_counts.items() if c > 1)

        # Compute copper pad density to distinguish sparse 2L boards (neutral dir_pen) from
        # dense multi-net 2L boards (mild H/V tie-breaker prevents crisscrossing Swiss cheese).
        cu_pad_count = sum(
            1 for p in board.pads
            if p.pad_type != "np_thru_hole" and any(l.endswith(".Cu") for l in p.layers)
        )
        area_cm2 = max(1.0, (bw * bh) / 100.0)
        self._cu_density = cu_pad_count / area_cm2
        self._is_dense_2l = (self.nz == 2 and self._cu_density >= 3.5)

        # Cross-layer H/V routing discipline:
        # - 1L & sparse 2L: neutral (1.0, 1.0) so no needless via pairs are introduced (todo.md #11).
        # - Dense 2L: mild 1.08x tie-breaker keeps F.Cu/B.Cu channels un-fragmented without forcing vias.
        # - 3L-4L: strong 1.28x H/V discipline protects inner reference planes.
        self._dir_pen = np.ones((self.nz, 2), dtype=np.float32)
        if self.nz >= 3:
            for z, layer in enumerate(stackup.layers[: self.nz]):
                if layer.preferred_dir == "horizontal":
                    self._dir_pen[z] = (1.0, 1.28)
                elif layer.preferred_dir == "vertical":
                    self._dir_pen[z] = (1.28, 1.0)
                else:
                    self._dir_pen[z] = (1.05, 1.05)
        elif self._is_dense_2l:
            self._dir_pen[0] = (1.0, 1.08)
            self._dir_pen[1] = (1.08, 1.0)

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
        # Skip non-copper stencil/mask-only pads (e.g. F.Paste) while keeping np_thru_hole drills!
        for pad in self.board.pads:
            if pad.pad_type != "np_thru_hole" and not any(l.endswith(".Cu") for l in pad.layers):
                continue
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
        same_net_vias: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        half_w = 0.5 * trace_width_mm
        # Keep margin tight enough for 0.50 mm-pitch QFNs while preserving legal clearance;
        # separate bit-1 via mask guarantees full via radius + clearance even with 0.15 mm tracks!
        disc_margin = max(0.03, self.step * 0.25) if tight else max(0.06, self.step * 0.55)
        min_sep_mm = half_w + clearance_mm + disc_margin
        via_sep_mm = (0.5 * self.rules.via_diameter_mm + clearance_mm + disc_margin) if self.allow_vias else 0.0
        iso_mult = 1.0 if tight else max(self.rules.crosstalk_spacing_multiplier, iso_mult_w)
        si_sep_mm = min_sep_mm + max(trace_width_mm, 0.22) * max(0.0, iso_mult - 1.0)
        blocked, proximity = build_obstacle_and_proximity_parallel(
            copper_grid, self._edge_mask, nid, self.step, min_sep_mm, si_sep_mm, via_sep_mm=via_sep_mm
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
            if via_sep_mm > 0.0:
                blocked |= self._keepout_dilated_cache[r_cells].astype(np.uint8)
            else:
                blocked |= self._keepout_dilated_cache[r_cells]
        if via_sep_mm > 0.0 and np.any(self._keepout_via_mask):
            blocked |= (self._keepout_via_mask.astype(np.uint8) << 1)
        # Prevent drilling a second same-net via too close to an existing via (hole-to-hole wall >= 0.28 mm).
        # The exact center cell stays open so new routes can reuse/merge onto the existing via!
        if via_sep_mm > 0.0 and same_net_vias:
            h2h_r = self.rules.via_drill_mm + 0.28
            r_pad = int(math.ceil(h2h_r / self.step)) + 1
            for vx, vy in same_net_vias:
                vgx, vgy = self.mm_to_grid(vx, vy)
                gx0, gx1 = max(0, vgx - r_pad), min(self.nx - 1, vgx + r_pad)
                gy0, gy1 = max(0, vgy - r_pad), min(self.ny - 1, vgy + r_pad)
                xs = self.x0 + np.arange(gx0, gx1 + 1, dtype=np.float32) * self.step
                ys = self.y0 + np.arange(gy0, gy1 + 1, dtype=np.float32) * self.step
                xx, yy = np.meshgrid(xs, ys)
                d2 = (xx - vx) ** 2 + (yy - vy) ** 2
                ring = (d2 > (0.04 * 0.04)) & (d2 < (h2h_r * h2h_r))
                blocked[:, gy0 : gy1 + 1, gx0 : gx1 + 1] |= (ring.astype(np.uint8) << 1)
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
        if pad.pad_type == "np_thru_hole" or not any(l.endswith(".Cu") for l in pad.layers):
            return []
        gx, gy = self.mm_to_grid(pad.x_mm, pad.y_mm)
        return [(z, gy, gx) for z, lname in enumerate(self.layer_names) if pad.on_layer(lname)]

    def _trace_width_and_clearance(self, rule: NetRule, tight: bool = False) -> Tuple[float, float]:
        base_w = max(self.rules.min_trace_width_mm, rule.trace_width_mm)
        width_mm = max(self.rules.min_trace_width_mm, min(base_w, 0.30)) if tight else base_w
        # Honor configured fab clearance (e.g. JLCPCB 0.15 mm) while NEVER downgrading HV rule clearances
        clearance_mm = max(0.10, self.rules.default_clearance_mm, rule.clearance_mm)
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
        partner_nid = self._net_id(partner_conn.net_name)
        # Exclude partner from the grid mask to avoid grid-quantization inflation forcing
        # extra gap; verify exact geometric edge-to-edge clearance against partner segments below.
        other_grid = copper_grid.copy()
        other_grid[other_grid == partner_nid] = 0
        # Restore partner pads (cannot route through them)
        p_pad_mask = self._pad_net_grid == partner_nid
        other_grid[p_pad_mask] = partner_nid
        blocked, _ = self._build_obstacle_and_proximity(
            other_grid, nid, width_mm, clearance_mm, rule.isolation_mult_w, tight=True
        )
        # Allow inward pad-escape near border-hugging pads without crossing below abs_floor_mm
        abs_floor = max(0.35, min(0.50, self.rules.edge_clearance_mm * 0.5))
        edge_margin = max(abs_floor, min(self.rules.edge_clearance_mm, min(
            self.board.distance_to_outline_mm(pad_a.x_mm, pad_a.y_mm),
            self.board.distance_to_outline_mm(pad_b.x_mm, pad_b.y_mm),
            self.rules.edge_clearance_mm,
        )))

        from .drc_fix import _seg_seg_distance_mm

        def _clears_partner_exact(path_pts: List[Tuple[float, float]]) -> bool:
            # Skip tiny pad-exit stub checks only if the pads themselves are already closer than min_cc
            for i in range(len(path_pts) - 1):
                a0, a1 = path_pts[i], path_pts[i + 1]
                for ptr in partner_conn.tracks:
                    d_cc = _seg_seg_distance_mm(a0, a1, (ptr.x1_mm, ptr.y1_mm), (ptr.x2_mm, ptr.y2_mm))
                    min_cc = 0.5 * (width_mm + ptr.width_mm) + gap_mm - 1e-3
                    if d_cc < min_cc:
                        return False
            return True

        for extra in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
            offset = width_mm + gap_mm + extra
            for sign in (1.0, -1.0):
                shifted = _offset_polyline(base, sign * offset)
                if _polyline_self_intersects(shifted):
                    continue
                for start_stub in _octilinear_doglegs((pad_a.x_mm, pad_a.y_mm), shifted[0]):
                    for end_stub in _octilinear_doglegs(shifted[-1], (pad_b.x_mm, pad_b.y_mm)):
                        path = _merge_collinear(start_stub + shifted[1:-1] + end_stub)
                        if len(path) < 2 or _polyline_self_intersects(path):
                            continue
                        if not self._path_is_clear(blocked, z, path, edge_margin):
                            continue
                        if not _clears_partner_exact(path):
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
        restrict_to_src_island: bool = False,
        allowed_layers: Optional[Set[int]] = None,
        allow_vias_override: Optional[bool] = None,
        via_cells_for_net: Optional[Set[Tuple[int, int]]] = None,
        existing_net_tracks: Optional[List[Track]] = None,
        existing_net_vias: Optional[List[Via]] = None,
    ) -> Optional[RoutedConnection]:
        nid = self._net_id(net_name)
        width_mm, clearance_mm = self._trace_width_and_clearance(rule, tight=tight)
        eff_allow_vias = self.allow_vias if allow_vias_override is None else bool(allow_vias_override and self.allow_vias)

        same_net_v_xy: List[Tuple[float, float]] = []
        if existing_net_vias:
            same_net_v_xy.extend((v.x_mm, v.y_mm) for v in existing_net_vias)
        if via_cells_for_net and not existing_net_vias:
            same_net_v_xy.extend(self.grid_to_mm(gx_v, gy_v) for gy_v, gx_v in via_cells_for_net)
        blocked, proximity = self._build_obstacle_and_proximity(
            copper_grid, nid, width_mm, clearance_mm, rule.isolation_mult_w, tight=tight, same_net_vias=same_net_v_xy
        )
        is_packed = blocked.dtype != np.bool_
        if allowed_layers is not None:
            blk_val = np.uint8(3) if is_packed else True
            for z in range(self.nz):
                if z not in allowed_layers:
                    blocked[z] = blk_val

        src_cells = [c for c in self._pad_cells(pad_a) if allowed_layers is None or c[0] in allowed_layers]
        dst_cells = [c for c in self._pad_cells(pad_b) if allowed_layers is None or c[0] in allowed_layers]
        if not src_cells or not dst_cells:
            return None

        escape_r = 2 if tight else 1
        pad_min_d = {
            (pad_a.x_mm, pad_a.y_mm): self.board.distance_to_outline_mm(pad_a.x_mm, pad_a.y_mm),
            (pad_b.x_mm, pad_b.y_mm): self.board.distance_to_outline_mm(pad_b.x_mm, pad_b.y_mm),
        }
        abs_floor_mm = max(0.35, min(0.50, self.rules.edge_clearance_mm * 0.5))

        def _clear_of_foreign(z: int, gy_c: int, gx_c: int) -> bool:
            cv = copper_grid[z, gy_c, gx_c]
            return cv == 0 or cv == nid

        def _unblock_track(z: int, gy_c: int, gx_c: int) -> None:
            # Clear ONLY bit 0 (track), NEVER bit 1 (via radius clearance)!
            if is_packed:
                blocked[z, gy_c, gx_c] &= np.uint8(0xFE)
            else:
                blocked[z, gy_c, gx_c] = False

        for pad_obj, pcells in ((pad_a, src_cells), (pad_b, dst_cells)):
            p_edge_d = pad_min_d[(pad_obj.x_mm, pad_obj.y_mm)]
            for z, gy, gx in pcells:
                # Always allow the pad's own exact center cell for track origination/termination.
                _unblock_track(z, gy, gx)
                for dy in range(-escape_r, escape_r + 1):
                    for dx in range(-escape_r, escape_r + 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = gy + dy, gx + dx
                        if not (0 <= ny < self.ny and 0 <= nx < self.nx):
                            continue
                        if not _clear_of_foreign(z, ny, nx):
                            continue
                        # Do not pierce straight into an adjacent foreign-copper cell center
                        if (
                            (ny > 0 and not _clear_of_foreign(z, ny - 1, nx))
                            or (ny + 1 < self.ny and not _clear_of_foreign(z, ny + 1, nx))
                            or (nx > 0 and not _clear_of_foreign(z, ny, nx - 1))
                            or (nx + 1 < self.nx and not _clear_of_foreign(z, ny, nx + 1))
                        ):
                            continue
                        if not self._edge_mask[ny, nx]:
                            _unblock_track(z, ny, nx)
                        else:
                            # Allow inward escape from border-hugging pads (never closer than 0.35–0.50 mm!)
                            px_n, py_n = self.grid_to_mm(nx, ny)
                            nd_edge = self.board.distance_to_outline_mm(px_n, py_n)
                            if nd_edge >= max(abs_floor_mm, p_edge_d - 0.15) and self.board.is_point_inside_outline(px_n, py_n):
                                _unblock_track(z, ny, nx)

        # Punch an inward escape bridge for border-hugging pads straight past _edge_mask into the interior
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
            max_bridge = max(1.5, self.rules.edge_clearance_mm + 1.2)
            steps_b = int(math.ceil(max_bridge / max(0.08, self.step)))
            for s_i in range(1, steps_b + 1):
                px_b = pad_obj.x_mm + ux * (s_i * self.step)
                py_b = pad_obj.y_mm + uy * (s_i * self.step)
                gbx, gby = self.mm_to_grid(px_b, py_b)
                if not self._edge_mask[gby, gbx]:
                    break
                for z, _, _ in pcells:
                    if not _clear_of_foreign(z, gby, gbx):
                        continue
                    if (
                        (gby > 0 and not _clear_of_foreign(z, gby - 1, gbx))
                        or (gby + 1 < self.ny and not _clear_of_foreign(z, gby + 1, gbx))
                        or (gbx > 0 and not _clear_of_foreign(z, gby, gbx - 1))
                        or (gbx + 1 < self.nx and not _clear_of_foreign(z, gby, gbx + 1))
                    ):
                        continue
                    _unblock_track(z, gby, gbx)

        # Soft layer preference penalty when NetRule.preferred_layers names valid board layers
        pref_pen = 0.0
        if rule.preferred_layers:
            pref_idx = {
                self.stackup.layer_index(ln)
                for ln in rule.preferred_layers
                if 0 <= self.stackup.layer_index(ln) < self.nz
            }
            if pref_idx:
                pref_pen = np.zeros((self.nz, 1, 1), dtype=np.float32)
                for z in range(self.nz):
                    if z not in pref_idx:
                        pref_pen[z] = 2.0

        # Compute cost field directly in NumPy (avoids 4x PCIe upload + sync readback per connection)
        eff_si = 0.0 if tight else si_weight
        cost_grid = (
            self._layer_base
            + eff_si * proximity
            + hist_weight * self._history
            + pref_pen
        ).astype(np.float32, copy=False)

        inf = np.float32(1e30)
        dist_init = np.full((self.nz, self.ny, self.nx), inf, dtype=np.float32)
        if connect_existing_net:
            # Label each layer in 2D and ONLY link layers across real same-net vias / TH pads,
            # so crossing F.Cu/B.Cu tracks without a via are never falsely merged!
            net_eq = copper_grid == nid
            net_mask = net_eq & ((blocked & 1) == 0)
            if np.any(net_mask):
                from scipy.ndimage import label

                struct_2d = np.ones((3, 3), dtype=bool)
                labeled = np.zeros((self.nz, self.ny, self.nx), dtype=np.int32)
                next_lbl = 1
                for z in range(self.nz):
                    if np.any(net_eq[z]):
                        lz, n_z = label(net_eq[z], structure=struct_2d)
                        nonzero = lz > 0
                        labeled[z, nonzero] = lz[nonzero] + (next_lbl - 1)
                        next_lbl += int(n_z)

                parent = list(range(next_lbl))

                def _uf_find(a: int) -> int:
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    return a

                def _uf_union(a: int, b: int) -> None:
                    ra, rb = _uf_find(a), _uf_find(b)
                    if ra != rb:
                        parent[rb] = ra

                if self.nz > 1:
                    # Link vertical labels at TH pad centers and existing/routed same-net vias
                    link_xy: Set[Tuple[int, int]] = set(via_cells_for_net or ())
                    for p in self.board.pads:
                        if p.net_name == net_name and p.is_through_hole:
                            gx_p, gy_p = self.mm_to_grid(p.x_mm, p.y_mm)
                            link_xy.add((gy_p, gx_p))
                    for v in self._existing_vias:
                        if v.net_name == net_name and net_name not in self._reroute_nets:
                            gx_v, gy_v = self.mm_to_grid(v.x_mm, v.y_mm)
                            link_xy.add((gy_v, gx_v))
                    for gy_l, gx_l in link_xy:
                        if 0 <= gy_l < self.ny and 0 <= gx_l < self.nx:
                            prev_l = 0
                            for z in range(self.nz):
                                cur_l = int(labeled[z, gy_l, gx_l])
                                if cur_l > 0:
                                    if prev_l > 0:
                                        _uf_union(prev_l, cur_l)
                                    prev_l = cur_l

                def _labels_near(cells: List[Tuple[int, int, int]]) -> Set[int]:
                    found: Set[int] = set()
                    for z, gy, gx in cells:
                        for dy in range(-1, 2):
                            for dx in range(-1, 2):
                                ny_c, nx_c = gy + dy, gx + dx
                                if 0 <= ny_c < self.ny and 0 <= nx_c < self.nx:
                                    lval = int(labeled[z, ny_c, nx_c])
                                    if lval > 0:
                                        found.add(_uf_find(lval))
                    return found

                dst_roots = _labels_near(dst_cells)
                root_arr = np.array([_uf_find(i) for i in range(next_lbl)], dtype=np.int32)
                root_grid = root_arr[labeled]

                if restrict_to_src_island:
                    src_roots = _labels_near(src_cells) - dst_roots
                    if src_roots:
                        net_mask &= np.isin(root_grid, list(src_roots))
                    else:
                        net_mask[:] = False
                elif dst_roots:
                    net_mask &= ~np.isin(root_grid, list(dst_roots))

                if np.any(net_mask):
                    dist_init[net_mask] = 0.0
        for z, gy, gx in src_cells:
            dist_init[z, gy, gx] = 0.0

        # Unified via cost scaled relative to grid step (1 unit = 0.125 mm equivalent)
        base_via_cost = self.rules.via_cost if via_cost_override is None else via_cost_override
        via_cost_cells = (base_via_cost * rule.via_penalty_mult) / max(0.08, self.step) * 0.125
        dist_field, _ = self.backend.compute_distance_field(
            dist_init=dist_init,
            cost_grid=cost_grid,
            blocked=blocked,
            allow_vias=eff_allow_vias,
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
            dist_field, blocked, best_dst, via_cost_cells, cost_grid=cost_grid, allow_vias=eff_allow_vias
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
            src_cells=set(src_cells),
            dst_cells=set(dst_cells),
            existing_net_tracks=existing_net_tracks,
            existing_net_vias=existing_net_vias,
        )
        return RoutedConnection(
            net_name=net_name,
            pad_a=pad_a,
            pad_b=pad_b,
            tracks=tracks,
            vias=vias,
            grid_cells=path_cells,
        )

    def _choose_best_route(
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
        restrict_to_src_island: bool = False,
        via_cells_for_net: Optional[Set[Tuple[int, int]]] = None,
        existing_net_tracks: Optional[List[Track]] = None,
        existing_net_vias: Optional[List[Via]] = None,
        single_layer_tol_ratio: float = 1.15,
        single_layer_tol_mm: float = 1.0,
        allow_max_via_override: bool = False,
    ) -> Optional[RoutedConnection]:
        """Route a connection and compare eligible single-layer routes against mixed-layer routes.

        Prefers a 0-via single-layer trace whenever its length is within the stated tolerance
        of the mixed-layer route, eliminating needless via pairs (todo.md #11).
        """
        forbid_vias = (rule.max_vias == 0) and not allow_max_via_override
        best = self._route_single_connection(
            net_name=net_name,
            pad_a=pad_a,
            pad_b=pad_b,
            copper_grid=copper_grid,
            rule=rule,
            hist_weight=hist_weight,
            si_weight=si_weight,
            via_cost_override=via_cost_override,
            tight=tight,
            connect_existing_net=connect_existing_net,
            restrict_to_src_island=restrict_to_src_island,
            via_cells_for_net=via_cells_for_net,
            existing_net_tracks=existing_net_tracks,
            existing_net_vias=existing_net_vias,
            allow_vias_override=(False if forbid_vias else None),
        )
        if best is None and forbid_vias and allow_max_via_override and self.allow_vias:
            best = self._route_single_connection(
                net_name=net_name,
                pad_a=pad_a,
                pad_b=pad_b,
                copper_grid=copper_grid,
                rule=rule,
                hist_weight=hist_weight,
                si_weight=si_weight,
                via_cost_override=via_cost_override,
                tight=tight,
                connect_existing_net=connect_existing_net,
                restrict_to_src_island=restrict_to_src_island,
                via_cells_for_net=via_cells_for_net,
                existing_net_tracks=existing_net_tracks,
                existing_net_vias=existing_net_vias,
                allow_vias_override=True,
            )
        if best is None or not self.allow_vias or not best.vias:
            return best

        # Both pads share layer(s) -> check clean 0-via single-layer alternatives
        shared_layers = [
            z for z, lname in enumerate(self.layer_names)
            if pad_a.on_layer(lname) and pad_b.on_layer(lname)
        ]
        if not shared_layers:
            return best

        pref_idx = {
            self.stackup.layer_index(ln)
            for ln in rule.preferred_layers
            if 0 <= self.stackup.layer_index(ln) < self.nz
        }
        shared_layers.sort(key=lambda z: (0 if z in pref_idx else 1, z))
        mixed_len = sum(t.length_mm for t in best.tracks)
        max_ok_len = mixed_len * single_layer_tol_ratio + single_layer_tol_mm

        best_single: Optional[RoutedConnection] = None
        best_single_len = float("inf")
        for z in shared_layers:
            cand = self._route_single_connection(
                net_name=net_name,
                pad_a=pad_a,
                pad_b=pad_b,
                copper_grid=copper_grid,
                rule=rule,
                hist_weight=hist_weight,
                si_weight=si_weight,
                via_cost_override=via_cost_override,
                tight=tight,
                connect_existing_net=connect_existing_net,
                restrict_to_src_island=restrict_to_src_island,
                via_cells_for_net=via_cells_for_net,
                existing_net_tracks=existing_net_tracks,
                existing_net_vias=existing_net_vias,
                allowed_layers={z},
                allow_vias_override=False,
            )
            if cand is None or cand.vias:
                continue
            clen = sum(t.length_mm for t in cand.tracks)
            if clen <= max_ok_len and clen < best_single_len:
                best_single = cand
                best_single_len = clen

        return best_single if best_single is not None else best

    def _backtrack(
        self,
        dist_field: np.ndarray,
        blocked: np.ndarray,
        dst: Tuple[int, int, int],
        via_cost_cells: float,
        cost_grid: Optional[np.ndarray] = None,
        allow_vias: Optional[bool] = None,
    ) -> List[Tuple[int, int, int]]:
        cur = dst
        path = [cur]
        visited = {cur}
        max_steps = self.nx * self.ny * self.nz
        eff_allow_vias = self.allow_vias if allow_vias is None else bool(allow_vias and self.allow_vias)
        neighbors = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (1, -1), (-1, 1), (1, 1),
        ]
        prev_dir: Optional[Tuple[int, int]] = None
        bend_tie_eps = self.step * 0.28 * max(0.5, self.rules.bend_cost)
        diag_step = 1.4142135

        for _ in range(max_steps):
            z, y, x = cur
            cur_d = float(dist_field[z, y, x])
            if cur_d <= 1e-4:
                break

            hm = float(self._dir_pen[z, 0])
            vm = float(self._dir_pen[z, 1])
            my_c = float(cost_grid[z, y, x]) if cost_grid is not None else 0.0
            scale = 1.0 + my_c

            best_n = None
            best_rank = 1e30
            best_dir: Optional[Tuple[int, int]] = None

            for dx, dy in neighbors:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and (int(blocked[z, ny, nx]) & 1) == 0:
                    if (z, ny, nx) in visited:
                        continue
                    if dx != 0 and dy != 0 and (int(blocked[z, y, nx]) & 1) != 0 and (int(blocked[z, ny, x]) & 1) != 0:
                        continue
                    nd = float(dist_field[z, ny, nx])
                    if nd >= cur_d - 1e-6:
                        continue
                    if cost_grid is not None:
                        if dx != 0 and dy != 0:
                            edge_cost = diag_step * 0.5 * (hm + vm) * scale
                        elif dx != 0:
                            edge_cost = hm * scale
                        else:
                            edge_cost = vm * scale
                        pred = nd + edge_cost
                        tol = max(1e-3, 0.02 * max(1.0, edge_cost))
                        if pred > cur_d + tol:
                            continue
                        err = abs(pred - cur_d)
                    else:
                        err = nd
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
                    rank = (err + turn_pen * 0.01) if cost_grid is not None else (nd + turn_pen)
                    if rank < best_rank:
                        best_rank = rank
                        best_n = (z, ny, nx)
                        best_dir = (dx, dy)

            if eff_allow_vias and (int(blocked[z, y, x]) & 3) == 0 and not np.any(self._keepout_via_mask[:, y, x]):
                via_edge = via_cost_cells + my_c
                tol_v = max(1e-3, 0.005 * max(1.0, via_edge))
                for dz in (-1, 1):
                    nz = z + dz
                    if (
                        0 <= nz < self.nz
                        and (int(blocked[nz, y, x]) & 3) == 0
                        and (nz, y, x) not in visited
                    ):
                        nd = float(dist_field[nz, y, x])
                        pred_v = nd + via_edge
                        if pred_v <= cur_d + tol_v:
                            # Only pick via when it actually matches cur_d (never unfairly beat an exact in-plane step)
                            rank_v = (abs(pred_v - cur_d) + 0.01) if cost_grid is not None else (pred_v + 0.01)
                            if rank_v < best_rank:
                                best_rank = rank_v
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
            if (int(blocked[z, gy, gx]) & 1) != 0:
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
        src_cells: Optional[Set[Tuple[int, int, int]]] = None,
        dst_cells: Optional[Set[Tuple[int, int, int]]] = None,
        existing_net_tracks: Optional[List[Track]] = None,
        existing_net_vias: Optional[List[Via]] = None,
    ) -> Tuple[List[Track], List[Via]]:
        tracks: List[Track] = []
        vias: List[Via] = []

        runs: List[Tuple[int, List[Tuple[float, float]]]] = []
        cur_z = path_cells[0][0]
        cur_pts = [self.grid_to_mm(path_cells[0][2], path_cells[0][1])]
        seen_via_xy: Set[Tuple[int, int]] = set()

        for z, gy, gx in path_cells[1:]:
            pt = self.grid_to_mm(gx, gy)
            if z != cur_z:
                runs.append((cur_z, cur_pts))
                vx, vy = round(cur_pts[-1][0], 4), round(cur_pts[-1][1], 4)
                vkey = (int(round(vx * 1000)), int(round(vy * 1000)))
                # Collapse consecutive multi-layer vertical hops (e.g. F->In1->In2->B) into ONE through-hole via!
                if vkey not in seen_via_xy:
                    seen_via_xy.add(vkey)
                    vias.append(Via(
                        net_name=net_name,
                        x_mm=vx,
                        y_mm=vy,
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

        # Only snap endpoints (or emit an immediate-via connecting stub) when the path genuinely
        # starts at pad_a / ends at pad_b on that layer — never draw flying tracks from tapped copper!
        if runs:
            layer_a = self.layer_names[runs[0][0]]
            start_at_pad = (src_cells is None or path_cells[0] in src_cells) and pad_a.on_layer(layer_a)
            if start_at_pad:
                pa_pt = (pad_a.x_mm, pad_a.y_mm)
                if len(runs[0][1]) == 1:
                    via_pt = runs[0][1][0]
                    if math.hypot(via_pt[0] - pa_pt[0], via_pt[1] - pa_pt[1]) >= 1e-4:
                        runs[0][1].insert(0, pa_pt)
                else:
                    runs[0][1][0] = pa_pt
            elif src_cells is not None and path_cells[0] not in src_cells:
                # Exact T-junction snap onto existing same-net track/via/pad centerline (zero dangling gap!)
                from .connectivity import _pad_contains
                pt0 = runs[0][1][0]
                best_snap: Optional[Tuple[float, float]] = None
                best_d = 1e9
                snap_pad_grow = max(0.30, self.step * 2.0)
                for p in self.board.pads:
                    if p.net_name == net_name and p.on_layer(layer_a):
                        if _pad_contains(p, pt0[0], pt0[1], grow_mm=snap_pad_grow):
                            d = math.hypot(pt0[0] - p.x_mm, pt0[1] - p.y_mm)
                            if d < best_d:
                                best_d = d
                                best_snap = (p.x_mm, p.y_mm)
                if existing_net_tracks:
                    for tr in existing_net_tracks:
                        if tr.layer != layer_a:
                            continue
                        dx, dy = tr.x2_mm - tr.x1_mm, tr.y2_mm - tr.y1_mm
                        l2 = dx * dx + dy * dy
                        if l2 < 1e-12:
                            px, py = tr.x1_mm, tr.y1_mm
                        else:
                            u = max(0.0, min(1.0, ((pt0[0] - tr.x1_mm) * dx + (pt0[1] - tr.y1_mm) * dy) / l2))
                            px, py = tr.x1_mm + u * dx, tr.y1_mm + u * dy
                        d = math.hypot(pt0[0] - px, pt0[1] - py)
                        max_tr_d = max(0.85, 0.5 * tr.width_mm + 0.5 * width_mm + self.step * 2.5)
                        if d <= max_tr_d and d < best_d:
                            best_d = d
                            best_snap = (round(px, 4), round(py, 4))
                if existing_net_vias:
                    for ev in existing_net_vias:
                        d = math.hypot(pt0[0] - ev.x_mm, pt0[1] - ev.y_mm)
                        max_v_d = max(0.85, 0.5 * ev.diameter_mm + 0.5 * width_mm + self.step * 2.0)
                        if d <= max_v_d and d < best_d:
                            best_d = d
                            best_snap = (round(ev.x_mm, 4), round(ev.y_mm, 4))
                if best_snap is not None and math.hypot(best_snap[0] - pt0[0], best_snap[1] - pt0[1]) >= 1e-4:
                    if len(runs[0][1]) == 1:
                        runs[0][1].insert(0, best_snap)
                    else:
                        runs[0][1][0] = best_snap

            end_ok = (dst_cells is None or path_cells[-1] in dst_cells) and pad_b.on_layer(self.layer_names[runs[-1][0]])
            if end_ok:
                pb_pt = (pad_b.x_mm, pad_b.y_mm)
                if len(runs[-1][1]) == 1:
                    via_pt = runs[-1][1][-1]
                    if math.hypot(pb_pt[0] - via_pt[0], pb_pt[1] - via_pt[1]) >= 1e-4:
                        runs[-1][1].append(pb_pt)
                else:
                    runs[-1][1][-1] = pb_pt

        for z, pts in runs:
            if len(pts) < 2:
                continue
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
            pad_region = self._pad_net_grid[z, y_lo : y_hi + 1, x_lo : x_hi + 1]
            foreign = (region != 0) & (region != nid) & (pad_region == 0)
            self._history[z, y_lo : y_hi + 1, x_lo : x_hi + 1] = np.clip(
                self._history[z, y_lo : y_hi + 1, x_lo : x_hi + 1] + foreign.astype(np.float32) * 1.4,
                0.0,
                12.0,
            )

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
        blocked, _ = self._build_obstacle_and_proximity(
            copper_grid, nid, seg.width_mm, max(0.10, self.rules.default_clearance_mm, rule.clearance_mm), 1.5
        )
        edge_margin = max(0.50, self.rules.edge_clearance_mm) + 0.5 * seg.width_mm
        ux, uy = (seg.x2_mm - seg.x1_mm) / seg_len, (seg.y2_mm - seg.y1_mm) / seg_len
        nx, ny = -uy, ux
        bump_w = min(seg_len * 0.45, max(0.6, rule.trace_width_mm * 3.0))
        mid = seg_len * 0.5

        def _build_bump(sign_val: float, height: float) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], float]:
            p0 = (seg.x1_mm, seg.y1_mm)
            p1 = (seg.x1_mm + ux * (mid - bump_w * 0.5), seg.y1_mm + uy * (mid - bump_w * 0.5))
            p2 = (p1[0] + nx * sign_val * height, p1[1] + ny * sign_val * height)
            p3 = (p2[0] + ux * bump_w, p2[1] + uy * bump_w)
            p4 = (p3[0] - nx * sign_val * height, p3[1] - ny * sign_val * height)
            p5 = (seg.x2_mm, seg.y2_mm)
            full = _chamfer_90_corners([p0, p1, p2, p3, p4, p5], chamfer_mm=min(0.25, height * 0.4))
            new_l = sum(math.hypot(full[k + 1][0] - full[k][0], full[k + 1][1] - full[k][1]) for k in range(len(full) - 1))
            return [p1, p2, p3, p4], full, new_l - seg_len

        # Compensate for 45-degree chamfer shortening so actual added length matches extra_mm accurately
        max_amp = min(2.2, max(0.35, extra_mm * 1.15))
        base_amp = min(max_amp, max(0.25, extra_mm * 0.5))
        best_pts: Optional[List[Tuple[float, float]]] = None
        best_err = extra_mm  # Must strictly reduce skew!

        for sign in (1.0, -1.0):
            # Try exact-compensation heights first (via small bisection), then reduced fallback heights
            lo, hi = 0.15, max_amp
            found_valid = False
            for _ in range(10):
                h_try = 0.5 * (lo + hi)
                raw_mid, full_pts, added = _build_bump(sign, h_try)
                clear = (
                    self._path_is_clear(blocked, z, raw_mid, edge_margin_mm=edge_margin)
                    and len(full_pts) >= 3
                    and self._path_is_clear(blocked, z, full_pts[1:-1], edge_margin_mm=edge_margin)
                )
                if clear:
                    found_valid = True
                    err = abs(added - extra_mm)
                    if err < best_err:
                        best_err = err
                        best_pts = full_pts
                    if added < extra_mm:
                        lo = h_try
                    else:
                        hi = h_try
                else:
                    hi = h_try
            if not found_valid:
                for scale in (0.75, 0.5, 0.35):
                    a = base_amp * scale
                    raw_mid, full_pts, added = _build_bump(sign, a)
                    if (
                        added > 0.05
                        and self._path_is_clear(blocked, z, raw_mid, edge_margin_mm=edge_margin)
                        and len(full_pts) >= 3
                        and self._path_is_clear(blocked, z, full_pts[1:-1], edge_margin_mm=edge_margin)
                    ):
                        err = abs(added - extra_mm)
                        if err < best_err:
                            best_err = err
                            best_pts = full_pts
                        break
            if best_pts is not None and best_err <= 0.03:
                break

        if best_pts is None:
            return False

        new_segs = []
        for k in range(len(best_pts) - 1):
            if math.hypot(best_pts[k + 1][0] - best_pts[k][0], best_pts[k + 1][1] - best_pts[k][1]) > 1e-3:
                new_segs.append(Track(
                    net_name=seg.net_name, layer=seg.layer,
                    x1_mm=round(best_pts[k][0], 4), y1_mm=round(best_pts[k][1], 4),
                    x2_mm=round(best_pts[k + 1][0], 4), y2_mm=round(best_pts[k + 1][1], 4),
                    width_mm=seg.width_mm,
                ))
        if not new_segs:
            return False
        conn.tracks = conn.tracks[:best_i] + new_segs + conn.tracks[best_i + 1 :]
        return True

    def route(self) -> Tuple[List[Track], List[Via], RoutingStats]:
        t0 = time.perf_counter()
        self.backend._last_kernel_ms = 0.0

        if self._duplicate_refs:
            preview = ", ".join(self._duplicate_refs[:8]) + ("..." if len(self._duplicate_refs) > 8 else "")
            self._emit(
                f"WARNING: {len(self._duplicate_refs)} duplicate footprint ref(s) detected ({preview}) — "
                f"fix duplicates to avoid overlapping pads and extra vias",
                0.0,
                force=True,
            )

        def _collapse_overlapping_same_ref(raw_pads: List[Pad]) -> List[Pad]:
            cu = [p for p in raw_pads if p.pad_type != "np_thru_hole" and any(l.endswith(".Cu") for l in p.layers)]
            if len(cu) < 2:
                return cu
            n = len(cu)
            par = list(range(n))
            def _f(x: int) -> int:
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x
            for i in range(n):
                for j in range(i + 1, n):
                    if cu[i].ref == cu[j].ref and _pads_copper_overlap(cu[i], cu[j]):
                        ri, rj = _f(i), _f(j)
                        if ri != rj:
                            par[rj] = ri
            groups: Dict[int, List[Pad]] = {}
            for i, p in enumerate(cu):
                groups.setdefault(_f(i), []).append(p)
            reps: List[Pad] = []
            for grp in groups.values():
                # Prefer a through-hole pad (spans all layers) or largest pad area
                reps.append(max(grp, key=lambda p: (1 if p.is_through_hole else 0, p.size_x_mm * p.size_y_mm)))
            return reps

        all_tasks: List[Tuple[int, float, str, Pad, Pad]] = []
        routable_nets = self.board.routable_nets()
        if self._route_nets is not None:
            routable_nets = [n for n in routable_nets if n in self._route_nets]
        connectivity = analyse_copper(self.board) if (self._existing_tracks or self._existing_vias) else None
        preserved_nets: List[str] = []
        rerouted_nets: List[str] = []
        net_pad_counts: Dict[str, int] = {}
        for net_name in routable_nets:
            pads = _collapse_overlapping_same_ref(self.board.pads_for_net(net_name))
            net_pad_counts[net_name] = len(pads)
            if len(pads) < 2:
                continue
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
            # On dense 1L/2L boards (no dedicated inner power/GND planes), route high-fanout
            # power/ground trunks after signals so wide trunks don't wall off MCU pin escapes.
            prio = rule.priority
            if self._is_dense_2l and rule.wire_profile in ("GND", "PWR_LOGIC", "PWR_HIGH") and len(pads) >= 8:
                prio = max(prio, 90)
            elif self.nz == 1 and rule.wire_profile in ("GND", "PWR_LOGIC", "PWR_HIGH") and len(pads) >= 8:
                prio = max(prio, 90)
            for pa, pb in pairs:
                d = math.hypot(pb.x_mm - pa.x_mm, pb.y_mm - pa.y_mm)
                all_tasks.append((prio, d, net_name, pa, pb))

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
        best_coupled_count = 0
        best_fallback_count = 0
        best_achieved_gaps: Dict[str, float] = {}
        best_coupled_nets: Set[str] = set()

        task_order = [(t[2], t[3], t[4]) for t in all_tasks]
        max_iters = max(1, self.rules.max_ripup_iterations)

        for iteration in range(max_iters):
            if self._is_cancelled():
                break
            stats.iterations_used = iteration + 1
            mode_tag = "via" if self.allow_vias else "no-via"
            self._emit(
                f"Pass {iteration + 1}/{max_iters} ({mode_tag}) · {self.backend.info.device_name} · {worker_count()} CPU threads",
                iteration / max(1, max_iters),
            )
            copper_grid = self._base_grid.copy()
            routed: List[RoutedConnection] = []
            routed_by_net: Dict[str, List[RoutedConnection]] = {}
            via_cells_by_net: Dict[str, Set[Tuple[int, int]]] = {}
            routed_pads_by_net: Dict[str, Set[Tuple[str, str]]] = {}
            failed: List[Tuple[str, Pad, Pad]] = []
            pass_coupled = 0
            pass_fallback = 0
            pass_gaps: Dict[str, float] = {}
            pass_coupled_nets: Set[str] = set()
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
            # Consistent via price across the whole pass (never collapses globally from 28 -> 6!).
            cur_via_cost = self.rules.via_cost if self.allow_vias else 9999.0

            for net_name, pa, pb in task_order:
                if self._is_cancelled():
                    break
                rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
                partner = getattr(rule, "diff_partner", None)
                partner_conns = routed_by_net.get(partner, []) if partner else []
                is_diff_primary = bool(partner and not partner_conns and self.rules.enable_diff_pair_coupling)
                conn: Optional[RoutedConnection] = None
                coupled_gap = 0.0
                if partner_conns and self.rules.enable_diff_pair_coupling:
                    conn, coupled_gap = self._coupled_pair_connection(
                        net_name, pa, pb, partner_conns[-1], copper_grid, rule
                    )
                    if conn is None:
                        pass_fallback += 1
                if conn is None:
                    # Safe Prim-order same-net tapping: ONLY tap copper proven connected to pa's island
                    pa_key = (pa.ref, pa.pad_number)
                    pb_key = (pb.ref, pb.pad_number)
                    seen_p = routed_pads_by_net.get(net_name, set())
                    tap_src = (
                        not partner
                        and net_pad_counts.get(net_name, 0) >= 3
                        and (pa_key in seen_p or pb_key in seen_p)
                    )
                    # Ensure seeded pad is always pad_a so restrict_to_src_island grows from existing copper
                    r_pa, r_pb = (pb, pa) if (tap_src and pa_key not in seen_p and pb_key in seen_p) else (pa, pb)
                    ex_tr_n = [t for c in routed_by_net.get(net_name, []) for t in c.tracks]
                    ex_tr_n.extend(t for t in self._existing_tracks if t.net_name == net_name and net_name not in self._reroute_nets)
                    ex_v_n = [v for c in routed_by_net.get(net_name, []) for v in c.vias]
                    ex_v_n.extend(v for v in self._existing_vias if v.net_name == net_name and net_name not in self._reroute_nets)
                    conn = self._choose_best_route(
                        net_name=net_name,
                        pad_a=r_pa,
                        pad_b=r_pb,
                        copper_grid=copper_grid,
                        rule=rule,
                        hist_weight=hist_w,
                        si_weight=si_w,
                        via_cost_override=cur_via_cost,
                        tight=use_tight,
                        connect_existing_net=tap_src,
                        restrict_to_src_island=tap_src,
                        via_cells_for_net=via_cells_by_net.get(net_name),
                        existing_net_tracks=ex_tr_n,
                        existing_net_vias=ex_v_n,
                        single_layer_tol_ratio=(1.25 if is_diff_primary else 1.15),
                        single_layer_tol_mm=(1.5 if is_diff_primary else 1.0),
                    )
                if conn is not None:
                    if coupled_gap > 0.0:
                        pass_coupled += 1
                        pass_gaps[net_name] = round(coupled_gap, 3)
                        pass_coupled_nets.add(net_name)
                        if partner:
                            pass_coupled_nets.add(partner)
                    routed.append(conn)
                    routed_by_net.setdefault(net_name, []).append(conn)
                    rp_set = routed_pads_by_net.setdefault(net_name, set())
                    rp_set.add((pa.ref, pa.pad_number))
                    rp_set.add((pb.ref, pb.pad_number))
                    if conn.vias:
                        vc_set = via_cells_by_net.setdefault(net_name, set())
                        for v in conn.vias:
                            gx_v, gy_v = self.mm_to_grid(v.x_mm, v.y_mm)
                            vc_set.add((gy_v, gx_v))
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
                best_coupled_count = pass_coupled
                best_fallback_count = pass_fallback
                best_achieved_gaps = pass_gaps
                best_coupled_nets = pass_coupled_nets

            if not failed:
                break

            failed_set = {(n, a.ref, a.pad_number, b.ref, b.pad_number) for n, a, b in failed}
            front = [t for t in task_order if (t[0], t[1].ref, t[1].pad_number, t[2].ref, t[2].pad_number) in failed_set]
            rest = [t for t in task_order if (t[0], t[1].ref, t[1].pad_number, t[2].ref, t[2].pad_number) not in failed_set]
            task_order = front + rest

        stats.diff_pairs_coupled = best_coupled_count
        stats.diff_pairs_fallback = best_fallback_count
        stats.achieved_diff_gaps_mm = best_achieved_gaps

        def _net_island_count(net_n: str, conns: List[RoutedConnection]) -> int:
            sub_pads = [p for p in self.board.pads if p.net_name == net_n]
            sub_tr = [t for t in self._existing_tracks if t.net_name == net_n and net_n not in self._reroute_nets]
            sub_v = [v for v in self._existing_vias if v.net_name == net_n and net_n not in self._reroute_nets]
            for c in conns:
                if c.net_name == net_n:
                    sub_tr.extend(c.tracks)
                    sub_v.extend(c.vias)
            tmp_b = BoardModel(
                name="_chk",
                width_mm=self.board.width_mm,
                height_mm=self.board.height_mm,
                copper_layers=list(self.board.copper_layers),
                pads=sub_pads,
                tracks=sub_tr,
                vias=sub_v,
            )
            return analyse_copper(tmp_b).island_count(net_n)

        # Surgical Rip-Up & Reroute Rescue Phase for any stubborn remaining connections!
        if best_failed and not self._is_cancelled():
            self._emit(f"Rescue pass on {len(best_failed)} unrouted connection(s)...", 0.80, force=True)
            rescue_via_cost = max(12.0, self.rules.via_cost * 0.65) if self.allow_vias else 9999.0
            still_failed: List[Tuple[str, Pad, Pad]] = []
            for net_name, pa, pb in best_failed:
                if self._is_cancelled():
                    still_failed.append((net_name, pa, pb))
                    continue
                rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
                grid_now = self._rebuild_copper_grid(best_connections)

                # Attempt A: Tight exact-clearance + multi-target existing same-net copper (excluding pad_b's island!)
                ex_tr_a = [t for c in best_connections if c.net_name == net_name for t in c.tracks]
                ex_tr_a.extend(t for t in self._existing_tracks if t.net_name == net_name and net_name not in self._reroute_nets)
                ex_v_a = [v for c in best_connections if c.net_name == net_name for v in c.vias]
                ex_v_a.extend(v for v in self._existing_vias if v.net_name == net_name and net_name not in self._reroute_nets)
                conn = self._choose_best_route(
                    net_name=net_name, pad_a=pa, pad_b=pb,
                    copper_grid=grid_now, rule=rule,
                    hist_weight=0.0, si_weight=0.0,
                    via_cost_override=rescue_via_cost,
                    tight=True, connect_existing_net=True,
                    existing_net_tracks=ex_tr_a,
                    existing_net_vias=ex_v_a,
                    allow_max_via_override=True,
                )
                if conn is not None:
                    best_connections.append(conn)
                    continue

                # Attempt B: Drop 1 blocking non-coupled connection near pa..pb, route failed net, then reroute blocker!
                x_lo, x_hi = min(pa.x_mm, pb.x_mm) - 4.0, max(pa.x_mm, pb.x_mm) + 4.0
                y_lo, y_hi = min(pa.y_mm, pb.y_mm) - 4.0, max(pa.y_mm, pb.y_mm) + 4.0
                blocker_indices = [
                    idx for idx, c in enumerate(best_connections)
                    if c.net_name != net_name
                    and c.net_name not in best_coupled_nets
                    and any(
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
                    c_new = self._choose_best_route(
                        net_name=net_name, pad_a=pa, pad_b=pb,
                        copper_grid=g_no_b, rule=rule,
                        hist_weight=0.0, si_weight=0.0,
                        via_cost_override=rescue_via_cost,
                        tight=True, connect_existing_net=True,
                        existing_net_tracks=[t for c in others if c.net_name == net_name for t in c.tracks],
                        existing_net_vias=[v for c in others if c.net_name == net_name for v in c.vias],
                        allow_max_via_override=True,
                    )
                    if c_new is None:
                        continue
                    g_with_new = g_no_b.copy()
                    self._commit_connection(g_with_new, c_new)
                    b_rule = self.board.net_rules.get(blocker.net_name, NetRule(net_name=blocker.net_name))
                    c_b = self._choose_best_route(
                        net_name=blocker.net_name, pad_a=blocker.pad_a, pad_b=blocker.pad_b,
                        copper_grid=g_with_new, rule=b_rule,
                        hist_weight=0.0, si_weight=0.0,
                        via_cost_override=rescue_via_cost,
                        tight=True,
                        allow_max_via_override=True,
                    )
                    if c_b is not None:
                        cand_list = others + [c_new, c_b]
                        if net_pad_counts.get(blocker.net_name, 0) >= 3:
                            if _net_island_count(blocker.net_name, cand_list) > _net_island_count(blocker.net_name, best_connections):
                                continue
                        best_connections = cand_list
                        rescued = True
                        break
                if not rescued:
                    still_failed.append((net_name, pa, pb))
            best_failed = still_failed

        # Intelligent post-route polish pass: run even when some connections failed so
        # routed nets still lose needless vias; protect coupled diff pairs and guard tapped children!
        if best_connections and not self._is_cancelled():
            self._emit("Polishing routes to minimize trace length & vias...", 0.84)
            polish_t0 = time.perf_counter()
            candidates = []
            for idx, conn in enumerate(best_connections):
                if conn.net_name in best_coupled_nets:
                    continue
                manhattan = abs(conn.pad_b.x_mm - conn.pad_a.x_mm) + abs(conn.pad_b.y_mm - conn.pad_a.y_mm)
                clen = sum(t.length_mm for t in conn.tracks)
                detour_ratio = clen / max(1.0, manhattan)
                if len(conn.vias) > 0 or detour_ratio > 1.32:
                    candidates.append((len(conn.vias), detour_ratio, idx))
            candidates.sort(reverse=True)
            for _, _, idx in candidates[:40]:
                if self._is_cancelled() or (time.perf_counter() - polish_t0) > 8.0:
                    break
                old_conn = best_connections[idx]
                others = best_connections[:idx] + best_connections[idx + 1 :]
                temp_grid = self._rebuild_copper_grid(others)
                rule = self.board.net_rules.get(old_conn.net_name, NetRule(net_name=old_conn.net_name))
                new_conn = self._choose_best_route(
                    net_name=old_conn.net_name,
                    pad_a=old_conn.pad_a,
                    pad_b=old_conn.pad_b,
                    copper_grid=temp_grid,
                    rule=rule,
                    hist_weight=0.0,
                    si_weight=0.85,
                    via_cost_override=(self.rules.via_cost if self.allow_vias else 9999.0),
                )
                if new_conn is not None:
                    old_len = sum(t.length_mm for t in old_conn.tracks)
                    new_len = sum(t.length_mm for t in new_conn.tracks)
                    # Accept if strictly fewer vias within tolerance, or equal vias and meaningfully shorter
                    improved = (len(new_conn.vias) < len(old_conn.vias) and new_len <= old_len * 1.15 + 1.0) or (
                        len(new_conn.vias) == len(old_conn.vias) and new_len + 0.25 < old_len
                    )
                    if improved:
                        # Ensure replacing old_conn doesn't leave a Steiner-tapped sibling dangling!
                        if net_pad_counts.get(old_conn.net_name, 0) >= 3:
                            before_isl = _net_island_count(old_conn.net_name, best_connections)
                            cand_list = others + [new_conn]
                            after_isl = _net_island_count(old_conn.net_name, cand_list)
                            if after_isl > before_isl:
                                continue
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
                                copper_grid = self._rebuild_copper_grid(best_connections)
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
                                copper_grid = self._rebuild_copper_grid(best_connections)
                                break

        final_tracks: List[Track] = [t for t in self._existing_tracks if t.net_name not in self._reroute_nets]
        raw_vias: List[Via] = [v for v in self._existing_vias if v.net_name not in self._reroute_nets]
        stats.existing_tracks_kept = len(final_tracks)
        stats.existing_vias_kept = len(raw_vias)
        stats.existing_length_mm = round(sum(t.length_mm for t in final_tracks), 3)
        kept_count = len(final_tracks)
        routed_net_set: Set[str] = set(preserved_nets)
        for c in best_connections:
            final_tracks.extend(c.tracks)
            raw_vias.extend(c.vias)
            routed_net_set.add(c.net_name)
            clen = sum(t.length_mm for t in c.tracks)
            stats.net_lengths_mm[c.net_name] = round(stats.net_lengths_mm.get(c.net_name, 0.0) + clen, 3)

        # Board-level via deduplication keyed on 1 um position + net + layer span (keep larger size)
        dedup_vias: Dict[Tuple[int, int, str, str, str], Via] = {}
        for v in raw_vias:
            vk = (int(round(v.x_mm * 1000)), int(round(v.y_mm * 1000)), v.net_name, v.start_layer, v.end_layer)
            prev_v = dedup_vias.get(vk)
            if prev_v is None:
                dedup_vias[vk] = v
            else:
                if v.diameter_mm > prev_v.diameter_mm or v.drill_mm > prev_v.drill_mm:
                    dedup_vias[vk] = Via(
                        net_name=prev_v.net_name,
                        x_mm=prev_v.x_mm,
                        y_mm=prev_v.y_mm,
                        diameter_mm=max(prev_v.diameter_mm, v.diameter_mm),
                        drill_mm=max(prev_v.drill_mm, v.drill_mm),
                        start_layer=prev_v.start_layer,
                        end_layer=prev_v.end_layer,
                        locked=prev_v.locked or v.locked,
                        uuid=prev_v.uuid or v.uuid,
                    )
        final_vias = list(dedup_vias.values())
        stats.net_vias = {}
        for v in final_vias:
            if v.net_name:
                stats.net_vias[v.net_name] = stats.net_vias.get(v.net_name, 0) + 1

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
