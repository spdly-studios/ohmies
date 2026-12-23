"""GPU-accelerated 1-4 layer negotiated-congestion PCB router.

Features:
- Hardware GPU wave propagation & cost fields via ComputeBackend (WGPU / RTX 5060)
- 1 to 4 copper layers (0 vias strictly enforced on 1-layer boards)
- Per-net trace width (IPC-2221 power vs impedance-controlled vs signal)
- MST multi-pin decomposition for lowest total trace length
- Rip-up and reroute with negotiated congestion history
- Soft crosstalk repulsion field (3W rule) & layer-direction preferences
- Post-route octilinear smoothing, collinear merging, line-of-sight shortcutting
- Differential pair and matched-group trombone meander length tuning
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .gpu_backend import ComputeBackend
from .models import (
    BoardModel,
    DesignRules,
    NetRole,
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
    grid_cells: List[Tuple[int, int, int]] = field(default_factory=list)  # (z, y, x)


class ViaPathRouter:
    """Multi-layer 1-4L GPU-accelerated PCB router."""

    def __init__(
        self,
        board: BoardModel,
        stackup: Stackup,
        rules: DesignRules,
        backend: Optional[ComputeBackend] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ):
        self.board = board
        self.stackup = stackup
        self.rules = rules
        self.backend = backend or ComputeBackend(prefer_gpu=rules.prefer_gpu)
        self.progress_callback = progress_callback

        self.x0, self.y0, self.x1, self.y1 = board.bounds()
        bw = max(5.0, self.x1 - self.x0)
        bh = max(5.0, self.y1 - self.y0)

        # Keep GPU memory compact and responsive (target <= ~480 cells per axis)
        step = max(0.08, rules.grid_step_mm)
        max_dim = 480
        if bw / step > max_dim or bh / step > max_dim:
            step = max(bw / max_dim, bh / max_dim)
        self.step = step

        self.nx = int(math.ceil(bw / step)) + 1
        self.ny = int(math.ceil(bh / step)) + 1
        self.nz = max(1, min(4, stackup.layer_count))
        self.layer_names = [l.name for l in stackup.layers[: self.nz]]
        self.allow_vias = bool(rules.allow_vias and self.nz > 1)

        # Build static pad geometry lookup per layer
        self._pad_net_grid = np.zeros((self.nz, self.ny, self.nx), dtype=np.int32)
        self._pad_owner: Dict[Tuple[int, int, int], str] = {}
        self._net_to_id: Dict[str, int] = {"": 0}
        self._id_to_net: Dict[int, str] = {0: ""}
        self._edge_mask = np.zeros((self.ny, self.nx), dtype=bool)
        self._history = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)

        # Direction penalties per layer (encourage Manhattan alternation on 2-4L)
        self._dir_pen = np.ones((self.nz, 2), dtype=np.float32)
        for z, layer in enumerate(stackup.layers[: self.nz]):
            if self.nz == 1:
                self._dir_pen[z] = (1.0, 1.0)
            elif layer.preferred_dir == "horizontal":
                self._dir_pen[z] = (1.0, 1.25)
            elif layer.preferred_dir == "vertical":
                self._dir_pen[z] = (1.25, 1.0)
            else:
                self._dir_pen[z] = (1.05, 1.05)

        # Layer base penalty (discourage using dedicated GND/PWR planes for signals on 3-4L)
        self._layer_base = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)
        for z, layer in enumerate(stackup.layers[: self.nz]):
            if self.nz >= 3 and layer.role in ("ground", "power"):
                self._layer_base[z] = 3.5

        self._build_static_maps()

    def _emit(self, msg: str, frac: float) -> None:
        if self.progress_callback:
            self.progress_callback(msg, max(0.0, min(1.0, frac)))

    def mm_to_grid(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        gx = int(round((x_mm - self.x0) / self.step))
        gy = int(round((y_mm - self.y0) / self.step))
        gx = max(0, min(self.nx - 1, gx))
        gy = max(0, min(self.ny - 1, gy))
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
        # Edge clearance keepout
        edge_cells = max(1, int(math.ceil(self.rules.edge_clearance_mm / self.step)))
        self._edge_mask[:edge_cells, :] = True
        self._edge_mask[-edge_cells:, :] = True
        self._edge_mask[:, :edge_cells] = True
        self._edge_mask[:, -edge_cells:] = True

        # Rasterize pads
        for pad in self.board.pads:
            nid = self._net_id(pad.net_name) if pad.net_name else -1
            # Effective rotated bounding half-sizes
            rad = math.radians(pad.angle_deg)
            ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
            hx = 0.5 * (pad.size_x_mm * ca + pad.size_y_mm * sa)
            hy = 0.5 * (pad.size_x_mm * sa + pad.size_y_mm * ca)
            gx0, gy0 = self.mm_to_grid(pad.x_mm - hx, pad.y_mm - hy)
            gx1, gy1 = self.mm_to_grid(pad.x_mm + hx, pad.y_mm + hy)
            # Round shapes use ellipse test
            cx_mm, cy_mm = pad.x_mm, pad.y_mm
            rx = max(0.05, hx)
            ry = max(0.05, hy)
            for z, lname in enumerate(self.layer_names):
                if not pad.on_layer(lname) and pad.pad_type != "np_thru_hole":
                    continue
                for gy in range(gy0, gy1 + 1):
                    ym = self.y0 + gy * self.step
                    for gx in range(gx0, gx1 + 1):
                        xm = self.x0 + gx * self.step
                        if pad.shape in ("circle", "oval"):
                            if ((xm - cx_mm) / rx) ** 2 + ((ym - cy_mm) / ry) ** 2 > 1.05:
                                continue
                        # Keep pad net ID (unconnected/NPTH = -1)
                        self._pad_net_grid[z, gy, gx] = nid

    def _rasterize_segment(
        self,
        net_grid: np.ndarray,
        z: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        width_mm: float,
        nid: int,
    ) -> None:
        half_w = 0.5 * width_mm
        length = math.hypot(x2 - x1, y2 - y1)
        steps = max(1, int(math.ceil(length / (self.step * 0.5))))
        r_cells = max(0, int(math.ceil(half_w / self.step)))
        for i in range(steps + 1):
            t = i / steps
            px = x1 + (x2 - x1) * t
            py = y1 + (y2 - y1) * t
            gx, gy = self.mm_to_grid(px, py)
            y_lo = max(0, gy - r_cells)
            y_hi = min(self.ny - 1, gy + r_cells)
            x_lo = max(0, gx - r_cells)
            x_hi = min(self.nx - 1, gx + r_cells)
            for yy in range(y_lo, y_hi + 1):
                ym = self.y0 + yy * self.step
                for xx in range(x_lo, x_hi + 1):
                    xm = self.x0 + xx * self.step
                    if (xm - px) ** 2 + (ym - py) ** 2 <= (half_w + self.step * 0.25) ** 2:
                        if net_grid[z, yy, xx] == 0:
                            net_grid[z, yy, xx] = nid

    def _rasterize_via(self, net_grid: np.ndarray, x: float, y: float, diam_mm: float, nid: int) -> None:
        half_d = 0.5 * diam_mm
        gx, gy = self.mm_to_grid(x, y)
        r_cells = max(1, int(math.ceil(half_d / self.step)))
        y_lo = max(0, gy - r_cells)
        y_hi = min(self.ny - 1, gy + r_cells)
        x_lo = max(0, gx - r_cells)
        x_hi = min(self.nx - 1, gx + r_cells)
        for z in range(self.nz):
            for yy in range(y_lo, y_hi + 1):
                ym = self.y0 + yy * self.step
                for xx in range(x_lo, x_hi + 1):
                    xm = self.x0 + xx * self.step
                    if (xm - x) ** 2 + (ym - y) ** 2 <= (half_d + self.step * 0.2) ** 2:
                        if net_grid[z, yy, xx] == 0:
                            net_grid[z, yy, xx] = nid

    def _build_obstacle_and_proximity(
        self,
        copper_grid: np.ndarray,
        nid: int,
        trace_width_mm: float,
        clearance_mm: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (blocked_mask_bool, proximity_penalty_float32) using exact Euclidean distance."""
        half_w = 0.5 * trace_width_mm
        # Include half-grid discretization safety margin so smoothed/diagonal
        # segments always satisfy KiCad's exact Euclidean clearance DRC.
        min_sep_mm = half_w + clearance_mm + max(0.06, self.step * 0.55)
        si_sep_mm = min_sep_mm + max(trace_width_mm, 0.20) * (self.rules.crosstalk_spacing_multiplier - 1.0)

        blocked = np.zeros((self.nz, self.ny, self.nx), dtype=bool)
        proximity = np.zeros((self.nz, self.ny, self.nx), dtype=np.float32)

        for z in range(self.nz):
            # Foreign copper = anything nonzero and not our net
            foreign = (copper_grid[z] != 0) & (copper_grid[z] != nid)
            if np.any(foreign):
                dist_mm = distance_transform_edt(~foreign) * self.step
                blocked[z] = (dist_mm < min_sep_mm) | self._edge_mask
                # Soft SI crosstalk penalty inside 3W zone
                soft = np.clip((si_sep_mm - dist_mm) / max(0.05, si_sep_mm - min_sep_mm), 0.0, 1.0)
                proximity[z] = (soft * soft * 0.65).astype(np.float32)
            else:
                blocked[z] = self._edge_mask.copy()
        return blocked, proximity

    def _build_mst_connections(self, net_name: str, pads: List[Pad]) -> List[Tuple[Pad, Pad]]:
        """Build Minimum Spanning Tree connecting all pads of a net (shortest total length)."""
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
                    if d < best_d:
                        best_d = d
                        best_i = i
                        best_a = src
            chosen = remaining.pop(best_i)
            edges.append((best_a, chosen))
            in_tree.append(chosen)
        return edges

    def _pad_cells(self, pad: Pad) -> List[Tuple[int, int, int]]:
        gx, gy = self.mm_to_grid(pad.x_mm, pad.y_mm)
        cells: List[Tuple[int, int, int]] = []
        for z, lname in enumerate(self.layer_names):
            if pad.on_layer(lname):
                cells.append((z, gy, gx))
        if not cells:
            cells.append((0, gy, gx))
        return cells

    def _route_single_connection(
        self,
        net_name: str,
        pad_a: Pad,
        pad_b: Pad,
        copper_grid: np.ndarray,
        rule: NetRule,
        existing_net_tracks: List[Track],
        hist_weight: float = 1.0,
        si_weight: float = 1.0,
        relax_clearance_mm: float = 0.0,
    ) -> Optional[RoutedConnection]:
        nid = self._net_id(net_name)
        width_mm = max(self.rules.min_trace_width_mm, rule.trace_width_mm)
        clearance_mm = max(0.12, rule.clearance_mm - relax_clearance_mm)

        blocked, proximity = self._build_obstacle_and_proximity(
            copper_grid, nid, width_mm, clearance_mm
        )

        # Ensure source and target pad centers (and small immediate escape halo) are unblocked
        src_cells = self._pad_cells(pad_a)
        dst_cells = self._pad_cells(pad_b)
        for z, gy, gx in src_cells + dst_cells:
            blocked[z, gy, gx] = False
            # Also open tiny 1-cell escape around exact pad center if it doesn't touch foreign pad center
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = gy + dy, gx + dx
                    if 0 <= ny < self.ny and 0 <= nx < self.nx:
                        if not self._edge_mask[ny, nx]:
                            cv = copper_grid[z, ny, nx]
                            if cv == 0 or cv == nid:
                                blocked[z, ny, nx] = False

        # Compute cost grid on GPU (or CPU fallback)
        congestion = np.zeros_like(proximity)
        cost_grid = self.backend.build_cost_field(
            proximity_pen=proximity,
            congestion=congestion,
            history=self._history,
            layer_base=self._layer_base,
            si_weight=si_weight,
            cong_weight=0.0,
            hist_weight=hist_weight,
        )

        # Multi-source: start from pad_a (or closest pad_a cell)
        inf = np.float32(1e30)
        dist_init = np.full((self.nz, self.ny, self.nx), inf, dtype=np.float32)
        for z, gy, gx in src_cells:
            dist_init[z, gy, gx] = 0.0

        # Scale via cost relative to grid step
        via_cost_cells = self.rules.via_cost / max(0.08, self.step) * 0.125
        dist_field, _ = self.backend.compute_distance_field(
            dist_init=dist_init,
            cost_grid=cost_grid,
            blocked=blocked,
            allow_vias=self.allow_vias,
            via_cost=via_cost_cells,
            dir_penalties=self._dir_pen,
            grid_step_mm=self.step,
        )

        # Pick lowest-distance destination cell
        best_dst = None
        best_val = float("inf")
        for z, gy, gx in dst_cells:
            v = float(dist_field[z, gy, gx])
            if v < best_val:
                best_val = v
                best_dst = (z, gy, gx)

        if best_dst is None or best_val >= 1e20:
            return None

        # Backtrack shortest path through distance field
        path_cells = self._backtrack(dist_field, blocked, best_dst, via_cost_cells)
        if not path_cells or len(path_cells) < 2:
            return None

        # Convert path cells to tracks + vias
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

    def _backtrack(
        self,
        dist_field: np.ndarray,
        blocked: np.ndarray,
        dst: Tuple[int, int, int],
        via_cost_cells: float,
    ) -> List[Tuple[int, int, int]]:
        cur = dst
        path = [cur]
        visited = {cur}
        max_steps = self.nx * self.ny * self.nz
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142135), (1, -1, 1.4142135), (-1, 1, 1.4142135), (1, 1, 1.4142135),
        ]

        for _ in range(max_steps):
            z, y, x = cur
            cur_d = float(dist_field[z, y, x])
            if cur_d <= 1e-4:
                break

            best_n = None
            best_score = cur_d + 1e-6

            for dx, dy, _ in neighbors:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and not blocked[z, ny, nx]:
                    if (z, ny, nx) in visited:
                        continue
                    if dx != 0 and dy != 0:
                        if blocked[z, y, nx] and blocked[z, ny, x]:
                            continue
                    nd = float(dist_field[z, ny, nx])
                    if nd < best_score:
                        best_score = nd
                        best_n = (z, ny, nx)

            if self.allow_vias:
                for dz in (-1, 1):
                    nz = z + dz
                    if 0 <= nz < self.nz and not blocked[nz, y, x]:
                        if (nz, y, x) in visited:
                            continue
                        nd = float(dist_field[nz, y, x])
                        # Pick via transition if it strictly lowers distance
                        if nd + via_cost_cells * 0.5 < cur_d and nd < best_score:
                            best_score = nd
                            best_n = (nz, y, x)

            if best_n is None:
                break
            cur = best_n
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
        return True

    def _simplify_layer_run(
        self,
        z: int,
        pts_mm: List[Tuple[float, float]],
        blocked: np.ndarray,
    ) -> List[Tuple[float, float]]:
        if len(pts_mm) <= 2:
            return pts_mm

        # Step 1: Collinear merging
        merged = [pts_mm[0]]
        for i in range(1, len(pts_mm) - 1):
            ax, ay = merged[-1][0] - pts_mm[i][0], merged[-1][1] - pts_mm[i][1]
            bx, by = pts_mm[i + 1][0] - pts_mm[i][0], pts_mm[i + 1][1] - pts_mm[i][1]
            la, lb = math.hypot(ax, ay), math.hypot(bx, by)
            if la > 1e-6 and lb > 1e-6:
                cross = abs(ax * by - ay * bx) / (la * lb)
                if cross < 0.01:
                    continue
            merged.append(pts_mm[i])
        merged.append(pts_mm[-1])

        if not self.rules.enable_smoothing or len(merged) <= 2:
            return merged

        # Step 2: Greedy line-of-sight shortcutting (minimizes length + bends cleanly)
        out = [merged[0]]
        idx = 0
        while idx < len(merged) - 1:
            far = len(merged) - 1
            while far > idx + 1:
                if self._line_is_clear(blocked, z, merged[idx], merged[far]):
                    break
                far -= 1
            out.append(merged[far])
            idx = far
        return out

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

        # Split path into same-layer runs separated by vias
        runs: List[Tuple[int, List[Tuple[float, float]]]] = []
        cur_z = path_cells[0][0]
        cur_pts = [self.grid_to_mm(path_cells[0][2], path_cells[0][1])]

        for z, gy, gx in path_cells[1:]:
            pt = self.grid_to_mm(gx, gy)
            if z != cur_z:
                runs.append((cur_z, cur_pts))
                # Record via at transition coordinate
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

        # Snap start/end exactly to pad centers for 0 unrouted ratsnest
        if runs:
            runs[0][1][0] = (pad_a.x_mm, pad_a.y_mm)
            runs[-1][1][-1] = (pad_b.x_mm, pad_b.y_mm)

        for z, pts in runs:
            simp = self._simplify_layer_run(z, pts, blocked)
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
        grid = self._pad_net_grid.copy()
        for conn in connections:
            self._commit_connection(grid, conn)
        return grid

    def _bump_history_near(self, pad_a: Pad, pad_b: Pad, copper_grid: np.ndarray, nid: int) -> None:
        """Increase negotiated congestion penalty on foreign tracks obstructing pad_a -> pad_b."""
        x_lo = max(0, min(self.mm_to_grid(pad_a.x_mm, pad_a.y_mm)[0], self.mm_to_grid(pad_b.x_mm, pad_b.y_mm)[0]) - 6)
        x_hi = min(self.nx - 1, max(self.mm_to_grid(pad_a.x_mm, pad_a.y_mm)[0], self.mm_to_grid(pad_b.x_mm, pad_b.y_mm)[0]) + 6)
        y_lo = max(0, min(self.mm_to_grid(pad_a.x_mm, pad_a.y_mm)[1], self.mm_to_grid(pad_b.x_mm, pad_b.y_mm)[1]) - 6)
        y_hi = min(self.ny - 1, max(self.mm_to_grid(pad_a.x_mm, pad_a.y_mm)[1], self.mm_to_grid(pad_b.x_mm, pad_b.y_mm)[1]) + 6)
        for z in range(self.nz):
            region = copper_grid[z, y_lo : y_hi + 1, x_lo : x_hi + 1]
            foreign = (region != 0) & (region != nid)
            self._history[z, y_lo : y_hi + 1, x_lo : x_hi + 1] += foreign.astype(np.float32) * 1.25

    def _try_add_length_meander(
        self,
        conn: RoutedConnection,
        extra_mm: float,
        copper_grid: np.ndarray,
        rule: NetRule,
    ) -> bool:
        """Insert a safe perpendicular trombone meander bump along the longest straight segment."""
        if extra_mm < 0.15 or not conn.tracks:
            return False

        # Find longest segment
        best_i = max(range(len(conn.tracks)), key=lambda i: conn.tracks[i].length_mm)
        seg = conn.tracks[best_i]
        seg_len = seg.length_mm
        if seg_len < 2.0:
            return False

        z = self.stackup.layer_index(seg.layer)
        if z < 0 or z >= self.nz:
            return False

        nid = self._net_id(conn.net_name)
        blocked, _ = self._build_obstacle_and_proximity(
            copper_grid, nid, seg.width_mm, rule.clearance_mm
        )

        # Unit tangent and normal
        ux = (seg.x2_mm - seg.x1_mm) / seg_len
        uy = (seg.y2_mm - seg.y1_mm) / seg_len
        nx, ny = -uy, ux

        amp = min(2.5, max(0.25, extra_mm * 0.5))
        bump_w = min(seg_len * 0.45, max(0.6, rule.trace_width_mm * 3.0))
        mid = seg_len * 0.5

        for sign in (1.0, -1.0):
            # Try scaled amplitudes from full down to smaller safe bump
            for scale in (1.0, 0.75, 0.5, 0.35):
                a = amp * scale
                p0 = (seg.x1_mm, seg.y1_mm)
                p1 = (seg.x1_mm + ux * (mid - bump_w * 0.5), seg.y1_mm + uy * (mid - bump_w * 0.5))
                p2 = (p1[0] + nx * sign * a, p1[1] + ny * sign * a)
                p3 = (p2[0] + ux * bump_w, p2[1] + uy * bump_w)
                p4 = (p3[0] - nx * sign * a, p3[1] - ny * sign * a)
                p5 = (seg.x2_mm, seg.y2_mm)

                pts = [p1, p2, p3, p4]
                if all(self._line_is_clear(blocked, z, pts[k], pts[k + 1]) for k in range(3)):
                    new_segs = []
                    full_pts = [p0, p1, p2, p3, p4, p5]
                    for k in range(5):
                        if math.hypot(full_pts[k + 1][0] - full_pts[k][0], full_pts[k + 1][1] - full_pts[k][1]) > 1e-3:
                            new_segs.append(Track(
                                net_name=seg.net_name,
                                layer=seg.layer,
                                x1_mm=round(full_pts[k][0], 4),
                                y1_mm=round(full_pts[k][1], 4),
                                x2_mm=round(full_pts[k + 1][0], 4),
                                y2_mm=round(full_pts[k + 1][1], 4),
                                width_mm=seg.width_mm,
                            ))
                    conn.tracks = conn.tracks[:best_i] + new_segs + conn.tracks[best_i + 1 :]
                    self._commit_connection(copper_grid, conn)
                    return True
        return False

    def route(self) -> Tuple[List[Track], List[Via], RoutingStats]:
        """Run full GPU-accelerated multi-layer routing, rip-up/reroute, optimization, and tuning."""
        t0 = time.perf_counter()
        self.backend._last_kernel_ms = 0.0

        # Build MST connection list ordered by rule priority and shortest distance
        all_tasks: List[Tuple[int, float, str, Pad, Pad]] = []
        routable_nets = self.board.routable_nets()
        for net_name in routable_nets:
            pads = self.board.pads_for_net(net_name)
            rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
            for pa, pb in self._build_mst_connections(net_name, pads):
                d = math.hypot(pb.x_mm - pa.x_mm, pb.y_mm - pa.y_mm)
                all_tasks.append((rule.priority, d, net_name, pa, pb))

        # Initial ordering: critical nets first, shorter links first
        all_tasks.sort(key=lambda t: (t[0], t[1]))

        stats = RoutingStats(
            backend_name=self.backend.info.backend_name,
            gpu_device=self.backend.info.device_name,
            total_nets=len(routable_nets),
            total_connections=len(all_tasks),
        )

        best_connections: List[RoutedConnection] = []
        best_failed: List[Tuple[str, Pad, Pad]] = list((t[2], t[3], t[4]) for t in all_tasks)
        best_score = (-1, -1e9, -1e9)  # (routed_count, -vias, -length)

        task_order = [(t[2], t[3], t[4]) for t in all_tasks]
        max_iters = max(1, self.rules.max_ripup_iterations)

        for iteration in range(max_iters):
            stats.iterations_used = iteration + 1
            self._emit(
                f"Routing pass {iteration + 1}/{max_iters} on {self.backend.info.device_name}...",
                iteration / max(1, max_iters),
            )
            copper_grid = self._pad_net_grid.copy()
            routed: List[RoutedConnection] = []
            failed: List[Tuple[str, Pad, Pad]] = []
            hist_w = 0.0 if iteration == 0 else min(3.0, 0.4 * iteration)
            si_w = 1.0 if iteration < 3 else 0.35

            for net_name, pa, pb in task_order:
                rule = self.board.net_rules.get(net_name, NetRule(net_name=net_name))
                conn = self._route_single_connection(
                    net_name=net_name,
                    pad_a=pa,
                    pad_b=pb,
                    copper_grid=copper_grid,
                    rule=rule,
                    existing_net_tracks=[],
                    hist_weight=hist_w,
                    si_weight=si_w,
                )
                if conn is None and iteration >= max_iters // 2:
                    # Slight clearance relaxation only as a last resort on very tight channels
                    conn = self._route_single_connection(
                        net_name=net_name,
                        pad_a=pa,
                        pad_b=pb,
                        copper_grid=copper_grid,
                        rule=rule,
                        existing_net_tracks=[],
                        hist_weight=hist_w,
                        si_weight=0.0,
                        relax_clearance_mm=min(0.04, max(0.0, rule.clearance_mm - 0.14)),
                    )
                if conn is not None:
                    routed.append(conn)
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

            # Rip-up & reorder: place failed connections at the front of the next iteration
            failed_set = {(n, a.ref + a.pad_number, b.ref + b.pad_number) for n, a, b in failed}
            front = [t for t in task_order if (t[0], t[1].ref + t[1].pad_number, t[2].ref + t[2].pad_number) in failed_set]
            rest = [t for t in task_order if (t[0], t[1].ref + t[1].pad_number, t[2].ref + t[2].pad_number) not in failed_set]
            task_order = front + rest

        # Optional length matching for differential pairs & matched groups
        copper_grid = self._rebuild_copper_grid(best_connections)
        if self.rules.enable_length_matching and best_connections:
            self._emit("Applying impedance length-matching meanders...", 0.88)
            net_conns: Dict[str, List[RoutedConnection]] = {}
            for c in best_connections:
                net_conns.setdefault(c.net_name, []).append(c)

            net_len = {
                n: sum(t.length_mm for c in cs for t in c.tracks)
                for n, cs in net_conns.items()
            }

            # Diff pairs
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
                        extra = abs(la - lb)
                        shorter_rule = self.board.net_rules[shorter]
                        for c in sorted(net_conns[shorter], key=lambda x: sum(t.length_mm for t in x.tracks), reverse=True):
                            if self._try_add_length_meander(c, extra, copper_grid, shorter_rule):
                                stats.meanders_added += 1
                                net_len[shorter] = sum(t.length_mm for cc in net_conns[shorter] for t in cc.tracks)
                                break

            # Matched bus groups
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
                        mrule = self.board.net_rules[m]
                        for c in sorted(net_conns[m], key=lambda x: sum(t.length_mm for t in x.tracks), reverse=True):
                            if self._try_add_length_meander(c, extra, copper_grid, mrule):
                                stats.meanders_added += 1
                                net_len[m] = sum(t.length_mm for cc in net_conns[m] for t in cc.tracks)
                                break

        # Flatten results
        final_tracks: List[Track] = []
        final_vias: List[Via] = []
        routed_net_set: Set[str] = set()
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
            f"Done: {stats.routed_connections}/{stats.total_connections} routed, {stats.total_length_mm:.1f} mm, {stats.total_vias} vias",
            1.0,
        )
        return final_tracks, final_vias, stats
