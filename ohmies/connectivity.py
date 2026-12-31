# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Connectivity of the copper that is already on the board.

A routing run used to start from bare pads and end by replacing ``board.tracks``
and ``board.vias`` with its own output, so a second run threw away everything
already routed, hand edits included. This module answers the question that lets a
run keep that copper instead: which pads does the copper already join?

Pads, tracks and vias are nodes in a union-find. Two nodes are joined when the
copper they own touches:

* track to track - same layer and a shared endpoint, within half the two widths;
* track to via - the track ends inside the via pad, on a layer the via spans;
* track to pad - the track ends inside the pad, on a layer the pad is on;
* via to pad - the via lands inside the pad, on a layer the pad is on.

Only geometric contact counts. Copper that merely passes near another net is a
clearance question for the DRC, not a connection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

from .models import BoardModel, Pad, Track, Via

# Endpoints are rounded to 1 µm by the writers, so anything closer than this is
# the same point as far as copper is concerned.
TOL_MM = 0.01


class _UnionFind:
    """Small union-find over integer node ids."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))
        self._rank = [0] * size

    def find(self, a: int) -> int:
        root = a
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[a] != root:
            self._parent[a], a = root, self._parent[a]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


@dataclass
class CopperConnectivity:
    """Which pads the copper already on the board joins, per net."""

    #: net name -> one list of pads per separately connected island
    net_groups: Dict[str, List[List[Pad]]] = field(default_factory=dict)
    #: nets that carry copper on the board at all
    nets_with_copper: Set[str] = field(default_factory=set)

    def groups_for(self, net_name: str) -> List[List[Pad]]:
        return self.net_groups.get(net_name, [])

    def island_count(self, net_name: str) -> int:
        return len(self.net_groups.get(net_name, []))

    def fully_connected(self, net_name: str) -> bool:
        """True when every pad of the net sits in one island of existing copper.

        A lone pad with no copper under it is one island by definition, so this also asks
        that the net carries copper at all and that the island holds at least two pads.
        """
        groups = self.net_groups.get(net_name)
        if not groups or len(groups) != 1:
            return False
        return net_name in self.nets_with_copper and len(groups[0]) >= 2

    def fully_connected_nets(self) -> Set[str]:
        return {n for n in self.net_groups if self.fully_connected(n)}


def _pad_contains(pad: Pad, x_mm: float, y_mm: float, grow_mm: float = 0.0) -> bool:
    """True when (x, y) lies inside the pad outline grown by ``grow_mm``."""
    rad = math.radians(pad.angle_deg)
    dx, dy = x_mm - pad.x_mm, y_mm - pad.y_mm
    ca, sa = math.cos(rad), math.sin(rad)
    # Rotate the point into the pad's own frame
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    if pad.shape in ("circle", "oval"):
        rx = 0.5 * pad.size_x_mm + grow_mm
        ry = 0.5 * pad.size_y_mm + grow_mm
        return (lx / max(rx, 1e-6)) ** 2 + (ly / max(ry, 1e-6)) ** 2 <= 1.0 + 1e-9
    return abs(lx) <= 0.5 * pad.size_x_mm + grow_mm + 1e-9 and abs(ly) <= 0.5 * pad.size_y_mm + grow_mm + 1e-9


def _via_spans_layer(via: Via, layer_name: str, layer_order: Sequence[str]) -> bool:
    if not layer_order:
        return True
    try:
        a = layer_order.index(via.start_layer)
    except ValueError:
        return True
    try:
        b = layer_order.index(via.end_layer)
    except ValueError:
        return True
    try:
        z = layer_order.index(layer_name)
    except ValueError:
        return False
    return min(a, b) <= z <= max(a, b)


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _endpoints(track: Track) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    return (track.x1_mm, track.y1_mm), (track.x2_mm, track.y2_mm)


def _pads_copper_overlap(a: Pad, b: Pad, tol_mm: float = 0.05) -> bool:
    """True when two pads share a copper layer and their outlines overlap/touch."""
    if not (
        "*.Cu" in a.layers
        or "*.Cu" in b.layers
        or bool(set(a.layers) & set(b.layers))
    ):
        return False
    ra = math.radians(a.angle_deg)
    rb = math.radians(b.angle_deg)
    ax = 0.5 * (a.size_x_mm * abs(math.cos(ra)) + a.size_y_mm * abs(math.sin(ra)))
    ay = 0.5 * (a.size_x_mm * abs(math.sin(ra)) + a.size_y_mm * abs(math.cos(ra)))
    bx = 0.5 * (b.size_x_mm * abs(math.cos(rb)) + b.size_y_mm * abs(math.sin(rb)))
    by = 0.5 * (b.size_x_mm * abs(math.sin(rb)) + b.size_y_mm * abs(math.cos(rb)))
    return (
        abs(a.x_mm - b.x_mm) <= (ax + bx + tol_mm)
        and abs(a.y_mm - b.y_mm) <= (ay + by + tol_mm)
    )


def analyse_copper(board: BoardModel) -> CopperConnectivity:
    """Work out which pads the copper already on ``board`` joins, net by net."""
    result = CopperConnectivity()
    layer_order = list(board.copper_layers)

    pads = [
        p for p in board.pads
        if p.net_name and p.pad_type != "np_thru_hole" and any(l.endswith(".Cu") for l in p.layers)
    ]
    tracks = [t for t in board.tracks if t.net_name]
    vias = [v for v in board.vias if v.net_name]

    result.nets_with_copper = {t.net_name for t in tracks} | {v.net_name for v in vias}

    # One union-find per net: copper of different nets never joins.
    by_net: Dict[str, Tuple[List[Pad], List[Track], List[Via]]] = {}
    for p in pads:
        by_net.setdefault(p.net_name, ([], [], []))[0].append(p)
    for t in tracks:
        by_net.setdefault(t.net_name, ([], [], []))[1].append(t)
    for v in vias:
        by_net.setdefault(v.net_name, ([], [], []))[2].append(v)

    for net_name, (net_pads, net_tracks, net_vias) in by_net.items():
        if not net_pads:
            continue
        n_p = len(net_pads)
        n_t = len(net_tracks)
        n_v = len(net_vias)
        uf = _UnionFind(n_p + n_t + n_v)
        t_base = n_p
        v_base = n_p + n_t

        # Co-located / copper-overlapping pads on the same footprint (e.g. QFN thermal pad + its
        # internal thermal vias, or F.Cu + B.Cu thermal pads) are already electrically joined;
        # non-overlapping same-number tabs (e.g. switch mounting lugs on opposite sides) stay separate.
        for i in range(n_p):
            pi = net_pads[i]
            for j in range(i + 1, n_p):
                pj = net_pads[j]
                if pi.ref == pj.ref and _pads_copper_overlap(pi, pj):
                    uf.union(i, j)

        # Track to track: same layer, endpoint touches other endpoint OR interior (T-junction!)
        for i in range(n_t):
            a = net_tracks[i]
            ea = _endpoints(a)
            for j in range(i + 1, n_t):
                b = net_tracks[j]
                if a.layer != b.layer:
                    continue
                reach = 0.5 * (a.width_mm + b.width_mm) + TOL_MM
                eb = _endpoints(b)
                if any(_point_to_seg_dist(pa[0], pa[1], b.x1_mm, b.y1_mm, b.x2_mm, b.y2_mm) <= reach for pa in ea) or any(
                    _point_to_seg_dist(pb[0], pb[1], a.x1_mm, a.y1_mm, a.x2_mm, a.y2_mm) <= reach for pb in eb
                ):
                    uf.union(t_base + i, t_base + j)

        # Track to via: the via lands on track endpoint OR interior on a layer the via spans
        for k in range(n_v):
            via = net_vias[k]
            v_rad = 0.5 * via.diameter_mm + TOL_MM
            for i in range(n_t):
                tr = net_tracks[i]
                if not _via_spans_layer(via, tr.layer, layer_order):
                    continue
                reach = v_rad + 0.5 * tr.width_mm
                if _point_to_seg_dist(via.x_mm, via.y_mm, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm) <= reach:
                    uf.union(v_base + k, t_base + i)

        # Track to pad, and via to pad
        for pi in range(n_p):
            pad = net_pads[pi]
            for i in range(n_t):
                tr = net_tracks[i]
                if not pad.on_layer(tr.layer):
                    continue
                grow = 0.5 * tr.width_mm + TOL_MM
                if any(_pad_contains(pad, p[0], p[1], grow) for p in _endpoints(tr)):
                    uf.union(pi, t_base + i)
            for k in range(n_v):
                via = net_vias[k]
                if not any(
                    pad.on_layer(layer) and _via_spans_layer(via, layer, layer_order)
                    for layer in layer_order
                ):
                    continue
                if _pad_contains(pad, via.x_mm, via.y_mm, 0.5 * via.diameter_mm + TOL_MM):
                    uf.union(pi, v_base + k)

        groups: Dict[int, List[Pad]] = {}
        for pi, pad in enumerate(net_pads):
            groups.setdefault(uf.find(pi), []).append(pad)
        result.net_groups[net_name] = list(groups.values())

    return result


def mst_edges(pads: Sequence[Pad]) -> List[Tuple[Pad, Pad]]:
    """Return Euclidean minimum spanning tree edges connecting ``pads``."""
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
            cx, cy = cand.x_mm, cand.y_mm
            for src in in_tree:
                d = math.hypot(cx - src.x_mm, cy - src.y_mm)
                if d < best_d:
                    best_d = d
                    best_i = i
                    best_a = src
        edges.append((best_a, remaining[best_i]))
        in_tree.append(remaining.pop(best_i))
    return edges


def unrouted_islands(board: BoardModel) -> Dict[str, List[List[Pad]]]:
    """Nets whose pads are not yet joined by existing copper, with their islands."""
    conn = analyse_copper(board)
    return {
        net: groups
        for net, groups in conn.net_groups.items()
        if len(groups) > 1
    }
