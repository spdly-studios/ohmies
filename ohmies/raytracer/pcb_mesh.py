"""High-accuracy procedural 3D PCB mesh builder from Ohmies' `BoardModel`.

Used when `kicad-cli` is unavailable or a board has no exported `.glb` yet.
Produces Y-up coordinates (X = board X, Y = elevation up, Z = board Y)
centered at the origin with realistic PBR materials.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from ..models import BoardModel, Footprint, Pad, Track, Via
from .glb_loader import Material, SceneData, finalize_scene

# Material indices
_MAT_FR4 = 0
_MAT_MASK = 1
_MAT_COPPER = 2
_MAT_GOLD = 3
_MAT_NICKEL = 4
_MAT_IC_EPOXY = 5
_MAT_CERAMIC = 6
_MAT_CAP_TAN = 7
_MAT_CONN_DARK = 8
_MAT_LED_LENS = 9
_MAT_BORE = 10


def _default_materials() -> List[Material]:
    return [
        Material(name="fr4_core", base_color=(0.36, 0.34, 0.16), metallic=0.0, roughness=0.72, kind=5),
        Material(name="solder_mask", base_color=(0.04, 0.28, 0.12), metallic=0.0, roughness=0.28, kind=1),
        Material(name="copper_trace", base_color=(0.86, 0.48, 0.26), metallic=0.95, roughness=0.24, kind=2),
        Material(name="enig_gold", base_color=(0.95, 0.76, 0.30), metallic=0.97, roughness=0.18, kind=3),
        Material(name="nickel_can", base_color=(0.82, 0.83, 0.85), metallic=0.96, roughness=0.20, kind=0),
        Material(name="ic_epoxy", base_color=(0.055, 0.055, 0.06), metallic=0.0, roughness=0.46, kind=0),
        Material(name="smd_ceramic", base_color=(0.45, 0.32, 0.20), metallic=0.0, roughness=0.38, kind=0),
        Material(name="smd_resistor", base_color=(0.08, 0.09, 0.11), metallic=0.0, roughness=0.42, kind=0),
        Material(name="connector_body", base_color=(0.11, 0.12, 0.14), metallic=0.0, roughness=0.52, kind=0),
        Material(name="led_lens", base_color=(0.95, 0.55, 0.18), alpha=0.55, metallic=0.0, roughness=0.08, emissive=(0.4, 0.18, 0.04), kind=6),
        Material(name="drill_bore", base_color=(0.015, 0.015, 0.018), metallic=0.0, roughness=0.9, kind=0),
    ]


class _MeshBuilder:
    def __init__(self) -> None:
        self.tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
        self.nrms: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
        self.mats: List[int] = []

    def add_tri(self, p0, p1, p2, mat: int, n0=None, n1=None, n2=None) -> None:
        if n0 is None:
            ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            nx = ay * bz - az * by
            ny = az * bx - ax * bz
            nz = ax * by - ay * bx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln < 1e-12:
                return
            inv = 1.0 / ln
            n = (nx * inv, ny * inv, nz * inv)
            n0 = n1 = n2 = n
        self.tris.append((p0, p1, p2))
        self.nrms.append((n0, n1, n2))
        self.mats.append(mat)

    def add_quad(self, p0, p1, p2, p3, mat: int) -> None:
        self.add_tri(p0, p1, p2, mat)
        self.add_tri(p0, p2, p3, mat)

    def add_box(self, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, mat: int, angle_deg: float = 0.0) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        rad = math.radians(-angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        def rot(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
            return (cx + lx * ca - lz * sa, cy + ly, cz + lx * sa + lz * ca)

        v000 = rot(-hx, -hy, -hz)
        v100 = rot(hx, -hy, -hz)
        v110 = rot(hx, hy, -hz)
        v010 = rot(-hx, hy, -hz)
        v001 = rot(-hx, -hy, hz)
        v101 = rot(hx, -hy, hz)
        v111 = rot(hx, hy, hz)
        v011 = rot(-hx, hy, hz)

        # Outward CCW faces
        self.add_quad(v011, v111, v110, v010, mat)  # +Y top
        self.add_quad(v000, v100, v101, v001, mat)  # -Y bottom
        self.add_quad(v001, v101, v111, v011, mat)  # +Z front
        self.add_quad(v100, v000, v010, v110, mat)  # -Z back
        self.add_quad(v101, v100, v110, v111, mat)  # +X right
        self.add_quad(v000, v001, v011, v010, mat)  # -X left

    def add_cylinder(self, cx: float, y0: float, y1: float, cz: float, radius: float, mat: int, segs: int = 12, cap_top: bool = True, cap_bot: bool = True) -> None:
        if radius <= 1e-5:
            return
        step = 2.0 * math.pi / segs
        for i in range(segs):
            a0 = i * step
            a1 = (i + 1) * step
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            x0, z0 = cx + radius * c0, cz + radius * s0
            x1, z1 = cx + radius * c1, cz + radius * s1
            n0 = (c0, 0.0, s0)
            n1 = (c1, 0.0, s1)
            self.add_tri((x0, y0, z0), (x0, y1, z0), (x1, y1, z1), mat, n0, n0, n1)
            self.add_tri((x0, y0, z0), (x1, y1, z1), (x1, y0, z1), mat, n0, n1, n1)
            if cap_top:
                self.add_tri((cx, y1, cz), (x1, y1, z1), (x0, y1, z0), mat, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0))
            if cap_bot:
                self.add_tri((cx, y0, cz), (x0, y0, z0), (x1, y0, z1), mat, (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0))

    def add_track_segment(self, tr: Track, y_base: float, cu_h: float) -> None:
        dx = tr.x2_mm - tr.x1_mm
        dz = tr.y2_mm - tr.y1_mm
        ln = math.hypot(dx, dz)
        hw = max(0.05, tr.width_mm * 0.5)
        y0, y1 = y_base, y_base + cu_h
        if ln > 1e-4:
            ang = -math.degrees(math.atan2(dz, dx))
            self.add_box(0.5 * (tr.x1_mm + tr.x2_mm), 0.5 * (y0 + y1), 0.5 * (tr.y1_mm + tr.y2_mm), ln, cu_h, tr.width_mm, _MAT_COPPER, ang)
        self.add_cylinder(tr.x1_mm, y0, y1, tr.y1_mm, hw, _MAT_COPPER, segs=8, cap_top=True, cap_bot=False)
        self.add_cylinder(tr.x2_mm, y0, y1, tr.y2_mm, hw, _MAT_COPPER, segs=8, cap_top=True, cap_bot=False)


def _polygon_area_2d(pts: List[Tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _point_in_tri(p, a, b, c) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def _ear_clip(poly: List[Tuple[float, float]]) -> List[Tuple[int, int, int]]:
    """Ear-clipping triangulation supporting concave Edge.Cuts polygons."""
    n = len(poly)
    if n < 3:
        return []
    verts = list(range(n))
    if _polygon_area_2d(poly) < 0:
        verts.reverse()

    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(verts) > 3 and guard < n * n:
        guard += 1
        clipped = False
        m = len(verts)
        for i in range(m):
            i0 = verts[(i - 1) % m]
            i1 = verts[i]
            i2 = verts[(i + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            if any(_point_in_tri(poly[verts[k]], a, b, c) for k in range(m) if k not in ((i - 1) % m, i, (i + 1) % m)):
                continue
            tris.append((i0, i1, i2))
            verts.pop(i)
            clipped = True
            break
        if not clipped:
            break
    if len(verts) == 3:
        tris.append((verts[0], verts[1], verts[2]))
    return tris


def _dedupe_poly(poly: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for pt in poly:
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > 1e-4:
            out.append(pt)
    if len(out) > 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 1e-4:
        out.pop()
    return out


def _add_component_body(mb: _MeshBuilder, fp: Footprint, pads: List[Pad], board_top: float, board_bot: float) -> None:
    prefix = "".join(ch for ch in fp.ref.upper() if ch.isalpha())
    # Never draw plastic boxes over mounting holes, test points, or fiducials!
    if prefix in ("H", "MH", "TP", "FID", "MP", "NT", "LOGO", "G", "REF"):
        return

    if fp.has_real_courtyard or fp.crtyd_min_x_mm is not None:
        x0, y0, x1, y1 = fp.world_bbox()
        w = max(0.8, (x1 - x0) * 0.80)
        d = max(0.8, (y1 - y0) * 0.80)
        cx, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    elif fp.pad_indices:
        fp_pads = [pads[i] for i in fp.pad_indices if 0 <= i < len(pads)]
        if fp_pads:
            px0 = min(p.x_mm - p.size_x_mm * 0.5 for p in fp_pads)
            px1 = max(p.x_mm + p.size_x_mm * 0.5 for p in fp_pads)
            py0 = min(p.y_mm - p.size_y_mm * 0.5 for p in fp_pads)
            py1 = max(p.y_mm + p.size_y_mm * 0.5 for p in fp_pads)
            w = max(0.9, (px1 - px0) * 0.78)
            d = max(0.9, (py1 - py0) * 0.78)
            cx, cz = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        else:
            return
    else:
        w = max(0.8, fp.width_mm * 0.80)
        d = max(0.8, fp.height_mm * 0.80)
        cx, cz = fp.x_mm, fp.y_mm

    on_bottom = fp.layer == "B.Cu"
    sign = -1.0 if on_bottom else 1.0
    base_y = board_bot if on_bottom else board_top

    if prefix.startswith("U") or prefix.startswith("IC"):
        h = max(0.9, min(2.2, min(w, d) * 0.22))
        mat = _MAT_IC_EPOXY
    elif prefix.startswith("C"):
        h = max(0.55, min(1.8, min(w, d) * 0.55))
        mat = _MAT_CERAMIC
    elif prefix.startswith("R"):
        h = max(0.45, min(0.85, min(w, d) * 0.35))
        mat = _MAT_CAP_TAN
    elif prefix.startswith("L"):
        h = max(1.0, min(3.2, min(w, d) * 0.55))
        mat = _MAT_IC_EPOXY
    elif prefix.startswith(("J", "P", "CN", "USB")):
        h = max(2.2, min(6.5, min(w, d) * 0.65))
        mat = _MAT_CONN_DARK
    elif prefix.startswith(("LED", "D")):
        h = max(0.65, min(1.4, min(w, d) * 0.45))
        mat = _MAT_LED_LENS if prefix.startswith("LED") else _MAT_IC_EPOXY
    elif prefix.startswith(("Y", "X")):
        h = max(0.75, min(1.8, min(w, d) * 0.45))
        mat = _MAT_NICKEL
    elif prefix.startswith(("SW", "BTN")):
        h = max(1.6, min(3.5, min(w, d) * 0.55))
        mat = _MAT_CONN_DARK
    else:
        h = max(0.6, min(1.6, min(w, d) * 0.40))
        mat = _MAT_IC_EPOXY

    cy = base_y + sign * (0.04 + h * 0.5)
    mb.add_box(cx, cy, cz, w, h, d, mat, angle_deg=0.0)

    # Metallic end caps for tiny two-terminal passives (R, C, L)
    if prefix.startswith(("R", "C")) and max(w, d) <= 6.5:
        cap_h = h * 0.98
        if w >= d:
            cap_t = max(0.2, w * 0.18)
            mb.add_box(cx - w * 0.5 + cap_t * 0.5, cy, cz, cap_t, cap_h, d * 1.02, _MAT_NICKEL)
            mb.add_box(cx + w * 0.5 - cap_t * 0.5, cy, cz, cap_t, cap_h, d * 1.02, _MAT_NICKEL)
        else:
            cap_t = max(0.2, d * 0.18)
            mb.add_box(cx, cy, cz - d * 0.5 + cap_t * 0.5, w * 1.02, cap_h, cap_t, _MAT_NICKEL)
            mb.add_box(cx, cy, cz + d * 0.5 - cap_t * 0.5, w * 1.02, cap_h, cap_t, _MAT_NICKEL)


def _add_pad(mb: _MeshBuilder, p: Pad, board_top: float, board_bot: float) -> None:
    cu_h = 0.045
    if p.pad_type == "np_thru_hole":
        r = max(0.15, p.drill_mm * 0.5)
        mb.add_cylinder(p.x_mm, board_bot - 0.02, board_top + 0.02, p.y_mm, r, _MAT_BORE, segs=14)
        return

    on_top = p.is_through_hole or ("F.Cu" in p.layers) or ("*.Cu" in p.layers)
    on_bot = p.is_through_hole or ("B.Cu" in p.layers) or ("*.Cu" in p.layers)
    for is_top in (True, False):
        if is_top and not on_top:
            continue
        if (not is_top) and not on_bot:
            continue
        cy = (board_top + cu_h * 0.5 + 0.015) if is_top else (board_bot - cu_h * 0.5 - 0.015)
        if p.shape == "circle":
            rad = max(0.12, 0.5 * max(p.size_x_mm, p.size_y_mm))
            y0 = cy - cu_h * 0.5
            mb.add_cylinder(p.x_mm, y0, y0 + cu_h, p.y_mm, rad, _MAT_GOLD, segs=14)
        else:
            mb.add_box(p.x_mm, cy, p.y_mm, p.size_x_mm, cu_h, p.size_y_mm, _MAT_GOLD, angle_deg=p.angle_deg)

    if p.is_through_hole and p.drill_mm > 0.05:
        r_drill = p.drill_mm * 0.5
        mb.add_cylinder(p.x_mm, board_bot - 0.055, board_top + 0.055, p.y_mm, r_drill * 0.92, _MAT_BORE, segs=12)


def _add_via(mb: _MeshBuilder, v: Via, board_top: float, board_bot: float) -> None:
    r_outer = max(0.15, v.diameter_mm * 0.5)
    r_inner = max(0.08, v.drill_mm * 0.45)
    mb.add_cylinder(v.x_mm, board_bot - 0.05, board_top + 0.05, v.y_mm, r_outer, _MAT_GOLD, segs=12)
    mb.add_cylinder(v.x_mm, board_bot - 0.055, board_top + 0.055, v.y_mm, r_inner, _MAT_BORE, segs=10)


def build_scene_from_board_model(board: BoardModel, thickness_mm: float = 1.6) -> SceneData:
    """Build a detailed Y-up PBR 3D scene directly from `BoardModel`."""
    mb = _MeshBuilder()
    mats = _default_materials()
    half_t = thickness_mm * 0.5
    board_top = half_t
    board_bot = -half_t

    poly = _dedupe_poly(board.outline_polygon())
    if len(poly) < 3:
        x0, y0, x1, y1 = board.bounds()
        poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    tri_idx = _ear_clip(poly)

    # FR-4 side walls + top/bottom substrate faces
    n = len(poly)
    for i in range(n):
        ax, az = poly[i]
        bx, bz = poly[(i + 1) % n]
        mb.add_quad((ax, board_bot, az), (bx, board_bot, bz), (bx, board_top, bz), (ax, board_top, az), _MAT_FR4)
    for i0, i1, i2 in tri_idx:
        p0, p1, p2 = poly[i0], poly[i1], poly[i2]
        # Top solder mask face (slightly raised above FR-4)
        mb.add_tri((p0[0], board_top, p0[1]), (p2[0], board_top, p2[1]), (p1[0], board_top, p1[1]), _MAT_MASK)
        # Bottom solder mask face
        mb.add_tri((p0[0], board_bot, p0[1]), (p1[0], board_bot, p1[1]), (p2[0], board_bot, p2[1]), _MAT_MASK)

    # Copper tracks on F.Cu / B.Cu (raised subtly so light catches real trace bevels)
    cu_h = 0.042
    for tr in board.tracks:
        if tr.layer == "F.Cu":
            mb.add_track_segment(tr, board_top + 0.008, cu_h)
        elif tr.layer == "B.Cu":
            mb.add_track_segment(tr, board_bot - 0.008 - cu_h, cu_h)

    # Pads and vias
    for p in board.pads:
        _add_pad(mb, p, board_top, board_bot)
    for v in board.vias:
        _add_via(mb, v, board_top, board_bot)

    # Component bodies
    for fp in board.footprints:
        _add_component_body(mb, fp, board.pads, board_top, board_bot)

    pos = np.array(mb.tris, dtype=np.float32) if mb.tris else np.zeros((0, 3, 3), dtype=np.float32)
    nrm = np.array(mb.nrms, dtype=np.float32) if mb.nrms else np.zeros((0, 3, 3), dtype=np.float32)
    col = np.full((pos.shape[0], 3), -1.0, dtype=np.float32)
    mid = np.array(mb.mats, dtype=np.uint32) if mb.mats else np.zeros((0,), dtype=np.uint32)
    return finalize_scene(pos, nrm, col, mid, mats, source_label=f"BoardModel: {board.name}")
