# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Headless KiCad 10 (.kicad_pcb) S-expression reader and writer.

Zero dependency on `pcbnew` or `kipy`, enabling standalone CLI routing,
automated testing, and CI verification with `kicad-cli`.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .models import BoardModel, CopperPourZone, Footprint, KeepoutZone, Pad, Track, Via

# Minimal fast S-expression tokenizer/parser
_TOKEN_RE = re.compile(r'\(|\)|"(?:\\.|[^"\\])*"|[^\s()]+')


def _parse_sexpr(text: str) -> List[Any]:
    tokens = _TOKEN_RE.findall(text)
    stack: List[List[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            node: List[Any] = []
            stack[-1].append(node)
            stack.append(node)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        else:
            if tok.startswith('"') and tok.endswith('"'):
                stack[-1].append(tok[1:-1].replace('\\"', '"').replace("\\\\", "\\"))
            else:
                stack[-1].append(tok)
    return stack[0][0] if stack[0] else []


def _find_all(node: List[Any], key: str) -> List[List[Any]]:
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def _find_one(node: List[Any], key: str) -> Optional[List[Any]]:
    for c in node:
        if isinstance(c, list) and c and c[0] == key:
            return c
    return None


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _sample_arc_points(
    p0: Tuple[float, float],
    pm: Tuple[float, float],
    p1: Tuple[float, float],
    steps: int = 8,
) -> List[Tuple[float, float]]:
    """Sample a KiCad 3-point arc (start, mid, end) into polyline vertices."""
    x1, y1 = p0
    x2, y2 = pm
    x3, y3 = p1
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return [p0, pm, p1]
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    a0 = math.atan2(y1 - uy, x1 - ux)
    am = math.atan2(y2 - uy, x2 - ux)
    a1 = math.atan2(y3 - uy, x3 - ux)

    def _norm(a: float) -> float:
        while a < 0:
            a += 2.0 * math.pi
        while a >= 2.0 * math.pi:
            a -= 2.0 * math.pi
        return a

    # Choose sweep direction passing through midpoint am
    ccw_total = _norm(a1 - a0)
    ccw_mid = _norm(am - a0)
    if ccw_mid <= ccw_total + 1e-4:
        sweep = ccw_total
    else:
        sweep = -_norm(a0 - a1)

    pts = []
    for k in range(steps + 1):
        ang = a0 + sweep * (k / steps)
        pts.append((ux + r * math.cos(ang), uy + r * math.sin(ang)))
    return pts


def _chain_segments_to_polygon(segs: List[Tuple[Tuple[float, float], Tuple[float, float]]], tol: float = 0.05) -> List[Tuple[float, float]]:
    """Chain unordered Edge.Cuts segments into a clean ordered polygon (largest loop wins)."""
    if not segs:
        return []
    unused = list(segs)
    loops: List[List[Tuple[float, float]]] = []
    while unused:
        a, b = unused.pop(0)
        chain = [a, b]
        while True:
            cur = chain[-1]
            found = -1
            rev = False
            for idx, (s, e) in enumerate(unused):
                if math.hypot(s[0] - cur[0], s[1] - cur[1]) <= tol:
                    found = idx
                    rev = False
                    break
                if math.hypot(e[0] - cur[0], e[1] - cur[1]) <= tol:
                    found = idx
                    rev = True
                    break
            if found < 0:
                break
            s, e = unused.pop(found)
            nxt = s if rev else e
            if math.hypot(nxt[0] - chain[0][0], nxt[1] - chain[0][1]) <= tol:
                break
            chain.append(nxt)
        if len(chain) >= 3:
            loops.append(chain)
    if not loops:
        return []

    def _area(poly: List[Tuple[float, float]]) -> float:
        s = 0.0
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            s += x1 * y2 - x2 * y1
        return abs(s) * 0.5

    best = max(loops, key=_area)
    return [(round(x, 4), round(y, 4)) for x, y in best]


def load_kicad_pcb(path: str | Path) -> BoardModel:
    """Parse a KiCad 9/10 .kicad_pcb file into a BoardModel."""
    pcb_path = Path(path)
    text = pcb_path.read_text(encoding="utf-8")
    root = _parse_sexpr(text)
    if not root or root[0] != "kicad_pcb":
        raise ValueError(f"Not a valid kicad_pcb file: {pcb_path}")

    # Copper layers
    layers_node = _find_one(root, "layers")
    copper_layers: List[Tuple[int, str]] = []
    if layers_node:
        for item in layers_node[1:]:
            if isinstance(item, list) and len(item) >= 3:
                ltype = str(item[2])
                if ltype in ("signal", "power", "mixed", "jumper"):
                    copper_layers.append((_to_int(item[0]), str(item[1])))
    copper_layers.sort(key=lambda x: x[0])
    cu_layer_names = [name for _, name in copper_layers] or ["F.Cu", "B.Cu"]

    # Nets (KiCad <=9 defines top-level (net code name); KiCad 10 uses inline (net "name"))
    nets: dict[str, int] = {}
    code_to_net: dict[int, str] = {}
    has_net_table = False
    for net_node in _find_all(root, "net"):
        if len(net_node) >= 3:
            has_net_table = True
            code = _to_int(net_node[1])
            name = str(net_node[2])
            if name.startswith("unconnected-"):
                name = ""
            nets[name] = code
            code_to_net[code] = name
    if "" not in nets:
        nets[""] = 0
        code_to_net[0] = ""
    next_net_code = [max(nets.values(), default=0) + 1]
    if next_net_code[0] < 1:
        next_net_code[0] = 1

    def _decode_net(net_node: Optional[List[Any]]) -> str:
        if not net_node or len(net_node) < 2:
            return ""
        if len(net_node) >= 3:
            raw = str(net_node[2])
            name = "" if raw.startswith("unconnected-") else raw
            if name and name not in nets:
                code = _to_int(net_node[1], next_net_code[0])
                nets[name] = code
                code_to_net[code] = name
                next_net_code[0] = max(next_net_code[0], code + 1)
            return name
        tok = str(net_node[1])
        if has_net_table and tok.isdigit():
            raw = code_to_net.get(int(tok), "")
            return "" if raw.startswith("unconnected-") else raw
        if not tok or tok.startswith("unconnected-"):
            return ""
        if tok not in nets:
            nets[tok] = next_net_code[0]
            code_to_net[next_net_code[0]] = tok
            next_net_code[0] += 1
        return tok

    # Board outline from Edge.Cuts graphic items (preserves true polygon, rects, arcs, circles!)
    edge_pts: List[Tuple[float, float]] = []
    edge_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    direct_outline: List[Tuple[float, float]] = []

    for gn in _find_all(root, "gr_rect"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            sn = _find_one(gn, "start")
            en = _find_one(gn, "end")
            if sn and en and len(sn) >= 3 and len(en) >= 3:
                rx0, ry0 = _to_float(sn[1]), _to_float(sn[2])
                rx1, ry1 = _to_float(en[1]), _to_float(en[2])
                x0r, x1r = min(rx0, rx1), max(rx0, rx1)
                y0r, y1r = min(ry0, ry1), max(ry0, ry1)
                direct_outline = [(x0r, y0r), (x1r, y0r), (x1r, y1r), (x0r, y1r)]
                edge_pts.extend(direct_outline)

    for gn in _find_all(root, "gr_line"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            sn = _find_one(gn, "start")
            en = _find_one(gn, "end")
            if sn and en and len(sn) >= 3 and len(en) >= 3:
                p0 = (_to_float(sn[1]), _to_float(sn[2]))
                p1 = (_to_float(en[1]), _to_float(en[2]))
                edge_segs.append((p0, p1))
                edge_pts.extend([p0, p1])

    for gn in _find_all(root, "gr_arc"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            sn = _find_one(gn, "start")
            mn = _find_one(gn, "mid")
            en = _find_one(gn, "end")
            if sn and mn and en and len(sn) >= 3 and len(mn) >= 3 and len(en) >= 3:
                pts_a = _sample_arc_points(
                    (_to_float(sn[1]), _to_float(sn[2])),
                    (_to_float(mn[1]), _to_float(mn[2])),
                    (_to_float(en[1]), _to_float(en[2])),
                    steps=8,
                )
                for k in range(len(pts_a) - 1):
                    edge_segs.append((pts_a[k], pts_a[k + 1]))
                edge_pts.extend(pts_a)

    for gn in _find_all(root, "gr_circle"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            cn = _find_one(gn, "center")
            en = _find_one(gn, "end")
            if cn and en and len(cn) >= 3 and len(en) >= 3:
                cx_c, cy_c = _to_float(cn[1]), _to_float(cn[2])
                rad = math.hypot(_to_float(en[1]) - cx_c, _to_float(en[2]) - cy_c)
                if rad > 1.0 and not direct_outline:
                    direct_outline = [
                        (round(cx_c + rad * math.cos(2 * math.pi * k / 32), 4),
                         round(cy_c + rad * math.sin(2 * math.pi * k / 32), 4))
                        for k in range(32)
                    ]
                    edge_pts.extend(direct_outline)

    for gn in _find_all(root, "gr_poly"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            pts_n = _find_one(gn, "pts")
            if pts_n:
                poly = [(_to_float(xy[1]), _to_float(xy[2])) for xy in _find_all(pts_n, "xy") if len(xy) >= 3]
                if len(poly) >= 3:
                    direct_outline = poly
                    edge_pts.extend(poly)

    # Footprints & pads
    pads: List[Pad] = []
    footprints: List[Footprint] = []
    for fp in _find_all(root, "footprint"):
        fp_at = _find_one(fp, "at")
        fx = _to_float(fp_at[1]) if fp_at and len(fp_at) >= 3 else 0.0
        fy = _to_float(fp_at[2]) if fp_at and len(fp_at) >= 3 else 0.0
        frot = _to_float(fp_at[3]) if fp_at and len(fp_at) >= 4 else 0.0
        frad = math.radians(-frot)
        ca, sa = math.cos(frad), math.sin(frad)

        lib_id = str(fp[1]) if len(fp) >= 2 and isinstance(fp[1], str) else ""
        descr_n = _find_one(fp, "descr")
        descr = str(descr_n[1]) if descr_n and len(descr_n) >= 2 else ""
        tags_n = _find_one(fp, "tags")
        tags = " ".join(str(t) for t in tags_n[1:]) if tags_n and len(tags_n) >= 2 else ""

        ref = ""
        val = ""
        for prop in _find_all(fp, "property"):
            if len(prop) >= 3 and prop[1] == "Reference":
                ref = str(prop[2])
            elif len(prop) >= 3 and prop[1] == "Value":
                val = str(prop[2])
        if not ref:
            for ft in _find_all(fp, "fp_text"):
                if len(ft) >= 3 and ft[1] == "reference":
                    ref = str(ft[2])
                elif len(ft) >= 3 and ft[1] == "value" and not val:
                    val = str(ft[2])

        fp_layer_n = _find_one(fp, "layer")
        fp_layer = str(fp_layer_n[1]) if fp_layer_n and len(fp_layer_n) >= 2 else "F.Cu"
        fp_pad_indices: List[int] = []

        for pn in _find_all(fp, "pad"):
            if len(pn) < 4:
                continue
            pad_num = str(pn[1])
            pad_type = str(pn[2])
            pad_shape = str(pn[3])

            p_at = _find_one(pn, "at")
            lx = _to_float(p_at[1]) if p_at and len(p_at) >= 3 else 0.0
            ly = _to_float(p_at[2]) if p_at and len(p_at) >= 3 else 0.0
            prot = _to_float(p_at[3]) if p_at and len(p_at) >= 4 else 0.0

            # Rotate local pad offset into board coordinates (KiCad Y-down CCW)
            wx = fx + lx * ca - ly * sa
            wy = fy + lx * sa + ly * ca

            p_size = _find_one(pn, "size")
            sx = _to_float(p_size[1], 1.0) if p_size and len(p_size) >= 3 else 1.0
            sy = _to_float(p_size[2], sx) if p_size and len(p_size) >= 3 else sx

            p_drill = _find_one(pn, "drill")
            drill = 0.0
            if p_drill and len(p_drill) >= 2:
                if p_drill[1] == "oval" and len(p_drill) >= 3:
                    drill = _to_float(p_drill[2], 0.0)
                else:
                    drill = _to_float(p_drill[1], 0.0)

            p_layers = _find_one(pn, "layers")
            layers = [str(l) for l in p_layers[1:]] if p_layers else ["F.Cu"]

            net_name = _decode_net(_find_one(pn, "net"))

            fp_pad_indices.append(len(pads))
            pads.append(Pad(
                ref=ref,
                pad_number=pad_num,
                net_name=net_name,
                x_mm=round(wx, 4),
                y_mm=round(wy, 4),
                size_x_mm=sx,
                size_y_mm=sy,
                shape=pad_shape,
                pad_type=pad_type,
                drill_mm=drill,
                layers=layers,
                angle_deg=prot,
            ))

        # Parse real courtyard graphics (F.CrtYd / B.CrtYd) in world coordinates
        crtyd_pts: List[Tuple[float, float]] = []
        for gname in ("fp_rect", "fp_line", "fp_circle", "fp_arc", "fp_poly"):
            for gn in _find_all(fp, gname):
                ln = _find_one(gn, "layer")
                if not ln or len(ln) < 2 or str(ln[1]) not in ("F.CrtYd", "B.CrtYd"):
                    continue
                if gname == "fp_poly":
                    pts_n = _find_one(gn, "pts")
                    if pts_n:
                        for xy in _find_all(pts_n, "xy"):
                            if len(xy) >= 3:
                                lx, ly = _to_float(xy[1]), _to_float(xy[2])
                                crtyd_pts.append((fx + lx * ca - ly * sa, fy + lx * sa + ly * ca))
                elif gname == "fp_circle":
                    cn = _find_one(gn, "center")
                    en = _find_one(gn, "end")
                    if cn and en and len(cn) >= 3 and len(en) >= 3:
                        cx_l, cy_l = _to_float(cn[1]), _to_float(cn[2])
                        rad = math.hypot(_to_float(en[1]) - cx_l, _to_float(en[2]) - cy_l)
                        for ox_l, oy_l in ((cx_l - rad, cy_l - rad), (cx_l + rad, cy_l + rad)):
                            crtyd_pts.append((fx + ox_l * ca - oy_l * sa, fy + ox_l * sa + oy_l * ca))
                else:
                    for tag in ("start", "end", "center", "mid"):
                        tn = _find_one(gn, tag)
                        if tn and len(tn) >= 3:
                            lx, ly = _to_float(tn[1]), _to_float(tn[2])
                            crtyd_pts.append((fx + lx * ca - ly * sa, fy + lx * sa + ly * ca))

        c_min_x = c_min_y = c_max_x = c_max_y = None
        has_crtyd = False
        cw, ch = 4.0, 4.0
        if len(crtyd_pts) >= 2:
            xs = [pt[0] for pt in crtyd_pts]
            ys = [pt[1] for pt in crtyd_pts]
            bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
            if bx1 > bx0 and by1 > by0:
                c_min_x, c_min_y = round(bx0 - fx, 4), round(by0 - fy, 4)
                c_max_x, c_max_y = round(bx1 - fx, 4), round(by1 - fy, 4)
                cw, ch = round(bx1 - bx0, 3), round(by1 - by0, 3)
                has_crtyd = True

        footprints.append(Footprint(
            ref=ref,
            value=val,
            x_mm=round(fx, 4),
            y_mm=round(fy, 4),
            angle_deg=frot,
            layer=fp_layer,
            locked=bool(_find_one(fp, "locked") and len(_find_one(fp, "locked")) >= 2 and str(_find_one(fp, "locked")[1]) == "yes") or ("locked" in fp[1:]),
            width_mm=cw,
            height_mm=ch,
            crtyd_min_x_mm=c_min_x,
            crtyd_min_y_mm=c_min_y,
            crtyd_max_x_mm=c_max_x,
            crtyd_max_y_mm=c_max_y,
            has_real_courtyard=has_crtyd,
            pad_indices=fp_pad_indices,
            lib_id=lib_id,
            descr=descr,
            tags=tags,
        ))

    # Tracks
    tracks: List[Track] = []
    for seg in _find_all(root, "segment"):
        s_n = _find_one(seg, "start")
        e_n = _find_one(seg, "end")
        w_n = _find_one(seg, "width")
        l_n = _find_one(seg, "layer")
        net_n = _find_one(seg, "net")
        lk_n = _find_one(seg, "locked")
        if s_n and e_n and w_n and l_n:
            tracks.append(Track(
                net_name=_decode_net(net_n),
                layer=str(l_n[1]),
                x1_mm=_to_float(s_n[1]),
                y1_mm=_to_float(s_n[2]),
                x2_mm=_to_float(e_n[1]),
                y2_mm=_to_float(e_n[2]),
                width_mm=_to_float(w_n[1], 0.25),
                locked=bool((lk_n and len(lk_n) >= 2 and str(lk_n[1]) == "yes") or ("locked" in seg[1:])),
            ))

    # Vias
    vias: List[Via] = []
    for vn in _find_all(root, "via"):
        at_n = _find_one(vn, "at")
        sz_n = _find_one(vn, "size")
        dr_n = _find_one(vn, "drill")
        ly_n = _find_one(vn, "layers")
        net_n = _find_one(vn, "net")
        lk_n = _find_one(vn, "locked")
        if at_n and len(at_n) >= 3:
            vias.append(Via(
                net_name=_decode_net(net_n),
                x_mm=_to_float(at_n[1]),
                y_mm=_to_float(at_n[2]),
                diameter_mm=_to_float(sz_n[1], 0.6) if sz_n else 0.6,
                drill_mm=_to_float(dr_n[1], 0.3) if dr_n else 0.3,
                start_layer=str(ly_n[1]) if ly_n and len(ly_n) >= 3 else cu_layer_names[0],
                end_layer=str(ly_n[2]) if ly_n and len(ly_n) >= 3 else cu_layer_names[-1],
                locked=bool((lk_n and len(lk_n) >= 2 and str(lk_n[1]) == "yes") or ("locked" in vn[1:])),
            ))

    # Rule-area / keepout zones
    keepouts: List[KeepoutZone] = []
    for zn in _find_all(root, "zone"):
        ko = _find_one(zn, "keepout")
        if ko is None:
            continue
        def _is_blocked(tag: str) -> bool:
            n = _find_one(ko, tag)
            return bool(n and len(n) >= 2 and str(n[1]) == "not_allowed")

        layers_list: List[str] = []
        ln = _find_one(zn, "layer")
        if ln and len(ln) >= 2:
            layers_list = [str(ln[1])]
        lns = _find_one(zn, "layers")
        if lns and len(lns) >= 2:
            layers_list = [str(x) for x in lns[1:]]
        # Normalize KiCad wildcard F&B.Cu
        norm_layers: List[str] = []
        for lyr in layers_list:
            if lyr == "F&B.Cu":
                norm_layers.extend(["F.Cu", "B.Cu"])
            else:
                norm_layers.append(lyr)

        pts: List[Tuple[float, float]] = []
        poly_n = _find_one(zn, "polygon")
        if poly_n:
            pts_n = _find_one(poly_n, "pts")
            if pts_n:
                for xy in _find_all(pts_n, "xy"):
                    if len(xy) >= 3:
                        pts.append((_to_float(xy[1]), _to_float(xy[2])))

        name_n = _find_one(zn, "name")
        if pts:
            keepouts.append(KeepoutZone(
                name=str(name_n[1]) if name_n and len(name_n) >= 2 else "Keepout",
                layers=norm_layers or ["*.Cu"],
                points_mm=pts,
                no_tracks=_is_blocked("tracks"),
                no_vias=_is_blocked("vias"),
                no_pads=_is_blocked("pads"),
                no_copper_pour=_is_blocked("copperpour"),
                no_footprints=_is_blocked("footprints"),
            ))

    # Board bounds & true Edge.Cuts polygon
    has_real_outline = False
    chained = _chain_segments_to_polygon(edge_segs) if edge_segs else []
    if len(chained) >= 3:
        outline = chained
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        ox, oy = min(xs), min(ys)
        bw, bh = max(xs) - ox, max(ys) - oy
        has_real_outline = True
    elif len(direct_outline) >= 3:
        outline = [(round(x, 4), round(y, 4)) for x, y in direct_outline]
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        ox, oy = min(xs), min(ys)
        bw, bh = max(xs) - ox, max(ys) - oy
        has_real_outline = True
    elif edge_pts:
        xs = [p[0] for p in edge_pts]
        ys = [p[1] for p in edge_pts]
        ox, oy = min(xs), min(ys)
        bw, bh = max(xs) - ox, max(ys) - oy
        outline = [(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)]
        has_real_outline = True
    elif pads:
        xs = [p.x_mm for p in pads]
        ys = [p.y_mm for p in pads]
        ox, oy = min(xs) - 5.0, min(ys) - 5.0
        bw, bh = (max(xs) - min(xs)) + 10.0, (max(ys) - min(ys)) + 10.0
        outline = [(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)]
    else:
        ox, oy, bw, bh = 0.0, 0.0, 50.0, 40.0
        outline = [(0.0, 0.0), (50.0, 0.0), (50.0, 40.0), (0.0, 40.0)]

    return BoardModel(
        name=pcb_path.stem,
        width_mm=round(bw, 3),
        height_mm=round(bh, 3),
        origin_x_mm=round(ox, 3),
        origin_y_mm=round(oy, 3),
        outline_mm=outline,
        copper_layers=cu_layer_names,
        nets=nets,
        pads=pads,
        footprints=footprints,
        tracks=tracks,
        vias=vias,
        keepouts=keepouts,
        source_path=str(pcb_path),
        has_real_outline=has_real_outline,
    )


def _scan_paren_delta(line: str, in_str: bool = False) -> Tuple[int, bool]:
    """Quote- and backslash-escape-aware parenthesis depth delta."""
    delta = 0
    escaped = False
    for ch in line:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            delta += 1
        elif ch == ")":
            delta -= 1
    return delta, in_str


def _uses_inline_nets(text: str) -> bool:
    """True for KiCad 10 .kicad_pcb files that omit top-level `(net code name)` tables."""
    root = _parse_sexpr(text)
    if not root or root[0] != "kicad_pcb":
        return False
    for n in _find_all(root, "net"):
        if len(n) >= 3:
            return False
    gv = _find_one(root, "generator_version")
    if gv and len(gv) >= 2:
        try:
            if float(str(gv[1])) >= 10.0:
                return True
        except ValueError:
            pass
    # Also detect inline `(net "name")` on existing pads/segments
    return bool(re.search(r'\(net\s+"[^"]*"\)', text))


def _format_net_expr(net_name: str, net_codes: dict[str, int], inline_nets: bool) -> str:
    if inline_nets:
        esc = (net_name or "").replace("\\", "\\\\").replace('"', '\\"')
        return f'(net "{esc}")'
    return f"(net {net_codes.get(net_name, 0)})"


def _atomic_write_text(dst: Path, content: str) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dst


def _is_top_level_block_start(stripped: str, tags: Tuple[str, ...]) -> bool:
    for tag in tags:
        if stripped == f"({tag}" or stripped.startswith(f"({tag} ") or stripped.startswith(f"({tag}\t"):
            return True
    return False


def _is_block_locked(block_text: str) -> bool:
    return bool(re.search(r'\(locked(?:\s+yes)?\)', block_text))


def save_routed_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    board: BoardModel,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
    route_mode: Optional[str] = None,
) -> Path:
    """Write routed tracks and vias into a KiCad 9/10 .kicad_pcb file cleanly."""
    src = Path(source_path)
    dst = Path(dest_path)
    text = src.read_text(encoding="utf-8")
    inline_nets = _uses_inline_nets(text)
    mode = route_mode or ("replace_unlocked" if replace_existing else "merge")

    # Optionally strip previously routed top-level (segment ...) and (via ...) blocks
    if mode in ("replace_unlocked", "replace_all"):
        out_lines: List[str] = []
        depth = 0
        in_str = False
        collecting_block: Optional[List[str]] = None
        block_start_depth = 0
        for line in text.splitlines():
            stripped = line.lstrip()
            if collecting_block is None and depth == 1 and not in_str and _is_top_level_block_start(stripped, ("segment", "via")):
                collecting_block = [line]
                block_start_depth = depth
                delta, in_str = _scan_paren_delta(line, in_str)
                depth += delta
                if depth <= block_start_depth:
                    if mode == "replace_unlocked" and _is_block_locked("\n".join(collecting_block)):
                        out_lines.extend(collecting_block)
                    collecting_block = None
                continue
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if collecting_block is not None:
                collecting_block.append(line)
                if depth <= block_start_depth:
                    if mode == "replace_unlocked" and _is_block_locked("\n".join(collecting_block)):
                        out_lines.extend(collecting_block)
                    collecting_block = None
                continue
            out_lines.append(line)
        if collecting_block is not None:
            out_lines.extend(collecting_block)
        text = "\n".join(out_lines)

    # Ensure net code lookup (used for KiCad <=9 tabled files)
    net_codes = dict(board.nets)
    next_code = max(net_codes.values(), default=0) + 1
    for item in list(tracks) + list(vias):
        if item.net_name and item.net_name not in net_codes:
            net_codes[item.net_name] = next_code
            next_code += 1

    gen_lines: List[str] = []
    for tr in tracks:
        net_expr = _format_net_expr(tr.net_name, net_codes, inline_nets)
        uid = tr.uuid or str(uuid.uuid4())
        gen_lines.append(
            f'\t(segment\n'
            f'\t\t(start {tr.x1_mm:.4f} {tr.y1_mm:.4f})\n'
            f'\t\t(end {tr.x2_mm:.4f} {tr.y2_mm:.4f})\n'
            f'\t\t(width {tr.width_mm:.4f})\n'
            f'\t\t(layer "{tr.layer}")\n'
            f'\t\t{net_expr}\n'
            f'\t\t(uuid "{uid}")\n'
            f'\t)'
        )

    for v in vias:
        net_expr = _format_net_expr(v.net_name, net_codes, inline_nets)
        uid = v.uuid or str(uuid.uuid4())
        gen_lines.append(
            f'\t(via\n'
            f'\t\t(at {v.x_mm:.4f} {v.y_mm:.4f})\n'
            f'\t\t(size {v.diameter_mm:.4f})\n'
            f'\t\t(drill {v.drill_mm:.4f})\n'
            f'\t\t(layers "{v.start_layer}" "{v.end_layer}")\n'
            f'\t\t{net_expr}\n'
            f'\t\t(uuid "{uid}")\n'
            f'\t)'
        )

    # Insert before the final closing ')' of (kicad_pcb ...)
    last_paren = text.rfind(")")
    if last_paren == -1:
        raise ValueError(f"Malformed kicad_pcb file: {src}")

    insertion = "\n".join(gen_lines) + "\n" if gen_lines else ""
    new_text = text[:last_paren].rstrip() + "\n" + insertion + ")\n"
    return _atomic_write_text(dst, new_text)


def save_placed_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    footprints: List[Footprint],
) -> Path:
    """Update footprint (at x y angle) entries in a KiCad 9/10 .kicad_pcb file."""
    src = Path(source_path)
    dst = Path(dest_path)
    by_ref = {fp.ref: fp for fp in footprints if fp.ref}
    lines = src.read_text(encoding="utf-8").splitlines()

    depth = 0
    in_str = False
    in_fp = False
    fp_start_depth = 0
    at_idx: Optional[int] = None
    cur_ref: Optional[str] = None

    in_pad = False
    pad_start_depth = 0
    pad_at_indices: List[int] = []
    old_fp_angle: float = 0.0

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if not in_fp and depth == 1 and not in_str and _is_top_level_block_start(stripped, ("footprint",)):
            in_fp = True
            fp_start_depth = depth
            at_idx = None
            cur_ref = None
            in_pad = False
            pad_at_indices = []
            old_fp_angle = 0.0
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if depth <= fp_start_depth:
                in_fp = False
            continue

        if in_fp:
            rel_depth = depth - fp_start_depth
            if at_idx is None and rel_depth == 1 and not in_str and stripped.startswith("(at "):
                at_idx = idx
                m_ang = re.search(
                    r'\(at\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?',
                    lines[idx],
                )
                old_fp_angle = float(m_ang.group(1)) if (m_ang and m_ang.group(1) is not None) else 0.0
            if not in_pad and rel_depth == 1 and not in_str and _is_top_level_block_start(stripped, ("pad",)):
                in_pad = True
                pad_start_depth = depth
            elif in_pad and not in_str and depth == pad_start_depth + 1 and stripped.startswith("(at "):
                pad_at_indices.append(idx)
            if cur_ref is None and not in_str:
                m = re.search(r'\(property\s+"Reference"\s+"((?:\\.|[^"\\])*)"', stripped)
                if not m:
                    m = re.search(r'\(fp_text\s+reference\s+"((?:\\.|[^"\\])*)"', stripped)
                if m:
                    cur_ref = m.group(1)
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if in_pad and depth <= pad_start_depth:
                in_pad = False
            if depth <= fp_start_depth:
                if cur_ref and cur_ref in by_ref and at_idx is not None:
                    fp = by_ref[cur_ref]
                    if not fp.locked:
                        lines[at_idx] = re.sub(
                            r'\(at\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)?',
                            f"(at {fp.x_mm:.4f} {fp.y_mm:.4f} {fp.angle_deg:.2f}",
                            lines[at_idx],
                            count=1,
                        )
                        # In KiCad .kicad_pcb, each pad's (at lx ly prot) stores its ABSOLUTE
                        # board orientation; rotate child pad angles by delta_deg so rotated SMD
                        # pads never twist sideways and short adjacent pins!
                        rot_delta = fp.angle_deg - old_fp_angle
                        if abs(((rot_delta + 180.0) % 360.0) - 180.0) > 1e-3:
                            for p_idx in pad_at_indices:
                                def _rot_pad_at(m_obj):
                                    px, py = m_obj.group(1), m_obj.group(2)
                                    pa_old = float(m_obj.group(3)) if m_obj.group(3) is not None else old_fp_angle
                                    pa_new = (pa_old + rot_delta) % 360.0
                                    if abs(pa_new) < 1e-3 or abs(pa_new - 360.0) < 1e-3:
                                        pa_new = 0.0
                                    return f"(at {px} {py} {pa_new:.2f}"
                                lines[p_idx] = re.sub(
                                    r'\(at\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(?:\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?))?',
                                    _rot_pad_at,
                                    lines[p_idx],
                                    count=1,
                                )
                in_fp = False
                in_pad = False
        else:
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta

    return _atomic_write_text(dst, "\n".join(lines) + "\n")


def save_silkscreen_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    placements,
) -> Path:
    """Update footprint Reference silkscreen `(at ...)`, font size, and thickness in a `.kicad_pcb` file."""
    src = Path(source_path)
    dst = Path(dest_path)
    by_ref = {s.ref: s for s in placements if getattr(s, "ref", "")}
    lines = src.read_text(encoding="utf-8").splitlines()

    depth = 0
    in_str = False
    in_fp = False
    fp_start_depth = 0
    fp_start_idx = 0
    cur_ref: Optional[str] = None
    edits: List[Tuple[int, str]] = []

    def _process_fp_block(start_i: int, end_i: int, ref: Optional[str]) -> None:
        if not ref or ref not in by_ref:
            return
        sp = by_ref[ref]
        # Find the Reference property or fp_text reference sub-block
        b_depth = 0
        b_str = False
        in_ref_block = False
        ref_start = 0
        for j in range(start_i, end_i + 1):
            st = lines[j].lstrip()
            if not in_ref_block and not b_str and (
                st.startswith('(property "Reference" ')
                or st.startswith("(fp_text reference ")
            ):
                in_ref_block = True
                ref_start = b_depth
            elif in_ref_block and not b_str and b_depth == ref_start + 1:
                if st.startswith("(at "):
                    # KiCad Reference property uses board-global (at x y angle)
                    edits.append((j, re.sub(
                        r'\(at\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?(?:\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)?',
                        f"(at {sp.x_mm:.4f} {sp.y_mm:.4f} {sp.angle_deg:.2f}",
                        lines[j],
                        count=1,
                    )))
                elif st.startswith("(size "):
                    edits.append((j, re.sub(
                        r'\(size\s+[-+]?\d*\.?\d+\s+[-+]?\d*\.?\d+\)',
                        f"(size {sp.font_size_mm:.3f} {sp.font_size_mm:.3f})",
                        lines[j],
                        count=1,
                    )))
                elif st.startswith("(thickness "):
                    edits.append((j, re.sub(
                        r'\(thickness\s+[-+]?\d*\.?\d+\)',
                        f"(thickness {sp.thickness_mm:.3f})",
                        lines[j],
                        count=1,
                    )))
            d, b_str = _scan_paren_delta(lines[j], b_str)
            b_depth += d
            if in_ref_block and b_depth <= ref_start:
                in_ref_block = False

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if not in_fp and depth == 1 and not in_str and _is_top_level_block_start(stripped, ("footprint",)):
            in_fp = True
            fp_start_depth = depth
            fp_start_idx = idx
            cur_ref = None
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if depth <= fp_start_depth:
                in_fp = False
            continue
        if in_fp:
            if cur_ref is None and not in_str:
                m = re.search(r'\(property\s+"Reference"\s+"((?:\\.|[^"\\])*)"', stripped)
                if not m:
                    m = re.search(r'\(fp_text\s+reference\s+"((?:\\.|[^"\\])*)"', stripped)
                if m:
                    cur_ref = m.group(1)
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if depth <= fp_start_depth:
                _process_fp_block(fp_start_idx, idx, cur_ref)
                in_fp = False
        else:
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta

    for line_idx, new_line in edits:
        lines[line_idx] = new_line

    return _atomic_write_text(dst, "\n".join(lines) + "\n")


def save_copper_pours_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    board: BoardModel,
    pours: List[CopperPourZone],
    replace_ohmies_pours: bool = True,
    pour_mode: Optional[str] = None,
) -> Path:
    """Write GND/Power copper pour (zone ...) definitions into a KiCad 9/10 .kicad_pcb file idempotently."""
    src = Path(source_path)
    dst = Path(dest_path)
    text = src.read_text(encoding="utf-8")
    inline_nets = _uses_inline_nets(text)
    net_codes = dict(board.nets)
    mode = pour_mode or ("replace_ohmies" if replace_ohmies_pours else "merge")

    if mode in ("replace_ohmies", "replace_all"):
        out_lines: List[str] = []
        depth = 0
        in_str = False
        collecting_zone: Optional[List[str]] = None
        zone_start_depth = 0
        for line in text.splitlines():
            stripped = line.lstrip()
            if collecting_zone is None and depth == 1 and not in_str and _is_top_level_block_start(stripped, ("zone",)):
                collecting_zone = [line]
                zone_start_depth = depth
                delta, in_str = _scan_paren_delta(line, in_str)
                depth += delta
                if depth <= zone_start_depth:
                    blk = "\n".join(collecting_zone)
                    if mode == "replace_ohmies" and not re.search(r'\(name\s+"(?:Ohmies_|ViaPath_)', blk):
                        out_lines.extend(collecting_zone)
                    collecting_zone = None
                continue
            delta, in_str = _scan_paren_delta(line, in_str)
            depth += delta
            if collecting_zone is not None:
                collecting_zone.append(line)
                if depth <= zone_start_depth:
                    blk = "\n".join(collecting_zone)
                    if mode == "replace_ohmies" and not re.search(r'\(name\s+"(?:Ohmies_|ViaPath_)', blk):
                        out_lines.extend(collecting_zone)
                    collecting_zone = None
                continue
            out_lines.append(line)
        if collecting_zone is not None:
            out_lines.extend(collecting_zone)
        text = "\n".join(out_lines)

    blocks: List[str] = []
    for p in pours:
        net_line = (
            _format_net_expr(p.net_name, net_codes, inline_nets=True)
            if inline_nets
            else f'\t\t(net {net_codes.get(p.net_name, 0)})\n\t\t(net_name "{p.net_name}")'
        )
        net_section = f"\t\t{net_line}" if inline_nets else net_line
        pts_str = " ".join(f"(xy {x:.4f} {y:.4f})" for x, y in p.points_mm)
        blocks.append(
            f'\t(zone\n'
            f'{net_section}\n'
            f'\t\t(layer "{p.layer}")\n'
            f'\t\t(uuid "{uuid.uuid4()}")\n'
            f'\t\t(name "{p.name}")\n'
            f'\t\t(hatch edge 0.5)\n'
            f'\t\t(priority {p.priority})\n'
            f'\t\t(connect_pads (clearance {p.clearance_mm:.4f}))\n'
            f'\t\t(min_thickness {p.min_thickness_mm:.4f})\n'
            f'\t\t(filled_areas_thickness no)\n'
            f'\t\t(fill yes (thermal_gap {p.thermal_gap_mm:.4f}) (thermal_bridge_width {p.thermal_bridge_mm:.4f}))\n'
            f'\t\t(polygon (pts {pts_str}))\n'
            f'\t)'
        )

    last_paren = text.rfind(")")
    if last_paren == -1:
        raise ValueError(f"Malformed kicad_pcb file: {src}")
    insertion = "\n".join(blocks) + "\n" if blocks else ""
    new_text = text[:last_paren].rstrip() + "\n" + insertion + ")\n"
    return _atomic_write_text(dst, new_text)
