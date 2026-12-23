"""Headless KiCad 10 (.kicad_pcb) S-expression reader and writer.

Zero dependency on `pcbnew` or `kipy`, enabling standalone CLI routing,
automated testing, and CI verification with `kicad-cli`.
"""

from __future__ import annotations

import math
import re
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

    # Nets
    nets: dict[str, int] = {}
    code_to_net: dict[int, str] = {}
    for net_node in _find_all(root, "net"):
        if len(net_node) >= 3:
            code = _to_int(net_node[1])
            name = str(net_node[2])
            nets[name] = code
            code_to_net[code] = name

    # Board outline from Edge.Cuts graphic items
    edge_pts: List[Tuple[float, float]] = []
    for gname in ("gr_rect", "gr_line"):
        for gn in _find_all(root, gname):
            layer_n = _find_one(gn, "layer")
            if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
                for tag in ("start", "end"):
                    tn = _find_one(gn, tag)
                    if tn and len(tn) >= 3:
                        edge_pts.append((_to_float(tn[1]), _to_float(tn[2])))
    for gn in _find_all(root, "gr_poly"):
        layer_n = _find_one(gn, "layer")
        if layer_n and len(layer_n) >= 2 and layer_n[1] == "Edge.Cuts":
            pts_n = _find_one(gn, "pts")
            if pts_n:
                for xy in _find_all(pts_n, "xy"):
                    if len(xy) >= 3:
                        edge_pts.append((_to_float(xy[1]), _to_float(xy[2])))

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

            p_net = _find_one(pn, "net")
            net_name = ""
            if p_net and len(p_net) >= 3:
                net_name = str(p_net[2])
            elif p_net and len(p_net) >= 2:
                net_name = code_to_net.get(_to_int(p_net[1]), "")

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
            width_mm=cw,
            height_mm=ch,
            crtyd_min_x_mm=c_min_x,
            crtyd_min_y_mm=c_min_y,
            crtyd_max_x_mm=c_max_x,
            crtyd_max_y_mm=c_max_y,
            has_real_courtyard=has_crtyd,
            pad_indices=fp_pad_indices,
        ))

    # Tracks
    tracks: List[Track] = []
    for seg in _find_all(root, "segment"):
        s_n = _find_one(seg, "start")
        e_n = _find_one(seg, "end")
        w_n = _find_one(seg, "width")
        l_n = _find_one(seg, "layer")
        net_n = _find_one(seg, "net")
        if s_n and e_n and w_n and l_n:
            net_code = _to_int(net_n[1]) if net_n and len(net_n) >= 2 else 0
            tracks.append(Track(
                net_name=code_to_net.get(net_code, ""),
                layer=str(l_n[1]),
                x1_mm=_to_float(s_n[1]),
                y1_mm=_to_float(s_n[2]),
                x2_mm=_to_float(e_n[1]),
                y2_mm=_to_float(e_n[2]),
                width_mm=_to_float(w_n[1], 0.25),
            ))

    # Vias
    vias: List[Via] = []
    for vn in _find_all(root, "via"):
        at_n = _find_one(vn, "at")
        sz_n = _find_one(vn, "size")
        dr_n = _find_one(vn, "drill")
        ly_n = _find_one(vn, "layers")
        net_n = _find_one(vn, "net")
        if at_n and len(at_n) >= 3:
            net_code = _to_int(net_n[1]) if net_n and len(net_n) >= 2 else 0
            vias.append(Via(
                net_name=code_to_net.get(net_code, ""),
                x_mm=_to_float(at_n[1]),
                y_mm=_to_float(at_n[2]),
                diameter_mm=_to_float(sz_n[1], 0.6) if sz_n else 0.6,
                drill_mm=_to_float(dr_n[1], 0.3) if dr_n else 0.3,
                start_layer=str(ly_n[1]) if ly_n and len(ly_n) >= 3 else cu_layer_names[0],
                end_layer=str(ly_n[2]) if ly_n and len(ly_n) >= 3 else cu_layer_names[-1],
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

    # Board bounds
    if edge_pts:
        xs = [p[0] for p in edge_pts]
        ys = [p[1] for p in edge_pts]
        ox, oy = min(xs), min(ys)
        bw, bh = max(xs) - ox, max(ys) - oy
        outline = [(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)]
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
    )


def save_routed_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    board: BoardModel,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
) -> Path:
    """Write routed tracks and vias into a KiCad 9/10 .kicad_pcb file cleanly."""
    src = Path(source_path)
    dst = Path(dest_path)
    text = src.read_text(encoding="utf-8")

    # Optionally strip previously routed top-level (segment ...) and (via ...) blocks
    if replace_existing:
        out_lines: List[str] = []
        skip_depth = 0
        for line in text.splitlines():
            stripped = line.lstrip()
            if skip_depth == 0 and (
                stripped == "(segment"
                or stripped.startswith("(segment ")
                or stripped == "(via"
                or stripped.startswith("(via ")
            ):
                opens = line.count("(")
                closes = line.count(")")
                skip_depth = opens - closes
                if skip_depth < 0:
                    skip_depth = 0
                continue
            if skip_depth > 0:
                skip_depth += line.count("(") - line.count(")")
                if skip_depth <= 0:
                    skip_depth = 0
                continue
            out_lines.append(line)
        text = "\n".join(out_lines)

    # Ensure net code lookup
    net_codes = dict(board.nets)
    next_code = max(net_codes.values(), default=0) + 1
    for item in list(tracks) + list(vias):
        if item.net_name and item.net_name not in net_codes:
            net_codes[item.net_name] = next_code
            next_code += 1

    # Format segments and vias in KiCad 10 S-expression syntax
    gen_lines: List[str] = []
    for tr in tracks:
        nc = net_codes.get(tr.net_name, 0)
        uid = tr.uuid or str(uuid.uuid4())
        gen_lines.append(
            f'\t(segment\n'
            f'\t\t(start {tr.x1_mm:.4f} {tr.y1_mm:.4f})\n'
            f'\t\t(end {tr.x2_mm:.4f} {tr.y2_mm:.4f})\n'
            f'\t\t(width {tr.width_mm:.4f})\n'
            f'\t\t(layer "{tr.layer}")\n'
            f'\t\t(net {nc})\n'
            f'\t\t(uuid "{uid}")\n'
            f'\t)'
        )

    for v in vias:
        nc = net_codes.get(v.net_name, 0)
        uid = v.uuid or str(uuid.uuid4())
        gen_lines.append(
            f'\t(via\n'
            f'\t\t(at {v.x_mm:.4f} {v.y_mm:.4f})\n'
            f'\t\t(size {v.diameter_mm:.4f})\n'
            f'\t\t(drill {v.drill_mm:.4f})\n'
            f'\t\t(layers "{v.start_layer}" "{v.end_layer}")\n'
            f'\t\t(net {nc})\n'
            f'\t\t(uuid "{uid}")\n'
            f'\t)'
        )

    # Insert before the final closing ')' of (kicad_pcb ...)
    last_paren = text.rfind(")")
    if last_paren == -1:
        raise ValueError(f"Malformed kicad_pcb file: {src}")

    insertion = "\n".join(gen_lines) + "\n" if gen_lines else ""
    new_text = text[:last_paren].rstrip() + "\n" + insertion + ")\n"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new_text, encoding="utf-8")
    return dst


def save_placed_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    footprints: List[Footprint],
) -> Path:
    """Update footprint (at x y angle) entries in a KiCad 10 .kicad_pcb file."""
    src = Path(source_path)
    dst = Path(dest_path)
    by_ref = {fp.ref: fp for fp in footprints}
    lines = src.read_text(encoding="utf-8").splitlines()

    in_fp = False
    fp_depth = 0
    at_idx: Optional[int] = None
    cur_ref: Optional[str] = None

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if not in_fp and stripped.startswith("(footprint "):
            in_fp = True
            fp_depth = line.count("(") - line.count(")")
            at_idx = None
            cur_ref = None
            continue
        if in_fp:
            if at_idx is None and fp_depth == 1 and stripped.startswith("(at "):
                at_idx = idx
            if cur_ref is None:
                m = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', stripped)
                if not m:
                    m = re.search(r'\(fp_text\s+reference\s+"([^"]+)"', stripped)
                if m:
                    cur_ref = m.group(1)
            fp_depth += line.count("(") - line.count(")")
            if fp_depth <= 0:
                if cur_ref and cur_ref in by_ref and at_idx is not None:
                    fp = by_ref[cur_ref]
                    indent = lines[at_idx][: len(lines[at_idx]) - len(lines[at_idx].lstrip())]
                    lines[at_idx] = f"{indent}(at {fp.x_mm:.4f} {fp.y_mm:.4f} {fp.angle_deg:.2f})"
                in_fp = False

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def save_copper_pours_kicad_pcb(
    source_path: str | Path,
    dest_path: str | Path,
    board: BoardModel,
    pours: List[CopperPourZone],
) -> Path:
    """Append GND/Power copper pour (zone ...) definitions into a KiCad 10 .kicad_pcb file."""
    src = Path(source_path)
    dst = Path(dest_path)
    text = src.read_text(encoding="utf-8")
    net_codes = dict(board.nets)

    blocks: List[str] = []
    for p in pours:
        nc = net_codes.get(p.net_name, 0)
        pts_str = " ".join(f"(xy {x:.4f} {y:.4f})" for x, y in p.points_mm)
        blocks.append(
            f'\t(zone\n'
            f'\t\t(net {nc})\n'
            f'\t\t(net_name "{p.net_name}")\n'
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
    new_text = text[:last_paren].rstrip() + "\n" + "\n".join(blocks) + "\n)\n"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new_text, encoding="utf-8")
    return dst
