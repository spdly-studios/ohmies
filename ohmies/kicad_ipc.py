# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""KiCad 10/11 IPC API adapter using `kicad-python` (`kipy`).

Future-proof out-of-process integration compatible with KiCad 10 and KiCad 11.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

from .models import BoardModel, CopperPourZone, Footprint, KeepoutZone, Pad, Track, Via

logger = logging.getLogger(__name__)


def connect_kicad(socket_path: Optional[str] = None):
    """Connect to a running KiCad 10 instance over IPC."""
    from kipy import KiCad

    sock = socket_path or os.environ.get("KICAD_API_SOCKET")
    if sock:
        return KiCad(socket_path=sock)
    return KiCad()


def _safe_to_mm(val) -> float:
    from kipy.util.units import to_mm
    try:
        return float(to_mm(val))
    except Exception:
        return float(val) / 1_000_000.0


def _read_board_layer_names(kboard) -> List[str]:
    names: List[str] = []
    try:
        cu_count = int(kboard.get_copper_layer_count())
        if cu_count <= 1:
            return ["F.Cu"]
        if cu_count == 2:
            return ["F.Cu", "B.Cu"]
        if cu_count == 3:
            return ["F.Cu", "In1.Cu", "B.Cu"]
        return ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    except Exception:
        return ["F.Cu", "B.Cu"]


def read_board_via_ipc(kboard) -> BoardModel:
    """Convert a live `kipy.board.Board` into Ohmies's decoupled `BoardModel`."""
    cu_layers = _read_board_layer_names(kboard)

    nets_map: Dict[str, int] = {}
    for net in kboard.get_nets():
        try:
            nets_map[str(net.name)] = int(net.code)
        except Exception:
            continue

    from kipy.proto.board.board_types_pb2 import BoardLayer

    def _layer_is_edge(layer_val) -> bool:
        if layer_val is None:
            return False
        if layer_val == BoardLayer.BL_Edge_Cuts:
            return True
        if edge_layer_id is not None and layer_val == edge_layer_id:
            return True
        try:
            return str(kboard.get_layer_name(layer_val)) == "Edge.Cuts"
        except Exception:
            return "edge" in str(layer_val).lower() and "cut" in str(layer_val).lower()

    def _layer_is_crtyd(layer_val) -> bool:
        if layer_val is None:
            return False
        if layer_val in (BoardLayer.BL_F_CrtYd, BoardLayer.BL_B_CrtYd):
            return True
        try:
            ln = str(kboard.get_layer_name(layer_val))
            return ln in ("F.CrtYd", "B.CrtYd")
        except Exception:
            return "crtyd" in str(layer_val).lower()

    try:
        edge_layer_id = kboard.get_layer_by_name("Edge.Cuts")
    except Exception:
        edge_layer_id = BoardLayer.BL_Edge_Cuts

    pads: List[Pad] = []
    footprints: List[Footprint] = []
    pad_ref_map: Dict[str, str] = {}
    fp_by_ref: Dict[str, Footprint] = {}
    edge_segs_from_fps: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    edge_pts_from_fps: List[Tuple[float, float]] = []
    try:
        raw_fps = list(kboard.get_footprints())
    except Exception as exc:
        logger.warning("Error enumerating footprints in IPC: %s", exc)
        raw_fps = []
    import math
    for fp in raw_fps:
        try:
            ref = str(fp.reference_field.text.value) if hasattr(fp, "reference_field") else ""
            val = str(fp.value_field.text.value) if hasattr(fp, "value_field") else ""
            fx = _safe_to_mm(fp.position.x)
            fy = _safe_to_mm(fp.position.y)
            frot = float(fp.orientation.degrees) if hasattr(fp, "orientation") and hasattr(fp.orientation, "degrees") else 0.0
            fp_layer = "F.Cu"
            try:
                lname = str(kboard.get_layer_name(fp.layer))
                if lname in ("F.Cu", "B.Cu"):
                    fp_layer = lname
            except Exception:
                pass
            fp_def = getattr(fp, "definition", None)
            lib_id = ""
            descr = ""
            tags = ""
            if fp_def is not None:
                raw_id = getattr(fp_def, "id", None)
                if raw_id is not None:
                    lib = str(getattr(raw_id, "library", "") or "")
                    name = str(getattr(raw_id, "name", "") or "")
                    lib_id = f"{lib}:{name}" if (lib and name) else (name or str(raw_id))
                descr = str(getattr(fp_def, "description", "") or "")
                raw_tags = getattr(fp_def, "tags", None)
                if isinstance(raw_tags, (list, tuple)):
                    tags = " ".join(str(t) for t in raw_tags)
                elif raw_tags:
                    tags = str(raw_tags)

            fmodel = Footprint(
                ref=ref, value=val, x_mm=round(fx, 4), y_mm=round(fy, 4),
                angle_deg=frot, layer=fp_layer,
                locked=bool(getattr(fp, "locked", False)),
                lib_id=lib_id, descr=descr, tags=tags,
            )

            # Read exact real KiCad courtyard (BL_F_CrtYd / BL_B_CrtYd) from footprint shapes
            crtyd_pts: List[Tuple[float, float]] = []
            def_items = []
            if fp_def is not None:
                def_items = list(getattr(fp_def, "shapes", []) or []) or list(getattr(fp_def, "items", []) or [])
            for it in def_items:
                il_id = getattr(it, "layer", None)
                if _layer_is_crtyd(il_id):
                    try:
                        ib = kboard.get_item_bounding_box(it, include_text=False)
                        if ib is not None:
                            bx0 = _safe_to_mm(ib.pos.x)
                            by0 = _safe_to_mm(ib.pos.y)
                            bx1 = bx0 + _safe_to_mm(ib.size.x)
                            by1 = by0 + _safe_to_mm(ib.size.y)
                            crtyd_pts.extend([(bx0, by0), (bx1, by1)])
                    except Exception:
                        for attr in ("start", "end", "top_left", "bottom_right", "center"):
                            pt = getattr(it, attr, None)
                            if pt is not None and hasattr(pt, "x") and hasattr(pt, "y"):
                                crtyd_pts.append((_safe_to_mm(pt.x), _safe_to_mm(pt.y)))
                elif _layer_is_edge(il_id):
                    s_pt = getattr(it, "start", None)
                    e_pt = getattr(it, "end", None)
                    if s_pt is not None and e_pt is not None:
                        p0 = (_safe_to_mm(s_pt.x), _safe_to_mm(s_pt.y))
                        p1 = (_safe_to_mm(e_pt.x), _safe_to_mm(e_pt.y))
                        edge_segs_from_fps.append((p0, p1))
                        edge_pts_from_fps.extend([p0, p1])

            if len(crtyd_pts) >= 2:
                xs = [pt[0] for pt in crtyd_pts]
                ys = [pt[1] for pt in crtyd_pts]
                bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
                bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                # Guard against local-origin coordinates from kipy definition items
                if bx1 > bx0 and by1 > by0 and math.hypot(bcx - fx, bcy - fy) <= max(bx1 - bx0, by1 - by0) * 1.5 + 10.0:
                    fmodel.crtyd_min_x_mm = round(bx0 - fx, 4)
                    fmodel.crtyd_min_y_mm = round(by0 - fy, 4)
                    fmodel.crtyd_max_x_mm = round(bx1 - fx, 4)
                    fmodel.crtyd_max_y_mm = round(by1 - fy, 4)
                    fmodel.width_mm = round(bx1 - bx0, 3)
                    fmodel.height_mm = round(by1 - by0, 3)
                    fmodel.has_real_courtyard = True
            if not fmodel.has_real_courtyard:
                # Only use bbox WITHOUT text if no explicit world-space courtyard graphics exist
                try:
                    bbox = kboard.get_item_bounding_box(fp, include_text=False)
                    if bbox is not None:
                        bx0 = _safe_to_mm(bbox.pos.x)
                        by0 = _safe_to_mm(bbox.pos.y)
                        bx1 = bx0 + _safe_to_mm(bbox.size.x)
                        by1 = by0 + _safe_to_mm(bbox.size.y)
                        if bx1 > bx0 and by1 > by0:
                            fmodel.crtyd_min_x_mm = round(bx0 - fx, 4)
                            fmodel.crtyd_min_y_mm = round(by0 - fy, 4)
                            fmodel.crtyd_max_x_mm = round(bx1 - fx, 4)
                            fmodel.crtyd_max_y_mm = round(by1 - fy, 4)
                            fmodel.width_mm = round(bx1 - bx0, 3)
                            fmodel.height_mm = round(by1 - by0, 3)
                except Exception:
                    pass

            footprints.append(fmodel)
            if ref:
                fp_by_ref[ref] = fmodel
            if fp_def is not None and hasattr(fp_def, "pads"):
                for p in fp_def.pads:
                    if hasattr(p, "id"):
                        pad_ref_map[str(p.id.value)] = ref
        except Exception as fp_exc:
            logger.warning("Skipping malformed footprint in IPC read: %s", fp_exc)

    for kp in kboard.get_pads():
        try:
            px = _safe_to_mm(kp.position.x)
            py = _safe_to_mm(kp.position.y)
            net_name = str(kp.net.name) if kp.net and kp.net.name else ""
            pad_num = str(kp.number) if hasattr(kp, "number") else ""
            ref = pad_ref_map.get(str(kp.id.value), "") if hasattr(kp, "id") else ""

            sx, sy, drill = 1.0, 1.0, 0.0
            pad_type = "smd"
            layers = [cu_layers[0]]
            shape = "rect"

            if hasattr(kp, "pad_type"):
                pt_val = kp.pad_type
                if isinstance(pt_val, int):
                    # KiCad IPC PadType enum: PT_PTH=1, PT_SMD=2, PT_EDGE_CONNECTOR=3, PT_NPTH=4
                    if pt_val == 1:
                        pad_type = "thru_hole"
                        layers = ["*.Cu"]
                    elif pt_val == 4:
                        pad_type = "np_thru_hole"
                        layers = ["*.Cu"]
                else:
                    pt_str = str(pt_val).lower()
                    if "pth" in pt_str or "thru" in pt_str:
                        pad_type = "thru_hole"
                        layers = ["*.Cu"]
                    elif "npth" in pt_str:
                        pad_type = "np_thru_hole"
                        layers = ["*.Cu"]

            ps = getattr(kp, "padstack", None)
            if ps is not None:
                if getattr(ps, "drill", None) is not None and getattr(ps.drill, "diameter", None) is not None:
                    d_vec = ps.drill.diameter
                    drill = _safe_to_mm(d_vec.x if hasattr(d_vec, "x") else d_vec)
                if drill > 0 and pad_type == "smd":
                    pad_type = "thru_hole"
                    layers = ["*.Cu"]
                copper_layers = getattr(ps, "copper_layers", None)
                if copper_layers:
                    cl0 = copper_layers[0]
                    if getattr(cl0, "size", None) is not None:
                        sx = max(0.2, _safe_to_mm(cl0.size.x))
                        sy = max(0.2, _safe_to_mm(cl0.size.y))
                    if getattr(cl0, "shape", None) is not None:
                        sh_val = cl0.shape
                        if isinstance(sh_val, int):
                            # PadStackShape: CIRCLE=1, RECTANGLE=2, OVAL=3, TRAPEZOID=4, ROUNDRECT=5
                            shape = {1: "circle", 2: "rect", 3: "oval", 5: "roundrect"}.get(sh_val, "rect")
                        else:
                            sh = str(sh_val).lower()
                            if "circle" in sh:
                                shape = "circle"
                            elif "oval" in sh:
                                shape = "oval"
                            elif "roundrect" in sh:
                                shape = "roundrect"
                    if pad_type == "smd" and hasattr(cl0, "layer"):
                        try:
                            lname = str(kboard.get_layer_name(cl0.layer))
                            if lname:
                                layers = [lname]
                        except Exception:
                            pass

            pads.append(Pad(
                ref=ref or "P",
                pad_number=pad_num,
                net_name=net_name,
                x_mm=round(px, 4),
                y_mm=round(py, 4),
                size_x_mm=sx,
                size_y_mm=sy,
                shape=shape,
                pad_type=pad_type,
                drill_mm=drill,
                layers=layers,
            ))
        except Exception as exc:
            logger.debug("Skipping pad in IPC read: %s", exc)

    # Link pads into footprints[i].pad_indices
    for pi, p in enumerate(pads):
        if p.ref in fp_by_ref:
            fp_by_ref[p.ref].pad_indices.append(pi)

    # Determine TRUE board Edge.Cuts polygon (handles BoardRectangle, BoardSegment, BoardArc, BoardCircle, BoardPolygon!)
    import math
    from .kicad_sexpr import _chain_segments_to_polygon, _sample_arc_points

    edge_pts: List[Tuple[float, float]] = list(edge_pts_from_fps)
    edge_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = list(edge_segs_from_fps)
    direct_outline: List[Tuple[float, float]] = []

    def _is_edge_layer(shp) -> bool:
        return _layer_is_edge(getattr(shp, "layer", None))

    def _polyline_points(pl) -> List[Tuple[float, float]]:
        pts_out: List[Tuple[float, float]] = []
        if pl is None:
            return pts_out
        seq = getattr(pl, "nodes", None)
        if seq is None:
            seq = getattr(pl, "outline", None)
        if seq is None:
            try:
                seq = list(pl)
            except Exception:
                return pts_out
        for nd in seq:
            pt = getattr(nd, "point", None)
            if pt is not None and hasattr(pt, "x") and hasattr(pt, "y"):
                pts_out.append((_safe_to_mm(pt.x), _safe_to_mm(pt.y)))
        return pts_out

    try:
        for shp in kboard.get_shapes():
            if not _is_edge_layer(shp):
                continue
            tname = type(shp).__name__.lower()
            if "segment" in tname and hasattr(shp, "start") and hasattr(shp, "end"):
                p0 = (_safe_to_mm(shp.start.x), _safe_to_mm(shp.start.y))
                p1 = (_safe_to_mm(shp.end.x), _safe_to_mm(shp.end.y))
                edge_segs.append((p0, p1))
                edge_pts.extend([p0, p1])
            elif "arc" in tname and hasattr(shp, "start") and hasattr(shp, "mid") and hasattr(shp, "end"):
                pts_a = _sample_arc_points(
                    (_safe_to_mm(shp.start.x), _safe_to_mm(shp.start.y)),
                    (_safe_to_mm(shp.mid.x), _safe_to_mm(shp.mid.y)),
                    (_safe_to_mm(shp.end.x), _safe_to_mm(shp.end.y)),
                    steps=10,
                )
                for k in range(len(pts_a) - 1):
                    edge_segs.append((pts_a[k], pts_a[k + 1]))
                edge_pts.extend(pts_a)
            elif "rect" in tname and hasattr(shp, "top_left") and hasattr(shp, "bottom_right"):
                rx0 = min(_safe_to_mm(shp.top_left.x), _safe_to_mm(shp.bottom_right.x))
                ry0 = min(_safe_to_mm(shp.top_left.y), _safe_to_mm(shp.bottom_right.y))
                rx1 = max(_safe_to_mm(shp.top_left.x), _safe_to_mm(shp.bottom_right.x))
                ry1 = max(_safe_to_mm(shp.top_left.y), _safe_to_mm(shp.bottom_right.y))
                if rx1 > rx0 and ry1 > ry0:
                    direct_outline = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
                    edge_pts.extend(direct_outline)
            elif "circle" in tname and hasattr(shp, "center") and hasattr(shp, "radius_point"):
                cx_c, cy_c = _safe_to_mm(shp.center.x), _safe_to_mm(shp.center.y)
                rad = math.hypot(_safe_to_mm(shp.radius_point.x) - cx_c, _safe_to_mm(shp.radius_point.y) - cy_c)
                if rad > 1.0:
                    direct_outline = [
                        (round(cx_c + rad * math.cos(2 * math.pi * k / 32), 4),
                         round(cy_c + rad * math.sin(2 * math.pi * k / 32), 4))
                        for k in range(32)
                    ]
                    edge_pts.extend(direct_outline)
            elif "poly" in tname and hasattr(shp, "polygons"):
                for pwh in shp.polygons:
                    pts_p = _polyline_points(getattr(pwh, "outline", None))
                    if len(pts_p) >= 3:
                        direct_outline = pts_p
                        edge_pts.extend(pts_p)
                        break
            else:
                bbox = kboard.get_item_bounding_box(shp)
                if bbox is not None:
                    bx0, by0 = _safe_to_mm(bbox.pos.x), _safe_to_mm(bbox.pos.y)
                    bx1, by1 = bx0 + _safe_to_mm(bbox.size.x), by0 + _safe_to_mm(bbox.size.y)
                    edge_pts.extend([(bx0, by0), (bx1, by1)])
    except Exception as exc:
        logger.warning("Error reading Edge.Cuts shapes in IPC: %s", exc)

    has_real_outline = False
    chained = _chain_segments_to_polygon(edge_segs) if edge_segs else []
    if len(chained) >= 3:
        outline = chained
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        ox, oy = min(xs), min(ys)
        bw, bh = max(5.0, max(xs) - ox), max(5.0, max(ys) - oy)
        has_real_outline = True
    elif len(direct_outline) >= 3:
        outline = [(round(x, 4), round(y, 4)) for x, y in direct_outline]
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        ox, oy = min(xs), min(ys)
        bw, bh = max(5.0, max(xs) - ox), max(5.0, max(ys) - oy)
        has_real_outline = True
    elif edge_pts:
        xs = [p[0] for p in edge_pts]
        ys = [p[1] for p in edge_pts]
        ox, oy = min(xs), min(ys)
        bw, bh = max(5.0, max(xs) - ox), max(5.0, max(ys) - oy)
        outline = [(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)]
        has_real_outline = True
    elif pads:
        xs = [p.x_mm for p in pads]
        ys = [p.y_mm for p in pads]
        ox, oy = min(xs) - 5.0, min(ys) - 5.0
        bw, bh = max(10.0, max(xs) - min(xs) + 10.0), max(10.0, max(ys) - min(ys) + 10.0)
        outline = [(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)]
    else:
        ox, oy, bw, bh = 0.0, 0.0, 50.0, 40.0
        outline = [(0.0, 0.0), (50.0, 0.0), (50.0, 40.0), (0.0, 40.0)]

    # Existing tracks & vias
    tracks: List[Track] = []
    for kt in kboard.get_tracks():
        try:
            tracks.append(Track(
                net_name=str(kt.net.name) if kt.net else "",
                layer=str(kboard.get_layer_name(kt.layer)),
                x1_mm=_safe_to_mm(kt.start.x),
                y1_mm=_safe_to_mm(kt.start.y),
                x2_mm=_safe_to_mm(kt.end.x),
                y2_mm=_safe_to_mm(kt.end.y),
                width_mm=_safe_to_mm(kt.width),
                locked=bool(getattr(kt, "locked", False)),
            ))
        except Exception:
            continue

    vias: List[Via] = []
    for kv in kboard.get_vias():
        try:
            start_l, end_l = cu_layers[0], cu_layers[-1]
            ps = getattr(kv, "padstack", None)
            dr = getattr(ps, "drill", None) if ps is not None else None
            if dr is not None:
                try:
                    sl = getattr(dr, "start_layer", None)
                    el = getattr(dr, "end_layer", None)
                    if sl is not None:
                        sln = str(kboard.get_layer_name(sl))
                        if sln:
                            start_l = sln
                    if el is not None:
                        eln = str(kboard.get_layer_name(el))
                        if eln:
                            end_l = eln
                except Exception:
                    pass
            vias.append(Via(
                net_name=str(kv.net.name) if kv.net else "",
                x_mm=_safe_to_mm(kv.position.x),
                y_mm=_safe_to_mm(kv.position.y),
                diameter_mm=_safe_to_mm(kv.diameter),
                drill_mm=_safe_to_mm(kv.drill_diameter),
                start_layer=start_l,
                end_layer=end_l,
                locked=bool(getattr(kv, "locked", False)),
            ))
        except Exception:
            continue

    # Read BOTH board-level AND footprint-embedded rule-area / keepout zones (e.g. ESP32 antenna!)
    keepouts: List[KeepoutZone] = []

    def _parse_ipc_zone(kz, owner_ref: str = "") -> None:
        is_ra = kz.is_rule_area() if callable(getattr(kz, "is_rule_area", None)) else bool(getattr(kz, "is_rule_area", False))
        if not is_ra:
            return
        ras = getattr(kz, "rule_area_settings", None)
        outline_obj = getattr(kz, "outline", None)
        pts = _polyline_points(getattr(outline_obj, "outline", None)) if outline_obj is not None else []
        if not pts:
            return
        lyrs = []
        for lid in getattr(kz, "layers", []):
            try:
                lyrs.append(str(kboard.get_layer_name(lid)))
            except Exception:
                continue
        no_tr = bool(getattr(ras, "keepout_tracks", False)) if ras else True
        no_vi = bool(getattr(ras, "keepout_vias", False)) if ras else True
        no_pa = bool(getattr(ras, "keepout_pads", False)) if ras else True
        no_cu = bool(getattr(ras, "keepout_copper", False)) if ras else True
        no_fp = bool(getattr(ras, "keepout_footprints", False)) if ras else True
        if not any((no_tr, no_vi, no_pa, no_cu, no_fp)):
            return
        label = str(getattr(kz, "name", "") or (f"{owner_ref}_keepout" if owner_ref else "Keepout"))
        keepouts.append(KeepoutZone(
            name=label,
            layers=lyrs or ["*.Cu"],
            points_mm=pts,
            no_tracks=no_tr,
            no_vias=no_vi,
            no_pads=no_pa,
            no_copper_pour=no_cu,
            no_footprints=no_fp,
            owner_ref=owner_ref,
        ))

    try:
        for kz in kboard.get_zones():
            _parse_ipc_zone(kz)
    except Exception as exc:
        logger.debug("Skipping board keepout read: %s", exc)
    try:
        for kfp in kboard.get_footprints():
            ref = str(kfp.reference_field.text.value) if hasattr(kfp, "reference_field") else ""
            fp_def = getattr(kfp, "definition", None)
            for it in getattr(fp_def, "items", []) if fp_def else []:
                if "zone" in type(it).__name__.lower():
                    _parse_ipc_zone(it, owner_ref=ref)
    except Exception as exc:
        logger.debug("Skipping footprint keepout read: %s", exc)

    return BoardModel(
        name=str(getattr(kboard, "name", "KiCad_Board")),
        width_mm=round(bw, 3),
        height_mm=round(bh, 3),
        origin_x_mm=round(ox, 3),
        origin_y_mm=round(oy, 3),
        outline_mm=outline,
        copper_layers=cu_layers,
        nets=nets_map,
        pads=pads,
        footprints=footprints,
        tracks=tracks,
        vias=vias,
        keepouts=keepouts,
        metadata={"api": "ipc", "outline_source": "Edge.Cuts" if has_real_outline else "fallback"},
        has_real_outline=has_real_outline,
    )


def _fp_key(kfp, fallback_ref: str = "") -> str:
    fid = getattr(kfp, "id", None)
    if fid is not None:
        val = getattr(fid, "value", None)
        if val:
            return str(val)
    return fallback_ref


def _fp_ref(kfp) -> str:
    rf = getattr(kfp, "reference_field", None)
    txt = getattr(rf, "text", None) if rf is not None else None
    val = getattr(txt, "value", None) if txt is not None else None
    return str(val) if val is not None else ""


def _angle_delta_deg(target_deg: float, current_deg: float) -> float:
    return ((target_deg - current_deg) + 180.0) % 360.0 - 180.0


def _snapshot_fp_models(kfp) -> Optional[List[bytes]]:
    """Return exact serialized protobuf payloads for every 3D model on `kfp`, or None if absent."""
    fp_def = getattr(kfp, "definition", None)
    if fp_def is None or not hasattr(fp_def, "models"):
        return None
    out: List[bytes] = []
    for m in fp_def.models:
        proto = getattr(m, "proto", None)
        if proto is not None and hasattr(proto, "SerializeToString"):
            out.append(proto.SerializeToString())
        else:
            out.append(repr(m).encode("utf-8"))
    return out


def _snapshot_fp_extra_items(kfp) -> List[object]:
    """Snapshot items in `definition.items` that kipy's `orientation.setter` silently drops.

    In `kicad-python` 0.9.3, `FootprintInstance.orientation.setter` rebuilds
    `definition.items` from only `(Field, Pad, BoardText, Zone, BoardShape)`,
    deleting every `Footprint3DModel` (both library and local) and `BoardTextBox`.
    """
    fp_def = getattr(kfp, "definition", None)
    if fp_def is None or not hasattr(fp_def, "items"):
        return []
    try:
        from kipy.board_types import BoardShape, BoardText, Field as KField, Pad as KPad, Zone as KZone
        kept_types = (KField, KPad, BoardText, KZone, BoardShape)
    except Exception:
        kept_types = ()
    extras: List[object] = []
    for item in fp_def.items:
        if kept_types and isinstance(item, kept_types):
            continue
        if not kept_types and type(item).__name__ not in ("Footprint3DModel", "BoardTextBox"):
            continue
        # Clone protobuf-backed items so downstream mutation cannot corrupt the snapshot
        proto = getattr(item, "proto", None)
        if proto is not None and hasattr(proto, "SerializeToString"):
            extras.append((type(item), proto.SerializeToString()))
        else:
            extras.append((None, item))
    return extras


def _restore_missing_fp_extras(kfp, saved_extras: List[object]) -> None:
    """Re-append any 3D models or extra definition items dropped by kipy setters."""
    if not saved_extras:
        return
    fp_def = getattr(kfp, "definition", None)
    if fp_def is None or not hasattr(fp_def, "items"):
        return
    cur_items = list(fp_def.items)
    cur_sigs = set()
    for it in cur_items:
        proto = getattr(it, "proto", None)
        if proto is not None and hasattr(proto, "SerializeToString"):
            cur_sigs.add((type(it), proto.SerializeToString()))
        else:
            cur_sigs.add((None, id(it)))
    added = False
    for cls, payload in saved_extras:
        if cls is None:
            if (None, id(payload)) not in cur_sigs:
                cur_items.append(payload)
                added = True
            continue
        if (cls, payload) not in cur_sigs:
            restored = cls()
            restored._proto.ParseFromString(payload)
            cur_items.append(restored)
            cur_sigs.add((cls, payload))
            added = True
    if added:
        fp_def.items = cur_items


def _verify_models_preserved(
    kboard,
    expected_by_key: Dict[str, List[bytes]],
    ref_by_key: Dict[str, str],
) -> None:
    """Re-read footprints inside the uncommitted transaction and abort on any 3D model loss."""
    if not expected_by_key:
        return
    live_by_key: Dict[str, object] = {}
    for kfp in kboard.get_footprints():
        live_by_key[_fp_key(kfp, _fp_ref(kfp))] = kfp
    lost: List[str] = []
    for key, exp_models in expected_by_key.items():
        if not exp_models:
            continue
        live = live_by_key.get(key)
        if live is None:
            lost.append(f"{ref_by_key.get(key, key)} (missing)")
            continue
        actual = _snapshot_fp_models(live)
        if actual != exp_models:
            lost.append(f"{ref_by_key.get(key, key)} ({len(exp_models)} -> {len(actual or [])} model(s))")
    if lost:
        raise RuntimeError(
            "Aborted KiCad update to protect 3D models — dropped or modified on: "
            + ", ".join(lost)
        )


def _stage_routes(
    kboard,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
    route_mode: Optional[str] = None,
) -> Tuple[int, int]:
    from kipy.board_types import Track as KTrack, Via as KVia
    from kipy.geometry import Vector2
    from kipy.util.units import from_mm

    mode = route_mode or ("replace_unlocked" if replace_existing else "merge")
    nets_by_name = {str(n.name): n for n in kboard.get_nets()}
    if mode == "replace_all":
        existing = list(kboard.get_tracks()) + list(kboard.get_vias())
        if existing:
            kboard.remove_items(existing)
    elif mode == "replace_unlocked":
        existing = [
            item for item in (list(kboard.get_tracks()) + list(kboard.get_vias()))
            if not bool(getattr(item, "locked", False))
        ]
        if existing:
            kboard.remove_items(existing)

    to_create = []
    for tr in tracks:
        kt = KTrack()
        kt.start = Vector2.from_xy(from_mm(tr.x1_mm), from_mm(tr.y1_mm))
        kt.end = Vector2.from_xy(from_mm(tr.x2_mm), from_mm(tr.y2_mm))
        kt.width = from_mm(tr.width_mm)
        kt.layer = kboard.get_layer_by_name(tr.layer)
        if tr.net_name in nets_by_name:
            kt.net = nets_by_name[tr.net_name]
        to_create.append(kt)

    for v in vias:
        kv = KVia()
        kv.position = Vector2.from_xy(from_mm(v.x_mm), from_mm(v.y_mm))
        kv.diameter = from_mm(v.diameter_mm)
        kv.drill_diameter = from_mm(v.drill_mm)
        if v.start_layer and v.end_layer:
            ps = getattr(kv, "padstack", None)
            dr = getattr(ps, "drill", None) if ps is not None else None
            if dr is not None:
                try:
                    dr.start_layer = kboard.get_layer_by_name(v.start_layer)
                    dr.end_layer = kboard.get_layer_by_name(v.end_layer)
                except Exception:
                    pass
        if v.net_name in nets_by_name:
            kv.net = nets_by_name[v.net_name]
        to_create.append(kv)

    if to_create:
        kboard.create_items(to_create)
    return len(tracks), len(vias)


def _stage_pours(
    kboard,
    pours: List[CopperPourZone],
    replace_ohmies_pours: bool = True,
    pour_mode: Optional[str] = None,
) -> int:
    from kipy.board_types import Zone as KZone
    from kipy.geometry import PolyLine, PolyLineNode, PolygonWithHoles, Vector2
    from kipy.proto.board.board_types_pb2 import ZoneType
    from kipy.util.units import from_mm

    mode = pour_mode or ("replace_ohmies" if replace_ohmies_pours else "merge")
    nets_by_name = {str(n.name): n for n in kboard.get_nets()}
    if mode == "replace_all":
        old = list(kboard.get_zones())
        if old:
            kboard.remove_items(old)
    elif mode == "replace_ohmies":
        old = [
            z for z in kboard.get_zones()
            if str(getattr(z, "name", "")).startswith(("Ohmies_", "ViaPath_"))
        ]
        if old:
            kboard.remove_items(old)

    to_create = []
    for p in pours:
        kz = KZone()
        kz.type = ZoneType.ZT_COPPER
        kz.name = p.name
        kz.layers = [kboard.get_layer_by_name(p.layer)]
        if p.net_name in nets_by_name:
            kz.net = nets_by_name[p.net_name]
        kz.clearance = from_mm(p.clearance_mm)
        kz.min_thickness = from_mm(p.min_thickness_mm)
        kz.priority = int(p.priority)
        pl = PolyLine()
        pl.closed = True
        for x, y in p.points_mm:
            pl.append(PolyLineNode.from_point(Vector2.from_xy(from_mm(x), from_mm(y))))
        pwh = PolygonWithHoles()
        pwh.outline = pl
        kz.outline = pwh
        to_create.append(kz)

    if to_create:
        kboard.create_items(to_create)
    return len(pours)


def _stage_silkscreen(
    kboard,
    placements,
    expected_models: Dict[str, List[bytes]],
    ref_by_key: Dict[str, str],
) -> int:
    from kipy.geometry import Vector2
    from kipy.proto.common.types import enums_pb2 as common_enums
    from kipy.util.units import from_mm

    by_ref = {s.ref: s for s in placements if getattr(s, "ref", "")}
    to_update = []
    for kfp in kboard.get_footprints():
        ref = _fp_ref(kfp)
        if not ref or ref not in by_ref:
            continue
        sp = by_ref[ref]
        txt = kfp.reference_field.text
        pos_changed = (
            abs(_safe_to_mm(txt.position.x) - sp.x_mm) > 1e-4
            or abs(_safe_to_mm(txt.position.y) - sp.y_mm) > 1e-4
        )
        attrs = getattr(txt, "attributes", None)
        attr_changed = False
        if attrs is not None:
            if hasattr(attrs, "angle") and abs(_angle_delta_deg(float(sp.angle_deg), float(attrs.angle))) > 1e-3:
                attr_changed = True
            if hasattr(attrs, "size"):
                if (
                    abs(_safe_to_mm(attrs.size.x) - sp.font_size_mm) > 1e-4
                    or abs(_safe_to_mm(attrs.size.y) - sp.font_size_mm) > 1e-4
                ):
                    attr_changed = True
            if hasattr(attrs, "stroke_width") and abs(_safe_to_mm(attrs.stroke_width) - sp.thickness_mm) > 1e-4:
                attr_changed = True
            if hasattr(attrs, "horizontal_alignment") and attrs.horizontal_alignment != common_enums.HorizontalAlignment.HA_CENTER:
                attr_changed = True
            if hasattr(attrs, "vertical_alignment") and attrs.vertical_alignment != common_enums.VerticalAlignment.VA_CENTER:
                attr_changed = True
            if hasattr(attrs, "keep_upright") and not bool(attrs.keep_upright):
                attr_changed = True
        if not pos_changed and not attr_changed:
            continue

        key = _fp_key(kfp, ref)
        saved_models = _snapshot_fp_models(kfp)
        saved_extras = _snapshot_fp_extra_items(kfp)
        if saved_models is not None and key not in expected_models:
            expected_models[key] = saved_models
            ref_by_key[key] = ref

        txt.position = Vector2.from_xy(from_mm(sp.x_mm), from_mm(sp.y_mm))
        if attrs is not None:
            if hasattr(attrs, "angle"):
                # kipy TextAttributes.angle expects float degrees (NOT Angle!)
                attrs.angle = float(sp.angle_deg)
            if hasattr(attrs, "size"):
                sz = from_mm(sp.font_size_mm)
                attrs.size = Vector2.from_xy(sz, sz)
            if hasattr(attrs, "stroke_width"):
                attrs.stroke_width = from_mm(sp.thickness_mm)
            # Center-justify so KiCad renders label centered exactly at sp.(x, y)
            if hasattr(attrs, "horizontal_alignment"):
                attrs.horizontal_alignment = common_enums.HorizontalAlignment.HA_CENTER
            if hasattr(attrs, "vertical_alignment"):
                attrs.vertical_alignment = common_enums.VerticalAlignment.VA_CENTER
            if hasattr(attrs, "keep_upright"):
                attrs.keep_upright = True
        _restore_missing_fp_extras(kfp, saved_extras)
        to_update.append(kfp)

    if to_update:
        kboard.update_items(to_update)
    return len(to_update)


def _stage_placements(
    kboard,
    footprints: List[Footprint],
    expected_models: Dict[str, List[bytes]],
    ref_by_key: Dict[str, str],
) -> int:
    from kipy.geometry import Angle, Vector2
    from kipy.util.units import from_mm

    by_ref = {fp.ref: fp for fp in footprints if fp.ref and not fp.locked}
    to_update = []
    for kfp in kboard.get_footprints():
        ref = _fp_ref(kfp)
        if not ref or ref not in by_ref or bool(getattr(kfp, "locked", False)):
            continue
        target = by_ref[ref]
        cur_x = _safe_to_mm(kfp.position.x)
        cur_y = _safe_to_mm(kfp.position.y)
        pos_changed = abs(target.x_mm - cur_x) > 1e-4 or abs(target.y_mm - cur_y) > 1e-4
        has_orient = hasattr(kfp, "orientation") and hasattr(kfp.orientation, "degrees")
        rot_changed = has_orient and abs(_angle_delta_deg(target.angle_deg, float(kfp.orientation.degrees))) > 1e-3
        if not pos_changed and not rot_changed:
            continue

        key = _fp_key(kfp, ref)
        saved_models = _snapshot_fp_models(kfp)
        saved_extras = _snapshot_fp_extra_items(kfp)
        if saved_models is not None and key not in expected_models:
            expected_models[key] = saved_models
            ref_by_key[key] = ref

        if pos_changed:
            kfp.position = Vector2.from_xy(from_mm(target.x_mm), from_mm(target.y_mm))
        if rot_changed:
            kfp.orientation = Angle.from_degrees(target.angle_deg)
        # kipy 0.9.3 orientation.setter drops Footprint3DModel & BoardTextBox from definition.items
        _restore_missing_fp_extras(kfp, saved_extras)
        to_update.append(kfp)

    if to_update:
        kboard.update_items(to_update)
    return len(to_update)


def apply_routes_via_ipc(
    kboard,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
    route_mode: Optional[str] = None,
) -> Tuple[int, int]:
    """Commit routed tracks and vias into a live KiCad 10 board in one atomic undo step."""
    commit = kboard.begin_commit()
    try:
        counts = _stage_routes(kboard, tracks, vias, replace_existing=replace_existing, route_mode=route_mode)
        kboard.push_commit(commit, "Ohmies GPU Autoroute")
    except Exception:
        kboard.drop_commit(commit)
        raise
    try:
        if kboard.get_zones():
            kboard.refill_zones()
    except Exception:
        pass
    return counts


def apply_copper_pours_via_ipc(
    kboard,
    pours: List[CopperPourZone],
    replace_ohmies_pours: bool = True,
    pour_mode: Optional[str] = None,
) -> int:
    """Create and refill GND/Power copper pour zones live in KiCad 10."""
    commit = kboard.begin_commit()
    try:
        count = _stage_pours(kboard, pours, replace_ohmies_pours=replace_ohmies_pours, pour_mode=pour_mode)
        kboard.push_commit(commit, "Ohmies Copper Pour")
    except Exception:
        kboard.drop_commit(commit)
        raise
    try:
        kboard.refill_zones()
    except Exception:
        pass
    return count


def apply_silkscreen_via_ipc(kboard, placements) -> int:
    """Move/rotate/center/size footprint Reference silkscreen labels live in KiCad 10."""
    commit = kboard.begin_commit()
    expected_models: Dict[str, List[bytes]] = {}
    ref_by_key: Dict[str, str] = {}
    try:
        count = _stage_silkscreen(kboard, placements, expected_models, ref_by_key)
        if not count:
            kboard.drop_commit(commit)
            return 0
        _verify_models_preserved(kboard, expected_models, ref_by_key)
        kboard.push_commit(commit, "Ohmies Silkscreen")
        return count
    except Exception:
        kboard.drop_commit(commit)
        raise


def apply_placements_via_ipc(kboard, footprints: List[Footprint]) -> int:
    """Apply footprint positions/orientations live in KiCad 10 inside one Undo step."""
    commit = kboard.begin_commit()
    expected_models: Dict[str, List[bytes]] = {}
    ref_by_key: Dict[str, str] = {}
    try:
        count = _stage_placements(kboard, footprints, expected_models, ref_by_key)
        if not count:
            kboard.drop_commit(commit)
            return 0
        _verify_models_preserved(kboard, expected_models, ref_by_key)
        kboard.push_commit(commit, "Ohmies Auto-Place")
        return count
    except Exception:
        kboard.drop_commit(commit)
        raise


def apply_all_via_ipc(
    kboard,
    *,
    footprints: Optional[List[Footprint]] = None,
    tracks: Optional[List[Track]] = None,
    vias: Optional[List[Via]] = None,
    pours: Optional[List[CopperPourZone]] = None,
    silk_placements=None,
    replace_existing_routes: bool = True,
    replace_ohmies_pours: bool = True,
    route_mode: Optional[str] = None,
    pour_mode: Optional[str] = None,
) -> Dict[str, int]:
    """Commit every dirty stage in ONE atomic KiCad undo transaction, verifying 3D models survive."""
    commit = kboard.begin_commit()
    expected_models: Dict[str, List[bytes]] = {}
    ref_by_key: Dict[str, str] = {}
    summary = {"footprints": 0, "tracks": 0, "vias": 0, "pours": 0, "silk": 0}
    try:
        if footprints is not None:
            summary["footprints"] = _stage_placements(kboard, footprints, expected_models, ref_by_key)
        if tracks is not None or vias is not None:
            nt, nv = _stage_routes(
                kboard, tracks or [], vias or [],
                replace_existing=replace_existing_routes,
                route_mode=route_mode,
            )
            summary["tracks"] = nt
            summary["vias"] = nv
        if pours is not None:
            summary["pours"] = _stage_pours(
                kboard, pours,
                replace_ohmies_pours=replace_ohmies_pours,
                pour_mode=pour_mode,
            )
        if silk_placements is not None:
            summary["silk"] = _stage_silkscreen(kboard, silk_placements, expected_models, ref_by_key)
        _verify_models_preserved(kboard, expected_models, ref_by_key)
        kboard.push_commit(commit, "Ohmies Apply")
    except Exception:
        kboard.drop_commit(commit)
        raise
    try:
        if pours is not None or kboard.get_zones():
            kboard.refill_zones()
    except Exception:
        pass
    return summary
