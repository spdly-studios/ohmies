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
    """Convert a live `kipy.board.Board` into ViaPath's decoupled `BoardModel`."""
    cu_layers = _read_board_layer_names(kboard)

    nets_map: Dict[str, int] = {}
    for net in kboard.get_nets():
        try:
            nets_map[str(net.name)] = int(net.code)
        except Exception:
            continue

    pads: List[Pad] = []
    footprints: List[Footprint] = []
    pad_ref_map: Dict[str, str] = {}
    fp_by_ref: Dict[str, Footprint] = {}
    try:
        for fp in kboard.get_footprints():
            ref = str(fp.reference_field.text.value) if hasattr(fp, "reference_field") else ""
            val = str(fp.value_field.text.value) if hasattr(fp, "value_field") else ""
            fx = _safe_to_mm(fp.position.x)
            fy = _safe_to_mm(fp.position.y)
            frot = float(fp.orientation.degrees) if hasattr(fp, "orientation") and hasattr(fp.orientation, "degrees") else 0.0
            fmodel = Footprint(ref=ref, value=val, x_mm=round(fx, 4), y_mm=round(fy, 4), angle_deg=frot)
            # Read exact real KiCad footprint courtyard / graphics bounding box (not just Pin 1!)
            try:
                crtyd_pts: List[Tuple[float, float]] = []
                f_crtyd = kboard.get_layer_by_name("F.CrtYd")
                b_crtyd = kboard.get_layer_by_name("B.CrtYd")
                fp_def = getattr(fp, "definition", None)
                if fp_def is not None and hasattr(fp_def, "items"):
                    pass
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
                        fmodel.has_real_courtyard = True
            except Exception:
                try:
                    bbox = kboard.get_item_bounding_box(fp)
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
                            fmodel.has_real_courtyard = True
                except Exception:
                    pass
            footprints.append(fmodel)
            if ref:
                fp_by_ref[ref] = fmodel
            if hasattr(fp, "definition") and hasattr(fp.definition, "pads"):
                for p in fp.definition.pads:
                    if hasattr(p, "id"):
                        pad_ref_map[str(p.id.value)] = ref
    except Exception:
        pass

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

    # Determine board bounds from Edge.Cuts shapes or pad extents
    edge_pts: List[Tuple[float, float]] = []
    try:
        edge_layer_id = kboard.get_layer_by_name("Edge.Cuts")
        for shp in kboard.get_shapes():
            if getattr(shp, "layer", None) == edge_layer_id:
                bbox = kboard.get_item_bounding_box(shp)
                if bbox is not None:
                    edge_pts.append((_safe_to_mm(bbox.pos.x), _safe_to_mm(bbox.pos.y)))
                    edge_pts.append((_safe_to_mm(bbox.pos.x + bbox.size.x), _safe_to_mm(bbox.pos.y + bbox.size.y)))
    except Exception:
        pass

    if not edge_pts and pads:
        xs = [p.x_mm for p in pads]
        ys = [p.y_mm for p in pads]
        ox, oy = min(xs) - 5.0, min(ys) - 5.0
        bw, bh = max(10.0, max(xs) - min(xs) + 10.0), max(10.0, max(ys) - min(ys) + 10.0)
    elif edge_pts:
        xs = [p[0] for p in edge_pts]
        ys = [p[1] for p in edge_pts]
        ox, oy = min(xs), min(ys)
        bw, bh = max(5.0, max(xs) - ox), max(5.0, max(ys) - oy)
    else:
        ox, oy, bw, bh = 0.0, 0.0, 50.0, 40.0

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
            ))
        except Exception:
            continue

    vias: List[Via] = []
    for kv in kboard.get_vias():
        try:
            vias.append(Via(
                net_name=str(kv.net.name) if kv.net else "",
                x_mm=_safe_to_mm(kv.position.x),
                y_mm=_safe_to_mm(kv.position.y),
                diameter_mm=_safe_to_mm(kv.diameter),
                drill_mm=_safe_to_mm(kv.drill_diameter),
                start_layer=cu_layers[0],
                end_layer=cu_layers[-1],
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
        pts: List[Tuple[float, float]] = []
        outline = getattr(kz, "outline", None)
        if outline is not None and hasattr(outline, "outline"):
            for node in outline.outline:
                if hasattr(node, "point"):
                    pts.append((_safe_to_mm(node.point.x), _safe_to_mm(node.point.y)))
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
        outline_mm=[(ox, oy), (ox + bw, oy), (ox + bw, oy + bh), (ox, oy + bh)],
        copper_layers=cu_layers,
        nets=nets_map,
        pads=pads,
        footprints=footprints,
        tracks=tracks,
        vias=vias,
        keepouts=keepouts,
        metadata={"api": "ipc"},
    )


def apply_routes_via_ipc(
    kboard,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
) -> Tuple[int, int]:
    """Commit routed tracks and vias into a live KiCad 10 board in one atomic undo step."""
    from kipy.board_types import Track as KTrack, Via as KVia
    from kipy.geometry import Vector2
    from kipy.util.units import from_mm

    nets_by_name = {str(n.name): n for n in kboard.get_nets()}
    commit = kboard.begin_commit()
    try:
        if replace_existing:
            existing = list(kboard.get_tracks()) + list(kboard.get_vias())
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
            if v.net_name in nets_by_name:
                kv.net = nets_by_name[v.net_name]
            to_create.append(kv)

        if to_create:
            kboard.create_items(to_create)

        kboard.push_commit(commit, "ViaPath GPU Autoroute")
        try:
            if kboard.get_zones():
                kboard.refill_zones()
        except Exception:
            pass
        return len(tracks), len(vias)
    except Exception:
        kboard.drop_commit(commit)
        raise


def apply_copper_pours_via_ipc(kboard, pours: List[CopperPourZone], replace_viapath_pours: bool = True) -> int:
    """Create and refill GND/Power copper pour zones live in KiCad 10."""
    from kipy.board_types import Zone as KZone
    from kipy.geometry import PolyLine, PolyLineNode, PolygonWithHoles, Vector2
    from kipy.proto.board.board_types_pb2 import ZoneType
    from kipy.util.units import from_mm

    nets_by_name = {str(n.name): n for n in kboard.get_nets()}
    commit = kboard.begin_commit()
    try:
        if replace_viapath_pours:
            old = [z for z in kboard.get_zones() if str(getattr(z, "name", "")).startswith("ViaPath_")]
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
        kboard.push_commit(commit, "ViaPath Copper Pour")
    except Exception:
        kboard.drop_commit(commit)
        raise

    try:
        kboard.refill_zones()
    except Exception:
        pass
    return len(pours)


def apply_silkscreen_via_ipc(kboard, placements) -> int:
    """Move/rotate/size footprint Reference silkscreen labels live in KiCad 10."""
    from kipy.geometry import Angle, Vector2
    from kipy.util.units import from_mm

    by_ref = {s.ref: s for s in placements}
    to_update = []
    for kfp in kboard.get_footprints():
        ref = str(kfp.reference_field.text.value) if hasattr(kfp, "reference_field") else ""
        if ref not in by_ref:
            continue
        sp = by_ref[ref]
        txt = kfp.reference_field.text
        txt.position = Vector2.from_xy(from_mm(sp.x_mm), from_mm(sp.y_mm))
        if hasattr(txt, "attributes"):
            if hasattr(txt.attributes, "angle"):
                txt.attributes.angle = Angle.from_degrees(sp.angle_deg)
            if hasattr(txt.attributes, "size"):
                sz = from_mm(sp.font_size_mm)
                txt.attributes.size = Vector2.from_xy(sz, sz)
            if hasattr(txt.attributes, "stroke_width"):
                txt.attributes.stroke_width = from_mm(sp.thickness_mm)
        to_update.append(kfp)

    if not to_update:
        return 0
    commit = kboard.begin_commit()
    try:
        kboard.update_items(to_update)
        kboard.push_commit(commit, "ViaPath Silkscreen")
        return len(to_update)
    except Exception:
        kboard.drop_commit(commit)
        raise


def apply_placements_via_ipc(kboard, footprints: List[Footprint]) -> int:
    """Apply footprint positions/orientations live in KiCad 10 inside one Undo step."""
    from kipy.geometry import Angle, Vector2
    from kipy.util.units import from_mm

    by_ref = {fp.ref: fp for fp in footprints if not fp.locked}
    to_update = []
    for kfp in kboard.get_footprints():
        ref = str(kfp.reference_field.text.value) if hasattr(kfp, "reference_field") else ""
        if ref not in by_ref:
            continue
        target = by_ref[ref]
        kfp.position = Vector2.from_xy(from_mm(target.x_mm), from_mm(target.y_mm))
        if hasattr(kfp, "orientation"):
            kfp.orientation = Angle.from_degrees(target.angle_deg)
        to_update.append(kfp)

    if not to_update:
        return 0
    commit = kboard.begin_commit()
    try:
        kboard.update_items(to_update)
        kboard.push_commit(commit, "ViaPath Auto-Place")
        return len(to_update)
    except Exception:
        kboard.drop_commit(commit)
        raise
