# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: GPL-3.0-or-later
# GPL because it imports pcbnew, the KiCad module, which is GPL-3.0-or-later code.

"""Legacy KiCad 10 SWIG ActionPlugin adapter (`pcbnew`)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Tuple

from .models import BoardModel, CopperPourZone, Footprint, KeepoutZone, Pad, Track, Via

logger = logging.getLogger(__name__)


def _read_copper_layers(pboard) -> List[str]:
    import pcbnew

    count = int(pboard.GetCopperLayerCount())
    if count <= 1:
        return ["F.Cu"]
    if count == 2:
        return ["F.Cu", "B.Cu"]
    if count == 3:
        return ["F.Cu", "In1.Cu", "B.Cu"]
    return ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]


def read_board_via_swig(pboard) -> BoardModel:
    """Read a KiCad 10 `pcbnew.BOARD` into Ohmies's `BoardModel`."""
    import pcbnew

    cu_layers = _read_copper_layers(pboard)
    to_mm = pcbnew.ToMM

    nets_map = {}
    for code, netinfo in pboard.GetNetsByNetcode().items():
        nets_map[str(netinfo.GetNetname())] = int(code)

    pads: List[Pad] = []
    footprints: List[Footprint] = []
    for fp in pboard.GetFootprints():
        ref = str(fp.GetReference())
        val = str(fp.GetValue())
        fpos = fp.GetPosition()
        fx = float(to_mm(fpos.x))
        fy = float(to_mm(fpos.y))
        fp_indices: List[int] = []
        # Prefer exact KiCad courtyard bbox (F.CrtYd / B.CrtYd), fallback to body bbox without text
        c_min_x = c_min_y = c_max_x = c_max_y = None
        has_crtyd = False
        try:
            b = None
            for cname in ("F.CrtYd", "B.CrtYd"):
                lid = pboard.GetLayerID(cname)
                cb = fp.GetLayerBoundingBox(lid)
                if cb.GetWidth() > 0 and cb.GetHeight() > 0:
                    b = cb if b is None else (b.Merge(cb) or b)
            if b is None:
                b = fp.GetBoundingBox(False, False)
            if b is not None and b.GetWidth() > 0 and b.GetHeight() > 0:
                bx0, by0 = float(to_mm(b.GetX())), float(to_mm(b.GetY()))
                bx1, by1 = bx0 + float(to_mm(b.GetWidth())), by0 + float(to_mm(b.GetHeight()))
                c_min_x, c_min_y = round(bx0 - fx, 4), round(by0 - fy, 4)
                c_max_x, c_max_y = round(bx1 - fx, 4), round(by1 - fy, 4)
                has_crtyd = True
        except Exception:
            pass
        for kp in fp.Pads():
            pos = kp.GetPosition()
            sz = kp.GetSize()
            drill_sz = kp.GetDrillSize()
            attr = kp.GetAttribute()
            if attr == pcbnew.PAD_ATTRIB_PTH:
                ptype = "thru_hole"
                layers = ["*.Cu"]
            elif attr == pcbnew.PAD_ATTRIB_NPTH:
                ptype = "np_thru_hole"
                layers = ["*.Cu"]
            else:
                ptype = "smd"
                ls = kp.GetLayerSet()
                layers = [pboard.GetLayerName(lid) for lid in ls.CuStack()] or [cu_layers[0]]

            sh = kp.GetShape()
            if sh == pcbnew.PAD_SHAPE_CIRCLE:
                shape = "circle"
            elif sh == pcbnew.PAD_SHAPE_OVAL:
                shape = "oval"
            elif sh == pcbnew.PAD_SHAPE_ROUNDRECT:
                shape = "roundrect"
            else:
                shape = "rect"

            fp_indices.append(len(pads))
            pads.append(Pad(
                ref=ref,
                pad_number=str(kp.GetNumber()),
                net_name=str(kp.GetNetname()),
                x_mm=round(float(to_mm(pos.x)), 4),
                y_mm=round(float(to_mm(pos.y)), 4),
                size_x_mm=float(to_mm(sz.x)),
                size_y_mm=float(to_mm(sz.y)),
                shape=shape,
                pad_type=ptype,
                drill_mm=float(to_mm(drill_sz.x)) if drill_sz.x > 0 else 0.0,
                layers=layers,
                angle_deg=float(kp.GetOrientationDegrees()),
            ))
        lib_id = ""
        descr = ""
        tags = ""
        try:
            lib_id = str(fp.GetFPIDAsString())
        except Exception:
            pass
        try:
            descr = str(fp.GetLibDescription())
        except Exception:
            pass
        try:
            tags = str(fp.GetKeywords())
        except Exception:
            pass

        footprints.append(Footprint(
            ref=ref,
            value=val,
            x_mm=round(fx, 4),
            y_mm=round(fy, 4),
            angle_deg=float(fp.GetOrientationDegrees()),
            locked=bool(fp.IsLocked()) if hasattr(fp, "IsLocked") else False,
            width_mm=round((c_max_x - c_min_x), 3) if has_crtyd else 4.0,
            height_mm=round((c_max_y - c_min_y), 3) if has_crtyd else 4.0,
            crtyd_min_x_mm=c_min_x,
            crtyd_min_y_mm=c_min_y,
            crtyd_max_x_mm=c_max_x,
            crtyd_max_y_mm=c_max_y,
            has_real_courtyard=has_crtyd,
            pad_indices=fp_indices,
            lib_id=lib_id,
            descr=descr,
            tags=tags,
        ))

    # Board outline bbox
    bbox = pboard.GetBoardEdgesBoundingBox()
    if bbox.GetWidth() > 0 and bbox.GetHeight() > 0:
        ox = float(to_mm(bbox.GetX()))
        oy = float(to_mm(bbox.GetY()))
        bw = float(to_mm(bbox.GetWidth()))
        bh = float(to_mm(bbox.GetHeight()))
    elif pads:
        xs = [p.x_mm for p in pads]
        ys = [p.y_mm for p in pads]
        ox, oy = min(xs) - 5.0, min(ys) - 5.0
        bw, bh = max(10.0, max(xs) - min(xs) + 10.0), max(10.0, max(ys) - min(ys) + 10.0)
    else:
        ox, oy, bw, bh = 0.0, 0.0, 50.0, 40.0

    tracks: List[Track] = []
    vias: List[Via] = []
    for item in pboard.GetTracks():
        if isinstance(item, pcbnew.PCB_VIA):
            pos = item.GetPosition()
            start_l, end_l = cu_layers[0], cu_layers[-1]
            try:
                tl = pboard.GetLayerName(item.TopLayer())
                bl = pboard.GetLayerName(item.BottomLayer())
                if tl:
                    start_l = str(tl)
                if bl:
                    end_l = str(bl)
            except Exception:
                pass
            vias.append(Via(
                net_name=str(item.GetNetname()),
                x_mm=float(to_mm(pos.x)),
                y_mm=float(to_mm(pos.y)),
                diameter_mm=float(to_mm(item.GetWidth())),
                drill_mm=float(to_mm(item.GetDrill())),
                start_layer=start_l,
                end_layer=end_l,
                locked=bool(item.IsLocked()) if hasattr(item, "IsLocked") else False,
            ))
        else:
            s = item.GetStart()
            e = item.GetEnd()
            tracks.append(Track(
                net_name=str(item.GetNetname()),
                layer=str(pboard.GetLayerName(item.GetLayer())),
                x1_mm=float(to_mm(s.x)),
                y1_mm=float(to_mm(s.y)),
                x2_mm=float(to_mm(e.x)),
                y2_mm=float(to_mm(e.y)),
                width_mm=float(to_mm(item.GetWidth())),
                locked=bool(item.IsLocked()) if hasattr(item, "IsLocked") else False,
            ))

    # Read keepout / rule-area zones
    keepouts: List[KeepoutZone] = []
    try:
        for z in pboard.Zones():
            if not z.GetIsRuleArea():
                continue
            ls = z.GetLayerSet()
            lyrs = [pboard.GetLayerName(lid) for lid in ls.CuStack()]
            ol = z.Outline()
            pts = []
            if ol.OutlineCount() > 0:
                chain = ol.Outline(0)
                for idx in range(chain.PointCount()):
                    pt = chain.CPoint(idx)
                    pts.append((float(to_mm(pt.x)), float(to_mm(pt.y))))
            if pts:
                keepouts.append(KeepoutZone(
                    name=str(z.GetZoneName() or "Keepout"),
                    layers=lyrs or ["*.Cu"],
                    points_mm=pts,
                    no_tracks=bool(z.GetDoNotAllowTracks()),
                    no_vias=bool(z.GetDoNotAllowVias()),
                    no_pads=bool(z.GetDoNotAllowPads()),
                    no_copper_pour=bool(z.GetDoNotAllowCopperPour()),
                    no_footprints=bool(z.GetDoNotAllowFootprints()),
                ))
    except Exception:
        pass

    fname = str(pboard.GetFileName()) if pboard.GetFileName() else ""
    name = Path(fname).stem if fname else "KiCad_Board"
    return BoardModel(
        name=name,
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
        source_path=fname or None,
        metadata={"api": "swig"},
    )


def apply_routes_via_swig(
    pboard,
    tracks: List[Track],
    vias: List[Via],
    replace_existing: bool = True,
    route_mode: str | None = None,
) -> Tuple[int, int]:
    """Apply routed tracks and vias back to `pcbnew.BOARD` and refresh view."""
    import pcbnew

    from_mm = pcbnew.FromMM
    mode = route_mode or ("replace_unlocked" if replace_existing else "merge")

    if mode in ("replace_unlocked", "replace_all"):
        for item in list(pboard.GetTracks()):
            if mode == "replace_unlocked" and hasattr(item, "IsLocked") and item.IsLocked():
                continue
            pboard.Remove(item)

    net_codes = {str(ni.GetNetname()): int(c) for c, ni in pboard.GetNetsByNetcode().items()}

    for tr in tracks:
        seg = pcbnew.PCB_TRACK(pboard)
        seg.SetStart(pcbnew.VECTOR2I(from_mm(tr.x1_mm), from_mm(tr.y1_mm)))
        seg.SetEnd(pcbnew.VECTOR2I(from_mm(tr.x2_mm), from_mm(tr.y2_mm)))
        seg.SetWidth(from_mm(tr.width_mm))
        seg.SetLayer(pboard.GetLayerID(tr.layer))
        if tr.net_name in net_codes:
            seg.SetNetCode(net_codes[tr.net_name])
        pboard.Add(seg)

    for v in vias:
        kv = pcbnew.PCB_VIA(pboard)
        kv.SetPosition(pcbnew.VECTOR2I(from_mm(v.x_mm), from_mm(v.y_mm)))
        kv.SetWidth(from_mm(v.diameter_mm))
        kv.SetDrill(from_mm(v.drill_mm))
        kv.SetViaType(pcbnew.VIATYPE_THROUGH)
        kv.SetLayerPair(pboard.GetLayerID(v.start_layer), pboard.GetLayerID(v.end_layer))
        if v.net_name in net_codes:
            kv.SetNetCode(net_codes[v.net_name])
        pboard.Add(kv)

    pcbnew.Refresh()
    return len(tracks), len(vias)


def apply_copper_pours_via_swig(pboard, pours: List[CopperPourZone], pour_mode: str | None = None) -> int:
    """Create and fill GND/Power copper pour zones in legacy SWIG."""
    import pcbnew

    mode = pour_mode or "replace_ohmies"
    net_codes = {str(ni.GetNetname()): int(c) for c, ni in pboard.GetNetsByNetcode().items()}
    if mode == "replace_all":
        for old_z in list(pboard.Zones()):
            pboard.Remove(old_z)
    elif mode == "replace_ohmies":
        for old_z in list(pboard.Zones()):
            if str(old_z.GetZoneName()).startswith(("Ohmies_", "ViaPath_")):
                pboard.Remove(old_z)

    for p in pours:
        z = pcbnew.ZONE(pboard)
        z.SetZoneName(p.name)
        z.SetLayer(pboard.GetLayerID(p.layer))
        if p.net_name in net_codes:
            z.SetNetCode(net_codes[p.net_name])
        z.SetLocalClearance(pcbnew.FromMM(p.clearance_mm))
        z.SetMinThickness(pcbnew.FromMM(p.min_thickness_mm))
        z.SetAssignedPriority(p.priority)
        ol = z.Outline()
        ol.NewOutline()
        for x, y in p.points_mm:
            ol.Append(pcbnew.FromMM(x), pcbnew.FromMM(y))
        pboard.Add(z)

    filler = pcbnew.ZONE_FILLER(pboard)
    filler.Fill(pboard.Zones())
    pcbnew.Refresh()
    return len(pours)


def apply_silkscreen_via_swig(pboard, placements) -> int:
    """Move/rotate/size footprint Reference silkscreen labels in legacy SWIG."""
    import pcbnew

    by_ref = {s.ref: s for s in placements}
    count = 0
    for kfp in pboard.GetFootprints():
        ref = str(kfp.GetReference())
        if ref not in by_ref:
            continue
        sp = by_ref[ref]
        rf = kfp.Reference()
        rf.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(sp.x_mm), pcbnew.FromMM(sp.y_mm)))
        rf.SetTextAngleDegrees(sp.angle_deg)
        rf.SetTextSize(pcbnew.VECTOR2I(pcbnew.FromMM(sp.font_size_mm), pcbnew.FromMM(sp.font_size_mm)))
        rf.SetTextThickness(pcbnew.FromMM(sp.thickness_mm))
        count += 1
    pcbnew.Refresh()
    return count


def apply_placements_via_swig(pboard, footprints: List[Footprint]) -> int:
    """Apply footprint positions/orientations to `pcbnew.BOARD`."""
    import pcbnew

    by_ref = {fp.ref: fp for fp in footprints if not fp.locked}
    count = 0
    for kfp in pboard.GetFootprints():
        ref = str(kfp.GetReference())
        if ref not in by_ref:
            continue
        target = by_ref[ref]
        kfp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(target.x_mm), pcbnew.FromMM(target.y_mm)))
        kfp.SetOrientationDegrees(target.angle_deg)
        count += 1
    pcbnew.Refresh()
    return count


def register_action_plugin() -> None:
    """Register Ohmies as a legacy KiCad 10 SWIG ActionPlugin.

    Safely skips registration when imported outside a live KiCad PCB Editor
    session so wxWidgets never raises `assert "PgmOrNull()" failed`.
    """
    try:
        import sys
        import pcbnew
        import wx
    except ImportError:
        return

    # Only register inside KiCad's active GUI process (never during standalone
    # python.exe imports, IPC plugin runs, or pytest where PgmOrNull() is NULL).
    app = wx.GetApp()
    if app is None:
        return
    host = f"{Path(sys.executable).name} {app.GetAppName()}".lower()
    if "kicad" not in host and "pcbnew" not in host:
        return

    class OhmiesActionPlugin(pcbnew.ActionPlugin):
        def defaults(self):
            self.name = "Ohmies"
            self.category = "Routing"
            self.description = "Ohmies — Resistance is Futile"
            self.show_toolbar_button = True
            icon_path = Path(__file__).resolve().parent.parent / "resources" / "ohmies_icon.png"
            if icon_path.exists():
                self.icon_file_name = str(icon_path)

        def Run(self):
            import wx
            from .ui.main_dialog import OhmiesDialog

            pboard = pcbnew.GetBoard()
            board_model = read_board_via_swig(pboard)

            def on_apply(tracks, vias, route_mode="replace_unlocked"):
                return apply_routes_via_swig(pboard, tracks, vias, route_mode=route_mode)

            def on_place(footprints):
                return apply_placements_via_swig(pboard, footprints)

            def on_silk(placements):
                return apply_silkscreen_via_swig(pboard, placements)

            def on_pour(pours, pour_mode="replace_ohmies"):
                return apply_copper_pours_via_swig(pboard, pours, pour_mode=pour_mode)

            parent = wx.GetTopLevelWindows()[0] if wx.GetTopLevelWindows() else None
            dlg = OhmiesDialog(
                parent,
                board=board_model,
                apply_callback=on_apply,
                place_callback=on_place,
                silk_callback=on_silk,
                pour_callback=on_pour,
                mode_label="SWIG",
            )
            dlg.ShowModal()
            dlg.Destroy()

    class Ohmies3DActionPlugin(pcbnew.ActionPlugin):
        def defaults(self):
            self.name = "Ohmies 3D RT"
            self.category = "3D Viewer"
            self.description = "Ohmies 3D RT — Progressive GPU Path-Traced 3D PCB Viewer"
            self.show_toolbar_button = True
            icon_path = Path(__file__).resolve().parent.parent / "resources" / "ohmies_3d_icon.png"
            if icon_path.exists():
                self.icon_file_name = str(icon_path)

        def Run(self):
            import wx
            from .ui.viewer3d_window import Ohmies3DWindow

            pboard = pcbnew.GetBoard()
            fname = str(pboard.GetFileName()) if pboard.GetFileName() else None
            board_model = read_board_via_swig(pboard)

            def reload_swig():
                pb = pcbnew.GetBoard()
                fn = str(pb.GetFileName()) if pb.GetFileName() else None
                return (Path(fn) if fn else None), read_board_via_swig(pb)

            parent = wx.GetTopLevelWindows()[0] if wx.GetTopLevelWindows() else None
            win = Ohmies3DWindow(parent, board_path=fname, board_model=board_model, reload_callback=reload_swig)
            win.Show()

    OhmiesActionPlugin().register()
    Ohmies3DActionPlugin().register()
