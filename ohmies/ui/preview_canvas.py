# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""High-performance flicker-free 2D PCB preview canvas for Ohmies."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Set, Tuple

import wx

from ..copper_pour import _inset_polygon
from ..design_rules_db import get_wire_profile
from ..models import BoardModel, Pad
from .theme import BG_CANVAS, friendly_layer_name, ui_font

LAYER_ALPHA: Dict[str, int] = {
    "F.Cu": 245,
    "In1.Cu": 195,
    "In2.Cu": 195,
    "B.Cu": 190,
}


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _mst_edges(pads: List[Pad]) -> List[Tuple[Pad, Pad]]:
    if len(pads) < 2:
        return []
    in_tree = [pads[0]]
    rem = list(pads[1:])
    edges: List[Tuple[Pad, Pad]] = []
    while rem:
        bi = 0
        bd = 1e18
        ba = in_tree[0]
        for i, c in enumerate(rem):
            for s in in_tree:
                d = math.hypot(c.x_mm - s.x_mm, c.y_mm - s.y_mm)
                if d < bd:
                    bd = d
                    bi = i
                    ba = s
        edges.append((ba, rem[bi]))
        in_tree.append(rem.pop(bi))
    return edges


class BoardPreviewCanvas(wx.Panel):
    """Zoomable/pannable PCB canvas with true Edge.Cuts polygon, JLC safe zone,
    courtyard warning highlights, Pin-1 dots, MST ratsnest, and hover inspection.
    """

    def __init__(
        self,
        parent: wx.Window,
        board: Optional[BoardModel] = None,
        hover_callback: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(parent, style=wx.FULL_REPAINT_ON_RESIZE | wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_CANVAS)
        self.SetMinSize((320, 200))

        self.board: Optional[BoardModel] = board
        self.hover_callback = hover_callback
        self.visible_layers: Set[str] = {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}
        self.show_ratsnest = True
        self.show_pads = True
        self.show_labels = True
        self.show_courtyards = True
        self.show_jlc_safe = True
        self.jlc_edge_mm = 0.50
        self.silkscreen_placements = []
        self.outside_refs: Set[str] = set()
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._needs_fit = True
        self._auto_fit = True
        self._dragging = False
        self._last_pos = wx.Point(0, 0)
        self._hovered_net: Optional[str] = None
        self._last_hover_msg = ""

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOUSEWHEEL, self._on_wheel)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)
        self.Bind(wx.EVT_MIDDLE_DOWN, self._on_down)
        self.Bind(wx.EVT_MIDDLE_UP, self._on_up)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEFT_DCLICK, lambda e: self.zoom_fit())
        self.Bind(wx.EVT_SIZE, self._on_size)
        self.Bind(wx.EVT_SHOW, self._on_show)

        if board is not None:
            self.set_board(board)

    def _on_size(self, evt: wx.SizeEvent) -> None:
        w, h = self.GetClientSize()
        if (self._needs_fit or self._auto_fit) and w >= 60 and h >= 60:
            self._apply_fit(w, h)
        self.Refresh(False)
        evt.Skip()

    def _on_show(self, evt: wx.ShowEvent) -> None:
        if evt.IsShown():
            w, h = self.GetClientSize()
            if w >= 60 and h >= 60:
                self._apply_fit(w, h)
            else:
                self._needs_fit = True
            self.Refresh(False)
        evt.Skip()

    def set_board(self, board: BoardModel) -> None:
        self.board = board
        self.visible_layers = set(board.copper_layers) | {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}
        self._hovered_net = None
        self._refresh_outside_refs()
        w, h = self.GetClientSize()
        if w >= 60 and h >= 60:
            self._apply_fit(w, h)
        else:
            self._needs_fit = True
        self.Refresh(False)

    def _refresh_outside_refs(self) -> None:
        self.outside_refs.clear()
        if not self.board:
            return
        for fp in self.board.footprints:
            if fp.role == "mounting_hole":
                continue
            bx0, by0, bx1, by1 = fp.world_bbox()
            if not self.board.is_bbox_inside_outline(bx0, by0, bx1, by1, margin_mm=0.30):
                self.outside_refs.add(fp.ref)

    def set_layer_visible(self, layer_name: str, visible: bool) -> None:
        if visible:
            self.visible_layers.add(layer_name)
        else:
            self.visible_layers.discard(layer_name)
        self.Refresh(False)

    def set_ratsnest_visible(self, visible: bool) -> None:
        self.show_ratsnest = visible
        self.Refresh(False)

    def set_labels_visible(self, visible: bool) -> None:
        self.show_labels = visible
        self.Refresh(False)

    def set_courtyards_visible(self, visible: bool) -> None:
        self.show_courtyards = visible
        self.Refresh(False)

    def set_jlc_safe_visible(self, visible: bool) -> None:
        self.show_jlc_safe = visible
        self.Refresh(False)

    def set_silkscreen_placements(self, placements) -> None:
        self.silkscreen_placements = list(placements) if placements else []
        self.Refresh(False)

    def _content_bounds(self) -> Tuple[float, float, float, float]:
        """Include both Edge.Cuts AND any out-of-bounds footprints so nothing is hidden offscreen!"""
        assert self.board is not None
        x0, y0, x1, y1 = self.board.bounds()
        for fp in self.board.footprints:
            bx0, by0, bx1, by1 = fp.world_bbox()
            x0, y0 = min(x0, bx0), min(y0, by0)
            x1, y1 = max(x1, bx1), max(y1, by1)
        return (x0, y0, x1, y1)

    def _apply_fit(self, w: int, h: int) -> None:
        if self.board is None:
            return
        x0, y0, x1, y1 = self._content_bounds()
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        pad = min(54.0, max(16.0, min(w, h) * 0.12))
        self.zoom = max(0.5, min((w - pad * 2) / bw, (h - pad * 2) / bh))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.pan_x = w * 0.5 - cx * self.zoom
        self.pan_y = h * 0.5 - cy * self.zoom
        self._needs_fit = False

    def zoom_fit(self) -> None:
        self._auto_fit = True
        w, h = self.GetClientSize()
        if w >= 60 and h >= 60:
            self._apply_fit(w, h)
            self.Refresh(False)
        else:
            self._needs_fit = True

    def _to_screen(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        return (x_mm * self.zoom + self.pan_x, y_mm * self.zoom + self.pan_y)

    def _to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        return ((sx - self.pan_x) / max(0.01, self.zoom), (sy - self.pan_y) / max(0.01, self.zoom))

    def _on_wheel(self, evt: wx.MouseEvent) -> None:
        self._auto_fit = False
        factor = 1.20 if evt.GetWheelRotation() > 0 else (1.0 / 1.20)
        mx, my = evt.GetX(), evt.GetY()
        wx_mm, wy_mm = self._to_world(mx, my)
        self.zoom = max(0.35, min(140.0, self.zoom * factor))
        self.pan_x = mx - wx_mm * self.zoom
        self.pan_y = my - wy_mm * self.zoom
        self._needs_fit = False
        self.Refresh(False)

    def _on_down(self, evt: wx.MouseEvent) -> None:
        self._dragging = True
        self._last_pos = evt.GetPosition()
        self.SetFocus()
        self.CaptureMouse()

    def _on_up(self, evt: wx.MouseEvent) -> None:
        self._dragging = False
        if self.HasCapture():
            self.ReleaseMouse()

    def _on_motion(self, evt: wx.MouseEvent) -> None:
        pos = evt.GetPosition()
        if self._dragging:
            self._auto_fit = False
            self.pan_x += pos.x - self._last_pos.x
            self.pan_y += pos.y - self._last_pos.y
            self._last_pos = pos
            self._needs_fit = False
            self.Refresh(False)
            return

        if self.board is None:
            return
        wx_mm, wy_mm = self._to_world(pos.x, pos.y)
        best_net: Optional[str] = None
        best_msg = f"X {wx_mm:6.2f}  Y {wy_mm:6.2f} mm"
        tol = max(0.30, 6.5 / max(1.0, self.zoom))

        # Check vias first
        for v in self.board.vias:
            if math.hypot(wx_mm - v.x_mm, wy_mm - v.y_mm) <= max(tol, v.diameter_mm * 0.7):
                best_net = v.net_name
                best_msg = f"VIA {v.net_name}  {v.drill_mm:.2f}/{v.diameter_mm:.2f} mm"
                break

        # Check pads next
        if best_net is None:
            for p in self.board.pads:
                if abs(wx_mm - p.x_mm) <= max(tol, p.size_x_mm * 0.55) and abs(wy_mm - p.y_mm) <= max(tol, p.size_y_mm * 0.55):
                    best_net = p.net_name or None
                    ptype = "NPTH" if p.pad_type == "np_thru_hole" else ("PTH" if p.is_through_hole else "SMD")
                    d_str = f" Ø{p.drill_mm:.2f}" if p.drill_mm > 0 else ""
                    best_msg = f"{p.ref}.{p.pad_number} ({p.net_name or 'NC'})  {ptype}{d_str}"
                    break

        # Check tracks
        if best_net is None:
            for tr in self.board.tracks:
                if tr.layer not in self.visible_layers:
                    continue
                d = _point_to_seg_dist(wx_mm, wy_mm, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm)
                if d <= max(tol, tr.width_mm * 0.7):
                    best_net = tr.net_name
                    rule = self.board.net_rules.get(tr.net_name)
                    lname = friendly_layer_name(tr.layer)
                    if rule:
                        z_str = f"  Z0={rule.achieved_z0_ohm:.1f}Ω" if rule.achieved_z0_ohm else ""
                        best_msg = f"{tr.net_name} [{rule.wire_label}]  {lname}  {tr.width_mm:.2f} mm{z_str}"
                    else:
                        best_msg = f"{tr.net_name}  {lname}  {tr.width_mm:.2f} mm"
                    break

        if best_net != self._hovered_net:
            self._hovered_net = best_net
            self.Refresh(False)

        if self.hover_callback and best_msg != self._last_hover_msg:
            self._last_hover_msg = best_msg
            self.hover_callback(best_msg)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_CANVAS))
        dc.Clear()

        if self.board is None:
            dc.SetTextForeground(wx.Colour(148, 163, 184))
            dc.SetFont(ui_font(10))
            dc.DrawText("Open a .kicad_pcb board in KiCad to preview and route.", 24, 24)
            return

        w, h = self.GetClientSize()
        if self._needs_fit and w >= 60 and h >= 60:
            self._apply_fit(w, h)

        x0, y0, x1, y1 = self.board.bounds()
        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            self._paint_fallback_dc(dc, x0, y0, x1, y1)
            return

        # Subtle engineering grid (warm dark over Void #080809)
        step_mm = 5.0 if self.zoom < 10 else (2.5 if self.zoom < 24 else 1.0)
        gx0_v, gy0_v = self._to_world(0, 0)
        gx1_v, gy1_v = self._to_world(w, h)
        gc.SetPen(wx.Pen(wx.Colour(24, 26, 32), 1))
        gx = math.floor(max(x0 - 30.0, gx0_v) / step_mm) * step_mm
        while gx <= min(x1 + 30.0, gx1_v):
            sx, sy0 = self._to_screen(gx, max(y0 - 30.0, gy0_v))
            _, sy1 = self._to_screen(gx, min(y1 + 30.0, gy1_v))
            gc.StrokeLine(sx, sy0, sx, sy1)
            gx += step_mm
        gy = math.floor(max(y0 - 30.0, gy0_v) / step_mm) * step_mm
        while gy <= min(y1 + 30.0, gy1_v):
            sx0, sy = self._to_screen(max(x0 - 30.0, gx0_v), gy)
            sx1, _ = self._to_screen(min(x1 + 30.0, gx1_v), gy)
            gc.StrokeLine(sx0, sy, sx1, sy)
            gy += step_mm

        # TRUE Edge.Cuts polygon substrate & crisp border
        poly = self.board.outline_polygon()
        if len(poly) >= 3:
            pts_scr = [self._to_screen(px, py) for px, py in poly]
            path = gc.CreatePath()
            path.MoveToPoint(*pts_scr[0])
            for pt in pts_scr[1:]:
                path.AddLineToPoint(*pt)
            path.CloseSubpath()
            gc.SetBrush(wx.Brush(wx.Colour(18, 22, 26)))
            gc.SetPen(wx.Pen(wx.Colour(255, 122, 0), 2))
            gc.DrawPath(path)

        # JLCPCB safe margin inner border (green for compliant safe zone)
        if self.show_jlc_safe and len(poly) >= 3:
            safe_poly = _inset_polygon(poly, self.jlc_edge_mm)
            s_pts = [self._to_screen(px, py) for px, py in safe_poly]
            spath = gc.CreatePath()
            spath.MoveToPoint(*s_pts[0])
            for pt in s_pts[1:]:
                spath.AddLineToPoint(*pt)
            spath.CloseSubpath()
            gc.SetBrush(wx.TRANSPARENT_BRUSH)
            gc.SetPen(wx.Pen(wx.Colour(52, 211, 153, 95), 1, wx.PENSTYLE_SHORT_DASH))
            gc.DrawPath(spath)

        # Subtle dimension labels
        sx0, sy0 = self._to_screen(x0, y0)
        sx1, sy1 = self._to_screen(x1, y1)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(7, mono=True))
        dc.SetTextForeground(wx.Colour(188, 180, 170))
        dc.DrawText(f"{x1 - x0:.1f} × {y1 - y0:.1f} mm", int(sx0 + 2), int(max(4, sy0 - 16)))

        # Copper pour outlines
        for cp in self.board.copper_pours:
            if cp.layer not in self.visible_layers or len(cp.points_mm) < 3:
                continue
            pts_scr = [self._to_screen(x, y) for x, y in cp.points_mm]
            path = gc.CreatePath()
            path.MoveToPoint(*pts_scr[0])
            for pt in pts_scr[1:]:
                path.AddLineToPoint(*pt)
            path.CloseSubpath()
            is_gnd = "GND" in cp.net_name.upper() or "VSS" in cp.net_name.upper()
            fill_c = wx.Colour(52, 211, 153, 22) if is_gnd else wx.Colour(255, 122, 0, 20)
            edge_c = wx.Colour(52, 211, 153, 110) if is_gnd else wx.Colour(255, 122, 0, 110)
            gc.SetBrush(wx.Brush(fill_c))
            gc.SetPen(wx.Pen(edge_c, 1, wx.PENSTYLE_SHORT_DASH))
            gc.DrawPath(path)

        # Keepout / rule-area zones
        for ko in self.board.keepouts:
            if len(ko.points_mm) < 3:
                continue
            pts_scr = [self._to_screen(x, y) for x, y in ko.points_mm]
            path = gc.CreatePath()
            path.MoveToPoint(*pts_scr[0])
            for pt in pts_scr[1:]:
                path.AddLineToPoint(*pt)
            path.CloseSubpath()
            gc.SetBrush(wx.Brush(wx.Colour(248, 88, 106, 42), wx.BRUSHSTYLE_BDIAGONAL_HATCH))
            gc.SetPen(wx.Pen(wx.Colour(248, 88, 106, 185), 1, wx.PENSTYLE_SHORT_DASH))
            gc.DrawPath(path)

        # MST Ratsnest (shown when unrouted)
        if self.show_ratsnest and not self.board.tracks:
            for net_name in self.board.routable_nets():
                is_hl = self._hovered_net is not None and net_name == self._hovered_net
                col = wx.Colour(255, 255, 255, 220) if is_hl else wx.Colour(118, 146, 186, 110)
                gc.SetPen(wx.Pen(col, 2 if is_hl else 1))
                for pa, pb in _mst_edges(self.board.pads_for_net(net_name)):
                    ax, ay = self._to_screen(pa.x_mm, pa.y_mm)
                    bx, by = self._to_screen(pb.x_mm, pb.y_mm)
                    gc.StrokeLine(ax, ay, bx, by)

        # Routed tracks
        for lname in ("B.Cu", "In2.Cu", "In1.Cu", "F.Cu"):
            if lname not in self.visible_layers:
                continue
            alpha = LAYER_ALPHA.get(lname, 220)
            for tr in self.board.tracks:
                if tr.layer != lname:
                    continue
                rule = self.board.net_rules.get(tr.net_name)
                r, g, b = get_wire_profile(rule.wire_profile).color_rgb if rule else (244, 114, 148)
                if lname == "B.Cu":
                    r = int(r * 0.55)
                    g = int(min(255, g * 0.85 + 28))
                    b = int(min(255, b * 0.85 + 58))
                is_hl = self._hovered_net is not None and tr.net_name == self._hovered_net
                pw = max(1.8, tr.width_mm * self.zoom)
                ax, ay = self._to_screen(tr.x1_mm, tr.y1_mm)
                bx, by = self._to_screen(tr.x2_mm, tr.y2_mm)
                if is_hl:
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(255, 255, 255, 130)).Width(pw + 4.0).Cap(wx.CAP_ROUND)))
                    gc.StrokeLine(ax, ay, bx, by)
                col = wx.Colour(r, g, b, 255 if is_hl else alpha)
                gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(col).Width(pw).Cap(wx.CAP_ROUND)))
                gc.StrokeLine(ax, ay, bx, by)

        # Courtyards (with ROSE highlight for any footprint outside Edge.Cuts!)
        if self.show_courtyards and self.board.footprints:
            for fp in self.board.footprints:
                if fp.role == "mounting_hole":
                    continue
                bx0, by0, bx1, by1 = fp.world_bbox()
                px0, py0 = self._to_screen(bx0, by0)
                px1, py1 = self._to_screen(bx1, by1)
                if fp.ref in self.outside_refs:
                    gc.SetBrush(wx.Brush(wx.Colour(248, 88, 106, 38)))
                    gc.SetPen(wx.Pen(wx.Colour(248, 88, 106, 235), 2))
                else:
                    gc.SetBrush(wx.TRANSPARENT_BRUSH)
                    gc.SetPen(wx.Pen(wx.Colour(92, 112, 142, 95), 1))
                gc.DrawRectangle(px0, py0, max(1.0, px1 - px0), max(1.0, py1 - py0))

        # Pads (+ Pin-1 dot indicator + hovered-net highlight ring)
        ref_centers: Dict[str, Tuple[float, float, int]] = {}
        if self.show_pads:
            for pad in self.board.pads:
                px, py = self._to_screen(pad.x_mm, pad.y_mm)
                pw = max(3.5, pad.size_x_mm * self.zoom)
                ph = max(3.5, pad.size_y_mm * self.zoom)
                if pad.ref:
                    ox, oy, cnt = ref_centers.get(pad.ref, (0.0, 0.0, 0))
                    ref_centers[pad.ref] = (ox + px, oy + py, cnt + 1)

                is_hl = self._hovered_net is not None and pad.net_name == self._hovered_net
                if is_hl:
                    gc.SetBrush(wx.TRANSPARENT_BRUSH)
                    gc.SetPen(wx.Pen(wx.Colour(255, 255, 255, 200), 2))
                    gc.DrawEllipse(px - pw * 0.72, py - ph * 0.72, pw * 1.44, ph * 1.44)

                if pad.pad_type == "np_thru_hole":
                    gc.SetBrush(wx.Brush(BG_CANVAS))
                    gc.SetPen(wx.Pen(wx.Colour(148, 163, 184), 2))
                    gc.DrawEllipse(px - pw * 0.5, py - ph * 0.5, pw, ph)
                elif pad.is_through_hole:
                    gc.SetBrush(wx.Brush(wx.Colour(220, 184, 92)))
                    gc.SetPen(wx.Pen(wx.Colour(110, 88, 36), 1))
                    if pad.shape == "circle":
                        gc.DrawEllipse(px - pw * 0.5, py - ph * 0.5, pw, ph)
                    else:
                        gc.DrawRoundedRectangle(px - pw * 0.5, py - ph * 0.5, pw, ph, min(pw, ph) * 0.22)
                    if pad.drill_mm > 0:
                        dr = max(1.8, pad.drill_mm * self.zoom)
                        gc.SetBrush(wx.Brush(BG_CANVAS))
                        gc.SetPen(wx.TRANSPARENT_PEN)
                        gc.DrawEllipse(px - dr * 0.5, py - dr * 0.5, dr, dr)
                else:
                    col = wx.Colour(206, 128, 92) if "F.Cu" in pad.layers else wx.Colour(92, 148, 224)
                    gc.SetBrush(wx.Brush(col))
                    gc.SetPen(wx.Pen(wx.Colour(245, 226, 190), 1))
                    gc.DrawRoundedRectangle(px - pw * 0.5, py - ph * 0.5, pw, ph, min(pw, ph) * 0.18)

                # Pin-1 orientation marker
                if pad.pad_number == "1" and pad.pad_type != "np_thru_hole" and self.zoom >= 7.0:
                    gc.SetBrush(wx.Brush(wx.Colour(56, 189, 248)))
                    gc.SetPen(wx.TRANSPARENT_PEN)
                    gc.DrawEllipse(px - 2.0, py - 2.0, 4.0, 4.0)

        # Vias
        for via in self.board.vias:
            vx, vy = self._to_screen(via.x_mm, via.y_mm)
            vd = max(4.5, via.diameter_mm * self.zoom)
            dd = max(2.0, via.drill_mm * self.zoom)
            gc.SetBrush(wx.Brush(wx.Colour(242, 228, 152)))
            gc.SetPen(wx.Pen(wx.Colour(80, 68, 32), 1))
            gc.DrawEllipse(vx - vd * 0.5, vy - vd * 0.5, vd, vd)
            gc.SetBrush(wx.Brush(BG_CANVAS))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawEllipse(vx - dd * 0.5, vy - dd * 0.5, dd, dd)

        # Component reference labels (Cream #F5EDE3 crisp, respecting real rotation & font size!)
        if self.show_labels and self.zoom >= 3.8:
            if self.silkscreen_placements:
                for sp in self.silkscreen_placements:
                    sx, sy = self._to_screen(sp.x_mm, sp.y_mm)
                    # Convert real mm height to pt (Windows 96 DPI: 1 pt = 1.333 px) so preview matches KiCad scale
                    pt_h = max(5, min(16, int(round(sp.font_size_mm * self.zoom * 0.72))))
                    gc.SetFont(ui_font(pt_h, bold=True), wx.Colour(245, 237, 227) if sp.clean else wx.Colour(255, 176, 56))
                    tw, th = gc.GetTextExtent(sp.ref)[:2]
                    gc.PushState()
                    gc.Translate(sx, sy)
                    if abs(sp.angle_deg) > 0.5:
                        gc.Rotate(math.radians(-sp.angle_deg))
                    gc.DrawText(sp.ref, -tw * 0.5, -th * 0.5)
                    gc.PopState()
            else:
                dc.SetFont(ui_font(7, bold=True))
                for ref, (sx_sum, sy_sum, cnt) in ref_centers.items():
                    dc.SetTextForeground(wx.Colour(248, 88, 106) if ref in self.outside_refs else wx.Colour(245, 237, 227))
                    dc.DrawText(ref, int(sx_sum / cnt - 8), int(sy_sum / cnt - 15))

        # Bottom-left control hint + warning banner if parts outside Edge.Cuts
        dc.SetFont(ui_font(7))
        dc.SetTextForeground(wx.Colour(126, 121, 115))
        dc.DrawText("Scroll zoom · Drag pan · F fit · P place · R route · G rats · C crtyd", 12, max(8, h - 18))
        if self.outside_refs:
            msg = f"⚠ {len(self.outside_refs)} part(s) outside Edge.Cuts: {', '.join(sorted(self.outside_refs)[:5])}"
            dc.SetFont(ui_font(8, bold=True))
            dc.SetTextForeground(wx.Colour(248, 88, 106))
            dc.DrawText(msg, 12, 10)

    def _paint_fallback_dc(self, dc: wx.DC, x0: float, y0: float, x1: float, y1: float) -> None:
        sx0, sy0 = self._to_screen(x0, y0)
        sx1, sy1 = self._to_screen(x1, y1)
        dc.SetBrush(wx.Brush(wx.Colour(16, 28, 27)))
        dc.SetPen(wx.Pen(wx.Colour(222, 194, 86), 2))
        dc.DrawRectangle(int(sx0), int(sy0), int(sx1 - sx0), int(sy1 - sy0))
        for tr in self.board.tracks:
            if tr.layer not in self.visible_layers:
                continue
            rule = self.board.net_rules.get(tr.net_name)
            r, g, b = get_wire_profile(rule.wire_profile).color_rgb if rule else (244, 114, 148)
            dc.SetPen(wx.Pen(wx.Colour(r, g, b), max(1, int(tr.width_mm * self.zoom))))
            ax, ay = self._to_screen(tr.x1_mm, tr.y1_mm)
            bx, by = self._to_screen(tr.x2_mm, tr.y2_mm)
            dc.DrawLine(int(ax), int(ay), int(bx), int(by))
