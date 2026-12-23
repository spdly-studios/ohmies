"""High-performance flicker-free 2D PCB preview canvas for ViaPath."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Set, Tuple

import wx

from ..design_rules_db import get_wire_profile
from ..models import BoardModel
from .theme import BG_CANVAS, ui_font

LAYER_ALPHA: Dict[str, int] = {
    "F.Cu": 245,
    "In1.Cu": 195,
    "In2.Cu": 195,
    "B.Cu": 185,
}


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


class BoardPreviewCanvas(wx.Panel):
    """Rock-solid, flicker-free zoomable/pannable PCB canvas with ref labels & hover inspect."""

    def __init__(
        self,
        parent: wx.Window,
        board: Optional[BoardModel] = None,
        hover_callback: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(parent, style=wx.FULL_REPAINT_ON_RESIZE | wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_CANVAS)
        self.SetMinSize((520, 320))

        self.board: Optional[BoardModel] = board
        self.hover_callback = hover_callback
        self.visible_layers: Set[str] = {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}
        self.show_ratsnest = True
        self.show_pads = True
        self.show_labels = True
        self.silkscreen_placements = []
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._needs_fit = True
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
        if self._needs_fit and w >= 60 and h >= 60:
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
        w, h = self.GetClientSize()
        if w >= 60 and h >= 60:
            self._apply_fit(w, h)
        else:
            self._needs_fit = True
        self.Refresh(False)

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

    def set_silkscreen_placements(self, placements) -> None:
        self.silkscreen_placements = list(placements) if placements else []
        self.Refresh(False)

    def _apply_fit(self, w: int, h: int) -> None:
        if self.board is None:
            return
        x0, y0, x1, y1 = self.board.bounds()
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        pad = 58.0
        self.zoom = max(0.5, min((w - pad * 2) / bw, (h - pad * 2) / bh))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.pan_x = w * 0.5 - cx * self.zoom
        self.pan_y = h * 0.5 - cy * self.zoom
        self._needs_fit = False

    def zoom_fit(self) -> None:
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
        tol = max(0.35, 7.0 / max(1.0, self.zoom))

        for tr in self.board.tracks:
            if tr.layer not in self.visible_layers:
                continue
            d = _point_to_seg_dist(wx_mm, wy_mm, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm)
            if d <= max(tol, tr.width_mm * 0.7):
                best_net = tr.net_name
                rule = self.board.net_rules.get(tr.net_name)
                if rule:
                    z_str = f"  Z0={rule.achieved_z0_ohm:.1f}Ω" if rule.achieved_z0_ohm else ""
                    best_msg = f"{tr.net_name} [{rule.wire_label}]  {tr.layer}  {tr.width_mm:.2f} mm{z_str}"
                else:
                    best_msg = f"{tr.net_name}  {tr.layer}  {tr.width_mm:.2f} mm"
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

        # Subtle engineering grid
        step_mm = 5.0 if self.zoom < 10 else (2.5 if self.zoom < 24 else 1.0)
        gc.SetPen(wx.Pen(wx.Colour(22, 28, 39), 1))
        gx = math.floor(x0 / step_mm) * step_mm
        while gx <= x1:
            sx, sy0 = self._to_screen(gx, y0)
            _, sy1 = self._to_screen(gx, y1)
            gc.StrokeLine(sx, sy0, sx, sy1)
            gx += step_mm
        gy = math.floor(y0 / step_mm) * step_mm
        while gy <= y1:
            sx0, sy = self._to_screen(x0, gy)
            sx1, _ = self._to_screen(x1, gy)
            gc.StrokeLine(sx0, sy, sx1, sy)
            gy += step_mm

        # Board substrate + crisp Edge.Cuts border
        sx0, sy0 = self._to_screen(x0, y0)
        sx1, sy1 = self._to_screen(x1, y1)
        gc.SetBrush(wx.Brush(wx.Colour(16, 28, 27)))
        gc.SetPen(wx.Pen(wx.Colour(222, 194, 86), 2))
        gc.DrawRectangle(sx0, sy0, max(1.0, sx1 - sx0), max(1.0, sy1 - sy0))

        # Subtle dimension labels
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(7, mono=True))
        dc.SetTextForeground(wx.Colour(156, 163, 175))
        bw_mm, bh_mm = x1 - x0, y1 - y0
        dc.DrawText(f"{bw_mm:.1f} mm", int((sx0 + sx1) * 0.5 - 20), int(sy0 - 16))
        dc.DrawText(f"{bh_mm:.1f} mm", int(sx0 + 4), int(sy1 + 5))

        # Copper pour outlines (subtle tinted fill)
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
            fill_c = wx.Colour(56, 224, 160, 22) if is_gnd else wx.Colour(255, 160, 64, 20)
            edge_c = wx.Colour(56, 224, 160, 110) if is_gnd else wx.Colour(255, 160, 64, 110)
            gc.SetBrush(wx.Brush(fill_c))
            gc.SetPen(wx.Pen(edge_c, 1, wx.PENSTYLE_SHORT_DASH))
            gc.DrawPath(path)

        # Keepout / rule-area zones (amber translucent hatched indicator)
        for ko in self.board.keepouts:
            if len(ko.points_mm) < 3:
                continue
            pts_scr = [self._to_screen(x, y) for x, y in ko.points_mm]
            path = gc.CreatePath()
            path.MoveToPoint(*pts_scr[0])
            for pt in pts_scr[1:]:
                path.AddLineToPoint(*pt)
            path.CloseSubpath()
            gc.SetBrush(wx.Brush(wx.Colour(251, 113, 133, 45), wx.BRUSHSTYLE_BDIAGONAL_HATCH))
            gc.SetPen(wx.Pen(wx.Colour(251, 113, 133, 190), 1.5, wx.PENSTYLE_SHORT_DASH))
            gc.DrawPath(path)

        # Ratsnest (shown when unrouted or toggled on with no tracks)
        if self.show_ratsnest and not self.board.tracks:
            gc.SetPen(wx.Pen(wx.Colour(120, 140, 170, 115), 1))
            for net_name in self.board.routable_nets():
                pads = self.board.pads_for_net(net_name)
                for i in range(len(pads) - 1):
                    ax, ay = self._to_screen(pads[i].x_mm, pads[i].y_mm)
                    bx, by = self._to_screen(pads[i + 1].x_mm, pads[i + 1].y_mm)
                    gc.StrokeLine(ax, ay, bx, by)

        # Routed tracks (back layers first so F.Cu reads on top)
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

        # Subtle real courtyard outlines (F.CrtYd / B.CrtYd)
        if self.board.footprints:
            gc.SetBrush(wx.TRANSPARENT_BRUSH)
            gc.SetPen(wx.Pen(wx.Colour(92, 108, 134, 95), 1))
            for fp in self.board.footprints:
                if fp.crtyd_min_x_mm is None or fp.role == "mounting_hole":
                    continue
                bx0, by0, bx1, by1 = fp.world_bbox()
                px0, py0 = self._to_screen(bx0, by0)
                px1, py1 = self._to_screen(bx1, by1)
                gc.DrawRectangle(px0, py0, max(1.0, px1 - px0), max(1.0, py1 - py0))

        # Pads
        ref_centers: Dict[str, Tuple[float, float, int]] = {}
        if self.show_pads:
            for pad in self.board.pads:
                px, py = self._to_screen(pad.x_mm, pad.y_mm)
                pw = max(3.5, pad.size_x_mm * self.zoom)
                ph = max(3.5, pad.size_y_mm * self.zoom)
                if pad.ref:
                    ox, oy, cnt = ref_centers.get(pad.ref, (0.0, 0.0, 0))
                    ref_centers[pad.ref] = (ox + px, oy + py, cnt + 1)
                if pad.pad_type == "np_thru_hole":
                    gc.SetBrush(wx.Brush(BG_CANVAS))
                    gc.SetPen(wx.Pen(wx.Colour(148, 163, 184), 1.5))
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

        # Component reference labels (uses placed silkscreen coordinates when available)
        if self.show_labels and self.zoom >= 4.0:
            dc.SetFont(ui_font(7, bold=True))
            if self.silkscreen_placements:
                for sp in self.silkscreen_placements:
                    sx, sy = self._to_screen(sp.x_mm, sp.y_mm)
                    dc.SetTextForeground(wx.Colour(236, 242, 248) if sp.clean else wx.Colour(255, 183, 77))
                    tw, th = dc.GetTextExtent(sp.ref)
                    dc.DrawText(sp.ref, int(sx - tw * 0.5), int(sy - th * 0.5))
            else:
                dc.SetTextForeground(wx.Colour(215, 226, 238))
                for ref, (sx_sum, sy_sum, cnt) in ref_centers.items():
                    dc.DrawText(ref, int(sx_sum / cnt - 8), int(sy_sum / cnt - 16))

        # Bottom-left control hint
        dc.SetFont(ui_font(7))
        dc.SetTextForeground(wx.Colour(110, 124, 148))
        dc.DrawText("Scroll zoom · Drag pan · F fit · R route", 12, max(8, h - 18))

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
