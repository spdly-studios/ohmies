"""Sleek dark interactive 2D PCB preview canvas for ViaPath."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import wx

from ..design_rules_db import get_wire_profile
from ..models import BoardModel, Track
from .theme import BG_CANVAS, ui_font

LAYER_ALPHA: Dict[str, int] = {
    "F.Cu": 240,
    "In1.Cu": 190,
    "In2.Cu": 190,
    "B.Cu": 175,
}


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


class BoardPreviewCanvas(wx.Panel):
    """Zoomable, pannable dark PCB canvas with wire-type color coding & hover inspection."""

    def __init__(
        self,
        parent: wx.Window,
        board: Optional[BoardModel] = None,
        hover_callback: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(parent, style=wx.FULL_REPAINT_ON_RESIZE | wx.BORDER_NONE)
        self.SetBackgroundColour(BG_CANVAS)
        self.SetMinSize((520, 360))

        self.board: Optional[BoardModel] = board
        self.hover_callback = hover_callback
        self.visible_layers: set[str] = set()
        self.show_ratsnest = True
        self.show_pads = True
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._dragging = False
        self._last_pos = wx.Point(0, 0)
        self._hovered_net: Optional[str] = None

        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOUSEWHEEL, self._on_wheel)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEFT_DCLICK, lambda e: self.zoom_fit())
        self.Bind(wx.EVT_SIZE, lambda e: (self.Refresh(), e.Skip()))

        if board is not None:
            self.set_board(board)

    def set_board(self, board: BoardModel) -> None:
        self.board = board
        self.visible_layers = set(board.copper_layers) | {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}
        self.zoom_fit()

    def set_layer_visible(self, layer_name: str, visible: bool) -> None:
        if visible:
            self.visible_layers.add(layer_name)
        else:
            self.visible_layers.discard(layer_name)
        self.Refresh()

    def set_ratsnest_visible(self, visible: bool) -> None:
        self.show_ratsnest = visible
        self.Refresh()

    def zoom_fit(self) -> None:
        if self.board is None:
            return
        w, h = self.GetClientSize()
        if w < 20 or h < 20:
            w, h = 760, 460
        x0, y0, x1, y1 = self.board.bounds()
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        self.zoom = max(0.5, min((w - 56) / bw, (h - 56) / bh))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.pan_x = w * 0.5 - cx * self.zoom
        self.pan_y = h * 0.5 - cy * self.zoom
        self.Refresh()

    def _to_screen(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        return (int(round(x_mm * self.zoom + self.pan_x)), int(round(y_mm * self.zoom + self.pan_y)))

    def _to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        return ((sx - self.pan_x) / max(0.01, self.zoom), (sy - self.pan_y) / max(0.01, self.zoom))

    def _on_wheel(self, evt: wx.MouseEvent) -> None:
        factor = 1.18 if evt.GetWheelRotation() > 0 else (1.0 / 1.18)
        mx, my = evt.GetX(), evt.GetY()
        wx_mm, wy_mm = self._to_world(mx, my)
        self.zoom = max(0.4, min(120.0, self.zoom * factor))
        self.pan_x = mx - wx_mm * self.zoom
        self.pan_y = my - wy_mm * self.zoom
        self.Refresh()

    def _on_down(self, evt: wx.MouseEvent) -> None:
        self._dragging = True
        self._last_pos = evt.GetPosition()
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
            self.Refresh()
            return

        if self.board is None or self.hover_callback is None:
            return
        wx_mm, wy_mm = self._to_world(pos.x, pos.y)
        best_net = None
        best_msg = f"({wx_mm:.2f}, {wy_mm:.2f}) mm"
        tol = max(0.35, 6.0 / max(1.0, self.zoom))
        for tr in self.board.tracks:
            if tr.layer not in self.visible_layers:
                continue
            d = _point_to_seg_dist(wx_mm, wy_mm, tr.x1_mm, tr.y1_mm, tr.x2_mm, tr.y2_mm)
            if d <= max(tol, tr.width_mm * 0.6):
                best_net = tr.net_name
                rule = self.board.net_rules.get(tr.net_name)
                if rule:
                    z_str = f" • Z0={rule.achieved_z0_ohm:.1f}Ω" if rule.achieved_z0_ohm else ""
                    best_msg = f"{tr.net_name}  [{rule.wire_label}]  {tr.layer} • {tr.width_mm:.2f} mm{z_str}"
                else:
                    best_msg = f"{tr.net_name}  {tr.layer} • {tr.width_mm:.2f} mm"
                break
        if best_net != self._hovered_net:
            self._hovered_net = best_net
            self.Refresh()
        self.hover_callback(best_msg)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.BufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_CANVAS))
        dc.Clear()

        if self.board is None:
            return

        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return

        x0, y0, x1, y1 = self.board.bounds()
        # Subtle engineering grid
        step_mm = 5.0 if self.zoom < 12 else (2.5 if self.zoom < 28 else 1.0)
        gc.SetPen(wx.Pen(wx.Colour(24, 30, 42), 1))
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

        # PCB substrate fill + gold edge cut
        sx0, sy0 = self._to_screen(x0, y0)
        sx1, sy1 = self._to_screen(x1, y1)
        gc.SetBrush(wx.Brush(wx.Colour(16, 26, 26)))
        gc.SetPen(wx.Pen(wx.Colour(212, 184, 78), 2))
        gc.DrawRoundedRectangle(sx0, sy0, sx1 - sx0, sy1 - sy0, 4)

        # Ratsnest preview
        if self.show_ratsnest and not self.board.tracks:
            gc.SetPen(wx.Pen(wx.Colour(100, 116, 139, 105), 1))
            for net_name in self.board.routable_nets():
                pads = self.board.pads_for_net(net_name)
                for i in range(len(pads) - 1):
                    ax, ay = self._to_screen(pads[i].x_mm, pads[i].y_mm)
                    bx, by = self._to_screen(pads[i + 1].x_mm, pads[i + 1].y_mm)
                    gc.StrokeLine(ax, ay, bx, by)

        # Tracks colored by auto-detected wire profile (back layers first)
        draw_order = ["B.Cu", "In2.Cu", "In1.Cu", "F.Cu"]
        for lname in draw_order:
            if lname not in self.visible_layers:
                continue
            alpha = LAYER_ALPHA.get(lname, 220)
            for tr in self.board.tracks:
                if tr.layer != lname:
                    continue
                rule = self.board.net_rules.get(tr.net_name)
                if rule:
                    r, g, b = get_wire_profile(rule.wire_profile).color_rgb
                else:
                    r, g, b = (244, 114, 148)
                # Slightly cooler tint on B.Cu so layers remain immediately distinguishable
                if lname == "B.Cu":
                    r = int(r * 0.65)
                    g = int(min(255, g * 0.85 + 28))
                    b = int(min(255, b * 0.85 + 48))

                is_hl = self._hovered_net is not None and tr.net_name == self._hovered_net
                pw = max(1.6, tr.width_mm * self.zoom)
                ax, ay = self._to_screen(tr.x1_mm, tr.y1_mm)
                bx, by = self._to_screen(tr.x2_mm, tr.y2_mm)
                if is_hl:
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(255, 255, 255, 110)).Width(pw + 4).Cap(wx.CAP_ROUND)))
                    gc.StrokeLine(ax, ay, bx, by)
                col = wx.Colour(r, g, b, 255 if is_hl else alpha)
                gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(col).Width(pw).Cap(wx.CAP_ROUND)))
                gc.StrokeLine(ax, ay, bx, by)

        # Pads
        if self.show_pads:
            for pad in self.board.pads:
                px, py = self._to_screen(pad.x_mm, pad.y_mm)
                pw = max(3.5, pad.size_x_mm * self.zoom)
                ph = max(3.5, pad.size_y_mm * self.zoom)
                if pad.pad_type == "np_thru_hole":
                    gc.SetBrush(wx.Brush(BG_CANVAS))
                    gc.SetPen(wx.Pen(wx.Colour(148, 163, 184), 1.5))
                    gc.DrawEllipse(px - pw * 0.5, py - ph * 0.5, pw, ph)
                elif pad.is_through_hole:
                    gc.SetBrush(wx.Brush(wx.Colour(218, 182, 92)))
                    gc.SetPen(wx.Pen(wx.Colour(120, 96, 40), 1))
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
                    gc.SetPen(wx.Pen(wx.Colour(245, 224, 188), 1))
                    gc.DrawRoundedRectangle(px - pw * 0.5, py - ph * 0.5, pw, ph, min(pw, ph) * 0.18)

        # Vias
        for via in self.board.vias:
            vx, vy = self._to_screen(via.x_mm, via.y_mm)
            vd = max(4.5, via.diameter_mm * self.zoom)
            dd = max(2.0, via.drill_mm * self.zoom)
            gc.SetBrush(wx.Brush(wx.Colour(240, 226, 150)))
            gc.SetPen(wx.Pen(wx.Colour(80, 68, 32), 1))
            gc.DrawEllipse(vx - vd * 0.5, vy - vd * 0.5, vd, vd)
            gc.SetBrush(wx.Brush(BG_CANVAS))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawEllipse(vx - dd * 0.5, vy - dd * 0.5, dd, dd)

        # Subtle corner hint
        dc.SetFont(ui_font(7))
        dc.SetTextForeground(wx.Colour(120, 134, 156))
        dc.DrawText("Scroll: Zoom  •  Drag: Pan  •  Double-Click: Fit  •  Hover trace to inspect", 12, 10)
