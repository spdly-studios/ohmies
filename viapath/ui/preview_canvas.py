"""Interactive wxPython 2D PCB preview canvas for ViaPath."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import wx

from ..models import BoardModel, NetRole, Track, Via

LAYER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "F.Cu": (220, 62, 62),
    "In1.Cu": (235, 180, 48),
    "In2.Cu": (72, 199, 142),
    "B.Cu": (56, 132, 255),
}


class BoardPreviewCanvas(wx.Panel):
    """Zoomable, pannable 2D PCB preview showing pads, ratsnest, traces, vias, and layer filters."""

    def __init__(self, parent: wx.Window, board: Optional[BoardModel] = None):
        super().__init__(parent, style=wx.FULL_REPAINT_ON_RESIZE | wx.BORDER_SIMPLE)
        self.SetBackgroundColour(wx.Colour(18, 20, 26))
        self.SetMinSize((420, 320))

        self.board: Optional[BoardModel] = board
        self.visible_layers: set[str] = set()
        self.show_ratsnest = True
        self.show_pads = True
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._dragging = False
        self._last_pos = wx.Point(0, 0)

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

    def zoom_fit(self) -> None:
        if self.board is None:
            return
        w, h = self.GetClientSize()
        if w < 10 or h < 10:
            w, h = 640, 420
        x0, y0, x1, y1 = self.board.bounds()
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        scale_x = (w - 48) / bw
        scale_y = (h - 48) / bh
        self.zoom = max(0.5, min(scale_x, scale_y))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        self.pan_x = w * 0.5 - cx * self.zoom
        self.pan_y = h * 0.5 - cy * self.zoom
        self.Refresh()

    def _to_screen(self, x_mm: float, y_mm: float) -> Tuple[int, int]:
        return (int(round(x_mm * self.zoom + self.pan_x)), int(round(y_mm * self.zoom + self.pan_y)))

    def _on_wheel(self, evt: wx.MouseEvent) -> None:
        rot = evt.GetWheelRotation()
        factor = 1.18 if rot > 0 else (1.0 / 1.18)
        mx, my = evt.GetX(), evt.GetY()
        wx_mm = (mx - self.pan_x) / max(0.01, self.zoom)
        wy_mm = (my - self.pan_y) / max(0.01, self.zoom)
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
        if self._dragging:
            pos = evt.GetPosition()
            self.pan_x += pos.x - self._last_pos.x
            self.pan_y += pos.y - self._last_pos.y
            self._last_pos = pos
            self.Refresh()

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.BufferedPaintDC(self)
        dc.SetBackground(wx.Brush(wx.Colour(18, 20, 26)))
        dc.Clear()

        if self.board is None:
            dc.SetTextForeground(wx.Colour(140, 148, 164))
            dc.DrawText("No board loaded", 20, 20)
            return

        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return

        x0, y0, x1, y1 = self.board.bounds()
        # Subtle grid
        gc.SetPen(wx.Pen(wx.Colour(34, 38, 48), 1))
        step_mm = 5.0 if self.zoom < 12 else (2.5 if self.zoom < 28 else 1.0)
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

        # Board outline
        sx0, sy0 = self._to_screen(x0, y0)
        sx1, sy1 = self._to_screen(x1, y1)
        gc.SetBrush(wx.Brush(wx.Colour(24, 30, 32)))
        gc.SetPen(wx.Pen(wx.Colour(220, 198, 90), 2))
        gc.DrawRectangle(sx0, sy0, sx1 - sx0, sy1 - sy0)

        # Ratsnest (only if unrouted)
        if self.show_ratsnest and not self.board.tracks:
            gc.SetPen(wx.Pen(wx.Colour(120, 130, 160, 130), 1))
            for net_name in self.board.routable_nets():
                pads = self.board.pads_for_net(net_name)
                for i in range(len(pads) - 1):
                    ax, ay = self._to_screen(pads[i].x_mm, pads[i].y_mm)
                    bx, by = self._to_screen(pads[i + 1].x_mm, pads[i + 1].y_mm)
                    gc.StrokeLine(ax, ay, bx, by)

        # Routed tracks (draw back layers first)
        draw_order = ["B.Cu", "In2.Cu", "In1.Cu", "F.Cu"]
        for lname in draw_order:
            if lname not in self.visible_layers:
                continue
            r, g, b = LAYER_COLORS.get(lname, (180, 180, 180))
            for tr in self.board.tracks:
                if tr.layer != lname:
                    continue
                ax, ay = self._to_screen(tr.x1_mm, tr.y1_mm)
                bx, by = self._to_screen(tr.x2_mm, tr.y2_mm)
                pw = max(1.2, tr.width_mm * self.zoom)
                # Slightly brighter highlight for power/diff nets
                rule = self.board.net_rules.get(tr.net_name)
                alpha = 235
                if rule and rule.role == NetRole.POWER:
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(min(255, r + 25), min(255, g + 25), min(255, b + 20), alpha)).Width(pw).Cap(wx.CAP_ROUND)))
                elif rule and rule.role == NetRole.DIFF_PAIR:
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(255, 195, 70, alpha)).Width(pw).Cap(wx.CAP_ROUND)))
                elif rule and rule.role in (NetRole.CLOCK, NetRole.IMPEDANCE):
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(80, 235, 220, alpha)).Width(pw).Cap(wx.CAP_ROUND)))
                else:
                    gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(wx.Colour(r, g, b, alpha)).Width(pw).Cap(wx.CAP_ROUND)))
                gc.StrokeLine(ax, ay, bx, by)

        # Pads
        if self.show_pads:
            for pad in self.board.pads:
                px, py = self._to_screen(pad.x_mm, pad.y_mm)
                pw = max(3.0, pad.size_x_mm * self.zoom)
                ph = max(3.0, pad.size_y_mm * self.zoom)
                if pad.is_through_hole:
                    gc.SetBrush(wx.Brush(wx.Colour(210, 175, 95)))
                    gc.SetPen(wx.Pen(wx.Colour(140, 110, 50), 1))
                    if pad.shape == "circle":
                        gc.DrawEllipse(px - pw * 0.5, py - ph * 0.5, pw, ph)
                    else:
                        gc.DrawRoundedRectangle(px - pw * 0.5, py - ph * 0.5, pw, ph, min(pw, ph) * 0.2)
                    if pad.drill_mm > 0:
                        dr = max(1.5, pad.drill_mm * self.zoom)
                        gc.SetBrush(wx.Brush(wx.Colour(18, 20, 26)))
                        gc.SetPen(wx.TRANSPARENT_PEN)
                        gc.DrawEllipse(px - dr * 0.5, py - dr * 0.5, dr, dr)
                else:
                    col = wx.Colour(205, 85, 85) if "F.Cu" in pad.layers else wx.Colour(80, 140, 235)
                    gc.SetBrush(wx.Brush(col))
                    gc.SetPen(wx.Pen(wx.Colour(240, 220, 190), 1))
                    gc.DrawRoundedRectangle(px - pw * 0.5, py - ph * 0.5, pw, ph, min(pw, ph) * 0.15)

        # Vias
        for via in self.board.vias:
            vx, vy = self._to_screen(via.x_mm, via.y_mm)
            vd = max(4.0, via.diameter_mm * self.zoom)
            dd = max(1.8, via.drill_mm * self.zoom)
            gc.SetBrush(wx.Brush(wx.Colour(235, 220, 140)))
            gc.SetPen(wx.Pen(wx.Colour(90, 80, 40), 1))
            gc.DrawEllipse(vx - vd * 0.5, vy - vd * 0.5, vd, vd)
            gc.SetBrush(wx.Brush(wx.Colour(18, 20, 26)))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawEllipse(vx - dd * 0.5, vy - dd * 0.5, dd, dd)

        # Legend
        dc.SetFont(wx.Font(8, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        dc.SetTextForeground(wx.Colour(210, 216, 228))
        dc.DrawText(
            f"{self.board.name}  |  {len(self.board.pads)} pads  |  {len(self.board.tracks)} segs  |  {len(self.board.vias)} vias  |  Scroll=Zoom, Drag=Pan, DblClick=Fit",
            10,
            8,
        )
