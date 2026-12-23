"""Modern dark precision EDA design tokens & owner-drawn widgets for ViaPath."""

from __future__ import annotations

import wx

# Palette
BG_APP = wx.Colour(13, 16, 22)         # #0D1016 obsidian base
BG_PANEL = wx.Colour(21, 26, 36)       # #151A24 card surface
BG_ELEVATED = wx.Colour(29, 36, 50)    # #1D2432 raised control
BG_CANVAS = wx.Colour(10, 13, 19)      # #0A0D13 deep PCB viewport
BORDER = wx.Colour(46, 56, 76)         # #2E384C hairline divider
BORDER_SOFT = wx.Colour(35, 43, 59)

TEXT_PRIMARY = wx.Colour(241, 245, 249)   # #F1F5F9
TEXT_SECONDARY = wx.Colour(148, 163, 184) # #94A3B8
TEXT_MUTED = wx.Colour(100, 116, 139)     # #64748B

ACCENT_PRIMARY = wx.Colour(56, 224, 160)        # #38E0A0 emerald
ACCENT_PRIMARY_HOVER = wx.Colour(92, 240, 182)
ACCENT_CYAN = wx.Colour(76, 201, 240)           # #4CC9F0
ACCENT_AMBER = wx.Colour(255, 183, 77)          # #FFB74D
ACCENT_ROSE = wx.Colour(251, 113, 133)          # #FB7185


def ui_font(size: int = 9, bold: bool = False, mono: bool = False) -> wx.Font:
    fam = wx.FONTFAMILY_TELETYPE if mono else wx.FONTFAMILY_SWISS
    weight = wx.FONTWEIGHT_BOLD if bold else wx.FONTWEIGHT_NORMAL
    return wx.Font(size, fam, wx.FONTSTYLE_NORMAL, weight, False, "" if mono else "Segoe UI")


class CardPanel(wx.Panel):
    """Elevated rounded-border card with zero flicker."""

    def __init__(self, parent: wx.Window, padding: int = 12):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_PANEL)
        self._inner = wx.BoxSizer(wx.VERTICAL)
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(self._inner, 1, wx.EXPAND | wx.ALL, padding)
        self.SetSizer(outer)
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def add(self, item, proportion: int = 0, flag: int = wx.EXPAND, border: int = 0) -> None:
        self._inner.Add(item, proportion, flag, border)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_APP))
        dc.Clear()
        gc = wx.GraphicsContext.Create(dc)
        w, h = self.GetClientSize()
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_PANEL))
            gc.SetPen(wx.Pen(BORDER, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 8)
        else:
            dc.SetBrush(wx.Brush(BG_PANEL))
            dc.SetPen(wx.Pen(BORDER, 1))
            dc.DrawRectangle(0, 0, w, h)


class KPICard(wx.Panel):
    """Compact metric card with label + bold value."""

    def __init__(self, parent: wx.Window, title: str, initial: str = "—", accent: wx.Colour = TEXT_PRIMARY):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetMinSize((116, 56))
        self._title = title
        self._value = initial
        self._accent = accent
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def set_value(self, value: str, accent: wx.Colour | None = None) -> None:
        self._value = value
        if accent is not None:
            self._accent = accent
        self.Refresh(False)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_APP))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_ELEVATED))
            gc.SetPen(wx.Pen(BORDER_SOFT, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
        else:
            dc.SetBrush(wx.Brush(BG_ELEVATED))
            dc.SetPen(wx.Pen(BORDER_SOFT, 1))
            dc.DrawRectangle(0, 0, w, h)

        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(7, bold=True))
        dc.SetTextForeground(TEXT_MUTED)
        dc.DrawText(self._title.upper(), 10, 8)

        dc.SetFont(ui_font(12, bold=True))
        dc.SetTextForeground(self._accent)
        dc.DrawText(self._value, 10, 24)


class PillButton(wx.Panel):
    """Owner-drawn rounded flat button with crisp dark/emerald styling on Windows."""

    def __init__(self, parent: wx.Window, label: str, primary: bool = False, min_width: int = 96, height: int = 32):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._label = label
        self._primary = primary
        self._hover = False
        self._pressed = False
        self._enabled = True
        self.SetMinSize((min_width, height))
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_ENTER_WINDOW, self._on_enter)
        self.Bind(wx.EVT_LEAVE_WINDOW, self._on_leave)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)

    def Enable(self, enable: bool = True) -> bool:
        self._enabled = enable
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND if enable else wx.CURSOR_ARROW))
        self.Refresh(False)
        return super().Enable(enable)

    def SetLabel(self, label: str) -> None:
        self._label = label
        self.Refresh(False)

    def _on_enter(self, evt) -> None:
        self._hover = True
        self.Refresh(False)

    def _on_leave(self, evt) -> None:
        self._hover = False
        self._pressed = False
        self.Refresh(False)

    def _on_down(self, evt) -> None:
        if not self._enabled:
            return
        self._pressed = True
        self.CaptureMouse()
        self.Refresh(False)

    def _on_up(self, evt) -> None:
        if self.HasCapture():
            self.ReleaseMouse()
        was_pressed = self._pressed
        self._pressed = False
        self.Refresh(False)
        if was_pressed and self._enabled:
            w, h = self.GetClientSize()
            x, y = evt.GetX(), evt.GetY()
            if 0 <= x <= w and 0 <= y <= h:
                cmd = wx.CommandEvent(wx.wxEVT_BUTTON, self.GetId())
                cmd.SetEventObject(self)
                wx.PostEvent(self, cmd)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        parent_bg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_PANEL
        dc.SetBackground(wx.Brush(parent_bg))
        dc.Clear()

        w, h = self.GetClientSize()
        if not self._enabled:
            fill = wx.Colour(34, 40, 52)
            fg = TEXT_MUTED
            border = BORDER_SOFT
        elif self._primary:
            fill = wx.Colour(40, 198, 138) if self._pressed else (ACCENT_PRIMARY_HOVER if self._hover else ACCENT_PRIMARY)
            fg = wx.Colour(9, 18, 20)
            border = fill
        else:
            fill = wx.Colour(42, 52, 72) if self._hover else BG_ELEVATED
            fg = TEXT_PRIMARY
            border = ACCENT_CYAN if self._hover else BORDER

        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(border, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
        else:
            dc.SetBrush(wx.Brush(fill))
            dc.SetPen(wx.Pen(border, 1))
            dc.DrawRectangle(0, 0, w, h)

        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(9, bold=self._primary))
        dc.SetTextForeground(fg)
        tw, th = dc.GetTextExtent(self._label)
        dc.DrawText(self._label, max(4, (w - tw) // 2), max(2, (h - th) // 2))
