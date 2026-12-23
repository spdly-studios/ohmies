"""Modern dark precision EDA design tokens & reusable widgets for ViaPath."""

from __future__ import annotations

import wx

# Palette
BG_APP = wx.Colour(14, 17, 23)        # #0E1117 obsidian base
BG_PANEL = wx.Colour(22, 27, 38)      # #161B26 card surface
BG_ELEVATED = wx.Colour(30, 37, 52)   # #1E2534 raised control
BG_CANVAS = wx.Colour(11, 14, 20)     # #0B0E14 deep PCB viewport
BORDER = wx.Colour(45, 55, 74)        # #2D374A hairline divider
BORDER_SOFT = wx.Colour(35, 42, 58)

TEXT_PRIMARY = wx.Colour(241, 245, 249)   # #F1F5F9
TEXT_SECONDARY = wx.Colour(148, 163, 184) # #94A3B8
TEXT_MUTED = wx.Colour(100, 116, 139)     # #64748B

ACCENT_PRIMARY = wx.Colour(56, 224, 160)  # #38E0A0 emerald
ACCENT_PRIMARY_HOVER = wx.Colour(80, 238, 178)
ACCENT_CYAN = wx.Colour(76, 201, 240)     # #4CC9F0
ACCENT_AMBER = wx.Colour(255, 183, 77)    # #FFB74D
ACCENT_ROSE = wx.Colour(251, 113, 133)    # #FB7185


def ui_font(size: int = 9, bold: bool = False, mono: bool = False) -> wx.Font:
    fam = wx.FONTFAMILY_TELETYPE if mono else wx.FONTFAMILY_SWISS
    weight = wx.FONTWEIGHT_BOLD if bold else wx.FONTWEIGHT_NORMAL
    return wx.Font(size, fam, wx.FONTSTYLE_NORMAL, weight, False, "" if mono else "Segoe UI")


class CardPanel(wx.Panel):
    """Elevated rounded-border card without legacy wxStaticBoxSizer warnings."""

    def __init__(self, parent: wx.Window, padding: int = 12):
        super().__init__(parent)
        self.SetBackgroundColour(BG_PANEL)
        self._inner = wx.BoxSizer(wx.VERTICAL)
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(self._inner, 1, wx.EXPAND | wx.ALL, padding)
        self.SetSizer(outer)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def add(self, item, proportion: int = 0, flag: int = wx.EXPAND, border: int = 0) -> None:
        self._inner.Add(item, proportion, flag, border)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.PaintDC(self)
        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return
        w, h = self.GetClientSize()
        gc.SetBrush(wx.Brush(BG_PANEL))
        gc.SetPen(wx.Pen(BORDER, 1))
        gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 8)


class KPICard(wx.Panel):
    """Compact metric card with label + bold tabular value."""

    def __init__(self, parent: wx.Window, title: str, initial: str = "—", accent: wx.Colour = TEXT_PRIMARY):
        super().__init__(parent)
        self.SetBackgroundColour(BG_ELEVATED)
        self.SetMinSize((116, 56))
        self._title = title
        self._value = initial
        self._accent = accent
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def set_value(self, value: str, accent: wx.Colour | None = None) -> None:
        self._value = value
        if accent is not None:
            self._accent = accent
        self.Refresh()

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.PaintDC(self)
        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return
        w, h = self.GetClientSize()
        gc.SetBrush(wx.Brush(BG_ELEVATED))
        gc.SetPen(wx.Pen(BORDER_SOFT, 1))
        gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)

        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(7, bold=True))
        dc.SetTextForeground(TEXT_MUTED)
        dc.DrawText(self._title.upper(), 10, 8)

        dc.SetFont(ui_font(12, bold=True))
        dc.SetTextForeground(self._accent)
        dc.DrawText(self._value, 10, 24)


class PillButton(wx.Button):
    """Clean flat dark or accent button."""

    def __init__(self, parent: wx.Window, label: str, primary: bool = False, min_width: int = 96):
        super().__init__(parent, label=label, style=wx.BORDER_NONE)
        self.SetMinSize((min_width, 32))
        self.SetFont(ui_font(9, bold=primary))
        if primary:
            self.SetBackgroundColour(ACCENT_PRIMARY)
            self.SetForegroundColour(wx.Colour(10, 18, 22))
        else:
            self.SetBackgroundColour(BG_ELEVATED)
            self.SetForegroundColour(TEXT_PRIMARY)
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))
