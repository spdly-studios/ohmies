# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Ohmies dark precision EDA design tokens & owner-drawn widgets.

Palette: Void #0B0B0B · Panel #151820 · Cream #F5EDE3 · Copper #FF7A00
Semantics: Green (success) · Red (errors) · Blue/Cyan (layer visualization)
"""

from __future__ import annotations

import ctypes
import sys
from typing import Callable, List, Optional

import wx

# Ohmies Palette
BG_APP = wx.Colour(11, 11, 11)            # #0B0B0B Void base
BG_PANEL = wx.Colour(21, 24, 32)          # #151820 Panel surface
BG_ELEVATED = wx.Colour(29, 33, 44)       # #1D212C raised control
BG_HOVER = wx.Colour(40, 45, 59)          # #282D3B hover state
BG_CANVAS = wx.Colour(8, 8, 9)            # #080809 deep Void PCB viewport
BORDER = wx.Colour(50, 56, 70)            # #323846 hairline divider
BORDER_SOFT = wx.Colour(34, 38, 49)       # #222631 subtle card border

TEXT_PRIMARY = wx.Colour(245, 237, 227)   # #F5EDE3 Cream
TEXT_SECONDARY = wx.Colour(188, 180, 170) # warm muted cream
TEXT_MUTED = wx.Colour(126, 121, 115)     # warm neutral grey

ACCENT_COPPER = wx.Colour(255, 122, 0)          # #FF7A00 Copper brand CTA
ACCENT_COPPER_HOVER = wx.Colour(255, 148, 44)   # #FF942C
ACCENT_COPPER_PRESSED = wx.Colour(218, 98, 0)   # #DA6200

ACCENT_PRIMARY = wx.Colour(52, 211, 153)        # Green for success / PASS / OK
ACCENT_PRIMARY_HOVER = wx.Colour(86, 232, 178)
ACCENT_CYAN = wx.Colour(56, 189, 248)           # Blue/Cyan for layer viz & actions
ACCENT_BLUE = wx.Colour(59, 130, 246)           # #3B82F6 CTA arrow badge
ACCENT_AMBER = wx.Colour(255, 176, 56)          # Warning / Extra Fee
ACCENT_ROSE = wx.Colour(248, 88, 106)           # Red for errors / CAM Fail / Stop

LAYER_DISPLAY_NAMES = {
    "F.Cu": "Top",
    "In1.Cu": "Inner 1",
    "In2.Cu": "Inner 2",
    "B.Cu": "Bottom",
}

LAYER_DOT_COLORS = {
    "F.Cu": wx.Colour(255, 122, 0),     # Copper (Top)
    "In1.Cu": wx.Colour(56, 189, 248),  # Sky/Cyan (Inner 1)
    "In2.Cu": wx.Colour(96, 165, 250),  # Blue (Inner 2)
    "B.Cu": wx.Colour(34, 211, 238),    # Cyan (Bottom)
}


def friendly_layer_name(layer_name: str, stackup=None, include_role: bool = False) -> str:
    """Human-readable copper layer label (avoids sans-serif 'In1.Cu' looking like 'ln1.Cu')."""
    base = LAYER_DISPLAY_NAMES.get(layer_name, layer_name)
    if include_role and stackup is not None:
        lyr = stackup.layer_by_name(layer_name)
        if lyr is not None and lyr.role in ("ground", "power"):
            tag = "GND" if lyr.role == "ground" else "PWR"
            return f"{base} ({tag})"
    return base


def ui_font(size: int = 9, bold: bool = False, mono: bool = False) -> wx.Font:
    fam = wx.FONTFAMILY_TELETYPE if mono else wx.FONTFAMILY_SWISS
    weight = wx.FONTWEIGHT_BOLD if bold else wx.FONTWEIGHT_NORMAL
    return wx.Font(size, fam, wx.FONTSTYLE_NORMAL, weight, False, "Consolas" if mono else "Segoe UI")


def _measure_text(text: str, font: wx.Font) -> tuple[int, int]:
    dc = wx.ScreenDC()
    dc.SetFont(font)
    return dc.GetTextExtent(text)


def enable_dark_titlebar(win: wx.Window) -> None:
    """Enable Windows 10/11 immersive dark title bar safely."""
    if sys.platform != "win32":
        return
    try:
        hwnd = win.GetHandle()
        val = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 1809)
            res = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), ctypes.c_int(attr),
                ctypes.byref(val), ctypes.sizeof(val),
            )
            if res == 0:
                break
    except Exception:
        pass


def enable_dark_scrollbars(win: wx.Window) -> None:
    """Apply Windows DarkMode_Explorer theme so native scrollbars blend cleanly."""
    if sys.platform != "win32":
        return
    try:
        hwnd = win.GetHandle()
        ctypes.windll.uxtheme.SetWindowTheme(ctypes.c_void_p(hwnd), "DarkMode_Explorer", None)
    except Exception:
        pass


class CardPanel(wx.Panel):
    """Elevated rounded-border card with zero flicker."""

    def __init__(self, parent: wx.Window, padding: int = 10, bg_outside: wx.Colour | None = None):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_PANEL)
        self._bg_outside = bg_outside or BG_APP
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
        dc.SetBackground(wx.Brush(self._bg_outside))
        dc.Clear()
        gc = wx.GraphicsContext.Create(dc)
        w, h = self.GetClientSize()
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_PANEL))
            gc.SetPen(wx.Pen(BORDER_SOFT, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 8)
        else:
            dc.SetBrush(wx.Brush(BG_PANEL))
            dc.SetPen(wx.Pen(BORDER_SOFT, 1))
            dc.DrawRectangle(0, 0, w, h)


class BadgePill(wx.Panel):
    """Tightly-sized colored status badge pill for header (GPU, JLCPCB tier)."""

    def __init__(self, parent: wx.Window, text: str = "", color: wx.Colour = TEXT_SECONDARY, height: int = 24):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._text = text
        self._color = color
        self._height = height
        self._font = ui_font(7, bold=True)
        self._update_min_size()
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def _update_min_size(self) -> None:
        tw, _ = _measure_text(self._text, self._font) if self._text else (20, 12)
        w = max(44, tw + 30)
        self.SetMinSize((w, self._height))
        self.SetSize((w, self._height))

    def set_badge(self, text: str, color: wx.Colour) -> None:
        self._text = text
        self._color = color
        self._update_min_size()
        if self.GetParent():
            self.GetParent().Layout()
        self.Refresh(False)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_PANEL
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        if not self._text:
            return
        w, h = self.GetClientSize()
        c = self._color
        fill = wx.Colour(c.Red(), c.Green(), c.Blue(), 28)
        edge = wx.Colour(c.Red(), c.Green(), c.Blue(), 110)
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(edge, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), h * 0.48)
            gc.SetBrush(wx.Brush(c))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawEllipse(9, h * 0.5 - 3, 6, 6)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(self._font)
        dc.SetTextForeground(c)
        _, th = dc.GetTextExtent(self._text)
        dc.DrawText(self._text, 20, max(1, (h - th) // 2))


class KPICard(wx.Panel):
    """Sleek compact horizontal-strip KPI card with subtle accent indicator."""

    def __init__(self, parent: wx.Window, title: str, initial: str = "—", accent: wx.Colour = TEXT_PRIMARY):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetMinSize((104, 46))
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
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_APP
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_PANEL))
            gc.SetPen(wx.Pen(BORDER_SOFT, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
            c = self._accent
            gc.SetBrush(wx.Brush(wx.Colour(c.Red(), c.Green(), c.Blue(), 210)))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(1, 8, 2.5, max(10, h - 16), 1.2)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(6, bold=True))
        dc.SetTextForeground(TEXT_MUTED)
        dc.DrawText(self._title.upper(), 11, 7)

        dc.SetFont(ui_font(11, bold=True))
        dc.SetTextForeground(self._accent)
        dc.DrawText(self._value, 11, 20)


class PillButton(wx.Panel):
    """Owner-drawn rounded flat button with crisp dark/emerald/cyan/danger styling."""

    def __init__(
        self,
        parent: wx.Window,
        label: str,
        primary: bool = False,
        variant: str = "",
        min_width: int = 88,
        height: int = 30,
    ):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._label = label
        self._variant = variant or ("primary" if primary else "default")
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

    def set_variant(self, variant: str) -> None:
        self._variant = variant
        self.Refresh(False)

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
            if 0 <= evt.GetX() <= w and 0 <= evt.GetY() <= h:
                cmd = wx.CommandEvent(wx.wxEVT_BUTTON, self.GetId())
                cmd.SetEventObject(self)
                wx.PostEvent(self, cmd)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_PANEL
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()

        w, h = self.GetClientSize()
        is_bold = self._variant in ("primary", "danger", "cyan")
        if not self._enabled:
            fill = wx.Colour(28, 34, 46)
            fg = TEXT_MUTED
            border = BORDER_SOFT
        elif self._variant == "primary":
            fill = ACCENT_COPPER_PRESSED if self._pressed else (ACCENT_COPPER_HOVER if self._hover else ACCENT_COPPER)
            fg = BG_APP
            border = fill
        elif self._variant == "success":
            fill = wx.Colour(34, 178, 126) if self._pressed else (ACCENT_PRIMARY_HOVER if self._hover else ACCENT_PRIMARY)
            fg = BG_APP
            border = fill
        elif self._variant == "danger":
            fill = wx.Colour(210, 62, 82) if self._pressed else (wx.Colour(255, 118, 134) if self._hover else ACCENT_ROSE)
            fg = BG_APP
            border = fill
        elif self._variant == "cyan":
            fill = wx.Colour(32, 152, 206) if self._pressed else (wx.Colour(104, 210, 255) if self._hover else ACCENT_CYAN)
            fg = BG_APP
            border = fill
        else:
            fill = BG_HOVER if self._hover else BG_ELEVATED
            fg = TEXT_PRIMARY
            border = ACCENT_COPPER if self._hover else BORDER

        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(border, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(8 if not is_bold else 9, bold=is_bold))
        dc.SetTextForeground(fg)
        tw, th = dc.GetTextExtent(self._label)
        dc.DrawText(self._label, max(4, (w - tw) // 2), max(1, (h - th) // 2))


class DarkToggleChip(wx.Panel):
    """Sleek rounded toggle chip with optional colored indicator dot."""

    def __init__(
        self,
        parent: wx.Window,
        label: str,
        checked: bool = True,
        dot_color: Optional[wx.Colour] = None,
        on_toggle: Optional[Callable[[bool], None]] = None,
        height: int = 24,
    ):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._label = label
        self._checked = checked
        self._dot_color = dot_color
        self._on_toggle = on_toggle
        self._hover = False
        self._height = height
        self._font = ui_font(7, bold=True)
        self._update_min_size()
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_ENTER_WINDOW, lambda e: self._set_hover(True))
        self.Bind(wx.EVT_LEAVE_WINDOW, lambda e: self._set_hover(False))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_click)

    def _set_hover(self, h: bool) -> None:
        self._hover = h
        self.Refresh(False)

    def _update_min_size(self) -> None:
        tw, _ = _measure_text(self._label, self._font)
        extra = 28 if self._dot_color else 18
        self.SetMinSize((max(42, tw + extra), self._height))

    def GetValue(self) -> bool:
        return self._checked

    def SetValue(self, val: bool) -> None:
        self._checked = bool(val)
        self.Refresh(False)

    def GetLabel(self) -> str:
        return self._label

    def SetLabel(self, label: str) -> None:
        self._label = label
        self._update_min_size()
        if self.GetParent():
            self.GetParent().Layout()
        self.Refresh(False)

    def _on_click(self, evt) -> None:
        if not self.IsEnabled():
            return
        self._checked = not self._checked
        self.Refresh(False)
        if self._on_toggle:
            self._on_toggle(self._checked)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_APP
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()

        accent = self._dot_color or ACCENT_PRIMARY
        if self._checked:
            fill = wx.Colour(accent.Red(), accent.Green(), accent.Blue(), 34)
            edge = wx.Colour(accent.Red(), accent.Green(), accent.Blue(), 145)
            fg = TEXT_PRIMARY
        else:
            fill = BG_HOVER if self._hover else BG_PANEL
            edge = BORDER
            fg = TEXT_MUTED

        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(edge, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
            tx = 9
            if self._dot_color:
                dc_col = accent if self._checked else TEXT_MUTED
                gc.SetBrush(wx.Brush(dc_col))
                gc.SetPen(wx.TRANSPARENT_PEN)
                gc.DrawEllipse(8, h * 0.5 - 3, 6, 6)
                tx = 19
        else:
            tx = 8

        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(self._font)
        dc.SetTextForeground(fg)
        _, th = dc.GetTextExtent(self._label)
        dc.DrawText(self._label, tx, max(1, (h - th) // 2))


class _DarkDropdownPopup(wx.PopupTransientWindow):
    def __init__(self, owner: "DarkDropdown"):
        super().__init__(owner, flags=wx.BORDER_NONE)
        self.owner = owner
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._hover_idx = owner._sel
        self._row_h = 26
        w = max(180, owner.GetSize().width)
        h = len(owner._items) * self._row_h + 6
        self.SetSize((w, h))
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_click)

    def _on_motion(self, evt) -> None:
        idx = (evt.GetY() - 3) // self._row_h
        if 0 <= idx < len(self.owner._items) and idx != self._hover_idx:
            self._hover_idx = idx
            self.Refresh(False)

    def _on_click(self, evt) -> None:
        idx = (evt.GetY() - 3) // self._row_h
        if 0 <= idx < len(self.owner._items):
            self.owner.SetSelection(idx, notify=True)
        self.Dismiss()

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        w, h = self.GetClientSize()
        dc.SetBrush(wx.Brush(BG_PANEL))
        dc.SetPen(wx.Pen(BORDER, 1))
        dc.DrawRectangle(0, 0, w, h)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(8))
        for i, item in enumerate(self.owner._items):
            ry = 3 + i * self._row_h
            if i == self._hover_idx:
                dc.SetBrush(wx.Brush(BG_HOVER))
                dc.SetPen(wx.TRANSPARENT_PEN)
                dc.DrawRectangle(3, ry, w - 6, self._row_h)
            dc.SetTextForeground(ACCENT_COPPER if i == self.owner._sel else TEXT_PRIMARY)
            _, th = dc.GetTextExtent(item)
            dc.DrawText(item, 10, ry + (self._row_h - th) // 2)


class DarkDropdown(wx.Panel):
    """Owner-drawn dark dropdown eliminating bright white native wx.Choice."""

    def __init__(
        self,
        parent: wx.Window,
        choices: List[str],
        selection: int = 0,
        on_change: Optional[Callable[[int], None]] = None,
        height: int = 28,
    ):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._items = list(choices)
        self._sel = max(0, min(selection, max(0, len(choices) - 1)))
        self._on_change = on_change
        self._hover = False
        self.SetMinSize((140, height))
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_ENTER_WINDOW, lambda e: self._set_hover(True))
        self.Bind(wx.EVT_LEAVE_WINDOW, lambda e: self._set_hover(False))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_open)

    def _set_hover(self, h: bool) -> None:
        self._hover = h
        self.Refresh(False)

    def GetSelection(self) -> int:
        return self._sel

    def GetStringSelection(self) -> str:
        return self._items[self._sel] if self._items else ""

    def SetSelection(self, idx: int, notify: bool = False) -> None:
        if not self._items:
            return
        idx = max(0, min(idx, len(self._items) - 1))
        changed = idx != self._sel
        self._sel = idx
        self.Refresh(False)
        if notify and changed and self._on_change:
            self._on_change(idx)

    def _on_open(self, evt) -> None:
        if not self._items:
            return
        pop = _DarkDropdownPopup(self)
        pos = self.ClientToScreen((0, self.GetSize().height + 2))
        pop.Position(pos, (0, 0))
        pop.Popup()

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_PANEL
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_HOVER if self._hover else BG_ELEVATED))
            gc.SetPen(wx.Pen(ACCENT_COPPER if self._hover else BORDER, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
            # Clean chevron
            cx, cy = w - 13, h * 0.5
            gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(TEXT_SECONDARY).Width(1.5).Cap(wx.CAP_ROUND)))
            gc.StrokeLine(cx - 4, cy - 2, cx, cy + 2)
            gc.StrokeLine(cx, cy + 2, cx + 4, cy - 2)
        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(8))
        dc.SetTextForeground(TEXT_PRIMARY)
        txt = self.GetStringSelection()
        # Ellipsize if narrow
        max_w = max(20, w - 30)
        while txt and dc.GetTextExtent(txt)[0] > max_w:
            txt = txt[:-2] + "…" if len(txt) > 3 else ""
        _, th = dc.GetTextExtent(txt)
        dc.DrawText(txt, 10, max(1, (h - th) // 2))


class DarkStepper(wx.Panel):
    """Owner-drawn dark numeric stepper (−  value  +) replacing white wx.SpinCtrlDouble."""

    def __init__(
        self,
        parent: wx.Window,
        value: float,
        min_val: float,
        max_val: float,
        inc: float = 0.05,
        decimals: int = 2,
        on_change: Optional[Callable[[float], None]] = None,
        height: int = 26,
    ):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._val = max(min_val, min(max_val, value))
        self._min = min_val
        self._max = max_val
        self._inc = inc
        self._dec = decimals
        self._on_change = on_change
        self._hover_zone = 0  # -1 minus, 0 center, +1 plus
        self.SetMinSize((106, height))
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEAVE_WINDOW, lambda e: self._set_zone(9))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_click)
        self.Bind(wx.EVT_MOUSEWHEEL, self._on_wheel)

    def _set_zone(self, z: int) -> None:
        if z != self._hover_zone:
            self._hover_zone = z
            self.Refresh(False)

    def GetValue(self) -> float:
        return self._val

    def SetValue(self, v: float, notify: bool = False) -> None:
        nv = round(max(self._min, min(self._max, float(v))), self._dec + 1)
        changed = abs(nv - self._val) > 1e-6
        self._val = nv
        self.Refresh(False)
        if notify and changed and self._on_change:
            self._on_change(self._val)

    def _on_motion(self, evt) -> None:
        w = self.GetClientSize().width
        x = evt.GetX()
        if x < 24:
            self._set_zone(-1)
        elif x > w - 24:
            self._set_zone(1)
        else:
            self._set_zone(0)

    def _on_click(self, evt) -> None:
        w = self.GetClientSize().width
        x = evt.GetX()
        if x < 24:
            self.SetValue(self._val - self._inc, notify=True)
        elif x > w - 24:
            self.SetValue(self._val + self._inc, notify=True)

    def _on_wheel(self, evt) -> None:
        step = self._inc if evt.GetWheelRotation() > 0 else -self._inc
        self.SetValue(self._val + step, notify=True)

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_PANEL
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_ELEVATED))
            gc.SetPen(wx.Pen(BORDER, 1))
            gc.DrawRoundedRectangle(0.5, 0.5, max(1, w - 1), max(1, h - 1), 6)
            if self._hover_zone == -1:
                gc.SetBrush(wx.Brush(BG_HOVER))
                gc.SetPen(wx.TRANSPARENT_PEN)
                gc.DrawRoundedRectangle(1, 1, 23, h - 2, 5)
            elif self._hover_zone == 1:
                gc.SetBrush(wx.Brush(BG_HOVER))
                gc.SetPen(wx.TRANSPARENT_PEN)
                gc.DrawRoundedRectangle(w - 24, 1, 23, h - 2, 5)
            gc.SetPen(wx.Pen(BORDER_SOFT, 1))
            gc.StrokeLine(24, 4, 24, h - 4)
            gc.StrokeLine(w - 24, 4, w - 24, h - 4)

        dc.SetBackgroundMode(wx.TRANSPARENT)
        dc.SetFont(ui_font(9, bold=True))
        dc.SetTextForeground(TEXT_PRIMARY if self._hover_zone == -1 else TEXT_SECONDARY)
        dc.DrawText("−", 8, max(0, (h - 16) // 2))
        dc.SetTextForeground(TEXT_PRIMARY if self._hover_zone == 1 else TEXT_SECONDARY)
        dc.DrawText("+", w - 16, max(0, (h - 16) // 2))

        dc.SetFont(ui_font(8, bold=True, mono=True))
        dc.SetTextForeground(TEXT_PRIMARY)
        txt = f"{self._val:.{self._dec}f}"
        tw, th = dc.GetTextExtent(txt)
        dc.DrawText(txt, max(24, (w - tw) // 2), max(1, (h - th) // 2))


class DarkTabBar(wx.Panel):
    """Sleek dark underline tab bar replacing bright white Windows wx.Notebook."""

    def __init__(self, parent: wx.Window, tabs: List[str], on_select: Callable[[int], None], height: int = 32):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self._tabs = list(tabs)
        self._sel = 0
        self._hover = -1
        self._on_select = on_select
        self._rects: List[tuple[int, int]] = []
        self.SetMinSize((-1, height))
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEAVE_WINDOW, lambda e: self._set_hover(-1))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_click)

    def _set_hover(self, idx: int) -> None:
        if idx != self._hover:
            self._hover = idx
            self.Refresh(False)

    def SetSelection(self, idx: int) -> None:
        if 0 <= idx < len(self._tabs):
            self._sel = idx
            self.Refresh(False)

    def _hit(self, x: int) -> int:
        for i, (x0, x1) in enumerate(self._rects):
            if x0 <= x <= x1:
                return i
        return -1

    def _on_motion(self, evt) -> None:
        self._set_hover(self._hit(evt.GetX()))

    def _on_click(self, evt) -> None:
        idx = self._hit(evt.GetX())
        if idx >= 0:
            self._sel = idx
            self.Refresh(False)
            self._on_select(idx)

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        w, h = self.GetClientSize()
        dc.SetBackground(wx.Brush(BG_PANEL))
        dc.Clear()
        dc.SetPen(wx.Pen(BORDER_SOFT, 1))
        dc.DrawLine(0, h - 1, w, h - 1)

        self._rects.clear()
        dc.SetBackgroundMode(wx.TRANSPARENT)
        x = 8
        for i, label in enumerate(self._tabs):
            is_sel = i == self._sel
            dc.SetFont(ui_font(8, bold=is_sel))
            tw, th = dc.GetTextExtent(label)
            tab_w = tw + 24
            self._rects.append((x, x + tab_w))
            if is_sel:
                dc.SetBrush(wx.Brush(BG_ELEVATED))
                dc.SetPen(wx.TRANSPARENT_PEN)
                dc.DrawRectangle(x, 4, tab_w, h - 5)
                dc.SetBrush(wx.Brush(ACCENT_COPPER))
                dc.DrawRectangle(x + 4, h - 3, tab_w - 8, 2)
                dc.SetTextForeground(TEXT_PRIMARY)
            elif i == self._hover:
                dc.SetBrush(wx.Brush(wx.Colour(32, 36, 48)))
                dc.SetPen(wx.TRANSPARENT_PEN)
                dc.DrawRectangle(x, 4, tab_w, h - 5)
                dc.SetTextForeground(TEXT_PRIMARY)
            else:
                dc.SetTextForeground(TEXT_SECONDARY)
            dc.DrawText(label, x + 12, max(2, (h - th) // 2))
            x += tab_w + 4


class DarkProgressBar(wx.Panel):
    """Sleek 4px rounded progress bar on dark track."""

    def __init__(self, parent: wx.Window, height: int = 5):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetMinSize((-1, height))
        self._val = 0
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def SetValue(self, val: int) -> None:
        self._val = max(0, min(100, int(val)))
        self.Refresh(False)

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_APP
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(BG_ELEVATED))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(0, 0, w, h, h * 0.5)
            if self._val > 0:
                fw = max(h, w * (self._val / 100.0))
                gc.SetBrush(wx.Brush(ACCENT_COPPER))
                gc.DrawRoundedRectangle(0, 0, fw, h, h * 0.5)


class DarkDrawerSash(wx.Panel):
    """Sleek 6px dark draggable sash resizing the bottom inspector drawer."""

    def __init__(self, parent: wx.Window, on_drag: Callable[[int], None]):
        super().__init__(parent)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetMinSize((-1, 6))
        self.SetCursor(wx.Cursor(wx.CURSOR_SIZENS))
        self._on_drag = on_drag
        self._dragging = False
        self._last_y = 0
        self._hover = False
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_ENTER_WINDOW, lambda e: self._set_hover(True))
        self.Bind(wx.EVT_LEAVE_WINDOW, lambda e: self._set_hover(False))
        self.Bind(wx.EVT_LEFT_DOWN, self._on_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)
        self.Bind(wx.EVT_MOTION, self._on_motion)

    def _set_hover(self, h: bool) -> None:
        self._hover = h
        self.Refresh(False)

    def _on_down(self, evt) -> None:
        self._dragging = True
        self._last_y = self.ClientToScreen(evt.GetPosition()).y
        self.CaptureMouse()

    def _on_up(self, evt) -> None:
        self._dragging = False
        if self.HasCapture():
            self.ReleaseMouse()

    def _on_motion(self, evt) -> None:
        if not self._dragging:
            return
        sy = self.ClientToScreen(evt.GetPosition()).y
        dy = sy - self._last_y
        if dy != 0:
            self._last_y = sy
            self._on_drag(dy)

    def _on_paint(self, evt) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_APP))
        dc.Clear()
        w, h = self.GetClientSize()
        dc.SetPen(wx.Pen(ACCENT_COPPER if (self._hover or self._dragging) else BORDER_SOFT, 1))
        dc.DrawLine(0, h // 2, w, h // 2)
        # Subtle centered grip pill
        gc = wx.GraphicsContext.Create(dc)
        if gc is not None:
            gc.SetBrush(wx.Brush(ACCENT_COPPER if (self._hover or self._dragging) else BORDER))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(w * 0.5 - 22, 1.5, 44, 3, 1.5)


class FullFlowPanel(wx.Panel):
    """Two-row Ohmies step strip + hero Copper 'EXECUTE FULL FLOW' button.

    Row 1: 4 clickable stage cards (01 PLACE, 02 ROUTE, 03 POUR, 04 SILK)
    Row 2: Full-width rounded Copper CTA button with blue vector arrow badge
    """

    STEPS = [("01", "PLACE"), ("02", "ROUTE"), ("03", "POUR"), ("04", "SILK")]

    def __init__(
        self,
        parent: wx.Window,
        on_execute: Callable[[], None],
        on_step: Optional[Callable[[int], None]] = None,
    ):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_APP)
        self.SetMinSize((420, 94))
        self._on_execute = on_execute
        self._on_step = on_step
        self._active_idx = 0       # highlighted copper card (default 01 PLACE like mockup)
        self._done_indices: set[int] = set()
        self._running = False
        self._enabled_steps = [True, True, True, True]
        self._hover_part = -1      # -1 none, 0..3 step cards, 10 execute button
        self._pressed_part = -1
        self._step_rects: List[tuple[float, float, float, float]] = []
        self._cta_rect: tuple[float, float, float, float] = (0, 0, 0, 0)
        self.SetCursor(wx.Cursor(wx.CURSOR_HAND))

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_LEAVE_WINDOW, self._on_leave)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)

    def set_running(self, running: bool, active_idx: int = 0) -> None:
        self._running = running
        if running:
            self._active_idx = active_idx
        self.Refresh(False)

    def set_active_step(self, idx: int) -> None:
        self._active_idx = max(0, min(3, idx))
        self.Refresh(False)

    def mark_step_done(self, idx: int, done: bool = True) -> None:
        if done:
            self._done_indices.add(idx)
        else:
            self._done_indices.discard(idx)
        self.Refresh(False)

    def reset_done(self) -> None:
        self._done_indices.clear()
        self.Refresh(False)

    def set_step_enabled(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < 4:
            self._enabled_steps[idx] = bool(enabled)
            self.Refresh(False)

    def _hit(self, x: int, y: int) -> int:
        for i, (rx, ry, rw, rh) in enumerate(self._step_rects):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return i if (not self._running and self._enabled_steps[i]) else -1
        cx, cy, cw, ch = self._cta_rect
        if cx <= x <= cx + cw and cy <= y <= cy + ch:
            return 10
        return -1

    def _on_motion(self, evt) -> None:
        h = self._hit(evt.GetX(), evt.GetY())
        if h != self._hover_part:
            self._hover_part = h
            self.SetCursor(wx.Cursor(wx.CURSOR_HAND if h >= 0 else wx.CURSOR_ARROW))
            self.Refresh(False)

    def _on_leave(self, evt) -> None:
        self._hover_part = -1
        self._pressed_part = -1
        self.Refresh(False)

    def _on_down(self, evt) -> None:
        h = self._hit(evt.GetX(), evt.GetY())
        if h >= 0:
            self._pressed_part = h
            self.CaptureMouse()
            self.Refresh(False)

    def _on_up(self, evt) -> None:
        if self.HasCapture():
            self.ReleaseMouse()
        was = self._pressed_part
        self._pressed_part = -1
        self.Refresh(False)
        if was < 0:
            return
        if self._hit(evt.GetX(), evt.GetY()) != was:
            return
        if was == 10:
            self._on_execute()
        elif 0 <= was < 4 and self._on_step:
            self._active_idx = was
            self.Refresh(False)
            self._on_step(was)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        dc = wx.AutoBufferedPaintDC(self)
        pbg = self.GetParent().GetBackgroundColour() if self.GetParent() else BG_APP
        dc.SetBackground(wx.Brush(pbg))
        dc.Clear()
        w, h = self.GetClientSize()
        gc = wx.GraphicsContext.Create(dc)
        if gc is None:
            return

        gap = 6.0
        row_gap = 8.0
        step_h = max(38.0, (h - row_gap) * 0.50)
        cta_y = step_h + row_gap
        cta_h = max(34.0, h - cta_y)
        card_w = (w - gap * 3.0) / 4.0

        self._step_rects.clear()
        dc.SetBackgroundMode(wx.TRANSPARENT)

        for i, (num, title) in enumerate(self.STEPS):
            rx = i * (card_w + gap)
            ry = 0.0
            self._step_rects.append((rx, ry, card_w, step_h))
            is_active = (i == self._active_idx)
            is_done = (i in self._done_indices) and not is_active
            is_hover = (self._hover_part == i)
            is_press = (self._pressed_part == i)
            enabled = self._enabled_steps[i]

            if is_active:
                fill = ACCENT_COPPER_PRESSED if is_press else (ACCENT_COPPER_HOVER if is_hover else ACCENT_COPPER)
                border = wx.Colour(255, 168, 84) if not is_press else ACCENT_COPPER
                num_col = BG_APP
                lbl_col = TEXT_PRIMARY
            elif is_done:
                fill = BG_HOVER if is_hover else BG_PANEL
                border = ACCENT_PRIMARY
                num_col = ACCENT_PRIMARY
                lbl_col = TEXT_PRIMARY
            else:
                fill = BG_HOVER if is_hover else BG_PANEL
                border = ACCENT_COPPER if is_hover else BORDER
                num_col = ACCENT_COPPER if enabled else TEXT_MUTED
                lbl_col = TEXT_PRIMARY if enabled else TEXT_MUTED

            gc.SetBrush(wx.Brush(fill))
            gc.SetPen(wx.Pen(border, 1))
            gc.DrawRoundedRectangle(rx + 0.5, ry + 0.5, max(1.0, card_w - 1.0), max(1.0, step_h - 1.0), 9)

            # Number (top-left)
            dc.SetFont(ui_font(8, bold=True))
            dc.SetTextForeground(num_col)
            dc.DrawText(f"{num} ✓" if is_done else num, int(rx + 12), int(ry + 6))

            # Label (bottom-left)
            dc.SetFont(ui_font(9, bold=True))
            dc.SetTextForeground(lbl_col)
            dc.DrawText(title, int(rx + 12), int(ry + step_h - 21))

        # Row 2: Full-width hero Copper CTA button
        self._cta_rect = (0.0, cta_y, float(w), cta_h)
        is_cta_hover = (self._hover_part == 10)
        is_cta_press = (self._pressed_part == 10)
        if self._running:
            c_fill = wx.Colour(210, 62, 82) if is_cta_press else (wx.Colour(255, 118, 134) if is_cta_hover else ACCENT_ROSE)
            c_border = c_fill
            cta_text = "STOP FULL FLOW"
        else:
            c_fill = ACCENT_COPPER_PRESSED if is_cta_press else (ACCENT_COPPER_HOVER if is_cta_hover else ACCENT_COPPER)
            c_border = wx.Colour(255, 168, 84) if not is_cta_press else ACCENT_COPPER
            cta_text = "EXECUTE FULL FLOW"

        gc.SetBrush(wx.Brush(c_fill))
        gc.SetPen(wx.Pen(c_border, 1))
        gc.DrawRoundedRectangle(0.5, cta_y + 0.5, max(1.0, w - 1.0), max(1.0, cta_h - 1.0), 9)

        dc.SetFont(ui_font(10, bold=True))
        dc.SetTextForeground(BG_APP)
        tw, th = dc.GetTextExtent(cta_text)
        badge_sz = 18.0
        total_w = tw + (8.0 + badge_sz if not self._running else 20.0)
        tx = (w - total_w) * 0.5
        ty = cta_y + (cta_h - th) * 0.5
        dc.DrawText(cta_text, int(tx), int(ty))

        bx = tx + tw + 8.0
        by = cta_y + (cta_h - badge_sz) * 0.5
        if self._running:
            gc.SetBrush(wx.Brush(BG_APP))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(bx + 3.0, by + 3.0, 12.0, 12.0, 2.0)
        else:
            # Crisp blue vector rounded square + white ↗ arrow (matches mockup)
            gc.SetBrush(wx.Brush(ACCENT_BLUE))
            gc.SetPen(wx.TRANSPARENT_PEN)
            gc.DrawRoundedRectangle(bx, by, badge_sz, badge_sz, 3.5)
            gc.SetPen(gc.CreatePen(wx.GraphicsPenInfo(TEXT_PRIMARY).Width(2.0).Cap(wx.CAP_ROUND).Join(wx.JOIN_ROUND)))
            gc.StrokeLine(bx + 5.0, by + 13.0, bx + 13.0, by + 5.0)
            gc.StrokeLine(bx + 7.5, by + 5.0, bx + 13.0, by + 5.0)
            gc.StrokeLine(bx + 13.0, by + 5.0, bx + 13.0, by + 10.5)
