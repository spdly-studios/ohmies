"""Standalone dark-themed Ohmies 3D RT path-tracing viewer window (wxPython + WGPU)."""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import wx

from ..raytracer.engine import (
    LIGHTING_PRESETS,
    MASK_PRESETS,
    CameraState,
    RenderSettings,
    RenderStats,
    RTXRaytracerEngine,
    load_scene_for_board,
)
from ..raytracer.glb_loader import SceneData
from .theme import (
    ACCENT_AMBER,
    ACCENT_COPPER,
    ACCENT_CYAN,
    ACCENT_PRIMARY,
    ACCENT_ROSE,
    BG_APP,
    BG_CANVAS,
    BG_ELEVATED,
    BG_PANEL,
    BORDER_SOFT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    BadgePill,
    CardPanel,
    DarkDropdown,
    DarkProgressBar,
    DarkStepper,
    DarkToggleChip,
    PillButton,
    enable_dark_titlebar,
    ui_font,
)


def _get_physical_client_size(win: wx.Window) -> Tuple[int, int]:
    """Return exact physical pixel size on Windows (prevents HiDPI double-scaling blur)."""
    if sys.platform == "win32":
        try:
            class _RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

            rect = _RECT()
            hwnd = int(win.GetHandle())
            if hwnd and ctypes.windll.user32.GetClientRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            pass
    cw, ch = win.GetClientSize()
    return int(cw), int(ch)


def _clamp_window_size(win: wx.Window, desired: Tuple[int, int], min_size: Tuple[int, int]) -> Tuple[int, int]:
    """Clamp initial window size to usable monitor work area (never hides behind taskbar)."""
    w, h = desired
    try:
        idx = wx.Display.GetFromWindow(win)
        if idx == wx.NOT_FOUND:
            idx = 0
        area = wx.Display(idx).GetClientArea()
        if area.width > 0 and area.height > 0:
            w = min(w, max(min_size[0], int(area.width * 0.94)))
            h = min(h, max(min_size[1], int(area.height * 0.92)))
    except Exception:
        pass
    return (max(min_size[0], w), max(min_size[1], h))


class _RTViewport(wx.Panel):
    """Interactive orbit/pan/zoom canvas displaying the progressive GPU path-traced buffer."""

    def __init__(self, parent: wx.Window, on_camera_change: Callable[[bool], None], on_fit: Callable[[], None]):
        super().__init__(parent, style=wx.FULL_REPAINT_ON_RESIZE | wx.BORDER_NONE)
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.SetBackgroundColour(BG_CANVAS)
        self.SetMinSize((360, 260))

        self._on_camera_change = on_camera_change
        self._on_fit = on_fit
        self._camera = CameraState()
        self._bitmap: Optional[wx.Bitmap] = None
        self._swapchain_mode = False
        self._overlay_text = "Initializing RTX Path Tracer..."
        self._dragging = False
        self._panning = False
        self._last_pos = (0, 0)

        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        self.Bind(wx.EVT_PAINT, self._on_paint)
        self.Bind(wx.EVT_LEFT_DOWN, self._on_left_down)
        self.Bind(wx.EVT_LEFT_UP, self._on_up)
        self.Bind(wx.EVT_MIDDLE_DOWN, self._on_middle_down)
        self.Bind(wx.EVT_MIDDLE_UP, self._on_up)
        self.Bind(wx.EVT_RIGHT_DOWN, self._on_middle_down)
        self.Bind(wx.EVT_RIGHT_UP, self._on_up)
        self.Bind(wx.EVT_MOTION, self._on_motion)
        self.Bind(wx.EVT_MOUSEWHEEL, self._on_wheel)
        self.Bind(wx.EVT_MOUSE_CAPTURE_LOST, self._on_capture_lost)
        self.Bind(wx.EVT_LEFT_DCLICK, lambda e: self._on_fit())

    @property
    def camera(self) -> CameraState:
        return self._camera

    def set_frame(self, rgba: np.ndarray, overlay: str = "") -> None:
        h, w = rgba.shape[0], rgba.shape[1]
        rgb = np.ascontiguousarray(rgba[:, :, :3])
        img = wx.Image(w, h, rgb.tobytes())
        self._bitmap = wx.Bitmap(img)
        if overlay:
            self._overlay_text = overlay
        self.Refresh(False)

    def set_status_overlay(self, text: str) -> None:
        self._overlay_text = text
        self.Refresh(False)

    def _on_left_down(self, evt: wx.MouseEvent) -> None:
        self._dragging = True
        self._panning = bool(evt.ShiftDown())
        self._last_pos = (evt.GetX(), evt.GetY())
        if not self.HasCapture():
            self.CaptureMouse()

    def _on_middle_down(self, evt: wx.MouseEvent) -> None:
        self._dragging = True
        self._panning = True
        self._last_pos = (evt.GetX(), evt.GetY())
        if not self.HasCapture():
            self.CaptureMouse()

    def _on_up(self, evt: wx.MouseEvent) -> None:
        if self.HasCapture():
            self.ReleaseMouse()
        was_active = self._dragging
        self._dragging = False
        self._panning = False
        if was_active:
            self._on_camera_change(False)

    def _on_capture_lost(self, evt: wx.MouseCaptureLostEvent) -> None:
        self._dragging = False
        self._panning = False

    def _on_motion(self, evt: wx.MouseEvent) -> None:
        if not self._dragging:
            return
        x, y = evt.GetX(), evt.GetY()
        dx = x - self._last_pos[0]
        dy = y - self._last_pos[1]
        self._last_pos = (x, y)
        if dx == 0 and dy == 0:
            return

        if self._panning:
            _, vh = self.GetClientSize()
            self._camera.pan(dx, dy, viewport_h=max(1.0, float(vh)))
        else:
            # Zero-roll turntable orbit matching KiCad/Blender drag direction
            # Drag right -> board turns right; drag down -> board tilts down toward viewer
            sens = 0.0068 / max(1.0, float(self.GetContentScaleFactor()))
            self._camera.orbit(-dx * sens, dy * sens)
        self._on_camera_change(True)

    def _on_wheel(self, evt: wx.MouseEvent) -> None:
        steps = evt.GetWheelRotation() / max(1.0, float(evt.GetWheelDelta()))
        cw, ch = self.GetClientSize()
        self._camera.zoom_at(steps, evt.GetX(), evt.GetY(), max(1.0, float(cw)), max(1.0, float(ch)))
        self._on_camera_change(True)

    def set_swapchain_mode(self, enabled: bool) -> None:
        self._swapchain_mode = bool(enabled)

    def _on_paint(self, evt: wx.PaintEvent) -> None:
        if self._swapchain_mode:
            wx.PaintDC(self)
            return
        dc = wx.AutoBufferedPaintDC(self)
        dc.SetBackground(wx.Brush(BG_CANVAS))
        dc.Clear()
        cw, ch = self.GetClientSize()
        if self._bitmap is not None and self._bitmap.IsOk():
            bw, bh = self._bitmap.GetWidth(), self._bitmap.GetHeight()
            if bw == cw and bh == ch:
                dc.DrawBitmap(self._bitmap, 0, 0, False)
            else:
                scaled = self._bitmap.ConvertToImage().Scale(max(1, cw), max(1, ch), wx.IMAGE_QUALITY_BILINEAR)
                dc.DrawBitmap(wx.Bitmap(scaled), 0, 0, False)
        if self._overlay_text:
            gc = wx.GraphicsContext.Create(dc)
            dc.SetFont(ui_font(8, mono=True))
            tw, th = dc.GetTextExtent(self._overlay_text)
            px, py = 12, ch - th - 14
            if gc is not None:
                gc.SetBrush(wx.Brush(wx.Colour(11, 11, 11, 195)))
                gc.SetPen(wx.Pen(BORDER_SOFT, 1))
                gc.DrawRoundedRectangle(px - 6, py - 4, tw + 16, th + 8, 6)
            dc.SetBackgroundMode(wx.TRANSPARENT)
            dc.SetTextForeground(TEXT_SECONDARY)
            dc.DrawText(self._overlay_text, px + 2, py)


class Ohmies3DWindow(wx.Frame):
    """Standalone Ohmies 3D Raytracing Viewer window."""

    def __init__(
        self,
        parent: Optional[wx.Window] = None,
        board_path: Optional[str | Path] = None,
        board_model=None,
        reload_callback: Optional[Callable[[], Tuple[Optional[Path], object]]] = None,
    ):
        super().__init__(
            parent,
            title="Ohmies 3D RT — Progressive GPU Path Tracer",
            size=(1340, 820),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self.SetMinSize((760, 480))
        self.SetSize(_clamp_window_size(self, (1340, 820), (760, 480)))
        self.SetBackgroundColour(BG_APP)
        enable_dark_titlebar(self)

        # Icon if present
        icon_path = Path(__file__).resolve().parent.parent.parent / "resources" / "ohmies_3d_icon.png"
        if icon_path.exists():
            try:
                self.SetIcon(wx.Icon(str(icon_path), wx.BITMAP_TYPE_PNG))
            except Exception:
                pass

        self._board_path: Optional[Path] = Path(board_path) if board_path else None
        self._board_model = board_model
        self._reload_callback = reload_callback
        self._scene: Optional[SceneData] = None
        self._settings = RenderSettings(width=860, height=580, max_bounces=3, max_spp=128)
        self._engine = RTXRaytracerEngine()
        self._swapchain_attached = False
        self._interacting = False
        self._last_interact_ts = 0.0
        self._needs_reset = True
        self._loading = False
        self._closed = False
        self._render_scale = 1.00
        self._last_stats = RenderStats()
        self._last_telemetry_ts = 0.0

        self._build_ui()
        self.CentreOnScreen()
        self._viewport.Bind(wx.EVT_SIZE, self._on_resize)
        self.Bind(wx.EVT_SIZE, self._on_frame_size)
        self.Bind(wx.EVT_MAXIMIZE, self._on_window_state)
        self.Bind(wx.EVT_ICONIZE, self._on_iconize)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)
        self._timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_tick, self._timer)
        self.Bind(wx.EVT_CLOSE, self._on_close)

        # Load scene asynchronously so the dark window pops immediately
        self._load_scene_async(self._board_path, self._board_model)
        self._timer.Start(12)

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)

        # Top header bar (responsive — hides subtitle and shortens GPU badge on narrow windows)
        self._header = wx.Panel(self)
        self._header.SetBackgroundColour(BG_PANEL)
        hs = wx.BoxSizer(wx.HORIZONTAL)
        title = wx.StaticText(self._header, label="OHMIES 3D RT")
        title.SetFont(ui_font(11, bold=True))
        title.SetForegroundColour(TEXT_PRIMARY)
        self._hdr_sub = wx.StaticText(self._header, label="PROGRESSIVE PBR PATH TRACER")
        self._hdr_sub.SetFont(ui_font(7, bold=True))
        self._hdr_sub.SetForegroundColour(ACCENT_COPPER)
        hs.Add(title, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 14)
        hs.Add(self._hdr_sub, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 10)
        hs.AddStretchSpacer(1)

        self._gpu_full_label = (
            f"{self._engine.device_name[:30]} · {self._engine.backend_name}"
            if self._engine.gpu_available
            else "NO GPU ADAPTER"
        )
        self._gpu_short_label = (
            self._engine.device_name.replace("NVIDIA GeForce ", "")[:18]
            if self._engine.gpu_available
            else "NO GPU"
        )
        self._gpu_col = ACCENT_PRIMARY if self._engine.gpu_available else ACCENT_ROSE
        self._gpu_badge = BadgePill(self._header, self._gpu_full_label, self._gpu_col)
        hs.Add(self._gpu_badge, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        self._scene_badge = BadgePill(self._header, "LOADING...", ACCENT_AMBER)
        hs.Add(self._scene_badge, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        self._header.SetSizer(hs)
        self._header.SetMinSize((-1, 44))
        self._gpu_compact = False
        root.Add(self._header, 0, wx.EXPAND)

        # Divider
        div = wx.Panel(self)
        div.SetBackgroundColour(BORDER_SOFT)
        div.SetMinSize((-1, 1))
        root.Add(div, 0, wx.EXPAND)

        # Main split: viewport left + scrollable control sidebar right
        body = wx.BoxSizer(wx.HORIZONTAL)

        self._viewport = _RTViewport(self, self._on_camera_change, self._fit_camera)
        body.Add(self._viewport, 1, wx.EXPAND | wx.ALL, 10)

        self._sidebar = wx.ScrolledWindow(self, style=wx.VSCROLL)
        self._sidebar.ShowScrollbars(wx.SHOW_SB_NEVER, wx.SHOW_SB_DEFAULT)
        self._sidebar.SetScrollRate(0, 14)
        self._sidebar.SetBackgroundColour(BG_APP)
        self._sidebar.SetMinSize((316, -1))
        self._sidebar.SetMaxSize((316, -1))
        sidebar = self._sidebar
        ss = wx.BoxSizer(wx.VERTICAL)

        # --- Telemetry Card ---
        c_stat = CardPanel(sidebar, padding=10)
        self._lbl_status = wx.StaticText(c_stat, label="Preparing scene...")
        self._lbl_status.SetFont(ui_font(8, bold=True))
        self._lbl_status.SetForegroundColour(TEXT_PRIMARY)
        c_stat.add(self._lbl_status, 0, wx.EXPAND | wx.BOTTOM, 4)

        self._lbl_metrics = wx.StaticText(c_stat, label="SPP: 0 / 128   |   -- ms/frame\nTriangles: --   |   BVH: --")
        self._lbl_metrics.SetFont(ui_font(7, mono=True))
        self._lbl_metrics.SetForegroundColour(TEXT_SECONDARY)
        c_stat.add(self._lbl_metrics, 0, wx.EXPAND | wx.BOTTOM, 6)

        self._prog = DarkProgressBar(c_stat, height=5)
        c_stat.add(self._prog, 0, wx.EXPAND)
        ss.Add(c_stat, 0, wx.EXPAND | wx.BOTTOM, 8)

        # --- Camera Presets Card ---
        c_cam = CardPanel(sidebar, padding=10)
        self._add_section_label(c_cam, "CAMERA")
        row1 = wx.BoxSizer(wx.HORIZONTAL)
        for label, yaw, pitch in [("Iso", 38, 42), ("Top", 0, 90), ("Bottom", 0, -90)]:
            b = PillButton(c_cam, label, min_width=64, height=26)
            b.Bind(wx.EVT_BUTTON, lambda e, y=yaw, p=pitch: self._set_cam_preset(y, p))
            row1.Add(b, 1, wx.EXPAND | wx.RIGHT, 4)
        c_cam.add(row1, 0, wx.EXPAND | wx.BOTTOM, 4)

        row2 = wx.BoxSizer(wx.HORIZONTAL)
        for label, yaw, pitch in [("Front", 0, 12), ("Side", 90, 16)]:
            b = PillButton(c_cam, label, min_width=64, height=26)
            b.Bind(wx.EVT_BUTTON, lambda e, y=yaw, p=pitch: self._set_cam_preset(y, p))
            row2.Add(b, 1, wx.EXPAND | wx.RIGHT, 4)
        b_fit = PillButton(c_cam, "Fit", variant="cyan", min_width=64, height=26)
        b_fit.Bind(wx.EVT_BUTTON, lambda e: self._fit_camera())
        row2.Add(b_fit, 1, wx.EXPAND)
        c_cam.add(row2, 0, wx.EXPAND)
        ss.Add(c_cam, 0, wx.EXPAND | wx.BOTTOM, 8)

        # --- Look & Materials Card ---
        c_mat = CardPanel(sidebar, padding=10)
        self._add_section_label(c_mat, "MATERIALS & LIGHTING")

        self._add_field_label(c_mat, "Solder Mask Preset")
        mask_names = list(MASK_PRESETS.keys())
        self._dd_mask = DarkDropdown(c_mat, mask_names, selection=0, on_change=self._on_look_change)
        c_mat.add(self._dd_mask, 0, wx.EXPAND | wx.BOTTOM, 8)

        self._add_field_label(c_mat, "Studio Lighting")
        light_names = list(LIGHTING_PRESETS.keys())
        self._dd_light = DarkDropdown(c_mat, light_names, selection=0, on_change=self._on_look_change)
        c_mat.add(self._dd_light, 0, wx.EXPAND | wx.BOTTOM, 8)

        row_exp = wx.BoxSizer(wx.HORIZONTAL)
        self._add_inline_label(c_mat, row_exp, "Exposure")
        self._st_exp = DarkStepper(c_mat, 0.95, 0.30, 3.00, inc=0.10, decimals=2, on_change=self._on_post_change)
        row_exp.Add(self._st_exp, 0, wx.ALIGN_CENTER_VERTICAL)
        c_mat.add(row_exp, 0, wx.EXPAND | wx.BOTTOM, 6)

        row_cu = wx.BoxSizer(wx.HORIZONTAL)
        self._add_inline_label(c_mat, row_cu, "Copper Roughness")
        self._st_cu = DarkStepper(c_mat, 0.70, 0.20, 2.00, inc=0.10, decimals=2, on_change=self._on_look_change)
        row_cu.Add(self._st_cu, 0, wx.ALIGN_CENTER_VERTICAL)
        c_mat.add(row_cu, 0, wx.EXPAND)
        ss.Add(c_mat, 0, wx.EXPAND | wx.BOTTOM, 8)

        # --- Path Tracing Quality Card ---
        c_q = CardPanel(sidebar, padding=10)
        self._add_section_label(c_q, "RAYTRACING QUALITY")

        row_b = wx.BoxSizer(wx.HORIZONTAL)
        self._add_inline_label(c_q, row_b, "Max Bounces")
        self._st_bounces = DarkStepper(c_q, 3, 1, 6, inc=1, decimals=0, on_change=self._on_look_change)
        row_b.Add(self._st_bounces, 0, wx.ALIGN_CENTER_VERTICAL)
        c_q.add(row_b, 0, wx.EXPAND | wx.BOTTOM, 6)

        row_spp = wx.BoxSizer(wx.HORIZONTAL)
        self._add_inline_label(c_q, row_spp, "Target SPP")
        self._st_spp = DarkStepper(c_q, 128, 16, 512, inc=32, decimals=0, on_change=self._on_post_change)
        row_spp.Add(self._st_spp, 0, wx.ALIGN_CENTER_VERTICAL)
        c_q.add(row_spp, 0, wx.EXPAND | wx.BOTTOM, 6)

        row_sc = wx.BoxSizer(wx.HORIZONTAL)
        self._add_inline_label(c_q, row_sc, "Render Scale")
        self._st_scale = DarkStepper(c_q, 1.00, 0.40, 1.00, inc=0.10, decimals=2, on_change=self._on_look_change)
        row_sc.Add(self._st_scale, 0, wx.ALIGN_CENTER_VERTICAL)
        c_q.add(row_sc, 0, wx.EXPAND | wx.BOTTOM, 8)

        chip_row = wx.WrapSizer(wx.HORIZONTAL)
        self._chip_denoise = DarkToggleChip(c_q, "GPU Denoiser", checked=True, dot_color=ACCENT_CYAN, on_toggle=lambda v: self._on_post_change(v))
        chip_row.Add(self._chip_denoise, 0, wx.RIGHT | wx.BOTTOM, 6)
        self._chip_dof = DarkToggleChip(c_q, "Subtle DoF", checked=False, dot_color=ACCENT_COPPER, on_toggle=self._on_dof_toggle)
        chip_row.Add(self._chip_dof, 0, wx.BOTTOM, 6)
        c_q.add(chip_row, 0, wx.EXPAND)
        ss.Add(c_q, 0, wx.EXPAND | wx.BOTTOM, 8)

        # --- Actions Card ---
        c_act = CardPanel(sidebar, padding=10)
        self._add_section_label(c_act, "ACTIONS")

        b_reload = PillButton(c_act, "Reload from KiCad", variant="cyan", height=32)
        b_reload.Bind(wx.EVT_BUTTON, self._on_reload)
        c_act.add(b_reload, 0, wx.EXPAND | wx.BOTTOM, 6)

        b_open = PillButton(c_act, "Open .kicad_pcb / .glb...", height=30)
        b_open.Bind(wx.EVT_BUTTON, self._on_open_file)
        c_act.add(b_open, 0, wx.EXPAND | wx.BOTTOM, 6)

        b_png = PillButton(c_act, "Export Render (1080p PNG)", variant="primary", height=32)
        b_png.Bind(wx.EVT_BUTTON, lambda e: self._on_export_png(1920, 1080, 64))
        c_act.add(b_png, 0, wx.EXPAND | wx.BOTTOM, 6)

        b_4k = PillButton(c_act, "Export Hero (4K · 96 SPP)", height=30)
        b_4k.Bind(wx.EVT_BUTTON, lambda e: self._on_export_png(3840, 2160, 96))
        c_act.add(b_4k, 0, wx.EXPAND)
        ss.Add(c_act, 0, wx.EXPAND | wx.BOTTOM, 8)

        hint = wx.StaticText(
            sidebar,
            label="Left drag: Orbit  ·  Shift/Mid/Right: Pan\nScroll: Zoom to cursor  ·  F/Dbl-click: Fit  ·  1–5: Views",
        )
        hint.SetFont(ui_font(7))
        hint.SetForegroundColour(TEXT_MUTED)
        ss.Add(hint, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 4)

        sidebar.SetSizer(ss)
        sidebar.FitInside()
        # Reserve right inset so cards never crop under the vertical scrollbar
        self._sidebar_inner = ss
        body.Add(sidebar, 0, wx.EXPAND | wx.TOP | wx.RIGHT | wx.BOTTOM, 10)
        root.Add(body, 1, wx.EXPAND)
        self.SetSizer(root)
        self.Layout()
        self._adapt_header()

    def _add_section_label(self, card: CardPanel, text: str) -> None:
        lbl = wx.StaticText(card, label=text)
        lbl.SetFont(ui_font(7, bold=True))
        lbl.SetForegroundColour(ACCENT_COPPER)
        card.add(lbl, 0, wx.EXPAND | wx.BOTTOM, 6)

    def _add_field_label(self, card: CardPanel, text: str) -> None:
        lbl = wx.StaticText(card, label=text)
        lbl.SetFont(ui_font(7))
        lbl.SetForegroundColour(TEXT_SECONDARY)
        card.add(lbl, 0, wx.EXPAND | wx.BOTTOM, 3)

    def _add_inline_label(self, card: CardPanel, sizer: wx.BoxSizer, text: str) -> None:
        lbl = wx.StaticText(card, label=text)
        lbl.SetFont(ui_font(7))
        lbl.SetForegroundColour(TEXT_SECONDARY)
        sizer.Add(lbl, 1, wx.ALIGN_CENTER_VERTICAL)

    def _sync_settings(self) -> None:
        pw, ph = _get_physical_client_size(self._viewport)
        self._render_scale = float(self._st_scale.GetValue())
        self._settings.width = max(160, int(round(pw * self._render_scale)))
        self._settings.height = max(120, int(round(ph * self._render_scale)))
        self._settings.mask_preset = self._dd_mask.GetStringSelection()
        self._settings.lighting_preset = self._dd_light.GetStringSelection()
        self._settings.exposure = float(self._st_exp.GetValue())
        self._settings.copper_rough_scale = float(self._st_cu.GetValue())
        self._settings.max_bounces = int(round(self._st_bounces.GetValue()))
        self._settings.max_spp = int(round(self._st_spp.GetValue()))
        self._settings.denoise_strength = 0.78 if self._chip_denoise.GetValue() else 0.0

    def _on_camera_change(self, active: bool) -> None:
        self._interacting = active
        self._last_interact_ts = time.perf_counter()
        self._needs_reset = True

    def _on_key(self, evt: wx.KeyEvent) -> None:
        code = evt.GetKeyCode()
        if code in (ord("F"), ord("f")):
            self._fit_camera()
            return
        presets = {
            ord("1"): (38, 42),
            ord("2"): (0, 90),
            ord("3"): (0, -90),
            ord("4"): (0, 12),
            ord("5"): (90, 16),
        }
        if code in presets:
            y, p = presets[code]
            self._set_cam_preset(y, p)
            return
        evt.Skip()

    def _set_cam_preset(self, yaw: float, pitch: float) -> None:
        self._viewport.camera.set_angles(yaw, pitch)
        if self._scene is not None:
            self._viewport.camera.fit_to_radius(self._scene.bounding_radius)
        self._needs_reset = True

    def _fit_camera(self) -> None:
        if self._scene is not None:
            self._viewport.camera.fit_to_radius(self._scene.bounding_radius)
        self._needs_reset = True

    def _on_look_change(self, _val=None) -> None:
        self._needs_reset = True

    def _on_post_change(self, _val=None) -> None:
        self._settings.exposure = float(self._st_exp.GetValue())
        self._settings.max_spp = int(round(self._st_spp.GetValue()))
        self._settings.denoise_strength = 0.78 if self._chip_denoise.GetValue() else 0.0
        # Trigger single re-tonemap if already converged
        if self._last_stats.spp >= self._settings.max_spp:
            self._render_one(reset=False, spp_batch=0)

    def _on_dof_toggle(self, enabled: bool) -> None:
        r = self._scene.bounding_radius if self._scene is not None else 40.0
        # Gentle photographic aperture; engine also auto-focuses on surface & scales safely with zoom
        self._viewport.camera.aperture = (r * 0.006) if enabled else 0.0
        self._needs_reset = True

    def _load_scene_async(self, board_path: Optional[Path], board_model=None) -> None:
        if self._loading:
            return
        self._loading = True
        self._scene_badge.set_badge("LOADING...", ACCENT_AMBER)
        self._lbl_status.SetLabel("Exporting 3D geometry & building SAH BVH...")
        self._viewport.set_status_overlay("Loading 3D board geometry + building BVH...")

        def worker() -> None:
            try:
                scene, msg = load_scene_for_board(board_path=board_path, board_model=board_model, prefer_glb=True)
                self._engine.load_scene(scene)
                if not self._closed:
                    wx.CallAfter(self._on_scene_loaded, scene, msg, None)
            except Exception as exc:
                if not self._closed:
                    wx.CallAfter(self._on_scene_loaded, None, "", str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_scene_loaded(self, scene: Optional[SceneData], msg: str, err: Optional[str]) -> None:
        self._loading = False
        if err or scene is None:
            self._scene_badge.set_badge("LOAD FAILED", ACCENT_ROSE)
            self._lbl_status.SetLabel(f"Error: {err or 'Empty scene'}")
            self._viewport.set_status_overlay(f"Load failed: {err or 'Empty scene'}")
            return

        self._scene = scene
        self._viewport.camera.fit_to_radius(scene.bounding_radius)
        if self._chip_dof.GetValue():
            self._viewport.camera.aperture = scene.bounding_radius * 0.006
        if msg.startswith("WARNING:"):
            tag = f"FALLBACK · {scene.triangle_count:,} TRIS"
            self._scene_badge.set_badge(tag, ACCENT_AMBER)
        else:
            tag = f"{scene.triangle_count:,} TRIS"
            self._scene_badge.set_badge(tag, ACCENT_CYAN)
        self._lbl_status.SetLabel(msg)
        self._needs_reset = True

    def _try_attach_swapchain(self) -> None:
        if self._swapchain_attached or not self._engine.gpu_available or not self.IsShown():
            return
        try:
            pw, ph = _get_physical_client_size(self._viewport)
            if pw < 32 or ph < 32:
                return
            hwnd = int(self._viewport.GetHandle())
            if self._engine.attach_hwnd(hwnd, pw, ph):
                self._swapchain_attached = True
                self._viewport.set_swapchain_mode(True)
                self._viewport.set_status_overlay("")
        except Exception:
            self._swapchain_attached = False

    def _adapt_header(self) -> None:
        if not hasattr(self, "_header"):
            return
        w, _ = self.GetClientSize()
        show_sub = w >= 1040
        if self._hdr_sub.IsShown() != show_sub:
            self._hdr_sub.Show(show_sub)
        want_compact = w < 900
        if want_compact != self._gpu_compact:
            self._gpu_compact = want_compact
            self._gpu_badge.set_badge(
                self._gpu_short_label if want_compact else self._gpu_full_label,
                self._gpu_col,
            )
        self._header.Layout()

    def _on_frame_size(self, evt: wx.SizeEvent) -> None:
        evt.Skip()
        if self.IsIconized():
            return
        self._adapt_header()
        if hasattr(self, "_sidebar"):
            self._sidebar.FitInside()
        wx.CallAfter(self._sync_after_state_change)

    def _on_window_state(self, evt: wx.MaximizeEvent) -> None:
        evt.Skip()
        wx.CallAfter(self._sync_after_state_change)

    def _on_iconize(self, evt: wx.IconizeEvent) -> None:
        evt.Skip()
        if evt.IsIconized():
            self._interacting = False
            try:
                self._timer.Stop()
            except Exception:
                pass
        else:
            if not self._closed:
                try:
                    self._timer.Start(12)
                except Exception:
                    pass
            wx.CallAfter(self._sync_after_state_change)

    def _sync_after_state_change(self) -> None:
        if self._closed or self.IsIconized():
            return
        self.Layout()
        self._adapt_header()
        if self._swapchain_attached:
            pw, ph = _get_physical_client_size(self._viewport)
            if pw >= 32 and ph >= 32:
                self._engine.resize_surface(pw, ph)
                self._needs_reset = True

    def _on_resize(self, evt: wx.SizeEvent) -> None:
        if self._swapchain_attached and not self.IsIconized():
            pw, ph = _get_physical_client_size(self._viewport)
            if pw >= 32 and ph >= 32:
                self._engine.resize_surface(pw, ph)
                self._needs_reset = True
        evt.Skip()

    def _render_one(self, reset: bool, spp_batch: int = 1) -> None:
        if self._scene is None or not self._engine.gpu_available:
            return
        self._try_attach_swapchain()
        self._sync_settings()

        if self._swapchain_attached:
            stats = self._engine.present_frame(
                self._viewport.camera,
                self._settings,
                reset=reset,
                samples_per_pass=spp_batch,
                interactive=self._interacting,
            )
            self._last_stats = stats
        else:
            rgba, stats = self._engine.render_frame(
                self._viewport.camera,
                self._settings,
                reset=reset,
                samples_per_pass=spp_batch,
                measure_gpu=False,
                interactive=self._interacting,
            )
            self._last_stats = stats
            state = "CONVERGED" if stats.spp >= self._settings.max_spp else ("ORBIT" if self._interacting else "TRACING")
            overlay = f"{state}  ·  {stats.spp}/{self._settings.max_spp} SPP  ·  {stats.frame_ms:.2f} ms"
            self._viewport.set_frame(rgba, overlay)

        now = time.perf_counter()
        if reset or stats.spp >= self._settings.max_spp or (now - self._last_telemetry_ts) >= 0.08:
            self._last_telemetry_ts = now
            pct = min(100, int(100.0 * stats.spp / max(1, self._settings.max_spp)))
            self._prog.SetValue(pct)
            gpu_txt = f"GPU {stats.gpu_total_ms:.2f} ms (PT {stats.gpu_pt_ms:.2f} · DN {stats.gpu_post_ms:.2f})" if stats.gpu_total_ms > 0 else f"{stats.frame_ms:.2f} ms/frame"
            zc = " · ZERO-COPY" if stats.swapchain_active else ""
            self._lbl_metrics.SetLabel(
                f"SPP: {stats.spp}/{self._settings.max_spp}  |  {gpu_txt}{zc}\n"
                f"Tris: {stats.total_tris:,}  |  BVH: {stats.bvh_nodes:,} (d={stats.bvh_depth})"
            )

    def _on_tick(self, evt: wx.TimerEvent) -> None:
        if self._closed or self._loading or self._scene is None or self.IsIconized():
            return
        if not self._engine.gpu_available:
            self._viewport.set_status_overlay("No WGPU hardware GPU adapter available.")
            return

        if self._interacting and not self._viewport._dragging and (time.perf_counter() - self._last_interact_ts) > 0.14:
            self._interacting = False
            # Switch cleanly from zero-grain interactive preview into unbiased path tracing
            self._needs_reset = True

        if self._needs_reset:
            self._needs_reset = False
            # Use 4 SPP on the first static frame so releasing drag never flashes raw 1-SPP grain
            first_batch = 1 if self._interacting else 4
            self._render_one(reset=True, spp_batch=first_batch)
        elif (not self._interacting) and self._last_stats.spp < self._settings.max_spp:
            batch = 4 if (0.0 < self._last_stats.gpu_pt_ms < 2.8 and self._last_stats.spp >= 4) else 2
            self._render_one(reset=False, spp_batch=batch)

    def _on_reload(self, evt: wx.CommandEvent) -> None:
        if self._reload_callback is not None:
            try:
                bp, bm = self._reload_callback()
                if bp is not None:
                    self._board_path = Path(bp)
                self._board_model = bm
            except Exception as exc:
                wx.MessageBox(f"Reload from KiCad failed:\n{exc}", "Ohmies 3D RT", wx.OK | wx.ICON_ERROR)
                return
        self._load_scene_async(self._board_path, self._board_model)

    def _on_open_file(self, evt: wx.CommandEvent) -> None:
        dlg = wx.FileDialog(
            self,
            "Open KiCad PCB or glTF Binary",
            wildcard="KiCad PCB / GLB (*.kicad_pcb;*.glb)|*.kicad_pcb;*.glb|All files (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        )
        if dlg.ShowModal() == wx.ID_OK:
            self._board_path = Path(dlg.GetPath())
            self._board_model = None
            self._load_scene_async(self._board_path, None)
        dlg.Destroy()

    def _on_export_png(self, width: int, height: int, spp: int) -> None:
        if self._scene is None or not self._engine.gpu_available:
            return
        stem = self._board_path.stem if self._board_path else "ohmies_pcb"
        dlg = wx.FileDialog(
            self,
            f"Export {width}x{height} Raytraced PNG",
            defaultFile=f"{stem}_rt_{width}x{height}.png",
            wildcard="PNG image (*.png)|*.png",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        )
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        out_path = Path(dlg.GetPath())
        dlg.Destroy()

        self._timer.Stop()
        self._lbl_status.SetLabel(f"Rendering {width}×{height} @ {spp} SPP...")
        self._viewport.set_status_overlay(f"Rendering high-res {width}×{height} @ {spp} SPP...")
        wx.Yield()
        try:
            self._sync_settings()
            dst, stats = self._engine.render_to_png(out_path, self._viewport.camera, self._settings, width=width, height=height, spp=spp)
            self._lbl_status.SetLabel(f"Saved: {dst.name} ({width}×{height}, {spp} SPP)")
            self._needs_reset = True
        except Exception as exc:
            wx.MessageBox(f"Export failed:\n{exc}", "Ohmies 3D RT", wx.OK | wx.ICON_ERROR)
        finally:
            if not self._closed:
                self._timer.Start(28)

    def _on_close(self, evt: wx.CloseEvent) -> None:
        self._closed = True
        try:
            self._timer.Stop()
        except Exception:
            pass
        try:
            self._engine.detach_surface()
        except Exception:
            pass
        self.Destroy()
