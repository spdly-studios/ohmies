"""Modern responsive dark studio UI for ViaPath (IPC, SWIG, and standalone)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import wx
import wx.grid

from ..adaptive_advisor import apply_adaptive_profile, format_adaptive_profile_text
from ..copper_pour import generate_copper_pours
from ..design_rules_db import DESIGN_GUIDELINES, get_wire_profile, summary_guidelines_text
from ..gpu_backend import ComputeBackend
from ..kicad_sexpr import save_copper_pours_kicad_pcb, save_placed_kicad_pcb, save_routed_kicad_pcb
from ..models import BoardModel, DesignRules, Footprint, RoutingStats, SIReport, Stackup, Track, Via
from ..net_classifier import classify_nets
from ..placer import auto_place_board
from ..router import ViaPathRouter
from ..si_analyzer import analyze_signal_integrity, format_si_report_markdown, si_report_to_json
from ..silkscreen import SilkscreenPlacement, place_silkscreen
from ..stackup import get_stackup_presets, stackup_from_layer_names
from ..standards_engine import audit_board_standards, format_standards_audit_text
from .preview_canvas import BoardPreviewCanvas
from .theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_PRIMARY,
    BG_APP,
    BG_CANVAS,
    BG_ELEVATED,
    BG_PANEL,
    BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    CardPanel,
    KPICard,
    PillButton,
    ui_font,
)


class ViaPathDialog(wx.Dialog):
    """Unified responsive ViaPath studio window with draggable splitter & live preview."""

    def __init__(
        self,
        parent: Optional[wx.Window],
        board: BoardModel,
        apply_callback: Optional[Callable[[List[Track], List[Via]], Tuple[int, int]]] = None,
        place_callback: Optional[Callable[[List[Footprint]], int]] = None,
        silk_callback: Optional[Callable[[List[SilkscreenPlacement]], int]] = None,
        pour_callback: Optional[Callable[[list], int]] = None,
        mode_label: str = "",
    ):
        super().__init__(
            parent,
            title="ViaPath",
            size=(1320, 840),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER | wx.MAXIMIZE_BOX,
        )
        self.SetMinSize((980, 640))
        self.SetBackgroundColour(BG_APP)

        self.board = board
        self.apply_callback = apply_callback
        self.place_callback = place_callback
        self.silk_callback = silk_callback
        self.pour_callback = pour_callback
        self._did_auto_place = False
        self._silk_placements: List[SilkscreenPlacement] = []
        # Initialize GPU backend lazily off the UI thread so ViaPath opens instantaneously
        self.backend: Optional[ComputeBackend] = None
        self._gpu_ready = threading.Event()
        self._cancel_event = threading.Event()
        self.presets = get_stackup_presets()
        self.stackup: Stackup = stackup_from_layer_names(board.copper_layers)
        self.rules = DesignRules(
            allow_vias=(self.stackup.layer_count > 1),
            prefer_gpu=True,
            default_power_width_mm=0.50,
            default_signal_width_mm=0.30,
            grid_step_mm=0.15,
            via_cost=22.0,
            max_ripup_iterations=14,
        )
        self.last_stats: Optional[RoutingStats] = None
        self.last_report: Optional[SIReport] = None
        self._routing_busy = False

        self._build_ui()
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)
        self.Centre()

        # Run GPU init + classification + adaptive standards audit concurrently on worker thread
        threading.Thread(target=self._bootstrap_async, daemon=True).start()

    def _bootstrap_async(self) -> None:
        backend = ComputeBackend(prefer_gpu=True)
        self.backend = backend
        self._gpu_ready.set()
        classify_nets(self.board, self.stackup, self.rules)
        prof = apply_adaptive_profile(self.board, self.stackup, self.rules)
        audit = audit_board_standards(self.board, self.stackup, self.rules)
        wx.CallAfter(self._on_bootstrap_done, backend, prof, audit)

    def _on_bootstrap_done(self, backend: ComputeBackend, prof, audit) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.board_profile = prof
        gpu_text = backend.info.device_name if backend.info.available else "CPU"
        self.lbl_gpu.SetLabel(gpu_text)
        self.lbl_gpu.SetForegroundColour(ACCENT_PRIMARY if backend.info.available else ACCENT_AMBER)
        self._populate_nets_table()
        self._update_auto_summary()
        self.txt_rules.SetValue(
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit)
        )
        self.canvas.Refresh(False)

    def _on_key(self, evt: wx.KeyEvent) -> None:
        code = evt.GetKeyCode()
        if code in (ord("F"), ord("f")) and not isinstance(self.FindFocus(), wx.TextCtrl):
            self.canvas.zoom_fit()
            return
        if code in (ord("R"), ord("r")) and not isinstance(self.FindFocus(), wx.TextCtrl):
            self._on_route(None)
            return
        evt.Skip()

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)

        # ── Top Command Bar ────────────────────────────────────────────
        topbar = wx.Panel(self)
        topbar.SetBackgroundColour(BG_PANEL)
        tbs = wx.BoxSizer(wx.HORIZONTAL)

        brand = wx.StaticText(topbar, label="ViaPath")
        brand.SetFont(ui_font(15, bold=True))
        brand.SetForegroundColour(TEXT_PRIMARY)

        self.lbl_gpu = wx.StaticText(topbar, label="")
        self.lbl_gpu.SetFont(ui_font(8, bold=True))
        self.lbl_gpu.SetForegroundColour(TEXT_SECONDARY)

        meta = (
            f"{self.board.name}  ·  {self.board.width_mm:.1f} × {self.board.height_mm:.1f} mm  ·  "
            f"{self.stackup.layer_count}L  ·  {len(self.board.routable_nets())} nets"
        )
        lbl_meta = wx.StaticText(topbar, label=meta)
        lbl_meta.SetFont(ui_font(8))
        lbl_meta.SetForegroundColour(TEXT_SECONDARY)

        self.btn_place = PillButton(topbar, label="Auto-Place", primary=False, min_width=96)
        self.btn_route = PillButton(topbar, label="Auto-Route", primary=False, min_width=98)
        self.btn_full = PillButton(topbar, label="Full Flow", primary=True, min_width=102)
        self.btn_apply = PillButton(topbar, label="Apply", primary=False, min_width=76)
        self.btn_close = PillButton(topbar, label="Close", primary=False, min_width=64)

        tbs.Add(brand, 0, wx.LEFT | wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 16)
        tbs.Add(self.lbl_gpu, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 18)
        tbs.Add(lbl_meta, 1, wx.ALIGN_CENTER_VERTICAL)
        tbs.Add(self.btn_place, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 6)
        tbs.Add(self.btn_route, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 6)
        tbs.Add(self.btn_full, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 6)
        tbs.Add(self.btn_apply, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 8)
        tbs.Add(self.btn_close, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 14)
        topbar.SetSizer(tbs)
        root.Add(topbar, 0, wx.EXPAND)

        div = wx.Panel(self, size=(-1, 1))
        div.SetBackgroundColour(BORDER)
        root.Add(div, 0, wx.EXPAND)

        # ── Draggable Vertical Splitter: Workspace (top) / Drawer (bottom) ──
        self.splitter = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE | wx.SP_3DSASH)
        self.splitter.SetBackgroundColour(BG_APP)
        self.splitter.SetMinimumPaneSize(150)

        top_pane = wx.Panel(self.splitter)
        top_pane.SetBackgroundColour(BG_APP)
        body = wx.BoxSizer(wx.HORIZONTAL)

        # Left Rail
        rail = wx.BoxSizer(wx.VERTICAL)

        card_cfg = CardPanel(top_pane, padding=12)
        card_cfg.SetMinSize((272, -1))
        lbl_mode = wx.StaticText(card_cfg, label="STRATEGY")
        lbl_mode.SetFont(ui_font(7, bold=True))
        lbl_mode.SetForegroundColour(TEXT_MUTED)
        modes_dict = DESIGN_GUIDELINES["modes"]
        self._mode_keys = list(modes_dict.keys())
        self.choice_mode = wx.Choice(card_cfg, choices=[modes_dict[k]["label"] for k in self._mode_keys])
        self.choice_mode.SetSelection(0)
        self.choice_mode.SetBackgroundColour(BG_ELEVATED)
        self.choice_mode.SetForegroundColour(TEXT_PRIMARY)

        lbl_st = wx.StaticText(card_cfg, label="STACKUP")
        lbl_st.SetFont(ui_font(7, bold=True))
        lbl_st.SetForegroundColour(TEXT_MUTED)
        preset_names = list(self.presets.keys())
        self.choice_preset = wx.Choice(card_cfg, choices=preset_names)
        def_idx = next((i for i, n in enumerate(preset_names) if n.startswith(f"{self.stackup.layer_count}L")), 0)
        self.choice_preset.SetSelection(def_idx)
        self.choice_preset.SetBackgroundColour(BG_ELEVATED)
        self.choice_preset.SetForegroundColour(TEXT_PRIMARY)

        self.lbl_auto_summary = wx.StaticText(card_cfg, label="")
        self.lbl_auto_summary.SetFont(ui_font(8))
        self.lbl_auto_summary.SetForegroundColour(TEXT_SECONDARY)

        card_cfg.add(lbl_mode, 0, wx.BOTTOM, 4)
        card_cfg.add(self.choice_mode, 0, wx.EXPAND | wx.BOTTOM, 8)
        card_cfg.add(lbl_st, 0, wx.BOTTOM, 4)
        card_cfg.add(self.choice_preset, 0, wx.EXPAND | wx.BOTTOM, 8)

        # Compact user controls (smart defaults, hard >= 0.20 mm clearance floor)
        self.chk_allow_vias = wx.CheckBox(card_cfg, label="Allow vias (adaptive)")
        self.chk_allow_vias.SetForegroundColour(TEXT_PRIMARY)
        self.chk_allow_vias.SetFont(ui_font(8, bold=True))
        self.chk_allow_vias.SetValue(self.stackup.layer_count > 1)
        self.chk_allow_vias.Enable(self.stackup.layer_count > 1)

        ctrl_grid = wx.FlexGridSizer(cols=2, hgap=8, vgap=5)
        ctrl_grid.AddGrowableCol(1)
        lbl_clr = wx.StaticText(card_cfg, label="Min clear (mm)")
        lbl_clr.SetForegroundColour(TEXT_SECONDARY)
        lbl_clr.SetFont(ui_font(8))
        self.spin_clr = wx.SpinCtrlDouble(card_cfg, value="0.20", min=0.20, max=1.50, inc=0.02)

        lbl_pw = wx.StaticText(card_cfg, label="Power (mm)")
        lbl_pw.SetForegroundColour(TEXT_SECONDARY)
        lbl_pw.SetFont(ui_font(8))
        self.spin_pwr = wx.SpinCtrlDouble(card_cfg, value="0.50", min=0.30, max=2.50, inc=0.05)

        lbl_sw = wx.StaticText(card_cfg, label="Signal (mm)")
        lbl_sw.SetForegroundColour(TEXT_SECONDARY)
        lbl_sw.SetFont(ui_font(8))
        self.spin_sig = wx.SpinCtrlDouble(card_cfg, value="0.30", min=0.15, max=1.00, inc=0.05)

        for lbl, ctrl in ((lbl_clr, self.spin_clr), (lbl_pw, self.spin_pwr), (lbl_sw, self.spin_sig)):
            ctrl_grid.Add(lbl, 0, wx.ALIGN_CENTER_VERTICAL)
            ctrl_grid.Add(ctrl, 1, wx.EXPAND)

        toggles_row = wx.BoxSizer(wx.HORIZONTAL)
        self.chk_auto_pour = wx.CheckBox(card_cfg, label="Pour")
        self.chk_auto_pour.SetForegroundColour(TEXT_SECONDARY)
        self.chk_auto_pour.SetFont(ui_font(8))
        self.chk_auto_pour.SetValue(True)
        self.chk_auto_silk = wx.CheckBox(card_cfg, label="Silk")
        self.chk_auto_silk.SetForegroundColour(TEXT_SECONDARY)
        self.chk_auto_silk.SetFont(ui_font(8))
        self.chk_auto_silk.SetValue(True)
        toggles_row.Add(self.chk_auto_pour, 0, wx.RIGHT, 14)
        toggles_row.Add(self.chk_auto_silk, 0)

        card_cfg.add(self.chk_allow_vias, 0, wx.BOTTOM, 6)
        card_cfg.add(ctrl_grid, 0, wx.EXPAND | wx.BOTTOM, 6)
        card_cfg.add(toggles_row, 0, wx.BOTTOM, 8)
        card_cfg.add(self.lbl_auto_summary, 0, wx.EXPAND)
        rail.Add(card_cfg, 0, wx.EXPAND | wx.BOTTOM, 10)

        kpi_grid = wx.GridSizer(rows=3, cols=2, vgap=8, hgap=8)
        self.kpi_comp = KPICard(top_pane, "Completion", "—", ACCENT_PRIMARY)
        self.kpi_len = KPICard(top_pane, "Length", "—", TEXT_PRIMARY)
        self.kpi_vias = KPICard(top_pane, "Vias", "—", ACCENT_CYAN)
        self.kpi_si = KPICard(top_pane, "SI Score", "—", ACCENT_PRIMARY)
        self.kpi_gpu = KPICard(top_pane, "GPU Time", "—", ACCENT_CYAN)
        self.kpi_total = KPICard(top_pane, "Total Time", "—", TEXT_SECONDARY)
        for k in (self.kpi_comp, self.kpi_len, self.kpi_vias, self.kpi_si, self.kpi_gpu, self.kpi_total):
            kpi_grid.Add(k, 1, wx.EXPAND)
        rail.Add(kpi_grid, 0, wx.EXPAND | wx.BOTTOM, 10)

        card_act = CardPanel(top_pane, padding=10)
        self.btn_reclassify = PillButton(card_act, label="Re-classify nets")
        self.btn_pour = PillButton(card_act, label="Copper pour")
        self.btn_silk = PillButton(card_act, label="Place silkscreen")
        self.btn_si = PillButton(card_act, label="Analyze SI")
        self.btn_drc = PillButton(card_act, label="Run KiCad DRC")
        self.btn_bench = PillButton(card_act, label="Benchmark GPU")
        self.btn_labels = PillButton(card_act, label="Label guide")
        card_act.add(self.btn_reclassify, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_pour, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_silk, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_si, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_drc, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_bench, 0, wx.EXPAND | wx.BOTTOM, 5)
        card_act.add(self.btn_labels, 0, wx.EXPAND)
        rail.Add(card_act, 0, wx.EXPAND)
        rail.AddStretchSpacer()
        body.Add(rail, 0, wx.EXPAND | wx.ALL, 12)

        # Center Hero PCB Preview
        center = wx.BoxSizer(wx.VERTICAL)
        layer_bar = wx.BoxSizer(wx.HORIZONTAL)
        self.layer_checks = {}
        for lname in ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"):
            chk = wx.CheckBox(top_pane, label=lname)
            chk.SetForegroundColour(TEXT_SECONDARY)
            chk.SetFont(ui_font(8, bold=True))
            chk.SetValue(lname in self.stackup.copper_layer_names)
            chk.Bind(wx.EVT_CHECKBOX, lambda e, n=lname: self.canvas.set_layer_visible(n, e.IsChecked()))
            self.layer_checks[lname] = chk
            layer_bar.Add(chk, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)

        chk_rats = wx.CheckBox(top_pane, label="Ratsnest")
        chk_rats.SetForegroundColour(TEXT_SECONDARY)
        chk_rats.SetFont(ui_font(8))
        chk_rats.SetValue(True)
        chk_rats.Bind(wx.EVT_CHECKBOX, lambda e: self.canvas.set_ratsnest_visible(e.IsChecked()))
        layer_bar.Add(chk_rats, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)

        chk_lbls = wx.CheckBox(top_pane, label="Refs")
        chk_lbls.SetForegroundColour(TEXT_SECONDARY)
        chk_lbls.SetFont(ui_font(8))
        chk_lbls.SetValue(True)
        chk_lbls.Bind(wx.EVT_CHECKBOX, lambda e: self.canvas.set_labels_visible(e.IsChecked()))
        layer_bar.Add(chk_lbls, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)

        layer_bar.AddStretchSpacer()
        # Fixed-width hover box avoids layout jitter while moving mouse across traces
        self.lbl_hover = wx.StaticText(top_pane, label="", size=(330, -1), style=wx.ALIGN_RIGHT | wx.ST_NO_AUTORESIZE)
        self.lbl_hover.SetFont(ui_font(8, mono=True))
        self.lbl_hover.SetForegroundColour(ACCENT_CYAN)
        layer_bar.Add(self.lbl_hover, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)

        btn_fit = PillButton(top_pane, label="Fit", min_width=48, height=26)
        btn_fit.Bind(wx.EVT_BUTTON, lambda e: self.canvas.zoom_fit())
        layer_bar.Add(btn_fit, 0, wx.ALIGN_CENTER_VERTICAL)
        center.Add(layer_bar, 0, wx.EXPAND | wx.BOTTOM, 6)

        # Direct bordered container (no extra nested repainting CardPanel!)
        canvas_border = wx.Panel(top_pane)
        canvas_border.SetBackgroundColour(BORDER)
        cbs = wx.BoxSizer(wx.VERTICAL)
        self.canvas = BoardPreviewCanvas(canvas_border, board=self.board, hover_callback=self._on_hover)
        cbs.Add(self.canvas, 1, wx.EXPAND | wx.ALL, 1)
        canvas_border.SetSizer(cbs)
        center.Add(canvas_border, 1, wx.EXPAND)

        self.gauge = wx.Gauge(top_pane, range=100, size=(-1, 7))
        self.lbl_status = wx.StaticText(top_pane, label="")
        self.lbl_status.SetFont(ui_font(8))
        self.lbl_status.SetForegroundColour(TEXT_SECONDARY)
        center.Add(self.gauge, 0, wx.EXPAND | wx.TOP, 6)
        center.Add(self.lbl_status, 0, wx.TOP, 3)

        body.Add(center, 1, wx.EXPAND | wx.TOP | wx.RIGHT | wx.BOTTOM, 12)
        top_pane.SetSizer(body)

        # Bottom Inspector Drawer
        bottom_pane = wx.Panel(self.splitter)
        bottom_pane.SetBackgroundColour(BG_APP)
        bs = wx.BoxSizer(wx.VERTICAL)
        self.notebook = wx.Notebook(bottom_pane)
        self.notebook.AddPage(self._build_nets_tab(), "Nets")
        self.notebook.AddPage(self._build_place_tab(), "Placement")
        self.notebook.AddPage(self._build_si_tab(), "Signal Integrity")
        self.notebook.AddPage(self._build_rules_tab(), "Standards & DRC")
        bs.Add(self.notebook, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)
        bottom_pane.SetSizer(bs)

        self.splitter.SplitHorizontally(top_pane, bottom_pane, sashPosition=-210)
        self.splitter.SetSashGravity(0.75)
        root.Add(self.splitter, 1, wx.EXPAND)
        self.SetSizer(root)

        # Bindings
        self.choice_preset.Bind(wx.EVT_CHOICE, self._on_preset_changed)
        self.btn_place.Bind(wx.EVT_BUTTON, self._on_auto_place)
        self.btn_route.Bind(wx.EVT_BUTTON, self._on_route)
        self.btn_full.Bind(wx.EVT_BUTTON, self._on_full_flow)
        self.btn_apply.Bind(wx.EVT_BUTTON, self._on_apply)
        self.btn_close.Bind(wx.EVT_BUTTON, lambda e: self.EndModal(wx.ID_CLOSE))
        self.btn_reclassify.Bind(wx.EVT_BUTTON, self._on_reclassify)
        self.btn_pour.Bind(wx.EVT_BUTTON, self._on_copper_pour)
        self.btn_silk.Bind(wx.EVT_BUTTON, self._on_place_silk)
        self.btn_si.Bind(wx.EVT_BUTTON, self._on_analyze_si)
        self.btn_drc.Bind(wx.EVT_BUTTON, self._on_run_drc)
        self.btn_bench.Bind(wx.EVT_BUTTON, self._on_benchmark_gpu)
        self.btn_labels.Bind(wx.EVT_BUTTON, self._on_open_label_guide)

    def _on_hover(self, msg: str) -> None:
        self.lbl_hover.SetLabel(msg)

    def _build_nets_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        panel.SetBackgroundColour(BG_PANEL)
        s = wx.BoxSizer(wx.VERTICAL)
        self.net_grid = wx.grid.Grid(panel)
        cols = ["Net", "Type", "Width", "Clear", "Iso", "Z0 (Ω)", "Max vias", "Standard", "Notes"]
        self.net_grid.CreateGrid(0, len(cols))
        for i, c in enumerate(cols):
            self.net_grid.SetColLabelValue(i, c)
        self.net_grid.SetRowLabelSize(0)
        self.net_grid.EnableEditing(False)
        self.net_grid.SetDefaultCellBackgroundColour(BG_ELEVATED)
        self.net_grid.SetDefaultCellTextColour(TEXT_PRIMARY)
        self.net_grid.SetLabelBackgroundColour(BG_PANEL)
        self.net_grid.SetLabelTextColour(TEXT_SECONDARY)
        self.net_grid.SetGridLineColour(BORDER)
        self.net_grid.SetDefaultCellFont(ui_font(8))
        s.Add(self.net_grid, 1, wx.EXPAND | wx.ALL, 6)
        panel.SetSizer(s)
        return panel

    def _build_place_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        panel.SetBackgroundColour(BG_PANEL)
        s = wx.BoxSizer(wx.VERTICAL)
        self.place_grid = wx.grid.Grid(panel)
        cols = ["Ref", "Value", "Role", "X (mm)", "Y (mm)", "Angle (°)", "Notes"]
        self.place_grid.CreateGrid(0, len(cols))
        for i, c in enumerate(cols):
            self.place_grid.SetColLabelValue(i, c)
        self.place_grid.SetRowLabelSize(0)
        self.place_grid.EnableEditing(False)
        self.place_grid.SetDefaultCellBackgroundColour(BG_ELEVATED)
        self.place_grid.SetDefaultCellTextColour(TEXT_PRIMARY)
        self.place_grid.SetLabelBackgroundColour(BG_PANEL)
        self.place_grid.SetLabelTextColour(TEXT_SECONDARY)
        self.place_grid.SetGridLineColour(BORDER)
        self.place_grid.SetDefaultCellFont(ui_font(8))
        s.Add(self.place_grid, 1, wx.EXPAND | wx.ALL, 6)
        panel.SetSizer(s)
        return panel

    def _populate_place_table(self) -> None:
        if self.place_grid.GetNumberRows() > 0:
            self.place_grid.DeleteRows(0, self.place_grid.GetNumberRows())
        fps = sorted(self.board.footprints, key=lambda f: f.ref)
        self.place_grid.AppendRows(len(fps))
        for r, fp in enumerate(fps):
            vals = [fp.ref, fp.value, fp.role, f"{fp.x_mm:.2f}", f"{fp.y_mm:.2f}", f"{fp.angle_deg:.0f}", fp.placement_reason]
            for c, v in enumerate(vals):
                self.place_grid.SetCellValue(r, c, v)
        self.place_grid.AutoSizeColumns()

    def _on_auto_place(self, evt) -> None:
        self.btn_place.Enable(False)
        self.lbl_status.SetLabel("Placing footprints...")
        self.board.tracks = []
        self.board.vias = []

        def worker():
            pstats = auto_place_board(self.board)
            prof = apply_adaptive_profile(self.board, self.stackup, self.rules)
            audit = audit_board_standards(self.board, self.stackup, self.rules)
            wx.CallAfter(self._on_place_done, pstats, prof, audit)

        threading.Thread(target=worker, daemon=True).start()

    def _on_place_done(self, pstats, prof, audit) -> None:
        self.btn_place.Enable(True)
        self._did_auto_place = True
        self.board_profile = prof
        self._populate_place_table()
        self.canvas.set_board(self.board)
        self.txt_rules.SetValue(
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit)
        )
        self.notebook.SetSelection(1)
        conflict_txt = (
            f" · {pstats.overlaps_remaining} overlap, {pstats.drill_conflicts_remaining} drill"
            if (pstats.overlaps_remaining or pstats.drill_conflicts_remaining)
            else " · 0 overlaps · 0 drill conflicts"
        )
        self.lbl_status.SetLabel(
            f"{pstats.components_placed} parts · "
            f"{pstats.decoupling_caps_paired} decap paired · "
            f"{pstats.crystals_anchored} crystal anchored · "
            f"HPWL {pstats.hpwl_before_mm:.1f} → {pstats.hpwl_after_mm:.1f} mm "
            f"({pstats.improvement_pct:+.1f}%){conflict_txt} · {pstats.runtime_ms:.1f} ms"
        )

    def _build_si_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        panel.SetBackgroundColour(BG_PANEL)
        s = wx.BoxSizer(wx.VERTICAL)
        self.txt_si = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        self.txt_si.SetBackgroundColour(BG_CANVAS)
        self.txt_si.SetForegroundColour(TEXT_PRIMARY)
        self.txt_si.SetFont(ui_font(9, mono=True))
        s.Add(self.txt_si, 1, wx.EXPAND | wx.ALL, 6)

        row = wx.BoxSizer(wx.HORIZONTAL)
        b_md = PillButton(panel, label="Export Markdown", min_width=132, height=28)
        b_js = PillButton(panel, label="Export JSON", min_width=112, height=28)
        b_md.Bind(wx.EVT_BUTTON, self._on_export_md)
        b_js.Bind(wx.EVT_BUTTON, self._on_export_json)
        row.Add(b_md, 0, wx.RIGHT, 8)
        row.Add(b_js, 0)
        s.Add(row, 0, wx.LEFT | wx.BOTTOM, 6)
        panel.SetSizer(s)
        return panel

    def _build_rules_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        panel.SetBackgroundColour(BG_PANEL)
        s = wx.BoxSizer(wx.VERTICAL)
        rules_text = "\n".join(f"  ✓  {line}" for line in summary_guidelines_text())
        self.txt_rules = wx.TextCtrl(
            panel,
            value="",
            style=wx.TE_MULTILINE | wx.TE_READONLY,
        )
        self.txt_rules.SetBackgroundColour(BG_CANVAS)
        self.txt_rules.SetForegroundColour(ACCENT_PRIMARY)
        self.txt_rules.SetFont(ui_font(9, mono=True))
        s.Add(self.txt_rules, 1, wx.EXPAND | wx.ALL, 6)
        panel.SetSizer(s)
        return panel

    def _update_auto_summary(self) -> None:
        counts = Counter(r.wire_label for r in self.board.net_rules.values())
        lines = [f"{cnt}× {label}" for label, cnt in counts.most_common(6)]
        self.lbl_auto_summary.SetLabel(
            "\n".join(lines) if lines else "No multi-pad nets. Connect pads in the schematic and update the PCB."
        )

    def _populate_nets_table(self) -> None:
        if self.net_grid.GetNumberRows() > 0:
            self.net_grid.DeleteRows(0, self.net_grid.GetNumberRows())
        rules_sorted = sorted(self.board.net_rules.values(), key=lambda r: (r.priority, r.net_name))
        self.net_grid.AppendRows(len(rules_sorted))
        for row, rule in enumerate(rules_sorted):
            prof = get_wire_profile(rule.wire_profile)
            cr, cg, cb = prof.color_rgb
            z_str = f"{rule.target_zdiff_ohm:.0f}Ω diff" if rule.target_zdiff_ohm else (
                f"{rule.target_z0_ohm:.0f}Ω SE" if rule.target_z0_ohm else "—"
            )
            vals = [
                rule.net_name,
                rule.wire_label,
                f"{rule.trace_width_mm:.2f} mm",
                f"{rule.clearance_mm:.2f} mm",
                f"{rule.isolation_mult_w:.1f}W",
                z_str,
                str(rule.max_vias if rule.max_vias is not None else "—"),
                rule.guideline_ref,
                rule.decision_rationale,
            ]
            for c, v in enumerate(vals):
                self.net_grid.SetCellValue(row, c, v)
                if c == 1:
                    self.net_grid.SetCellTextColour(row, c, wx.Colour(cr, cg, cb))
        self.net_grid.AutoSizeColumns()

    def _apply_mode_preset(self) -> None:
        key = self._mode_keys[self.choice_mode.GetSelection()]
        cfg = DESIGN_GUIDELINES["modes"][key]
        self.rules.via_cost = float(cfg["via_cost"])
        self.rules.bend_cost = float(cfg["bend_cost"])
        self.rules.max_ripup_iterations = max(14, int(cfg["max_ripup"]))
        self.rules.grid_step_mm = min(float(cfg["grid_step"]), 0.125)
        self.rules.default_clearance_mm = max(0.20, float(self.spin_clr.GetValue()))
        self.rules.default_power_width_mm = max(0.30, float(self.spin_pwr.GetValue()))
        self.rules.default_signal_width_mm = max(0.15, float(self.spin_sig.GetValue()))
        self.rules.allow_vias = bool(self.chk_allow_vias.GetValue()) and (self.stackup.layer_count > 1)

    def _on_preset_changed(self, evt: wx.CommandEvent) -> None:
        name = self.choice_preset.GetStringSelection()
        if name in self.presets:
            self.stackup = self.presets[name]
            can_via = self.stackup.layer_count > 1
            self.chk_allow_vias.Enable(can_via)
            self.chk_allow_vias.SetValue(can_via)
            self.rules.allow_vias = can_via
            classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
            self._populate_nets_table()
            self._update_auto_summary()
            for lname, chk in self.layer_checks.items():
                chk.SetValue(lname in self.stackup.copper_layer_names)
                self.canvas.set_layer_visible(lname, lname in self.stackup.copper_layer_names)

    def _on_reclassify(self, evt: wx.CommandEvent) -> None:
        classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
        self._populate_nets_table()
        self._update_auto_summary()
        self.canvas.Refresh(False)
        self.lbl_status.SetLabel(f"Re-detected wire types for {len(self.board.net_rules)} nets.")

    def _on_benchmark_gpu(self, evt: wx.CommandEvent) -> None:
        self.btn_bench.Enable(False)
        self.lbl_status.SetLabel("Benchmarking GPU...")

        def worker():
            self._gpu_ready.wait(timeout=15.0)
            backend = self.backend or ComputeBackend(prefer_gpu=True)
            res = backend.benchmark(256, 256, min(4, max(1, self.stackup.layer_count)))
            wx.CallAfter(self._on_bench_done, res)

        threading.Thread(target=worker, daemon=True).start()

    def _on_bench_done(self, res: dict) -> None:
        self.btn_bench.Enable(True)
        self.txt_rules.AppendText(
            f"\n\nGPU BENCHMARK ({res['device']} — {res['backend']}):\n"
            f"  Grid: {res['grid']} | Sweeps: {res['sweeps']} | Elapsed: {res['elapsed_ms']:.2f} ms "
            f"| Throughput: {res['cells_per_ms']:.0f} cells/ms | Pooled buffer reuses: {res['buffer_reuses']}"
        )
        self.notebook.SetSelection(2)
        self.lbl_status.SetLabel(f"GPU benchmark: {res['elapsed_ms']:.2f} ms ({res['cells_per_ms']:.0f} cells/ms).")

    def _on_route(self, evt) -> None:
        if self._routing_busy:
            self._cancel_event.set()
            self.lbl_status.SetLabel("Stopping...")
            return
        self._apply_mode_preset()
        want_pour = bool(self.chk_auto_pour.GetValue())
        want_silk = bool(self.chk_auto_silk.GetValue())
        self._cancel_event.clear()
        self._routing_busy = True
        self.btn_route.SetLabel("Stop")
        self.gauge.SetValue(5)

        def worker():
            try:
                self._gpu_ready.wait(timeout=15.0)
                backend = self.backend or ComputeBackend(prefer_gpu=True)
                self.backend = backend
                if not self.board.net_rules:
                    classify_nets(self.board, self.stackup, self.rules)
                prof = apply_adaptive_profile(self.board, self.stackup, self.rules)
                router = ViaPathRouter(
                    board=self.board,
                    stackup=self.stackup,
                    rules=self.rules,
                    backend=backend,
                    progress_callback=lambda msg, f: wx.CallAfter(self._on_progress, msg, f),
                    cancel_event=self._cancel_event,
                )
                tracks, vias, stats = router.route()
                report = analyze_signal_integrity(self.board, self.stackup, self.rules)
                audit = audit_board_standards(self.board, self.stackup, self.rules)
                wx.CallAfter(self._on_route_complete, tracks, vias, stats, report, prof, audit)
            except Exception as exc:
                wx.CallAfter(self._on_route_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_progress(self, msg: str, frac: float) -> None:
        self.lbl_status.SetLabel(msg)
        self.gauge.SetValue(int(frac * 100))

    def _on_route_complete(self, tracks: List[Track], vias: List[Via], stats: RoutingStats, report: SIReport, prof, audit) -> None:
        self._routing_busy = False
        self.btn_route.Enable(True)
        self.btn_route.SetLabel("Auto-Route")
        self.gauge.SetValue(100)
        self.last_stats = stats
        self.last_report = report
        self.board_profile = prof

        self.kpi_comp.set_value(f"{stats.completion_pct:.0f}%", ACCENT_PRIMARY if stats.completion_pct >= 99.9 else ACCENT_AMBER)
        self.kpi_len.set_value(f"{stats.total_length_mm:.1f} mm")
        self.kpi_vias.set_value(str(stats.total_vias), ACCENT_CYAN)
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self.kpi_gpu.set_value(f"{stats.gpu_kernel_ms:.0f} ms")
        self.kpi_total.set_value(f"{stats.runtime_ms:.0f} ms")

        self.canvas.set_board(self.board)
        self.txt_si.SetValue(format_si_report_markdown(report))
        self.txt_rules.SetValue(
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit)
        )
        self.lbl_status.SetLabel(
            f"{stats.routed_connections}/{stats.total_connections} routed · "
            f"{stats.total_length_mm:.2f} mm · {stats.total_vias} vias · "
            f"SI {report.score}/100 · Standards {audit.overall_score}/100 · {stats.gpu_kernel_ms:.0f} ms GPU"
        )

    def _on_route_error(self, err: str) -> None:
        self._routing_busy = False
        self.btn_route.Enable(True)
        self.btn_route.SetLabel("Auto-Route")
        self.lbl_status.SetLabel(f"Error: {err}")
        wx.MessageBox(err, "ViaPath", wx.OK | wx.ICON_ERROR)

    def _on_analyze_si(self, evt: wx.CommandEvent) -> None:
        report = analyze_signal_integrity(self.board, self.stackup, self.rules)
        self.last_report = report
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self.txt_si.SetValue(format_si_report_markdown(report))
        self.notebook.SetSelection(1)

    def _on_run_drc(self, evt: wx.CommandEvent) -> None:
        if not self.board.source_path:
            wx.MessageBox("Save the board to a .kicad_pcb file first to run KiCad DRC.", "ViaPath", wx.OK | wx.ICON_INFORMATION)
            return
        kicad_cli = shutil.which("kicad-cli") or r"D:\Programs\Kicad\bin\kicad-cli.exe"
        if not Path(kicad_cli).exists():
            wx.MessageBox("kicad-cli.exe not found.", "ViaPath", wx.OK | wx.ICON_WARNING)
            return
        self.btn_drc.Enable(False)
        self.lbl_status.SetLabel("Running KiCad 10 DRC...")

        def worker():
            tmp_pcb = Path(self.board.source_path).with_suffix(".viapath_drc.kicad_pcb")
            tmp_json = Path(self.board.source_path).with_suffix(".viapath_drc.json")
            save_routed_kicad_pcb(self.board.source_path, tmp_pcb, self.board, self.board.tracks, self.board.vias)
            try:
                subprocess.run([kicad_cli, "pcb", "drc", "--format", "json", "--output", str(tmp_json), str(tmp_pcb)], check=False, capture_output=True)
                if tmp_json.exists():
                    data = json.loads(tmp_json.read_text(encoding="utf-8"))
                    viols = [v for v in data.get("violations", []) if v.get("type") not in ("silk_over_copper", "silk_edge_clearance", "lib_footprint_mismatch", "lib_footprint_issues")]
                    unconn = data.get("unconnected_items", [])
                    wx.CallAfter(self._on_drc_done, len(viols), len(unconn))
            finally:
                tmp_pcb.unlink(missing_ok=True)
                tmp_json.unlink(missing_ok=True)

        threading.Thread(target=worker, daemon=True).start()

    def _on_drc_done(self, n_viols: int, n_unconn: int) -> None:
        self.btn_drc.Enable(True)
        self.txt_rules.AppendText(f"\n\nKICAD 10 DRC: {n_viols} copper/clearance violation(s), {n_unconn} unconnected item(s).")
        self.notebook.SetSelection(2)
        self.lbl_status.SetLabel(f"KiCad DRC: {n_viols} violation(s), {n_unconn} unconnected.")

    def _on_open_label_guide(self, evt) -> None:
        guide = Path(__file__).resolve().parent.parent.parent / "docs" / "net-labels.html"
        if not guide.exists():
            from ..generate_label_guide import generate_html
            generate_html(out_path=guide)
        webbrowser.open(guide.as_uri())

    def _on_copper_pour(self, evt) -> None:
        cpstats = generate_copper_pours(self.board, self.stackup)
        self.canvas.Refresh(False)
        if cpstats.zones_created:
            self.lbl_status.SetLabel(f"Copper pour: {cpstats.zones_created} zone(s) on {', '.join(cpstats.layers_poured)}")
        else:
            self.lbl_status.SetLabel("No GND net found for copper pour.")

    def _on_place_silk(self, evt) -> None:
        self.btn_silk.Enable(False)
        self.lbl_status.SetLabel("Placing silkscreen...")

        def worker():
            sstats = place_silkscreen(self.board)
            wx.CallAfter(self._on_silk_done, sstats)

        threading.Thread(target=worker, daemon=True).start()

    def _on_silk_done(self, sstats) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_silk.Enable(True)
        self._silk_placements = sstats.placements
        self.canvas.set_silkscreen_placements(sstats.placements)
        self.lbl_status.SetLabel(
            f"Silkscreen: {sstats.clean_labels}/{sstats.labels_placed} clean · "
            f"{sstats.collisions_remaining} conflicts · {sstats.runtime_ms:.1f} ms"
        )

    def _on_full_flow(self, evt) -> None:
        """One-click full PCB design flow: Place -> Route -> Silkscreen -> SI & Standards."""
        if self._routing_busy:
            self._cancel_event.set()
            return
        self._apply_mode_preset()
        want_pour = bool(self.chk_auto_pour.GetValue())
        want_silk = bool(self.chk_auto_silk.GetValue())
        self._cancel_event.clear()
        self._routing_busy = True
        self.btn_full.SetLabel("Stop")
        self.btn_place.Enable(False)
        self.btn_route.Enable(False)
        self.gauge.SetValue(5)

        def worker():
            try:
                self._gpu_ready.wait(timeout=15.0)
                backend = self.backend or ComputeBackend(prefer_gpu=True)
                self.backend = backend

                wx.CallAfter(self._on_progress, "1/4 Placing footprints...", 0.12)
                self.board.tracks = []
                self.board.vias = []
                pstats = auto_place_board(self.board)
                self._did_auto_place = True

                wx.CallAfter(self._on_progress, "2/4 Classifying nets & applying standards...", 0.25)
                classify_nets(self.board, self.stackup, self.rules)
                prof = apply_adaptive_profile(self.board, self.stackup, self.rules)

                router = ViaPathRouter(
                    board=self.board,
                    stackup=self.stackup,
                    rules=self.rules,
                    backend=backend,
                    progress_callback=lambda msg, f: wx.CallAfter(self._on_progress, f"3/4 {msg}", 0.28 + 0.56 * f),
                    cancel_event=self._cancel_event,
                )
                tracks, vias, stats = router.route()

                wx.CallAfter(self._on_progress, "4/5 Generating copper pours...", 0.86)
                if want_pour:
                    cpstats = generate_copper_pours(self.board, self.stackup)
                else:
                    from ..copper_pour import CopperPourStats
                    self.board.copper_pours = []
                    cpstats = CopperPourStats()

                wx.CallAfter(self._on_progress, "5/5 Placing silkscreen & auditing...", 0.92)
                if want_silk:
                    sstats = place_silkscreen(self.board)
                else:
                    from ..silkscreen import SilkscreenStats
                    sstats = SilkscreenStats()
                report = analyze_signal_integrity(self.board, self.stackup, self.rules)
                audit = audit_board_standards(self.board, self.stackup, self.rules)
                wx.CallAfter(self._on_full_flow_done, pstats, tracks, vias, stats, cpstats, sstats, report, prof, audit)
            except Exception as exc:
                wx.CallAfter(self._on_route_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_full_flow_done(self, pstats, tracks, vias, stats, cpstats, sstats, report, prof, audit) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._routing_busy = False
        self.btn_full.SetLabel("Full Flow")
        self.btn_place.Enable(True)
        self.btn_route.Enable(True)
        self.gauge.SetValue(100)
        self.last_stats = stats
        self.last_report = report
        self.board_profile = prof
        self._silk_placements = sstats.placements

        self._populate_nets_table()
        self._populate_place_table()
        self._update_auto_summary()
        self.kpi_comp.set_value(f"{stats.completion_pct:.0f}%", ACCENT_PRIMARY if stats.completion_pct >= 99.9 else ACCENT_AMBER)
        self.kpi_len.set_value(f"{stats.total_length_mm:.1f} mm")
        self.kpi_vias.set_value(str(stats.total_vias), ACCENT_CYAN)
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self.kpi_gpu.set_value(f"{stats.gpu_kernel_ms:.0f} ms")
        self.kpi_total.set_value(f"{stats.runtime_ms:.0f} ms")

        self.canvas.set_board(self.board)
        self.canvas.set_silkscreen_placements(sstats.placements)
        self.txt_si.SetValue(format_si_report_markdown(report))
        self.txt_rules.SetValue(format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit))
        self.lbl_status.SetLabel(
            f"Placed {pstats.components_placed} ({pstats.overlaps_remaining} ov, {pstats.drill_conflicts_remaining} drill) · "
            f"Routed {stats.routed_connections}/{stats.total_connections} ({stats.total_vias} vias) · "
            f"Pour {cpstats.zones_created} · Silk {sstats.clean_labels}/{sstats.labels_placed} · "
            f"SI {report.score}/100 · Standards {audit.overall_score}/100"
        )

    def _on_apply(self, evt: wx.CommandEvent) -> None:
        self.btn_apply.Enable(False)
        self.lbl_status.SetLabel("Applying to KiCad...")

        def worker():
            try:
                msg_parts = []
                if self.apply_callback is not None:
                    if self._did_auto_place and self.place_callback is not None:
                        np_cnt = self.place_callback(self.board.footprints)
                        msg_parts.append(f"moved {np_cnt} footprints")
                    nt, nv = self.apply_callback(self.board.tracks, self.board.vias)
                    msg_parts.append(f"committed {nt} segments and {nv} vias")
                    if self.board.copper_pours and self.pour_callback is not None:
                        nz = self.pour_callback(self.board.copper_pours)
                        msg_parts.append(f"poured {nz} copper zone(s)")
                    if self._silk_placements and self.silk_callback is not None:
                        ns = self.silk_callback(self._silk_placements)
                        msg_parts.append(f"placed {ns} silkscreen labels")
                    summary = ", ".join(msg_parts)
                elif self.board.source_path:
                    if self._did_auto_place:
                        save_placed_kicad_pcb(self.board.source_path, self.board.source_path, self.board.footprints)
                    save_routed_kicad_pcb(self.board.source_path, self.board.source_path, self.board, self.board.tracks, self.board.vias)
                    if self.board.copper_pours:
                        save_copper_pours_kicad_pcb(self.board.source_path, self.board.source_path, self.board, self.board.copper_pours)
                    summary = f"saved {self.board.source_path}"
                else:
                    summary = "nothing to apply"
                wx.CallAfter(self._on_apply_done, summary)
            except Exception as exc:
                wx.CallAfter(self._on_apply_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_apply_done(self, summary: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_apply.Enable(True)
        self.lbl_status.SetLabel(f"Applied: {summary}.")
        wx.MessageBox(f"Applied: {summary}.", "ViaPath", wx.OK | wx.ICON_INFORMATION)

    def _on_apply_error(self, err: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_apply.Enable(True)
        self.lbl_status.SetLabel(f"Apply error: {err}")
        wx.MessageBox(err, "ViaPath", wx.OK | wx.ICON_ERROR)

    def _on_export_md(self, evt: wx.CommandEvent) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save SI Report", wildcard="Markdown (*.md)|*.md", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(format_si_report_markdown(self.last_report), encoding="utf-8")

    def _on_export_json(self, evt: wx.CommandEvent) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save SI Report", wildcard="JSON (*.json)|*.json", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(si_report_to_json(self.last_report), encoding="utf-8")
