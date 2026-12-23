"""Interactive wxPython dialog for ViaPath (used by IPC, SWIG, and standalone CLI)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import wx
import wx.grid

from ..gpu_backend import ComputeBackend
from ..impedance import impedance_preset_targets, recommended_width_for_stackup
from ..kicad_sexpr import save_routed_kicad_pcb
from ..models import (
    BoardModel,
    DesignRules,
    NetRole,
    NetRule,
    RoutingStats,
    SIReport,
    Stackup,
    Track,
    Via,
)
from ..net_classifier import classify_nets, recalculate_rule_widths
from ..router import ViaPathRouter
from ..si_analyzer import analyze_signal_integrity, format_si_report_markdown, si_report_to_json
from ..stackup import get_stackup_presets, stackup_from_layer_names
from .preview_canvas import BoardPreviewCanvas


class ViaPathDialog(wx.Dialog):
    """Main interactive ViaPath dialog with Stackup, Net Rules, Preview, and SI Report."""

    def __init__(
        self,
        parent: Optional[wx.Window],
        board: BoardModel,
        apply_callback: Optional[Callable[[List[Track], List[Via]], Tuple[int, int]]] = None,
        mode_label: str = "Standalone",
    ):
        super().__init__(
            parent,
            title=f"ViaPath GPU Router v1.0  —  {board.name}  [{mode_label}]",
            size=(1160, 760),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER | wx.MAXIMIZE_BOX,
        )
        self.SetMinSize((920, 620))

        self.board = board
        self.apply_callback = apply_callback
        self.mode_label = mode_label
        self.backend = ComputeBackend(prefer_gpu=True)
        self.presets = get_stackup_presets()

        # Select stackup matching board's layer count
        self.stackup: Stackup = stackup_from_layer_names(board.copper_layers)
        self.rules = DesignRules(
            allow_vias=(self.stackup.layer_count > 1),
            prefer_gpu=True,
        )
        self.last_stats: Optional[RoutingStats] = None
        self.last_report: Optional[SIReport] = None
        self._net_row_names: List[str] = []
        self._routing_busy = False

        classify_nets(self.board, self.stackup, self.rules)

        self._build_ui()
        self._populate_net_grid()
        self._update_impedance_preview()
        self.Centre()

    def _build_ui(self) -> None:
        root_sizer = wx.BoxSizer(wx.VERTICAL)

        # Header banner
        hdr = wx.Panel(self)
        hdr.SetBackgroundColour(wx.Colour(24, 30, 42))
        hs = wx.BoxSizer(wx.HORIZONTAL)
        title = wx.StaticText(hdr, label="ViaPath  GPU-Accelerated Router & Signal Integrity Suite")
        title.SetForegroundColour(wx.Colour(240, 245, 255))
        title.SetFont(wx.Font(12, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        gpu_tag = (
            f"GPU: {self.backend.info.device_name} ({self.backend.info.backend_name})"
            if self.backend.info.available
            else "Compute: CPU Fallback (NumPy)"
        )
        self.lbl_gpu = wx.StaticText(hdr, label=gpu_tag)
        self.lbl_gpu.SetForegroundColour(
            wx.Colour(92, 232, 165) if self.backend.info.available else wx.Colour(245, 196, 84)
        )
        hs.Add(title, 1, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 12)
        hs.Add(self.lbl_gpu, 0, wx.ALL | wx.ALIGN_CENTER_VERTICAL, 12)
        hdr.SetSizer(hs)
        root_sizer.Add(hdr, 0, wx.EXPAND)

        # Main notebook tabs
        self.notebook = wx.Notebook(self)
        self.notebook.AddPage(self._build_stackup_tab(), "1. Stackup && Rules")
        self.notebook.AddPage(self._build_nets_tab(), "2. Net Classes && Impedance")
        self.notebook.AddPage(self._build_preview_tab(), "3. Live Board Preview")
        self.notebook.AddPage(self._build_si_tab(), "4. SI && DRC Report")
        root_sizer.Add(self.notebook, 1, wx.EXPAND | wx.ALL, 8)

        # Progress bar + status
        stat_row = wx.BoxSizer(wx.HORIZONTAL)
        self.gauge = wx.Gauge(self, range=100, size=(240, 18))
        self.lbl_status = wx.StaticText(
            self,
            label=f"Ready — {self.board.width_mm:.1f} × {self.board.height_mm:.1f} mm, "
                  f"{self.stackup.layer_count}L, {len(self.board.routable_nets())} routable nets.",
        )
        stat_row.Add(self.gauge, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
        stat_row.Add(self.lbl_status, 1, wx.ALIGN_CENTER_VERTICAL)
        root_sizer.Add(stat_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        # Action bar
        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_classify = wx.Button(self, label="Auto-Classify Nets")
        self.btn_bench = wx.Button(self, label="Benchmark GPU")
        self.btn_route = wx.Button(self, label="Route Now (GPU)")
        self.btn_route.SetFont(wx.Font(9, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        self.btn_si = wx.Button(self, label="Re-Analyze SI")
        self.btn_drc = wx.Button(self, label="Run KiCad DRC")
        self.btn_apply = wx.Button(self, label="Apply to KiCad / Save")
        btn_close = wx.Button(self, wx.ID_CLOSE, label="Close")

        btn_row.Add(self.btn_classify, 0, wx.RIGHT, 6)
        btn_row.Add(self.btn_bench, 0, wx.RIGHT, 6)
        btn_row.AddStretchSpacer()
        btn_row.Add(self.btn_route, 0, wx.RIGHT, 6)
        btn_row.Add(self.btn_si, 0, wx.RIGHT, 6)
        btn_row.Add(self.btn_drc, 0, wx.RIGHT, 6)
        btn_row.Add(self.btn_apply, 0, wx.RIGHT, 6)
        btn_row.Add(btn_close, 0)
        root_sizer.Add(btn_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        self.SetSizer(root_sizer)

        # Events
        self.btn_classify.Bind(wx.EVT_BUTTON, self._on_auto_classify)
        self.btn_bench.Bind(wx.EVT_BUTTON, self._on_benchmark_gpu)
        self.btn_route.Bind(wx.EVT_BUTTON, self._on_route)
        self.btn_si.Bind(wx.EVT_BUTTON, self._on_analyze_si)
        self.btn_drc.Bind(wx.EVT_BUTTON, self._on_run_drc)
        self.btn_apply.Bind(wx.EVT_BUTTON, self._on_apply)
        btn_close.Bind(wx.EVT_BUTTON, lambda e: self.EndModal(wx.ID_CLOSE))

    def _build_stackup_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        sizer = wx.BoxSizer(wx.HORIZONTAL)

        # Left column: stackup & dielectric
        left = wx.StaticBoxSizer(wx.VERTICAL, panel, "Layer Stackup (1–4 Layers)")
        left_box = left.GetStaticBox()
        fg = wx.FlexGridSizer(cols=2, hgap=10, vgap=8)
        fg.AddGrowableCol(1)

        preset_names = list(self.presets.keys())
        self.choice_preset = wx.Choice(left_box, choices=preset_names)
        # Pick matching layer count preset
        default_idx = 0
        for i, name in enumerate(preset_names):
            if name.startswith(f"{self.stackup.layer_count}L"):
                default_idx = i
                break
        self.choice_preset.SetSelection(default_idx)
        self.choice_preset.Bind(wx.EVT_CHOICE, self._on_preset_changed)

        self.spin_er = wx.SpinCtrlDouble(left_box, value=str(self.stackup.er), min=2.0, max=12.0, inc=0.1)
        self.spin_temp_rise = wx.SpinCtrlDouble(left_box, value=str(self.rules.temp_rise_c), min=5.0, max=40.0, inc=1.0)
        self.spin_grid = wx.SpinCtrlDouble(left_box, value=str(self.rules.grid_step_mm), min=0.08, max=0.5, inc=0.025)
        self.spin_clearance = wx.SpinCtrlDouble(left_box, value=str(self.rules.default_clearance_mm), min=0.12, max=1.0, inc=0.02)
        self.spin_sig_w = wx.SpinCtrlDouble(left_box, value=str(self.rules.default_signal_width_mm), min=0.12, max=1.0, inc=0.025)
        self.spin_pwr_w = wx.SpinCtrlDouble(left_box, value=str(self.rules.default_power_width_mm), min=0.3, max=4.0, inc=0.05)

        fg.Add(wx.StaticText(left_box, label="Stackup Preset:"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.choice_preset, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Dielectric εr:"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_er, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Power ΔT Limit (°C):"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_temp_rise, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Routing Grid Step (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_grid, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Default Clearance (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_clearance, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Default Signal Width (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_sig_w, 1, wx.EXPAND)
        fg.Add(wx.StaticText(left_box, label="Min Power Width (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        fg.Add(self.spin_pwr_w, 1, wx.EXPAND)
        left.Add(fg, 0, wx.EXPAND | wx.ALL, 10)

        self.txt_imp_preview = wx.TextCtrl(
            left_box,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2,
            size=(-1, 150),
        )
        self.txt_imp_preview.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        left.Add(wx.StaticText(left_box, label="Computed Target Impedance Widths:"), 0, wx.LEFT | wx.TOP, 10)
        left.Add(self.txt_imp_preview, 1, wx.EXPAND | wx.ALL, 10)

        # Right column: routing & optimization controls
        right = wx.StaticBoxSizer(wx.VERTICAL, panel, "Routing Engine & Optimization")
        right_box = right.GetStaticBox()
        rfg = wx.FlexGridSizer(cols=2, hgap=10, vgap=8)
        rfg.AddGrowableCol(1)

        self.spin_ripup = wx.SpinCtrl(right_box, value=str(self.rules.max_ripup_iterations), min=1, max=40)
        self.spin_via_d = wx.SpinCtrlDouble(right_box, value=str(self.rules.via_diameter_mm), min=0.4, max=1.5, inc=0.05)
        self.spin_via_drill = wx.SpinCtrlDouble(right_box, value=str(self.rules.via_drill_mm), min=0.2, max=0.8, inc=0.05)
        self.spin_via_cost = wx.SpinCtrlDouble(right_box, value=str(self.rules.via_cost), min=1.0, max=100.0, inc=2.0)
        self.spin_edge = wx.SpinCtrlDouble(right_box, value=str(self.rules.edge_clearance_mm), min=0.15, max=2.0, inc=0.05)
        self.spin_xtalk_w = wx.SpinCtrlDouble(right_box, value=str(self.rules.crosstalk_spacing_multiplier), min=1.0, max=6.0, inc=0.5)

        rfg.Add(wx.StaticText(right_box, label="Max Rip-Up Iterations:"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_ripup, 1, wx.EXPAND)
        rfg.Add(wx.StaticText(right_box, label="Via Diameter (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_via_d, 1, wx.EXPAND)
        rfg.Add(wx.StaticText(right_box, label="Via Drill (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_via_drill, 1, wx.EXPAND)
        rfg.Add(wx.StaticText(right_box, label="Via Penalty (Minimize Vias):"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_via_cost, 1, wx.EXPAND)
        rfg.Add(wx.StaticText(right_box, label="Board Edge Clearance (mm):"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_edge, 1, wx.EXPAND)
        rfg.Add(wx.StaticText(right_box, label="Crosstalk Spacing Rule (×W):"), 0, wx.ALIGN_CENTER_VERTICAL)
        rfg.Add(self.spin_xtalk_w, 1, wx.EXPAND)
        right.Add(rfg, 0, wx.EXPAND | wx.ALL, 10)

        self.chk_gpu = wx.CheckBox(right_box, label="Enable GPU Compute Acceleration (WGPU / Vulkan)")
        self.chk_gpu.SetValue(self.backend.info.available)
        self.chk_vias = wx.CheckBox(right_box, label="Allow Vias (Automatically disabled on 1-layer stackup)")
        self.chk_vias.SetValue(self.stackup.layer_count > 1)
        self.chk_smooth = wx.CheckBox(right_box, label="Enable Length Minimization & Path Smoothing")
        self.chk_smooth.SetValue(True)
        self.chk_meander = wx.CheckBox(right_box, label="Enable Differential Pair / Bus Length Matching")
        self.chk_meander.SetValue(True)

        right.Add(self.chk_gpu, 0, wx.LEFT | wx.TOP, 10)
        right.Add(self.chk_vias, 0, wx.LEFT | wx.TOP, 6)
        right.Add(self.chk_smooth, 0, wx.LEFT | wx.TOP, 6)
        right.Add(self.chk_meander, 0, wx.LEFT | wx.TOP, 6)

        self.txt_gpu_bench = wx.TextCtrl(
            right_box,
            value=f"Detected GPU: {self.backend.info.device_name}\n"
                  f"Backend: {self.backend.info.backend_name}\n"
                  f"Driver: {self.backend.info.driver}\n"
                  f"Click 'Benchmark GPU' to measure wave-propagation throughput.",
            style=wx.TE_MULTILINE | wx.TE_READONLY,
            size=(-1, 120),
        )
        right.Add(wx.StaticText(right_box, label="Hardware Compute Status:"), 0, wx.LEFT | wx.TOP, 12)
        right.Add(self.txt_gpu_bench, 1, wx.EXPAND | wx.ALL, 10)

        sizer.Add(left, 1, wx.EXPAND | wx.ALL, 8)
        sizer.Add(right, 1, wx.EXPAND | wx.ALL, 8)
        panel.SetSizer(sizer)
        return panel

    def _build_nets_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)
        info = wx.StaticText(
            panel,
            label="Edit per-net role, current (A), target Z0/Zdiff (Ω), trace width (mm), or clearance (mm). "
                  "Power and signal nets automatically receive distinct IPC-2221 / impedance-controlled widths.",
        )
        sizer.Add(info, 0, wx.ALL, 8)

        self.net_grid = wx.grid.Grid(panel)
        cols = ["Net", "Role", "Width (mm)", "Clear (mm)", "Current (A)", "Target Z0 (Ω)", "Ach Z0 (Ω)", "Topology", "Diff Partner", "Match Group"]
        self.net_grid.CreateGrid(0, len(cols))
        for i, c in enumerate(cols):
            self.net_grid.SetColLabelValue(i, c)
        self.net_grid.SetRowLabelSize(36)
        sizer.Add(self.net_grid, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        btn_recalc = wx.Button(panel, label="Recalculate Widths from Stackup & Current/Z0")
        btn_recalc.Bind(wx.EVT_BUTTON, self._on_recalc_widths)
        sizer.Add(btn_recalc, 0, wx.LEFT | wx.BOTTOM, 8)

        panel.SetSizer(sizer)
        return panel

    def _build_preview_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)

        bar = wx.BoxSizer(wx.HORIZONTAL)
        self.layer_checks = {}
        for lname in ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]:
            chk = wx.CheckBox(panel, label=lname)
            chk.SetValue(lname in self.stackup.copper_layer_names)
            chk.Bind(wx.EVT_CHECKBOX, lambda e, n=lname: self.canvas.set_layer_visible(n, e.IsChecked()))
            self.layer_checks[lname] = chk
            bar.Add(chk, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
        btn_fit = wx.Button(panel, label="Zoom Fit")
        btn_fit.Bind(wx.EVT_BUTTON, lambda e: self.canvas.zoom_fit())
        bar.AddStretchSpacer()
        bar.Add(btn_fit, 0)
        sizer.Add(bar, 0, wx.EXPAND | wx.ALL, 6)

        self.canvas = BoardPreviewCanvas(panel, board=self.board)
        sizer.Add(self.canvas, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
        panel.SetSizer(sizer)
        return panel

    def _build_si_tab(self) -> wx.Panel:
        panel = wx.Panel(self.notebook)
        sizer = wx.BoxSizer(wx.VERTICAL)

        self.lbl_si_kpis = wx.StaticText(panel, label="Run routing or 'Re-Analyze SI' to generate Signal Integrity report.")
        self.lbl_si_kpis.SetFont(wx.Font(10, wx.FONTFAMILY_SWISS, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        sizer.Add(self.lbl_si_kpis, 0, wx.ALL, 8)

        self.txt_si_report = wx.TextCtrl(
            panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY,
        )
        self.txt_si_report.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        sizer.Add(self.txt_si_report, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)

        ebtn = wx.BoxSizer(wx.HORIZONTAL)
        b_md = wx.Button(panel, label="Export Markdown Report...")
        b_json = wx.Button(panel, label="Export JSON Report...")
        b_md.Bind(wx.EVT_BUTTON, self._on_export_md)
        b_json.Bind(wx.EVT_BUTTON, self._on_export_json)
        ebtn.Add(b_md, 0, wx.RIGHT, 6)
        ebtn.Add(b_json, 0)
        sizer.Add(ebtn, 0, wx.ALL, 8)

        panel.SetSizer(sizer)
        return panel

    def _sync_rules_from_ui(self) -> None:
        self.stackup.er = float(self.spin_er.GetValue())
        self.rules.temp_rise_c = float(self.spin_temp_rise.GetValue())
        self.rules.grid_step_mm = float(self.spin_grid.GetValue())
        self.rules.default_clearance_mm = float(self.spin_clearance.GetValue())
        self.rules.default_signal_width_mm = float(self.spin_sig_w.GetValue())
        self.rules.default_power_width_mm = float(self.spin_pwr_w.GetValue())
        self.rules.max_ripup_iterations = int(self.spin_ripup.GetValue())
        self.rules.via_diameter_mm = float(self.spin_via_d.GetValue())
        self.rules.via_drill_mm = float(self.spin_via_drill.GetValue())
        self.rules.via_cost = float(self.spin_via_cost.GetValue())
        self.rules.edge_clearance_mm = float(self.spin_edge.GetValue())
        self.rules.crosstalk_spacing_multiplier = float(self.spin_xtalk_w.GetValue())
        self.rules.prefer_gpu = bool(self.chk_gpu.GetValue())
        self.rules.allow_vias = bool(self.chk_vias.GetValue()) and (self.stackup.layer_count > 1)
        self.rules.enable_smoothing = bool(self.chk_smooth.GetValue())
        self.rules.enable_length_matching = bool(self.chk_meander.GetValue())

    def _sync_net_grid_to_rules(self) -> None:
        for row, net_name in enumerate(self._net_row_names):
            rule = self.board.net_rules.get(net_name)
            if rule is None:
                continue
            try:
                role_s = self.net_grid.GetCellValue(row, 1).strip().lower()
                if role_s in {r.value for r in NetRole}:
                    rule.role = NetRole(role_s)
                rule.trace_width_mm = max(0.12, float(self.net_grid.GetCellValue(row, 2)))
                rule.clearance_mm = max(0.12, float(self.net_grid.GetCellValue(row, 3)))
                rule.current_a = max(0.01, float(self.net_grid.GetCellValue(row, 4)))
                z_str = self.net_grid.GetCellValue(row, 5).strip()
                if z_str and z_str != "-":
                    zv = float(z_str)
                    if rule.role == NetRole.DIFF_PAIR:
                        rule.target_zdiff_ohm = zv
                    else:
                        rule.target_z0_ohm = zv
                mg = self.net_grid.GetCellValue(row, 9).strip()
                rule.match_group = mg if mg and mg != "-" else None
            except ValueError:
                continue

    def _populate_net_grid(self) -> None:
        if self.net_grid.GetNumberRows() > 0:
            self.net_grid.DeleteRows(0, self.net_grid.GetNumberRows())
        self._net_row_names = sorted(self.board.net_rules.keys())
        self.net_grid.AppendRows(len(self._net_row_names))
        for r, net_name in enumerate(self._net_row_names):
            rule = self.board.net_rules[net_name]
            target_z = rule.target_zdiff_ohm if rule.role == NetRole.DIFF_PAIR else rule.target_z0_ohm
            vals = [
                rule.net_name,
                rule.role.value,
                f"{rule.trace_width_mm:.3f}",
                f"{rule.clearance_mm:.3f}",
                f"{rule.current_a:.2f}",
                f"{target_z:.1f}" if target_z else "-",
                f"{rule.achieved_z0_ohm:.1f}" if rule.achieved_z0_ohm else "-",
                rule.topology.value,
                rule.diff_partner or "-",
                rule.match_group or "-",
            ]
            for c, v in enumerate(vals):
                self.net_grid.SetCellValue(r, c, v)
                if c in (0, 6, 7, 8):
                    self.net_grid.SetReadOnly(r, c, True)
        self.net_grid.AutoSizeColumns()

    def _update_impedance_preview(self) -> None:
        lines = [f"Stackup: {self.stackup.name} (εr={self.stackup.er:.2f})"]
        for name, (z_target, is_diff) in impedance_preset_targets().items():
            res = recommended_width_for_stackup(
                self.stackup, 0, target_z_ohm=z_target, is_differential=is_diff, gap_mm=0.20, min_width_mm=0.12, max_width_mm=3.0
            )
            lines.append(
                f"  {z_target:5.0f}Ω {'diff' if is_diff else 'SE  '} ({res.topology:15s}): "
                f"w = {res.width_mm:.3f} mm -> {res.z0_ohm:.1f}Ω  ({res.delay_ps_per_mm:.2f} ps/mm)"
            )
        self.txt_imp_preview.SetValue("\n".join(lines))

    def _on_preset_changed(self, evt: wx.CommandEvent) -> None:
        name = self.choice_preset.GetStringSelection()
        if name in self.presets:
            self.stackup = self.presets[name]
            self.spin_er.SetValue(self.stackup.er)
            self.chk_vias.SetValue(self.stackup.layer_count > 1)
            recalculate_rule_widths(self.board.net_rules, self.stackup, self.rules)
            self._populate_net_grid()
            self._update_impedance_preview()

    def _on_auto_classify(self, evt: wx.CommandEvent) -> None:
        self._sync_rules_from_ui()
        classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
        self._populate_net_grid()
        self.lbl_status.SetLabel(f"Classified {len(self.board.net_rules)} nets.")

    def _on_recalc_widths(self, evt: wx.CommandEvent) -> None:
        self._sync_rules_from_ui()
        self._sync_net_grid_to_rules()
        recalculate_rule_widths(self.board.net_rules, self.stackup, self.rules)
        self._populate_net_grid()
        self._update_impedance_preview()

    def _on_benchmark_gpu(self, evt: wx.CommandEvent) -> None:
        self.lbl_status.SetLabel("Running GPU wave-propagation benchmark...")
        wx.Yield()
        res = self.backend.benchmark(256, 256, min(4, max(1, self.stackup.layer_count)))
        self.txt_gpu_bench.SetValue(
            f"Device: {res['device']}\n"
            f"Backend: {res['backend']}\n"
            f"Grid: {res['grid']} ({res['sweeps']} relaxation sweeps)\n"
            f"Elapsed: {res['elapsed_ms']:.2f} ms ({res['cells_per_ms']:.0f} cells/ms)"
        )
        self.lbl_status.SetLabel(f"GPU benchmark finished in {res['elapsed_ms']:.1f} ms.")

    def _on_route(self, evt: wx.CommandEvent) -> None:
        if self._routing_busy:
            return
        self._sync_rules_from_ui()
        self._sync_net_grid_to_rules()
        self._routing_busy = True
        self.btn_route.Enable(False)
        self.gauge.SetValue(5)

        def worker():
            try:
                backend = self.backend if self.rules.prefer_gpu else ComputeBackend(prefer_gpu=False)
                router = ViaPathRouter(
                    board=self.board,
                    stackup=self.stackup,
                    rules=self.rules,
                    backend=backend,
                    progress_callback=lambda msg, f: wx.CallAfter(self._on_progress, msg, f),
                )
                tracks, vias, stats = router.route()
                report = analyze_signal_integrity(self.board, self.stackup, self.rules)
                wx.CallAfter(self._on_route_complete, tracks, vias, stats, report)
            except Exception as exc:
                wx.CallAfter(self._on_route_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_progress(self, msg: str, frac: float) -> None:
        self.lbl_status.SetLabel(msg)
        self.gauge.SetValue(int(frac * 100))

    def _on_route_complete(self, tracks: List[Track], vias: List[Via], stats: RoutingStats, report: SIReport) -> None:
        self._routing_busy = False
        self.btn_route.Enable(True)
        self.gauge.SetValue(100)
        self.last_stats = stats
        self.last_report = report
        self.canvas.set_board(self.board)
        self._show_si_report(report, stats)
        self.lbl_status.SetLabel(
            f"Routed {stats.routed_connections}/{stats.total_connections} ({stats.completion_pct:.0f}%) | "
            f"{stats.total_length_mm:.2f} mm | {stats.total_vias} vias | SI {report.score}/100 | "
            f"{stats.runtime_ms:.0f} ms on {stats.gpu_device}"
        )
        self.notebook.SetSelection(2)  # Show live preview

    def _on_route_error(self, err: str) -> None:
        self._routing_busy = False
        self.btn_route.Enable(True)
        self.lbl_status.SetLabel(f"Routing error: {err}")
        wx.MessageBox(err, "ViaPath Routing Error", wx.OK | wx.ICON_ERROR)

    def _on_analyze_si(self, evt: wx.CommandEvent) -> None:
        self._sync_rules_from_ui()
        self._sync_net_grid_to_rules()
        report = analyze_signal_integrity(self.board, self.stackup, self.rules)
        self.last_report = report
        self._show_si_report(report, self.last_stats)
        self.notebook.SetSelection(3)

    def _show_si_report(self, report: SIReport, stats: Optional[RoutingStats] = None) -> None:
        extra = ""
        if stats is not None:
            extra = (
                f"  |  Completion: {stats.routed_connections}/{stats.total_connections} ({stats.completion_pct:.0f}%)"
                f"  |  Runtime: {stats.runtime_ms:.0f} ms (GPU: {stats.gpu_kernel_ms:.0f} ms)"
            )
        self.lbl_si_kpis.SetLabel(
            f"SI Score: {report.score}/100  |  Length: {report.summary.get('total_length_mm', 0):.2f} mm"
            f"  |  Vias: {report.summary.get('total_vias', 0)}{extra}"
        )
        self.txt_si_report.SetValue(format_si_report_markdown(report))

    def _on_run_drc(self, evt: wx.CommandEvent) -> None:
        if not self.board.source_path:
            wx.MessageBox("Save the board to a .kicad_pcb file first to run kicad-cli DRC.", "DRC", wx.OK | wx.ICON_INFORMATION)
            return
        kicad_cli = shutil.which("kicad-cli") or r"D:\Programs\Kicad\bin\kicad-cli.exe"
        if not Path(kicad_cli).exists():
            wx.MessageBox("kicad-cli.exe not found.", "DRC", wx.OK | wx.ICON_WARNING)
            return
        tmp_pcb = Path(self.board.source_path).with_suffix(".viapath_drc.kicad_pcb")
        tmp_json = Path(self.board.source_path).with_suffix(".viapath_drc.json")
        save_routed_kicad_pcb(self.board.source_path, tmp_pcb, self.board, self.board.tracks, self.board.vias)
        try:
            subprocess.run(
                [kicad_cli, "pcb", "drc", "--format", "json", "--output", str(tmp_json), str(tmp_pcb)],
                check=False,
                capture_output=True,
                text=True,
            )
            if tmp_json.exists():
                data = json.loads(tmp_json.read_text(encoding="utf-8"))
                viols = data.get("violations", [])
                unconn = data.get("unconnected_items", [])
                msg = f"KiCad 10 DRC: {len(viols)} violation(s), {len(unconn)} unconnected item(s)."
                self.lbl_status.SetLabel(msg)
                self.txt_si_report.AppendText(f"\n\n## KiCad 10 DRC Result\n- Violations: {len(viols)}\n- Unconnected: {len(unconn)}\n")
                self.notebook.SetSelection(3)
        finally:
            tmp_pcb.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)

    def _on_apply(self, evt: wx.CommandEvent) -> None:
        if self.apply_callback is not None:
            nt, nv = self.apply_callback(self.board.tracks, self.board.vias)
            self.lbl_status.SetLabel(f"Applied {nt} track segments and {nv} vias to KiCad!")
            wx.MessageBox(f"Committed {nt} tracks and {nv} vias to KiCad.", "ViaPath", wx.OK | wx.ICON_INFORMATION)
        elif self.board.source_path:
            out_path = self.board.source_path
            save_routed_kicad_pcb(self.board.source_path, out_path, self.board, self.board.tracks, self.board.vias)
            self.lbl_status.SetLabel(f"Saved routed board to {out_path}")
            wx.MessageBox(f"Saved routed board to:\n{out_path}", "ViaPath", wx.OK | wx.ICON_INFORMATION)

    def _on_export_md(self, evt: wx.CommandEvent) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save Markdown SI Report", wildcard="Markdown (*.md)|*.md", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(format_si_report_markdown(self.last_report), encoding="utf-8")

    def _on_export_json(self, evt: wx.CommandEvent) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save JSON SI Report", wildcard="JSON (*.json)|*.json", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(si_report_to_json(self.last_report), encoding="utf-8")
