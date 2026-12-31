# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Clean, tabbed Ohmies dark EDA studio UI (IPC, SWIG, standalone)."""

from __future__ import annotations

import copy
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
from ..design_rules_db import DESIGN_GUIDELINES, get_wire_profile
from ..fab_presets import (
    DesignConfigSet,
    apply_config_set_rules,
    build_design_config_sets,
    save_custom_values,
    stackup_for_config_set,
)
from ..gpu_backend import ComputeBackend
from ..jlcpcb import (
    JLCPCB_PROFILES,
    JLCPCBAuditReport,
    JLCPCBProfile,
    apply_jlcpcb_rules,
    audit_jlcpcb,
    default_jlc_profile_for_layers,
    stackup_for_jlc_profile,
)
from ..kicad_sexpr import (
    save_copper_pours_kicad_pcb,
    save_placed_kicad_pcb,
    save_routed_kicad_pcb,
    save_silkscreen_kicad_pcb,
)
from ..models import BoardModel, DesignRules, Footprint, RoutingStats, SIReport, Stackup, Track, Via
from ..net_classifier import classify_nets
from ..placer import auto_place_board
from ..router import OhmiesRouter
from ..si_analyzer import analyze_signal_integrity, format_si_report_markdown, format_si_report_text, si_report_to_json
from ..silkscreen import SilkscreenPlacement, place_silkscreen
from ..standards_engine import audit_board_standards, format_standards_audit_text
from .preview_canvas import BoardPreviewCanvas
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
    BORDER,
    BORDER_SOFT,
    LAYER_DOT_COLORS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    BadgePill,
    CardPanel,
    DarkDropdown,
    DarkProgressBar,
    DarkStepper,
    DarkTabBar,
    DarkToggleChip,
    FullFlowPanel,
    KPICard,
    PillButton,
    enable_dark_scrollbars,
    enable_dark_titlebar,
    friendly_layer_name,
    ui_font,
)

# Top-level page indices
PAGE_BOARD = 0
PAGE_SETUP = 1
PAGE_DATA = 2
PAGE_REPORTS = 3

# Sub-tab indices inside PAGE_DATA
SUB_NETS = 0
SUB_PLACE = 1

# Sub-tab indices inside PAGE_REPORTS
SUB_JLC = 0
SUB_SI = 1
SUB_STD = 2


class OhmiesDialog(wx.Dialog):
    """Ohmies — Resistance is Futile. Tabbed dark studio window."""

    def __init__(
        self,
        parent: Optional[wx.Window],
        board: BoardModel,
        apply_callback: Optional[Callable[[List[Track], List[Via]], Tuple[int, int]]] = None,
        place_callback: Optional[Callable[[List[Footprint]], int]] = None,
        silk_callback: Optional[Callable[[List[SilkscreenPlacement]], int]] = None,
        pour_callback: Optional[Callable[[list], int]] = None,
        apply_all_callback: Optional[Callable[..., dict]] = None,
        mode_label: str = "",
    ):
        super().__init__(
            parent,
            title="Ohmies — Resistance is Futile",
            size=(1280, 820),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER | wx.MAXIMIZE_BOX | wx.MINIMIZE_BOX,
        )
        min_w, min_h = 820, 540
        self.SetMinSize((min_w, min_h))
        init_w, init_h = 1280, 820
        try:
            idx = wx.Display.GetFromWindow(self)
            if idx == wx.NOT_FOUND:
                idx = 0
            area = wx.Display(idx).GetClientArea()
            if area.width > 0 and area.height > 0:
                init_w = min(init_w, max(min_w, int(area.width * 0.94)))
                init_h = min(init_h, max(min_h, int(area.height * 0.92)))
        except Exception:
            pass
        self.SetSize((init_w, init_h))
        self.SetBackgroundColour(BG_APP)
        enable_dark_titlebar(self)

        self.board = board
        self.apply_callback = apply_callback
        self.place_callback = place_callback
        self.silk_callback = silk_callback
        self.pour_callback = pour_callback
        self.apply_all_callback = apply_all_callback
        self.mode_label = mode_label
        self._did_auto_place = False
        self._dirty_place = False
        self._dirty_routes = False
        self._dirty_pours = False
        self._dirty_silk = False
        self._silk_placements: List[SilkscreenPlacement] = []
        ref_counts: dict[str, int] = {}
        for _fp in board.footprints:
            if _fp.ref:
                ref_counts[_fp.ref] = ref_counts.get(_fp.ref, 0) + 1
        self._duplicate_refs: List[str] = sorted(r for r, c in ref_counts.items() if c > 1)
        self.backend: Optional[ComputeBackend] = None
        self._gpu_ready = threading.Event()
        self._cancel_event = threading.Event()

        self._config_sets = build_design_config_sets()
        self._config_keys = list(self._config_sets.keys())
        self.config_set: DesignConfigSet = self._config_sets["CUSTOM_03_05"]
        self._jlc_keys = list(JLCPCB_PROFILES.keys())
        self.jlc_profile: JLCPCBProfile = JLCPCB_PROFILES.get(
            self.config_set.jlc_profile_key, default_jlc_profile_for_layers(len(board.copper_layers))
        )
        self.stackup: Stackup = stackup_for_config_set(self.config_set, len(board.copper_layers))
        self.rules = DesignRules(
            allow_vias=(self.stackup.layer_count > 1),
            prefer_gpu=True,
            default_power_width_mm=self.config_set.power_width_mm,
            default_signal_width_mm=self.config_set.signal_width_mm,
            default_clearance_mm=self.config_set.clearance_mm,
            edge_clearance_mm=self.config_set.edge_clearance_mm,
            grid_step_mm=self.config_set.grid_step_mm,
            via_cost=self.config_set.via_cost,
            max_ripup_iterations=self.config_set.max_ripup,
        )
        self.jlc_profile = apply_config_set_rules(self.config_set, self.rules, self.stackup, preserve_user_widths=False)
        self.last_stats: Optional[RoutingStats] = None
        self.last_report: Optional[SIReport] = None
        self.last_jlc: Optional[JLCPCBAuditReport] = None
        self._routing_busy = False
        self._net_filter_text = ""

        self._build_ui()
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)
        self.Bind(wx.EVT_SIZE, self._on_dialog_size)
        self.Bind(wx.EVT_MAXIMIZE, lambda e: (e.Skip(), wx.CallAfter(self._on_after_window_state)))
        self.Centre()

        threading.Thread(target=self._bootstrap_async, daemon=True).start()

    def _on_after_window_state(self) -> None:
        if not self or self.IsBeingDeleted() or self.IsIconized():
            return
        self.Layout()
        self._autosize_visible_grids()

    def _on_dialog_size(self, evt: wx.SizeEvent) -> None:
        if not self.IsIconized():
            wx.CallAfter(self._on_after_window_state)
        evt.Skip()

    def _bootstrap_async(self) -> None:
        backend = ComputeBackend(prefer_gpu=True)
        self.backend = backend
        self._gpu_ready.set()
        classify_nets(self.board, self.stackup, self.rules)
        prof = apply_adaptive_profile(self.board, self.stackup, self.rules, preserve_explicit=True)
        audit = audit_board_standards(self.board, self.stackup, self.rules)
        jlc = audit_jlcpcb(self.board, self.stackup, self.rules, self.jlc_profile, self._silk_placements)
        wx.CallAfter(self._on_bootstrap_done, backend, prof, audit, jlc)

    def _on_bootstrap_done(self, backend: ComputeBackend, prof, audit, jlc: JLCPCBAuditReport) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.board_profile = prof
        self.last_jlc = jlc
        gpu_text = backend.info.device_name if backend.info.available else "CPU Fallback"
        self.badge_gpu.set_badge(gpu_text, ACCENT_PRIMARY if backend.info.available else ACCENT_AMBER)
        self._update_jlc_badge(jlc)
        self._populate_nets_table()
        self._populate_place_table()
        self._populate_jlc_table(jlc)
        self._update_auto_summary()
        self._set_styled_report(
            self.txt_rules,
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit),
        )
        self.canvas.jlc_edge_mm = max(self.jlc_profile.std_min_edge_mm, self.spin_edge.GetValue())
        self.canvas.Refresh(False)
        if self._duplicate_refs:
            prev = ", ".join(self._duplicate_refs[:8]) + ("…" if len(self._duplicate_refs) > 8 else "")
            self.lbl_status.SetLabel(
                f"Warning: {len(self._duplicate_refs)} duplicate footprint ref(s) ({prev}) — clean duplicates before placing/applying."
            )

    def _update_jlc_badge(self, jlc: JLCPCBAuditReport) -> None:
        col = ACCENT_PRIMARY if jlc.cost_tier.startswith("Standard") else (
            ACCENT_AMBER if jlc.cost_tier == "Extra Fee" else ACCENT_ROSE
        )
        self.badge_jlc.set_badge(f"JLC {jlc.score}/100 · {jlc.cost_tier}", col)
        self.kpi_jlc.set_value(f"{jlc.score}/100", col)

    def _on_key(self, evt: wx.KeyEvent) -> None:
        if isinstance(self.FindFocus(), wx.TextCtrl):
            evt.Skip()
            return
        code = evt.GetKeyCode()
        if code in (ord("F"), ord("f")):
            self.canvas.zoom_fit()
            return
        if code in (ord("P"), ord("p")):
            self._on_auto_place(None)
            return
        if code in (ord("R"), ord("r")):
            self._on_route(None)
            return
        if code in (ord("G"), ord("g")):
            nv = not self.chip_rats.GetValue()
            self.chip_rats.SetValue(nv)
            self.canvas.set_ratsnest_visible(nv)
            return
        if code in (ord("C"), ord("c")):
            nv = not self.chip_crtyd.GetValue()
            self.chip_crtyd.SetValue(nv)
            self.canvas.set_courtyards_visible(nv)
            return
        evt.Skip()

    def _sec(self, parent: wx.Window, text: str, color: wx.Colour = TEXT_MUTED) -> wx.StaticText:
        lbl = wx.StaticText(parent, label=text)
        lbl.SetFont(ui_font(7, bold=True))
        lbl.SetForegroundColour(color)
        return lbl

    # ── Top-level layout ───────────────────────────────────────────────
    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)

        # Header Bar (Ohmies logo + wordmark + tagline)
        topbar = wx.Panel(self)
        topbar.SetBackgroundColour(BG_PANEL)
        tbs = wx.BoxSizer(wx.HORIZONTAL)

        logo_path = Path(__file__).resolve().parent.parent.parent / "resources" / "ohmies_icon.png"
        if logo_path.exists():
            try:
                img = wx.Image(str(logo_path), wx.BITMAP_TYPE_PNG)
                if img.IsOk():
                    img = img.Scale(32, 32, wx.IMAGE_QUALITY_HIGH)
                    logo_bmp = wx.StaticBitmap(topbar, bitmap=wx.Bitmap(img))
                    tbs.Add(logo_bmp, 0, wx.LEFT | wx.ALIGN_CENTER_VERTICAL, 12)
            except Exception:
                pass

        brand_wrap = wx.BoxSizer(wx.VERTICAL)
        brand = wx.StaticText(topbar, label="Ohmies")
        brand.SetFont(ui_font(13, bold=True))
        brand.SetForegroundColour(TEXT_PRIMARY)
        tagline = wx.StaticText(topbar, label="Resistance is Futile")
        tagline.SetFont(ui_font(7, bold=True))
        tagline.SetForegroundColour(ACCENT_COPPER)
        brand_wrap.Add(brand, 0)
        brand_wrap.Add(tagline, 0)

        self.badge_gpu = BadgePill(topbar, "Starting…", TEXT_SECONDARY)
        self.badge_jlc = BadgePill(topbar, "JLC Auditing…", TEXT_SECONDARY)

        outline_tag = "Edge.Cuts" if self.board.has_real_outline else "No Edge.Cuts"
        meta = (
            f"{self.board.name}  ·  {self.board.width_mm:.1f} × {self.board.height_mm:.1f} mm ({outline_tag})"
            f"  ·  {self.stackup.layer_count}L  ·  {len(self.board.routable_nets())} nets"
        )
        lbl_meta = wx.StaticText(topbar, label=meta, style=wx.ST_ELLIPSIZE_END | wx.ST_NO_AUTORESIZE)
        lbl_meta.SetFont(ui_font(8))
        lbl_meta.SetForegroundColour(TEXT_SECONDARY if self.board.has_real_outline else ACCENT_AMBER)
        lbl_meta.SetMinSize((60, -1))

        self.btn_apply = PillButton(topbar, label="Apply to KiCad", variant="cyan", min_width=116, height=30)
        self.btn_close = PillButton(topbar, label="Close", min_width=64, height=30)

        tbs.Add(brand_wrap, 0, wx.LEFT | wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
        tbs.Add(self.badge_gpu, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 8)
        tbs.Add(self.badge_jlc, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 14)
        tbs.Add(lbl_meta, 1, wx.ALIGN_CENTER_VERTICAL)
        tbs.Add(self.btn_apply, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 8)
        tbs.Add(self.btn_close, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 12)
        topbar.SetSizer(tbs)
        topbar.SetMinSize((-1, 52))
        root.Add(topbar, 0, wx.EXPAND)

        # Primary Navigation Tabs (cleanly separates workflow!)
        self.main_tabs = DarkTabBar(
            self,
            tabs=["Board", "Rules", "Design Data", "Audit & Reports"],
            on_select=self._select_page,
            height=34,
        )
        root.Add(self.main_tabs, 0, wx.EXPAND)

        # Stacked Tab Pages
        self._page_host = wx.Panel(self)
        self._page_host.SetBackgroundColour(BG_APP)
        phs = wx.BoxSizer(wx.VERTICAL)
        self._pages: List[wx.Panel] = [
            self._build_board_page(self._page_host),
            self._build_setup_page(self._page_host),
            self._build_data_page(self._page_host),
            self._build_reports_page(self._page_host),
        ]
        self._active_page = PAGE_BOARD
        for i, p in enumerate(self._pages):
            p.Show(i == PAGE_BOARD)
            phs.Add(p, 1, wx.EXPAND)
        self._page_host.SetSizer(phs)
        root.Add(self._page_host, 1, wx.EXPAND)

        # Persistent Footer Progress & Status Bar
        footer = wx.Panel(self)
        footer.SetBackgroundColour(BG_PANEL)
        fs = wx.BoxSizer(wx.VERTICAL)
        self.gauge = DarkProgressBar(footer, height=3)
        fs.Add(self.gauge, 0, wx.EXPAND)
        frow = wx.BoxSizer(wx.HORIZONTAL)
        self.lbl_status = wx.StaticText(footer, label="Ready — click EXECUTE FULL FLOW to place, route, pour, and add silkscreen.")
        self.lbl_status.SetFont(ui_font(8))
        self.lbl_status.SetForegroundColour(TEXT_SECONDARY)
        frow.Add(self.lbl_status, 1, wx.ALIGN_CENTER_VERTICAL)
        fs.Add(frow, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 6)
        footer.SetSizer(fs)
        root.Add(footer, 0, wx.EXPAND)

        self.SetSizer(root)

        # Global bindings
        self.btn_apply.Bind(wx.EVT_BUTTON, self._on_apply)
        self.btn_close.Bind(wx.EVT_BUTTON, lambda e: self.EndModal(wx.ID_CLOSE))

    # ── Page 0: Board (Hero canvas + KPIs + quick actions) ─────────────
    def _build_board_page(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        page.SetBackgroundColour(BG_APP)
        s = wx.BoxSizer(wx.VERTICAL)

        # Quick-config bar right on main Board page (wraps cleanly on narrow windows!)
        qcard = CardPanel(page, padding=8, bg_outside=BG_APP)
        qrow = wx.WrapSizer(wx.HORIZONTAL)

        lbl_qp = wx.StaticText(qcard, label="PRIORITY")
        lbl_qp.SetFont(ui_font(7, bold=True))
        lbl_qp.SetForegroundColour(TEXT_MUTED)
        modes_dict = DESIGN_GUIDELINES["modes"]
        self._mode_keys = list(modes_dict.keys())
        self.choice_mode = DarkDropdown(
            qcard,
            choices=[modes_dict[k]["label"] for k in self._mode_keys],
            selection=len(self._mode_keys) - 1 if "jlcpcb" in self._mode_keys else 0,
            height=26,
        )
        self.choice_mode.SetMinSize((148, 26))

        lbl_ql = wx.StaticText(qcard, label="CONFIG SET")
        lbl_ql.SetFont(ui_font(7, bold=True))
        lbl_ql.SetForegroundColour(TEXT_MUTED)
        self.choice_jlc = DarkDropdown(
            qcard,
            choices=[self._config_sets[k].label for k in self._config_keys],
            selection=self._config_keys.index(self.config_set.key),
            on_change=lambda idx: self._on_config_set_changed(),
            height=26,
        )
        self.choice_jlc.SetMinSize((210, 26))

        lbl_qe = wx.StaticText(qcard, label="EDGE (mm)")
        lbl_qe.SetFont(ui_font(7, bold=True))
        lbl_qe.SetForegroundColour(TEXT_MUTED)
        self.spin_edge = DarkStepper(
            qcard, value=2.00, min_val=0.50, max_val=6.00, inc=0.25, decimals=2,
            on_change=self._on_edge_margin_changed, height=26,
        )
        self.spin_edge.SetMinSize((108, 26))

        self.chip_vias = DarkToggleChip(
            qcard, "Allow Vias", checked=self.stackup.layer_count > 1,
            dot_color=ACCENT_CYAN, height=26,
        )
        self.chip_vias.Enable(self.stackup.layer_count > 1)

        qrow.Add(lbl_qp, 0, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 4)
        qrow.Add(self.choice_mode, 0, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 8)
        qrow.Add(lbl_ql, 0, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 4)
        qrow.Add(self.choice_jlc, 1, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 8)
        qrow.Add(lbl_qe, 0, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 4)
        qrow.Add(self.spin_edge, 0, wx.RIGHT | wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 8)
        qrow.Add(self.chip_vias, 0, wx.TOP | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 4)
        qcard.add(qrow, 0, wx.EXPAND)
        s.Add(qcard, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

        # Compact KPI strip
        krow = wx.BoxSizer(wx.HORIZONTAL)
        self.kpi_comp = KPICard(page, "Completion", "—", ACCENT_PRIMARY)
        self.kpi_len = KPICard(page, "Length", "—", TEXT_PRIMARY)
        self.kpi_vias = KPICard(page, "Vias", "—", ACCENT_CYAN)
        self.kpi_si = KPICard(page, "SI Score", "—", ACCENT_PRIMARY)
        self.kpi_jlc = KPICard(page, "JLCPCB DFM", "—", ACCENT_PRIMARY)
        self.kpi_time = KPICard(page, "Runtime", "—", TEXT_SECONDARY)
        for i, k in enumerate((self.kpi_comp, self.kpi_len, self.kpi_vias, self.kpi_si, self.kpi_jlc, self.kpi_time)):
            k.SetMinSize((100, 42))
            krow.Add(k, 1, wx.EXPAND | (wx.RIGHT if i < 5 else 0), 8)
        s.Add(krow, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

        # Layer & overlay chip bar (wraps cleanly so SI/DRC/Fit never crop off-screen)
        lbar = wx.WrapSizer(wx.HORIZONTAL)
        self.layer_chips = {}
        for lname in ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"):
            chip = DarkToggleChip(
                page,
                label=friendly_layer_name(lname, self.stackup, include_role=True),
                checked=(lname in self.stackup.copper_layer_names),
                dot_color=LAYER_DOT_COLORS.get(lname, ACCENT_CYAN),
                on_toggle=lambda v, n=lname: self.canvas.set_layer_visible(n, v),
            )
            chip.SetToolTip(f"{friendly_layer_name(lname)} copper layer ({lname})")
            self.layer_chips[lname] = chip
            lbar.Add(chip, 0, wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)

        sep = wx.Panel(page, size=(1, 16))
        sep.SetBackgroundColour(BORDER)
        lbar.Add(sep, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)

        self.chip_rats = DarkToggleChip(page, "Rats", checked=True, on_toggle=lambda v: self.canvas.set_ratsnest_visible(v))
        self.chip_crtyd = DarkToggleChip(page, "CrtYd", checked=True, on_toggle=lambda v: self.canvas.set_courtyards_visible(v))
        chip_jlc = DarkToggleChip(page, "JLC Safe", checked=True, dot_color=ACCENT_PRIMARY, on_toggle=lambda v: self.canvas.set_jlc_safe_visible(v))
        chip_refs = DarkToggleChip(page, "Refs", checked=True, on_toggle=lambda v: self.canvas.set_labels_visible(v))
        for ch in (self.chip_rats, self.chip_crtyd, chip_jlc, chip_refs):
            lbar.Add(ch, 0, wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)

        self.lbl_hover = wx.StaticText(page, label="", size=(160, -1), style=wx.ALIGN_RIGHT | wx.ST_ELLIPSIZE_END | wx.ST_NO_AUTORESIZE)
        self.lbl_hover.SetFont(ui_font(8, mono=True))
        self.lbl_hover.SetForegroundColour(ACCENT_CYAN)
        lbar.Add(self.lbl_hover, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 6)

        self.btn_si = PillButton(page, label="SI Report", min_width=72, height=24)
        self.btn_drc = PillButton(page, label="KiCad DRC", min_width=80, height=24)
        btn_fit = PillButton(page, label="Fit", min_width=44, height=24)
        self.btn_si.Bind(wx.EVT_BUTTON, self._on_analyze_si)
        self.btn_drc.Bind(wx.EVT_BUTTON, self._on_run_drc)
        btn_fit.Bind(wx.EVT_BUTTON, lambda e: self.canvas.zoom_fit())
        lbar.Add(self.btn_si, 0, wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)
        lbar.Add(self.btn_drc, 0, wx.RIGHT | wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)
        lbar.Add(btn_fit, 0, wx.BOTTOM | wx.ALIGN_CENTER_VERTICAL, 5)
        s.Add(lbar, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

        # Full-space Hero PCB Canvas
        cborder = wx.Panel(page)
        cborder.SetBackgroundColour(BORDER_SOFT)
        cbs = wx.BoxSizer(wx.VERTICAL)
        self.canvas = BoardPreviewCanvas(cborder, board=self.board, hover_callback=self._on_hover)
        cbs.Add(self.canvas, 1, wx.EXPAND | wx.ALL, 1)
        cborder.SetSizer(cbs)
        s.Add(cborder, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

        # Two-row Ohmies Full Flow widget (01 PLACE · 02 ROUTE · 03 POUR · 04 SILK + Copper CTA)
        self.flow_panel = FullFlowPanel(
            page,
            on_execute=lambda: self._on_full_flow(None),
            on_step=self._on_flow_step_click,
        )
        s.Add(self.flow_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 10)

        page.SetSizer(s)
        return page

    def _on_flow_step_click(self, idx: int) -> None:
        if idx == 0:
            self._on_auto_place(None)
        elif idx == 1:
            self._on_route(None)
        elif idx == 2:
            self._on_copper_pour(None)
        elif idx == 3:
            self._on_place_silk(None)

    # ── Page 1: Setup & Rules (scrollable 2-column cards — zero cropping!) ─
    def _build_setup_page(self, parent: wx.Window) -> wx.Panel:
        page = wx.ScrolledWindow(parent, style=wx.VSCROLL)
        page.ShowScrollbars(wx.SHOW_SB_NEVER, wx.SHOW_SB_DEFAULT)
        page.SetScrollRate(0, 14)
        page.SetBackgroundColour(BG_APP)
        outer = wx.BoxSizer(wx.VERTICAL)
        cols = wx.BoxSizer(wx.HORIZONTAL)

        # Card A: Full Flow Automation & Optimization
        card_fab = CardPanel(page, padding=18, bg_outside=BG_APP)
        card_fab.add(self._sec(card_fab, "AUTOMATION && JLCPCB OPTIMIZATION", ACCENT_COPPER), 0, wx.BOTTOM, 10)

        lbl_note = wx.StaticText(
            card_fab,
            label="Quick priority, layer stackup, 2.00 mm edge margin, and Allow Vias live on the Board tab.\nUse the options below to customize Full Flow stages and auto-detected net sizing.",
        )
        lbl_note.SetForegroundColour(TEXT_SECONDARY)
        lbl_note.SetFont(ui_font(8))
        card_fab.add(lbl_note, 0, wx.BOTTOM, 14)

        card_fab.add(self._sec(card_fab, "FULL FLOW STAGES"), 0, wx.BOTTOM, 8)
        tgrid = wx.WrapSizer(wx.HORIZONTAL)
        self.chip_snap = DarkToggleChip(card_fab, "Snap 0.25 mm Grid", checked=True, height=32)
        self.chip_pour = DarkToggleChip(card_fab, "Copper Pour", checked=True, dot_color=ACCENT_PRIMARY, height=32)
        self.chip_silk = DarkToggleChip(card_fab, "Silkscreen", checked=True, height=32)
        for ch in (self.chip_snap, self.chip_pour, self.chip_silk):
            tgrid.Add(ch, 0, wx.RIGHT | wx.BOTTOM, 8)
        card_fab.add(tgrid, 0, wx.EXPAND | wx.BOTTOM, 14)

        card_fab.add(self._sec(card_fab, "AUTO-DETECTED NET SUMMARY"), 0, wx.BOTTOM, 6)
        self.lbl_auto_summary = wx.StaticText(card_fab, label="Analyzing nets…")
        self.lbl_auto_summary.SetFont(ui_font(9))
        self.lbl_auto_summary.SetForegroundColour(TEXT_SECONDARY)
        card_fab.add(self.lbl_auto_summary, 0, wx.EXPAND | wx.BOTTOM, 18)

        self.btn_jlc_opt = PillButton(card_fab, label="Optimize All Rules for JLCPCB", variant="primary", min_width=220, height=34)
        self.btn_jlc_opt.Bind(wx.EVT_BUTTON, self._on_jlc_optimize)
        card_fab.add(self.btn_jlc_opt, 0, wx.ALIGN_LEFT)

        # Card B: Geometry, Widths & Utilities
        card_geo = CardPanel(page, padding=18, bg_outside=BG_APP)
        card_geo.add(self._sec(card_geo, "CLEARANCES && TRACE WIDTHS", ACCENT_CYAN), 0, wx.BOTTOM, 12)

        ggrid = wx.FlexGridSizer(cols=2, hgap=16, vgap=14)
        ggrid.AddGrowableCol(1)

        def _add_step(lbl_txt: str, hint: str, val: float, mn: float, mx: float, inc: float, on_ch=None) -> DarkStepper:
            wrap = wx.BoxSizer(wx.VERTICAL)
            lbl = wx.StaticText(card_geo, label=lbl_txt)
            lbl.SetForegroundColour(TEXT_PRIMARY)
            lbl.SetFont(ui_font(9))
            hl = wx.StaticText(card_geo, label=hint)
            hl.SetForegroundColour(TEXT_MUTED)
            hl.SetFont(ui_font(7))
            wrap.Add(lbl, 0)
            wrap.Add(hl, 0)
            st = DarkStepper(card_geo, value=val, min_val=mn, max_val=mx, inc=inc, decimals=2, on_change=on_ch, height=30)
            ggrid.Add(wrap, 0, wx.ALIGN_CENTER_VERTICAL)
            ggrid.Add(st, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
            return st

        self.spin_clr = _add_step(
            "Min Clearance (mm)", "Space between copper nets (JLC std >= 0.15 mm)",
            self.rules.default_clearance_mm, 0.10, 1.50, 0.02,
            on_ch=lambda v: setattr(self.rules, "default_clearance_mm", float(v)),
        )
        self.spin_pwr = _add_step(
            "Power Trace Width (mm)", "Base width for VCC / 3V3 / 5V / GND rails",
            self.rules.default_power_width_mm, 0.30, 3.00, 0.05,
            on_ch=lambda v: setattr(self.rules, "default_power_width_mm", float(v)),
        )
        self.spin_sig = _add_step(
            "Signal Trace Width (mm)", "Default width for IO / UART / general signals",
            self.rules.default_signal_width_mm, 0.10, 1.20, 0.05,
            on_ch=lambda v: setattr(self.rules, "default_signal_width_mm", float(v)),
        )
        card_geo.add(ggrid, 0, wx.EXPAND | wx.BOTTOM, 22)

        card_geo.add(self._sec(card_geo, "UTILITIES"), 0, wx.BOTTOM, 8)
        urow = wx.WrapSizer(wx.HORIZONTAL)
        self.btn_save_custom = PillButton(card_geo, label="Save as Custom", variant="primary", min_width=122, height=30)
        self.btn_reclassify = PillButton(card_geo, label="Re-classify Nets", min_width=122, height=30)
        self.btn_labels = PillButton(card_geo, label="Label Guide", min_width=98, height=30)
        self.btn_bench = PillButton(card_geo, label="Benchmark GPU", min_width=116, height=30)
        self.btn_save_custom.Bind(wx.EVT_BUTTON, self._on_save_custom)
        self.btn_reclassify.Bind(wx.EVT_BUTTON, self._on_reclassify)
        self.btn_labels.Bind(wx.EVT_BUTTON, self._on_open_label_guide)
        self.btn_bench.Bind(wx.EVT_BUTTON, self._on_benchmark_gpu)
        urow.Add(self.btn_save_custom, 0, wx.RIGHT | wx.BOTTOM, 8)
        urow.Add(self.btn_reclassify, 0, wx.RIGHT | wx.BOTTOM, 8)
        urow.Add(self.btn_labels, 0, wx.RIGHT | wx.BOTTOM, 8)
        urow.Add(self.btn_bench, 0, wx.BOTTOM, 8)
        card_geo.add(urow, 0, wx.EXPAND)

        cols.Add(card_fab, 1, wx.EXPAND | wx.RIGHT, 12)
        cols.Add(card_geo, 1, wx.EXPAND)
        outer.Add(cols, 0, wx.EXPAND | wx.ALL, 16)
        outer.AddStretchSpacer()

        page.SetSizer(outer)
        page.FitInside()
        return page

    # ── Page 2: Nets & Placement (full-height clean tables!) ───────────
    def _build_data_page(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        page.SetBackgroundColour(BG_APP)
        s = wx.BoxSizer(wx.VERTICAL)

        self.data_tabs = DarkTabBar(
            page,
            tabs=["Nets & Wire Classes", "Component Placement"],
            on_select=self._select_data_sub,
            height=32,
        )
        s.Add(self.data_tabs, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

        host = wx.Panel(page)
        host.SetBackgroundColour(BG_PANEL)
        hs = wx.BoxSizer(wx.VERTICAL)

        # Sub 0: Nets
        p_nets = wx.Panel(host)
        p_nets.SetBackgroundColour(BG_PANEL)
        ns = wx.BoxSizer(wx.VERTICAL)
        frow = wx.BoxSizer(wx.HORIZONTAL)
        lbl_f = wx.StaticText(p_nets, label="Filter:")
        lbl_f.SetForegroundColour(TEXT_MUTED)
        lbl_f.SetFont(ui_font(8, bold=True))
        self.txt_net_filter = wx.TextCtrl(p_nets, size=(260, 24), style=wx.BORDER_SIMPLE)
        self.txt_net_filter.SetBackgroundColour(BG_ELEVATED)
        self.txt_net_filter.SetForegroundColour(TEXT_PRIMARY)
        self.txt_net_filter.Bind(wx.EVT_TEXT, self._on_net_filter)
        frow.Add(lbl_f, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 8)
        frow.Add(self.txt_net_filter, 0, wx.ALIGN_CENTER_VERTICAL)
        ns.Add(frow, 0, wx.LEFT | wx.TOP, 10)

        self.net_grid = wx.grid.Grid(p_nets)
        self._style_grid(self.net_grid, ["Net", "Type", "Width", "Clear", "Iso", "Z0 (Ω)", "Max vias", "Standard", "Notes"])
        ns.Add(self.net_grid, 1, wx.EXPAND | wx.ALL, 10)
        p_nets.SetSizer(ns)

        # Sub 1: Placement
        p_place = wx.Panel(host)
        p_place.SetBackgroundColour(BG_PANEL)
        ps = wx.BoxSizer(wx.VERTICAL)
        self.place_grid = wx.grid.Grid(p_place)
        self._style_grid(self.place_grid, ["Ref", "Value", "Role", "Edge.Cuts", "X (mm)", "Y (mm)", "Angle (°)", "Notes"])
        ps.Add(self.place_grid, 1, wx.EXPAND | wx.ALL, 10)
        p_place.SetSizer(ps)

        self._data_subs = [p_nets, p_place]
        self._active_data_sub = SUB_NETS
        p_place.Hide()
        hs.Add(p_nets, 1, wx.EXPAND)
        hs.Add(p_place, 1, wx.EXPAND)
        host.SetSizer(hs)
        s.Add(host, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        page.SetSizer(s)
        return page

    # ── Page 3: Reports & Checks (JLCPCB, SI, Standards & DRC) ─────────
    def _build_reports_page(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        page.SetBackgroundColour(BG_APP)
        s = wx.BoxSizer(wx.VERTICAL)

        self.rep_tabs = DarkTabBar(
            page,
            tabs=["JLCPCB DFM", "Signal Integrity", "Standards · DRC"],
            on_select=self._select_report_sub,
            height=32,
        )
        s.Add(self.rep_tabs, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

        host = wx.Panel(page)
        host.SetBackgroundColour(BG_PANEL)
        hs = wx.BoxSizer(wx.VERTICAL)

        # Sub 0: JLCPCB DFM
        p_jlc = wx.Panel(host)
        p_jlc.SetBackgroundColour(BG_PANEL)
        js = wx.BoxSizer(wx.VERTICAL)
        self.jlc_grid = wx.grid.Grid(p_jlc)
        self._style_grid(self.jlc_grid, ["Metric", "Status", "Current", "JLCPCB Std", "JLCPCB Min", "Details"])
        js.Add(self.jlc_grid, 1, wx.EXPAND | wx.ALL, 10)
        jrow = wx.BoxSizer(wx.HORIZONTAL)
        b_opt = PillButton(p_jlc, label="Optimize Rules for JLCPCB", variant="primary", min_width=196, height=28)
        b_aud = PillButton(p_jlc, label="Re-Audit", min_width=92, height=28)
        b_opt.Bind(wx.EVT_BUTTON, self._on_jlc_optimize)
        b_aud.Bind(wx.EVT_BUTTON, lambda e: self._refresh_jlc_audit(switch_page=False))
        jrow.Add(b_opt, 0, wx.RIGHT, 8)
        jrow.Add(b_aud, 0)
        js.Add(jrow, 0, wx.LEFT | wx.BOTTOM, 10)
        p_jlc.SetSizer(js)

        # Sub 1: Signal Integrity
        p_si = wx.Panel(host)
        p_si.SetBackgroundColour(BG_PANEL)
        sis = wx.BoxSizer(wx.VERTICAL)
        self.txt_si = wx.TextCtrl(p_si, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.BORDER_NONE)
        self.txt_si.SetBackgroundColour(BG_CANVAS)
        self.txt_si.SetForegroundColour(TEXT_PRIMARY)
        self.txt_si.SetFont(ui_font(9, mono=True))
        enable_dark_scrollbars(self.txt_si)
        sis.Add(self.txt_si, 1, wx.EXPAND | wx.ALL, 10)
        srow = wx.BoxSizer(wx.HORIZONTAL)
        b_md = PillButton(p_si, label="Export Markdown", min_width=136, height=28)
        b_js = PillButton(p_si, label="Export JSON", min_width=116, height=28)
        b_md.Bind(wx.EVT_BUTTON, self._on_export_md)
        b_js.Bind(wx.EVT_BUTTON, self._on_export_json)
        srow.Add(b_md, 0, wx.RIGHT, 8)
        srow.Add(b_js, 0)
        sis.Add(srow, 0, wx.LEFT | wx.BOTTOM, 10)
        p_si.SetSizer(sis)

        # Sub 2: Standards & DRC (matched readable Cream + Copper/Green/Amber/Red styling)
        p_std = wx.Panel(host)
        p_std.SetBackgroundColour(BG_PANEL)
        sts = wx.BoxSizer(wx.VERTICAL)
        self.txt_rules = wx.TextCtrl(p_std, value="", style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.BORDER_NONE)
        self.txt_rules.SetBackgroundColour(BG_CANVAS)
        self.txt_rules.SetForegroundColour(TEXT_PRIMARY)
        self.txt_rules.SetFont(ui_font(9, mono=True))
        enable_dark_scrollbars(self.txt_rules)
        sts.Add(self.txt_rules, 1, wx.EXPAND | wx.ALL, 10)
        rrow = wx.BoxSizer(wx.HORIZONTAL)
        b_drc = PillButton(p_std, label="Run KiCad DRC", min_width=124, height=28)
        b_bench = PillButton(p_std, label="Benchmark GPU", min_width=124, height=28)
        b_drc.Bind(wx.EVT_BUTTON, self._on_run_drc)
        b_bench.Bind(wx.EVT_BUTTON, self._on_benchmark_gpu)
        rrow.Add(b_drc, 0, wx.RIGHT, 8)
        rrow.Add(b_bench, 0)
        sts.Add(rrow, 0, wx.LEFT | wx.BOTTOM, 10)
        p_std.SetSizer(sts)

        self._rep_subs = [p_jlc, p_si, p_std]
        self._active_rep_sub = SUB_JLC
        p_si.Hide()
        p_std.Hide()
        hs.Add(p_jlc, 1, wx.EXPAND)
        hs.Add(p_si, 1, wx.EXPAND)
        hs.Add(p_std, 1, wx.EXPAND)
        host.SetSizer(hs)
        s.Add(host, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        page.SetSizer(s)
        return page

    # ── Navigation helpers ─────────────────────────────────────────────
    def _select_page(self, idx: int) -> None:
        if not (0 <= idx < len(self._pages)):
            return
        self._active_page = idx
        self.main_tabs.SetSelection(idx)
        for i, p in enumerate(self._pages):
            p.Show(i == idx)
        self._page_host.Layout()
        if idx == PAGE_BOARD:
            self.canvas.zoom_fit()
        self._autosize_visible_grids()

    def _select_data_sub(self, idx: int) -> None:
        self._active_data_sub = idx
        self.data_tabs.SetSelection(idx)
        for i, p in enumerate(self._data_subs):
            p.Show(i == idx)
        self._pages[PAGE_DATA].Layout()
        self._autosize_visible_grids()

    def _select_report_sub(self, idx: int) -> None:
        self._active_rep_sub = idx
        self.rep_tabs.SetSelection(idx)
        for i, p in enumerate(self._rep_subs):
            p.Show(i == idx)
        self._pages[PAGE_REPORTS].Layout()
        self._autosize_visible_grids()

    # ── Grid helpers ───────────────────────────────────────────────────
    def _style_grid(self, grid: wx.grid.Grid, cols: List[str]) -> None:
        grid.CreateGrid(0, len(cols))
        for i, c in enumerate(cols):
            grid.SetColLabelValue(i, c)
        grid.SetRowLabelSize(0)
        grid.SetColLabelSize(26)
        grid.SetDefaultRowSize(24)
        grid.EnableEditing(False)
        grid.EnableDragRowSize(False)
        grid.SetSelectionBackground(wx.Colour(52, 42, 34))
        grid.SetSelectionForeground(TEXT_PRIMARY)
        grid.SetDefaultCellBackgroundColour(BG_CANVAS)
        grid.SetDefaultCellTextColour(TEXT_PRIMARY)
        grid.SetLabelBackgroundColour(BG_ELEVATED)
        grid.SetLabelTextColour(TEXT_SECONDARY)
        grid.SetGridLineColour(BORDER_SOFT)
        grid.SetDefaultCellFont(ui_font(8))
        grid.SetLabelFont(ui_font(7, bold=True))
        enable_dark_scrollbars(grid)

    def _stretch_grid_last_col(self, grid: wx.grid.Grid) -> None:
        ncols = grid.GetNumberCols()
        if ncols <= 0:
            return
        grid.AutoSizeColumns()
        avail = grid.GetClientSize().width - 20
        used = sum(grid.GetColSize(c) for c in range(ncols - 1))
        cur_last = grid.GetColSize(ncols - 1)
        if avail > used + cur_last:
            grid.SetColSize(ncols - 1, avail - used)

    def _autosize_visible_grids(self) -> None:
        if self._active_page == PAGE_DATA:
            g = self.net_grid if self._active_data_sub == SUB_NETS else self.place_grid
            self._stretch_grid_last_col(g)
        elif self._active_page == PAGE_REPORTS and self._active_rep_sub == SUB_JLC:
            self._stretch_grid_last_col(self.jlc_grid)

    def _apply_zebra(self, grid: wx.grid.Grid, row: int) -> None:
        bg = BG_PANEL if (row % 2 == 1) else BG_CANVAS
        for c in range(grid.GetNumberCols()):
            grid.SetCellBackgroundColour(row, c, bg)

    def _set_styled_report(self, ctrl: wx.TextCtrl, text: str) -> None:
        """Render monospaced SI / DRC reports with crisp Cream base and semantic accents."""
        ctrl.Freeze()
        ctrl.Clear()
        f_norm = ui_font(9, mono=True)
        f_bold = ui_font(9, bold=True, mono=True)
        a_body = wx.TextAttr(TEXT_PRIMARY, BG_CANVAS, f_norm)
        a_head = wx.TextAttr(ACCENT_COPPER, BG_CANVAS, f_bold)
        a_rule = wx.TextAttr(TEXT_MUTED, BG_CANVAS, f_norm)
        a_col = wx.TextAttr(TEXT_SECONDARY, BG_CANVAS, f_bold)
        a_pass = wx.TextAttr(ACCENT_PRIMARY, BG_CANVAS, f_bold)
        a_warn = wx.TextAttr(ACCENT_AMBER, BG_CANVAS, f_bold)
        a_fail = wx.TextAttr(ACCENT_ROSE, BG_CANVAS, f_bold)
        a_hint = wx.TextAttr(TEXT_SECONDARY, BG_CANVAS, f_norm)

        lines = text.splitlines()
        for idx, line in enumerate(lines):
            s = line.strip()
            if s and (set(s) <= {"=", "-"}):
                ctrl.SetDefaultStyle(a_rule)
            elif (
                line.startswith((
                    "BOARD PROFILE", "STANDARDS & DRC", "SIGNAL INTEGRITY",
                    "ISSUES & NOTES", "RECOMMENDED ACTIONS", "GPU BENCHMARK", "KICAD 10 DRC",
                ))
            ):
                ctrl.SetDefaultStyle(a_head)
            elif s.startswith(("STATUS", "NET ")) and ("SCORE" in line or "WIDTH" in line):
                ctrl.SetDefaultStyle(a_col)
            elif s.startswith("[PASS]"):
                ctrl.SetDefaultStyle(a_pass)
                ctrl.AppendText(line[: line.index("[PASS]") + 6])
                ctrl.SetDefaultStyle(a_body)
                ctrl.AppendText(line[line.index("[PASS]") + 6 :] + ("\n" if idx < len(lines) - 1 else ""))
                continue
            elif s.startswith("[WARN]"):
                ctrl.SetDefaultStyle(a_warn)
                ctrl.AppendText(line[: line.index("[WARN]") + 6])
                ctrl.SetDefaultStyle(a_body)
                ctrl.AppendText(line[line.index("[WARN]") + 6 :] + ("\n" if idx < len(lines) - 1 else ""))
                continue
            elif s.startswith(("[FAIL]", "[ERR ]")):
                tag = "[FAIL]" if "[FAIL]" in line else "[ERR ]"
                ctrl.SetDefaultStyle(a_fail)
                ctrl.AppendText(line[: line.index(tag) + 6])
                ctrl.SetDefaultStyle(a_body)
                ctrl.AppendText(line[line.index(tag) + 6 :] + ("\n" if idx < len(lines) - 1 else ""))
                continue
            elif s.startswith("→"):
                ctrl.SetDefaultStyle(a_hint)
            else:
                ctrl.SetDefaultStyle(a_body)
            ctrl.AppendText(line + ("\n" if idx < len(lines) - 1 else ""))
        ctrl.SetInsertionPoint(0)
        ctrl.Thaw()

    def _on_hover(self, msg: str) -> None:
        self.lbl_hover.SetLabel(msg)

    def _on_net_filter(self, evt) -> None:
        self._net_filter_text = self.txt_net_filter.GetValue().strip().lower()
        self._populate_nets_table()

    # ── Populate tables ────────────────────────────────────────────────
    def _populate_place_table(self) -> None:
        if self.place_grid.GetNumberRows() > 0:
            self.place_grid.DeleteRows(0, self.place_grid.GetNumberRows())
        fps = sorted(self.board.footprints, key=lambda f: f.ref)
        self.place_grid.AppendRows(len(fps))
        for r, fp in enumerate(fps):
            self._apply_zebra(self.place_grid, r)
            if fp.role == "mounting_hole":
                edge_str, edge_col = "FIXED", TEXT_MUTED
            else:
                bx0, by0, bx1, by1 = fp.world_bbox()
                ok = self.board.is_bbox_inside_outline(bx0, by0, bx1, by1, margin_mm=0.30)
                edge_str, edge_col = ("OK", ACCENT_PRIMARY) if ok else ("OUTSIDE", ACCENT_ROSE)
            vals = [fp.ref, fp.value, fp.role, edge_str, f"{fp.x_mm:.2f}", f"{fp.y_mm:.2f}", f"{fp.angle_deg:.0f}", fp.placement_reason]
            for c, v in enumerate(vals):
                self.place_grid.SetCellValue(r, c, v)
                if c == 3:
                    self.place_grid.SetCellTextColour(r, c, edge_col)
        self._stretch_grid_last_col(self.place_grid)

    def _populate_jlc_table(self, jlc: JLCPCBAuditReport) -> None:
        if self.jlc_grid.GetNumberRows() > 0:
            self.jlc_grid.DeleteRows(0, self.jlc_grid.GetNumberRows())
        self.jlc_grid.AppendRows(len(jlc.checks))
        for r, chk in enumerate(jlc.checks):
            self._apply_zebra(self.jlc_grid, r)
            col = ACCENT_PRIMARY if chk.status == "PASS" else (ACCENT_AMBER if chk.status == "FEE" else ACCENT_ROSE)
            vals = [chk.metric, chk.status, chk.current, chk.jlc_std, chk.jlc_abs, chk.note]
            for c, v in enumerate(vals):
                self.jlc_grid.SetCellValue(r, c, v)
                if c == 1:
                    self.jlc_grid.SetCellTextColour(r, c, col)
        self._stretch_grid_last_col(self.jlc_grid)

    def _populate_nets_table(self) -> None:
        if self.net_grid.GetNumberRows() > 0:
            self.net_grid.DeleteRows(0, self.net_grid.GetNumberRows())
        rules_sorted = sorted(self.board.net_rules.values(), key=lambda r: (r.priority, r.net_name))
        if self._net_filter_text:
            ft = self._net_filter_text
            rules_sorted = [
                r for r in rules_sorted
                if ft in r.net_name.lower() or ft in r.wire_label.lower() or ft in r.guideline_ref.lower()
            ]
        self.net_grid.AppendRows(len(rules_sorted))
        for row, rule in enumerate(rules_sorted):
            self._apply_zebra(self.net_grid, row)
            prof = get_wire_profile(rule.wire_profile)
            cr, cg, cb = prof.color_rgb
            z_str = f"{rule.target_zdiff_ohm:.0f}Ω diff" if rule.target_zdiff_ohm else (
                f"{rule.target_z0_ohm:.0f}Ω SE" if rule.target_z0_ohm else "—"
            )
            vals = [
                rule.net_name, rule.wire_label, f"{rule.trace_width_mm:.2f} mm",
                f"{rule.clearance_mm:.2f} mm", f"{rule.isolation_mult_w:.1f}W", z_str,
                str(rule.max_vias if rule.max_vias is not None else "—"),
                rule.guideline_ref, rule.decision_rationale,
            ]
            for c, v in enumerate(vals):
                self.net_grid.SetCellValue(row, c, v)
                if c == 1:
                    self.net_grid.SetCellTextColour(row, c, wx.Colour(cr, cg, cb))
        self._stretch_grid_last_col(self.net_grid)

    def _update_auto_summary(self) -> None:
        counts = Counter(r.wire_label for r in self.board.net_rules.values())
        if not counts:
            self.lbl_auto_summary.SetLabel("No multi-pad nets detected.")
            return
        lines = [f"{cnt}× {label}" for label, cnt in counts.most_common(6)]
        self.lbl_auto_summary.SetLabel("  ·  ".join(lines))

    # ── Actions ────────────────────────────────────────────────────────
    def _refresh_jlc_audit(self, switch_page: bool = True) -> None:
        jlc = audit_jlcpcb(self.board, self.stackup, self.rules, self.jlc_profile, self._silk_placements)
        self.last_jlc = jlc
        self._update_jlc_badge(jlc)
        self._populate_jlc_table(jlc)
        if switch_page:
            self._select_page(PAGE_REPORTS)
            self._select_report_sub(SUB_JLC)
        self.lbl_status.SetLabel(f"JLCPCB Audit: {jlc.score}/100 ({jlc.cost_tier})")

    def _on_jlc_optimize(self, evt) -> None:
        apply_jlcpcb_rules(self.rules, self.stackup, self.jlc_profile)
        self.spin_clr.SetValue(self.rules.default_clearance_mm)
        self.spin_edge.SetValue(max(self.spin_edge.GetValue(), self.jlc_profile.std_min_edge_mm))
        classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
        self._populate_nets_table()
        self._refresh_jlc_audit(switch_page=False)
        self.canvas.jlc_edge_mm = max(self.jlc_profile.std_min_edge_mm, self.spin_edge.GetValue())
        self.canvas.Refresh(False)
        if self._duplicate_refs:
            prev = ", ".join(self._duplicate_refs[:8]) + ("…" if len(self._duplicate_refs) > 8 else "")
            self.lbl_status.SetLabel(
                f"Warning: {len(self._duplicate_refs)} duplicate footprint ref(s) ({prev}) — clean duplicates before placing/applying."
            )
        self.lbl_status.SetLabel(f"Applied zero-fee {self.jlc_profile.label} rules.")

    def _apply_mode_preset(self) -> None:
        key = self._mode_keys[self.choice_mode.GetSelection()]
        cfg = DESIGN_GUIDELINES["modes"][key]
        self.rules.via_cost = float(cfg["via_cost"])
        self.rules.bend_cost = float(cfg["bend_cost"])
        self.rules.max_ripup_iterations = max(14, int(cfg["max_ripup"]))
        self.rules.grid_step_mm = min(float(cfg["grid_step"]), 0.125)
        self.rules.default_clearance_mm = max(0.10, self.spin_clr.GetValue())
        self.rules.default_power_width_mm = max(0.30, self.spin_pwr.GetValue())
        self.rules.default_signal_width_mm = max(0.10, self.spin_sig.GetValue())
        self.rules.edge_clearance_mm = max(0.50, self.spin_edge.GetValue())
        self.canvas.jlc_edge_mm = self.rules.edge_clearance_mm
        self.rules.allow_vias = self.chip_vias.GetValue() and (self.stackup.layer_count > 1)
        if key == "jlcpcb" and self.config_set.family == "JLCPCB":
            apply_jlcpcb_rules(self.rules, self.stackup, self.jlc_profile)

    def _on_edge_margin_changed(self, val: float) -> None:
        em = max(0.50, val)
        self.rules.edge_clearance_mm = em
        self.canvas.jlc_edge_mm = em
        self.canvas.Refresh(False)

    def _on_save_custom(self, evt) -> None:
        save_custom_values(
            signal_width_mm=self.spin_sig.GetValue(),
            power_width_mm=self.spin_pwr.GetValue(),
            clearance_mm=self.spin_clr.GetValue(),
            edge_clearance_mm=self.spin_edge.GetValue(),
            via_drill_mm=self.rules.via_drill_mm,
            via_diameter_mm=self.rules.via_diameter_mm,
        )
        self._config_sets = build_design_config_sets()
        self.config_set = self._config_sets["CUSTOM_03_05"]
        self.choice_jlc._items = [self._config_sets[k].label for k in self._config_keys]
        self.choice_jlc.SetSelection(self._config_keys.index("CUSTOM_03_05"), notify=False)
        self.lbl_status.SetLabel(
            f"Saved Custom preset: {self.spin_sig.GetValue():.2f}mm sig · "
            f"{self.spin_pwr.GetValue():.2f}mm pwr · {self.spin_clr.GetValue():.2f}mm clr · "
            f"{self.spin_edge.GetValue():.2f}mm edge"
        )

    def _on_config_set_changed(self) -> None:
        key = self._config_keys[self.choice_jlc.GetSelection()]
        self.config_set = self._config_sets[key]
        self.stackup = stackup_for_config_set(self.config_set, len(self.board.copper_layers))
        can_via = self.stackup.layer_count > 1
        self.chip_vias.Enable(can_via)
        self.chip_vias.SetValue(can_via)
        self.rules.allow_vias = can_via
        self.jlc_profile = apply_config_set_rules(
            self.config_set, self.rules, self.stackup, preserve_user_widths=False
        )
        self.spin_clr.SetValue(self.rules.default_clearance_mm)
        self.spin_pwr.SetValue(self.rules.default_power_width_mm)
        self.spin_sig.SetValue(self.rules.default_signal_width_mm)
        self.spin_edge.SetValue(self.rules.edge_clearance_mm)
        classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
        self._populate_nets_table()
        self._update_auto_summary()
        self.canvas.jlc_edge_mm = self.rules.edge_clearance_mm
        for lname, chip in self.layer_chips.items():
            chip.SetLabel(friendly_layer_name(lname, self.stackup, include_role=True))
            chip.SetValue(lname in self.stackup.copper_layer_names)
            self.canvas.set_layer_visible(lname, lname in self.stackup.copper_layer_names)
        self._refresh_jlc_audit(switch_page=False)
        self.lbl_status.SetLabel(
            f"Config set: {self.config_set.label}  ({self.rules.default_signal_width_mm:.2f}mm sig · "
            f"{self.rules.default_power_width_mm:.2f}mm pwr · {self.rules.default_clearance_mm:.2f}mm clr)"
        )

    def _on_reclassify(self, evt) -> None:
        classify_nets(self.board, self.stackup, self.rules, preserve_existing=False)
        self._populate_nets_table()
        self._update_auto_summary()
        self.canvas.Refresh(False)
        self._select_page(PAGE_DATA)
        self._select_data_sub(SUB_NETS)
        self.lbl_status.SetLabel(f"Re-detected wire types for {len(self.board.net_rules)} nets.")

    def _snapshot_board_state(self) -> dict:
        return {
            "footprints": copy.deepcopy(self.board.footprints),
            "pads": copy.deepcopy(self.board.pads),
            "keepouts": copy.deepcopy(self.board.keepouts),
            "tracks": copy.deepcopy(self.board.tracks),
            "vias": copy.deepcopy(self.board.vias),
            "copper_pours": copy.deepcopy(self.board.copper_pours),
            "silk": copy.deepcopy(self._silk_placements),
        }

    def _restore_board_state(self, snap: dict) -> None:
        self.board.footprints = snap["footprints"]
        self.board.pads = snap["pads"]
        self.board.keepouts = snap["keepouts"]
        self.board.tracks = snap["tracks"]
        self.board.vias = snap["vias"]
        self.board.copper_pours = snap["copper_pours"]
        self._silk_placements = snap["silk"]

    def _on_auto_place(self, evt) -> None:
        self.flow_panel.set_active_step(0)
        self.flow_panel.set_step_enabled(0, False)
        self.lbl_status.SetLabel("Placing footprints strictly inside Edge.Cuts…")
        edge_m = max(0.50, self.spin_edge.GetValue())
        snap = 0.25 if self.chip_snap.GetValue() else 0.0
        backup = self._snapshot_board_state()

        def worker():
            try:
                pstats = auto_place_board(self.board, edge_margin_mm=edge_m, snap_grid_mm=snap)
                # Moving footprints invalidates previously routed copper
                had_copper = bool(self.board.tracks or self.board.vias)
                self.board.tracks = []
                self.board.vias = []
                prof = apply_adaptive_profile(self.board, self.stackup, self.rules, preserve_explicit=True)
                audit = audit_board_standards(self.board, self.stackup, self.rules)
                jlc = audit_jlcpcb(self.board, self.stackup, self.rules, self.jlc_profile, self._silk_placements)
                wx.CallAfter(self._on_place_done, pstats, prof, audit, jlc, had_copper)
            except Exception as exc:
                self._restore_board_state(backup)
                wx.CallAfter(self._on_route_error, f"Auto-place failed (board restored): {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_place_done(self, pstats, prof, audit, jlc: JLCPCBAuditReport, had_copper: bool = False) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.flow_panel.set_step_enabled(0, True)
        self.flow_panel.mark_step_done(0, True)
        self._did_auto_place = True
        self._dirty_place = True
        if had_copper:
            self._dirty_routes = True
        self.board_profile = prof
        self.last_jlc = jlc
        self._update_jlc_badge(jlc)
        self._populate_place_table()
        self._populate_jlc_table(jlc)
        self.canvas.set_board(self.board)
        self._set_styled_report(
            self.txt_rules,
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit),
        )
        out_txt = f"{pstats.outside_edge_remaining} outside" if pstats.outside_edge_remaining else "all inside Edge.Cuts"
        ov_txt = f"{pstats.overlaps_remaining} ov, {pstats.drill_conflicts_remaining} drill" if (
            pstats.overlaps_remaining or pstats.drill_conflicts_remaining
        ) else "0 overlaps · 0 drill conflicts"
        blk_txt = f" · {pstats.blocked_connectors} blocked port(s): {', '.join(pstats.blocked_connector_refs)}" if pstats.blocked_connectors else ""
        self.lbl_status.SetLabel(
            f"Placed {pstats.components_placed} parts ({out_txt} · {ov_txt}{blk_txt}) · "
            f"HPWL {pstats.hpwl_before_mm:.1f} → {pstats.hpwl_after_mm:.1f} mm ({pstats.improvement_pct:+.1f}%)"
        )

    def _on_benchmark_gpu(self, evt) -> None:
        self.btn_bench.Enable(False)
        self.lbl_status.SetLabel("Benchmarking GPU…")

        def worker():
            self._gpu_ready.wait(timeout=15.0)
            backend = self.backend or ComputeBackend(prefer_gpu=True)
            res = backend.benchmark(256, 256, min(4, max(1, self.stackup.layer_count)))
            wx.CallAfter(self._on_bench_done, res)

        threading.Thread(target=worker, daemon=True).start()

    def _on_bench_done(self, res: dict) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_bench.Enable(True)
        extra = (
            f"\n\nGPU BENCHMARK ({res['device']} — {res['backend']})\n"
            + "=" * 94 + "\n"
            f"  Grid: {res['grid']}  ·  Sweeps: {res['sweeps']}  ·  Elapsed: {res['elapsed_ms']:.2f} ms  ·  "
            f"Throughput: {res['cells_per_ms']:.0f} cells/ms  ·  Buffer reuses: {res['buffer_reuses']}"
        )
        self._set_styled_report(self.txt_rules, self.txt_rules.GetValue() + extra)
        self._select_page(PAGE_REPORTS)
        self._select_report_sub(SUB_STD)
        self.lbl_status.SetLabel(f"GPU benchmark: {res['elapsed_ms']:.2f} ms ({res['cells_per_ms']:.0f} cells/ms).")

    def _on_route(self, evt) -> None:
        if self._routing_busy:
            self._cancel_event.set()
            self.lbl_status.SetLabel("Stopping…")
            return
        if not self.board.routable_nets():
            wx.MessageBox("No routable multi-pad nets found on this board.", "Ohmies", wx.OK | wx.ICON_INFORMATION)
            return
        self._apply_mode_preset()
        self._cancel_event.clear()
        self._routing_busy = True
        self.flow_panel.set_running(True, 1)
        self.gauge.SetValue(5)

        def worker():
            try:
                self._gpu_ready.wait(timeout=15.0)
                backend = self.backend or ComputeBackend(prefer_gpu=True)
                self.backend = backend
                if not self.board.net_rules:
                    classify_nets(self.board, self.stackup, self.rules)
                prof = apply_adaptive_profile(self.board, self.stackup, self.rules, preserve_explicit=True)
                router = OhmiesRouter(
                    board=self.board, stackup=self.stackup, rules=self.rules,
                    backend=backend,
                    progress_callback=lambda msg, f: wx.CallAfter(self._on_progress, msg, f),
                    cancel_event=self._cancel_event,
                )
                tracks, vias, stats = router.route()
                report = analyze_signal_integrity(self.board, self.stackup, self.rules)
                audit = audit_board_standards(self.board, self.stackup, self.rules)
                jlc = audit_jlcpcb(self.board, self.stackup, self.rules, self.jlc_profile, self._silk_placements)
                wx.CallAfter(self._on_route_complete, tracks, vias, stats, report, prof, audit, jlc)
            except Exception as exc:
                wx.CallAfter(self._on_route_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_progress(self, msg: str, frac: float) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.lbl_status.SetLabel(msg)
        self.gauge.SetValue(int(frac * 100))

    def _on_route_complete(self, tracks, vias, stats, report, prof, audit, jlc: JLCPCBAuditReport) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._routing_busy = False
        self.flow_panel.set_running(False)
        self.flow_panel.mark_step_done(1, stats.completion_pct >= 99.9)
        self._dirty_routes = True
        self.gauge.SetValue(100)
        self.last_stats = stats
        self.last_report = report
        self.last_jlc = jlc
        self.board_profile = prof

        self.kpi_comp.set_value(f"{stats.completion_pct:.0f}%", ACCENT_PRIMARY if stats.completion_pct >= 99.9 else ACCENT_AMBER)
        self.kpi_len.set_value(f"{stats.total_length_mm:.1f} mm")
        self.kpi_vias.set_value(str(stats.total_vias), ACCENT_CYAN)
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self.kpi_time.set_value(f"{stats.runtime_ms:.0f} ms")
        self._update_jlc_badge(jlc)
        self._populate_jlc_table(jlc)
        self.canvas.set_board(self.board)
        self._set_styled_report(self.txt_si, format_si_report_text(report))
        self._set_styled_report(
            self.txt_rules,
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit),
        )
        self.lbl_status.SetLabel(
            f"Routed {stats.routed_connections}/{stats.total_connections} · "
            f"{stats.total_length_mm:.1f} mm · {stats.total_vias} vias · "
            f"SI {report.score}/100 · JLC {jlc.score}/100 ({jlc.cost_tier})"
        )

    def _on_route_error(self, err: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._routing_busy = False
        self.flow_panel.set_running(False)
        for i in range(4):
            self.flow_panel.set_step_enabled(i, True)
        self.lbl_status.SetLabel(f"Error: {err}")
        wx.MessageBox(err, "Ohmies", wx.OK | wx.ICON_ERROR)

    def _on_analyze_si(self, evt) -> None:
        report = analyze_signal_integrity(self.board, self.stackup, self.rules)
        self.last_report = report
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self._set_styled_report(self.txt_si, format_si_report_text(report))
        self._select_page(PAGE_REPORTS)
        self._select_report_sub(SUB_SI)

    def _on_run_drc(self, evt) -> None:
        if not self.board.source_path:
            wx.MessageBox("Save the board to a .kicad_pcb file first to run KiCad DRC.", "Ohmies", wx.OK | wx.ICON_INFORMATION)
            return
        kicad_cli = shutil.which("kicad-cli") or r"D:\Programs\Kicad\bin\kicad-cli.exe"
        if not Path(kicad_cli).exists():
            wx.MessageBox("kicad-cli.exe not found.", "Ohmies", wx.OK | wx.ICON_WARNING)
            return
        self.btn_drc.Enable(False)
        self.lbl_status.SetLabel("Running KiCad 10 DRC…")

        def worker():
            tmp_pcb = Path(self.board.source_path).with_suffix(".ohmies_drc.kicad_pcb")
            tmp_json = Path(self.board.source_path).with_suffix(".ohmies_drc.json")
            if self._did_auto_place:
                save_placed_kicad_pcb(self.board.source_path, tmp_pcb, self.board.footprints)
                save_routed_kicad_pcb(tmp_pcb, tmp_pcb, self.board, self.board.tracks, self.board.vias)
            else:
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
        if not self or self.IsBeingDeleted():
            return
        self.btn_drc.Enable(True)
        tag = "[PASS]" if (n_viols == 0 and n_unconn == 0) else "[FAIL]"
        extra = (
            "\n\nKICAD 10 DRC\n"
            + "=" * 94 + "\n"
            f"  {tag}  {n_viols} copper/clearance violation(s)  ·  {n_unconn} unconnected item(s)"
        )
        self._set_styled_report(self.txt_rules, self.txt_rules.GetValue() + extra)
        self._select_page(PAGE_REPORTS)
        self._select_report_sub(SUB_STD)
        self.lbl_status.SetLabel(f"KiCad DRC: {n_viols} violation(s), {n_unconn} unconnected.")

    def _on_open_label_guide(self, evt) -> None:
        guide = Path(__file__).resolve().parent.parent.parent / "net-labels.html"
        if not guide.exists():
            from ..generate_label_guide import generate_html
            generate_html(out_path=guide)
        webbrowser.open(guide.as_uri())

    def _on_copper_pour(self, evt) -> None:
        self.flow_panel.set_active_step(2)
        edge_m = max(self.jlc_profile.std_min_edge_mm, self.spin_edge.GetValue())
        cpstats = generate_copper_pours(
            self.board, self.stackup,
            edge_inset_mm=edge_m,
            clearance_mm=self.jlc_profile.min_pour_clearance_mm,
            min_thickness_mm=self.jlc_profile.min_pour_thickness_mm,
        )
        self.canvas.Refresh(False)
        self._refresh_jlc_audit(switch_page=False)
        if cpstats.zones_created:
            self._dirty_pours = True
            self.flow_panel.mark_step_done(2, True)
            pretty_layers = ", ".join(friendly_layer_name(l, self.stackup, include_role=True) for l in cpstats.layers_poured)
            self.lbl_status.SetLabel(f"Copper pour: {cpstats.zones_created} zone(s) on {pretty_layers} ({edge_m:.2f} mm edge margin)")
        else:
            self.lbl_status.SetLabel("No GND net found for copper pour.")

    def _on_place_silk(self, evt) -> None:
        self.flow_panel.set_active_step(3)
        self.flow_panel.set_step_enabled(3, False)
        edge_m = max(self.jlc_profile.std_min_edge_mm, self.spin_edge.GetValue())
        self.lbl_status.SetLabel("Placing JLCPCB-safe silkscreen…")

        def worker():
            sstats = place_silkscreen(
                self.board,
                edge_margin_mm=edge_m,
                font_size_mm=self.jlc_profile.rec_silk_height_mm,
                thickness_mm=self.jlc_profile.min_silk_width_mm,
            )
            wx.CallAfter(self._on_silk_done, sstats)

        threading.Thread(target=worker, daemon=True).start()

    def _on_silk_done(self, sstats) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.flow_panel.set_step_enabled(3, True)
        self.flow_panel.mark_step_done(3, sstats.collisions_remaining == 0)
        self._silk_placements = sstats.placements
        self._dirty_silk = bool(sstats.placements)
        self.canvas.set_silkscreen_placements(sstats.placements)
        self._refresh_jlc_audit(switch_page=False)
        ub = f" · {sstats.under_body_remaining} under body" if sstats.under_body_remaining else " · 0 under body"
        self.lbl_status.SetLabel(
            f"Silkscreen: {sstats.clean_labels}/{sstats.labels_placed} clean{ub} · "
            f"{sstats.collisions_remaining} conflicts · {sstats.runtime_ms:.1f} ms"
        )

    def _on_full_flow(self, evt) -> None:
        if self._routing_busy:
            self._cancel_event.set()
            return
        if not self.board.routable_nets() and not self.board.footprints:
            wx.MessageBox("Open a board with footprints and nets first.", "Ohmies", wx.OK | wx.ICON_INFORMATION)
            return
        self._select_page(PAGE_BOARD)
        self._apply_mode_preset()
        want_pour = self.chip_pour.GetValue()
        want_silk = self.chip_silk.GetValue()
        edge_m = max(0.50, self.spin_edge.GetValue())
        snap = 0.25 if self.chip_snap.GetValue() else 0.0
        self._cancel_event.clear()
        self._routing_busy = True
        self.flow_panel.reset_done()
        self.flow_panel.set_running(True, 0)
        self.gauge.SetValue(5)

        backup = self._snapshot_board_state()

        def worker():
            try:
                self._gpu_ready.wait(timeout=15.0)
                backend = self.backend or ComputeBackend(prefer_gpu=True)
                self.backend = backend

                wx.CallAfter(self.flow_panel.set_active_step, 0)
                wx.CallAfter(self._on_progress, "1/4 Placing footprints inside Edge.Cuts…", 0.12)
                self.board.tracks = []
                self.board.vias = []
                pstats = auto_place_board(self.board, edge_margin_mm=edge_m, snap_grid_mm=snap)
                if self._cancel_event.is_set():
                    self._restore_board_state(backup)
                    wx.CallAfter(self._on_route_error, "Cancelled — previous board state restored.")
                    return
                wx.CallAfter(self.flow_panel.mark_step_done, 0, True)

                wx.CallAfter(self.flow_panel.set_active_step, 1)
                wx.CallAfter(self._on_progress, "2/4 Applying JLCPCB & IPC rules…", 0.24)
                classify_nets(self.board, self.stackup, self.rules)
                prof = apply_adaptive_profile(self.board, self.stackup, self.rules, preserve_explicit=True)

                router = OhmiesRouter(
                    board=self.board, stackup=self.stackup, rules=self.rules,
                    backend=backend,
                    progress_callback=lambda msg, f: wx.CallAfter(self._on_progress, f"2/4 {msg}", 0.26 + 0.56 * f),
                    cancel_event=self._cancel_event,
                )
                tracks, vias, stats = router.route()
                if self._cancel_event.is_set():
                    self._restore_board_state(backup)
                    wx.CallAfter(self._on_route_error, "Cancelled — previous board state restored.")
                    return
                wx.CallAfter(self.flow_panel.mark_step_done, 1, stats.completion_pct >= 99.9)

                wx.CallAfter(self.flow_panel.set_active_step, 2)
                wx.CallAfter(self._on_progress, "3/4 Generating JLCPCB copper pours…", 0.85)
                if want_pour:
                    cpstats = generate_copper_pours(
                        self.board, self.stackup,
                        edge_inset_mm=max(self.jlc_profile.std_min_edge_mm, edge_m),
                        clearance_mm=self.jlc_profile.min_pour_clearance_mm,
                        min_thickness_mm=self.jlc_profile.min_pour_thickness_mm,
                    )
                else:
                    from ..copper_pour import CopperPourStats
                    self.board.copper_pours = []
                    cpstats = CopperPourStats()
                wx.CallAfter(self.flow_panel.mark_step_done, 2, True)

                wx.CallAfter(self.flow_panel.set_active_step, 3)
                wx.CallAfter(self._on_progress, "4/4 Placing silkscreen & auditing…", 0.92)
                if want_silk:
                    sstats = place_silkscreen(
                        self.board,
                        edge_margin_mm=max(self.jlc_profile.std_min_edge_mm, edge_m),
                        font_size_mm=self.jlc_profile.rec_silk_height_mm,
                        thickness_mm=self.jlc_profile.min_silk_width_mm,
                    )
                else:
                    from ..silkscreen import SilkscreenStats
                    sstats = SilkscreenStats()
                wx.CallAfter(self.flow_panel.mark_step_done, 3, True)
                report = analyze_signal_integrity(self.board, self.stackup, self.rules)
                audit = audit_board_standards(self.board, self.stackup, self.rules)
                jlc = audit_jlcpcb(self.board, self.stackup, self.rules, self.jlc_profile, sstats.placements)
                wx.CallAfter(self._on_full_flow_done, pstats, tracks, vias, stats, cpstats, sstats, report, prof, audit, jlc, want_pour, want_silk)
            except Exception as exc:
                self._restore_board_state(backup)
                wx.CallAfter(self._on_route_error, f"{exc} (board restored)")

        threading.Thread(target=worker, daemon=True).start()

    def _on_full_flow_done(
        self, pstats, tracks, vias, stats, cpstats, sstats, report, prof, audit, jlc: JLCPCBAuditReport,
        want_pour: bool = True, want_silk: bool = True,
    ) -> None:
        if not self or self.IsBeingDeleted():
            return
        self._routing_busy = False
        self.flow_panel.set_running(False)
        self.flow_panel.set_active_step(0)
        self.flow_panel.mark_step_done(0, True)
        self.flow_panel.mark_step_done(1, stats.completion_pct >= 99.9)
        self.flow_panel.mark_step_done(2, bool(want_pour and cpstats.zones_created > 0))
        self.flow_panel.mark_step_done(3, bool(want_silk and sstats.collisions_remaining == 0))
        self._did_auto_place = True
        self._dirty_place = True
        self._dirty_routes = True
        self._dirty_pours = bool(want_pour and cpstats.zones_created)
        self._dirty_silk = bool(want_silk and sstats.placements)
        self.gauge.SetValue(100)
        self.last_stats = stats
        self.last_report = report
        self.last_jlc = jlc
        self.board_profile = prof
        self._silk_placements = sstats.placements

        self._populate_nets_table()
        self._populate_place_table()
        self._populate_jlc_table(jlc)
        self._update_auto_summary()
        self._update_jlc_badge(jlc)
        self.kpi_comp.set_value(f"{stats.completion_pct:.0f}%", ACCENT_PRIMARY if stats.completion_pct >= 99.9 else ACCENT_AMBER)
        self.kpi_len.set_value(f"{stats.total_length_mm:.1f} mm")
        self.kpi_vias.set_value(str(stats.total_vias), ACCENT_CYAN)
        self.kpi_si.set_value(f"{report.score}/100", ACCENT_PRIMARY if report.score >= 85 else ACCENT_AMBER)
        self.kpi_time.set_value(f"{stats.runtime_ms:.0f} ms")

        self.canvas.set_board(self.board)
        self.canvas.set_silkscreen_placements(sstats.placements)
        self._set_styled_report(self.txt_si, format_si_report_text(report))
        self._set_styled_report(
            self.txt_rules,
            format_adaptive_profile_text(prof) + "\n\n" + format_standards_audit_text(audit),
        )
        self.lbl_status.SetLabel(
            f"Done — Placed {pstats.components_placed} ({pstats.outside_edge_remaining} out, {pstats.overlaps_remaining} ov) · "
            f"Routed {stats.routed_connections}/{stats.total_connections} ({stats.total_vias} vias) · "
            f"Pour {cpstats.zones_created} · Silk {sstats.clean_labels}/{sstats.labels_placed} · "
            f"SI {report.score} · JLC {jlc.score} ({jlc.cost_tier})"
        )

    def _prompt_apply_options(self) -> Optional[dict]:
        """Show Apply Options dialog letting the user pick stages and replace/merge mode."""
        avail_place = self._dirty_place
        avail_routes = self._dirty_routes or bool(self.board.tracks or self.board.vias)
        avail_pours = self._dirty_pours and bool(self.board.copper_pours)
        avail_silk = self._dirty_silk and bool(self._silk_placements)
        if not any((avail_place, avail_routes, avail_pours, avail_silk)):
            return None

        dlg = wx.Dialog(self, title="Apply to KiCad — Options", style=wx.DEFAULT_DIALOG_STYLE)
        dlg.SetBackgroundColour(BG_PANEL)
        root = wx.BoxSizer(wx.VERTICAL)

        hdr = wx.StaticText(dlg, label="Choose what to write and how to handle existing board copper:")
        hdr.SetForegroundColour(TEXT_PRIMARY)
        root.Add(hdr, 0, wx.ALL, 12)

        if self._duplicate_refs:
            prev = ", ".join(self._duplicate_refs[:6]) + ("…" if len(self._duplicate_refs) > 6 else "")
            warn = wx.StaticText(
                dlg,
                label=(
                    f"Warning: {len(self._duplicate_refs)} duplicate footprint ref(s) found ({prev}).\n"
                    "Applying Placement or Silkscreen may collapse duplicate copies onto one spot."
                ),
            )
            warn.SetForegroundColour(ACCENT_AMBER)
            root.Add(warn, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        stage_box = wx.StaticBox(dlg, label="Stages to Apply")
        stage_box.SetForegroundColour(TEXT_PRIMARY)
        st_sz = wx.StaticBoxSizer(stage_box, wx.VERTICAL)
        cb_place = wx.CheckBox(dlg, label="Placement (unlocked footprints)")
        cb_routes = wx.CheckBox(dlg, label=f"Routes & vias ({len(self.board.tracks)} seg, {len(self.board.vias)} via)")
        cb_pours = wx.CheckBox(dlg, label=f"Copper pours ({len(self.board.copper_pours)} zone)")
        cb_silk = wx.CheckBox(dlg, label=f"Silkscreen labels ({len(self._silk_placements)} label)")
        for cb, flag, has_it in (
            (cb_place, self._dirty_place, avail_place),
            (cb_routes, self._dirty_routes, avail_routes),
            (cb_pours, self._dirty_pours and bool(self.board.copper_pours), avail_pours),
            (cb_silk, self._dirty_silk and bool(self._silk_placements), avail_silk),
        ):
            cb.SetForegroundColour(TEXT_PRIMARY)
            cb.SetValue(bool(flag))
            cb.Enable(bool(has_it))
            st_sz.Add(cb, 0, wx.ALL, 4)
        root.Add(st_sz, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        route_choices = [
            "Replace unlocked tracks & vias (keep locked)",
            "Merge — keep existing copper & add new",
            "Replace fully — delete ALL tracks & vias (incl. locked)",
        ]
        rb_routes = wx.RadioBox(dlg, label="Existing Routes & Vias", choices=route_choices, majorDimension=1)
        rb_routes.SetForegroundColour(TEXT_PRIMARY)
        rb_routes.SetSelection(0)
        root.Add(rb_routes, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        pour_choices = [
            "Replace Ohmies pours (keep user zones)",
            "Merge — keep existing zones & add new",
            "Replace fully — delete ALL copper zones",
        ]
        rb_pours = wx.RadioBox(dlg, label="Existing Copper Pours", choices=pour_choices, majorDimension=1)
        rb_pours.SetForegroundColour(TEXT_PRIMARY)
        rb_pours.SetSelection(0)
        root.Add(rb_pours, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 12)

        btns = dlg.CreateButtonSizer(wx.OK | wx.CANCEL)
        if btns:
            root.Add(btns, 0, wx.EXPAND | wx.ALL, 12)
        dlg.SetSizerAndFit(root)

        try:
            if dlg.ShowModal() != wx.ID_OK:
                return {"cancelled": True}
            rmap = ("replace_unlocked", "merge", "replace_all")
            pmap = ("replace_ohmies", "merge", "replace_all")
            return {
                "cancelled": False,
                "do_place": cb_place.IsEnabled() and cb_place.GetValue(),
                "do_routes": cb_routes.IsEnabled() and cb_routes.GetValue(),
                "do_pours": cb_pours.IsEnabled() and cb_pours.GetValue(),
                "do_silk": cb_silk.IsEnabled() and cb_silk.GetValue(),
                "route_mode": rmap[rb_routes.GetSelection()],
                "pour_mode": pmap[rb_pours.GetSelection()],
            }
        finally:
            dlg.Destroy()

    def _run_apply_stages(self, opts: Optional[dict] = None) -> str:
        """Apply chosen stages using selected replace/merge mode; clear applied dirty flags."""
        msg_parts: List[str] = []
        if opts is None:
            do_place = self._dirty_place
            do_routes = self._dirty_routes
            do_pours = self._dirty_pours and bool(self.board.copper_pours)
            do_silk = self._dirty_silk and bool(self._silk_placements)
            route_mode = "replace_unlocked"
            pour_mode = "replace_ohmies"
        else:
            do_place = bool(opts.get("do_place"))
            do_routes = bool(opts.get("do_routes"))
            do_pours = bool(opts.get("do_pours")) and bool(self.board.copper_pours)
            do_silk = bool(opts.get("do_silk")) and bool(self._silk_placements)
            route_mode = str(opts.get("route_mode", "replace_unlocked"))
            pour_mode = str(opts.get("pour_mode", "replace_ohmies"))

        if not any((do_place, do_routes, do_pours, do_silk)):
            return "no pending stage changes to apply"

        if self.apply_all_callback is not None:
            res = self.apply_all_callback(
                footprints=self.board.footprints if do_place else None,
                tracks=self.board.tracks if do_routes else None,
                vias=self.board.vias if do_routes else None,
                pours=self.board.copper_pours if do_pours else None,
                silk_placements=self._silk_placements if do_silk else None,
                route_mode=route_mode,
                pour_mode=pour_mode,
            )
            if do_place:
                msg_parts.append(f"moved {res.get('footprints', 0)} footprints")
            if do_routes:
                msg_parts.append(f"committed {res.get('tracks', 0)} segments and {res.get('vias', 0)} vias ({route_mode})")
            if do_pours:
                msg_parts.append(f"poured {res.get('pours', 0)} copper zone(s) ({pour_mode})")
            if do_silk:
                msg_parts.append(f"placed {res.get('silk', 0)} silkscreen labels")
        elif self.apply_callback is not None:
            if do_place and self.place_callback is not None:
                np_cnt = self.place_callback(self.board.footprints)
                msg_parts.append(f"moved {np_cnt} footprints")
            if do_routes:
                try:
                    nt, nv = self.apply_callback(self.board.tracks, self.board.vias, route_mode=route_mode)
                except TypeError:
                    nt, nv = self.apply_callback(self.board.tracks, self.board.vias)
                msg_parts.append(f"committed {nt} segments and {nv} vias ({route_mode})")
            if do_pours and self.pour_callback is not None:
                try:
                    nz = self.pour_callback(self.board.copper_pours, pour_mode=pour_mode)
                except TypeError:
                    nz = self.pour_callback(self.board.copper_pours)
                msg_parts.append(f"poured {nz} copper zone(s) ({pour_mode})")
            if do_silk and self.silk_callback is not None:
                ns = self.silk_callback(self._silk_placements)
                msg_parts.append(f"placed {ns} silkscreen labels")
        elif self.board.source_path:
            if do_place:
                save_placed_kicad_pcb(self.board.source_path, self.board.source_path, self.board.footprints)
            if do_routes:
                save_routed_kicad_pcb(
                    self.board.source_path, self.board.source_path, self.board,
                    self.board.tracks, self.board.vias, route_mode=route_mode,
                )
            if do_pours:
                save_copper_pours_kicad_pcb(
                    self.board.source_path, self.board.source_path, self.board,
                    self.board.copper_pours, pour_mode=pour_mode,
                )
            if do_silk:
                save_silkscreen_kicad_pcb(self.board.source_path, self.board.source_path, self._silk_placements)
            msg_parts.append(f"saved {self.board.source_path} ({route_mode}, {pour_mode})")
        else:
            return "nothing to apply"

        if do_place:
            self._dirty_place = False
        if do_routes:
            self._dirty_routes = False
        if do_pours:
            self._dirty_pours = False
        if do_silk:
            self._dirty_silk = False
        return ", ".join(msg_parts)

    def _on_apply(self, evt) -> None:
        opts = self._prompt_apply_options()
        if opts is None:
            self.lbl_status.SetLabel("Nothing to apply — run a stage first.")
            return
        if opts.get("cancelled"):
            self.lbl_status.SetLabel("Apply cancelled.")
            return
        if not any((opts.get("do_place"), opts.get("do_routes"), opts.get("do_pours"), opts.get("do_silk"))):
            self.lbl_status.SetLabel("Apply cancelled — no stages selected.")
            return

        self.btn_apply.Enable(False)
        self.lbl_status.SetLabel("Applying to KiCad…")

        # SWIG (`pcbnew.Refresh()`) must execute on the main GUI thread!
        if self.mode_label == "SWIG":
            try:
                wx.BeginBusyCursor()
                summary = self._run_apply_stages(opts)
                self._on_apply_done(summary)
            except Exception as exc:
                self._on_apply_error(str(exc))
            finally:
                if wx.IsBusy():
                    wx.EndBusyCursor()
            return

        def worker():
            try:
                summary = self._run_apply_stages(opts)
                wx.CallAfter(self._on_apply_done, summary)
            except Exception as exc:
                wx.CallAfter(self._on_apply_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_apply_done(self, summary: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_apply.Enable(True)
        self.lbl_status.SetLabel(f"Applied: {summary}.")
        wx.MessageBox(f"Applied: {summary}.", "Ohmies", wx.OK | wx.ICON_INFORMATION)

    def _on_apply_error(self, err: str) -> None:
        if not self or self.IsBeingDeleted():
            return
        self.btn_apply.Enable(True)
        self.lbl_status.SetLabel(f"Apply error: {err}")
        wx.MessageBox(err, "Ohmies", wx.OK | wx.ICON_ERROR)

    def _on_export_md(self, evt) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save SI Report", wildcard="Markdown (*.md)|*.md", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(format_si_report_markdown(self.last_report), encoding="utf-8")

    def _on_export_json(self, evt) -> None:
        if self.last_report is None:
            return
        with wx.FileDialog(self, "Save SI Report", wildcard="JSON (*.json)|*.json", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                Path(dlg.GetPath()).write_text(si_report_to_json(self.last_report), encoding="utf-8")
