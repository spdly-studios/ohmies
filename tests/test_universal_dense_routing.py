# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Regression tests for universal dense-board routing, net classification,
adaptive advisor, via clearance mask, endpoint stubs, DRC-fix clearance floor,
and Apply Options modes.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ohmies.adaptive_advisor import apply_adaptive_profile, profile_board
from ohmies.connectivity import analyse_copper
from ohmies.drc_fix import check_board
from ohmies.fab_presets import apply_config_set_rules, build_design_config_sets, stackup_for_config_set
from ohmies.kicad_ipc import apply_all_via_ipc
from ohmies.models import BoardModel, CopperPourZone, DesignRules, Footprint, KeepoutZone, NetRule, Pad, Track, Via
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter
from ohmies.stackup import stackup_for_layers
from ohmies.standards_engine import _loop_inductances


def test_net_classifier_fixes_false_positives_and_honors_config_widths():
    """Eagle-style X2 USB connector must NOT force CLOCK, LED L3 must NOT force SWITCHING,
    /DTR with cap must NOT force PWR_LOGIC, 51-pad +5V must NOT blow up to 1.60 mm,
    and signals must honor default_signal_width_mm=0.15."""
    pads = [
        # X2 USB connector (Eagle-style X prefix, NOT a crystal!)
        Pad("X2", "1", "/USBVCC", 10.0, 10.0, 1.0, 1.0),
        Pad("U3", "31", "/USBVCC", 20.0, 10.0, 0.5, 0.5),
        Pad("X2", "2", "/UGND", 10.0, 12.0, 1.0, 1.0),
        Pad("U3", "28", "/UGND", 20.0, 12.0, 0.5, 0.5),
        Pad("X2", "5", "/USHIELD", 10.0, 14.0, 1.0, 1.0),
        Pad("Z2", "2", "/USHIELD", 20.0, 14.0, 0.5, 0.5),
        # L3 LED (NOT an inductor!)
        Pad("L3", "1", "Net-(L3-A)", 30.0, 10.0, 0.8, 0.8),
        Pad("RN2", "1", "Net-(L3-A)", 34.0, 10.0, 0.8, 0.8),
        # /DTR with 6 pads and a cap (NOT a power rail!)
        Pad("U3", "13", "/DTR", 10.0, 20.0, 0.5, 0.5),
        Pad("C5", "1", "/DTR", 14.0, 20.0, 0.8, 0.8),
        Pad("RN2", "5", "/DTR", 18.0, 20.0, 0.8, 0.8),
        Pad("J1", "1", "/DTR", 22.0, 20.0, 1.0, 1.0),
        Pad("J1", "2", "/DTR", 24.0, 20.0, 1.0, 1.0),
        Pad("R9", "1", "/DTR", 26.0, 20.0, 0.8, 0.8),
        # /AVCC touching real ferrite bead L2 (should be power, NOT switching!)
        Pad("L2", "1", "/AVCC", 10.0, 28.0, 1.0, 1.0),
        Pad("C10", "1", "/AVCC", 14.0, 28.0, 0.8, 0.8),
        Pad("U4", "20", "/AVCC", 18.0, 28.0, 1.0, 1.0),
        # SW_RESET button and BOOT0 pin must NOT be classified as SWITCHING SMPS nodes!
        Pad("SW1", "1", "SW_RESET", 30.0, 20.0, 1.0, 1.0),
        Pad("U4", "1", "SW_RESET", 36.0, 20.0, 1.0, 1.0),
        Pad("R8", "1", "BOOT0", 30.0, 24.0, 1.0, 1.0),
        Pad("U4", "44", "BOOT0", 36.0, 24.0, 1.0, 1.0),
        # Plain IO signal
        Pad("U4", "2", "IO_SIG", 40.0, 10.0, 1.0, 1.0),
        Pad("J2", "2", "IO_SIG", 46.0, 10.0, 1.0, 1.0),
    ]
    # 51-pad +5V net
    for i in range(51):
        pads.append(Pad(f"C{i+20}", "1", "+5V", 5.0 + (i % 10) * 3.0, 35.0 + (i // 10) * 3.0, 0.8, 0.8))

    fps = [
        Footprint("X2", "USB_B", 10.0, 12.0, lib_id="Connector_USB:USB_B", descr="USB B connector"),
        Footprint("L3", "YELLOW", 30.0, 10.0, lib_id="LED_SMD:LED_0805", descr="LED yellow"),
        Footprint("L2", "10uH", 10.0, 28.0, lib_id="Inductor_SMD:L_0805", descr="inductor"),
        Footprint("U3", "ATmega16U2", 20.0, 12.0, lib_id="Package_DFN_QFN:QFN-32"),
        Footprint("Y1", "16MHz", 50.0, 30.0, lib_id="Crystal:Crystal_HC49"),
    ]
    pads.extend([
        Pad("Y1", "1", "XTAL1", 50.0, 30.0, 1.0, 1.0),
        Pad("U4", "9", "XTAL1", 54.0, 30.0, 1.0, 1.0),
    ])
    board = BoardModel(
        name="ClassifyTest",
        width_mm=60.0,
        height_mm=55.0,
        outline_mm=[(0, 0), (60, 0), (60, 55), (0, 55)],
        copper_layers=["F.Cu", "B.Cu"],
        footprints=fps,
        pads=pads,
    )
    st = stackup_for_layers(2)
    rules = DesignRules(
        default_signal_width_mm=0.15,
        default_power_width_mm=0.50,
        default_clearance_mm=0.15,
        min_trace_width_mm=0.15,
    )
    classify_nets(board, st, rules)

    assert board.net_rules["/USBVCC"].wire_profile == "PWR_LOGIC"
    assert board.net_rules["/UGND"].wire_profile == "GND"
    assert board.net_rules["/USHIELD"].wire_profile == "GND"
    assert board.net_rules["/AVCC"].wire_profile == "PWR_LOGIC"
    assert board.net_rules["Net-(L3-A)"].wire_profile == "UART_IO"
    assert board.net_rules["/DTR"].wire_profile == "UART_IO"
    assert board.net_rules["SW_RESET"].wire_profile != "SWITCHING"
    assert board.net_rules["BOOT0"].wire_profile != "SWITCHING"
    assert board.net_rules["XTAL1"].wire_profile == "CLOCK"
    assert board.net_rules["+5V"].current_a <= 2.5
    assert board.net_rules["+5V"].trace_width_mm <= 0.70, f"+5V too wide: {board.net_rules['+5V'].trace_width_mm}"
    assert board.net_rules["IO_SIG"].trace_width_mm <= 0.16, f"Signal ignored 0.15 default: {board.net_rules['IO_SIG'].trace_width_mm}"

    # standards_engine must not treat X2 USB connector as a crystal loop
    _, max_xtal_nh, recs = _loop_inductances(board)
    assert not any("crystal X2" in r for r in recs), f"False crystal recommendation for X2: {recs}"


def test_adaptive_advisor_detects_fine_pitch_over_220_pads_and_preserves_explicit_rules():
    """Above 220 pads, adaptive_advisor must still measure true pitch (ignoring F.Paste non-copper
    pads), must allow 0.15 mm JLCPCB clearance, and must not overwrite PRIORITY=Fewest vias (48.0)."""
    pads = []
    # 240 roomy TH pads + 2 fine-pitch QFN pads (0.5 mm pitch) + 18 F.Paste non-copper pads
    for i in range(240):
        pads.append(Pad(f"J{i//10}", str(i % 10 + 1), f"N{i}", 4.0 + (i % 20) * 3.0, 4.0 + (i // 20) * 3.0, 1.0, 1.0))
    pads.append(Pad("U1", "1", "FA", 70.0, 10.0, 0.25, 0.6, "rect", "smd", 0.0, ["F.Cu"]))
    pads.append(Pad("U1", "2", "FB", 70.5, 10.0, 0.25, 0.6, "rect", "smd", 0.0, ["F.Cu"]))
    for i in range(18):
        pads.append(Pad("U1", "", "", 72.0, 10.0 + i * 0.05, 0.8, 0.8, "rect", "smd", 0.0, ["F.Paste"]))

    board = BoardModel(
        name="BigBoard",
        width_mm=80.0,
        height_mm=60.0,
        outline_mm=[(0, 0), (80, 0), (80, 60), (0, 60)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    st = stackup_for_layers(2)
    prof = profile_board(board, st)
    assert prof.pad_count == 242, f"Expected 242 copper pads (ignoring 18 F.Paste), got {prof.pad_count}"
    assert abs(prof.min_pad_pitch_mm - 0.50) < 0.05, f"Missed 0.50 mm pitch on >220-pad board: {prof.min_pad_pitch_mm}"
    assert prof.recommended_clearance_mm <= 0.15 + 1e-4

    # Explicit PRIORITY=Fewest vias (48.0) and JLC 0.15 clearance must survive apply_adaptive_profile
    rules = DesignRules(default_clearance_mm=0.15, via_cost=48.0, grid_step_mm=0.125)
    apply_adaptive_profile(board, st, rules, preserve_explicit=True)
    assert rules.via_cost == 48.0, f"via_cost was clobbered to {rules.via_cost}"
    assert abs(rules.default_clearance_mm - 0.15) < 1e-4, f"clearance was bumped to {rules.default_clearance_mm}"


def test_router_honors_015_clearance_and_hv_rule_on_tight_rescue():
    """drc_fix and router must allow 0.15 mm clearance when configured, while NEVER downgrading
    an HV net's 0.40 mm clearance down to 0.15 mm during tight=True rescue."""
    board = BoardModel(
        name="ClrHV",
        width_mm=30.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (30, 0), (30, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("U1", "1", "SIG", 5.0, 10.0, 0.5, 0.5),
            Pad("U2", "1", "SIG", 20.0, 10.0, 0.5, 0.5),
            Pad("U1", "2", "HV", 5.0, 14.0, 0.5, 0.5),
            Pad("U2", "2", "HV", 20.0, 14.0, 0.5, 0.5),
        ],
        tracks=[
            Track("SIG", "F.Cu", 5.0, 10.0, 20.0, 10.0, 0.15),
            Track("HV", "F.Cu", 5.0, 10.31, 20.0, 10.31, 0.15),  # edge gap = 0.16 mm >= 0.15 mm, < 0.40 mm!
        ],
        net_rules={
            "SIG": NetRule("SIG", trace_width_mm=0.15, clearance_mm=0.15),
            "HV": NetRule("HV", trace_width_mm=0.15, clearance_mm=0.40, voltage_v=150.0),
        },
    )
    rules = DesignRules(default_signal_width_mm=0.15, min_trace_width_mm=0.15, default_clearance_mm=0.15)
    router = OhmiesRouter(board, stackup_for_layers(2), rules)
    w_sig, c_sig = router._trace_width_and_clearance(board.net_rules["SIG"], tight=False)
    w_hv_t, c_hv_t = router._trace_width_and_clearance(board.net_rules["HV"], tight=True)
    assert abs(c_sig - 0.15) < 1e-4, f"SIG clearance forced above 0.15: {c_sig}"
    assert c_hv_t >= 0.40 - 1e-4, f"HV clearance downgraded on tight=True: {c_hv_t}"

    # Clean 0.15 mm board must report 0 clearance violations in drc_fix.check_board
    board.tracks = [
        Track("SIG", "F.Cu", 5.0, 10.0, 20.0, 10.0, 0.15),
        Track("A2", "F.Cu", 5.0, 10.31, 20.0, 10.31, 0.15),
    ]
    board.net_rules["A2"] = NetRule("A2", trace_width_mm=0.15, clearance_mm=0.15)
    assert check_board(board, rules) == [], f"drc_fix flagged clean 0.15 mm board: {check_board(board, rules)}"


def test_via_clearance_mask_prevents_060mm_via_shorting_fine_pitch_pad():
    """When trace width=0.15 and clearance=0.15, a 0.60 mm diameter via still needs >=0.45 mm
    center-to-foreign-copper clearance and must NOT drop onto a foreign pad."""
    pads = [
        Pad("U1", "1", "SIG", 10.0, 10.0, 0.4, 0.8, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U1", "2", "OTHER", 10.75, 10.0, 0.4, 0.8, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U2", "1", "SIG", 20.0, 10.0, 0.8, 0.8, "rect", "smd", 0.0, ["B.Cu"]),
    ]
    board = BoardModel(
        name="ViaClear",
        width_mm=30.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (30, 0), (30, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    st = stackup_for_layers(2)
    rules = DesignRules(
        default_signal_width_mm=0.15,
        min_trace_width_mm=0.15,
        default_clearance_mm=0.15,
        via_diameter_mm=0.60,
        via_drill_mm=0.30,
        grid_step_mm=0.125,
        allow_vias=True,
        prefer_gpu=False,
    )
    classify_nets(board, st, rules)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == 1
    assert vias, "Expected a via to reach B.Cu pad"
    other = pads[1]
    for v in vias:
        # Approximate rect-circle edge gap against U1.2 ("OTHER")
        dx = max(0.0, abs(v.x_mm - other.x_mm) - 0.5 * other.size_x_mm)
        dy = max(0.0, abs(v.y_mm - other.y_mm) - 0.5 * other.size_y_mm)
        edge_gap = math.hypot(dx, dy) - 0.5 * v.diameter_mm
        assert edge_gap >= 0.14, f"Via at ({v.x_mm},{v.y_mm}) too close to U1.2: gap={edge_gap:.3f} mm"


def test_immediate_via_escape_emits_connecting_stub_and_no_false_self_loop():
    """If a path starts on F.Cu at pad_a and jumps straight to B.Cu at the next cell,
    _cells_to_geometry must still emit an F.Cu stub from pad_a to the via center;
    and co-located thermal pads are collapsed while non-overlapping same-number tabs are kept."""
    pads = [
        Pad("U1", "33", "GND", 10.0, 10.0, 3.0, 3.0, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U1", "33", "GND", 10.5, 10.0, 0.5, 0.5, "circle", "thru_hole", 0.2, ["*.Cu"]),
        Pad("U1", "33", "GND", 10.0, 10.0, 2.5, 2.5, "rect", "smd", 0.0, ["B.Cu"]),
        # Non-overlapping same-number mechanical tabs on opposite sides of a switch!
        Pad("SW1", "MP", "GND", 25.0, 8.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("SW1", "MP", "GND", 25.0, 14.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
    ]
    board = BoardModel(
        name="ThermalTabs",
        width_mm=34.0,
        height_mm=22.0,
        outline_mm=[(0, 0), (34, 0), (34, 22), (0, 22)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    conn = analyse_copper(board)
    # Co-located U1.33 pads belong in 1 island; two SW1.MP pads stay separate!
    assert len(conn.groups_for("GND")) == 3, f"Expected 3 GND islands (U1.33 merged, SW1.MP separate), got {len(conn.groups_for('GND'))}"

    # Verify _cells_to_geometry emits an F.Cu stub when path jumps z=0 -> z=1 immediately
    router = OhmiesRouter(board, st, rules)
    pa = Pad("A", "1", "S", 10.0, 10.0, 0.5, 0.5, "rect", "smd", 0.0, ["F.Cu"])
    pb = Pad("B", "1", "S", 14.0, 10.0, 0.5, 0.5, "rect", "smd", 0.0, ["B.Cu"])
    gx0, gy0 = router.mm_to_grid(10.25, 10.0)
    gx1, gy1 = router.mm_to_grid(14.0, 10.0)
    path = [(0, gy0, gx0), (1, gy0, gx0), (1, gy1, gx1)]
    blocked = np.zeros((2, router.ny, router.nx), dtype=bool)
    tracks, vias = router._cells_to_geometry(
        "S", path, pa, pb, 0.2, blocked, src_cells={(0, gy0, gx0)}, dst_cells={(1, gy1, gx1)}
    )
    assert len(vias) == 1
    f_stubs = [t for t in tracks if t.layer == "F.Cu"]
    assert f_stubs, f"Missing F.Cu stub connecting pad_a to immediate via! tracks={tracks}"


def test_connect_existing_net_never_orphans_isolated_pad_a():
    """With 3 pads where pad_b is already attached to pad_c's copper while pad_a is isolated,
    routing (pad_a, pad_b) must connect pad_a — never jump from pad_c to pad_b and orphan pad_a."""
    pads = [
        Pad("U1", "1", "NET1", 6.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U2", "1", "NET1", 16.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U3", "1", "NET1", 26.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
    ]
    board = BoardModel(
        name="NoOrphan",
        width_mm=34.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (34, 0), (34, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, prefer_gpu=False)
    classify_nets(board, st, rules)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == stats.total_connections
    cc = analyse_copper(board)
    assert cc.fully_connected("NET1"), f"NET1 left disconnected islands: {cc.groups_for('NET1')}"


def test_polish_runs_even_with_one_unroutable_net():
    """One blocked net must NOT prevent polish from cleaning a multi-via routable net."""
    pads = [
        Pad("U1", "1", "BAD_A", 4.0, 4.0, 0.8, 0.8, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U2", "1", "BAD_A", 26.0, 4.0, 0.8, 0.8, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U3", "1", "GOOD", 6.0, 14.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        Pad("U4", "1", "GOOD", 24.0, 14.0, 1.0, 1.0, "rect", "smd", 0.0, ["B.Cu"]),
    ]
    board = BoardModel(
        name="PolishPartial",
        width_mm=30.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (30, 0), (30, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
        keepouts=[
            KeepoutZone("BOX", ["*.Cu"], [(12.0, 0.0), (16.0, 0.0), (16.0, 8.5), (12.0, 8.5)], True, True),
            KeepoutZone("BOT", ["*.Cu"], [(0.0, 8.0), (30.0, 8.0), (30.0, 9.0), (0.0, 9.0)], True, True),
        ],
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25, allow_vias=True, max_ripup_iterations=2, prefer_gpu=False)
    classify_nets(board, st, rules)
    router = OhmiesRouter(board, st, rules)
    polish_called = []
    orig_choose = router._choose_best_route
    def spy(*args, **kwargs):
        if kwargs.get("si_weight") == 0.85:
            polish_called.append(True)
        return orig_choose(*args, **kwargs)
    router._choose_best_route = spy
    _, _, stats = router.route()
    assert len(stats.failed_connections) == 1
    assert polish_called, "Polish pass was skipped because one net failed!"


def test_apply_all_via_ipc_supports_route_modes():
    """Verify apply_all_via_ipc respects merge, replace_unlocked, and replace_all modes."""
    class _FakeTrack:
        def __init__(self, uid, locked=False):
            self.id = uid
            self.locked = locked

    class _FakeZone:
        def __init__(self, name):
            self.name = name

    class _FakeBoard:
        def __init__(self):
            self.tracks = [_FakeTrack("t_open", False), _FakeTrack("t_lock", True)]
            self.vias = []
            self.zones = [_FakeZone("Ohmies_GND"), _FakeZone("UserZone")]
            self.removed = []
            self.created = []
        def begin_commit(self): return "c1"
        def push_commit(self, c, msg): pass
        def drop_commit(self, c): pass
        def get_nets(self): return []
        def get_layer_by_name(self, name):
            from kipy.proto.board.board_types_pb2 import BoardLayer
            return {"F.Cu": BoardLayer.BL_F_Cu, "B.Cu": BoardLayer.BL_B_Cu}.get(name, BoardLayer.BL_F_Cu)
        def get_tracks(self): return list(self.tracks)
        def get_vias(self): return list(self.vias)
        def get_zones(self): return list(self.zones)
        def get_footprints(self): return []
        def remove_items(self, items): self.removed.extend(items)
        def create_items(self, items): self.created.extend(items)
        def refill_zones(self): pass

    new_tr = [Track("N1", "F.Cu", 1.0, 1.0, 5.0, 1.0, 0.2)]
    new_pour = [CopperPourZone(name="Ohmies_GND", net_name="GND", layer="B.Cu", points_mm=[(0, 0), (10, 0), (10, 10), (0, 10)])]

    # merge: removes nothing
    kb1 = _FakeBoard()
    apply_all_via_ipc(kb1, tracks=new_tr, vias=[], pours=new_pour, route_mode="merge", pour_mode="merge")
    assert kb1.removed == []

    # replace_unlocked: removes only unlocked track + Ohmies_GND zone
    kb2 = _FakeBoard()
    apply_all_via_ipc(kb2, tracks=new_tr, vias=[], pours=new_pour, route_mode="replace_unlocked", pour_mode="replace_ohmies")
    assert [getattr(x, "id", getattr(x, "name", None)) for x in kb2.removed] == ["t_open", "Ohmies_GND"]

    # replace_all: removes BOTH unlocked and locked tracks + ALL zones
    kb3 = _FakeBoard()
    apply_all_via_ipc(kb3, tracks=new_tr, vias=[], pours=new_pour, route_mode="replace_all", pour_mode="replace_all")
    assert len(kb3.removed) == 4


def test_t_junction_connectivity_and_same_net_via_hole_annulus():
    """analyse_copper must recognize T-junction track taps, and _build_obstacle_and_proximity
    must block drilling a second same-net via inside the hole-to-hole annulus while keeping
    the existing via center open for reuse."""
    board = BoardModel(
        name="TJunc",
        width_mm=24.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (24, 0), (24, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=[
            Pad("U1", "1", "GND", 4.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
            Pad("U2", "1", "GND", 20.0, 10.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
            Pad("U3", "1", "GND", 12.0, 4.0, 1.0, 1.0, "rect", "smd", 0.0, ["F.Cu"]),
        ],
        tracks=[
            Track("GND", "F.Cu", 4.0, 10.0, 20.0, 10.0, 0.25),
            # T-junction tapping the middle of the horizontal segment
            Track("GND", "F.Cu", 12.0, 4.0, 12.0, 10.0, 0.25),
        ],
    )
    assert analyse_copper(board).fully_connected("GND")

    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.125, via_drill_mm=0.30, via_diameter_mm=0.60, default_clearance_mm=0.15, prefer_gpu=False)
    router = OhmiesRouter(board, st, rules)
    grid = router._rebuild_copper_grid([])
    blk, _ = router._build_obstacle_and_proximity(grid, router._net_id("GND"), 0.20, 0.15, 1.0, same_net_vias=[(10.0, 12.0)])
    gx_c, gy_c = router.mm_to_grid(10.0, 12.0)
    gx_near, gy_near = router.mm_to_grid(10.375, 12.0)
    assert (int(blk[0, gy_c, gx_c]) & 2) == 0, "Existing via center must stay open for reuse"
    assert (int(blk[0, gy_near, gx_near]) & 2) != 0, "Annulus 0.375 mm from existing same-net via must block new via"


def test_save_placed_kicad_pcb_rotates_child_pad_angles(tmp_path):
    """Rotating a footprint from -90 deg to 0 deg in save_placed_kicad_pcb must rotate its child
    pad `(at lx ly 270)` to `0.00` so SMD pads never twist 90 deg and short adjacent pins."""
    from ohmies.kicad_sexpr import save_placed_kicad_pcb

    src = tmp_path / "src.kicad_pcb"
    dst = tmp_path / "dst.kicad_pcb"
    src.write_text(
        '(kicad_pcb\n'
        '\t(footprint "Package_TO_SOT_SMD:SOT-23-5"\n'
        '\t\t(at 100 100 -90)\n'
        '\t\t(property "Reference" "U2"\n'
        '\t\t\t(at 0 0 0)\n'
        '\t\t)\n'
        '\t\t(pad "1" smd roundrect\n'
        '\t\t\t(at -1.1375 -0.95 270)\n'
        '\t\t\t(size 1.325 0.6)\n'
        '\t\t)\n'
        '\t\t(pad "2" smd roundrect\n'
        '\t\t\t(at -1.1375 0 270)\n'
        '\t\t\t(size 1.325 0.6)\n'
        '\t\t)\n'
        '\t)\n'
        ')\n',
        encoding="utf-8",
    )
    save_placed_kicad_pcb(src, dst, [Footprint("U2", "LP2985", 120.0, 110.0, angle_deg=0.0)])
    out = dst.read_text(encoding="utf-8")
    assert "(at 120.0000 110.0000 0.00)" in out
    assert "(at -1.1375 -0.95 0.00)" in out, f"Pad 1 angle not rotated:\n{out}"
    assert "(at -1.1375 0 0.00)" in out, f"Pad 2 angle not rotated:\n{out}"


