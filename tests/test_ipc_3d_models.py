# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Regression tests for Phase 1: 3D model preservation, single-commit IPC apply,
locked-item safety, KiCad 10 S-expr safety, and 3D RT cache isolation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ohmies.kicad_ipc import (
    apply_placements_via_ipc,
    apply_routes_via_ipc,
    apply_silkscreen_via_ipc,
)
from ohmies.kicad_sexpr import (
    load_kicad_pcb,
    save_copper_pours_kicad_pcb,
    save_placed_kicad_pcb,
    save_routed_kicad_pcb,
)
from ohmies.models import CopperPourZone, Footprint, Track, Via
from ohmies.silkscreen import SilkscreenPlacement


def _make_kipy_footprint(
    ref: str,
    x_mm: float,
    y_mm: float,
    angle_deg: float = 0.0,
    model_path: str = "${KICAD10_3DMODEL_DIR}/Resistor_SMD.3dshapes/R_0603.step",
    model_offset: tuple[float, float, float] = (0.1, -0.2, 0.3),
    model_rotation: tuple[float, float, float] = (0.0, 0.0, 90.0),
    model_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    model_opacity: float = 0.85,
    model_visible: bool = True,
    locked: bool = False,
):
    from kipy.board_types import Footprint3DModel, FootprintInstance
    from kipy.geometry import Angle, Vector2, Vector3D
    from kipy.util.units import from_mm

    fp = FootprintInstance()
    fp._proto.id.value = f"fp-{ref}"
    fp.reference_field.text.value = ref
    fp.position = Vector2.from_xy(from_mm(x_mm), from_mm(y_mm))
    fp.orientation = Angle.from_degrees(angle_deg)
    fp.locked = locked

    m = Footprint3DModel()
    m.filename = model_path
    m.offset = Vector3D.from_xyz(*model_offset)
    m.rotation = Vector3D.from_xyz(*model_rotation)
    m.scale = Vector3D.from_xyz(*model_scale)
    m.opacity = model_opacity
    m.visible = model_visible
    fp.definition.add_item(m)
    return fp


def _model_snapshot(fp) -> list[bytes]:
    return [m.proto.SerializeToString() for m in fp.definition.models]


class _FakeIPCBoard:
    def __init__(self, footprints=None, tracks=None, vias=None, zones=None, nets=None, drop_models_on_update=False):
        self._footprints = list(footprints or [])
        self._tracks = list(tracks or [])
        self._vias = list(vias or [])
        self._zones = list(zones or [])
        self._nets = list(nets or [])
        self.drop_models_on_update = drop_models_on_update
        self.commits_begun = 0
        self.commits_pushed = []
        self.commits_dropped = 0
        self.updated_items = []
        self.removed_items = []
        self.created_items = []

    def get_footprints(self):
        return self._footprints

    def get_tracks(self):
        return self._tracks

    def get_vias(self):
        return self._vias

    def get_zones(self):
        return self._zones

    def get_nets(self):
        return self._nets

    def get_layer_by_name(self, name):
        from kipy.proto.board.board_types_pb2 import BoardLayer
        return {
            "F.Cu": BoardLayer.BL_F_Cu,
            "In1.Cu": BoardLayer.BL_In1_Cu,
            "In2.Cu": BoardLayer.BL_In2_Cu,
            "B.Cu": BoardLayer.BL_B_Cu,
        }.get(name, BoardLayer.BL_F_Cu)

    def begin_commit(self):
        self.commits_begun += 1
        return f"c{self.commits_begun}"

    def update_items(self, items):
        self.updated_items.extend(items)
        if self.drop_models_on_update:
            for it in items:
                if hasattr(it, "definition"):
                    it.definition.items = [
                        child for child in it.definition.items
                        if type(child).__name__ != "Footprint3DModel"
                    ]

    def remove_items(self, items):
        self.removed_items.extend(items)
        ids = {getattr(getattr(i, "id", None), "value", id(i)) for i in items}
        self._tracks = [t for t in self._tracks if getattr(getattr(t, "id", None), "value", id(t)) not in ids]
        self._vias = [v for v in self._vias if getattr(getattr(v, "id", None), "value", id(v)) not in ids]

    def create_items(self, items):
        self.created_items.extend(items)

    def push_commit(self, commit, msg):
        self.commits_pushed.append((commit, msg))

    def drop_commit(self, commit):
        self.commits_dropped += 1

    def refill_zones(self):
        pass


def test_apply_placements_preserves_3d_models_on_rotation_and_translation():
    fp_rot = _make_kipy_footprint("U1", 10.0, 20.0, angle_deg=0.0, model_path="C:/local/custom_ic.step")
    fp_same = _make_kipy_footprint("R1", 30.0, 40.0, angle_deg=90.0, model_path="${KICAD10_3DMODEL_DIR}/R_0603.wrl")
    snap_u1 = _model_snapshot(fp_rot)
    snap_r1 = _model_snapshot(fp_same)
    assert len(snap_u1) == 1 and len(snap_r1) == 1

    board = _FakeIPCBoard(footprints=[fp_rot, fp_same])
    targets = [
        Footprint(ref="U1", x_mm=15.0, y_mm=25.0, angle_deg=90.0),
        Footprint(ref="R1", x_mm=30.0, y_mm=40.0, angle_deg=90.0),  # untouched!
    ]
    moved = apply_placements_via_ipc(board, targets)
    assert moved == 1, "untouched R1 must be skipped completely"
    assert [it.reference_field.text.value for it in board.updated_items] == ["U1"]
    assert _model_snapshot(fp_rot) == snap_u1, "rotation stripped or mutated U1 3D model!"
    assert _model_snapshot(fp_same) == snap_r1
    assert board.commits_dropped == 0
    assert len(board.commits_pushed) == 1


def test_apply_placements_preserves_3d_models_when_delta_zero_angle():
    fp = _make_kipy_footprint("C1", 12.0, 12.0, angle_deg=180.0)
    snap = _model_snapshot(fp)
    board = _FakeIPCBoard(footprints=[fp])
    targets = [Footprint(ref="C1", x_mm=18.0, y_mm=14.0, angle_deg=180.0)]
    moved = apply_placements_via_ipc(board, targets)
    assert moved == 1
    assert _model_snapshot(fp) == snap


def test_apply_placements_aborts_and_drops_commit_if_server_drops_3d_model():
    fp = _make_kipy_footprint("U1", 10.0, 10.0, angle_deg=0.0)
    board = _FakeIPCBoard(footprints=[fp], drop_models_on_update=True)
    targets = [Footprint(ref="U1", x_mm=20.0, y_mm=20.0, angle_deg=90.0)]
    with pytest.raises(RuntimeError, match="3D model"):
        apply_placements_via_ipc(board, targets)
    assert board.commits_dropped == 1
    assert board.commits_pushed == []


def test_apply_silkscreen_preserves_3d_models_and_skips_unchanged():
    fp = _make_kipy_footprint("U1", 10.0, 10.0, angle_deg=0.0)
    snap = _model_snapshot(fp)
    board = _FakeIPCBoard(footprints=[fp])
    sp = SilkscreenPlacement(ref="U1", x_mm=12.5, y_mm=8.0, angle_deg=90.0, font_size_mm=1.0, thickness_mm=0.15)
    n = apply_silkscreen_via_ipc(board, [sp])
    assert n == 1
    assert _model_snapshot(fp) == snap
    # Second apply with identical placement should skip the footprint completely
    board.updated_items.clear()
    n2 = apply_silkscreen_via_ipc(board, [sp])
    assert n2 == 0
    assert board.updated_items == []


def test_apply_all_via_ipc_uses_single_undo_commit_and_rolls_back():
    from ohmies.kicad_ipc import apply_all_via_ipc

    fp = _make_kipy_footprint("U1", 10.0, 10.0, angle_deg=0.0)
    snap = _model_snapshot(fp)
    board = _FakeIPCBoard(footprints=[fp])
    res = apply_all_via_ipc(
        board,
        footprints=[Footprint(ref="U1", x_mm=14.0, y_mm=16.0, angle_deg=90.0)],
        tracks=[Track("SIG", "F.Cu", 14.0, 16.0, 20.0, 16.0, 0.25)],
        vias=[Via("SIG", 20.0, 16.0, 0.6, 0.3, "F.Cu", "B.Cu")],
        pours=[CopperPourZone("GND", "B.Cu", [(0, 0), (30, 0), (30, 30), (0, 30)], name="Ohmies_GND_B.Cu")],
        silk_placements=[SilkscreenPlacement("U1", 14.0, 12.0, 0.0, 1.0, 0.15)],
    )
    assert res["footprints"] == 1
    assert res["tracks"] == 1
    assert res["vias"] == 1
    assert res["pours"] == 1
    assert res["silk"] == 1
    assert board.commits_begun == 1
    assert len(board.commits_pushed) == 1
    assert _model_snapshot(fp) == snap

    # Rollback when server drops models even though tracks/pours/silk were also requested
    board_fail = _FakeIPCBoard(footprints=[_make_kipy_footprint("U1", 10.0, 10.0, 0.0)], drop_models_on_update=True)
    with pytest.raises(RuntimeError, match="3D model"):
        apply_all_via_ipc(
            board_fail,
            footprints=[Footprint(ref="U1", x_mm=14.0, y_mm=16.0, angle_deg=90.0)],
            tracks=[Track("SIG", "F.Cu", 14.0, 16.0, 20.0, 16.0, 0.25)],
        )
    assert board_fail.commits_dropped == 1
    assert board_fail.commits_pushed == []


def test_apply_routes_preserves_locked_tracks_and_vias():
    from kipy.board_types import Track as KTrack, Via as KVia

    t_lock = KTrack()
    t_lock._proto.id.value = "t-lock"
    t_lock.locked = True
    t_free = KTrack()
    t_free._proto.id.value = "t-free"
    t_free.locked = False
    v_lock = KVia()
    v_lock._proto.id.value = "v-lock"
    v_lock.locked = True

    board = _FakeIPCBoard(tracks=[t_lock, t_free], vias=[v_lock])
    apply_routes_via_ipc(board, [Track("SIG", "F.Cu", 1, 1, 5, 1, 0.25)], [], replace_existing=True)
    removed_ids = {it.id.value for it in board.removed_items}
    assert removed_ids == {"t-free"}


def test_kicad_sexpr_preserves_models_quoted_parens_inline_nets_and_dedupes_pours(tmp_path: Path):
    pcb_text = """(kicad_pcb
\t(version 20260206)
\t(generator "pcbnew")
\t(generator_version "10.0")
\t(layers (0 "F.Cu" signal) (2 "B.Cu" signal))
\t(gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts"))
\t(footprint "Custom:Conn_(rev2)"
\t\t(layer "F.Cu")
\t\t(at 10 10 0)
\t\t(descr "Header (left-side \\"A\\")")
\t\t(property "Reference" "J1")
\t\t(property "Value" "HDR")
\t\t(pad "1" thru_hole rect (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu") (net "SIG_A"))
\t\t(model "C:/models/usb (rev2.step"
\t\t\t(offset (xyz 0 0 0))
\t\t\t(scale (xyz 1 1 1))
\t\t\t(rotate (xyz 0 0 90))
\t\t)
\t)
\t(footprint "Custom:R"
\t\t(layer "F.Cu")
\t\t(at 25 10 0)
\t\t(property "Reference" "R1")
\t\t(property "Value" "10k")
\t\t(pad "1" smd rect (at 0 0) (size 1.0 1.0) (layers "F.Cu") (net "SIG_A"))
\t\t(model "${KICAD10_3DMODEL_DIR}/R_0603.step"
\t\t\t(offset (xyz 0 0 0))
\t\t\t(scale (xyz 1 1 1))
\t\t\t(rotate (xyz 0 0 0))
\t\t)
\t)
\t(segment (start 10 10) (end 25 10) (width 0.25) (layer "F.Cu") (net "SIG_A"))
)
"""
    src = tmp_path / "k10_models.kicad_pcb"
    src.write_text(pcb_text, encoding="utf-8")
    board = load_kicad_pcb(src)
    by_ref = {f.ref: f for f in board.footprints}
    by_ref["R1"].x_mm = 28.0
    by_ref["R1"].angle_deg = 90.0

    # Save placed + routed + pours twice (idempotency!)
    out = tmp_path / "k10_models_out.kicad_pcb"
    save_placed_kicad_pcb(src, out, board.footprints)
    save_routed_kicad_pcb(out, out, board, [Track("SIG_A", "F.Cu", 10.0, 10.0, 28.0, 10.0, 0.25)], [])
    pour = CopperPourZone("GND", "B.Cu", [(1, 1), (39, 1), (39, 29), (1, 29)], name="Ohmies_GND_B.Cu")
    save_copper_pours_kicad_pcb(out, out, board, [pour])
    save_copper_pours_kicad_pcb(out, out, board, [pour])

    text = out.read_text(encoding="utf-8")
    # Both 3D models must remain intact
    assert 'usb (rev2.step' in text
    assert 'R_0603.step' in text
    # R1 moved despite unbalanced '(' in J1's model filename and descr!
    reloaded = load_kicad_pcb(out)
    r_by_ref = {f.ref: f for f in reloaded.footprints}
    assert abs(r_by_ref["R1"].x_mm - 28.0) < 0.01
    assert abs(r_by_ref["R1"].angle_deg - 90.0) < 0.01
    # KiCad 10 inline net format preserved (not integer net code!)
    assert '(net "SIG_A")' in text
    assert "(net 1)" not in text
    # Duplicate Ohmies pour zone prevented
    assert text.count('(name "Ohmies_GND_B.Cu")') == 1


def test_glb_cache_path_isolates_same_stem_boards(tmp_path: Path):
    from ohmies.raytracer.engine import glb_cache_path_for_board

    a = tmp_path / "proj_a" / "board.kicad_pcb"
    b = tmp_path / "proj_b" / "board.kicad_pcb"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("(kicad_pcb)", encoding="utf-8")
    b.write_text("(kicad_pcb)", encoding="utf-8")
    assert glb_cache_path_for_board(a) != glb_cache_path_for_board(b)
