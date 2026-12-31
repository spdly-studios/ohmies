# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""The per-project intent file: what the engineer decided, written down once."""

import json
from pathlib import Path

import pytest

from ohmies.intent import (
    INTENT_FILENAME,
    IntentError,
    apply_intent,
    find_intent,
    load_intent,
    parse_intent,
)
from ohmies.models import BoardModel, DesignRules, Footprint, Pad
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter
from ohmies.stackup import stackup_for_layers


def _board() -> BoardModel:
    pads = [
        Pad("J1", "1", "SIG_A", 4.0, 8.0, 1.2, 1.2),
        Pad("J1", "2", "GND", 4.0, 12.0, 1.2, 1.2),
        Pad("U1", "1", "SIG_A", 36.0, 8.0, 1.2, 1.2),
        Pad("U1", "2", "GND", 36.0, 12.0, 1.2, 1.2),
    ]
    board = BoardModel(
        name="Intent_Test",
        width_mm=40.0,
        height_mm=20.0,
        outline_mm=[(0, 0), (40, 0), (40, 20), (0, 20)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
        footprints=[Footprint(ref="J1", x_mm=4.0, y_mm=10.0, pad_indices=[0, 1])],
    )
    return board


def _route(board, **kwargs):
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, st, rules)
    return OhmiesRouter(board, st, rules, **kwargs).route()


def test_a_clean_intent_file_parses():
    intent = parse_intent(
        {
            "schema": 1,
            "grid_step_mm": 0.1,
            "route_nets": ["SIG_A"],
            "reroute_nets": ["SIG_A"],
            "nets": {"SIG_A": {"width_mm": 0.2, "clearance_mm": 0.25, "priority": 10}},
            "keepouts": [
                {"name": "ANT", "points_mm": [[1, 1], [5, 1], [5, 5], [1, 5]], "vias": False}
            ],
            "place": {"J1": {"x_mm": 3.0, "lock": True}},
        }
    )
    assert intent.grid_step_mm == 0.1
    assert intent.route_nets == ["SIG_A"]
    assert intent.nets["SIG_A"].width_mm == 0.2
    assert intent.keepouts[0].name == "ANT"
    assert intent.keepouts[0].no_vias is False
    assert intent.place["J1"].x_mm == 3.0


def test_a_typo_in_a_top_level_key_is_refused():
    with pytest.raises(IntentError) as exc:
        parse_intent({"reroute_net": ["SIG_A"]})
    assert "reroute_net" in str(exc.value)


def test_a_typo_inside_a_net_is_refused():
    with pytest.raises(IntentError) as exc:
        parse_intent({"nets": {"SIG_A": {"trace_width_mm": 0.2}}})
    assert "trace_width_mm" in str(exc.value)


def test_an_unknown_schema_is_refused():
    with pytest.raises(IntentError) as exc:
        parse_intent({"schema": 99})
    assert "schema 99" in str(exc.value)


def test_a_net_that_is_not_on_the_board_names_the_closest_one():
    board = _board()
    classify_nets(board, stackup_for_layers(2), DesignRules())
    intent = parse_intent({"nets": {"SIG_B": {"width_mm": 0.2}}})
    with pytest.raises(IntentError) as exc:
        apply_intent(board, intent)
    message = str(exc.value)
    assert "SIG_B" in message and "SIG_A" in message


def test_a_keepout_needs_three_points():
    with pytest.raises(IntentError):
        parse_intent({"keepouts": [{"points_mm": [[0, 0], [1, 1]]}]})


def test_net_rules_reach_the_router():
    board = _board()
    intent = parse_intent({"nets": {"SIG_A": {"width_mm": 0.4, "clearance_mm": 0.25}}})
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, st, rules)
    apply_intent(board, intent)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()
    assert stats.routed_connections == stats.total_connections
    sig = [t for t in tracks if t.net_name == "SIG_A"]
    assert sig and all(abs(t.width_mm - 0.4) < 1e-6 for t in sig), "the intent width must be used"


def test_an_intent_keepout_keeps_copper_out():
    board = _board()
    intent = parse_intent(
        {
            "keepouts": [
                {
                    "name": "ANT",
                    "points_mm": [[17.0, 2.0], [23.0, 2.0], [23.0, 11.0], [17.0, 11.0]],
                    "layers": ["*.Cu"],
                }
            ]
        }
    )
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, st, rules)
    apply_intent(board, intent)
    tracks, vias, stats = OhmiesRouter(board, st, rules).route()

    assert stats.routed_connections == stats.total_connections
    for tr in tracks:
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = tr.x1_mm + (tr.x2_mm - tr.x1_mm) * frac
            y = tr.y1_mm + (tr.y2_mm - tr.y1_mm) * frac
            assert not (17.0 < x < 23.0 and 2.0 < y < 11.0), f"copper entered the intent keepout at ({x:.2f}, {y:.2f})"
    for v in vias:
        assert not (17.0 < v.x_mm < 23.0 and 2.0 < v.y_mm < 11.0)


def test_route_nets_limits_what_a_run_touches():
    board = _board()
    # SIG_A is already routed by hand; the run is told to route only GND
    from ohmies.models import Track

    board.tracks = [Track("SIG_A", "F.Cu", 4.0, 8.0, 36.0, 8.0, 0.25, uuid="hand-a")]
    intent = parse_intent({"route_nets": ["GND"]})
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, st, rules)
    apply_intent(board, intent)
    tracks, vias, stats = OhmiesRouter(board, st, rules, route_nets=intent.route_nets).route()

    assert any(t.uuid == "hand-a" for t in tracks), "copper outside the named nets stays"
    assert all(t.net_name != "SIG_A" for t in tracks if t.uuid != "hand-a"), "SIG_A was not re-routed"
    assert stats.routed_connections == 1


def test_place_moves_the_pads_with_the_footprint_and_locks_it():
    board = _board()
    intent = parse_intent({"place": {"J1": {"x_mm": 8.0, "y_mm": 10.0}}})
    notes = apply_intent(board, intent)
    j1 = board.footprints[0]
    assert j1.x_mm == 8.0 and j1.locked is True
    assert board.pads[0].x_mm == 8.0, "the pads must travel with their footprint"
    assert board.pads[1].x_mm == 8.0
    assert board.pads[2].x_mm == 36.0, "another footprint's pads must not move"
    assert any("place J1" in n for n in notes)


def test_find_intent_prefers_the_board_specific_file(tmp_path: Path):
    board = tmp_path / "board.kicad_pcb"
    board.write_text("", encoding="utf-8")
    shared = tmp_path / INTENT_FILENAME
    shared.write_text("{}", encoding="utf-8")
    specific = tmp_path / "board.ohmies.intent.json"
    specific.write_text("{}", encoding="utf-8")

    assert find_intent(board) == specific
    specific.unlink()
    assert find_intent(board) == shared
    shared.unlink()
    assert find_intent(board) is None


def test_a_file_that_is_not_json_says_so(tmp_path: Path):
    path = tmp_path / INTENT_FILENAME
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(IntentError) as exc:
        load_intent(path)
    assert "not valid JSON" in str(exc.value)


def test_load_round_trips_a_written_file(tmp_path: Path):
    path = tmp_path / INTENT_FILENAME
    path.write_text(
        json.dumps({"schema": 1, "nets": {"SIG_A": {"width_mm": 0.3}}}),
        encoding="utf-8",
    )
    intent = load_intent(path)
    assert intent.nets["SIG_A"].width_mm == 0.3
