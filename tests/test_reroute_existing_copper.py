# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Re-routing a board that already has copper.

A run used to start from bare pads and end by replacing board.tracks and board.vias, so a
second run threw away everything already routed, hand edits included. These tests pin the new
behaviour: existing copper is kept, it blocks every other net, only the gaps get routed, and a
net named for re-routing is the only one whose copper is replaced.
"""

import math

from ohmies.connectivity import analyse_copper
from ohmies.models import BoardModel, DesignRules, Pad, Track, Via
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter
from ohmies.stackup import stackup_for_layers


def _board(pads, tracks=None, vias=None, w=40.0, h=30.0) -> BoardModel:
    return BoardModel(
        name="Existing_Copper",
        width_mm=w,
        height_mm=h,
        outline_mm=[(0, 0), (w, 0), (w, h), (0, h)],
        copper_layers=["F.Cu", "B.Cu"],
        pads=pads,
        tracks=list(tracks or []),
        vias=list(vias or []),
    )


def _route(board, **kwargs):
    st = stackup_for_layers(2)
    rules = DesignRules(grid_step_mm=0.25)
    classify_nets(board, st, rules)
    router = OhmiesRouter(board, st, rules, **kwargs)
    return router.route()


def _segments_cross(a: Track, b: Track, margin_mm: float = 0.0) -> bool:
    """True when two tracks overlap, allowing each a half-width margin."""
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    m = margin_mm + 0.5 * (a.width_mm + b.width_mm)
    # Grow one segment into a thick bar by testing its corners against the other
    if m > 0.0:
        dx, dy = b.x2_mm - b.x1_mm, b.y2_mm - b.y1_mm
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln * m, dx / ln * m
        b = Track(b.net_name, b.layer, b.x1_mm + nx, b.y1_mm + ny, b.x2_mm + nx, b.y2_mm + ny, b.width_mm)
    o1 = orient(a.x1_mm, a.y1_mm, a.x2_mm, a.y2_mm, b.x1_mm, b.y1_mm)
    o2 = orient(a.x1_mm, a.y1_mm, a.x2_mm, a.y2_mm, b.x2_mm, b.y2_mm)
    o3 = orient(b.x1_mm, b.y1_mm, b.x2_mm, b.y2_mm, a.x1_mm, a.y1_mm)
    o4 = orient(b.x1_mm, b.y1_mm, b.x2_mm, b.y2_mm, a.x2_mm, a.y2_mm)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _done_and_open_board() -> BoardModel:
    """One net already routed by hand, one net still to route."""
    hand = Track("DONE", "F.Cu", 6.0, 6.0, 14.0, 6.0, 0.25, uuid="hand-done-1")
    return _board(
        pads=[
            Pad("J1", "1", "DONE", 6.0, 6.0, 1.2, 1.2),
            Pad("J2", "1", "DONE", 14.0, 6.0, 1.2, 1.2),
            Pad("J3", "1", "OPEN", 6.0, 24.0, 1.2, 1.2),
            Pad("J4", "1", "OPEN", 34.0, 24.0, 1.2, 1.2),
        ],
        tracks=[hand],
    )


def test_connectivity_groups_pads_joined_by_copper():
    board = _board(
        pads=[
            Pad("U1", "1", "SIG", 6.0, 6.0, 1.2, 1.2),
            Pad("U1", "2", "SIG", 14.0, 6.0, 1.2, 1.2),
            Pad("U1", "3", "SIG", 20.0, 20.0, 1.2, 1.2),
        ],
        tracks=[Track("SIG", "F.Cu", 6.0, 6.0, 14.0, 6.0, 0.25)],
    )
    conn = analyse_copper(board)
    assert conn.island_count("SIG") == 2
    assert not conn.fully_connected("SIG")
    joined = [g for g in conn.groups_for("SIG") if len(g) == 2]
    assert len(joined) == 1, "the two pads the track touches must be one island"


def test_connectivity_follows_a_via_between_layers():
    board = _board(
        pads=[
            Pad("U1", "1", "SIG", 6.0, 6.0, 1.2, 1.2),
            Pad("U2", "1", "SIG", 30.0, 24.0, 1.2, 1.2, "circle", "thru_hole", 0.6, ["*.Cu"]),
        ],
        tracks=[
            Track("SIG", "F.Cu", 6.0, 6.0, 12.0, 6.0, 0.25),
            Track("SIG", "B.Cu", 12.0, 6.0, 30.0, 24.0, 0.25),
        ],
        vias=[Via("SIG", 12.0, 6.0, 0.6, 0.3)],
    )
    conn = analyse_copper(board)
    assert conn.island_count("SIG") == 1
    assert conn.fully_connected("SIG")


def test_connectivity_does_not_join_copper_to_a_pad_on_another_layer():
    # A bottom-layer track under a top-layer SMD pad is not a connection: without a via the
    # two are not touching, and treating them as joined would strand a real open.
    board = _board(
        pads=[Pad("U1", "1", "SIG", 6.0, 6.0, 1.2, 1.2)],
        tracks=[Track("SIG", "B.Cu", 4.0, 6.0, 8.0, 6.0, 0.25)],
    )
    conn = analyse_copper(board)
    assert conn.island_count("SIG") == 1
    assert not conn.fully_connected("SIG"), "one pad and one island is not a routed net"
    assert conn.groups_for("SIG")[0] == [board.pads[0]]


def test_existing_copper_is_kept_and_only_the_gaps_are_routed():
    board = _done_and_open_board()
    tracks, vias, stats = _route(board)

    kept = [t for t in tracks if t.uuid == "hand-done-1"]
    assert kept, "the hand-placed track must survive the run"
    assert kept[0].x1_mm == 6.0 and kept[0].x2_mm == 14.0
    assert stats.preserved_nets == ["DONE"]
    assert stats.total_connections == 1, "only the unrouted net is a task"
    assert stats.routed_connections == 1
    assert stats.existing_tracks_kept == 1
    assert any(t.net_name == "OPEN" for t in tracks)
    # DONE is already joined, so no second copy of it was drawn
    assert sum(1 for t in tracks if t.net_name == "DONE") == 1


def test_existing_copper_blocks_a_new_route_of_another_net():
    wall = Track("WALL", "F.Cu", 20.0, 2.0, 20.0, 28.0, 0.25, uuid="hand-wall")
    board = _board(
        pads=[
            Pad("J1", "1", "WALL", 20.0, 2.0, 1.2, 1.2),
            Pad("J2", "1", "WALL", 20.0, 28.0, 1.2, 1.2),
            Pad("U1", "1", "SIG", 8.0, 15.0, 1.2, 1.2),
            Pad("U2", "1", "SIG", 32.0, 15.0, 1.2, 1.2),
        ],
        tracks=[wall],
    )
    tracks, vias, stats = _route(board)

    assert any(t.uuid == "hand-wall" for t in tracks)
    assert stats.routed_connections == 1
    new_sig = [t for t in tracks if t.net_name == "SIG"]
    assert new_sig
    # The wall spans the full height on F.Cu, so SIG may not cross it on that layer
    for tr in new_sig:
        if tr.layer != "F.Cu":
            continue
        assert not _segments_cross(tr, wall), (
            f"SIG track {tr.x1_mm, tr.y1_mm}->{tr.x2_mm, tr.y2_mm} crossed the existing WALL on F.Cu"
        )


def test_a_named_net_is_re_routed_from_scratch():
    board = _done_and_open_board()
    tracks, vias, stats = _route(board, reroute_nets=["DONE"])

    assert not any(t.uuid == "hand-done-1" for t in tracks), "the old copper of a re-routed net goes away"
    assert stats.preserved_nets == []
    assert stats.rerouted_nets == ["DONE"]
    assert stats.total_connections == 2
    assert stats.routed_connections == 2
    done = [t for t in tracks if t.net_name == "DONE"]
    assert done, "the re-routed net is routed again"


def test_ignoring_existing_copper_restores_the_old_behaviour():
    board = _done_and_open_board()
    tracks, vias, stats = _route(board, preserve_existing_copper=False)

    assert not any(t.uuid == "hand-done-1" for t in tracks)
    assert stats.preserved_nets == []
    assert stats.existing_tracks_kept == 0
    assert stats.total_connections == 2
