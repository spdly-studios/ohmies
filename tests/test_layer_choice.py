# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Commit-time layer choice, and the board the finding was measured on.

The reproduction is `make_synthetic_multilayer_board(2)`: six nets on a 40 x 30 mm board with
through-hole and SMD pads, three of the six crossing each other. On it, the router used to route
VCC (two through-hole pads, 6,8 to 34,22) as F.Cu -> via -> B.Cu -> via -> F.Cu at 33.80 mm, while
one continuous B.Cu run of the same 33.80 mm was available and would have used no via at all. The
same board with vias disabled routes 6/6 at 0 vias, so no via was needed to finish it.

Both configurations are the same board, the same rules and the same code, differing only in
`DesignRules.commit_layer_choice`:

* off - the router as it was: one mixed-layer search per connection, then polish.
* on  - the commit-time comparison: the connection is also routed pinned to each single layer, and
  a single-layer route is kept when it costs no length.

No seed is involved. `OhmiesRouter` is deterministic: it draws no random numbers (the only seeded
generator in the package is the placer's, `random.Random(42)`, which this path never touches), so
the same board and rules give the same copper on every run, which
`test_commit_layer_choice_is_deterministic` asserts. The rules fix `grid_step_mm=0.25` and
`prefer_gpu=False` so the numbers do not depend on which compute backend a machine has; the
comparison is backend independent.

Measured on this board, arm A -> arm B: 10 vias -> 9, 182.55 mm -> 181.52 mm (-1.04 mm, -0.57%),
VCC 1 via (2 at commit time, trimmed by polish) -> 0 vias entirely on B.Cu, every other net routed,
no new clearance findings.
"""

import math

from ohmies.board_generator import make_synthetic_multilayer_board
from ohmies.jlcpcb import audit_jlcpcb
from ohmies.models import DesignRules
from ohmies.net_classifier import classify_nets
from ohmies.router import OhmiesRouter
from ohmies.stackup import stackup_for_layers

GRID_STEP_MM = 0.25


def _route(commit_layer_choice: bool):
    """Route the reproduction board with the comparison off or on."""
    board = make_synthetic_multilayer_board(layers=2)
    stackup = stackup_for_layers(2)
    rules = DesignRules(
        grid_step_mm=GRID_STEP_MM,
        allow_vias=True,
        max_ripup_iterations=8,
        prefer_gpu=False,
        commit_layer_choice=commit_layer_choice,
    )
    classify_nets(board, stackup, rules)
    tracks, vias, stats = OhmiesRouter(board, stackup, rules).route()
    return board, rules, tracks, vias, stats


def _segment_distance(p0, p1, q0, q1) -> float:
    """Shortest distance between two segments, as the copper-clearance check needs."""

    def point_to_segment(p, a, b):
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        if length_sq < 1e-12:
            return math.hypot(p[0] - ax, p[1] - ay)
        t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length_sq))
        return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))

    return min(
        point_to_segment(p0, q0, q1),
        point_to_segment(p1, q0, q1),
        point_to_segment(q0, p0, p1),
        point_to_segment(q1, p0, p1),
    )


def _clearance_findings(board, rules):
    """Track-to-track clearance between different nets on the same layer.

    This is the copper half of a DRC. KiCad's own DRC needs `kicad-cli`, which is not present
    everywhere these numbers are re-run, so the copper check is done here and the fab audit
    (`audit_jlcpcb`) covers the rest.
    """
    findings = []
    tracks = [t for t in board.tracks if t.net_name]
    for i, a in enumerate(tracks):
        for b in tracks[i + 1 :]:
            if a.net_name == b.net_name or a.layer != b.layer:
                continue
            rule_a = board.net_rules.get(a.net_name)
            rule_b = board.net_rules.get(b.net_name)
            required = max(
                rules.default_clearance_mm,
                rule_a.clearance_mm if rule_a else 0.0,
                rule_b.clearance_mm if rule_b else 0.0,
            )
            gap = _segment_distance(
                (a.x1_mm, a.y1_mm), (a.x2_mm, a.y2_mm), (b.x1_mm, b.y1_mm), (b.x2_mm, b.y2_mm)
            ) - 0.5 * a.width_mm - 0.5 * b.width_mm
            if gap < required - 1e-6:
                findings.append((a.net_name, b.net_name, a.layer, round(gap, 3), required))
    return findings


def _layers_of(tracks, net_name):
    return sorted({t.layer for t in tracks if t.net_name == net_name})


def test_the_comparison_off_still_reproduces_the_via_pair():
    """Arm A is the fixture: today's behaviour, with the avoidable vias in it."""
    board, rules, tracks, vias, stats = _route(commit_layer_choice=False)

    assert stats.routed_connections == stats.total_connections == 6
    assert stats.total_vias == 10, f"arm A should still use 10 vias, got {stats.total_vias}"
    assert stats.net_vias["VCC"] >= 1, "arm A should still put vias on VCC"
    assert round(stats.total_length_mm, 2) == 182.55


def test_commit_layer_choice_removes_the_avoidable_via_pair():
    """The acceptance test for the comparison, arm A against arm B."""
    board_a, rules_a, tracks_a, _, stats_a = _route(commit_layer_choice=False)
    board_b, rules_b, tracks_b, _, stats_b = _route(commit_layer_choice=True)

    # Nothing that routed may become unrouted.
    failed_a = {net for net, _, _ in stats_a.failed_connections}
    failed_b = {net for net, _, _ in stats_b.failed_connections}
    assert failed_b <= failed_a, f"arm B left more nets unrouted: {sorted(failed_b - failed_a)}"
    assert stats_b.routed_connections >= stats_a.routed_connections

    # VCC's vias are gone, and the whole trace is on the layer that could carry it.
    assert stats_a.net_vias["VCC"] >= 1, "the fixture should still show VCC with vias"
    assert stats_b.net_vias["VCC"] == 0, f"VCC still uses {stats_b.net_vias['VCC']} vias"
    assert _layers_of(tracks_b, "VCC") == ["B.Cu"], _layers_of(tracks_b, "VCC")

    # No new DRC findings: copper clearance, and the fab audit, on both arms.
    assert _clearance_findings(board_b, rules_b) == []
    assert len(_clearance_findings(board_b, rules_b)) <= len(_clearance_findings(board_a, rules_a))
    fails_a = sum(1 for c in audit_jlcpcb(board_a, stackup_for_layers(2), rules_a).checks if c.status == "FAIL")
    fails_b = sum(1 for c in audit_jlcpcb(board_b, stackup_for_layers(2), rules_b).checks if c.status == "FAIL")
    assert fails_b <= fails_a, f"arm B added {fails_b - fails_a} fab-audit failure(s)"

    # Board length within 1%, and no connection may get much longer to buy a via back.
    delta = stats_b.total_length_mm - stats_a.total_length_mm
    assert abs(delta) <= 0.01 * stats_a.total_length_mm, (
        f"length moved {delta:+.3f} mm ({100 * delta / stats_a.total_length_mm:+.2f}%), "
        f"limit is 1%"
    )
    for net, length in stats_a.net_lengths_mm.items():
        assert stats_b.net_lengths_mm[net] <= length * 1.01 + 1e-6, (
            f"{net} grew from {length:.2f} mm to {stats_b.net_lengths_mm[net]:.2f} mm"
        )


def test_commit_layer_choice_is_deterministic():
    """Two runs of the same board give the same copper, which is why no seed is recorded."""
    _, _, _, _, first = _route(commit_layer_choice=True)
    _, _, _, _, second = _route(commit_layer_choice=True)
    assert first.total_vias == second.total_vias
    assert first.total_length_mm == second.total_length_mm
    assert first.net_vias == second.net_vias


def test_other_layer_counts_lose_no_route_and_gain_no_vias():
    """The comparison on 3- and 4-layer boards, where the plane discipline still applies.

    Measured on these boards: 3L 6 -> 4 vias, 193.85 -> 197.37 mm (+1.82%); 4L 9 -> 6 vias,
    193.85 -> 197.60 mm (+1.94%). Each choice is no longer than the route it replaced, but the
    copper a net now uses changes where later nets route, so the board total can drift up. The
    assertion allows that drift and still refuses a lost connection or an extra via.
    """
    for layers in (3, 4):
        lengths = {}
        for choice in (False, True):
            board = make_synthetic_multilayer_board(layers=layers)
            stackup = stackup_for_layers(layers)
            rules = DesignRules(
                grid_step_mm=GRID_STEP_MM,
                allow_vias=True,
                max_ripup_iterations=8,
                prefer_gpu=False,
                commit_layer_choice=choice,
            )
            classify_nets(board, stackup, rules)
            tracks, vias, stats = OhmiesRouter(board, stackup, rules).route()
            lengths[choice] = stats
            assert stats.routed_connections == stats.total_connections == 6

        assert lengths[True].total_vias <= lengths[False].total_vias, (
            f"{layers}L gained vias: {lengths[False].total_vias} -> {lengths[True].total_vias}"
        )
        drift = lengths[True].total_length_mm - lengths[False].total_length_mm
        assert drift <= 0.03 * lengths[False].total_length_mm, (
            f"{layers}L length drifted {drift:+.2f} mm, over the 3% the measured boards needed"
        )
