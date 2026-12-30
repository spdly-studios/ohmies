# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""A bounded repair pass over the board's own DRC findings.

KiCad's DRC prints a report and the standards engine scores the board, but nothing repaired
anything: the engineer read the list and fixed it by hand. This module closes that loop for the
findings a tool can fix safely and says plainly which ones it cannot.

Two repairs ship here:

* **Minimum trace width.** A track narrower than its net's rule (or the fab floor) is widened to
  the width it should have been.
* **Clearance.** Two tracks of different nets closer than the rules allow: the shorter net is
  re-routed on its own with the clearance raised. That is the repair that needs the router to
  leave the rest of the board alone, which is what ``route_nets`` and ``reroute_nets`` are for.

Every repair is re-checked before it is kept. A repair that does not clear its violation is
reverted and reported as unfixed with the reason, so the pass never leaves a silent partial edit.
Repairs run for a bounded number of rounds and stop when a round changes nothing.

Not repaired here, and reported as such: return-path breaks (they need a reference plane the
board has to declare), silk over copper (that is the silkscreen pass's job), and anything whose
only fix would be to move a locked part.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .models import BoardModel, DesignRules, NetRule, Stackup, Track, Via

CLEARANCE_FLOOR_MM = 0.20
BUCKET_MM = 4.0


@dataclass
class DrcViolation:
    """One finding, with enough geometry to repair it and to show where it is."""

    kind: str  # "min_width" | "clearance"
    net_a: str
    net_b: str = ""
    x_mm: float = 0.0
    y_mm: float = 0.0
    measured_mm: float = 0.0
    required_mm: float = 0.0
    layer: str = ""
    message: str = ""

    def key(self) -> Tuple[str, str, str, int, int]:
        return (
            self.kind,
            self.net_a,
            self.net_b,
            int(round(self.x_mm * 100)),
            int(round(self.y_mm * 100)),
        )


@dataclass
class FixApplied:
    violation: DrcViolation
    action: str
    detail: str


@dataclass
class DrcFixReport:
    violations_before: List[DrcViolation] = field(default_factory=list)
    violations_after: List[DrcViolation] = field(default_factory=list)
    fixes: List[FixApplied] = field(default_factory=list)
    unfixed: List[Tuple[DrcViolation, str]] = field(default_factory=list)
    rounds: int = 0

    @property
    def clean(self) -> bool:
        return not self.violations_after

    def summary(self) -> str:
        if self.clean and not self.violations_before:
            return "DRC fix pass: board was already clean, nothing to repair."
        return (
            f"DRC fix pass: {len(self.violations_before)} finding(s), {len(self.fixes)} repaired, "
            f"{len(self.violations_after)} remaining after {self.rounds} round(s)."
        )


def _seg_seg_distance_mm(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]
) -> float:
    """Shortest distance between two line segments."""
    def point_seg(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = cross(c, d, a)
    d2 = cross(c, d, b)
    d3 = cross(a, b, c)
    d4 = cross(a, b, d)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return 0.0
    return min(
        point_seg(a[0], a[1], c[0], c[1], d[0], d[1]),
        point_seg(b[0], b[1], c[0], c[1], d[0], d[1]),
        point_seg(c[0], c[1], a[0], a[1], b[0], b[1]),
        point_seg(d[0], d[1], a[0], a[1], b[0], b[1]),
    )


def _required_clearance(board: BoardModel, rules: DesignRules, net_a: str, net_b: str) -> float:
    ra = board.net_rules.get(net_a)
    rb = board.net_rules.get(net_b)
    need = max(CLEARANCE_FLOOR_MM, rules.default_clearance_mm)
    if ra is not None:
        need = max(need, ra.clearance_mm)
    if rb is not None:
        need = max(need, rb.clearance_mm)
    return need


def _required_width(board: BoardModel, rules: DesignRules, net_name: str) -> float:
    rule = board.net_rules.get(net_name)
    need = rules.min_trace_width_mm
    if rule is not None:
        need = max(need, rule.trace_width_mm)
    return need


def check_board(board: BoardModel, rules: DesignRules) -> List[DrcViolation]:
    """Find the width and clearance violations this pass knows how to repair."""
    violations: List[DrcViolation] = []

    for tr in board.tracks:
        need = _required_width(board, rules, tr.net_name)
        if tr.width_mm + 1e-9 < need:
            violations.append(
                DrcViolation(
                    kind="min_width",
                    net_a=tr.net_name,
                    x_mm=round(0.5 * (tr.x1_mm + tr.x2_mm), 3),
                    y_mm=round(0.5 * (tr.y1_mm + tr.y2_mm), 3),
                    measured_mm=round(tr.width_mm, 4),
                    required_mm=round(need, 4),
                    layer=tr.layer,
                    message=f"{tr.net_name} track is {tr.width_mm:.3f} mm wide, needs {need:.3f} mm",
                )
            )

    buckets: Dict[Tuple[str, int, int], List[int]] = {}
    for idx, tr in enumerate(board.tracks):
        x_lo, x_hi = sorted((tr.x1_mm, tr.x2_mm))
        y_lo, y_hi = sorted((tr.y1_mm, tr.y2_mm))
        for bx in range(int(math.floor(x_lo / BUCKET_MM)), int(math.floor(x_hi / BUCKET_MM)) + 1):
            for by in range(int(math.floor(y_lo / BUCKET_MM)), int(math.floor(y_hi / BUCKET_MM)) + 1):
                buckets.setdefault((tr.layer, bx, by), []).append(idx)

    seen: set = set()
    for members in buckets.values():
        for i_pos, i in enumerate(members):
            a = board.tracks[i]
            for j in members[i_pos + 1 :]:
                if i == j:
                    continue
                b = board.tracks[j]
                if a.layer != b.layer or a.net_name == b.net_name:
                    continue
                pair = (min(i, j), max(i, j))
                if pair in seen:
                    continue
                seen.add(pair)
                dist = _seg_seg_distance_mm(
                    (a.x1_mm, a.y1_mm), (a.x2_mm, a.y2_mm), (b.x1_mm, b.y1_mm), (b.x2_mm, b.y2_mm)
                )
                gap = dist - 0.5 * (a.width_mm + b.width_mm)
                need = _required_clearance(board, rules, a.net_name, b.net_name)
                if gap + 1e-6 < need:
                    violations.append(
                        DrcViolation(
                            kind="clearance",
                            net_a=a.net_name,
                            net_b=b.net_name,
                            x_mm=round(0.5 * (a.x1_mm + a.x2_mm), 3),
                            y_mm=round(0.5 * (a.y1_mm + a.y2_mm), 3),
                            measured_mm=round(max(0.0, gap), 4),
                            required_mm=round(need, 4),
                            layer=a.layer,
                            message=(
                                f"{a.net_name} and {b.net_name} are {max(0.0, gap):.3f} mm apart on "
                                f"{a.layer}, need {need:.3f} mm"
                            ),
                        )
                    )
    return violations


def _net_length(board: BoardModel, net_name: str) -> float:
    return sum(t.length_mm for t in board.tracks if t.net_name == net_name)


def _reroute_net(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    net_name: str,
    clearance_mm: float,
) -> Optional[Tuple[List[Track], List[Via]]]:
    """Re-route one net with a raised clearance, on a copy of the board.

    Returns the new tracks and vias, or None when the net cannot be routed that way.
    """
    from .router import OhmiesRouter  # local import keeps module import cheap

    trial = copy.deepcopy(board)
    rule = trial.net_rules.get(net_name) or NetRule(net_name=net_name)
    rule.clearance_mm = max(rule.clearance_mm, clearance_mm)
    trial.net_rules[net_name] = rule
    trial_rules = copy.deepcopy(rules)
    trial_rules.default_clearance_mm = max(trial_rules.default_clearance_mm, clearance_mm)
    trial_rules.max_ripup_iterations = min(trial_rules.max_ripup_iterations, 6)

    router = OhmiesRouter(
        trial,
        stackup,
        trial_rules,
        preserve_existing_copper=True,
        reroute_nets=[net_name],
        route_nets=[net_name],
    )
    tracks, vias, stats = router.route()
    if stats.total_connections == 0 or stats.routed_connections < stats.total_connections:
        return None
    new_tracks = [t for t in tracks if t.net_name == net_name]
    new_vias = [v for v in vias if v.net_name == net_name]
    if not new_tracks:
        return None
    return new_tracks, new_vias


def fix_board(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    max_rounds: int = 3,
    repair_clearance: bool = True,
) -> DrcFixReport:
    """Repair what can be repaired, in place, and report the rest.

    Repairs run in rounds. Within a round every width violation is widened, then every clearance
    violation is attacked by re-routing the shorter of the two nets. Each repair is checked before
    it is kept; one that does not help is reverted and listed as unfixed.
    """
    report = DrcFixReport()
    report.violations_before = check_board(board, rules)
    if not report.violations_before:
        return report

    for round_index in range(max(1, max_rounds)):
        current = check_board(board, rules)
        if not current:
            break
        report.rounds = round_index + 1
        progressed = False

        for violation in [v for v in current if v.kind == "min_width"]:
            target = None
            for tr in board.tracks:
                if (
                    tr.net_name == violation.net_a
                    and tr.layer == violation.layer
                    and abs(0.5 * (tr.x1_mm + tr.x2_mm) - violation.x_mm) < 1e-3
                    and abs(0.5 * (tr.y1_mm + tr.y2_mm) - violation.y_mm) < 1e-3
                ):
                    target = tr
                    break
            if target is None:
                report.unfixed.append((violation, "the track moved between the check and the repair"))
                continue
            old_width = target.width_mm
            old_clearance_count = len([v for v in current if v.kind == "clearance"])
            target.width_mm = violation.required_mm
            after = check_board(board, rules)
            new_clearance_count = len([v for v in after if v.kind == "clearance"])
            still_narrow = any(
                v.kind == "min_width" and v.key() == violation.key() for v in after
            )
            if still_narrow or new_clearance_count > old_clearance_count:
                target.width_mm = old_width
                report.unfixed.append(
                    (
                        violation,
                        "widening it would break a clearance rule",
                    )
                )
                continue
            report.fixes.append(
                FixApplied(
                    violation,
                    "widen_track",
                    f"{target.net_name} on {target.layer} widened {old_width:.3f} -> {violation.required_mm:.3f} mm",
                )
            )
            progressed = True

        if repair_clearance:
            for violation in [v for v in check_board(board, rules) if v.kind == "clearance"]:
                len_a = _net_length(board, violation.net_a)
                len_b = _net_length(board, violation.net_b)
                target_net = violation.net_a if len_a <= len_b else violation.net_b
                needed = violation.required_mm + 0.05
                result = _reroute_net(board, stackup, rules, target_net, needed)
                if result is None:
                    report.unfixed.append(
                        (violation, f"{target_net} could not be re-routed at {needed:.2f} mm clearance")
                    )
                    continue
                new_tracks, new_vias = result
                old_tracks = [t for t in board.tracks if t.net_name == target_net]
                old_vias = [v for v in board.vias if v.net_name == target_net]
                board.tracks = [t for t in board.tracks if t.net_name != target_net] + new_tracks
                board.vias = [v for v in board.vias if v.net_name != target_net] + new_vias
                after = check_board(board, rules)
                if any(v.kind == "clearance" and v.key() == violation.key() for v in after):
                    board.tracks = [t for t in board.tracks if t.net_name != target_net] + old_tracks
                    board.vias = [v for v in board.vias if v.net_name != target_net] + old_vias
                    report.unfixed.append(
                        (
                            violation,
                            f"re-routing {target_net} did not clear it",
                        )
                    )
                    continue
                report.fixes.append(
                    FixApplied(
                        violation,
                        "reroute_net",
                        f"{target_net} re-routed at {needed:.2f} mm clearance ({len(new_tracks)} segment(s))",
                    )
                )
                progressed = True

        if not progressed:
            break

    report.violations_after = check_board(board, rules)
    fixed_keys = {f.violation.key() for f in report.fixes}
    reported = {v.key() for v, _ in report.unfixed}
    for violation in report.violations_after:
        if violation.key() not in fixed_keys and violation.key() not in reported:
            report.unfixed.append((violation, "still present after the repair budget was spent"))
    return report


def format_drc_fix_text(report: DrcFixReport) -> str:
    lines = [report.summary(), "=" * 78]
    if report.violations_before:
        lines.append("  Before:")
        for v in report.violations_before:
            lines.append(f"    - {v.message} at ({v.x_mm:.2f}, {v.y_mm:.2f})")
    if report.fixes:
        lines.append("  Repaired:")
        for f in report.fixes:
            lines.append(f"    - {f.detail}")
    if report.unfixed:
        lines.append("  Not repaired:")
        for v, reason in report.unfixed:
            lines.append(f"    - {v.message}: {reason}")
    if report.clean:
        lines.append("  Result: no findings left.")
    return "\n".join(lines)
