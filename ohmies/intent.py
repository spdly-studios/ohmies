# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""A per-project intent file: the decisions Ohmies cannot infer.

Everything the tool does today is inferred from net names and board measurements, and the
only settings it keeps are global design rules. That is fine for a first pass and wrong for a
board someone has actually designed: a connector belongs on the left edge because the enclosure
says so, a 0.2 mm trace is a deliberate 50 ohm line, and a patch antenna area must stay empty.

This module reads a small JSON file that sits beside the board, checks it against the board,
and applies it: net widths, clearances and pairing, keepouts, fixed parts, and which nets this
run is allowed to touch.

The file is deliberately small and strict. An unknown key is an error, not a shrug: a silently
ignored ``reroute_net`` (singular) would leave the engineer believing the net was re-routed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import BoardModel, KeepoutZone, NetRule

INTENT_FILENAME = "ohmies.intent.json"
SCHEMA_VERSION = 1

_TOP_KEYS = {
    "schema",
    "note",
    "layers",
    "grid_step_mm",
    "route_nets",
    "reroute_nets",
    "nets",
    "keepouts",
    "place",
}
_NET_KEYS = {
    "width_mm",
    "clearance_mm",
    "priority",
    "max_vias",
    "layers",
    "diff_partner",
    "diff_gap_mm",
    "match_group",
    "current_a",
}
_KEEPOUT_KEYS = {"name", "points_mm", "layers", "tracks", "vias", "pads", "pour", "footprints"}
_PLACE_KEYS = {"x_mm", "y_mm", "rotation_deg", "lock", "edge"}


class IntentError(ValueError):
    """Raised when the intent file cannot be read, or does not fit the board."""


@dataclass
class NetIntent:
    name: str
    width_mm: Optional[float] = None
    clearance_mm: Optional[float] = None
    priority: Optional[int] = None
    max_vias: Optional[int] = None
    current_a: Optional[float] = None
    layers: List[str] = field(default_factory=list)
    diff_partner: Optional[str] = None
    diff_gap_mm: Optional[float] = None
    match_group: Optional[str] = None


@dataclass
class KeepoutIntent:
    name: str
    points_mm: List[Tuple[float, float]]
    layers: List[str] = field(default_factory=lambda: ["*.Cu"])
    no_tracks: bool = True
    no_vias: bool = True
    no_pads: bool = True
    no_copper_pour: bool = True
    no_footprints: bool = True


@dataclass
class PlaceIntent:
    ref: str
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    rotation_deg: Optional[float] = None
    lock: bool = True
    edge: Optional[str] = None


@dataclass
class BoardIntent:
    path: Optional[Path] = None
    schema: int = SCHEMA_VERSION
    layers: Optional[int] = None
    grid_step_mm: Optional[float] = None
    route_nets: Optional[List[str]] = None
    reroute_nets: List[str] = field(default_factory=list)
    nets: Dict[str, NetIntent] = field(default_factory=dict)
    keepouts: List[KeepoutIntent] = field(default_factory=list)
    place: Dict[str, PlaceIntent] = field(default_factory=dict)


def _as_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IntentError(f"{where} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise IntentError(f"{where} must be a finite number, got {value!r}")
    return float(value)


def _as_positive(value: Any, where: str) -> float:
    num = _as_number(value, where)
    if num <= 0.0:
        raise IntentError(f"{where} must be greater than zero, got {value!r}")
    return num


def _as_string_list(value: Any, where: str) -> List[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise IntentError(f"{where} must be a list of non-empty strings, got {value!r}")
    return list(value)


def _reject_unknown(obj: Dict[str, Any], allowed: Sequence[str], where: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        hint = ""
        near = [k for k in allowed if any(u.lower().startswith(k[:4]) or k.startswith(u[:4]) for u in unknown)]
        if near:
            hint = f" Did you mean {', '.join(sorted(near))}?"
        raise IntentError(f"{where} has unknown key(s): {', '.join(unknown)}.{hint}")


def parse_intent(data: Any, path: Optional[Path] = None) -> BoardIntent:
    """Validate parsed JSON into a :class:`BoardIntent`."""
    if not isinstance(data, dict):
        raise IntentError("the intent file must hold a JSON object")
    _reject_unknown(data, _TOP_KEYS, "intent file")

    intent = BoardIntent(path=path)
    schema = data.get("schema", SCHEMA_VERSION)
    if schema != SCHEMA_VERSION:
        raise IntentError(
            f"schema {schema!r} is not supported; this build reads schema {SCHEMA_VERSION}"
        )
    intent.schema = SCHEMA_VERSION

    if "layers" in data:
        layers = data["layers"]
        if isinstance(layers, bool) or not isinstance(layers, int) or not 1 <= layers <= 4:
            raise IntentError(f"layers must be 1, 2, 3 or 4, got {layers!r}")
        intent.layers = layers
    if "grid_step_mm" in data:
        intent.grid_step_mm = _as_positive(data["grid_step_mm"], "grid_step_mm")
    if "route_nets" in data:
        intent.route_nets = _as_string_list(data["route_nets"], "route_nets")
    if "reroute_nets" in data:
        intent.reroute_nets = _as_string_list(data["reroute_nets"], "reroute_nets")

    nets = data.get("nets", {})
    if not isinstance(nets, dict):
        raise IntentError("nets must be an object keyed by net name")
    for net_name, spec in nets.items():
        if not isinstance(spec, dict):
            raise IntentError(f"nets[{net_name!r}] must be an object")
        _reject_unknown(spec, _NET_KEYS, f"nets[{net_name!r}]")
        ni = NetIntent(name=net_name)
        if "width_mm" in spec:
            ni.width_mm = _as_positive(spec["width_mm"], f"nets[{net_name!r}].width_mm")
        if "clearance_mm" in spec:
            ni.clearance_mm = _as_positive(spec["clearance_mm"], f"nets[{net_name!r}].clearance_mm")
        if "priority" in spec:
            ni.priority = int(_as_number(spec["priority"], f"nets[{net_name!r}].priority"))
        if "max_vias" in spec:
            ni.max_vias = int(_as_number(spec["max_vias"], f"nets[{net_name!r}].max_vias"))
        if "current_a" in spec:
            ni.current_a = _as_positive(spec["current_a"], f"nets[{net_name!r}].current_a")
        if "layers" in spec:
            ni.layers = _as_string_list(spec["layers"], f"nets[{net_name!r}].layers")
        if "diff_partner" in spec:
            partner = spec["diff_partner"]
            if not isinstance(partner, str) or not partner:
                raise IntentError(f"nets[{net_name!r}].diff_partner must be a net name")
            ni.diff_partner = partner
        if "diff_gap_mm" in spec:
            ni.diff_gap_mm = _as_positive(spec["diff_gap_mm"], f"nets[{net_name!r}].diff_gap_mm")
        if "match_group" in spec:
            group = spec["match_group"]
            if not isinstance(group, str) or not group:
                raise IntentError(f"nets[{net_name!r}].match_group must be a non-empty string")
            ni.match_group = group
        intent.nets[net_name] = ni

    keepouts = data.get("keepouts", [])
    if not isinstance(keepouts, list):
        raise IntentError("keepouts must be a list")
    for i, ko in enumerate(keepouts):
        if not isinstance(ko, dict):
            raise IntentError(f"keepouts[{i}] must be an object")
        _reject_unknown(ko, _KEEPOUT_KEYS, f"keepouts[{i}]")
        points = ko.get("points_mm")
        if not isinstance(points, list) or len(points) < 3:
            raise IntentError(f"keepouts[{i}].points_mm needs at least three [x, y] pairs")
        clean_points: List[Tuple[float, float]] = []
        for j, pt in enumerate(points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise IntentError(f"keepouts[{i}].points_mm[{j}] must be an [x, y] pair")
            clean_points.append(
                (
                    _as_number(pt[0], f"keepouts[{i}].points_mm[{j}][0]"),
                    _as_number(pt[1], f"keepouts[{i}].points_mm[{j}][1]"),
                )
            )
        intent.keepouts.append(
            KeepoutIntent(
                name=str(ko.get("name") or f"intent_keepout_{i + 1}"),
                points_mm=clean_points,
                layers=_as_string_list(ko["layers"], f"keepouts[{i}].layers") if "layers" in ko else ["*.Cu"],
                no_tracks=bool(ko.get("tracks", True)),
                no_vias=bool(ko.get("vias", True)),
                no_pads=bool(ko.get("pads", True)),
                no_copper_pour=bool(ko.get("pour", True)),
                no_footprints=bool(ko.get("footprints", True)),
            )
        )

    place = data.get("place", {})
    if not isinstance(place, dict):
        raise IntentError("place must be an object keyed by footprint reference")
    for ref, spec in place.items():
        if not isinstance(spec, dict):
            raise IntentError(f"place[{ref!r}] must be an object")
        _reject_unknown(spec, _PLACE_KEYS, f"place[{ref!r}]")
        pi = PlaceIntent(ref=ref, lock=bool(spec.get("lock", True)))
        if "x_mm" in spec:
            pi.x_mm = _as_number(spec["x_mm"], f"place[{ref!r}].x_mm")
        if "y_mm" in spec:
            pi.y_mm = _as_number(spec["y_mm"], f"place[{ref!r}].y_mm")
        if "rotation_deg" in spec:
            pi.rotation_deg = _as_number(spec["rotation_deg"], f"place[{ref!r}].rotation_deg")
        if "edge" in spec:
            edge = spec["edge"]
            if edge not in ("left", "right", "top", "bottom"):
                raise IntentError(
                    f"place[{ref!r}].edge must be left, right, top or bottom, got {edge!r}"
                )
            pi.edge = edge
        if pi.edge is None and pi.x_mm is None and pi.y_mm is None and pi.rotation_deg is None:
            raise IntentError(
                f"place[{ref!r}] says nothing to do: give x_mm/y_mm, rotation_deg or edge"
            )
        intent.place[ref] = pi

    return intent


def load_intent(path: Path) -> BoardIntent:
    """Read and validate an intent file."""
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise IntentError(f"cannot read {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IntentError(f"{path} is not valid JSON: {exc}") from exc
    return parse_intent(data, path=path)


def find_intent(board_path: Path) -> Optional[Path]:
    """Return the intent file that belongs to a board, if one is there.

    ``ohmies.intent.json`` beside the board applies to every board in that folder;
    ``<board stem>.ohmies.intent.json`` applies to that one board and wins.
    """
    board_path = Path(board_path)
    specific = board_path.with_name(f"{board_path.stem}.ohmies.intent.json")
    if specific.is_file():
        return specific
    shared = board_path.parent / INTENT_FILENAME
    if shared.is_file():
        return shared
    return None


def _closest(name: str, candidates: Sequence[str]) -> Optional[str]:
    best: Optional[str] = None
    best_score = 0.0
    low = name.lower()
    for cand in candidates:
        cl = cand.lower()
        if cl == low:
            return cand
        common = len(set(low) & set(cl))
        score = common / max(1, len(set(low) | set(cl)))
        if score > best_score:
            best_score, best = score, cand
    return best if best_score >= 0.5 else None


def apply_intent(board: BoardModel, intent: BoardIntent) -> List[str]:
    """Apply a validated intent to a loaded board, returning what was changed."""
    notes: List[str] = []
    board_nets = set(board.routable_nets()) | {p.net_name for p in board.pads if p.net_name}

    for net_name, ni in intent.nets.items():
        if net_name not in board_nets:
            near = _closest(net_name, sorted(board_nets))
            hint = f" Closest net on the board: {near}." if near else ""
            raise IntentError(f"nets[{net_name!r}] is not on this board.{hint}")
        rule = board.net_rules.get(net_name) or NetRule(net_name=net_name)
        changed: List[str] = []
        if ni.width_mm is not None:
            rule.trace_width_mm = ni.width_mm
            changed.append(f"width {ni.width_mm} mm")
        if ni.clearance_mm is not None:
            rule.clearance_mm = ni.clearance_mm
            changed.append(f"clearance {ni.clearance_mm} mm")
        if ni.priority is not None:
            rule.priority = ni.priority
            changed.append(f"priority {ni.priority}")
        if ni.max_vias is not None:
            rule.max_vias = ni.max_vias
            changed.append(f"max {ni.max_vias} via(s)")
        if ni.current_a is not None:
            rule.current_a = ni.current_a
            changed.append(f"{ni.current_a} A")
        if ni.layers:
            rule.preferred_layers = list(ni.layers)
            changed.append(f"layers {', '.join(ni.layers)}")
        if ni.diff_partner is not None:
            if ni.diff_partner not in board_nets:
                raise IntentError(
                    f"nets[{net_name!r}].diff_partner {ni.diff_partner!r} is not on this board"
                )
            rule.diff_partner = ni.diff_partner
            changed.append(f"diff pair with {ni.diff_partner}")
        if ni.diff_gap_mm is not None:
            rule.diff_gap_mm = ni.diff_gap_mm
            changed.append(f"gap {ni.diff_gap_mm} mm")
        if ni.match_group is not None:
            rule.match_group = ni.match_group
            changed.append(f"match group {ni.match_group}")
        board.net_rules[net_name] = rule
        notes.append(f"net {net_name}: " + (", ".join(changed) if changed else "unchanged"))

    for ko in intent.keepouts:
        board.keepouts.append(
            KeepoutZone(
                name=ko.name,
                layers=list(ko.layers),
                points_mm=list(ko.points_mm),
                no_tracks=ko.no_tracks,
                no_vias=ko.no_vias,
                no_pads=ko.no_pads,
                no_copper_pour=ko.no_copper_pour,
                no_footprints=ko.no_footprints,
            )
        )
        notes.append(f"keepout {ko.name}: {len(ko.points_mm)} points, layers {', '.join(ko.layers)}")

    by_ref = {f.ref: f for f in board.footprints}
    for ref, pi in intent.place.items():
        fp = by_ref.get(ref)
        if fp is None:
            near = _closest(ref, sorted(by_ref))
            hint = f" Closest footprint: {near}." if near else ""
            raise IntentError(f"place[{ref!r}] is not a footprint on this board.{hint}")
        old_x, old_y = fp.x_mm, fp.y_mm
        if pi.edge is not None and (pi.x_mm is None or pi.y_mm is None):
            x0, y0, x1, y1 = board.bounds()
            cx, cy = fp.bbox_center()
            if pi.edge == "left":
                pi.x_mm = pi.x_mm if pi.x_mm is not None else old_x + ((x0 + 0.5) - cx)
            elif pi.edge == "right":
                pi.x_mm = pi.x_mm if pi.x_mm is not None else old_x + ((x1 - 0.5) - cx)
            elif pi.edge == "top":
                pi.y_mm = pi.y_mm if pi.y_mm is not None else old_y + ((y0 + 0.5) - cy)
            else:
                pi.y_mm = pi.y_mm if pi.y_mm is not None else old_y + ((y1 - 0.5) - cy)
        dx = 0.0 if pi.x_mm is None else pi.x_mm - old_x
        dy = 0.0 if pi.y_mm is None else pi.y_mm - old_y
        if dx or dy:
            for idx in fp.pad_indices:
                pad = board.pads[idx]
                pad.x_mm = round(pad.x_mm + dx, 4)
                pad.y_mm = round(pad.y_mm + dy, 4)
            fp.x_mm = round(old_x + dx, 4)
            fp.y_mm = round(old_y + dy, 4)
        if pi.rotation_deg is not None:
            fp.angle_deg = pi.rotation_deg
        fp.locked = pi.lock
        notes.append(
            f"place {ref}: ({fp.x_mm:.2f}, {fp.y_mm:.2f}) at {fp.angle_deg:g} deg"
            + (", locked" if fp.locked else "")
        )

    return notes


def describe_intent(intent: BoardIntent) -> str:
    """One-paragraph summary for the CLI."""
    parts = [f"schema {intent.schema}"]
    if intent.layers:
        parts.append(f"{intent.layers} layer(s)")
    if intent.grid_step_mm:
        parts.append(f"grid {intent.grid_step_mm} mm")
    if intent.route_nets is not None:
        parts.append(f"route only {', '.join(intent.route_nets) or 'nothing'}")
    if intent.reroute_nets:
        parts.append(f"re-route {', '.join(intent.reroute_nets)}")
    parts.append(f"{len(intent.nets)} net(s), {len(intent.keepouts)} keepout(s), {len(intent.place)} placed part(s)")
    return "; ".join(parts)
