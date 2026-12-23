"""Automatic net role classification, power sizing, and impedance assignment."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .impedance import recommended_width_for_stackup
from .models import BoardModel, DesignRules, NetRole, NetRule, Stackup, TraceTopology
from .power import ipc2221_trace_width_mm

_GROUND_RE = re.compile(r"^(gnd|agnd|dgnd|pgnd|vss|avss|dvss|gnd\d*|0v|earth|shield)$", re.IGNORECASE)
_POWER_RE = re.compile(
    r"(^|/|[-_(])(vcc|vdd|avdd|dvdd|vin|vbat|vbus|vsys|vref|pwr|power|3v3|3\.3v|5v|5\.0v|1v8|1\.8v|2v5|12v|24v|\+3v3|\+5v|\+12v|\+24v|\+3\.3v|\+1\.8v|\+vcc|\+vdd|v_\w+)(\d*|[_)-]|$)",
    re.IGNORECASE,
)
_DIFF_POS_RE = re.compile(r"^(.+?)(_?d\+|_?p|\+|_pos)$", re.IGNORECASE)
_DIFF_NEG_RE = re.compile(r"^(.+?)(_?d-|_?n|-|_neg)$", re.IGNORECASE)
_USB_RE = re.compile(r"usb|d\+|d-", re.IGNORECASE)
_RF_CLK_RE = re.compile(r"(^|_|-|/)(rf|ant|antenna|clk|clock|sck|sclk|xtal|osc|mclk|bclk|hse|50r|50ohm)(_|-|\d|$)", re.IGNORECASE)
_BUS_RE = re.compile(r"(^|_|-|/)(spi|mosi|miso|i2s|sdio|qspi|data|addr|d\d|dq\d|bus|tx|rx|sda|scl)", re.IGNORECASE)


def _guess_voltage_and_current(net_name: str) -> Tuple[float, float]:
    n = net_name.upper()
    if "24V" in n:
        return 24.0, 1.5
    if "12V" in n:
        return 12.0, 1.5
    if "VBAT" in n or "VIN" in n or "VBUS" in n:
        return 5.0, 1.5
    if "5V" in n or "5.0V" in n:
        return 5.0, 1.0
    if "3V3" in n or "3.3V" in n or "VCC" in n or "VDD" in n:
        return 3.3, 0.8
    if "1V8" in n or "1.8V" in n:
        return 1.8, 0.4
    if "GND" in n or "VSS" in n:
        return 0.0, 1.2
    return 3.3, 0.5


def detect_diff_pairs(net_names: List[str]) -> Dict[str, str]:
    """Return bidirectional mapping net_a -> net_b for detected differential pairs."""
    name_set = {n for n in net_names if n}
    lookup_lower = {n.lower(): n for n in name_set}
    pairs: Dict[str, str] = {}

    for name in sorted(name_set):
        if name in pairs:
            continue
        m = _DIFF_POS_RE.match(name)
        if not m:
            continue
        stem, suffix = m.group(1), m.group(2)
        if not stem or stem.lower() in {"v", "vcc", "vdd", "pwr"}:
            continue
        # Only pair realistic diff-signal stems
        candidates = []
        sl = suffix.lower()
        if sl.endswith("+"):
            candidates.append(stem + suffix[:-1] + "-")
        elif sl.endswith("_pos"):
            candidates.append(stem + "_NEG")
            candidates.append(stem + "_neg")
        elif sl.endswith("_p"):
            candidates.append(stem + "_N")
            candidates.append(stem + "_n")
        elif sl.endswith("p"):
            candidates.append(stem + "N")
            candidates.append(stem + "n")

        for cand in candidates:
            actual = lookup_lower.get(cand.lower())
            if actual and actual != name and actual not in pairs:
                pairs[name] = actual
                pairs[actual] = name
                break
    return pairs


def classify_nets(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    preserve_existing: bool = False,
) -> Dict[str, NetRule]:
    """Classify all routable nets and compute proper trace widths, clearances, and impedances."""
    routable = board.routable_nets()
    diff_pairs = detect_diff_pairs(routable)
    result: Dict[str, NetRule] = {}

    # Choose default reference signal layer
    sig_layer_idx = 0
    cu_thick = stackup.layers[sig_layer_idx].thickness_mm

    for net_name in sorted(routable):
        if preserve_existing and net_name in board.net_rules:
            result[net_name] = board.net_rules[net_name]
            continue

        clean = net_name.lstrip("/")
        if net_name in diff_pairs:
            partner = diff_pairs[net_name]
            target_zdiff = 90.0 if _USB_RE.search(net_name) else 100.0
            imp = recommended_width_for_stackup(
                stackup,
                sig_layer_idx,
                target_z_ohm=target_zdiff,
                is_differential=True,
                gap_mm=rules.diff_gap_mm,
                min_width_mm=rules.min_trace_width_mm,
                max_width_mm=0.80,
            )
            stem = re.sub(r"(_?d[+-]|_?[pn]|[+-]|_pos|_neg)$", "", clean, flags=re.IGNORECASE)
            result[net_name] = NetRule(
                net_name=net_name,
                role=NetRole.DIFF_PAIR,
                trace_width_mm=round(max(rules.min_trace_width_mm, imp.width_mm), 3),
                clearance_mm=max(rules.default_clearance_mm, rules.diff_gap_mm),
                current_a=0.05,
                voltage_v=3.3,
                target_z0_ohm=target_zdiff / 2.0,
                target_zdiff_ohm=target_zdiff,
                achieved_z0_ohm=round(imp.z0_ohm, 2),
                diff_partner=partner,
                diff_gap_mm=rules.diff_gap_mm,
                match_group=f"DIFF_{stem.upper()}",
                topology=TraceTopology(imp.topology),
                priority=10,
            )
        elif _GROUND_RE.match(clean):
            _, current_a = _guess_voltage_and_current(clean)
            width = ipc2221_trace_width_mm(
                current_a=current_a,
                temp_rise_c=rules.temp_rise_c,
                copper_thickness_mm=cu_thick,
                min_width_mm=max(rules.default_power_width_mm, 0.55),
                max_width_mm=1.20,
            )
            result[net_name] = NetRule(
                net_name=net_name,
                role=NetRole.GROUND,
                trace_width_mm=width,
                clearance_mm=max(rules.default_clearance_mm, 0.22),
                current_a=current_a,
                voltage_v=0.0,
                priority=18,
            )
        elif _POWER_RE.search(clean):
            voltage_v, current_a = _guess_voltage_and_current(clean)
            width = ipc2221_trace_width_mm(
                current_a=current_a,
                temp_rise_c=rules.temp_rise_c,
                copper_thickness_mm=cu_thick,
                min_width_mm=max(rules.default_power_width_mm, 0.45),
                max_width_mm=1.60,
            )
            result[net_name] = NetRule(
                net_name=net_name,
                role=NetRole.POWER,
                trace_width_mm=width,
                clearance_mm=max(rules.default_clearance_mm, 0.22),
                current_a=current_a,
                voltage_v=voltage_v,
                priority=15,
            )
        elif _RF_CLK_RE.search(clean):
            target_z0 = 50.0
            imp = recommended_width_for_stackup(
                stackup,
                sig_layer_idx,
                target_z_ohm=target_z0,
                is_differential=False,
                gap_mm=rules.cpwg_gap_mm,
                min_width_mm=rules.min_trace_width_mm,
                max_width_mm=0.90,
            )
            role = NetRole.CLOCK if re.search(r"clk|clock|sck|sclk|xtal|osc", clean, re.IGNORECASE) else NetRole.IMPEDANCE
            result[net_name] = NetRule(
                net_name=net_name,
                role=role,
                trace_width_mm=round(max(rules.min_trace_width_mm, imp.width_mm), 3),
                clearance_mm=max(rules.default_clearance_mm, rules.cpwg_gap_mm),
                current_a=0.05,
                voltage_v=3.3,
                target_z0_ohm=target_z0,
                achieved_z0_ohm=round(imp.z0_ohm, 2),
                topology=TraceTopology(imp.topology),
                priority=20,
            )
        else:
            match_group = None
            if re.search(r"^(spi|qspi|dq|bus|d)_?\d|mosi|miso|data\d", clean, re.IGNORECASE):
                match_group = "BUS_MATCH"
            result[net_name] = NetRule(
                net_name=net_name,
                role=NetRole.SIGNAL,
                trace_width_mm=rules.default_signal_width_mm,
                clearance_mm=rules.default_clearance_mm,
                current_a=0.05,
                voltage_v=3.3,
                match_group=match_group,
                priority=50,
            )

    board.net_rules = result
    return result


def recalculate_rule_widths(
    net_rules: Dict[str, NetRule],
    stackup: Stackup,
    rules: DesignRules,
) -> Dict[str, NetRule]:
    """Recompute trace widths for all rules after stackup or current/Z0 edits."""
    cu_thick = stackup.layers[0].thickness_mm
    for rule in net_rules.values():
        if rule.role in (NetRole.POWER, NetRole.GROUND):
            min_w = max(rules.default_power_width_mm, 0.45)
            rule.trace_width_mm = ipc2221_trace_width_mm(
                current_a=max(0.1, rule.current_a),
                temp_rise_c=rules.temp_rise_c,
                copper_thickness_mm=cu_thick,
                min_width_mm=min_w,
                max_width_mm=2.5,
            )
            rule.achieved_z0_ohm = None
        elif rule.role == NetRole.DIFF_PAIR and rule.target_zdiff_ohm:
            imp = recommended_width_for_stackup(
                stackup,
                0,
                target_z_ohm=rule.target_zdiff_ohm,
                is_differential=True,
                gap_mm=rule.diff_gap_mm,
                min_width_mm=rules.min_trace_width_mm,
                max_width_mm=1.2,
            )
            rule.trace_width_mm = round(max(rules.min_trace_width_mm, imp.width_mm), 3)
            rule.achieved_z0_ohm = round(imp.z0_ohm, 2)
            rule.topology = TraceTopology(imp.topology)
        elif rule.target_z0_ohm:
            imp = recommended_width_for_stackup(
                stackup,
                0,
                target_z_ohm=rule.target_z0_ohm,
                is_differential=False,
                gap_mm=rules.cpwg_gap_mm,
                min_width_mm=rules.min_trace_width_mm,
                max_width_mm=1.2,
            )
            rule.trace_width_mm = round(max(rules.min_trace_width_mm, imp.width_mm), 3)
            rule.achieved_z0_ohm = round(imp.z0_ohm, 2)
            rule.topology = TraceTopology(imp.topology)
    return net_rules
