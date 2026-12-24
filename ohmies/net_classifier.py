# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Intelligent automatic wire/trace classifier using PCB engineering rules.

Identifies every net's exact wire profile automatically from:
1. Net name semantics (power rails, KiCad auto-names like `Net-(J1-Vcc)`, diff pairs,
   RF, clocks, switching nodes, analog/sensor outputs, I2C, SPI/buses, control/IO).
2. Circuit topology & footprint context (fanout count, decoupling caps, connectors,
   ICs, crystals, inductors/switching regulators, pin counts).
No manual user configuration required.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from .design_rules_db import WIRE_PROFILES, WireProfile, get_wire_profile
from .impedance import recommended_width_for_stackup
from .models import BoardModel, DesignRules, NetRole, NetRule, Stackup, TraceTopology
from .power import ipc2221_trace_width_mm

# Name pattern matchers
_GROUND_RE = re.compile(r"(^|/|[-_(])(gnd|agnd|dgnd|pgnd|vss|avss|dvss|gnd\d*|0v|earth|shield)([_)-]|$)", re.IGNORECASE)
_PWR_HIGH_RE = re.compile(r"(^|/|[-_(])(vin|vbat|vbus|vsys|12v|24v|48v|v_in|v_bat|v_mot|vmot|vdd_hv|\+12v|\+24v|dc_in|pwr_in)([_)-]|\d|$)", re.IGNORECASE)
_PWR_LOGIC_RE = re.compile(r"(^|/|[-_(])(vcc|vdd|avdd|dvdd|vref_pwr|pwr|power|3v3|3\.3v|5v|5\.0v|1v8|1\.8v|2v5|2\.5v|\+3v3|\+5v|\+3\.3v|\+1\.8v|\+vcc|\+vdd|v_\w+)(\d*|[_)-]|$)", re.IGNORECASE)
_SWITCHING_RE = re.compile(r"(^|/|[-_(])(sw|lx|bst|boot|ph|phase|pwm|drv|gate|motor|coil|relay|ind)([_)-]|\d|$)", re.IGNORECASE)
_DIFF_POS_RE = re.compile(r"^(.+?)(_?d\+|_?p|\+|_pos)$", re.IGNORECASE)
_USB_RE = re.compile(r"usb|d\+|d-", re.IGNORECASE)
_CAN_485_RE = re.compile(r"can|485|rs485", re.IGNORECASE)
_RF_RE = re.compile(r"(^|_|-|/)(rf|ant|antenna|50r|50ohm|u\.fl|sma|coax|lora|ble|wifi)(_|-|\d|$)", re.IGNORECASE)
_CLK_RE = re.compile(r"(^|_|-|/)(clk|clock|sck|sclk|xtal|osc|mclk|bclk|lrclk|hse|lse|xin|xout)(_|-|\d|$)", re.IGNORECASE)
_I2C_RE = re.compile(r"(^|_|-|/)(sda|scl|i2c)(_|-|\d|$)", re.IGNORECASE)
_ANALOG_RE = re.compile(r"(^|_|-|/)(adc|ain|aout|dac|vref|sense|vsense|isense|mic|aud|audio|temp|ntc|therm|lmout|vibout|cout|dhtout|dqout|analog|ana)(_|-|\d|$)", re.IGNORECASE)
_ANALOG_CAMEL_RE = re.compile(r"(Out|Sense|Ref|Adc|Ain|Dac|Temp|Vib|Mic|Aud|Dht|Dq|Lm)$")
_BUS_RE = re.compile(r"(^|_|-|/)(spi|mosi|miso|i2s|sdio|qspi|data|addr|dq\d|d\d|bus|cmd)(_|-|\d|$)", re.IGNORECASE)


def _guess_voltage_and_current(net_name: str, pad_count: int, profile_code: str) -> Tuple[float, float]:
    n = net_name.upper()
    if "48V" in n:
        return 48.0, max(1.5, 0.3 * pad_count)
    if "24V" in n:
        return 24.0, max(1.5, 0.25 * pad_count)
    if "12V" in n:
        return 12.0, max(1.5, 0.25 * pad_count)
    if "VBAT" in n or "VIN" in n or "VBUS" in n:
        return 5.0, max(1.5, 0.22 * pad_count)
    if "5V" in n or "5.0V" in n:
        return 5.0, max(1.0, 0.18 * pad_count)
    if "3V3" in n or "3.3V" in n or "VCC" in n or "VDD" in n:
        return 3.3, max(0.8, min(2.0, 0.12 * pad_count))
    if "1V8" in n or "1.8V" in n:
        return 1.8, 0.45
    if profile_code == "GND":
        return 0.0, max(1.2, min(2.5, 0.15 * pad_count))
    if profile_code == "SWITCHING":
        return 5.0, 1.0
    return 3.3, 0.05


def _profile_to_role(code: str) -> NetRole:
    if code in ("DIFF_USB", "DIFF_HS", "DIFF_BUS"):
        return NetRole.DIFF_PAIR
    if code == "RF_50R":
        return NetRole.IMPEDANCE
    if code == "CLOCK":
        return NetRole.CLOCK
    if code == "GND":
        return NetRole.GROUND
    if code in ("PWR_HIGH", "PWR_LOGIC", "SWITCHING"):
        return NetRole.POWER
    return NetRole.SIGNAL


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
        candidates = []
        sl = suffix.lower()
        if sl.endswith("+"):
            candidates.append(stem + suffix[:-1] + "-")
        elif sl.endswith("_pos"):
            candidates.extend([stem + "_NEG", stem + "_neg"])
        elif sl.endswith("_p"):
            candidates.extend([stem + "_N", stem + "_n"])
        elif sl.endswith("p"):
            candidates.extend([stem + "N", stem + "n"])

        for cand in candidates:
            actual = lookup_lower.get(cand.lower())
            if actual and actual != name and actual not in pairs:
                pairs[name] = actual
                pairs[actual] = name
                break
    return pairs


def _build_topology_context(board: BoardModel) -> Dict[str, Dict[str, object]]:
    """Inspect connected component types & pad fanout per net."""
    ctx: Dict[str, Dict[str, object]] = {}
    for pad in board.pads:
        if not pad.net_name:
            continue
        info = ctx.setdefault(pad.net_name, {"pads": 0, "refs": set(), "has_cap": False, "has_xtal": False, "has_ind": False, "has_conn": False})
        info["pads"] = int(info["pads"]) + 1
        ref = pad.ref.upper()
        info["refs"].add(ref)
        if ref.startswith("C") and not ref.startswith("CN"):
            info["has_cap"] = True
        if ref.startswith(("Y", "X")):
            info["has_xtal"] = True
        if ref.startswith("L"):
            info["has_ind"] = True
        if ref.startswith(("J", "P", "CN", "CON")):
            info["has_conn"] = True
    return ctx


def _choose_profile_code(net_name: str, diff_pairs: Dict[str, str], net_ctx: Dict[str, object]) -> str:
    clean = net_name.lstrip("/")
    if net_name in diff_pairs:
        if _USB_RE.search(clean):
            return "DIFF_USB"
        if _CAN_485_RE.search(clean):
            return "DIFF_BUS"
        return "DIFF_HS"
    if _GROUND_RE.search(clean):
        return "GND"
    if _PWR_HIGH_RE.search(clean):
        return "PWR_HIGH"
    if _PWR_LOGIC_RE.search(clean):
        return "PWR_LOGIC"
    if _RF_RE.search(clean):
        return "RF_50R"
    if _CLK_RE.search(clean) or net_ctx.get("has_xtal"):
        return "CLOCK"
    if _SWITCHING_RE.search(clean) or (net_ctx.get("has_ind") and int(net_ctx.get("pads", 0)) >= 2):
        return "SWITCHING"
    if _I2C_RE.search(clean):
        return "I2C_OD"
    if _BUS_RE.search(clean):
        return "BUS_MATCH"
    if _ANALOG_RE.search(clean) or _ANALOG_CAMEL_RE.search(clean):
        return "ANALOG"
    # High-fanout unnamed net connected to decoupling caps often behaves like a power rail
    if int(net_ctx.get("pads", 0)) >= 6 and net_ctx.get("has_cap"):
        return "PWR_LOGIC"
    return "UART_IO"


def classify_nets(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
    preserve_existing: bool = False,
) -> Dict[str, NetRule]:
    """Auto-classify every net and apply full PCB engineering rules with zero manual config."""
    routable = board.routable_nets()
    diff_pairs = detect_diff_pairs(routable)
    topo_ctx = _build_topology_context(board)
    result: Dict[str, NetRule] = {}

    sig_layer_idx = 0
    cu_thick = stackup.layers[sig_layer_idx].thickness_mm

    for net_name in sorted(routable):
        if preserve_existing and net_name in board.net_rules:
            result[net_name] = board.net_rules[net_name]
            continue

        nctx = topo_ctx.get(net_name, {"pads": 2})
        pad_count = int(nctx.get("pads", 2))
        profile_code = _choose_profile_code(net_name, diff_pairs, nctx)
        profile = get_wire_profile(profile_code)
        role = _profile_to_role(profile_code)
        voltage_v, current_a = _guess_voltage_and_current(net_name, pad_count, profile_code)

        # Compute optimal trace width per engineering guideline
        achieved_z0 = None
        target_z0 = None
        target_zdiff = None
        topology = TraceTopology.CPWG if stackup.layer_count == 1 else TraceTopology.MICROSTRIP
        partner = diff_pairs.get(net_name)
        match_group = profile.match_group_hint
        rationale = profile.rationale

        if profile.is_differential and profile.target_z0_ohm:
            target_zdiff = profile.target_z0_ohm
            target_z0 = target_zdiff / 2.0
            imp = recommended_width_for_stackup(
                stackup, sig_layer_idx, target_z_ohm=target_zdiff,
                is_differential=True, gap_mm=profile.diff_gap_mm,
                min_width_mm=max(rules.min_trace_width_mm, profile.min_width_mm),
                max_width_mm=profile.max_width_mm,
            )
            width_mm = round(imp.width_mm, 3)
            achieved_z0 = round(imp.z0_ohm, 2)
            topology = TraceTopology(imp.topology)
            stem = re.sub(r"(_?d[+-]|_?[pn]|[+-]|_pos|_neg)$", "", net_name.lstrip("/"), flags=re.IGNORECASE)
            match_group = f"DIFF_{stem.upper()}"
            rationale = f"{target_zdiff:.0f}Ω {topology.value} (ach {achieved_z0:.1f}Ω) • {profile.isolation_mult_w:.1f}W • {width_mm:.2f}mm"
        elif profile.target_z0_ohm:
            target_z0 = profile.target_z0_ohm
            imp = recommended_width_for_stackup(
                stackup, sig_layer_idx, target_z_ohm=target_z0,
                is_differential=False, gap_mm=rules.cpwg_gap_mm,
                min_width_mm=max(rules.min_trace_width_mm, profile.min_width_mm),
                max_width_mm=profile.max_width_mm,
            )
            width_mm = round(imp.width_mm, 3)
            achieved_z0 = round(imp.z0_ohm, 2)
            topology = TraceTopology(imp.topology)
            rationale = f"{target_z0:.0f}Ω {topology.value} (ach {achieved_z0:.1f}Ω) • {profile.isolation_mult_w:.0f}W • 0-via pref"
        elif profile_code in ("GND", "PWR_HIGH", "PWR_LOGIC", "SWITCHING"):
            # Standard default is 0.50mm for power/ground; widen only when IPC-2221 current requires it
            base_pwr = max(profile.min_width_mm, rules.default_power_width_mm if profile_code != "SWITCHING" else 0.50)
            # Use 15°C rise allowance check so typical <=1.3A logic/GND rails cleanly stay 0.50mm
            ipc_w = ipc2221_trace_width_mm(
                current_a=current_a,
                temp_rise_c=max(rules.temp_rise_c, 15.0) if profile_code in ("PWR_LOGIC", "GND") else rules.temp_rise_c,
                copper_thickness_mm=cu_thick,
                min_width_mm=base_pwr,
                max_width_mm=profile.max_width_mm,
            )
            width_mm = round(max(0.50, ipc_w), 3)
            if abs(width_mm - 0.50) < 0.01:
                rationale = f"0.50mm default power • IPC-2221 OK for {current_a:.1f}A • {pad_count} pads"
            else:
                rationale = f"IPC-2221 {current_a:.1f}A @ ΔT={rules.temp_rise_c:.0f}°C → {width_mm:.2f}mm • {pad_count} pads"
        else:
            width_mm = round(max(rules.min_trace_width_mm, profile.base_width_mm), 3)
            if profile_code == "ANALOG":
                rationale = f"Low-noise {width_mm:.2f}mm • {profile.isolation_mult_w:.0f}W isolation from clocks/PWR"
            elif profile_code == "BUS_MATCH":
                rationale = f"Matched bus {width_mm:.2f}mm • ≤{profile.match_tol_mm:.1f}mm skew • 3W spacing"
            elif profile_code == "I2C_OD":
                rationale = f"Open-drain I2C {width_mm:.2f}mm • 3W low-cap spacing"
            else:
                rationale = f"45° chamfered {width_mm:.2f}mm • shortest path • DFM safe"

        result[net_name] = NetRule(
            net_name=net_name,
            role=role,
            trace_width_mm=width_mm,
            clearance_mm=max(rules.default_clearance_mm, profile.clearance_mm),
            current_a=round(current_a, 2),
            voltage_v=voltage_v,
            target_z0_ohm=target_z0,
            target_zdiff_ohm=target_zdiff,
            achieved_z0_ohm=achieved_z0,
            diff_partner=partner,
            diff_gap_mm=profile.diff_gap_mm,
            match_group=match_group,
            topology=topology,
            priority=profile.priority,
            max_vias=profile.max_vias_per_conn,
            wire_profile=profile.code,
            wire_label=profile.display_name,
            isolation_mult_w=profile.isolation_mult_w,
            via_penalty_mult=profile.via_penalty_mult,
            prefer_single_layer=profile.prefer_single_layer,
            guideline_ref=profile.guideline_ref,
            decision_rationale=rationale,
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
        profile = get_wire_profile(rule.wire_profile)
        if rule.role in (NetRole.POWER, NetRole.GROUND):
            min_w = max(rules.default_power_width_mm, profile.min_width_mm)
            rule.trace_width_mm = ipc2221_trace_width_mm(
                current_a=max(0.1, rule.current_a),
                temp_rise_c=rules.temp_rise_c,
                copper_thickness_mm=cu_thick,
                min_width_mm=min_w,
                max_width_mm=max(profile.max_width_mm, 2.5),
            )
            rule.achieved_z0_ohm = None
            rule.decision_rationale = f"IPC-2221 {rule.current_a:.1f}A @ ΔT={rules.temp_rise_c:.0f}°C → {rule.trace_width_mm:.2f}mm"
        elif rule.role == NetRole.DIFF_PAIR and rule.target_zdiff_ohm:
            imp = recommended_width_for_stackup(
                stackup, 0, target_z_ohm=rule.target_zdiff_ohm,
                is_differential=True, gap_mm=rule.diff_gap_mm,
                min_width_mm=rules.min_trace_width_mm, max_width_mm=1.2,
            )
            rule.trace_width_mm = round(max(rules.min_trace_width_mm, imp.width_mm), 3)
            rule.achieved_z0_ohm = round(imp.z0_ohm, 2)
            rule.topology = TraceTopology(imp.topology)
        elif rule.target_z0_ohm:
            imp = recommended_width_for_stackup(
                stackup, 0, target_z_ohm=rule.target_z0_ohm,
                is_differential=False, gap_mm=rules.cpwg_gap_mm,
                min_width_mm=rules.min_trace_width_mm, max_width_mm=1.2,
            )
            rule.trace_width_mm = round(max(rules.min_trace_width_mm, imp.width_mm), 3)
            rule.achieved_z0_ohm = round(imp.z0_ohm, 2)
            rule.topology = TraceTopology(imp.topology)
    return net_rules
