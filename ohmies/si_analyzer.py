# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Signal Integrity (SI) and Power Integrity (PI) analyzer for Ohmies."""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

from .impedance import compute_impedance
from .models import (
    BoardModel,
    DesignRules,
    NetRole,
    NetSIMetrics,
    SIIssue,
    SIReport,
    Stackup,
    TraceTopology,
    Track,
)
from .power import analyze_power_trace


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _segment_pair_distance(a: Track, b: Track) -> float:
    return min(
        _point_to_seg_dist(a.x1_mm, a.y1_mm, b.x1_mm, b.y1_mm, b.x2_mm, b.y2_mm),
        _point_to_seg_dist(a.x2_mm, a.y2_mm, b.x1_mm, b.y1_mm, b.x2_mm, b.y2_mm),
        _point_to_seg_dist(b.x1_mm, b.y1_mm, a.x1_mm, a.y1_mm, a.x2_mm, a.y2_mm),
        _point_to_seg_dist(b.x2_mm, b.y2_mm, a.x1_mm, a.y1_mm, a.x2_mm, a.y2_mm),
    )


def _parallel_overlap_mm(a: Track, b: Track, cos_tol: float = 0.94) -> float:
    """Return projected parallel overlap length in mm if two segments are nearly parallel."""
    ax, ay = a.x2_mm - a.x1_mm, a.y2_mm - a.y1_mm
    bx, by = b.x2_mm - b.x1_mm, b.y2_mm - b.y1_mm
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la < 1e-6 or lb < 1e-6:
        return 0.0
    ux, uy = ax / la, ay / la
    dot = abs(ux * (bx / lb) + uy * (by / lb))
    if dot < cos_tol:
        return 0.0
    p0 = (b.x1_mm - a.x1_mm) * ux + (b.y1_mm - a.y1_mm) * uy
    p1 = (b.x2_mm - a.x1_mm) * ux + (b.y2_mm - a.y1_mm) * uy
    lo, hi = min(p0, p1), max(p0, p1)
    overlap = min(la, hi) - max(0.0, lo)
    return max(0.0, overlap)


def analyze_signal_integrity(
    board: BoardModel,
    stackup: Stackup,
    rules: DesignRules,
) -> SIReport:
    """Analyze impedance, skew, crosstalk (3W rule), return path, vias, and power IR drop."""
    issues: List[SIIssue] = []
    net_metrics: Dict[str, NetSIMetrics] = {}

    tracks_by_net: Dict[str, List[Track]] = {}
    for tr in board.tracks:
        tracks_by_net.setdefault(tr.net_name, []).append(tr)

    vias_by_net: Dict[str, int] = {}
    for v in board.vias:
        vias_by_net[v.net_name] = vias_by_net.get(v.net_name, 0) + 1

    # Detect reference plane layers (2L-4L)
    ref_layers = {l.name for l in stackup.layers if l.role in ("ground", "power")}
    if stackup.layer_count >= 2 and not ref_layers:
        ref_layers = {stackup.layers[-1].name}

    routable = sorted(set(board.routable_nets()) | set(tracks_by_net.keys()))
    for net_name in routable:
        tracks = tracks_by_net.get(net_name, [])
        rule = board.net_rules.get(net_name)
        role = rule.role if rule else NetRole.SIGNAL
        length_mm = sum(t.length_mm for t in tracks)
        avg_width = (
            sum(t.width_mm * t.length_mm for t in tracks) / length_mm
            if length_mm > 1e-6
            else (rule.trace_width_mm if rule else rules.default_signal_width_mm)
        )
        layers_used = sorted({t.layer for t in tracks})
        via_count = vias_by_net.get(net_name, 0)

        # Compute achieved impedance using weighted average across layers
        z0_ach = None
        z0_target = None
        z0_err = None
        delay_ps = 0.0

        for t in tracks:
            l_idx = max(0, stackup.layer_index(t.layer))
            h_mm, topo_hint, er = stackup.reference_height_for_layer(l_idx)
            cu_t = stackup.layers[l_idx].thickness_mm
            is_diff = role == NetRole.DIFF_PAIR
            if is_diff:
                topo = TraceTopology.DIFF_STRIPLINE if topo_hint == "stripline" else (
                    TraceTopology.DIFF_CPWG if topo_hint == "cpwg" else TraceTopology.DIFF_MICROSTRIP
                )
                gap = rule.diff_gap_mm if rule else rules.diff_gap_mm
            else:
                topo = rule.topology if rule and rule.target_z0_ohm else TraceTopology(topo_hint)
                gap = rules.cpwg_gap_mm
            imp = compute_impedance(topo, t.width_mm, h_mm, gap_mm=gap, t_mm=cu_t, er=er)
            delay_ps += t.length_mm * imp.delay_ps_per_mm
            if rule and (rule.target_zdiff_ohm or rule.target_z0_ohm):
                if z0_ach is None:
                    z0_ach = 0.0
                z0_ach += imp.z0_ohm * (t.length_mm / max(1e-6, length_mm))

        if rule and rule.target_zdiff_ohm:
            z0_target = rule.target_zdiff_ohm
        elif rule and rule.target_z0_ohm:
            z0_target = rule.target_z0_ohm

        if z0_target and z0_ach is not None:
            z0_err = 100.0 * (z0_ach - z0_target) / z0_target
            rule.achieved_z0_ohm = round(z0_ach, 2)
            if abs(z0_err) > 15.0:
                issues.append(SIIssue(
                    severity="warning",
                    category="impedance",
                    net_name=net_name,
                    message=f"Impedance {z0_ach:.1f}Ω deviates {z0_err:+.1f}% from target {z0_target:.1f}Ω",
                    value=round(z0_ach, 2),
                    limit=z0_target,
                ))

        # Power / Ground IR drop & current density
        cu_t0 = stackup.layers[0].thickness_mm
        current_a = rule.current_a if rule else 0.05
        p_metrics = analyze_power_trace(
            length_mm=length_mm,
            width_mm=avg_width,
            current_a=current_a,
            copper_thickness_mm=cu_t0,
            temp_rise_c=rules.temp_rise_c,
        )
        if role in (NetRole.POWER, NetRole.GROUND) and length_mm > 0:
            if p_metrics.ir_drop_mv > 100.0:
                issues.append(SIIssue(
                    severity="warning",
                    category="power_ir",
                    net_name=net_name,
                    message=f"High DC IR drop: {p_metrics.ir_drop_mv:.1f} mV at {current_a:.2f} A (width {avg_width:.2f} mm)",
                    value=round(p_metrics.ir_drop_mv, 1),
                    limit=100.0,
                ))
            if current_a > p_metrics.max_current_a * 1.15:
                issues.append(SIIssue(
                    severity="error",
                    category="power_ir",
                    net_name=net_name,
                    message=f"Trace width {avg_width:.2f} mm undersized for {current_a:.2f} A (IPC-2221 limit {p_metrics.max_current_a:.2f} A)",
                    value=round(current_a, 2),
                    limit=round(p_metrics.max_current_a, 2),
                ))

        # Via discontinuity check on high-speed / clock / diff nets
        if role in (NetRole.DIFF_PAIR, NetRole.IMPEDANCE, NetRole.CLOCK) and via_count > 2:
            issues.append(SIIssue(
                severity="warning",
                category="via",
                net_name=net_name,
                message=f"{via_count} vias on high-speed net (estimated parasitic L ≈ {via_count * 0.7:.1f} nH)",
                value=float(via_count),
                limit=2.0,
            ))

        # Return-path continuity (check for adjacent reference plane)
        rp_cov = 100.0
        if stackup.layer_count >= 2 and role in (NetRole.DIFF_PAIR, NetRole.IMPEDANCE, NetRole.CLOCK) and length_mm > 0:
            if not ref_layers:
                rp_cov = 70.0
            elif stackup.layer_count >= 4:
                # Signal layers on F.Cu/B.Cu should reference In1.Cu/In2.Cu
                rp_cov = 100.0 if ("In1.Cu" in ref_layers or "In2.Cu" in ref_layers) else 80.0
        elif stackup.layer_count == 1 and role in (NetRole.DIFF_PAIR, NetRole.IMPEDANCE, NetRole.CLOCK):
            # 1L uses CPWG / lateral return path
            rp_cov = 85.0
            issues.append(SIIssue(
                severity="info",
                category="return_path",
                net_name=net_name,
                message="1-layer board: no dedicated reference plane; using CPWG impedance control",
                value=85.0,
                limit=100.0,
            ))

        net_metrics[net_name] = NetSIMetrics(
            net_name=net_name,
            role=role.value,
            length_mm=round(length_mm, 3),
            width_mm=round(avg_width, 3),
            via_count=via_count,
            layer_list=layers_used,
            target_z0_ohm=round(z0_target, 2) if z0_target else None,
            achieved_z0_ohm=round(z0_ach, 2) if z0_ach is not None else None,
            z0_error_pct=round(z0_err, 2) if z0_err is not None else None,
            delay_ps=round(delay_ps, 2),
            dc_resistance_ohm=round(p_metrics.resistance_ohm, 4),
            ir_drop_mv=round(p_metrics.ir_drop_mv, 2),
            current_density_a_mm2=round(p_metrics.current_density_a_mm2, 2),
            return_path_coverage_pct=rp_cov,
        )

    # Crosstalk / 3W rule analysis across all same-layer segments
    tracks_by_layer: Dict[str, List[Track]] = {}
    for tr in board.tracks:
        if tr.length_mm > 0.2:
            tracks_by_layer.setdefault(tr.layer, []).append(tr)

    crosstalk_pairs: Dict[Tuple[str, str], Tuple[float, float]] = {}  # (a,b) -> (parallel_mm, min_gap_mm)
    for layer_name, ltracks in tracks_by_layer.items():
        n = len(ltracks)
        for i in range(n):
            a = ltracks[i]
            rule_a = board.net_rules.get(a.net_name)
            for j in range(i + 1, n):
                b = ltracks[j]
                if a.net_name == b.net_name:
                    continue
                # Skip intentional diff pair coupling
                if rule_a and rule_a.diff_partner == b.net_name:
                    continue
                dist_cc = _segment_pair_distance(a, b)
                edge_gap = dist_cc - 0.5 * (a.width_mm + b.width_mm)
                threshold = max(a.width_mm, b.width_mm) * rules.crosstalk_spacing_multiplier
                if edge_gap < threshold:
                    ov = _parallel_overlap_mm(a, b)
                    if ov >= 1.5:
                        key = tuple(sorted((a.net_name, b.net_name)))
                        prev_ov, prev_gap = crosstalk_pairs.get(key, (0.0, 999.0))
                        crosstalk_pairs[key] = (prev_ov + ov, min(prev_gap, edge_gap))

    for (na, nb), (ov_mm, min_gap) in sorted(crosstalk_pairs.items()):
        if na in net_metrics:
            net_metrics[na].max_parallel_crosstalk_mm = max(net_metrics[na].max_parallel_crosstalk_mm, round(ov_mm, 2))
            prev = net_metrics[na].min_neighbor_gap_mm
            net_metrics[na].min_neighbor_gap_mm = round(min(prev, min_gap) if prev is not None else min_gap, 3)
        if nb in net_metrics:
            net_metrics[nb].max_parallel_crosstalk_mm = max(net_metrics[nb].max_parallel_crosstalk_mm, round(ov_mm, 2))
            prev = net_metrics[nb].min_neighbor_gap_mm
            net_metrics[nb].min_neighbor_gap_mm = round(min(prev, min_gap) if prev is not None else min_gap, 3)

        ra = board.net_rules.get(na)
        rb = board.net_rules.get(nb)
        is_critical = (ra and ra.role in (NetRole.CLOCK, NetRole.IMPEDANCE, NetRole.DIFF_PAIR)) or (
            rb and rb.role in (NetRole.CLOCK, NetRole.IMPEDANCE, NetRole.DIFF_PAIR)
        )
        if is_critical and ov_mm >= 3.0:
            issues.append(SIIssue(
                severity="warning",
                category="crosstalk",
                net_name=f"{na} <-> {nb}",
                message=f"Parallel run {ov_mm:.1f} mm at {max(0.0, min_gap):.2f} mm gap (<3W spacing rule)",
                value=round(ov_mm, 2),
                limit=3.0,
            ))

    # Differential pair skew
    pair_skews_mm: Dict[str, float] = {}
    pair_skews_ps: Dict[str, float] = {}
    seen_pairs = set()
    for net_name, rule in board.net_rules.items():
        if rule.diff_partner and rule.diff_partner in net_metrics:
            key = tuple(sorted((net_name, rule.diff_partner)))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            ma, mb = net_metrics.get(key[0]), net_metrics.get(key[1])
            if ma and mb:
                skew_mm = abs(ma.length_mm - mb.length_mm)
                skew_ps = abs(ma.delay_ps - mb.delay_ps)
                label = f"{key[0]} / {key[1]}"
                pair_skews_mm[label] = round(skew_mm, 3)
                pair_skews_ps[label] = round(skew_ps, 2)
                if skew_mm > rules.diff_skew_tolerance_mm:
                    issues.append(SIIssue(
                        severity="warning",
                        category="skew",
                        net_name=label,
                        message=f"Diff pair skew {skew_mm:.3f} mm ({skew_ps:.1f} ps) exceeds {rules.diff_skew_tolerance_mm:.2f} mm",
                        value=round(skew_mm, 3),
                        limit=rules.diff_skew_tolerance_mm,
                    ))

    # Matched group skew
    groups: Dict[str, List[NetSIMetrics]] = {}
    for net_name, rule in board.net_rules.items():
        if rule.match_group and not rule.diff_partner and net_name in net_metrics:
            groups.setdefault(rule.match_group, []).append(net_metrics[net_name])

    group_skews_mm: Dict[str, float] = {}
    for gname, members in groups.items():
        if len(members) >= 2:
            lens = [m.length_mm for m in members]
            skew = max(lens) - min(lens)
            group_skews_mm[gname] = round(skew, 3)
            if skew > rules.length_match_tolerance_mm:
                issues.append(SIIssue(
                    severity="info",
                    category="skew",
                    net_name=gname,
                    message=f"Group '{gname}' length spread {skew:.2f} mm (target ≤ {rules.length_match_tolerance_mm:.2f} mm)",
                    value=round(skew, 2),
                    limit=rules.length_match_tolerance_mm,
                ))

    # Compute overall SI health score (0-100)
    score = 100
    for issue in issues:
        if issue.severity == "error":
            score -= 15
        elif issue.severity == "warning":
            score -= 5
        elif issue.severity == "info" and issue.category == "skew":
            score -= 1
    score = max(0, min(100, score))

    total_len = sum(m.length_mm for m in net_metrics.values())
    total_vias = sum(m.via_count for m in net_metrics.values())
    max_ir = max((m.ir_drop_mv for m in net_metrics.values() if m.role in ("power", "ground")), default=0.0)
    max_xtalk = max((m.max_parallel_crosstalk_mm for m in net_metrics.values()), default=0.0)

    return SIReport(
        score=score,
        board_name=board.name,
        layer_count=stackup.layer_count,
        stackup_name=stackup.name,
        net_metrics=net_metrics,
        pair_skews_mm=pair_skews_mm,
        pair_skews_ps=pair_skews_ps,
        group_skews_mm=group_skews_mm,
        issues=issues,
        summary={
            "si_score": score,
            "total_nets": len(net_metrics),
            "total_length_mm": round(total_len, 2),
            "total_vias": total_vias,
            "max_ir_drop_mv": round(max_ir, 2),
            "max_parallel_crosstalk_mm": round(max_xtalk, 2),
            "max_diff_skew_mm": round(max(pair_skews_mm.values(), default=0.0), 3),
            "warning_count": sum(1 for i in issues if i.severity == "warning"),
            "error_count": sum(1 for i in issues if i.severity == "error"),
        },
    )


def format_si_report_text(report: SIReport) -> str:
    """Clean, aligned plain-text SI/PI report with NO raw Markdown asterisks (**)."""
    lines = [
        f"SIGNAL INTEGRITY  {report.score}/100   ·   {report.board_name}   ·   {report.stackup_name}",
        "=" * 94,
        (
            f"  Length  {report.summary.get('total_length_mm', 0):6.1f} mm    "
            f"Vias  {report.summary.get('total_vias', 0):<4}    "
            f"Max IR Drop  {report.summary.get('max_ir_drop_mv', 0):5.1f} mV    "
            f"Skew  {report.summary.get('max_diff_skew_mm', 0):.3f} mm    "
            f"Warnings/Errors  {report.summary.get('warning_count', 0)}/{report.summary.get('error_count', 0)}"
        ),
        "",
        f"  {'NET':18s} {'ROLE':10s} {'WIDTH':>7s} {'LEN':>8s} {'VIAS':>4s} {'LAYERS':12s} {'Z0 (Tgt/Ach)':13s} {'DELAY':>8s} {'IR':>7s} {'XTALK':>6s}",
        "  " + "-" * 94,
    ]
    for m in sorted(report.net_metrics.values(), key=lambda x: (x.role, x.net_name)):
        z_str = f"{m.target_z0_ohm:.0f}/{m.achieved_z0_ohm:.1f} Ω" if m.target_z0_ohm and m.achieved_z0_ohm else "—"
        layers = ",".join(m.layer_list) if m.layer_list else "—"
        lines.append(
            f"  {m.net_name[:18]:18s} {m.role[:10]:10s} {m.width_mm:6.2f}  {m.length_mm:7.2f}  {m.via_count:4d} "
            f"{layers[:12]:12s} {z_str:13s} {m.delay_ps:6.1f}ps {m.ir_drop_mv:6.1f}  {m.max_parallel_crosstalk_mm:5.1f}"
        )

    lines.extend(["", "ISSUES & NOTES"])
    if report.issues:
        for issue in report.issues:
            tag = "[ERR ]" if issue.severity == "error" else ("[WARN]" if issue.severity == "warning" else "[INFO]")
            lines.append(f"  {tag}  {issue.category:12s}  {issue.net_name:20s}  {issue.message}")
    else:
        lines.append("  [PASS]  No signal integrity warnings or errors detected.")
    return "\n".join(lines)


def format_si_report_markdown(report: SIReport) -> str:
    lines = [
        f"# Ohmies Signal Integrity Report — {report.board_name}",
        "",
        f"- **Stackup:** {report.stackup_name} ({report.layer_count} layer{'s' if report.layer_count > 1 else ''})",
        f"- **SI Health Score:** **{report.score} / 100**",
        f"- **Total Trace Length:** {report.summary.get('total_length_mm', 0):.2f} mm",
        f"- **Total Vias:** {report.summary.get('total_vias', 0)}",
        f"- **Max Power IR Drop:** {report.summary.get('max_ir_drop_mv', 0):.2f} mV",
        f"- **Max Diff Pair Skew:** {report.summary.get('max_diff_skew_mm', 0):.3f} mm",
        f"- **Max Parallel Crosstalk (<3W):** {report.summary.get('max_parallel_crosstalk_mm', 0):.2f} mm",
        f"- **Warnings / Errors:** {report.summary.get('warning_count', 0)} / {report.summary.get('error_count', 0)}",
        "",
        "## Per-Net Metrics",
        "",
        "| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for m in sorted(report.net_metrics.values(), key=lambda x: (x.role, x.net_name)):
        z_str = f"{m.target_z0_ohm:.0f} / {m.achieved_z0_ohm:.1f}" if m.target_z0_ohm and m.achieved_z0_ohm else "-"
        layers = ", ".join(m.layer_list) if m.layer_list else "-"
        lines.append(
            f"| {m.net_name} | {m.role} | {m.width_mm:.3f} | {m.length_mm:.2f} | {m.via_count} | {layers} | {z_str} | {m.delay_ps:.1f} | {m.ir_drop_mv:.1f} | {m.max_parallel_crosstalk_mm:.1f} |"
        )

    if report.issues:
        lines.extend(["", "## Issues & Recommendations", ""])
        for issue in report.issues:
            icon = "ERROR" if issue.severity == "error" else ("WARN" if issue.severity == "warning" else "INFO")
            lines.append(f"- **[{icon}] {issue.category}** (`{issue.net_name}`): {issue.message}")
    else:
        lines.extend(["", "## Issues & Recommendations", "", "No signal integrity warnings or errors detected."])

    return "\n".join(lines) + "\n"


def si_report_to_json(report: SIReport) -> str:
    payload = {
        "score": report.score,
        "board_name": report.board_name,
        "layer_count": report.layer_count,
        "stackup_name": report.stackup_name,
        "summary": report.summary,
        "pair_skews_mm": report.pair_skews_mm,
        "pair_skews_ps": report.pair_skews_ps,
        "group_skews_mm": report.group_skews_mm,
        "net_metrics": {k: vars(v) for k, v in report.net_metrics.items()},
        "issues": [vars(i) for i in report.issues],
    }
    return json.dumps(payload, indent=2)
