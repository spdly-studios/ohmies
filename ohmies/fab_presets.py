# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Unified PCB design config preset sets for Ohmies (JLCPCB, PCBWay, Custom, Adaptive).

Keeps Ohmies highly adaptive: presets provide manufacturing floors and preferred
baselines, while IPC-2221 current scaling, IPC-2221B voltage clearance, controlled
impedance, and user stepper overrides remain active.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .jlcpcb import JLCPCB_PROFILES, JLCPCBProfile, default_jlc_profile_for_layers, stackup_for_jlc_profile
from .models import DesignRules, Stackup
from .stackup import make_1layer_stackup, make_2layer_stackup, make_4layer_stackup

CUSTOM_CONFIG_PATH = Path.home() / ".ohmies_custom_config.json"


@dataclass(frozen=True)
class DesignConfigSet:
    """One selectable fabrication / design configuration preset."""
    key: str
    family: str          # "Adaptive", "Custom", "JLCPCB", "PCBWay"
    label: str
    layers: int          # 0 means keep current board layer count
    signal_width_mm: float
    power_width_mm: float
    clearance_mm: float
    edge_clearance_mm: float
    via_drill_mm: float
    via_diameter_mm: float
    via_cost: float
    bend_cost: float
    grid_step_mm: float
    max_ripup: int
    adaptive_scaling: bool = True
    jlc_profile_key: str = "2L_STD_1OZ"
    stackup_kind: str = "auto"  # "auto" | "jlc" | "pcbw_2l_1oz" | "pcbw_2l_2oz" | "pcbw_2l_adv" | "pcbw_4l"
    notes: str = ""


def _from_jlc(key: str, prof: JLCPCBProfile) -> DesignConfigSet:
    return DesignConfigSet(
        key=f"JLC_{key}",
        family="JLCPCB",
        label=prof.label,
        layers=prof.layers,
        signal_width_mm=max(0.15 if prof.outer_oz < 2.0 else 0.20, prof.std_min_track_mm),
        power_width_mm=0.50 if prof.outer_oz < 2.0 else 0.60,
        clearance_mm=max(0.15 if prof.outer_oz < 2.0 else 0.20, prof.std_min_space_mm),
        edge_clearance_mm=2.00,
        via_drill_mm=prof.std_min_via_drill_mm,
        via_diameter_mm=prof.std_min_via_diam_mm,
        via_cost=28.0,
        bend_cost=0.75,
        grid_step_mm=0.125,
        max_ripup=16,
        adaptive_scaling=True,
        jlc_profile_key=key,
        stackup_kind="jlc",
        notes=prof.notes,
    )


def load_saved_custom_values() -> Dict[str, float]:
    """Load persisted user Custom baseline if present."""
    defaults = {
        "signal_width_mm": 0.30,
        "power_width_mm": 0.50,
        "clearance_mm": 0.20,
        "edge_clearance_mm": 2.00,
        "via_drill_mm": 0.30,
        "via_diameter_mm": 0.60,
    }
    try:
        if CUSTOM_CONFIG_PATH.exists():
            data = json.loads(CUSTOM_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in defaults:
                    if k in data and isinstance(data[k], (int, float)):
                        defaults[k] = float(data[k])
    except Exception:
        pass
    return defaults


def save_custom_values(
    signal_width_mm: float,
    power_width_mm: float,
    clearance_mm: float,
    edge_clearance_mm: float,
    via_drill_mm: float = 0.30,
    via_diameter_mm: float = 0.60,
) -> None:
    """Persist user's custom baseline widths/clearances for future sessions."""
    payload = {
        "signal_width_mm": round(float(signal_width_mm), 3),
        "power_width_mm": round(float(power_width_mm), 3),
        "clearance_mm": round(float(clearance_mm), 3),
        "edge_clearance_mm": round(float(edge_clearance_mm), 3),
        "via_drill_mm": round(float(via_drill_mm), 3),
        "via_diameter_mm": round(float(via_diameter_mm), 3),
    }
    try:
        CUSTOM_CONFIG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def build_design_config_sets() -> Dict[str, DesignConfigSet]:
    """Return ordered dictionary of all selectable design config sets."""
    cv = load_saved_custom_values()
    sets: Dict[str, DesignConfigSet] = {
        "CUSTOM_03_05": DesignConfigSet(
            key="CUSTOM_03_05",
            family="Custom",
            label=f"Custom ({cv['signal_width_mm']:.2f}mm Sig / {cv['power_width_mm']:.2f}mm Pwr)",
            layers=0,
            signal_width_mm=cv["signal_width_mm"],
            power_width_mm=cv["power_width_mm"],
            clearance_mm=cv["clearance_mm"],
            edge_clearance_mm=cv["edge_clearance_mm"],
            via_drill_mm=cv["via_drill_mm"],
            via_diameter_mm=cv["via_diameter_mm"],
            via_cost=24.0,
            bend_cost=0.80,
            grid_step_mm=0.125,
            max_ripup=16,
            adaptive_scaling=True,
            jlc_profile_key="2L_STD_1OZ",
            stackup_kind="auto",
            notes="User custom baseline (0.3mm signal, 0.5mm power default) + adaptive IPC scaling",
        ),
        "ADAPTIVE_AUTO": DesignConfigSet(
            key="ADAPTIVE_AUTO",
            family="Adaptive",
            label="Adaptive Auto (Smart IPC + DFM)",
            layers=0,
            signal_width_mm=0.25,
            power_width_mm=0.50,
            clearance_mm=0.20,
            edge_clearance_mm=2.00,
            via_drill_mm=0.30,
            via_diameter_mm=0.60,
            via_cost=22.0,
            bend_cost=0.75,
            grid_step_mm=0.125,
            max_ripup=16,
            adaptive_scaling=True,
            jlc_profile_key="2L_STD_1OZ",
            stackup_kind="auto",
            notes="Dynamically tunes widths, clearance, via cost, and density from the live board",
        ),
    }

    # JLCPCB family
    for k, prof in JLCPCB_PROFILES.items():
        sets[f"JLC_{k}"] = _from_jlc(k, prof)

    # PCBWay family (real PCBWay manufacturing capabilities)
    sets["PCBW_2L_1OZ"] = DesignConfigSet(
        key="PCBW_2L_1OZ",
        family="PCBWay",
        label="PCBWay 2L FR-4 (1.6mm, 1oz · 6/6mil)",
        layers=2,
        signal_width_mm=0.20,
        power_width_mm=0.50,
        clearance_mm=0.15,
        edge_clearance_mm=2.00,
        via_drill_mm=0.30,
        via_diameter_mm=0.60,
        via_cost=26.0,
        bend_cost=0.75,
        grid_step_mm=0.125,
        max_ripup=16,
        adaptive_scaling=True,
        jlc_profile_key="2L_STD_1OZ",
        stackup_kind="pcbw_2l_1oz",
        notes="PCBWay standard 2L ($5 promo ≤100×100mm, 6/6mil trace/space, 0.3/0.6mm via)",
    )
    sets["PCBW_2L_2OZ"] = DesignConfigSet(
        key="PCBW_2L_2OZ",
        family="PCBWay",
        label="PCBWay 2L FR-4 (1.6mm, 2oz Power)",
        layers=2,
        signal_width_mm=0.25,
        power_width_mm=0.60,
        clearance_mm=0.20,
        edge_clearance_mm=2.00,
        via_drill_mm=0.30,
        via_diameter_mm=0.60,
        via_cost=28.0,
        bend_cost=0.75,
        grid_step_mm=0.125,
        max_ripup=16,
        adaptive_scaling=True,
        jlc_profile_key="2L_STD_2OZ",
        stackup_kind="pcbw_2l_2oz",
        notes="PCBWay heavy 2oz copper for high-current stages",
    )
    sets["PCBW_2L_ADV"] = DesignConfigSet(
        key="PCBW_2L_ADV",
        family="PCBWay",
        label="PCBWay 2L Advanced (4/4mil Fine Pitch)",
        layers=2,
        signal_width_mm=0.15,
        power_width_mm=0.50,
        clearance_mm=0.127,
        edge_clearance_mm=2.00,
        via_drill_mm=0.20,
        via_diameter_mm=0.45,
        via_cost=20.0,
        bend_cost=0.75,
        grid_step_mm=0.10,
        max_ripup=18,
        adaptive_scaling=True,
        jlc_profile_key="2L_STD_1OZ",
        stackup_kind="pcbw_2l_adv",
        notes="PCBWay fine-pitch 4/4mil trace/space & 0.2/0.45mm micro-vias",
    )
    sets["PCBW_4L_STD"] = DesignConfigSet(
        key="PCBW_4L_STD",
        family="PCBWay",
        label="PCBWay 4L FR-4 (1.6mm, 1oz/0.5oz)",
        layers=4,
        signal_width_mm=0.15,
        power_width_mm=0.50,
        clearance_mm=0.127,
        edge_clearance_mm=2.00,
        via_drill_mm=0.20,
        via_diameter_mm=0.45,
        via_cost=24.0,
        bend_cost=0.75,
        grid_step_mm=0.125,
        max_ripup=16,
        adaptive_scaling=True,
        jlc_profile_key="4L_7628_1OZ",
        stackup_kind="pcbw_4l",
        notes="PCBWay standard 4L stackup (Sig-GND-PWR-Sig, Er=4.3)",
    )
    return sets


def stackup_for_config_set(cfg: DesignConfigSet, current_layers: int = 2) -> Stackup:
    if cfg.stackup_kind == "jlc":
        return stackup_for_jlc_profile(cfg.jlc_profile_key)
    if cfg.stackup_kind == "pcbw_2l_1oz":
        return make_2layer_stackup(name=cfg.label, er=4.3, thickness_mm=1.6, copper_oz=1.0)
    if cfg.stackup_kind == "pcbw_2l_2oz":
        return make_2layer_stackup(name=cfg.label, er=4.3, thickness_mm=1.6, copper_oz=2.0)
    if cfg.stackup_kind == "pcbw_2l_adv":
        return make_2layer_stackup(name=cfg.label, er=4.3, thickness_mm=1.6, copper_oz=1.0)
    if cfg.stackup_kind == "pcbw_4l":
        return make_4layer_stackup(
            name=cfg.label, er=4.3, prepreg_er=4.3, prepreg_mm=0.20, core_mm=1.10,
            outer_oz=1.0, inner_oz=0.5,
        )
    # "auto": preserve board's current layer count
    if current_layers <= 1:
        return make_1layer_stackup(name=cfg.label, er=4.4, thickness_mm=1.6, copper_oz=1.0)
    if current_layers >= 3:
        return make_4layer_stackup(
            name=cfg.label, er=4.4, prepreg_er=4.4, prepreg_mm=0.2104, core_mm=1.065,
            outer_oz=1.0, inner_oz=0.5,
        )
    return make_2layer_stackup(name=cfg.label, er=4.4, thickness_mm=1.6, copper_oz=1.0)


def apply_config_set_rules(
    cfg: DesignConfigSet,
    rules: DesignRules,
    stackup: Stackup,
    preserve_user_widths: bool = False,
) -> JLCPCBProfile:
    """Apply a config set to DesignRules without silently wiping user overrides."""
    jlc_prof = JLCPCB_PROFILES.get(cfg.jlc_profile_key, default_jlc_profile_for_layers(stackup.layer_count))
    if not preserve_user_widths:
        rules.default_signal_width_mm = cfg.signal_width_mm
        rules.default_power_width_mm = cfg.power_width_mm
        rules.default_clearance_mm = cfg.clearance_mm
        rules.edge_clearance_mm = cfg.edge_clearance_mm
    rules.min_trace_width_mm = max(
        0.10 if cfg.key == "PCBW_2L_ADV" else 0.127,
        min(rules.default_signal_width_mm, jlc_prof.abs_min_track_mm if cfg.family in ("Custom", "Adaptive", "PCBWay") else jlc_prof.std_min_track_mm),
    )
    rules.via_drill_mm = cfg.via_drill_mm
    rules.via_diameter_mm = cfg.via_diameter_mm
    rules.via_cost = cfg.via_cost if stackup.layer_count > 1 else 999.0
    rules.bend_cost = cfg.bend_cost
    rules.grid_step_mm = cfg.grid_step_mm
    rules.max_ripup_iterations = max(14, cfg.max_ripup)
    rules.allow_vias = stackup.layer_count > 1 and rules.allow_vias
    return jlc_prof


def config_sets_for_family(family: str) -> List[DesignConfigSet]:
    return [c for c in build_design_config_sets().values() if c.family == family]
