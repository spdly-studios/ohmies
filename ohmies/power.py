# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""IPC-2221 power trace width, DC resistance, IR drop, and current density calculators."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Copper resistivity at 20°C (ohm * mm)
COPPER_RESISTIVITY_OHM_MM = 1.68e-5
COPPER_TEMP_COEFF = 0.00393  # per °C
MM_TO_MIL = 39.37007874


@dataclass
class PowerTraceMetrics:
    width_mm: float
    thickness_mm: float
    area_mm2: float
    resistance_ohm: float
    ir_drop_mv: float
    power_loss_mw: float
    current_density_a_mm2: float
    max_current_a: float


def ipc2221_trace_width_mm(
    current_a: float,
    temp_rise_c: float = 10.0,
    copper_thickness_mm: float = 0.0348,
    is_internal: bool = False,
    min_width_mm: float = 0.25,
    max_width_mm: float = 8.0,
) -> float:
    """Calculate minimum trace width in mm using IPC-2221.

    I = k * dT^0.44 * A^0.725
    where k = 0.048 (external) or 0.024 (internal), dT in °C, A in mil^2.
    """
    current_a = max(0.01, float(current_a))
    temp_rise_c = max(1.0, float(temp_rise_c))
    k = 0.024 if is_internal else 0.048

    area_mil2 = (current_a / (k * (temp_rise_c ** 0.44))) ** (1.0 / 0.725)
    thickness_mil = max(0.2, copper_thickness_mm * MM_TO_MIL)
    width_mil = area_mil2 / thickness_mil
    width_mm = width_mil / MM_TO_MIL
    return max(min_width_mm, min(max_width_mm, round(width_mm, 3)))


def ipc2221_max_current_a(
    width_mm: float,
    temp_rise_c: float = 10.0,
    copper_thickness_mm: float = 0.0348,
    is_internal: bool = False,
) -> float:
    """Calculate maximum continuous current (A) for a given trace width."""
    k = 0.024 if is_internal else 0.048
    area_mil2 = max(1e-4, width_mm * MM_TO_MIL) * max(1e-4, copper_thickness_mm * MM_TO_MIL)
    return float(k * (max(1.0, temp_rise_c) ** 0.44) * (area_mil2 ** 0.725))


def copper_resistance_ohm(
    length_mm: float,
    width_mm: float,
    copper_thickness_mm: float = 0.0348,
    ambient_temp_c: float = 25.0,
) -> float:
    """DC resistance of a rectangular copper trace at ambient temperature."""
    area_mm2 = max(1e-6, width_mm * copper_thickness_mm)
    rho = COPPER_RESISTIVITY_OHM_MM * (1.0 + COPPER_TEMP_COEFF * (ambient_temp_c - 20.0))
    return rho * max(0.0, length_mm) / area_mm2


def analyze_power_trace(
    length_mm: float,
    width_mm: float,
    current_a: float,
    copper_thickness_mm: float = 0.0348,
    temp_rise_c: float = 10.0,
    ambient_temp_c: float = 25.0,
    is_internal: bool = False,
) -> PowerTraceMetrics:
    area_mm2 = max(1e-6, width_mm * copper_thickness_mm)
    r_ohm = copper_resistance_ohm(length_mm, width_mm, copper_thickness_mm, ambient_temp_c)
    ir_drop_mv = current_a * r_ohm * 1000.0
    p_loss_mw = (current_a ** 2) * r_ohm * 1000.0
    j = current_a / area_mm2
    i_max = ipc2221_max_current_a(width_mm, temp_rise_c, copper_thickness_mm, is_internal)
    return PowerTraceMetrics(
        width_mm=width_mm,
        thickness_mm=copper_thickness_mm,
        area_mm2=area_mm2,
        resistance_ohm=r_ohm,
        ir_drop_mv=ir_drop_mv,
        power_loss_mw=p_loss_mw,
        current_density_a_mm2=j,
        max_current_a=i_max,
    )
