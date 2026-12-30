# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Standard 1-layer to 4-layer PCB stackup presets."""

from __future__ import annotations

from typing import Dict, List

from .models import Stackup, StackupLayer


def make_1layer_stackup(
    name: str = "1L Standard FR-4 (1.6mm, 1oz)",
    er: float = 4.4,
    thickness_mm: float = 1.6,
    copper_oz: float = 1.0,
) -> Stackup:
    cu_mm = copper_oz * 0.0348
    return Stackup(
        name=name,
        board_thickness_mm=thickness_mm,
        er=er,
        layers=[
            StackupLayer(
                name="F.Cu",
                index=0,
                role="mixed",
                thickness_mm=cu_mm,
                is_outer=True,
                dielectric_to_next_mm=thickness_mm,
                er_next=er,
                preferred_dir="any",
            )
        ],
    )


def make_2layer_stackup(
    name: str = "2L Standard FR-4 (1.6mm, 1oz)",
    er: float = 4.4,
    thickness_mm: float = 1.6,
    copper_oz: float = 1.0,
) -> Stackup:
    cu_mm = copper_oz * 0.0348
    core_mm = max(0.2, thickness_mm - 2 * cu_mm)
    return Stackup(
        name=name,
        board_thickness_mm=thickness_mm,
        er=er,
        layers=[
            StackupLayer(
                name="F.Cu",
                index=0,
                role="signal",
                thickness_mm=cu_mm,
                is_outer=True,
                dielectric_to_next_mm=core_mm,
                er_next=er,
                preferred_dir="horizontal",
            ),
            StackupLayer(
                name="B.Cu",
                index=1,
                role="mixed",
                thickness_mm=cu_mm,
                is_outer=True,
                dielectric_to_next_mm=0.0,
                er_next=er,
                preferred_dir="vertical",
            ),
        ],
    )


def make_3layer_stackup(
    name: str = "3L FR-4 Sig-GND-Sig (1.6mm, 1oz)",
    er: float = 4.4,
    thickness_mm: float = 1.6,
    copper_oz: float = 1.0,
) -> Stackup:
    cu_mm = copper_oz * 0.0348
    prepreg_mm = 0.21
    core_mm = max(0.2, thickness_mm - prepreg_mm - 3 * cu_mm)
    return Stackup(
        name=name,
        board_thickness_mm=thickness_mm,
        er=er,
        layers=[
            StackupLayer(
                name="F.Cu",
                index=0,
                role="signal",
                thickness_mm=cu_mm,
                is_outer=True,
                dielectric_to_next_mm=prepreg_mm,
                er_next=er,
                preferred_dir="horizontal",
            ),
            StackupLayer(
                name="In1.Cu",
                index=1,
                role="ground",
                thickness_mm=cu_mm,
                is_outer=False,
                dielectric_to_next_mm=core_mm,
                er_next=er,
                preferred_dir="any",
            ),
            StackupLayer(
                name="B.Cu",
                index=2,
                role="signal",
                thickness_mm=cu_mm,
                is_outer=True,
                dielectric_to_next_mm=0.0,
                er_next=er,
                preferred_dir="vertical",
            ),
        ],
    )


def make_4layer_stackup(
    name: str = "4L JLC04161H-7628 (Sig-GND-PWR-Sig)",
    er: float = 4.4,
    prepreg_er: float = 4.4,
    prepreg_mm: float = 0.2104,
    core_mm: float = 1.065,
    outer_oz: float = 1.0,
    inner_oz: float = 0.5,
) -> Stackup:
    outer_mm = outer_oz * 0.0348
    inner_mm = inner_oz * 0.0348
    total = 2 * prepreg_mm + core_mm + 2 * outer_mm + 2 * inner_mm
    return Stackup(
        name=name,
        board_thickness_mm=round(total, 3),
        er=er,
        layers=[
            StackupLayer(
                name="F.Cu",
                index=0,
                role="signal",
                thickness_mm=outer_mm,
                is_outer=True,
                dielectric_to_next_mm=prepreg_mm,
                er_next=prepreg_er,
                preferred_dir="horizontal",
            ),
            StackupLayer(
                name="In1.Cu",
                index=1,
                role="ground",
                thickness_mm=inner_mm,
                is_outer=False,
                dielectric_to_next_mm=core_mm,
                er_next=er,
                preferred_dir="any",
            ),
            StackupLayer(
                name="In2.Cu",
                index=2,
                role="power",
                thickness_mm=inner_mm,
                is_outer=False,
                dielectric_to_next_mm=prepreg_mm,
                er_next=prepreg_er,
                preferred_dir="any",
            ),
            StackupLayer(
                name="B.Cu",
                index=3,
                role="signal",
                thickness_mm=outer_mm,
                is_outer=True,
                dielectric_to_next_mm=0.0,
                er_next=prepreg_er,
                preferred_dir="vertical",
            ),
        ],
    )


def get_stackup_presets() -> Dict[str, Stackup]:
    return {
        "1L JLC FR-4 (1.6mm, 1oz)": make_1layer_stackup(name="1L JLC FR-4 (1.6mm, 1oz)"),
        "1L FR-4 Thin (0.8mm, 1oz)": make_1layer_stackup(
            name="1L FR-4 Thin (0.8mm, 1oz)", thickness_mm=0.8
        ),
        "2L JLC FR-4 (1.6mm, 1oz)": make_2layer_stackup(name="2L JLC FR-4 (1.6mm, 1oz)"),
        "2L JLC FR-4 (1.6mm, 2oz)": make_2layer_stackup(
            name="2L JLC FR-4 (1.6mm, 2oz)", copper_oz=2.0
        ),
        "2L JLC FR-4 Thin (0.8mm, 1oz)": make_2layer_stackup(
            name="2L JLC FR-4 Thin (0.8mm, 1oz)", thickness_mm=0.8
        ),
        "3L FR-4 Sig-GND-Sig": make_3layer_stackup(),
        "4L JLC04161H-7628 (Sig-GND-PWR-Sig)": make_4layer_stackup(),
        "4L JLC04161H-3313 (Sig-GND-PWR-Sig)": make_4layer_stackup(
            name="4L JLC04161H-3313 (Sig-GND-PWR-Sig)",
            prepreg_er=4.05,
            prepreg_mm=0.0994,
            core_mm=1.265,
        ),
        "4L JLC04161H-1080 (Sig-GND-PWR-Sig)": make_4layer_stackup(
            name="4L JLC04161H-1080 (Sig-GND-PWR-Sig)",
            prepreg_er=3.9,
            prepreg_mm=0.0762,
            core_mm=1.312,
        ),
        "4L JLC04161H-7628 (2oz/0.5oz Power)": make_4layer_stackup(
            name="4L JLC04161H-7628 (2oz/0.5oz Power)",
            outer_oz=2.0,
            inner_oz=0.5,
        ),
    }


def stackup_for_layers(layer_count: int, er: float = 4.4, copper_oz: float = 1.0) -> Stackup:
    if layer_count <= 1:
        return make_1layer_stackup(er=er, copper_oz=copper_oz)
    if layer_count == 2:
        return make_2layer_stackup(er=er, copper_oz=copper_oz)
    if layer_count == 3:
        return make_3layer_stackup(er=er, copper_oz=copper_oz)
    return make_4layer_stackup(er=er, outer_oz=copper_oz)


def stackup_from_layer_names(layer_names: List[str], er: float = 4.4) -> Stackup:
    count = max(1, min(4, len(layer_names)))
    st = stackup_for_layers(count, er=er)
    for i, name in enumerate(layer_names[:count]):
        st.layers[i].name = name
    return st
