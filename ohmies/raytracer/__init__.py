"""GPU-accelerated progressive path-tracing 3D PCB viewer backend for Ohmies."""

from .bvh import BVHData, build_bvh
from .engine import (
    LIGHTING_PRESETS,
    MASK_PRESETS,
    CameraState,
    RenderSettings,
    RenderStats,
    RTXRaytracerEngine,
    export_board_to_glb,
    find_kicad_cli,
    load_scene_for_board,
)
from .glb_loader import Material, SceneData, load_glb
from .pcb_mesh import build_scene_from_board_model

__all__ = [
    "BVHData",
    "CameraState",
    "LIGHTING_PRESETS",
    "MASK_PRESETS",
    "Material",
    "RenderSettings",
    "RenderStats",
    "RTXRaytracerEngine",
    "SceneData",
    "build_bvh",
    "build_scene_from_board_model",
    "export_board_to_glb",
    "find_kicad_cli",
    "load_glb",
    "load_scene_for_board",
]
