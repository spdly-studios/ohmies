"""Unit tests for Ohmies 3D RT (GLB loader, procedural PCB mesh, BVH, GPU path tracer)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from ohmies.models import BoardModel, Footprint, Pad, Track, Via
from ohmies.raytracer.bvh import build_bvh, ray_intersect_bruteforce_cpu, ray_intersect_bvh_cpu
from ohmies.raytracer.engine import CameraState, RenderSettings, RTXRaytracerEngine
from ohmies.raytracer.glb_loader import load_glb
from ohmies.raytracer.pcb_mesh import build_scene_from_board_model


def _make_sample_board() -> BoardModel:
    return BoardModel(
        name="TestRT",
        width_mm=30.0,
        height_mm=20.0,
        origin_x_mm=0.0,
        origin_y_mm=0.0,
        outline_mm=[(0.0, 0.0), (30.0, 0.0), (30.0, 20.0), (0.0, 20.0)],
        pads=[
            Pad(ref="U1", pad_number="1", net_name="VCC", x_mm=10.0, y_mm=10.0, size_x_mm=1.2, size_y_mm=0.8),
            Pad(ref="R1", pad_number="1", net_name="VCC", x_mm=20.0, y_mm=10.0, size_x_mm=1.0, size_y_mm=0.8),
            Pad(ref="J1", pad_number="1", net_name="GND", x_mm=5.0, y_mm=10.0, size_x_mm=1.6, size_y_mm=1.6, pad_type="thru_hole", drill_mm=0.9, layers=["*.Cu"]),
        ],
        footprints=[
            Footprint(ref="U1", value="MCU", x_mm=10.0, y_mm=10.0, width_mm=6.0, height_mm=6.0),
            Footprint(ref="R1", value="10k", x_mm=20.0, y_mm=10.0, width_mm=2.0, height_mm=1.2),
            Footprint(ref="LED1", value="ACT", x_mm=25.0, y_mm=5.0, width_mm=2.0, height_mm=1.2),
        ],
        tracks=[
            Track(net_name="VCC", layer="F.Cu", x1_mm=10.0, y1_mm=10.0, x2_mm=20.0, y2_mm=10.0, width_mm=0.5),
            Track(net_name="GND", layer="B.Cu", x1_mm=5.0, y1_mm=10.0, x2_mm=15.0, y2_mm=15.0, width_mm=0.6),
        ],
        vias=[Via(net_name="GND", x_mm=15.0, y_mm=15.0, diameter_mm=0.7, drill_mm=0.35)],
    )


def _write_minimal_glb(path: Path) -> None:
    """Write a valid single-triangle glTF 2.0 binary file."""
    verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    norms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    bin_raw = verts.tobytes() + norms.tobytes() + idx.tobytes()
    while len(bin_raw) % 4 != 0:
        bin_raw += b"\x00"

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [2.0, 0.0, 0.0]}],
        "materials": [
            {
                "name": "solder_mask_top",
                "pbrMetallicRoughness": {"baseColorFactor": [0.04, 0.32, 0.12, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.3},
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}
                ]
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
            {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": norms.nbytes},
            {"buffer": 0, "byteOffset": verts.nbytes + norms.nbytes, "byteLength": idx.nbytes},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_raw)}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_raw)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    out += struct.pack("<II", len(bin_raw), 0x004E4942) + bin_raw
    path.write_bytes(bytes(out))


def test_glb_loader_parses_geometry_and_materials(tmp_path: Path):
    glb = tmp_path / "tri.glb"
    _write_minimal_glb(glb)
    sc = load_glb(glb)
    assert sc.triangle_count == 1
    assert len(sc.materials) == 1
    assert sc.materials[0].kind == 1  # solder_mask


def test_bvh_matches_bruteforce_ray_hits():
    board = _make_sample_board()
    sc = build_scene_from_board_model(board)
    assert sc.triangle_count > 100
    bvh = build_bvh(sc)

    rng = np.random.default_rng(42)
    for _ in range(40):
        origin = rng.uniform(-30.0, 30.0, size=3)
        origin[1] = abs(origin[1]) + 15.0
        target = rng.uniform(-12.0, 12.0, size=3)
        target[1] = 0.0
        direction = target - origin
        t_bvh, _ = ray_intersect_bvh_cpu(bvh, origin, direction)
        t_bf, _ = ray_intersect_bruteforce_cpu(sc.positions, origin, direction)
        assert abs(t_bvh - t_bf) < 1e-3, f"BVH mismatch: {t_bvh} vs {t_bf}"


def test_gpu_path_tracer_renders_board():
    engine = RTXRaytracerEngine()
    if not engine.gpu_available:
        pytest.skip("No WGPU hardware GPU adapter available")

    sc = build_scene_from_board_model(_make_sample_board())
    engine.load_scene(sc)
    cam = CameraState()
    cam.fit_to_radius(sc.bounding_radius)
    settings = RenderSettings(width=256, height=160, max_bounces=2, max_spp=4, denoise_strength=0.6)

    rgba, stats = engine.render_frame(cam, settings, reset=True, samples_per_pass=2)
    assert rgba.shape == (160, 256, 4)
    assert stats.spp == 2
    assert stats.total_tris == sc.triangle_count
    assert np.std(rgba[:, :, :3]) > 8.0, "Expected non-uniform lit PCB render"


def test_camera_turntable_zero_roll_and_exact_pan_zoom():
    cam = CameraState(yaw_deg=30.0, pitch_deg=40.0, distance=100.0, fov_deg=40.0)
    rng = np.random.default_rng(7)
    for _ in range(100):
        dy = float(rng.uniform(-0.8, 0.8))
        dp = float(rng.uniform(-0.8, 0.8))
        cam.orbit(dy, dp)
        _, right, up, fwd = cam.basis()
        assert abs(float(right[1])) < 1e-6, f"Unexpected roll: right={right}"
        assert abs(float(np.dot(right, fwd))) < 1e-5
        assert abs(float(np.dot(up, fwd))) < 1e-5
        assert -89.95 <= cam.pitch_deg <= 89.95

    # Exact 1:1 pan matches screen-to-world scale
    cam.set_angles(0.0, 0.0)
    cam.target = [0.0, 0.0, 0.0]
    cam.distance = 100.0
    vh = 500.0
    world_per_px = (2.0 * 100.0 * np.tan(np.radians(20.0))) / vh
    cam.pan(50.0, -25.0, viewport_h=vh)
    assert np.allclose(cam.target, [-50.0 * world_per_px, -25.0 * world_per_px, 0.0], atol=1e-4)

    # Cursor-anchored zoom keeps the focal-plane point under cursor stationary
    cam.set_angles(25.0, 35.0)
    cam.target = [2.0, -1.0, 3.0]
    cam.distance = 80.0
    vw, vh, mx, my = 800.0, 600.0, 620.0, 180.0
    half_h = np.tan(np.radians(cam.fov_deg * 0.5))
    ndc_x = (mx / vw) * 2.0 - 1.0
    ndc_y = 1.0 - (my / vh) * 2.0
    _, right, up, _ = cam.basis()
    p_before = np.array(cam.target) + (right * (ndc_x * (vw / vh) * half_h) + up * (ndc_y * half_h)) * cam.distance
    cam.zoom_at(3.0, mx, my, vw, vh)
    p_after = np.array(cam.target) + (right * (ndc_x * (vw / vh) * half_h) + up * (ndc_y * half_h)) * cam.distance
    assert np.allclose(p_before, p_after, atol=1e-4), f"Zoom drifted cursor point: {p_before} vs {p_after}"

    # Clamped zoom at minimum distance must NOT slide target sideways
    cam.distance = 1.5
    t_before = list(cam.target)
    cam.zoom_at(5.0, 750.0, 50.0, vw, vh)
    assert cam.distance == 1.5
    assert np.allclose(cam.target, t_before, atol=1e-6)


def test_gpu_batch_matches_single_sample_and_denoiser_preserves_silkscreen():
    engine = RTXRaytracerEngine()
    if not engine.gpu_available:
        pytest.skip("No WGPU hardware GPU adapter available")

    # Build a synthetic flat green solder mask with a crisp white silkscreen bar on top
    from ohmies.raytracer.glb_loader import Material, finalize_scene
    mats = [
        Material(name="solder_mask", base_color=(0.04, 0.30, 0.12), metallic=0.0, roughness=0.35, kind=1),
        Material(name="silkscreen", base_color=(0.95, 0.95, 0.95), metallic=0.0, roughness=0.85, kind=4),
    ]
    tris = [
        [[-10.0, 0.0, -10.0], [-10.0, 0.0, 10.0], [10.0, 0.0, 10.0]],
        [[-10.0, 0.0, -10.0], [10.0, 0.0, 10.0], [10.0, 0.0, -10.0]],
        [[-0.8, 0.02, -4.0], [-0.8, 0.02, 4.0], [0.8, 0.02, 4.0]],
        [[-0.8, 0.02, -4.0], [0.8, 0.02, 4.0], [0.8, 0.02, -4.0]],
    ]
    pos = np.array(tris, dtype=np.float32)
    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (4, 3, 1))
    col = np.full((4, 3), -1.0, dtype=np.float32)
    mid = np.array([0, 0, 1, 1], dtype=np.uint32)
    sc = finalize_scene(pos, nrm, col, mid, mats, source_label="silk_edge_test", center_scene=False)
    engine.load_scene(sc)

    cam = CameraState(yaw_deg=0.0, pitch_deg=89.95, distance=18.0, fov_deg=36.0)
    settings = RenderSettings(width=192, height=192, max_bounces=2, max_spp=64, denoise_strength=0.78, denoise_radius=2)

    # 1. Batched samples_per_pass=4 must match 4 sequential single-sample passes numerically
    img_b4, st_b4 = engine.render_frame(cam, settings, reset=True, samples_per_pass=4, measure_gpu=False)
    assert st_b4.spp == 4
    img_s1, st_s1 = engine.render_frame(cam, settings, reset=True, samples_per_pass=1, measure_gpu=False)
    for _ in range(3):
        img_s1, st_s1 = engine.render_frame(cam, settings, reset=False, samples_per_pass=1, measure_gpu=False)
    assert st_s1.spp == 4
    max_diff = int(np.max(np.abs(img_b4[:, :, :3].astype(np.int16) - img_s1[:, :, :3].astype(np.int16))))
    assert max_diff <= 2, f"Batched 4 SPP diverged from 4x1 SPP: max_diff={max_diff}"

    # 2. Silkscreen vertical edge must stay razor-sharp even with denoiser ON at 1 SPP
    settings_on = RenderSettings(width=192, height=192, max_bounces=2, max_spp=64, denoise_strength=0.85, denoise_radius=2)
    settings_off = RenderSettings(width=192, height=192, max_bounces=2, max_spp=64, denoise_strength=0.0, denoise_radius=2)
    on_1, _ = engine.render_frame(cam, settings_on, reset=True, samples_per_pass=1, measure_gpu=False)
    off_1, _ = engine.render_frame(cam, settings_off, reset=True, samples_per_pass=1, measure_gpu=False)
    row_on = on_1[96, :, 0].astype(np.float32)
    row_off = off_1[96, :, 0].astype(np.float32)
    # Peak horizontal red-channel edge gradient across the white-on-green boundary
    assert np.max(np.abs(np.diff(row_on))) >= 0.85 * np.max(np.abs(np.diff(row_off))), "Denoiser blurred coplanar silkscreen edge!"

    # 3. At 64 SPP, edge-guarded denoiser must dramatically reduce flat-surface grain while keeping silkscreen razor sharp
    for i in range(16):
        on_64, _ = engine.render_frame(cam, settings_on, reset=(i == 0), samples_per_pass=4, measure_gpu=False)
    off_64, _ = engine.render_frame(cam, settings_off, reset=False, samples_per_pass=0, measure_gpu=False)
    grad_on_64 = float(np.max(np.abs(np.diff(on_64[96, :, 0].astype(np.float32)))))
    grad_off_64 = float(np.max(np.abs(np.diff(off_64[96, :, 0].astype(np.float32)))))
    assert grad_on_64 >= 0.90 * grad_off_64, f"Denoiser softened silkscreen edge at 64 SPP: {grad_on_64} vs {grad_off_64}"
    grain_on = float(np.std(np.diff(on_64[40:70, 10:50, 1].astype(np.float32), axis=1)))
    grain_off = float(np.std(np.diff(off_64[40:70, 10:50, 1].astype(np.float32), axis=1)))
    assert grain_on <= 0.65 * grain_off, f"Expected cleaner flat solder mask with denoiser ON: {grain_on:.3f} vs {grain_off:.3f}"


def test_interactive_mode_zero_grain_and_zoom_dof_autofocus():
    engine = RTXRaytracerEngine()
    if not engine.gpu_available:
        pytest.skip("No WGPU hardware GPU adapter available")

    from ohmies.raytracer.glb_loader import Material, finalize_scene
    mats = [
        Material(name="solder_mask", base_color=(0.04, 0.30, 0.12), metallic=0.0, roughness=0.35, kind=1),
        Material(name="silkscreen", base_color=(0.95, 0.95, 0.95), metallic=0.0, roughness=0.85, kind=4),
    ]
    tris = [
        [[-10.0, 0.0, -10.0], [-10.0, 0.0, 10.0], [10.0, 0.0, 10.0]],
        [[-10.0, 0.0, -10.0], [10.0, 0.0, 10.0], [10.0, 0.0, -10.0]],
        [[-0.8, 0.02, -4.0], [-0.8, 0.02, 4.0], [0.8, 0.02, 4.0]],
        [[-0.8, 0.02, -4.0], [0.8, 0.02, 4.0], [0.8, 0.02, -4.0]],
    ]
    pos = np.array(tris, dtype=np.float32)
    nrm = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (4, 3, 1))
    col = np.full((4, 3), -1.0, dtype=np.float32)
    mid = np.array([0, 0, 1, 1], dtype=np.uint32)
    sc = finalize_scene(pos, nrm, col, mid, mats, source_label="interactive_test", center_scene=False)
    engine.load_scene(sc)

    cam = CameraState(yaw_deg=0.0, pitch_deg=89.95, distance=18.0, fov_deg=36.0)
    settings = RenderSettings(width=192, height=192, max_bounces=2, max_spp=64, denoise_strength=0.78, denoise_radius=2)

    # 1. Interactive preview must be deterministic and virtually noise-free on flat solder mask
    f1, _ = engine.render_frame(cam, settings, reset=True, samples_per_pass=1, measure_gpu=False, interactive=True)
    f2, _ = engine.render_frame(cam, settings, reset=True, samples_per_pass=1, measure_gpu=False, interactive=True)
    assert np.array_equal(f1, f2), "Interactive mode must be deterministic"
    flat_patch = f1[40:70, 10:50, :3].astype(np.float32)
    # Pixel-to-pixel horizontal noise (ignoring smooth RGB channel separation / lighting gradient)
    hf_noise = float(np.std(np.diff(flat_patch, axis=1)))
    assert hf_noise < 1.0, f"Expected zero-grain interactive flat region, got hf_noise={hf_noise:.2f}"

    # 2. Zoomed-in DoF with a huge raw aperture must still autofocus & clamp safely so text stays sharp
    cam_dof = CameraState(yaw_deg=0.0, pitch_deg=89.95, distance=15.0, target=[0.0, 4.0, 0.0], fov_deg=36.0, aperture=2.5)
    cam_sharp = CameraState(yaw_deg=0.0, pitch_deg=89.95, distance=15.0, target=[0.0, 4.0, 0.0], fov_deg=36.0, aperture=0.0)
    for i in range(4):
        img_dof, _ = engine.render_frame(cam_dof, settings, reset=(i == 0), samples_per_pass=4, measure_gpu=False)
    for i in range(4):
        img_sharp, _ = engine.render_frame(cam_sharp, settings, reset=(i == 0), samples_per_pass=4, measure_gpu=False)
    grad_dof = float(np.max(np.abs(np.diff(img_dof[96, :, 0].astype(np.float32)))))
    grad_sharp = float(np.max(np.abs(np.diff(img_sharp[96, :, 0].astype(np.float32)))))
    assert grad_dof >= 0.70 * grad_sharp, f"Zoomed DoF blurred focused surface: {grad_dof} vs {grad_sharp}"
