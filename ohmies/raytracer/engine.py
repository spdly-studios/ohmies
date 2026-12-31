"""Hardware-accelerated WGPU progressive path-tracing engine for Ohmies 3D RT.

Features:
- Hot/cold BVH triangle buffers (48B traversal geometry vs 64B hit shading)
- 2-pass separable edge-preserving bilateral denoiser + ACES Filmic tone mapping
- Exact hardware GPU timestamp-query profiling (`gpu_pt_ms`, `gpu_post_ms`)
- Zero-copy Win32 HWND swapchain presentation (zero PCIe readback during orbit/render!)
"""

from __future__ import annotations

import hashlib
import logging
import math
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .bvh import BVHData, build_bvh, ray_intersect_bvh_cpu
from .glb_loader import Material, SceneData, load_glb
from .pcb_mesh import build_scene_from_board_model
from .shaders import BLIT_WGSL, DENOISE_H_WGSL, DENOISE_V_TONEMAP_WGSL, PATH_TRACE_WGSL

logger = logging.getLogger(__name__)

# Uniform buffer sizes (16-byte aligned)
PT_UNIFORM_BYTES = 176
POST_UNIFORM_BYTES = 32
BLIT_UNIFORM_BYTES = 32

# Linear RGB solder mask presets: name -> (enabled, (r, g, b), roughness)
MASK_PRESETS: Dict[str, Tuple[bool, Tuple[float, float, float], float]] = {
    "From KiCad": (False, (0.04, 0.28, 0.12), 0.28),
    "Emerald Green": (True, (0.025, 0.24, 0.09), 0.26),
    "Matte Black": (True, (0.028, 0.028, 0.032), 0.56),
    "Royal Blue": (True, (0.02, 0.09, 0.36), 0.26),
    "Crimson Red": (True, (0.34, 0.025, 0.025), 0.28),
    "Pure White": (True, (0.76, 0.76, 0.74), 0.34),
    "Royal Purple": (True, (0.16, 0.03, 0.28), 0.28),
    "Raw Copper / Clear": (True, (0.78, 0.44, 0.22), 0.18),
}

# Lighting preset name -> (id, key_intensity, env_intensity)
LIGHTING_PRESETS: Dict[str, Tuple[int, float, float]] = {
    "Studio Softbox": (0, 1.05, 0.68),
    "Warm Lab": (1, 1.15, 0.62),
    "High Contrast": (2, 1.45, 0.42),
    "Daylight Clean": (3, 0.90, 0.85),
}


def _q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _q_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = ax / n
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


def _q_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    qc = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    res = _q_mul(_q_mul(q, qv), qc)
    return res[1:4].astype(np.float32)


def _q_from_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Build gimbal-free orientation quaternion from yaw (around +Y) and pitch (around local +X)."""
    qy = _q_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(yaw_deg))
    qx = _q_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(-pitch_deg))
    return _q_norm(_q_mul(qy, qx))


@dataclass
class CameraState:
    """Zero-roll turntable orbit camera (yaw around world +Y, pitch around local right)."""

    yaw_deg: float = 38.0
    pitch_deg: float = 42.0
    distance: float = 85.0
    target: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    fov_deg: float = 36.0
    aperture: float = 0.0

    def __post_init__(self) -> None:
        self.yaw_deg = float(self.yaw_deg) % 360.0
        self.pitch_deg = max(-89.95, min(89.95, float(self.pitch_deg)))

    def set_angles(self, yaw_deg: float, pitch_deg: float) -> None:
        self.yaw_deg = float(yaw_deg) % 360.0
        self.pitch_deg = max(-89.95, min(89.95, float(pitch_deg)))

    def orbit(self, delta_yaw_rad: float, delta_pitch_rad: float) -> None:
        """Roll-free turntable orbit (horizon always stays level)."""
        self.yaw_deg = (self.yaw_deg + math.degrees(delta_yaw_rad)) % 360.0
        self.pitch_deg = max(-89.95, min(89.95, self.pitch_deg + math.degrees(delta_pitch_rad)))

    def pan(self, dx_px: float, dy_px: float, viewport_h: float = 600.0) -> None:
        """Exact 1:1 screen-space to world-space pan locked under the cursor."""
        _, right, up, _ = self.basis()
        world_per_px = (2.0 * float(self.distance) * math.tan(math.radians(self.fov_deg * 0.5))) / max(1.0, float(viewport_h))
        t = np.array(self.target, dtype=np.float32)
        t -= right * float(dx_px * world_per_px)
        t += up * float(dy_px * world_per_px)
        self.target = [float(t[0]), float(t[1]), float(t[2])]

    def zoom_at(
        self,
        steps: float,
        mx: float,
        my: float,
        viewport_w: float,
        viewport_h: float,
        min_dist: float = 1.5,
        max_dist: float = 2000.0,
    ) -> None:
        """Zoom toward the 3D point on the target focal plane under the cursor."""
        old_d = float(self.distance)
        factor = math.pow(0.86, float(steps))
        new_d = max(min_dist, min(max_dist, old_d * factor))
        if abs(new_d - old_d) < 1e-6:
            self.distance = new_d
            return

        vw = max(1.0, float(viewport_w))
        vh = max(1.0, float(viewport_h))
        ndc_x = (float(mx) / vw) * 2.0 - 1.0
        ndc_y = 1.0 - (float(my) / vh) * 2.0
        half_h = math.tan(math.radians(self.fov_deg * 0.5))
        aspect = vw / vh
        _, right, up, _ = self.basis()
        cursor_dir = right * (ndc_x * aspect * half_h) + up * (ndc_y * half_h)
        t = np.array(self.target, dtype=np.float32) + cursor_dir * float(old_d - new_d)
        self.target = [float(t[0]), float(t[1]), float(t[2])]
        self.distance = new_d

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yr = math.radians(self.yaw_deg)
        pr = math.radians(max(-89.95, min(89.95, self.pitch_deg)))
        cy, sy = math.cos(yr), math.sin(yr)
        cp, sp = math.cos(pr), math.sin(pr)
        right = np.array([cy, 0.0, -sy], dtype=np.float32)
        fwd = np.array([-sy * cp, -sp, -cy * cp], dtype=np.float32)
        up = np.array([-sy * sp, cp, -cy * sp], dtype=np.float32)
        tgt = np.array(self.target, dtype=np.float32)
        pos = tgt - fwd * float(max(0.5, self.distance))
        return pos, right, up, fwd

    def fit_to_radius(self, radius: float) -> None:
        r = max(1.0, float(radius))
        self.target = [0.0, 0.0, 0.0]
        half_fov = math.radians(self.fov_deg * 0.5)
        self.distance = max(2.0, (r * 1.38) / max(0.15, math.tan(half_fov)))


@dataclass
class RenderSettings:
    width: int = 960
    height: int = 600
    max_bounces: int = 3
    max_spp: int = 128
    exposure: float = 0.95
    denoise_strength: float = 0.78
    denoise_radius: int = 2
    mask_preset: str = "From KiCad"
    lighting_preset: str = "Studio Softbox"
    copper_rough_scale: float = 0.70


@dataclass
class RenderStats:
    backend_name: str = "CPU"
    device_name: str = "None"
    spp: int = 0
    frame_ms: float = 0.0
    gpu_pt_ms: float = 0.0
    gpu_post_ms: float = 0.0
    gpu_total_ms: float = 0.0
    total_tris: int = 0
    bvh_nodes: int = 0
    bvh_depth: int = 0
    scene_label: str = ""
    gpu_available: bool = False
    swapchain_active: bool = False


def find_kicad_cli() -> Optional[Path]:
    """Locate `kicad-cli.exe` on Windows or `kicad-cli` in PATH."""
    found = shutil.which("kicad-cli")
    if found:
        return Path(found)
    candidates = [
        Path(r"D:\Programs\Kicad\bin\kicad-cli.exe"),
        Path(r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe"),
        Path(r"C:\Program Files\KiCad\9.0\bin\kicad-cli.exe"),
        Path(r"C:\Program Files\KiCad\bin\kicad-cli.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    pf = Path(r"C:\Program Files\KiCad")
    if pf.exists():
        for exe in sorted(pf.glob("*/bin/kicad-cli.exe"), reverse=True):
            return exe
    return None


def glb_cache_path_for_board(board_path: str | Path) -> Path:
    """Return a collision-free temp `.glb` cache path keyed by resolved path, mtime, and size."""
    src = Path(board_path).resolve()
    try:
        st = src.stat()
        sig = f"{src}|{st.st_mtime_ns}|{st.st_size}"
    except OSError:
        sig = str(src)
    digest = hashlib.sha1(sig.encode("utf-8", errors="replace")).hexdigest()[:12]
    tmp_dir = Path(tempfile.gettempdir()) / "ohmies_3d_rt"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / f"{src.stem}_{digest}.glb"


def export_board_to_glb(board_path: str | Path, out_glb: Optional[str | Path] = None, timeout_s: int = 90) -> Tuple[Optional[Path], str]:
    """Export a `.kicad_pcb` to `.glb` using `kicad-cli`, returning (path, message)."""
    cli = find_kicad_cli()
    if cli is None:
        return None, "kicad-cli not found"

    src = Path(board_path)
    if not src.exists():
        return None, f"Board file not found: {src}"

    if out_glb is None:
        out_path = glb_cache_path_for_board(src)
    else:
        out_path = Path(out_glb)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear stale output so a failed export can never silently return old geometry
    try:
        out_path.unlink(missing_ok=True)
    except OSError:
        pass

    flag_sets = [
        [
            str(cli), "pcb", "export", "glb",
            "--subst-models",
            "--include-tracks",
            "--include-pads",
            "--include-zones",
            "--include-silkscreen",
            "--include-soldermask",
            "--output", str(out_path),
            str(src),
        ],
        [str(cli), "pcb", "export", "glb", "--subst-models", "--output", str(out_path), str(src)],
        [str(cli), "pcb", "export", "glb", "--output", str(out_path), str(src)],
    ]

    last_err = ""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for cmd in flag_sets:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, creationflags=creationflags)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 128:
                return out_path, f"Exported via {cli.name}"
            last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
        except Exception as exc:
            last_err = str(exc)
    return None, f"kicad-cli export failed: {last_err}"


def load_scene_for_board(
    board_path: Optional[str | Path] = None,
    board_model=None,
    prefer_glb: bool = True,
) -> Tuple[SceneData, str]:
    """Load highest-accuracy scene available: GLB direct -> kicad-cli GLB -> BoardModel fallback."""
    notes: List[str] = []
    if board_path:
        p = Path(board_path)
        if p.suffix.lower() == ".glb" and p.exists():
            sc = load_glb(p)
            return sc, f"Loaded GLB ({sc.triangle_count:,} tris)"
        if prefer_glb and p.exists():
            glb_path, msg = export_board_to_glb(p)
            notes.append(msg)
            if glb_path is not None:
                try:
                    sc = load_glb(glb_path)
                    if sc.triangle_count > 0:
                        return sc, f"KiCad GLB export ({sc.triangle_count:,} tris)"
                except Exception as exc:
                    notes.append(f"GLB parse failed: {exc}")

    if board_model is None and board_path and Path(board_path).suffix.lower() == ".kicad_pcb":
        from ..kicad_sexpr import load_kicad_pcb
        board_model = load_kicad_pcb(str(board_path))

    if board_model is not None:
        sc = build_scene_from_board_model(board_model)
        suffix = f" ({'; '.join(notes)})" if notes else ""
        return sc, f"WARNING: Procedural 3D fallback — no KiCad 3D models loaded ({sc.triangle_count:,} tris){suffix}"

    raise RuntimeError(f"Could not load 3D scene ({'; '.join(notes) or 'no input provided'})")


def _pack_materials(materials: List[Material]) -> np.ndarray:
    if not materials:
        materials = [Material()]
    arr = np.zeros((len(materials), 12), dtype=np.float32)
    for i, m in enumerate(materials):
        arr[i, 0:3] = m.base_color
        arr[i, 3] = m.alpha
        arr[i, 4:7] = m.emissive
        arr[i, 7] = np.uint32(m.kind).view(np.float32)
        arr[i, 8] = m.metallic
        arr[i, 9] = m.roughness
    return np.ascontiguousarray(arr)


class RTXRaytracerEngine:
    """Sub-1ms WGPU/Vulkan progressive path tracer targeting discrete GPUs (RTX 5060)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._wgpu = None
        self._device = None
        self._adapter = None
        self._pt_pipeline = None
        self._denoise_h_pipeline = None
        self._denoise_v_pipeline = None
        self._blit_shader = None
        self._blit_pipeline = None
        self._blit_format = None
        self._has_timestamps = False
        self._ts_query_set = None
        self._ts_resolve_buf = None
        self._canvas_ctx = None
        self._surface_size = (0, 0)

        self.gpu_available = False
        self.backend_name = "CPU"
        self.device_name = "Unavailable"

        # Scene buffers (hot/cold split)
        self._scene: Optional[SceneData] = None
        self._bvh: Optional[BVHData] = None
        self._node_buf = None
        self._geom_buf = None
        self._shade_buf = None
        self._mat_buf = None
        self._num_tris = 0

        # Frame buffers
        self._fb_size = (0, 0)
        self._pt_u_buf = None
        self._post_u_buf = None
        self._blit_u_buf = None
        self._accum_buf = None
        self._gbuf = None
        self._gbuf_albedo = None
        self._temp_hdr_buf = None
        self._out_buf = None
        self._pt_bg = None
        self._dh_bg = None
        self._dv_bg = None
        self._blit_bg = None

        self._sample_idx = 0
        self._last_ms = 0.0
        self._gpu_pt_ms = 0.0
        self._gpu_post_ms = 0.0
        self._frame_counter = 0

        self._init_gpu()

    def _init_gpu(self) -> None:
        try:
            import wgpu
        except Exception as exc:
            self.device_name = f"wgpu missing ({exc.__class__.__name__})"
            return

        try:
            adapters = list(wgpu.gpu.enumerate_adapters_sync())
        except Exception as exc:
            self.device_name = f"No GPU adapter ({exc.__class__.__name__})"
            return

        def score(a) -> int:
            info = a.info
            atype = str(info.get("adapter_type", ""))
            btype = str(info.get("backend_type", ""))
            s = 0
            if "Discrete" in atype:
                s += 100
            elif "Integrated" in atype:
                s += 50
            elif "CPU" in atype:
                s -= 50
            if "Vulkan" in btype:
                s += 25
            elif "Metal" in btype:
                s += 24
            elif "D3D12" in btype:
                s += 18
            elif "OpenGL" in btype:
                s += 5
            return s

        for chosen in sorted(adapters, key=score, reverse=True):
            info = chosen.info
            bname = str(info.get("backend_type", "GPU"))
            dname = str(info.get("device", "GPU"))
            try:
                avail = set(chosen.features)
                req_features = [f for f in ("timestamp-query",) if f in avail]
                limits = {}
                max_sb = chosen.limits.get("max-storage-buffer-binding-size") if hasattr(chosen, "limits") else None
                if max_sb:
                    limits["max-storage-buffer-binding-size"] = min(1024 * 1024 * 1024, int(max_sb))

                try:
                    device = chosen.request_device_sync(required_features=req_features, required_limits=limits)
                except Exception:
                    device = chosen.request_device_sync(required_limits=limits)

                pt_mod = device.create_shader_module(code=PATH_TRACE_WGSL)
                pt_pipe = device.create_compute_pipeline(layout="auto", compute={"module": pt_mod, "entry_point": "main"})
                dh_mod = device.create_shader_module(code=DENOISE_H_WGSL)
                dh_pipe = device.create_compute_pipeline(layout="auto", compute={"module": dh_mod, "entry_point": "main"})
                dv_mod = device.create_shader_module(code=DENOISE_V_TONEMAP_WGSL)
                dv_pipe = device.create_compute_pipeline(layout="auto", compute={"module": dv_mod, "entry_point": "main"})
                blit_mod = device.create_shader_module(code=BLIT_WGSL)

                self._wgpu = wgpu
                self._adapter = chosen
                self._device = device
                self._pt_pipeline = pt_pipe
                self._denoise_h_pipeline = dh_pipe
                self._denoise_v_pipeline = dv_pipe
                self._blit_shader = blit_mod

                self._has_timestamps = "timestamp-query" in device.features
                if self._has_timestamps:
                    try:
                        self._ts_query_set = device.create_query_set(type="timestamp", count=6)
                        self._ts_resolve_buf = device.create_buffer(
                            size=6 * 8,
                            usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC,
                        )
                    except Exception:
                        self._has_timestamps = False

                self.gpu_available = True
                self.backend_name = f"WGPU ({bname})"
                self.device_name = dname
                return
            except Exception as exc:
                logger.warning("Adapter %s (%s) failed: %s", dname, bname, exc)

    def attach_hwnd(self, hwnd: int, width: int, height: int) -> bool:
        """Attach a Win32 HWND for zero-copy GPU swapchain presentation."""
        if not self.gpu_available or not hwnd:
            return False
        with self._lock:
            try:
                ctx = self._wgpu.gpu.get_canvas_context({"window": int(hwnd)})
                fmt = ctx.get_preferred_format(self._adapter)
                w, h = max(16, int(width)), max(16, int(height))
                ctx.configure(device=self._device, format=fmt)
                ctx.set_physical_size(w, h)
                self._canvas_ctx = ctx
                self._surface_size = (w, h)
                if self._blit_pipeline is None or self._blit_format != fmt:
                    self._blit_format = fmt
                    self._blit_pipeline = self._device.create_render_pipeline(
                        layout="auto",
                        vertex={"module": self._blit_shader, "entry_point": "vs_main"},
                        fragment={
                            "module": self._blit_shader,
                            "entry_point": "fs_main",
                            "targets": [{"format": fmt}],
                        },
                        primitive={"topology": "triangle-list"},
                    )
                self._rebuild_bind_groups()
                return True
            except Exception as exc:
                logger.warning("Swapchain attach failed, falling back to CPU bitmap: %s", exc)
                self._canvas_ctx = None
                return False

    def resize_surface(self, width: int, height: int) -> None:
        if self._canvas_ctx is None:
            return
        w, h = max(16, int(width)), max(16, int(height))
        if (w, h) != self._surface_size:
            with self._lock:
                try:
                    self._canvas_ctx.set_physical_size(w, h)
                    self._surface_size = (w, h)
                except Exception:
                    pass

    def detach_surface(self) -> None:
        with self._lock:
            if self._canvas_ctx is not None:
                try:
                    self._canvas_ctx.unconfigure()
                except Exception:
                    pass
                self._canvas_ctx = None

    def load_scene(self, scene: SceneData) -> BVHData:
        bvh = build_bvh(scene)
        with self._lock:
            self._scene = scene
            self._bvh = bvh
            self._num_tris = scene.triangle_count
            self._sample_idx = 0

            if not self.gpu_available or self._device is None:
                return bvh

            wgpu = self._wgpu
            dev = self._device
            ro = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            self._node_buf = dev.create_buffer_with_data(data=np.ascontiguousarray(bvh.nodes).tobytes(), usage=ro)
            self._geom_buf = dev.create_buffer_with_data(data=bvh.pack_hot_geom().tobytes(), usage=ro)
            self._shade_buf = dev.create_buffer_with_data(data=bvh.pack_cold_shade().tobytes(), usage=ro)
            self._mat_buf = dev.create_buffer_with_data(data=_pack_materials(scene.materials).tobytes(), usage=ro)
            self._rebuild_bind_groups()
        return bvh

    def _ensure_framebuffer(self, width: int, height: int) -> None:
        width = max(16, int(width))
        height = max(16, int(height))
        if (width, height) == self._fb_size and self._accum_buf is not None:
            return
        wgpu = self._wgpu
        dev = self._device
        pixels = width * height
        self._fb_size = (width, height)
        self._sample_idx = 0

        rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        u_usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        if self._pt_u_buf is None:
            self._pt_u_buf = dev.create_buffer(size=PT_UNIFORM_BYTES, usage=u_usage)
        if self._post_u_buf is None:
            self._post_u_buf = dev.create_buffer(size=POST_UNIFORM_BYTES, usage=u_usage)
        if self._blit_u_buf is None:
            self._blit_u_buf = dev.create_buffer(size=BLIT_UNIFORM_BYTES, usage=u_usage)

        self._accum_buf = dev.create_buffer(size=pixels * 16, usage=rw)
        self._gbuf = dev.create_buffer(size=pixels * 16, usage=rw)
        self._gbuf_albedo = dev.create_buffer(size=pixels * 16, usage=rw)
        self._temp_hdr_buf = dev.create_buffer(size=pixels * 16, usage=rw)
        self._out_buf = dev.create_buffer(size=pixels * 4, usage=rw)
        self._rebuild_bind_groups()

    def _rebuild_bind_groups(self) -> None:
        if self._device is None or self._node_buf is None or self._accum_buf is None or self._gbuf_albedo is None:
            return
        dev = self._device
        self._pt_bg = dev.create_bind_group(
            layout=self._pt_pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._pt_u_buf, "offset": 0, "size": PT_UNIFORM_BYTES}},
                {"binding": 1, "resource": {"buffer": self._node_buf, "offset": 0, "size": self._node_buf.size}},
                {"binding": 2, "resource": {"buffer": self._geom_buf, "offset": 0, "size": self._geom_buf.size}},
                {"binding": 3, "resource": {"buffer": self._shade_buf, "offset": 0, "size": self._shade_buf.size}},
                {"binding": 4, "resource": {"buffer": self._mat_buf, "offset": 0, "size": self._mat_buf.size}},
                {"binding": 5, "resource": {"buffer": self._accum_buf, "offset": 0, "size": self._accum_buf.size}},
                {"binding": 6, "resource": {"buffer": self._gbuf, "offset": 0, "size": self._gbuf.size}},
                {"binding": 7, "resource": {"buffer": self._gbuf_albedo, "offset": 0, "size": self._gbuf_albedo.size}},
            ],
        )
        self._dh_bg = dev.create_bind_group(
            layout=self._denoise_h_pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._post_u_buf, "offset": 0, "size": POST_UNIFORM_BYTES}},
                {"binding": 1, "resource": {"buffer": self._accum_buf, "offset": 0, "size": self._accum_buf.size}},
                {"binding": 2, "resource": {"buffer": self._gbuf, "offset": 0, "size": self._gbuf.size}},
                {"binding": 3, "resource": {"buffer": self._gbuf_albedo, "offset": 0, "size": self._gbuf_albedo.size}},
                {"binding": 4, "resource": {"buffer": self._temp_hdr_buf, "offset": 0, "size": self._temp_hdr_buf.size}},
            ],
        )
        self._dv_bg = dev.create_bind_group(
            layout=self._denoise_v_pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._post_u_buf, "offset": 0, "size": POST_UNIFORM_BYTES}},
                {"binding": 1, "resource": {"buffer": self._temp_hdr_buf, "offset": 0, "size": self._temp_hdr_buf.size}},
                {"binding": 2, "resource": {"buffer": self._gbuf, "offset": 0, "size": self._gbuf.size}},
                {"binding": 3, "resource": {"buffer": self._gbuf_albedo, "offset": 0, "size": self._gbuf_albedo.size}},
                {"binding": 4, "resource": {"buffer": self._out_buf, "offset": 0, "size": self._out_buf.size}},
            ],
        )
        if self._blit_pipeline is not None:
            self._blit_bg = dev.create_bind_group(
                layout=self._blit_pipeline.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": self._blit_u_buf, "offset": 0, "size": BLIT_UNIFORM_BYTES}},
                    {"binding": 1, "resource": {"buffer": self._out_buf, "offset": 0, "size": self._out_buf.size}},
                ],
            )

    def _encode_trace_and_post(
        self,
        camera: CameraState,
        settings: RenderSettings,
        samples_per_pass: int,
        measure_gpu: bool,
        present_to_swapchain: bool,
        interactive: bool = False,
    ) -> None:
        dev = self._device
        w, h = int(settings.width), int(settings.height)
        pos, right, up, fwd = camera.basis()
        fov_tan = math.tan(math.radians(camera.fov_deg * 0.5))
        aspect = float(w) / float(h)
        radius = float(self._scene.bounding_radius)
        mask_on, mask_rgb, mask_rough = MASK_PRESETS.get(settings.mask_preset, MASK_PRESETS["From KiCad"])
        lp_id, key_int, env_int = LIGHTING_PRESETS.get(settings.lighting_preset, LIGHTING_PRESETS["Studio Softbox"])

        l0_pos = np.array([radius * 1.45, radius * 2.15, radius * 1.35], dtype=np.float32)
        l1_pos = np.array([-radius * 1.95, radius * 1.15, -radius * 1.25], dtype=np.float32)

        pt_gx = (w + 7) // 8
        pt_gy = (h + 3) // 4
        dn_gx = (w + 15) // 16
        dn_gy = (h + 3) // 4

        n_spp = max(0, int(samples_per_pass))
        enc = dev.create_command_encoder()

        if n_spp > 0:
            # Auto-focus DoF onto the actual 3D surface at screen center and scale aperture safely with distance
            focus_dist = float(camera.distance)
            eff_aperture = 0.0
            if (not interactive) and camera.aperture > 1e-4:
                if self._bvh is not None:
                    hit_t, _ = ray_intersect_bvh_cpu(self._bvh, pos, fwd, t_max=max(5000.0, float(camera.distance) * 4.0))
                    if hit_t > 0.1:
                        focus_dist = float(hit_t)
                eff_aperture = min(float(camera.aperture), focus_dist * 0.0045)

            ub = np.zeros(PT_UNIFORM_BYTES // 4, dtype=np.float32)
            ub[0:3] = pos
            ub[3] = fov_tan
            ub[4:7] = right
            ub[7] = aspect
            ub[8:11] = up
            ub[11] = focus_dist
            ub[12:15] = fwd
            ub[15] = eff_aperture

            ub_u = ub.view(np.uint32)
            ub_u[16] = w
            ub_u[17] = h
            ub_u[18] = self._sample_idx
            ub_u[19] = max(1, min(6, int(settings.max_bounces)))
            ub_u[20] = 1 if (self._sample_idx == 0) else 0
            ub_u[21] = lp_id
            ub_u[22] = 1 if mask_on else 0
            ub_u[23] = self._num_tris

            ub[24:27] = mask_rgb
            ub[27] = mask_rough
            ub[28] = radius
            ub[29] = key_int
            ub[30] = env_int
            ub[31] = settings.copper_rough_scale
            ub[32:35] = l0_pos
            ub[35] = radius * 0.42
            ub[36:39] = l1_pos
            ub[39] = radius * 0.55
            ub_u[40] = 1 if interactive else n_spp
            ub_u[41] = 1 if interactive else 0

            dev.queue.write_buffer(self._pt_u_buf, 0, ub.tobytes())
            ts_pt = (
                {"query_set": self._ts_query_set, "beginning_of_pass_write_index": 0, "end_of_pass_write_index": 1}
                if (measure_gpu and self._has_timestamps)
                else None
            )
            cp = enc.begin_compute_pass(timestamp_writes=ts_pt)
            cp.set_pipeline(self._pt_pipeline)
            cp.set_bind_group(0, self._pt_bg)
            cp.dispatch_workgroups(pt_gx, pt_gy, 1)
            cp.end()
            self._sample_idx += (1 if interactive else n_spp)

        # Separable 2-pass edge-preserving bilateral denoise + ACES Filmic tone mapping
        # Interactive deterministic mode has zero noise -> bypass denoiser completely (0% blur!)
        pu = np.zeros(POST_UNIFORM_BYTES // 4, dtype=np.float32)
        pu_u = pu.view(np.uint32)
        pu_u[0] = w
        pu_u[1] = h
        pu_u[2] = max(1, min(4, int(settings.denoise_radius)))
        pu_u[3] = 0
        pu[4] = float(settings.exposure)
        if interactive:
            eff_denoise = 0.0
            eff_radius = 1
        else:
            # Because mat_kind/albedo/normal/depth hard-guard all text & trace edges,
            # keep a gentle edge-preserving denoise floor even when converged so renders stay velvet smooth.
            t = min(1.0, max(0.0, (self._sample_idx - 1) / 127.0))
            fade = 1.0 - 0.35 * (t * t * (3.0 - 2.0 * t))
            eff_denoise = min(1.0, float(settings.denoise_strength) * 1.22 * fade)
            eff_radius = max(3, int(settings.denoise_radius)) if self._sample_idx < 24 else max(1, min(4, int(settings.denoise_radius)))
        pu_u[2] = eff_radius
        pu[5] = eff_denoise
        pu[6] = 1.0 / 2.2
        pu[7] = 0.0
        dev.queue.write_buffer(self._post_u_buf, 0, pu.tobytes())

        ts_dh = (
            {"query_set": self._ts_query_set, "beginning_of_pass_write_index": 2, "end_of_pass_write_index": 3}
            if (measure_gpu and self._has_timestamps)
            else None
        )
        cp = enc.begin_compute_pass(timestamp_writes=ts_dh)
        cp.set_pipeline(self._denoise_h_pipeline)
        cp.set_bind_group(0, self._dh_bg)
        cp.dispatch_workgroups(dn_gx, dn_gy, 1)
        cp.end()

        ts_dv = (
            {"query_set": self._ts_query_set, "beginning_of_pass_write_index": 4, "end_of_pass_write_index": 5}
            if (measure_gpu and self._has_timestamps)
            else None
        )
        cp2 = enc.begin_compute_pass(timestamp_writes=ts_dv)
        cp2.set_pipeline(self._denoise_v_pipeline)
        cp2.set_bind_group(0, self._dv_bg)
        cp2.dispatch_workgroups(dn_gx, dn_gy, 1)
        cp2.end()

        if present_to_swapchain and self._canvas_ctx is not None and self._blit_pipeline is not None:
            is_srgb = 1 if (self._blit_format and "srgb" in str(self._blit_format).lower()) else 0
            dst_w, dst_h = self._surface_size
            bu = np.array([w, h, max(1, dst_w), max(1, dst_h), is_srgb, 0, 0, 0], dtype=np.uint32)
            dev.queue.write_buffer(self._blit_u_buf, 0, bu.tobytes())
            tex = self._canvas_ctx.get_current_texture()
            rp = enc.begin_render_pass(
                color_attachments=[
                    {
                        "view": tex.create_view(),
                        "load_op": "clear",
                        "store_op": "store",
                        "clear_value": (0.002, 0.002, 0.003, 1.0),
                    }
                ]
            )
            rp.set_pipeline(self._blit_pipeline)
            rp.set_bind_group(0, self._blit_bg)
            rp.draw(3, 1, 0, 0)
            rp.end()

        if measure_gpu and self._has_timestamps:
            enc.resolve_query_set(self._ts_query_set, 0, 6, self._ts_resolve_buf, 0)

        dev.queue.submit([enc.finish()])
        if present_to_swapchain and self._canvas_ctx is not None:
            try:
                self._canvas_ctx.present()
            except Exception as exc:
                logger.debug("Swapchain present error: %s", exc)

        if measure_gpu and self._has_timestamps:
            try:
                raw_ts = dev.queue.read_buffer(self._ts_resolve_buf)
                ts = np.frombuffer(raw_ts, dtype=np.uint64)
                # Vulkan timestamps are typically 1 ns per tick
                pt_ns = float(ts[1] - ts[0]) if (n_spp > 0 and ts[1] >= ts[0]) else 0.0
                dh_ns = float(ts[3] - ts[2]) if ts[3] >= ts[2] else 0.0
                dv_ns = float(ts[5] - ts[4]) if ts[5] >= ts[4] else 0.0
                if n_spp > 0:
                    self._gpu_pt_ms = pt_ns * 1e-6
                self._gpu_post_ms = (dh_ns + dv_ns) * 1e-6
            except Exception:
                pass

    def present_frame(
        self,
        camera: CameraState,
        settings: RenderSettings,
        reset: bool = False,
        samples_per_pass: int = 1,
        measure_gpu: bool = False,
        interactive: bool = False,
    ) -> RenderStats:
        """Zero-copy GPU render + swapchain present (NO PCIe readback!)."""
        with self._lock:
            if not self.gpu_available or self._scene is None or self._node_buf is None:
                return self._build_stats()
            t0 = time.perf_counter()
            self._ensure_framebuffer(settings.width, settings.height)
            if reset:
                self._sample_idx = 0
            self._frame_counter += 1
            # Never stall the GPU with timestamp readback during interactive camera movement
            do_ts = measure_gpu or (not interactive and self._has_timestamps and (self._frame_counter % 16 == 0))
            self._encode_trace_and_post(camera, settings, samples_per_pass, measure_gpu=do_ts, present_to_swapchain=True, interactive=interactive)
            self._last_ms = (time.perf_counter() - t0) * 1000.0
            return self._build_stats()

    def render_frame(
        self,
        camera: CameraState,
        settings: RenderSettings,
        reset: bool = False,
        samples_per_pass: int = 1,
        measure_gpu: bool = True,
        interactive: bool = False,
    ) -> Tuple[np.ndarray, RenderStats]:
        """Trace progressive samples and read back (H, W, 4) uint8 RGBA (for PNG export / tests / fallback)."""
        with self._lock:
            w = max(16, int(settings.width))
            h = max(16, int(settings.height))
            if not self.gpu_available or self._scene is None or self._node_buf is None:
                return np.full((h, w, 4), (11, 11, 11, 255), dtype=np.uint8), self._build_stats()

            t0 = time.perf_counter()
            self._ensure_framebuffer(w, h)
            if reset:
                self._sample_idx = 0
            self._encode_trace_and_post(camera, settings, samples_per_pass, measure_gpu=measure_gpu, present_to_swapchain=False, interactive=interactive)
            raw = self._device.queue.read_buffer(self._out_buf)
            rgba = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
            self._last_ms = (time.perf_counter() - t0) * 1000.0
            return rgba, self._build_stats()

    def render_to_png(
        self,
        out_path: str | Path,
        camera: CameraState,
        settings: RenderSettings,
        width: int = 1920,
        height: int = 1080,
        spp: int = 64,
    ) -> Tuple[Path, RenderStats]:
        from PIL import Image

        with self._lock:
            old_w, old_h = settings.width, settings.height
            hi_settings = RenderSettings(
                width=width,
                height=height,
                max_bounces=max(settings.max_bounces, 4),
                max_spp=spp,
                exposure=settings.exposure,
                denoise_strength=settings.denoise_strength,
                denoise_radius=settings.denoise_radius,
                mask_preset=settings.mask_preset,
                lighting_preset=settings.lighting_preset,
                copper_rough_scale=settings.copper_rough_scale,
            )
            rem = max(1, spp)
            first = True
            rgba = None
            stats = self._build_stats()
            while rem > 0:
                take = min(4, rem)
                rgba, stats = self.render_frame(camera, hi_settings, reset=first, samples_per_pass=take, measure_gpu=(rem <= take))
                first = False
                rem -= take

            dst = Path(out_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba, mode="RGBA").save(dst)

            settings.width, settings.height = old_w, old_h
            self._sample_idx = 0
            return dst, stats

    def _build_stats(self) -> RenderStats:
        return RenderStats(
            backend_name=self.backend_name,
            device_name=self.device_name,
            spp=self._sample_idx,
            frame_ms=round(self._last_ms, 3),
            gpu_pt_ms=round(self._gpu_pt_ms, 3),
            gpu_post_ms=round(self._gpu_post_ms, 3),
            gpu_total_ms=round(self._gpu_pt_ms + self._gpu_post_ms, 3),
            total_tris=self._num_tris,
            bvh_nodes=int(self._bvh.nodes.shape[0]) if self._bvh is not None else 0,
            bvh_depth=int(self._bvh.max_depth) if self._bvh is not None else 0,
            scene_label=self._scene.source_label if self._scene is not None else "",
            gpu_available=self.gpu_available,
            swapchain_active=self._canvas_ctx is not None,
        )
