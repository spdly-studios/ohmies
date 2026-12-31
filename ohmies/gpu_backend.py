# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""High-throughput hardware GPU compute backend for Ohmies.

Optimized for NVIDIA GeForce RTX 5060 (Vulkan/D3D12 via WGPU):
- Warp-aligned `@workgroup_size(32, 8, 1)` coalesced wave-propagation shader
- Persistent pooled GPU storage buffers & cached bind groups (zero per-net realloc)
- Batched multi-sweep command submissions slashing CPU<->GPU sync overhead
- Fused on-GPU cost-field shader combining SI proximity, congestion, and layer rules
- Automatic vectorized NumPy CPU fallback if no GPU adapter is present
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Warp-aligned (32x8 = 256 threads) pull-based race-free multi-layer wave relaxation shader.
_WAVE_RELAX_WGSL = r"""
struct Params {
    width: u32,
    height: u32,
    layers: u32,
    allow_vias: u32,
    via_cost: f32,
    diag_mult: f32,
    ortho_step: f32,
    diag_step: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> dist_in: array<f32>;
@group(0) @binding(2) var<storage, read> cost_grid: array<f32>;
@group(0) @binding(3) var<storage, read> blocked: array<u32>;
@group(0) @binding(4) var<storage, read> dir_pen: array<f32>;
@group(0) @binding(5) var<storage, read_write> dist_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> changed: array<atomic<u32>>;

fn idx(z: u32, y: u32, x: u32) -> u32 {
    return (z * params.height + y) * params.width + x;
}

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.width || y >= params.height || z >= params.layers) {
        return;
    }

    let me = idx(z, y, x);
    let old_d = dist_in[me];
    if ((blocked[me] & 1u) != 0u) {
        dist_out[me] = old_d;
        return;
    }

    let my_cost = cost_grid[me];
    let scale = 1.0 + my_cost;
    let h_mult = dir_pen[z * 2u];
    let v_mult = dir_pen[z * 2u + 1u];
    let d_mult = params.diag_step * params.diag_mult * 0.5 * (h_mult + v_mult);
    let inf = 1e30;
    var best = old_d;

    let ix = i32(x);
    let iy = i32(y);
    let w = i32(params.width);
    let h = i32(params.height);
    let layer_off = z * params.height * params.width;
    let row_off = y * params.width;

    // Unrolled 4 orthogonal neighbors (faster on GPU, zero branch divergence overhead)
    if (ix > 0) {
        let nd = dist_in[layer_off + row_off + x - 1u];
        if (nd < inf) { best = min(best, nd + params.ortho_step * h_mult * scale); }
    }
    if (ix + 1 < w) {
        let nd = dist_in[layer_off + row_off + x + 1u];
        if (nd < inf) { best = min(best, nd + params.ortho_step * h_mult * scale); }
    }
    if (iy > 0) {
        let nd = dist_in[layer_off + (y - 1u) * params.width + x];
        if (nd < inf) { best = min(best, nd + params.ortho_step * v_mult * scale); }
    }
    if (iy + 1 < h) {
        let nd = dist_in[layer_off + (y + 1u) * params.width + x];
        if (nd < inf) { best = min(best, nd + params.ortho_step * v_mult * scale); }
    }

    // Unrolled 4 diagonal neighbors with corner-cut DRC prevention
    if (ix > 0 && iy > 0) {
        if ((blocked[layer_off + row_off + x - 1u] & 1u) == 0u || (blocked[layer_off + (y - 1u) * params.width + x] & 1u) == 0u) {
            let nd = dist_in[layer_off + (y - 1u) * params.width + x - 1u];
            if (nd < inf) { best = min(best, nd + d_mult * scale); }
        }
    }
    if (ix + 1 < w && iy > 0) {
        if ((blocked[layer_off + row_off + x + 1u] & 1u) == 0u || (blocked[layer_off + (y - 1u) * params.width + x] & 1u) == 0u) {
            let nd = dist_in[layer_off + (y - 1u) * params.width + x + 1u];
            if (nd < inf) { best = min(best, nd + d_mult * scale); }
        }
    }
    if (ix > 0 && iy + 1 < h) {
        if ((blocked[layer_off + row_off + x - 1u] & 1u) == 0u || (blocked[layer_off + (y + 1u) * params.width + x] & 1u) == 0u) {
            let nd = dist_in[layer_off + (y + 1u) * params.width + x - 1u];
            if (nd < inf) { best = min(best, nd + d_mult * scale); }
        }
    }
    if (ix + 1 < w && iy + 1 < h) {
        if ((blocked[layer_off + row_off + x + 1u] & 1u) == 0u || (blocked[layer_off + (y + 1u) * params.width + x] & 1u) == 0u) {
            let nd = dist_in[layer_off + (y + 1u) * params.width + x + 1u];
            if (nd < inf) { best = min(best, nd + d_mult * scale); }
        }
    }

    // Inter-layer via transitions (check bit 0 track AND bit 1 via-radius clearance!)
    if (params.allow_vias != 0u && (blocked[me] & 3u) == 0u) {
        let stride = params.height * params.width;
        if (z > 0u) {
            let ni = me - stride;
            let nd = dist_in[ni];
            if (nd < inf && (blocked[ni] & 3u) == 0u) {
                best = min(best, nd + params.via_cost + my_cost);
            }
        }
        if (z + 1u < params.layers) {
            let ni = me + stride;
            let nd = dist_in[ni];
            if (nd < inf && (blocked[ni] & 3u) == 0u) {
                best = min(best, nd + params.via_cost + my_cost);
            }
        }
    }

    dist_out[me] = best;
    if (best + 1e-4 < old_d) {
        atomicStore(&changed[0], 1u);
    }
}
"""


_COST_FIELD_WGSL = r"""
struct CostParams {
    total_cells: u32,
    si_weight: f32,
    cong_weight: f32,
    hist_weight: f32,
};

@group(0) @binding(0) var<uniform> cparams: CostParams;
@group(0) @binding(1) var<storage, read> proximity_pen: array<f32>;
@group(0) @binding(2) var<storage, read> congestion: array<f32>;
@group(0) @binding(3) var<storage, read> history: array<f32>;
@group(0) @binding(4) var<storage, read> layer_base: array<f32>;
@group(0) @binding(5) var<storage, read_write> cost_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cparams.total_cells) {
        return;
    }
    cost_out[i] = layer_base[i]
        + cparams.si_weight * proximity_pen[i]
        + cparams.cong_weight * congestion[i]
        + cparams.hist_weight * history[i];
}
"""


@dataclass
class GPUInfo:
    available: bool
    backend_name: str
    device_name: str
    driver: str = ""
    adapter_type: str = "CPU"
    fallback_chain: tuple[str, ...] = ()


class _WaveBufferPool:
    """Reusable GPU buffers & bind groups keyed by grid shape (zero per-net realloc)."""

    def __init__(self, wgpu, device, pipeline, shape: Tuple[int, int, int]):
        layers, height, width = shape
        self.shape = shape
        self.total_bytes = layers * height * width * 4
        dp_bytes = max(16, layers * 2 * 4)

        usage_rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        usage_ro = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST

        self.buf_a = device.create_buffer(size=self.total_bytes, usage=usage_rw)
        self.buf_b = device.create_buffer(size=self.total_bytes, usage=usage_rw)
        self.cost_buf = device.create_buffer(size=self.total_bytes, usage=usage_ro)
        self.blk_buf = device.create_buffer(size=self.total_bytes, usage=usage_ro)
        self.dp_buf = device.create_buffer(size=dp_bytes, usage=usage_ro)
        self.u_buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.changed_buf = device.create_buffer(size=4, usage=usage_rw)

        layout = pipeline.get_bind_group_layout(0)
        self.bg_ab = device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self.u_buf, "offset": 0, "size": 32}},
                {"binding": 1, "resource": {"buffer": self.buf_a, "offset": 0, "size": self.total_bytes}},
                {"binding": 2, "resource": {"buffer": self.cost_buf, "offset": 0, "size": self.total_bytes}},
                {"binding": 3, "resource": {"buffer": self.blk_buf, "offset": 0, "size": self.total_bytes}},
                {"binding": 4, "resource": {"buffer": self.dp_buf, "offset": 0, "size": dp_bytes}},
                {"binding": 5, "resource": {"buffer": self.buf_b, "offset": 0, "size": self.total_bytes}},
                {"binding": 6, "resource": {"buffer": self.changed_buf, "offset": 0, "size": 4}},
            ],
        )
        self.bg_ba = device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self.u_buf, "offset": 0, "size": 32}},
                {"binding": 1, "resource": {"buffer": self.buf_b, "offset": 0, "size": self.total_bytes}},
                {"binding": 2, "resource": {"buffer": self.cost_buf, "offset": 0, "size": self.total_bytes}},
                {"binding": 3, "resource": {"buffer": self.blk_buf, "offset": 0, "size": self.total_bytes}},
                {"binding": 4, "resource": {"buffer": self.dp_buf, "offset": 0, "size": dp_bytes}},
                {"binding": 5, "resource": {"buffer": self.buf_a, "offset": 0, "size": self.total_bytes}},
                {"binding": 6, "resource": {"buffer": self.changed_buf, "offset": 0, "size": 4}},
            ],
        )


class _CostBufferPool:
    def __init__(self, wgpu, device, pipeline, shape: Tuple[int, int, int]):
        self.shape = shape
        self.total = int(np.prod(shape))
        nbytes = self.total * 4
        usage_ro = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        usage_out = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        self.p_buf = device.create_buffer(size=nbytes, usage=usage_ro)
        self.c_buf = device.create_buffer(size=nbytes, usage=usage_ro)
        self.h_buf = device.create_buffer(size=nbytes, usage=usage_ro)
        self.l_buf = device.create_buffer(size=nbytes, usage=usage_ro)
        self.out_buf = device.create_buffer(size=nbytes, usage=usage_out)
        self.u_buf = device.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self.bg = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.u_buf, "offset": 0, "size": 16}},
                {"binding": 1, "resource": {"buffer": self.p_buf, "offset": 0, "size": nbytes}},
                {"binding": 2, "resource": {"buffer": self.c_buf, "offset": 0, "size": nbytes}},
                {"binding": 3, "resource": {"buffer": self.h_buf, "offset": 0, "size": nbytes}},
                {"binding": 4, "resource": {"buffer": self.l_buf, "offset": 0, "size": nbytes}},
                {"binding": 5, "resource": {"buffer": self.out_buf, "offset": 0, "size": nbytes}},
            ],
        )


class ComputeBackend:
    """Universal hardware GPU + CPU compute engine for Ohmies.

    Fallback order:
    1. WebGPU / WGSL (`wgpu`) — tries EVERY discovered adapter (Discrete NVIDIA/AMD/Intel Arc
       -> Integrated Intel/AMD/Apple Silicon -> Vulkan / Metal / D3D12 / OpenGL/GLES)
    2. CUDA (`cupy`) — optional fallback if installed and WebGPU failed
    3. Vectorized NumPy CPU fallback — guaranteed universal on any OS / architecture
    """

    def __init__(self, prefer_gpu: bool = True):
        self.prefer_gpu = prefer_gpu
        self._attempts: list[str] = []
        self.info = GPUInfo(available=False, backend_name="CPU (NumPy)", device_name="CPU")
        self._wgpu = None
        self._device = None
        self._cupy = None
        self._wave_pipeline = None
        self._cost_pipeline = None
        self._wave_pools: Dict[Tuple[int, int, int], _WaveBufferPool] = {}
        self._cost_pools: Dict[Tuple[int, int, int], _CostBufferPool] = {}
        self._last_kernel_ms = 0.0
        self._lock = threading.RLock()
        self.buffer_reuses = 0
        self.total_sweeps = 0

        if prefer_gpu:
            self._init_wgpu()
            if not self.info.available:
                self._init_cupy()
        else:
            self._attempts.append("GPU skipped (CPU mode requested)")
        self._attempts.append("CPU (NumPy vectorized)")
        self.info.fallback_chain = tuple(self._attempts)

    @property
    def last_kernel_ms(self) -> float:
        return self._last_kernel_ms

    def _init_wgpu(self) -> None:
        try:
            import wgpu
        except Exception as exc:
            self._attempts.append(f"WGPU unavailable: {exc.__class__.__name__}")
            return

        try:
            adapters = list(wgpu.gpu.enumerate_adapters_sync())
        except Exception as exc:
            self._attempts.append(f"WGPU enumerate failed: {exc}")
            return

        if not adapters:
            self._attempts.append("WGPU: no adapters found")
            return

        def score_adapter(a) -> int:
            info = a.info
            atype = str(info.get("adapter_type", ""))
            btype = str(info.get("backend_type", ""))
            s = 0
            if "Discrete" in atype:
                s += 100
            elif "Integrated" in atype:
                s += 60
            elif "Virtual" in atype:
                s += 25
            elif "CPU" in atype:
                s -= 50
            if "Vulkan" in btype:
                s += 25
            elif "Metal" in btype:
                s += 24
            elif "D3D12" in btype:
                s += 18
            elif "OpenGL" in btype or "GLES" in btype:
                s += 8
            return s

        # Try EVERY hardware adapter in priority order (never stop after adapter #0 fails!)
        hw_adapters = [
            a for a in sorted(adapters, key=score_adapter, reverse=True)
            if "CPU" not in str(a.info.get("adapter_type", ""))
        ]
        for chosen in hw_adapters:
            a_info = chosen.info
            bname = str(a_info.get("backend_type", "GPU"))
            dname = str(a_info.get("device", "GPU"))
            try:
                device = chosen.request_device_sync()
                wave_module = device.create_shader_module(code=_WAVE_RELAX_WGSL)
                wave_pipeline = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": wave_module, "entry_point": "main"},
                )
                cost_module = device.create_shader_module(code=_COST_FIELD_WGSL)
                cost_pipeline = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": cost_module, "entry_point": "main"},
                )
                self._wgpu = wgpu
                self._device = device
                self._wave_pipeline = wave_pipeline
                self._cost_pipeline = cost_pipeline
                self.info = GPUInfo(
                    available=True,
                    backend_name=f"WGPU ({bname})",
                    device_name=dname,
                    driver=str(a_info.get("description", "")),
                    adapter_type=str(a_info.get("adapter_type", "GPU")),
                )
                self._attempts.append(f"WGPU ({bname}): {dname} [SELECTED]")
                return
            except Exception as exc:
                self._attempts.append(f"WGPU ({bname}) {dname} failed: {exc.__class__.__name__}")
                logger.warning("WGPU adapter %s (%s) failed: %s", dname, bname, exc)

        self._attempts.append("WGPU: no usable hardware adapter")

    def _init_cupy(self) -> None:
        try:
            import cupy as cp  # type: ignore

            dev_count = int(cp.cuda.runtime.getDeviceCount())
            if dev_count <= 0:
                self._attempts.append("CUDA (CuPy): no devices")
                return
            props = cp.cuda.runtime.getDeviceProperties(0)
            name = props.get("name", b"NVIDIA CUDA GPU")
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            self._cupy = cp
            self.info = GPUInfo(
                available=True,
                backend_name="CUDA (CuPy)",
                device_name=str(name),
                adapter_type="DiscreteGPU",
            )
            self._attempts.append(f"CUDA (CuPy): {name} [SELECTED]")
        except Exception as exc:
            self._attempts.append(f"CUDA (CuPy) unavailable: {exc.__class__.__name__}")

    def build_cost_field(
        self,
        proximity_pen: np.ndarray,
        congestion: np.ndarray,
        history: np.ndarray,
        layer_base: np.ndarray,
        si_weight: float = 1.0,
        cong_weight: float = 1.0,
        hist_weight: float = 1.0,
    ) -> np.ndarray:
        if self._device is None or self._cost_pipeline is None:
            return (
                layer_base
                + si_weight * proximity_pen
                + cong_weight * congestion
                + hist_weight * history
            ).astype(np.float32, copy=False)

        with self._lock:
            t0 = time.perf_counter()
            device = self._device
            shape = proximity_pen.shape
            if shape not in self._cost_pools:
                self._cost_pools[shape] = _CostBufferPool(self._wgpu, device, self._cost_pipeline, shape)
            else:
                self.buffer_reuses += 1
            pool = self._cost_pools[shape]

            device.queue.write_buffer(pool.p_buf, 0, np.ascontiguousarray(proximity_pen, dtype=np.float32))
            device.queue.write_buffer(pool.c_buf, 0, np.ascontiguousarray(congestion, dtype=np.float32))
            device.queue.write_buffer(pool.h_buf, 0, np.ascontiguousarray(history, dtype=np.float32))
            device.queue.write_buffer(pool.l_buf, 0, np.ascontiguousarray(layer_base, dtype=np.float32))
            params_data = np.array(
                [np.uint32(pool.total).view(np.float32), np.float32(si_weight), np.float32(cong_weight), np.float32(hist_weight)],
                dtype=np.float32,
            )
            device.queue.write_buffer(pool.u_buf, 0, params_data)

            enc = device.create_command_encoder()
            pass_enc = enc.begin_compute_pass()
            pass_enc.set_pipeline(self._cost_pipeline)
            pass_enc.set_bind_group(0, pool.bg)
            pass_enc.dispatch_workgroups((pool.total + 255) // 256, 1, 1)
            pass_enc.end()
            device.queue.submit([enc.finish()])

            raw = device.queue.read_buffer(pool.out_buf)
            result = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
            return result

    def compute_distance_field(
        self,
        dist_init: np.ndarray,
        cost_grid: np.ndarray,
        blocked: np.ndarray,
        allow_vias: bool,
        via_cost: float,
        dir_penalties: Optional[np.ndarray] = None,
        max_sweeps: Optional[int] = None,
        check_interval: int = 64,
        target_mask: Optional[np.ndarray] = None,
        grid_step_mm: float = 0.125,
    ) -> Tuple[np.ndarray, int]:
        layers, height, width = dist_init.shape
        if dir_penalties is None:
            dir_penalties = np.ones((layers, 2), dtype=np.float32)

        if max_sweeps is None:
            max_sweeps = int(max(64, (width + height) * 2.1))

        if self._device is not None and self._wave_pipeline is not None:
            return self._distance_field_wgpu(
                dist_init=dist_init,
                cost_grid=cost_grid,
                blocked=blocked,
                allow_vias=allow_vias,
                via_cost=via_cost,
                dir_penalties=dir_penalties,
                max_sweeps=max_sweeps,
                check_interval=check_interval,
            )

        if self._cupy is not None:
            try:
                return self._distance_field_cupy(
                    dist_init=dist_init,
                    cost_grid=cost_grid,
                    blocked=blocked,
                    allow_vias=allow_vias,
                    via_cost=via_cost,
                    dir_penalties=dir_penalties,
                    max_sweeps=max_sweeps,
                )
            except Exception as exc:
                logger.warning("CuPy execution failed, falling back to NumPy CPU: %s", exc)
                self._cupy = None

        return self._distance_field_cpu(
            dist_init=dist_init,
            cost_grid=cost_grid,
            blocked=blocked,
            allow_vias=allow_vias,
            via_cost=via_cost,
            dir_penalties=dir_penalties,
            max_sweeps=max_sweeps,
        )

    def _distance_field_wgpu(
        self,
        dist_init: np.ndarray,
        cost_grid: np.ndarray,
        blocked: np.ndarray,
        allow_vias: bool,
        via_cost: float,
        dir_penalties: np.ndarray,
        max_sweeps: int,
        check_interval: int,
    ) -> Tuple[np.ndarray, int]:
        with self._lock:
            t0 = time.perf_counter()
            device = self._device
            shape = dist_init.shape
            layers, height, width = shape

            if shape not in self._wave_pools:
                self._wave_pools[shape] = _WaveBufferPool(self._wgpu, device, self._wave_pipeline, shape)
            else:
                self.buffer_reuses += 1
            pool = self._wave_pools[shape]

            def _f32(arr: np.ndarray) -> np.ndarray:
                return arr if (arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(arr, dtype=np.float32)

            d_init = _f32(dist_init)
            device.queue.write_buffer(pool.buf_a, 0, d_init)
            device.queue.write_buffer(pool.buf_b, 0, d_init)
            device.queue.write_buffer(pool.cost_buf, 0, _f32(cost_grid))
            blk_u32 = blocked if (blocked.dtype == np.uint32 and blocked.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(blocked, dtype=np.uint32)
            device.queue.write_buffer(pool.blk_buf, 0, blk_u32)
            dp_flat = np.ascontiguousarray(dir_penalties.astype(np.float32, copy=False).reshape(-1))
            device.queue.write_buffer(pool.dp_buf, 0, dp_flat)

            params_buf = np.empty(8, dtype=np.uint32)
            params_buf[0] = width
            params_buf[1] = height
            params_buf[2] = layers
            params_buf[3] = 1 if (allow_vias and layers > 1) else 0
            pf = params_buf.view(np.float32)
            pf[4] = np.float32(via_cost)
            pf[5] = np.float32(1.0)
            pf[6] = np.float32(1.0)
            pf[7] = np.float32(1.4142135)
            device.queue.write_buffer(pool.u_buf, 0, params_buf)

            gx = (width + 31) // 32
            gy = (height + 7) // 8
            gz = layers

            sweeps_done = 0
            out_is_a = True
            zero_u32 = np.array([0], dtype=np.uint32)

            while sweeps_done < max_sweeps:
                batch = min(check_interval, max_sweeps - sweeps_done)
                device.queue.write_buffer(pool.changed_buf, 0, zero_u32)
                enc = device.create_command_encoder()
                pass_enc = enc.begin_compute_pass()
                pass_enc.set_pipeline(self._wave_pipeline)
                for _ in range(batch):
                    pass_enc.set_bind_group(0, pool.bg_ab if out_is_a else pool.bg_ba)
                    pass_enc.dispatch_workgroups(gx, gy, gz)
                    out_is_a = not out_is_a
                    sweeps_done += 1
                pass_enc.end()
                device.queue.submit([enc.finish()])

                if np.frombuffer(device.queue.read_buffer(pool.changed_buf), dtype=np.uint32)[0] == 0:
                    break

            final_buf = pool.buf_a if out_is_a else pool.buf_b
            raw = device.queue.read_buffer(final_buf)
            result = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            self.total_sweeps += sweeps_done
            self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
            return result, sweeps_done

    def _distance_field_cupy(
        self,
        dist_init: np.ndarray,
        cost_grid: np.ndarray,
        blocked: np.ndarray,
        allow_vias: bool,
        via_cost: float,
        dir_penalties: np.ndarray,
        max_sweeps: int,
    ) -> Tuple[np.ndarray, int]:
        cp = self._cupy
        t0 = time.perf_counter()
        layers = dist_init.shape[0]
        dist = cp.asarray(dist_init, dtype=cp.float32)
        cg = cp.asarray(cost_grid, dtype=cp.float32)
        cost = 1.0 + cg
        blk_u8 = cp.asarray(blocked, dtype=cp.uint8)
        free = (blk_u8 & 1) == 0
        via_free = (blk_u8 & 3) == 0
        diag = cp.float32(1.4142135)
        sweeps = 0

        for _ in range(max_sweeps):
            prev = dist.copy()
            for z in range(layers):
                hm = float(dir_penalties[z, 0])
                vm = float(dir_penalties[z, 1])
                cz = cost[z]
                fz = free[z]
                dz = dist[z]
                dz[:, 1:] = cp.where(fz[:, 1:] & (prev[z, :, :-1] + hm * cz[:, 1:] < dz[:, 1:]), prev[z, :, :-1] + hm * cz[:, 1:], dz[:, 1:])
                dz[:, :-1] = cp.where(fz[:, :-1] & (prev[z, :, 1:] + hm * cz[:, :-1] < dz[:, :-1]), prev[z, :, 1:] + hm * cz[:, :-1], dz[:, :-1])
                dz[1:, :] = cp.where(fz[1:, :] & (prev[z, :-1, :] + vm * cz[1:, :] < dz[1:, :]), prev[z, :-1, :] + vm * cz[1:, :], dz[1:, :])
                dz[:-1, :] = cp.where(fz[:-1, :] & (prev[z, 1:, :] + vm * cz[:-1, :] < dz[:-1, :]), prev[z, 1:, :] + vm * cz[:-1, :], dz[:-1, :])
                dm = 0.5 * (hm + vm) * diag
                dz[1:, 1:] = cp.where(fz[1:, 1:] & (fz[:-1, 1:] | fz[1:, :-1]) & (prev[z, :-1, :-1] + dm * cz[1:, 1:] < dz[1:, 1:]), prev[z, :-1, :-1] + dm * cz[1:, 1:], dz[1:, 1:])
                dz[1:, :-1] = cp.where(fz[1:, :-1] & (fz[:-1, :-1] | fz[1:, 1:]) & (prev[z, :-1, 1:] + dm * cz[1:, :-1] < dz[1:, :-1]), prev[z, :-1, 1:] + dm * cz[1:, :-1], dz[1:, :-1])
                dz[:-1, 1:] = cp.where(fz[:-1, 1:] & (fz[1:, 1:] | fz[:-1, :-1]) & (prev[z, 1:, :-1] + dm * cz[:-1, 1:] < dz[:-1, 1:]), prev[z, 1:, :-1] + dm * cz[:-1, 1:], dz[:-1, 1:])
                dz[:-1, :-1] = cp.where(fz[:-1, :-1] & (fz[1:, :-1] | fz[:-1, 1:]) & (prev[z, 1:, 1:] + dm * cz[:-1, :-1] < dz[:-1, :-1]), prev[z, 1:, 1:] + dm * cz[:-1, :-1], dz[:-1, :-1])
            if allow_vias and layers > 1:
                for z in range(layers - 1):
                    cu = prev[z] + via_cost + cg[z + 1]
                    dist[z + 1] = cp.where(via_free[z + 1] & via_free[z] & (cu < dist[z + 1]), cu, dist[z + 1])
                    cd = prev[z + 1] + via_cost + cg[z]
                    dist[z] = cp.where(via_free[z] & via_free[z + 1] & (cd < dist[z]), cd, dist[z])
            sweeps += 1
            if not bool(cp.any(dist + 1e-4 < prev)):
                break

        res = cp.asnumpy(dist)
        self.total_sweeps += sweeps
        self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
        return res, sweeps

    def _distance_field_cpu(
        self,
        dist_init: np.ndarray,
        cost_grid: np.ndarray,
        blocked: np.ndarray,
        allow_vias: bool,
        via_cost: float,
        dir_penalties: np.ndarray,
        max_sweeps: int,
    ) -> Tuple[np.ndarray, int]:
        t0 = time.perf_counter()
        layers, height, width = dist_init.shape
        dist = dist_init.astype(np.float32, copy=True)
        cost = (1.0 + cost_grid).astype(np.float32, copy=False)
        blk_u8 = blocked.astype(np.uint8, copy=False)
        free = (blk_u8 & 1) == 0
        via_free = (blk_u8 & 3) == 0
        diag = np.float32(1.4142135)
        sweeps = 0

        for _ in range(max_sweeps):
            prev = dist.copy()
            for z in range(layers):
                hm = float(dir_penalties[z, 0])
                vm = float(dir_penalties[z, 1])
                cz = cost[z]
                fz = free[z]
                dz = dist[z]

                cand = prev[z, :, :-1] + hm * cz[:, 1:]
                dz[:, 1:] = np.where(fz[:, 1:] & (cand < dz[:, 1:]), cand, dz[:, 1:])
                cand = prev[z, :, 1:] + hm * cz[:, :-1]
                dz[:, :-1] = np.where(fz[:, :-1] & (cand < dz[:, :-1]), cand, dz[:, :-1])
                cand = prev[z, :-1, :] + vm * cz[1:, :]
                dz[1:, :] = np.where(fz[1:, :] & (cand < dz[1:, :]), cand, dz[1:, :])
                cand = prev[z, 1:, :] + vm * cz[:-1, :]
                dz[:-1, :] = np.where(fz[:-1, :] & (cand < dz[:-1, :]), cand, dz[:-1, :])

                dm = 0.5 * (hm + vm) * diag
                corner = fz[:-1, 1:] | fz[1:, :-1]
                cand = prev[z, :-1, :-1] + dm * cz[1:, 1:]
                dz[1:, 1:] = np.where(fz[1:, 1:] & corner & (cand < dz[1:, 1:]), cand, dz[1:, 1:])
                corner = fz[:-1, :-1] | fz[1:, 1:]
                cand = prev[z, :-1, 1:] + dm * cz[1:, :-1]
                dz[1:, :-1] = np.where(fz[1:, :-1] & corner & (cand < dz[1:, :-1]), cand, dz[1:, :-1])
                corner = fz[1:, 1:] | fz[:-1, :-1]
                cand = prev[z, 1:, :-1] + dm * cz[:-1, 1:]
                dz[:-1, 1:] = np.where(fz[:-1, 1:] & corner & (cand < dz[:-1, 1:]), cand, dz[:-1, 1:])
                corner = fz[1:, :-1] | fz[:-1, 1:]
                cand = prev[z, 1:, 1:] + dm * cz[:-1, :-1]
                dz[:-1, :-1] = np.where(fz[:-1, :-1] & corner & (cand < dz[:-1, :-1]), cand, dz[:-1, :-1])

            if allow_vias and layers > 1:
                for z in range(layers - 1):
                    c_up = prev[z] + via_cost + cost_grid[z + 1]
                    dist[z + 1] = np.where(via_free[z + 1] & via_free[z] & (c_up < dist[z + 1]), c_up, dist[z + 1])
                    c_dn = prev[z + 1] + via_cost + cost_grid[z]
                    dist[z] = np.where(via_free[z] & via_free[z + 1] & (c_dn < dist[z]), c_dn, dist[z])

            sweeps += 1
            if not np.any(dist + 1e-4 < prev):
                break

        self.total_sweeps += sweeps
        self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
        return dist, sweeps

    def benchmark(self, width: int = 256, height: int = 256, layers: int = 2) -> dict:
        inf = np.float32(1e30)
        dist_init = np.full((layers, height, width), inf, dtype=np.float32)
        dist_init[0, height // 2, width // 2] = 0.0
        cost = np.zeros((layers, height, width), dtype=np.float32)
        blocked = np.zeros((layers, height, width), dtype=np.uint8)
        blocked[:, height // 4 : 3 * height // 4, width // 2 + 25] = 1

        # Warm up pool once for steady-state GPU throughput measurement
        self.compute_distance_field(dist_init, cost, blocked, (layers > 1), 18.0, max_sweeps=width + height, check_interval=64)

        t0 = time.perf_counter()
        out, sweeps = self.compute_distance_field(
            dist_init=dist_init,
            cost_grid=cost,
            blocked=blocked,
            allow_vias=(layers > 1),
            via_cost=18.0,
            max_sweeps=width + height,
            check_interval=64,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        reachable = int(np.sum(out < 1e20))
        return {
            "backend": self.info.backend_name,
            "device": self.info.device_name,
            "grid": f"{width}x{height}x{layers}",
            "sweeps": sweeps,
            "elapsed_ms": round(ms, 2),
            "reachable_cells": reachable,
            "cells_per_ms": round((layers * width * height) / max(0.01, ms), 0),
            "buffer_reuses": self.buffer_reuses,
            "fallback_chain": list(self.info.fallback_chain),
        }
