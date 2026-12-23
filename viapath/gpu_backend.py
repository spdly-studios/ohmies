"""Hardware GPU compute backend for ViaPath.

Primary backend: WebGPU / WGSL compute shaders via `wgpu` (runs natively on
NVIDIA RTX 5060 via Vulkan/D3D12, AMD, Intel, and Apple GPUs with zero CUDA toolkit).
Fallback backend: Vectorized NumPy CPU relaxation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Pull-based (race-free) multi-layer 8-direction + via Bellman-Ford distance relaxation shader.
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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (x >= params.width || y >= params.height || z >= params.layers) {
        return;
    }

    let me = idx(z, y, x);
    let old_d = dist_in[me];
    if (blocked[me] != 0u) {
        dist_out[me] = old_d;
        return;
    }

    let my_cost = cost_grid[me];
    // Per-layer directional multipliers: [h_mult, v_mult]
    let h_mult = dir_pen[z * 2u];
    let v_mult = dir_pen[z * 2u + 1u];
    let inf = 1e30;
    var best = old_d;

    let ix = i32(x);
    let iy = i32(y);
    let w = i32(params.width);
    let h = i32(params.height);

    // 8 planar neighbors (4 orthogonal + 4 diagonal with corner-cut check)
    let dx_arr = array<i32, 8>(-1, 1, 0, 0, -1, 1, -1, 1);
    let dy_arr = array<i32, 8>(0, 0, -1, 1, -1, -1, 1, 1);

    for (var k = 0u; k < 8u; k = k + 1u) {
        let nx = ix + dx_arr[k];
        let ny = iy + dy_arr[k];
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
            continue;
        }
        let ux = u32(nx);
        let uy = u32(ny);
        let ni = idx(z, uy, ux);
        let nd = dist_in[ni];
        if (nd >= inf) {
            continue;
        }

        var step_cost: f32;
        if (k < 2u) {
            step_cost = params.ortho_step * h_mult;
        } else if (k < 4u) {
            step_cost = params.ortho_step * v_mult;
        } else {
            // Prevent diagonal corner cuts through blocked orthogonal neighbors
            let side_a = blocked[idx(z, y, ux)];
            let side_b = blocked[idx(z, uy, x)];
            if (side_a != 0u && side_b != 0u) {
                continue;
            }
            step_cost = params.diag_step * params.diag_mult * 0.5 * (h_mult + v_mult);
        }

        let cand = nd + step_cost * (1.0 + my_cost);
        if (cand < best) {
            best = cand;
        }
    }

    // Via transitions to adjacent layers
    if (params.allow_vias != 0u) {
        if (z > 0u) {
            let ni = idx(z - 1u, y, x);
            let nd = dist_in[ni];
            if (nd < inf && blocked[ni] == 0u) {
                let cand = nd + params.via_cost + my_cost;
                if (cand < best) {
                    best = cand;
                }
            }
        }
        if (z + 1u < params.layers) {
            let ni = idx(z + 1u, y, x);
            let nd = dist_in[ni];
            if (nd < inf && blocked[ni] == 0u) {
                let cand = nd + params.via_cost + my_cost;
                if (cand < best) {
                    best = cand;
                }
            }
        }
    }

    dist_out[me] = best;
    if (best + 1e-4 < old_d) {
        atomicStore(&changed[0], 1u);
    }
}
"""


# Parallel GPU cost field builder: combines obstacle proximity (crosstalk/SI),
# negotiated congestion history, and layer preference.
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


class ComputeBackend:
    """Unified GPU/CPU compute engine for ViaPath wave propagation and cost fields."""

    def __init__(self, prefer_gpu: bool = True):
        self.prefer_gpu = prefer_gpu
        self.info = GPUInfo(available=False, backend_name="CPU (NumPy)", device_name="CPU")
        self._wgpu = None
        self._device = None
        self._wave_pipeline = None
        self._cost_pipeline = None
        self._last_kernel_ms = 0.0

        if prefer_gpu:
            self._init_wgpu()

    @property
    def last_kernel_ms(self) -> float:
        return self._last_kernel_ms

    def _init_wgpu(self) -> None:
        try:
            import wgpu

            adapters = wgpu.gpu.enumerate_adapters_sync()
            if not adapters:
                return

            # Prefer DiscreteGPU on Vulkan, then DiscreteGPU on D3D12, then IntegratedGPU
            def score_adapter(a) -> int:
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
                    s += 20
                elif "D3D12" in btype:
                    s += 15
                elif "Metal" in btype:
                    s += 20
                return s

            adapters_sorted = sorted(adapters, key=score_adapter, reverse=True)
            chosen = adapters_sorted[0]
            a_info = chosen.info
            if "CPU" in str(a_info.get("adapter_type", "")):
                return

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
                backend_name=f"WGPU ({a_info.get('backend_type', 'GPU')})",
                device_name=str(a_info.get("device", "GPU")),
                driver=str(a_info.get("description", "")),
                adapter_type=str(a_info.get("adapter_type", "GPU")),
            )
        except Exception as exc:
            logger.warning("WGPU GPU init failed, falling back to CPU: %s", exc)
            self._device = None
            self.info = GPUInfo(available=False, backend_name="CPU (NumPy)", device_name="CPU Fallback")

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
        """Compute per-cell weighted routing cost field on GPU (or CPU fallback)."""
        if self._device is None or self._cost_pipeline is None:
            return (
                layer_base
                + si_weight * proximity_pen
                + cong_weight * congestion
                + hist_weight * history
            ).astype(np.float32, copy=False)

        t0 = time.perf_counter()
        wgpu = self._wgpu
        device = self._device
        shape = proximity_pen.shape
        total = int(np.prod(shape))

        p_buf = device.create_buffer_with_data(
            data=np.ascontiguousarray(proximity_pen, dtype=np.float32),
            usage=wgpu.BufferUsage.STORAGE,
        )
        c_buf = device.create_buffer_with_data(
            data=np.ascontiguousarray(congestion, dtype=np.float32),
            usage=wgpu.BufferUsage.STORAGE,
        )
        h_buf = device.create_buffer_with_data(
            data=np.ascontiguousarray(history, dtype=np.float32),
            usage=wgpu.BufferUsage.STORAGE,
        )
        l_buf = device.create_buffer_with_data(
            data=np.ascontiguousarray(layer_base, dtype=np.float32),
            usage=wgpu.BufferUsage.STORAGE,
        )
        out_buf = device.create_buffer(
            size=total * 4,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        params_data = np.array(
            [np.uint32(total).view(np.float32), np.float32(si_weight), np.float32(cong_weight), np.float32(hist_weight)],
            dtype=np.float32,
        )
        u_buf = device.create_buffer_with_data(data=params_data, usage=wgpu.BufferUsage.UNIFORM)

        bg = device.create_bind_group(
            layout=self._cost_pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": u_buf, "offset": 0, "size": u_buf.size}},
                {"binding": 1, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
                {"binding": 2, "resource": {"buffer": c_buf, "offset": 0, "size": c_buf.size}},
                {"binding": 3, "resource": {"buffer": h_buf, "offset": 0, "size": h_buf.size}},
                {"binding": 4, "resource": {"buffer": l_buf, "offset": 0, "size": l_buf.size}},
                {"binding": 5, "resource": {"buffer": out_buf, "offset": 0, "size": out_buf.size}},
            ],
        )
        enc = device.create_command_encoder()
        pass_enc = enc.begin_compute_pass()
        pass_enc.set_pipeline(self._cost_pipeline)
        pass_enc.set_bind_group(0, bg)
        pass_enc.dispatch_workgroups((total + 255) // 256, 1, 1)
        pass_enc.end()
        device.queue.submit([enc.finish()])

        raw = device.queue.read_buffer(out_buf)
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
        check_interval: int = 24,
        target_mask: Optional[np.ndarray] = None,
        grid_step_mm: float = 0.125,
    ) -> Tuple[np.ndarray, int]:
        """Compute multi-layer shortest-path distance field on GPU (or CPU fallback).

        Returns (distance_field_float32, sweeps_executed).
        """
        layers, height, width = dist_init.shape
        if dir_penalties is None:
            dir_penalties = np.ones((layers, 2), dtype=np.float32)

        if max_sweeps is None:
            max_sweeps = int(max(64, (width + height) * 2.2))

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
                grid_step_mm=grid_step_mm,
            )

        return self._distance_field_cpu(
            dist_init=dist_init,
            cost_grid=cost_grid,
            blocked=blocked,
            allow_vias=allow_vias,
            via_cost=via_cost,
            dir_penalties=dir_penalties,
            max_sweeps=max_sweeps,
            grid_step_mm=grid_step_mm,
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
        grid_step_mm: float,
    ) -> Tuple[np.ndarray, int]:
        t0 = time.perf_counter()
        wgpu = self._wgpu
        device = self._device
        layers, height, width = dist_init.shape
        total_bytes = layers * height * width * 4

        d_init = np.ascontiguousarray(dist_init, dtype=np.float32)
        c_arr = np.ascontiguousarray(cost_grid, dtype=np.float32)
        b_arr = np.ascontiguousarray(blocked.astype(np.uint32))
        dp_arr = np.ascontiguousarray(dir_penalties.astype(np.float32).reshape(-1))

        buf_a = device.create_buffer_with_data(
            data=d_init,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        buf_b = device.create_buffer_with_data(
            data=d_init,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        cost_buf = device.create_buffer_with_data(data=c_arr, usage=wgpu.BufferUsage.STORAGE)
        blk_buf = device.create_buffer_with_data(data=b_arr, usage=wgpu.BufferUsage.STORAGE)
        dp_buf = device.create_buffer_with_data(data=dp_arr, usage=wgpu.BufferUsage.STORAGE)
        changed_buf = device.create_buffer_with_data(
            data=np.array([0], dtype=np.uint32),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
        )

        # Pack Params struct (8 * 4 = 32 bytes)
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
        u_buf = device.create_buffer_with_data(data=params_buf, usage=wgpu.BufferUsage.UNIFORM)

        layout = self._wave_pipeline.get_bind_group_layout(0)
        bg_ab = device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": u_buf, "offset": 0, "size": u_buf.size}},
                {"binding": 1, "resource": {"buffer": buf_a, "offset": 0, "size": total_bytes}},
                {"binding": 2, "resource": {"buffer": cost_buf, "offset": 0, "size": total_bytes}},
                {"binding": 3, "resource": {"buffer": blk_buf, "offset": 0, "size": total_bytes}},
                {"binding": 4, "resource": {"buffer": dp_buf, "offset": 0, "size": dp_buf.size}},
                {"binding": 5, "resource": {"buffer": buf_b, "offset": 0, "size": total_bytes}},
                {"binding": 6, "resource": {"buffer": changed_buf, "offset": 0, "size": 4}},
            ],
        )
        bg_ba = device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": u_buf, "offset": 0, "size": u_buf.size}},
                {"binding": 1, "resource": {"buffer": buf_b, "offset": 0, "size": total_bytes}},
                {"binding": 2, "resource": {"buffer": cost_buf, "offset": 0, "size": total_bytes}},
                {"binding": 3, "resource": {"buffer": blk_buf, "offset": 0, "size": total_bytes}},
                {"binding": 4, "resource": {"buffer": dp_buf, "offset": 0, "size": dp_buf.size}},
                {"binding": 5, "resource": {"buffer": buf_a, "offset": 0, "size": total_bytes}},
                {"binding": 6, "resource": {"buffer": changed_buf, "offset": 0, "size": 4}},
            ],
        )

        gx = (width + 15) // 16
        gy = (height + 15) // 16
        gz = layers

        sweeps_done = 0
        out_is_a = True
        zero_u32 = np.array([0], dtype=np.uint32)

        while sweeps_done < max_sweeps:
            batch = min(check_interval, max_sweeps - sweeps_done)
            # Clear convergence flag before batch
            device.queue.write_buffer(changed_buf, 0, zero_u32)
            enc = device.create_command_encoder()
            pass_enc = enc.begin_compute_pass()
            pass_enc.set_pipeline(self._wave_pipeline)
            for _ in range(batch):
                if out_is_a:
                    pass_enc.set_bind_group(0, bg_ab)
                else:
                    pass_enc.set_bind_group(0, bg_ba)
                pass_enc.dispatch_workgroups(gx, gy, gz)
                out_is_a = not out_is_a
                sweeps_done += 1
            pass_enc.end()
            device.queue.submit([enc.finish()])

            # Check convergence after batch
            flag = np.frombuffer(device.queue.read_buffer(changed_buf), dtype=np.uint32)[0]
            if flag == 0:
                break

        final_buf = buf_a if out_is_a else buf_b
        raw = device.queue.read_buffer(final_buf)
        result = np.frombuffer(raw, dtype=np.float32).reshape((layers, height, width)).copy()
        self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
        return result, sweeps_done

    def _distance_field_cpu(
        self,
        dist_init: np.ndarray,
        cost_grid: np.ndarray,
        blocked: np.ndarray,
        allow_vias: bool,
        via_cost: float,
        dir_penalties: np.ndarray,
        max_sweeps: int,
        grid_step_mm: float,
    ) -> Tuple[np.ndarray, int]:
        """Vectorized NumPy fallback for multi-layer Bellman-Ford distance relaxation."""
        t0 = time.perf_counter()
        layers, height, width = dist_init.shape
        dist = dist_init.astype(np.float32, copy=True)
        cost = (1.0 + cost_grid).astype(np.float32, copy=False)
        blk = blocked.astype(bool)
        free = ~blk

        diag = np.float32(1.4142135)
        sweeps = 0
        for _ in range(max_sweeps):
            prev = dist.copy()
            # Horizontal & Vertical shifts
            for z in range(layers):
                hm = float(dir_penalties[z, 0])
                vm = float(dir_penalties[z, 1])
                cz = cost[z]
                fz = free[z]
                dz = dist[z]

                # W -> E
                cand = prev[z, :, :-1] + hm * cz[:, 1:]
                dz[:, 1:] = np.where(fz[:, 1:] & (cand < dz[:, 1:]), cand, dz[:, 1:])
                # E -> W
                cand = prev[z, :, 1:] + hm * cz[:, :-1]
                dz[:, :-1] = np.where(fz[:, :-1] & (cand < dz[:, :-1]), cand, dz[:, :-1])
                # N -> S
                cand = prev[z, :-1, :] + vm * cz[1:, :]
                dz[1:, :] = np.where(fz[1:, :] & (cand < dz[1:, :]), cand, dz[1:, :])
                # S -> N
                cand = prev[z, 1:, :] + vm * cz[:-1, :]
                dz[:-1, :] = np.where(fz[:-1, :] & (cand < dz[:-1, :]), cand, dz[:-1, :])

                dm = 0.5 * (hm + vm) * diag
                # NW -> SE
                corner_ok = fz[:-1, 1:] | fz[1:, :-1]
                cand = prev[z, :-1, :-1] + dm * cz[1:, 1:]
                dz[1:, 1:] = np.where(fz[1:, 1:] & corner_ok & (cand < dz[1:, 1:]), cand, dz[1:, 1:])
                # NE -> SW
                corner_ok = fz[:-1, :-1] | fz[1:, 1:]
                cand = prev[z, :-1, 1:] + dm * cz[1:, :-1]
                dz[1:, :-1] = np.where(fz[1:, :-1] & corner_ok & (cand < dz[1:, :-1]), cand, dz[1:, :-1])
                # SW -> NE
                corner_ok = fz[1:, 1:] | fz[:-1, :-1]
                cand = prev[z, 1:, :-1] + dm * cz[:-1, 1:]
                dz[:-1, 1:] = np.where(fz[:-1, 1:] & corner_ok & (cand < dz[:-1, 1:]), cand, dz[:-1, 1:])
                # SE -> NW
                corner_ok = fz[1:, :-1] | fz[:-1, 1:]
                cand = prev[z, 1:, 1:] + dm * cz[:-1, :-1]
                dz[:-1, :-1] = np.where(fz[:-1, :-1] & corner_ok & (cand < dz[:-1, :-1]), cand, dz[:-1, :-1])

            if allow_vias and layers > 1:
                for z in range(layers - 1):
                    c_up = prev[z] + via_cost + cost_grid[z + 1]
                    dist[z + 1] = np.where(free[z + 1] & free[z] & (c_up < dist[z + 1]), c_up, dist[z + 1])
                    c_dn = prev[z + 1] + via_cost + cost_grid[z]
                    dist[z] = np.where(free[z] & free[z + 1] & (c_dn < dist[z]), c_dn, dist[z])

            sweeps += 1
            if not np.any(dist + 1e-4 < prev):
                break

        self._last_kernel_ms += (time.perf_counter() - t0) * 1000.0
        return dist, sweeps

    def benchmark(self, width: int = 256, height: int = 256, layers: int = 2) -> dict:
        """Run a quick wave-propagation benchmark comparing active backend."""
        inf = np.float32(1e30)
        dist_init = np.full((layers, height, width), inf, dtype=np.float32)
        dist_init[0, height // 2, width // 2] = 0.0
        cost = np.zeros((layers, height, width), dtype=np.float32)
        blocked = np.zeros((layers, height, width), dtype=np.uint8)
        # Add an interior obstacle wall
        blocked[:, height // 4 : 3 * height // 4, width // 2 + 25] = 1

        t0 = time.perf_counter()
        out, sweeps = self.compute_distance_field(
            dist_init=dist_init,
            cost_grid=cost,
            blocked=blocked,
            allow_vias=(layers > 1),
            via_cost=18.0,
            max_sweeps=width + height,
            check_interval=32,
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
        }
