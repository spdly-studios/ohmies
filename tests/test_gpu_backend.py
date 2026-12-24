# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for GPU WGPU backend accuracy and RTX 5060 execution."""

import numpy as np

from ohmies.gpu_backend import ComputeBackend


def test_gpu_matches_cpu_distance_field():
    gpu = ComputeBackend(prefer_gpu=True)
    cpu = ComputeBackend(prefer_gpu=False)
    assert gpu.info.available, "Expected hardware GPU via WGPU/Vulkan"

    layers, h, w = 2, 48, 64
    inf = np.float32(1e30)
    dist_init = np.full((layers, h, w), inf, dtype=np.float32)
    dist_init[0, 10, 8] = 0.0
    cost = np.zeros((layers, h, w), dtype=np.float32)
    blocked = np.zeros((layers, h, w), dtype=np.uint8)
    blocked[0, 5:35, 28] = 1  # Force detour or via transition

    d_gpu, s_gpu = gpu.compute_distance_field(dist_init, cost, blocked, allow_vias=True, via_cost=10.0, check_interval=16)
    d_cpu, s_cpu = cpu.compute_distance_field(dist_init, cost, blocked, allow_vias=True, via_cost=10.0)

    assert s_gpu > 0 and s_cpu > 0
    assert np.allclose(d_gpu[d_cpu < 1e20], d_cpu[d_cpu < 1e20], rtol=1e-3, atol=1e-2)


def test_gpu_benchmark():
    gpu = ComputeBackend(prefer_gpu=True)
    res = gpu.benchmark(128, 128, 2)
    assert res["reachable_cells"] > 1000
    assert res["elapsed_ms"] > 0
