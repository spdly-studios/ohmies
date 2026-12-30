"""Fast binned-SAH flat binary BVH builder for GPU WGSL traversal.

Node layout matches WGSL `struct BVHNode` (32 bytes, 16-byte aligned):
  bmin: vec3<f32>, left_or_first: u32,
  bmax: vec3<f32>, count: u32  (0 = internal, >0 = leaf)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .glb_loader import SceneData

NODE_DTYPE = np.dtype(
    [
        ("bmin", np.float32, (3,)),
        ("left_or_first", np.uint32),
        ("bmax", np.float32, (3,)),
        ("count", np.uint32),
    ]
)

_NUM_BINS = 12
_LEAF_SIZE = 4


@dataclass
class BVHData:
    nodes: np.ndarray        # structured array NODE_DTYPE (N,)
    tri_order: np.ndarray    # (T,) uint32 permutation into SceneData triangles
    positions: np.ndarray    # (T, 3, 3) float32 reordered by tri_order
    normals: np.ndarray      # (T, 3, 3) float32 reordered
    colors: np.ndarray       # (T, 3) float32 reordered
    mat_ids: np.ndarray      # (T,) uint32 reordered
    max_depth: int = 0

    def pack_hot_geom(self) -> np.ndarray:
        """Hot traversal buffer: (T, 12) float32 -> v0, e1=v1-v0, e2=v2-v0 (48 bytes/tri)."""
        t = self.positions.shape[0]
        if t == 0:
            return np.zeros((1, 12), dtype=np.float32)
        v0 = self.positions[:, 0, :]
        e1 = self.positions[:, 1, :] - v0
        e2 = self.positions[:, 2, :] - v0
        geom = np.zeros((t, 12), dtype=np.float32)
        geom[:, 0:3] = v0
        geom[:, 4:7] = e1
        geom[:, 8:11] = e2
        return np.ascontiguousarray(geom)

    def pack_cold_shade(self) -> np.ndarray:
        """Cold shading buffer: (T, 16) float32 -> n0+mat_id, n1+col.r, n2+col.g, col.b (64 bytes/tri)."""
        t = self.positions.shape[0]
        if t == 0:
            return np.zeros((1, 16), dtype=np.float32)
        shade = np.zeros((t, 16), dtype=np.float32)
        shade[:, 0:3] = self.normals[:, 0, :]
        shade[:, 3] = self.mat_ids.view(np.float32)
        shade[:, 4:7] = self.normals[:, 1, :]
        shade[:, 7] = self.colors[:, 0]
        shade[:, 8:11] = self.normals[:, 2, :]
        shade[:, 11] = self.colors[:, 1]
        shade[:, 12] = self.colors[:, 2]
        return np.ascontiguousarray(shade)


def _sa(bmin: np.ndarray, bmax: np.ndarray) -> float:
    d = np.maximum(bmax - bmin, 0.0)
    return float(d[0] * d[1] + d[1] * d[2] + d[2] * d[0])


def build_bvh(scene: SceneData, leaf_size: int = _LEAF_SIZE) -> BVHData:
    """Build a flat SAH BVH iteratively (zero recursion limit risk)."""
    n_tris = scene.triangle_count
    if n_tris == 0:
        empty_node = np.zeros(1, dtype=NODE_DTYPE)
        return BVHData(
            nodes=empty_node,
            tri_order=np.zeros(0, dtype=np.uint32),
            positions=scene.positions,
            normals=scene.normals,
            colors=scene.colors,
            mat_ids=scene.mat_ids,
        )

    tri_bmin = scene.positions.min(axis=1)  # (T, 3)
    tri_bmax = scene.positions.max(axis=1)  # (T, 3)
    tri_cent = 0.5 * (tri_bmin + tri_bmax)  # (T, 3)
    order = np.arange(n_tris, dtype=np.uint32)

    # Preallocate worst-case 2*T nodes
    max_nodes = max(2, 2 * n_tris)
    bmin_arr = np.empty((max_nodes, 3), dtype=np.float32)
    bmax_arr = np.empty((max_nodes, 3), dtype=np.float32)
    left_arr = np.zeros(max_nodes, dtype=np.uint32)
    count_arr = np.zeros(max_nodes, dtype=np.uint32)

    node_count = 1
    max_depth = 0
    # Stack entries: (node_idx, start, end, depth)
    stack: list[Tuple[int, int, int, int]] = [(0, 0, n_tris, 0)]
    inf3 = np.array([1e30, 1e30, 1e30], dtype=np.float32)
    ninf3 = -inf3

    while stack:
        ni, start, end, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        sub = order[start:end]
        nmin = tri_bmin[sub].min(axis=0)
        nmax = tri_bmax[sub].max(axis=0)
        bmin_arr[ni] = nmin
        bmax_arr[ni] = nmax
        cnt = end - start

        if cnt <= leaf_size:
            left_arr[ni] = start
            count_arr[ni] = cnt
            continue

        centroids = tri_cent[sub]
        cmin = centroids.min(axis=0)
        cmax = centroids.max(axis=0)
        ext = cmax - cmin
        best_axis = int(np.argmax(ext))
        if ext[best_axis] < 1e-6:
            # Degenerate centroid box: make leaf if small, else bisect
            if cnt <= leaf_size * 4:
                left_arr[ni] = start
                count_arr[ni] = cnt
                continue
            mid = (start + end) // 2
        else:
            # Evaluate binned SAH along all non-degenerate axes
            best_cost = 1e30
            split_axis = best_axis
            split_pos = float(0.5 * (cmin[best_axis] + cmax[best_axis]))
            parent_sa = max(1e-12, _sa(nmin, nmax))

            if cnt <= 32768:
                tbmin = tri_bmin[sub]
                tbmax = tri_bmax[sub]
                for axis in range(3):
                    span = float(ext[axis])
                    if span < 1e-6:
                        continue
                    scale = _NUM_BINS / span
                    bins = np.clip(((centroids[:, axis] - cmin[axis]) * scale).astype(np.int32), 0, _NUM_BINS - 1)
                    b_counts = np.bincount(bins, minlength=_NUM_BINS)
                    bin_lo = np.repeat(inf3[None, :], _NUM_BINS, axis=0)
                    bin_hi = np.repeat(ninf3[None, :], _NUM_BINS, axis=0)
                    np.minimum.at(bin_lo, bins, tbmin)
                    np.maximum.at(bin_hi, bins, tbmax)

                    left_area = np.empty(_NUM_BINS - 1, dtype=np.float32)
                    left_cnt = np.empty(_NUM_BINS - 1, dtype=np.int32)
                    cur_lo = inf3.copy()
                    cur_hi = ninf3.copy()
                    cur_c = 0
                    for k in range(_NUM_BINS - 1):
                        if b_counts[k] > 0:
                            cur_lo = np.minimum(cur_lo, bin_lo[k])
                            cur_hi = np.maximum(cur_hi, bin_hi[k])
                            cur_c += int(b_counts[k])
                        left_cnt[k] = cur_c
                        left_area[k] = _sa(cur_lo, cur_hi) if cur_c > 0 else 0.0

                    cur_lo = inf3.copy()
                    cur_hi = ninf3.copy()
                    cur_c = 0
                    for k in range(_NUM_BINS - 2, -1, -1):
                        if b_counts[k + 1] > 0:
                            cur_lo = np.minimum(cur_lo, bin_lo[k + 1])
                            cur_hi = np.maximum(cur_hi, bin_hi[k + 1])
                            cur_c += int(b_counts[k + 1])
                        lc = int(left_cnt[k])
                        if lc == 0 or cur_c == 0:
                            continue
                        cost = 0.5 + (lc * float(left_area[k]) + cur_c * _sa(cur_lo, cur_hi)) / parent_sa
                        if cost < best_cost:
                            best_cost = cost
                            split_axis = axis
                            split_pos = float(cmin[axis]) + (k + 1) * (span / _NUM_BINS)

            if cnt <= 32768 and best_cost >= cnt and cnt <= leaf_size * 2:
                left_arr[ni] = start
                count_arr[ni] = cnt
                continue

            left_mask = centroids[:, split_axis] < split_pos
            n_left = int(np.count_nonzero(left_mask))
            if n_left == 0 or n_left == cnt:
                # Fallback median split on best axis
                med = np.argsort(centroids[:, best_axis], kind="quicksort")
                order[start:end] = sub[med]
                mid = (start + end) // 2
            else:
                order[start:end] = np.concatenate((sub[left_mask], sub[~left_mask]))
                mid = start + n_left

        left_idx = node_count
        right_idx = node_count + 1
        node_count += 2
        left_arr[ni] = left_idx
        count_arr[ni] = 0
        stack.append((right_idx, mid, end, depth + 1))
        stack.append((left_idx, start, mid, depth + 1))

    nodes = np.empty(node_count, dtype=NODE_DTYPE)
    nodes["bmin"] = bmin_arr[:node_count]
    nodes["left_or_first"] = left_arr[:node_count]
    nodes["bmax"] = bmax_arr[:node_count]
    nodes["count"] = count_arr[:node_count]

    return BVHData(
        nodes=np.ascontiguousarray(nodes),
        tri_order=order,
        positions=np.ascontiguousarray(scene.positions[order], dtype=np.float32),
        normals=np.ascontiguousarray(scene.normals[order], dtype=np.float32),
        colors=np.ascontiguousarray(scene.colors[order], dtype=np.float32),
        mat_ids=np.ascontiguousarray(scene.mat_ids[order], dtype=np.uint32),
        max_depth=max_depth,
    )


def ray_intersect_bvh_cpu(
    bvh: BVHData,
    origin: np.ndarray,
    direction: np.ndarray,
    t_max: float = 1e30,
) -> Tuple[float, int]:
    """Reference CPU BVH ray intersection -> (best_t, tri_idx_in_bvh) or (-1, -1)."""
    d = direction.astype(np.float64)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return (-1.0, -1)
    d = d / n
    inv_d = np.where(np.abs(d) > 1e-12, 1.0 / d, np.sign(d + 1e-20) * 1e12)
    o = origin.astype(np.float64)

    nodes = bvh.nodes
    pos = bvh.positions
    best_t = float(t_max)
    best_tri = -1
    stack = [0]
    while stack:
        ni = stack.pop()
        bmin = nodes[ni]["bmin"].astype(np.float64)
        bmax = nodes[ni]["bmax"].astype(np.float64)
        t1 = (bmin - o) * inv_d
        t2 = (bmax - o) * inv_d
        tmin = float(np.max(np.minimum(t1, t2)))
        tmax = float(np.min(np.maximum(t1, t2)))
        if tmax < max(tmin, 1e-5) or tmin > best_t:
            continue

        cnt = int(nodes[ni]["count"])
        if cnt > 0:
            first = int(nodes[ni]["left_or_first"])
            for ti in range(first, first + cnt):
                v0, v1, v2 = pos[ti]
                e1 = v1.astype(np.float64) - v0.astype(np.float64)
                e2 = v2.astype(np.float64) - v0.astype(np.float64)
                h = np.cross(d, e2)
                a = float(np.dot(e1, h))
                if abs(a) < 1e-10:
                    continue
                f = 1.0 / a
                s = o - v0.astype(np.float64)
                u = f * float(np.dot(s, h))
                if u < 0.0 or u > 1.0:
                    continue
                q = np.cross(s, e1)
                v = f * float(np.dot(d, q))
                if v < 0.0 or u + v > 1.0:
                    continue
                t = f * float(np.dot(e2, q))
                if 1e-5 < t < best_t:
                    best_t = t
                    best_tri = ti
        else:
            left = int(nodes[ni]["left_or_first"])
            stack.append(left + 1)
            stack.append(left)

    return (best_t, best_tri) if best_tri >= 0 else (-1.0, -1)


def ray_intersect_bruteforce_cpu(
    positions: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    t_max: float = 1e30,
) -> Tuple[float, int]:
    """Brute-force Möller–Trumbore reference for unit tests."""
    d = direction.astype(np.float64)
    d = d / np.linalg.norm(d)
    o = origin.astype(np.float64)
    best_t = float(t_max)
    best_tri = -1
    for ti in range(positions.shape[0]):
        v0, v1, v2 = positions[ti]
        e1 = v1.astype(np.float64) - v0.astype(np.float64)
        e2 = v2.astype(np.float64) - v0.astype(np.float64)
        h = np.cross(d, e2)
        a = float(np.dot(e1, h))
        if abs(a) < 1e-10:
            continue
        f = 1.0 / a
        s = o - v0.astype(np.float64)
        u = f * float(np.dot(s, h))
        if u < 0.0 or u > 1.0:
            continue
        q = np.cross(s, e1)
        v = f * float(np.dot(d, q))
        if v < 0.0 or u + v > 1.0:
            continue
        t = f * float(np.dot(e2, q))
        if 1e-5 < t < best_t:
            best_t = t
            best_tri = ti
    return (best_t, best_tri) if best_tri >= 0 else (-1.0, -1)
