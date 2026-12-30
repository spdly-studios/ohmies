"""Zero-dependency glTF 2.0 binary (.glb) loader for KiCad 3D PCB exports.

Parses JSON/BIN chunks directly via struct + json + numpy, resolves full
node transform hierarchies, computes smooth/flat normals when absent, and
extracts PBR material parameters + optional embedded baseColor textures.
"""

from __future__ import annotations

import io
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# glTF 2.0 component type codes -> (numpy dtype, byte size)
_COMP_TYPES: Dict[int, Tuple[np.dtype, int]] = {
    5120: (np.dtype(np.int8), 1),
    5121: (np.dtype(np.uint8), 1),
    5122: (np.dtype(np.int16), 2),
    5123: (np.dtype(np.uint16), 2),
    5125: (np.dtype(np.uint32), 4),
    5126: (np.dtype(np.float32), 4),
}

_TYPE_COUNTS: Dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_GLB_MAGIC = 0x46546C67  # b"glTF"
_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_CHUNK_BIN = 0x004E4942  # b"BIN\0"


@dataclass
class Material:
    """Linear-space PBR material for path tracing."""

    name: str = "default"
    base_color: Tuple[float, float, float] = (0.72, 0.72, 0.72)
    alpha: float = 1.0
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    kind: int = 0  # 0=generic, 1=solder_mask, 2=copper, 3=gold_pad, 4=silkscreen, 5=fr4, 6=glass


@dataclass
class SceneData:
    """Flat, world-space triangle scene ready for BVH building and GPU upload."""

    positions: np.ndarray   # (T, 3, 3) float32
    normals: np.ndarray     # (T, 3, 3) float32
    colors: np.ndarray      # (T, 3) float32 linear RGB override (-1.0 in [0] means use material color)
    mat_ids: np.ndarray     # (T,) uint32
    materials: List[Material] = field(default_factory=list)
    bounds_min: Tuple[float, float, float] = (-10.0, -1.0, -10.0)
    bounds_max: Tuple[float, float, float] = (10.0, 1.0, 10.0)
    bounding_radius: float = 15.0
    source_label: str = "Scene"

    @property
    def triangle_count(self) -> int:
        return int(self.positions.shape[0])


def classify_material_kind(name: str, base_color: Tuple[float, float, float], metallic: float, alpha: float) -> int:
    """Classify KiCad/glTF material name OR KiCad 9/10 PBR signature into semantic kinds.

    Kinds: 0=generic, 1=solder_mask, 2=copper, 3=gold_pad, 4=silkscreen, 5=fr4, 6=glass
    """
    n = name.lower()
    r, g, b = base_color
    if "mask" in n or "solder_mask" in n or "soldermask" in n:
        return 1
    if "silk" in n or "legend" in n:
        return 4
    if "fr4" in n or "substrate" in n or "board" in n or "core" in n or "body_pcb" in n:
        return 5
    if "gold" in n or "enig" in n or "finish" in n or ("pad" in n and metallic > 0.5):
        return 3
    if "copper" in n or "trace" in n or "track" in n or "via" in n or "cu" in n.split("_"):
        return 2
    if alpha < 0.70 and ("led" in n or "glass" in n or "lens" in n or "clear" in n or "acrylic" in n):
        return 6

    # KiCad 9/10 `kicad-cli pcb export glb` names materials generically ("mat_0" .. "mat_N")
    # Identify them cleanly from their exact linear PBR color + metallic + alpha signatures:
    if metallic >= 0.7:
        if r > 0.55 and g > 0.45 and b < 0.35:
            return 3  # Exposed ENIG gold / brass pad / copper
        return 2  # Tin / nickel / plated hole / metallic copper

    # Silkscreen: bright near-white matte (alpha 0.80..1.0)
    if r > 0.82 and g > 0.82 and b > 0.82 and alpha >= 0.80:
        return 4

    # Translucent solder mask: KiCad exports alpha ~0.72..0.92 with green/blue/red/black/purple tint
    if 0.70 <= alpha <= 0.94 and max(r, g, b) <= 0.82:
        return 1

    # FR-4 core: strict olive-greenish-brown opaque dielectric (avoids catching orange/tan/cream component plastics!)
    if (
        alpha > 0.95
        and 0.25 <= r <= 0.55
        and 0.28 <= g <= 0.58
        and 0.14 <= b <= 0.38
        and g >= r * 0.92
        and b < g * 0.78
        and metallic < 0.2
    ):
        return 5

    if alpha < 0.70:
        return 6
    return 0


def _quat_to_mat4(q: List[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[0, 1] = 2.0 * (x * y - z * w)
    m[0, 2] = 2.0 * (x * z + y * w)
    m[1, 0] = 2.0 * (x * y + z * w)
    m[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[1, 2] = 2.0 * (y * z - x * w)
    m[2, 0] = 2.0 * (x * z - y * w)
    m[2, 1] = 2.0 * (y * z + x * w)
    m[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s = node["scale"]
        sm = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
        m = sm @ m
    if "rotation" in node:
        m = _quat_to_mat4(node["rotation"]) @ m
    if "translation" in node:
        t = node["translation"]
        m[0, 3] = float(t[0])
        m[1, 3] = float(t[1])
        m[2, 3] = float(t[2])
    return m


def _read_accessor(gltf: dict, bin_blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    count = int(acc["count"])
    comp_dtype, comp_size = _COMP_TYPES[int(acc["componentType"])]
    n_comp = _TYPE_COUNTS[acc["type"]]

    if "bufferView" not in acc:
        return np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=np.float32)

    bv = gltf["bufferViews"][int(acc["bufferView"])]
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = comp_size * n_comp
    start = bv_offset + acc_offset

    if stride == 0 or stride == elem_bytes:
        raw = bin_blob[start : start + count * elem_bytes]
        arr = np.frombuffer(raw, dtype=comp_dtype, count=count * n_comp).reshape(count, n_comp)
    else:
        raw = np.frombuffer(bin_blob, dtype=np.uint8, count=count * stride, offset=start)
        arr = np.ndarray(
            shape=(count, n_comp),
            dtype=comp_dtype,
            buffer=raw,
            strides=(stride, comp_size),
        ).copy()

    if acc.get("normalized", False):
        if comp_dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif comp_dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif comp_dtype == np.int8:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif comp_dtype == np.int16:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
    if n_comp == 1:
        return arr.reshape(count)
    return arr


def _decode_texture_rgb(gltf: dict, bin_blob: bytes, texture_idx: int) -> Optional[np.ndarray]:
    """Decode an embedded glTF texture image to linear float32 (H, W, 3) via PIL."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        tex = gltf["textures"][texture_idx]
        src_idx = tex.get("source")
        if src_idx is None:
            return None
        img_meta = gltf["images"][int(src_idx)]
        bv_idx = img_meta.get("bufferView")
        if bv_idx is None:
            return None
        bv = gltf["bufferViews"][int(bv_idx)]
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw = bin_blob[off : off + length]
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        # sRGB -> linear
        return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)
    except Exception:
        return None


def _parse_materials(gltf: dict) -> tuple[List[Material], Dict[int, int]]:
    """Return (materials, mat_idx -> baseColorTexture_idx)."""
    materials: List[Material] = []
    tex_map: Dict[int, int] = {}
    for idx, gm in enumerate(gltf.get("materials", [])):
        name = str(gm.get("name", f"mat_{idx}"))
        pbr = gm.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [0.75, 0.75, 0.75, 1.0])
        base_color = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
        alpha = float(bcf[3]) if len(bcf) > 3 else 1.0
        metallic = float(pbr.get("metallicFactor", 1.0 if "metal" in name.lower() else 0.0))
        roughness = float(pbr.get("roughnessFactor", 0.5))
        ef = gm.get("emissiveFactor", [0.0, 0.0, 0.0])
        emissive = (float(ef[0]), float(ef[1]), float(ef[2]))
        bct = pbr.get("baseColorTexture")
        if isinstance(bct, dict) and "index" in bct:
            tex_map[idx] = int(bct["index"])

        # Clamp roughness slightly so GGX never divides by zero
        roughness = max(0.04, min(1.0, roughness))
        kind = classify_material_kind(name, base_color, metallic, alpha)
        materials.append(
            Material(
                name=name,
                base_color=base_color,
                alpha=alpha,
                metallic=metallic,
                roughness=roughness,
                emissive=emissive,
                kind=kind,
            )
        )
    if not materials:
        materials.append(Material(name="default", base_color=(0.7, 0.7, 0.7), metallic=0.0, roughness=0.5))
    return materials, tex_map


def finalize_scene(
    positions: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    mat_ids: np.ndarray,
    materials: List[Material],
    source_label: str,
    center_scene: bool = True,
) -> SceneData:
    """Filter degenerate triangles, optionally center scene, and compute bounds."""
    if positions.shape[0] == 0:
        return SceneData(
            positions=np.zeros((0, 3, 3), dtype=np.float32),
            normals=np.zeros((0, 3, 3), dtype=np.float32),
            colors=np.zeros((0, 3), dtype=np.float32),
            mat_ids=np.zeros((0,), dtype=np.uint32),
            materials=materials or [Material()],
            source_label=source_label,
        )

    e1 = positions[:, 1] - positions[:, 0]
    e2 = positions[:, 2] - positions[:, 0]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = area2 > 1e-12
    if not np.all(valid):
        positions = positions[valid]
        normals = normals[valid]
        colors = colors[valid]
        mat_ids = mat_ids[valid]

    bmin = positions.reshape(-1, 3).min(axis=0)
    bmax = positions.reshape(-1, 3).max(axis=0)
    if center_scene:
        center = 0.5 * (bmin + bmax)
        positions = (positions - center[None, None, :]).astype(np.float32, copy=False)
        bmin = bmin - center
        bmax = bmax - center

    # Normalize vertex normals safely
    n_len = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.where(n_len > 1e-8, normals / np.maximum(n_len, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    radius = float(0.5 * np.linalg.norm(bmax - bmin))
    return SceneData(
        positions=np.ascontiguousarray(positions, dtype=np.float32),
        normals=np.ascontiguousarray(normals, dtype=np.float32),
        colors=np.ascontiguousarray(colors, dtype=np.float32),
        mat_ids=np.ascontiguousarray(mat_ids, dtype=np.uint32),
        materials=materials,
        bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        bounding_radius=max(1.0, radius),
        source_label=source_label,
    )


def load_glb(path: str | Path, center_scene: bool = True) -> SceneData:
    """Load a glTF 2.0 binary (.glb) file into a flat `SceneData`."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 12:
        raise ValueError(f"Invalid GLB file (too short): {p}")

    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"Unsupported GLB header (magic={hex(magic)}, version={version}): {p}")

    offset = 12
    gltf: Optional[dict] = None
    bin_blob = b""
    limit = min(len(data), length)
    while offset + 8 <= limit:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _CHUNK_JSON:
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_blob = chunk_data

    if gltf is None:
        raise ValueError(f"GLB missing JSON chunk: {p}")

    materials, mat_tex_map = _parse_materials(gltf)
    decoded_textures: Dict[int, Optional[np.ndarray]] = {}

    def _get_tex(tex_idx: int) -> Optional[np.ndarray]:
        if tex_idx not in decoded_textures:
            decoded_textures[tex_idx] = _decode_texture_rgb(gltf, bin_blob, tex_idx)
        return decoded_textures[tex_idx]

    tri_pos_list: List[np.ndarray] = []
    tri_nrm_list: List[np.ndarray] = []
    tri_col_list: List[np.ndarray] = []
    tri_mat_list: List[np.ndarray] = []

    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])

    def _visit_node(node_idx: int, parent_mat: np.ndarray) -> None:
        node = nodes[node_idx]
        world = parent_mat @ _node_local_matrix(node)
        if "mesh" in node:
            mesh = meshes[int(node["mesh"])]
            rot3 = world[:3, :3]
            try:
                nrm_mat = np.linalg.inv(rot3).T
            except np.linalg.LinAlgError:
                nrm_mat = rot3
            trans = world[:3, 3]

            for prim in mesh.get("primitives", []):
                mode = int(prim.get("mode", 4))
                if mode != 4:
                    continue
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                raw_pos = _read_accessor(gltf, bin_blob, int(attrs["POSITION"])).astype(np.float64)
                world_pos = (raw_pos @ rot3.T) + trans[None, :]

                if "indices" in prim:
                    idx = _read_accessor(gltf, bin_blob, int(prim["indices"])).astype(np.int64).reshape(-1)
                else:
                    idx = np.arange(raw_pos.shape[0], dtype=np.int64)
                tri_count = idx.shape[0] // 3
                if tri_count == 0:
                    continue
                idx = idx[: tri_count * 3].reshape(tri_count, 3)
                tp = world_pos[idx].astype(np.float32)

                if "NORMAL" in attrs:
                    raw_nrm = _read_accessor(gltf, bin_blob, int(attrs["NORMAL"])).astype(np.float64)
                    wn = raw_nrm @ nrm_mat.T
                    nl = np.linalg.norm(wn, axis=1, keepdims=True)
                    wn = np.where(nl > 1e-8, wn / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0]))
                    tn = wn[idx].astype(np.float32)
                else:
                    e1 = tp[:, 1] - tp[:, 0]
                    e2 = tp[:, 2] - tp[:, 0]
                    fn = np.cross(e1, e2)
                    fl = np.linalg.norm(fn, axis=1, keepdims=True)
                    fn = np.where(fl > 1e-12, fn / np.maximum(fl, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    tn = np.repeat(fn[:, None, :], 3, axis=1)

                mat_idx = int(prim.get("material", 0))
                mat_idx = max(0, min(mat_idx, len(materials) - 1))
                tm = np.full((tri_count,), mat_idx, dtype=np.uint32)

                # Per-triangle linear color override (-1 sentinel means use material base_color)
                tc = np.full((tri_count, 3), -1.0, dtype=np.float32)
                if "COLOR_0" in attrs:
                    raw_col = _read_accessor(gltf, bin_blob, int(attrs["COLOR_0"])).astype(np.float32)
                    if raw_col.shape[1] >= 3:
                        tc = raw_col[idx, :3].mean(axis=1)
                elif mat_idx in mat_tex_map and "TEXCOORD_0" in attrs:
                    img = _get_tex(mat_tex_map[mat_idx])
                    if img is not None:
                        uv = _read_accessor(gltf, bin_blob, int(attrs["TEXCOORD_0"])).astype(np.float32)
                        tri_uv = uv[idx].mean(axis=1)
                        ih, iw = img.shape[0], img.shape[1]
                        ux = np.clip((np.mod(tri_uv[:, 0], 1.0) * (iw - 1)).astype(np.int32), 0, iw - 1)
                        vy = np.clip((np.mod(tri_uv[:, 1], 1.0) * (ih - 1)).astype(np.int32), 0, ih - 1)
                        mat_bc = np.array(materials[mat_idx].base_color, dtype=np.float32)
                        tc = img[vy, ux] * mat_bc[None, :]

                tri_pos_list.append(tp)
                tri_nrm_list.append(tn)
                tri_col_list.append(tc)
                tri_mat_list.append(tm)

        for ch in node.get("children", []):
            _visit_node(int(ch), world)

    scenes = gltf.get("scenes", [])
    if scenes:
        active_scene = scenes[int(gltf.get("scene", 0))]
        roots = [int(n) for n in active_scene.get("nodes", [])]
    else:
        roots = list(range(len(nodes)))

    ident = np.eye(4, dtype=np.float64)
    for r in roots:
        _visit_node(r, ident)

    if not tri_pos_list:
        return finalize_scene(
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint32),
            materials,
            source_label=f"GLB: {p.name}",
            center_scene=center_scene,
        )

    positions = np.concatenate(tri_pos_list, axis=0)
    normals = np.concatenate(tri_nrm_list, axis=0)
    colors = np.concatenate(tri_col_list, axis=0)
    mat_ids = np.concatenate(tri_mat_list, axis=0)

    # KiCad exports glTF in meters (very small coords) -> scale to millimeters for consistent UI camera feel
    span = float(np.max(positions.reshape(-1, 3).max(axis=0) - positions.reshape(-1, 3).min(axis=0)))
    if 0.0 < span < 2.0:
        positions = positions * 1000.0

    return finalize_scene(
        positions=positions,
        normals=normals,
        colors=colors,
        mat_ids=mat_ids,
        materials=materials,
        source_label=f"GLB: {p.name}",
        center_scene=center_scene,
    )
