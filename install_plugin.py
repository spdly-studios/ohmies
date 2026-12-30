# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Install Ohmies as both a KiCad 10/11 IPC API plugin AND legacy SWIG ActionPlugin."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def find_kicad_10_user_dir() -> Path:
    candidates = [
        Path.home() / "OneDrive" / "Documents" / "KiCad" / "10.0",
        Path.home() / "Documents" / "KiCad" / "10.0",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def generate_icon(out_path: Path) -> None:
    from PIL import Image, ImageDraw

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (128, 128), (18, 24, 38, 255))
    draw = ImageDraw.Draw(img)
    # Rounded border
    draw.rounded_rectangle([4, 4, 123, 123], radius=22, outline=(72, 219, 178, 255), width=6)
    # Stylized PCB routing trace + via
    draw.line([(24, 92), (50, 92), (76, 36), (104, 36)], fill=(255, 196, 61, 255), width=12)
    draw.line([(24, 36), (48, 36), (78, 92), (104, 92)], fill=(72, 219, 178, 255), width=10)
    # Via rings
    draw.ellipse([12, 24, 36, 48], fill=(235, 220, 140, 255), outline=(18, 24, 38, 255), width=3)
    draw.ellipse([19, 31, 29, 41], fill=(18, 24, 38, 255))
    draw.ellipse([92, 24, 116, 48], fill=(235, 220, 140, 255), outline=(18, 24, 38, 255), width=3)
    draw.ellipse([99, 31, 109, 41], fill=(18, 24, 38, 255))
    draw.ellipse([92, 80, 116, 104], fill=(235, 220, 140, 255), outline=(18, 24, 38, 255), width=3)
    draw.ellipse([99, 87, 109, 97], fill=(18, 24, 38, 255))
    draw.ellipse([12, 80, 36, 104], fill=(235, 220, 140, 255), outline=(18, 24, 38, 255), width=3)
    draw.ellipse([19, 87, 29, 97], fill=(18, 24, 38, 255))
    img.save(out_path)


def generate_3d_icon(out_path: Path) -> None:
    """Generate a distinct 3D raytraced PCB icon matching Ohmies' dark/copper/teal palette."""
    from PIL import Image, ImageDraw

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (128, 128), (18, 24, 38, 255))
    draw = ImageDraw.Draw(img)
    # Rounded border (copper accent distinguishes 3D RT from router icon)
    draw.rounded_rectangle([4, 4, 123, 123], radius=22, outline=(255, 122, 0, 255), width=6)
    # Isometric PCB slab faces
    top = [(64, 44), (108, 66), (64, 88), (20, 66)]
    left = [(20, 66), (64, 88), (64, 102), (20, 80)]
    right = [(64, 88), (108, 66), (108, 80), (64, 102)]
    draw.polygon(left, fill=(38, 118, 92, 255))
    draw.polygon(right, fill=(24, 78, 62, 255))
    draw.polygon(top, fill=(44, 152, 112, 255), outline=(72, 219, 178, 255))
    # Gold ENIG pad + copper trace on top face
    draw.polygon([(46, 65), (64, 56), (82, 65), (64, 74)], fill=(255, 196, 61, 255))
    # Incoming ray beam + reflected specular spark
    draw.line([(26, 20), (64, 64)], fill=(255, 224, 130, 255), width=5)
    draw.line([(64, 64), (102, 24)], fill=(56, 189, 248, 255), width=5)
    draw.ellipse([18, 14, 34, 30], fill=(255, 196, 61, 255))
    draw.ellipse([57, 57, 71, 71], fill=(255, 255, 255, 255))
    img.save(out_path)


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def install(kicad_user_dir: Path | None = None, include_swig: bool = False) -> tuple[Path, Path | None]:
    base = kicad_user_dir or find_kicad_10_user_dir()
    icon_path = PROJECT_ROOT / "resources" / "ohmies_icon.png"
    if not icon_path.exists():
        generate_icon(icon_path)
    icon_3d_path = PROJECT_ROOT / "resources" / "ohmies_3d_icon.png"
    if not icon_3d_path.exists():
        generate_3d_icon(icon_3d_path)

    # 1. Modern KiCad 10/11 IPC API plugin (single primary installation)
    ipc_dst = base / "plugins" / "ohmies"
    ipc_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("plugin.json", "ipc_entry.py", "ipc_entry_3d.py", "requirements.txt", "README.md"):
        src = PROJECT_ROOT / fname
        if src.exists():
            shutil.copy2(src, ipc_dst / fname)
    _copy_tree(PROJECT_ROOT / "ohmies", ipc_dst / "ohmies")
    _copy_tree(PROJECT_ROOT / "resources", ipc_dst / "resources")
    guide = PROJECT_ROOT / "net-labels.html"
    if guide.exists():
        shutil.copy2(guide, ipc_dst / "net-labels.html")

    # Remove any old ViaPath IPC / SWIG plugin folders so KiCad shows only one Ohmies entry
    old_ipc = base / "plugins" / "viapath"
    if old_ipc.exists():
        shutil.rmtree(old_ipc)
    for old_name in ("viapath", "viapath_swig", "ohmies", "ohmies_swig"):
        old_swig = base / "scripting" / "plugins" / old_name
        if old_swig.exists():
            shutil.rmtree(old_swig)

    swig_dst: Path | None = None
    if include_swig:
        swig_dst = base / "scripting" / "plugins" / "ohmies_swig"
        swig_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / "__init__.py", swig_dst / "__init__.py")
        _copy_tree(PROJECT_ROOT / "ohmies", swig_dst / "ohmies")
        _copy_tree(PROJECT_ROOT / "resources", swig_dst / "resources")

    return ipc_dst, swig_dst


if __name__ == "__main__":
    with_swig = "--with-swig" in sys.argv
    ipc, swig = install(include_swig=with_swig)
    print(f"Installed Ohmies (IPC) -> {ipc}")
    if swig:
        print(f"Installed Ohmies (SWIG) -> {swig}")
