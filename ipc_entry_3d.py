"""KiCad 10/11 IPC API entrypoint for the separate Ohmies 3D RT toolbar button."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

# Prevent crashes when libraries write to stdout/stderr under pythonw.exe
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

# Ensure plugin root is importable when launched out-of-process by KiCad
PLUGIN_ROOT = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))


def _resolve_board_path(kboard) -> Optional[Path]:
    """Extract the on-disk `.kicad_pcb` path from a `kipy` board handle if available."""
    candidates = []
    doc = getattr(kboard, "document", None)
    if doc is not None:
        bf = getattr(doc, "board_filename", None)
        if bf:
            candidates.append(str(bf))
        proj = getattr(doc, "project", None)
        if proj is not None:
            pdir = getattr(proj, "path", None)
            pname = getattr(proj, "name", None)
            if pdir and bf:
                candidates.append(str(Path(str(pdir)) / str(bf)))
            if pdir and pname:
                candidates.append(str(Path(str(pdir)) / f"{pname}.kicad_pcb"))
    name = getattr(kboard, "name", None)
    if name:
        candidates.append(str(name))

    for c in candidates:
        p = Path(c)
        if p.exists() and p.suffix.lower() == ".kicad_pcb":
            return p
    return None


def _enable_dpi_awareness() -> None:
    """Enable Windows Per-Monitor v2 DPI awareness so text and 3D viewport stay sharp."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            return
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-3)):  # PER_MONITOR_AWARE
            return
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def main() -> int:
    _enable_dpi_awareness()
    import wx
    from ohmies.kicad_ipc import connect_kicad, read_board_via_ipc
    from ohmies.ui.viewer3d_window import Ohmies3DWindow

    app = wx.App(False)
    kboard = None
    board_path: Optional[Path] = None
    board_model = None

    try:
        kicad = connect_kicad(os.environ.get("KICAD_API_SOCKET"))
        kboard = kicad.get_board()
        board_path = _resolve_board_path(kboard)
        try:
            board_model = read_board_via_ipc(kboard)
        except Exception:
            board_model = None
    except Exception as exc:
        # Still open the standalone viewer so user can load any .kicad_pcb / .glb directly
        wx.MessageBox(
            f"Could not connect to KiCad 10 IPC API — opening standalone viewer.\n\n"
            f"Use 'Open .kicad_pcb / .glb...' to load a board manually.\n\nDetails: {exc}",
            "Ohmies 3D RT",
            wx.OK | wx.ICON_WARNING,
        )

    def reload_from_kicad() -> Tuple[Optional[Path], object]:
        kk = connect_kicad(os.environ.get("KICAD_API_SOCKET"))
        kb = kk.get_board()
        bp = _resolve_board_path(kb)
        bm = None
        try:
            bm = read_board_via_ipc(kb)
        except Exception:
            bm = None
        return bp, bm

    win = Ohmies3DWindow(
        None,
        board_path=board_path,
        board_model=board_model,
        reload_callback=reload_from_kicad if kboard is not None else None,
    )
    win.Show()
    app.MainLoop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
