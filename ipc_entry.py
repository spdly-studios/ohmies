# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""KiCad 10/11 IPC API plugin entrypoint for Ohmies."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

# Prevent crashes when libraries write to stdout/stderr under pythonw.exe
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()

# Ensure plugin root is importable when launched out-of-process by KiCad
PLUGIN_ROOT = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))


def main() -> int:
    import wx
    from ohmies.kicad_ipc import (
        apply_all_via_ipc,
        apply_copper_pours_via_ipc,
        apply_placements_via_ipc,
        apply_routes_via_ipc,
        apply_silkscreen_via_ipc,
        connect_kicad,
        read_board_via_ipc,
    )
    from ohmies.ui.main_dialog import OhmiesDialog

    app = wx.App(False)
    try:
        kicad = connect_kicad(os.environ.get("KICAD_API_SOCKET"))
        kboard = kicad.get_board()
        board_model = read_board_via_ipc(kboard)
    except Exception as exc:
        wx.MessageBox(
            f"Could not connect to KiCad 10 IPC API.\n\n"
            f"Make sure 'Enable KiCad API' is checked in Preferences → Plugins "
            f"and a board is open in the PCB Editor.\n\nDetails: {exc}",
            "Ohmies",
            wx.OK | wx.ICON_ERROR,
        )
        return 1

    def on_apply(tracks, vias, route_mode="replace_unlocked"):
        return apply_routes_via_ipc(kboard, tracks, vias, route_mode=route_mode)

    def on_place(footprints):
        return apply_placements_via_ipc(kboard, footprints)

    def on_silk(placements):
        return apply_silkscreen_via_ipc(kboard, placements)

    def on_pour(pours, pour_mode="replace_ohmies"):
        return apply_copper_pours_via_ipc(kboard, pours, pour_mode=pour_mode)

    def on_apply_all(
        footprints=None,
        tracks=None,
        vias=None,
        pours=None,
        silk_placements=None,
        route_mode="replace_unlocked",
        pour_mode="replace_ohmies",
    ):
        return apply_all_via_ipc(
            kboard,
            footprints=footprints,
            tracks=tracks,
            vias=vias,
            pours=pours,
            silk_placements=silk_placements,
            route_mode=route_mode,
            pour_mode=pour_mode,
        )

    dlg = OhmiesDialog(
        None, board=board_model,
        apply_callback=on_apply, place_callback=on_place, silk_callback=on_silk, pour_callback=on_pour,
        apply_all_callback=on_apply_all,
    )
    dlg.ShowModal()
    dlg.Destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
