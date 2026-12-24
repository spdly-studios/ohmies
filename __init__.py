# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Legacy KiCad 10 SWIG ActionPlugin entrypoint for Ohmies."""

from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

try:
    from ohmies.kicad_swig import register_action_plugin
    register_action_plugin()
except Exception:
    # Safe when imported outside KiCad's pcbnew host process
    pass
