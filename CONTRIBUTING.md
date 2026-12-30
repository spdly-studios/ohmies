# Contributing to Ohmies

Ohmies is source-available under the PolyForm Noncommercial License 1.0.0, not open source. It is published so it can be read, run, changed and shared for noncommercial purposes, not so it can be used commercially. Read [LICENCE](LICENCE) before you send anything.

## What a contribution means here

A contribution is any code, test, documentation, data table or other change you send for inclusion in this repository, by pull request or any other means.

In plain terms: by sending a contribution you license it to Shivaprasad V under the same PolyForm Noncommercial License 1.0.0 terms as the rest of the project, and you confirm that you have the right to license it. Those are the three points below.

By sending a contribution you agree that:

1. You own it, or you have the right to license it.
2. You license it to Shivaprasad V on a perpetual, worldwide, royalty-free, irrevocable basis, including the right to relicense it, sublicense it and license it commercially.
3. It becomes part of Ohmies and is covered by the PolyForm Noncommercial License 1.0.0 for everyone else, on the same terms as the rest of the code.

Point 2 is what lets this project take outside work while staying non-commercial. Without it a patch could not be relicensed, and the two positions cannot both hold. If you do not agree to it, open an issue instead of a pull request.

You keep no other rights over the contribution once it is merged.

## Before you open a pull request

- Open an issue first for anything larger than a bug fix, so the approach can be agreed before you write it.
- Keep one change to one subject. Do not mix a fix, a refactor and a feature in the same pull request.
- Run the test suite and make sure it passes:

  ```bash
  python -m pytest -v
  ```

  The suite covers auto-placement, keepout transforms, GPU and CPU routing
  parity, raytracer internals, impedance solvers, IPC sizing, silkscreen, the
  fab config sets and end-to-end routing with `kicad-cli pcb drc`. Some
  end-to-end tests need KiCad's `kicad-cli` on `PATH`.
- Match the code around you: type hints, `from __future__ import annotations`, dataclasses in `ohmies/models.py`, no new dependency without a reason in the pull request.
- Do not change board behaviour, the test boards in `test_boards/`, or the defaults of the config sets as part of an unrelated change.
- Say what you measured and how, if you claim a speed or routing improvement. Numbers in the README come from the benchmark in `python -m ohmies gpu-info` and the boards in `test_boards/`.

## Licence headers

Every Python file starts with these two lines:

```python
# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
```

Keep them in new files you add. `PolyForm-Noncommercial-1.0.0` is the PolyForm Noncommercial License 1.0.0 in [LICENCE](LICENCE), which also carries `Required Notice: Copyright Shivaprasad V (2026)`; the Notices clause makes that notice binding, so any copy passed on must carry it.

`ohmies/kicad_swig.py` is the one exception. It imports `pcbnew`, the KiCad Python module, which is GPL-3.0-or-later code, so that file is licensed GPL-3.0-or-later and its header says so. Do not add another `pcbnew` import anywhere else: it would pull a file out of the PolyForm Noncommercial License 1.0.0 and into the GPL. Use the IPC adapter in `ohmies/kicad_ipc.py` or the headless reader in `ohmies/kicad_sexpr.py` instead.

## Documentation

If you change a flag, a preset, a file path or a test count, change it in the same pull request in `README.md`, `DOCUMENTATION.md`, `SPEC.md` and, where it appears there, `index.html`. Every claim in those files is meant to be checkable in the code.
