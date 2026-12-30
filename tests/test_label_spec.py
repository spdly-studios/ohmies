# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Tests for modular net-label specification and generated HTML reference."""

from pathlib import Path

from ohmies.design_rules_db import WIRE_PROFILES
from ohmies.generate_label_guide import generate_html, load_label_spec


def test_label_spec_valid_and_html_generated(tmp_path: Path):
    spec = load_label_spec()
    labels = spec["labels"]
    assert len(labels) >= 12
    ids = set()
    for item in labels:
        assert item["id"] not in ids
        ids.add(item["id"])
        assert item["profile"] in WIRE_PROFILES, f"Unknown profile {item['profile']} in {item['id']}"
        assert item["examples"]
        assert item["use_where"]

    out = generate_html(out_path=tmp_path / "net-labels.html")
    html = out.read_text(encoding="utf-8")
    assert "Ohmies Net Labels" in html
    assert "USB_D+" in html
    assert "RF_50R" in html
    assert "I2C_SDA" in html
    assert "ANA_OUT" in html
    assert "Net-(J1-Vcc)" in html
