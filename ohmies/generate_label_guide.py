# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Generate static HTML net-label reference page directly from `ohmies/label_spec.json`.

Usage:
    python -m ohmies.generate_label_guide
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from .design_rules_db import WIRE_PROFILES

SPEC_PATH = Path(__file__).resolve().parent / "label_spec.json"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "net-labels.html"


def load_label_spec(path: Path = SPEC_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_html(spec_path: Path = SPEC_PATH, out_path: Path = DEFAULT_OUT) -> Path:
    spec = load_label_spec(spec_path)
    labels = spec.get("labels", [])
    categories = ["All"] + list(dict.fromkeys(item["category"] for item in labels))

    rows_html = []
    for item in labels:
        prof = WIRE_PROFILES.get(item["profile"])
        rgb = prof.color_rgb if prof else (148, 163, 184)
        swatch = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
        chips = " ".join(
            f'<button class="lbl-chip" data-copy="{escape(ex)}" type="button" title="Copy">{escape(ex)}</button>'
            for ex in item.get("examples", [])
        )
        aliases = ", ".join(escape(a) for a in item.get("legacy_aliases", [])) or "—"
        rows_html.append(
            f'<tr data-cat="{escape(item["category"])}">'
            f'<td><span class="swatch" style="background:{swatch}"></span><strong>{escape(item["prefix"])}</strong>'
            f'<div class="chips">{chips}</div></td>'
            f'<td class="cat">{escape(item["category"])}</td>'
            f'<td class="mono">{escape(item["width_rule"])}</td>'
            f'<td class="mono">{escape(item["impedance"])}</td>'
            f'<td class="mono">{escape(item["isolation"])}</td>'
            f'<td class="mono num">{escape(str(item["max_vias"]))}</td>'
            f'<td>{escape(item["use_where"])}<div class="hint">{escape(item["placement_hint"])}</div></td>'
            f'<td class="mono muted">{aliases}</td>'
            f'</tr>'
        )

    filter_btns = "\n      ".join(
        f'<button class="filter-btn{" active" if c == "All" else ""}" data-filter="{escape(c)}" type="button">{escape(c)}</button>'
        for c in categories
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ohmies Net Labels</title>
  <style>
    :root {{
      --bg: #0d1016;
      --panel: #151a24;
      --elev: #1d2432;
      --border: #2e384c;
      --text: #f1f5f9;
      --sub: #94a3b8;
      --muted: #64748b;
      --accent: #38e0a0;
      --cyan: #4cc9f0;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    header {{
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 18px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 12px 24px;
    }}
    header h1 {{
      margin: 0;
      font-size: 20px;
      letter-spacing: -0.01em;
    }}
    header p {{
      margin: 0;
      color: var(--sub);
      font-size: 13px;
    }}
    main {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 20px 24px 48px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
      align-items: center;
    }}
    #search {{
      flex: 1 1 240px;
      max-width: 340px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--panel);
      color: var(--text);
      font-size: 13px;
    }}
    #search:focus {{ outline: 1px solid var(--accent); border-color: var(--accent); }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .filter-btn {{
      border: 1px solid var(--border);
      background: var(--elev);
      color: var(--sub);
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 12px;
      cursor: pointer;
    }}
    .filter-btn.active {{
      background: var(--accent);
      color: #091214;
      border-color: var(--accent);
      font-weight: 600;
    }}
    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--panel);
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th {{
      text-align: left;
      padding: 10px 12px;
      background: var(--elev);
      color: var(--sub);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    td {{
      padding: 11px 12px;
      border-bottom: 1px solid #222a3a;
      vertical-align: top;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr.hidden {{ display: none; }}
    .swatch {{
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 2px;
      margin-right: 7px;
      vertical-align: middle;
    }}
    .chips {{ margin-top: 6px; display: flex; flex-wrap: wrap; gap: 4px; }}
    .lbl-chip {{
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 11px;
      padding: 2px 6px;
      border: 1px solid var(--border);
      border-radius: 4px;
      background: #10141c;
      color: var(--cyan);
      cursor: pointer;
    }}
    .lbl-chip:hover {{ border-color: var(--accent); color: var(--text); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; white-space: nowrap; }}
    .num {{ text-align: right; }}
    .cat {{ color: var(--sub); white-space: nowrap; }}
    .muted {{ color: var(--muted); white-space: normal; }}
    .hint {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
    .grid-notes {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-top: 18px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .card h2 {{ margin: 0 0 8px; font-size: 14px; }}
    .card p, .card li {{ margin: 0 0 6px; font-size: 13px; color: var(--sub); }}
    .card ul {{ margin: 0; padding-left: 18px; }}
    pre {{
      margin: 8px 0 0;
      padding: 10px 12px;
      background: #0b0e14;
      border: 1px solid #222a3a;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 12px;
      color: #d6e2f0;
    }}
    #toast {{
      position: fixed;
      bottom: 18px;
      right: 18px;
      background: var(--accent);
      color: #091214;
      padding: 7px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.15s ease;
    }}
    #toast.show {{ opacity: 1; }}
  </style>
</head>
<body>
  <header>
    <h1>Ohmies Net Labels</h1>
    <p>{len(labels)} label classes from <code>ohmies/label_spec.json</code>. Defaults: 0.50 mm power, 0.30 mm signal, 0.20 mm clearance.</p>
  </header>
  <main>
    <div class="controls">
      <input id="search" type="search" placeholder="Filter by label, use, or alias..." autocomplete="off">
      <div class="filters" role="group" aria-label="Category filter">
      {filter_btns}
      </div>
    </div>

    <div class="table-wrap">
      <table id="label-table">
        <thead>
          <tr>
            <th>Label &amp; examples (click to copy)</th>
            <th>Category</th>
            <th>Width</th>
            <th>Impedance</th>
            <th>Isolation</th>
            <th>Max vias</th>
            <th>Use where</th>
            <th>Also matches</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>

    <div class="grid-notes">
      <section class="card">
        <h2>Adopting with existing schematics</h2>
        <ul>
          <li>Keep existing labels such as <code>+3V3</code>, <code>VCC</code>, <code>GND</code>, <code>SCL</code>, <code>SDA</code>, and <code>Net-(J1-Vcc)</code> — Ohmies already matches every entry in the <em>Also matches</em> column.</li>
          <li>Add prefixes only where routing needs tighter control: <code>RF_</code> for 50 Ω, <code>USB_D+</code>/<code>USB_D-</code> for 90 Ω, <code>ANA_</code> for sensitive analog, and <code>SW_</code> for switching nodes.</li>
          <li>Rename gradually per sheet when revising a design; mixed old and new names work together.</li>
        </ul>
      </section>
      <section class="card">
        <h2>Expanding the spec</h2>
        <p>Add an object to <code>labels</code> in <code>ohmies/label_spec.json</code> and regenerate this page with <code>python -m ohmies.generate_label_guide</code>:</p>
        <pre>{{
  "id": "motor_drv",
  "category": "Power",
  "prefix": "MOT_",
  "examples": ["MOT_A", "MOT_B"],
  "profile": "PWR_HIGH",
  "width_rule": "0.50 mm+ (IPC-2221)",
  "impedance": "—",
  "isolation": "4W",
  "max_vias": 1,
  "use_where": "Stepper or brushed motor phase outputs.",
  "placement_hint": "Keep near driver IC and terminal block.",
  "legacy_aliases": ["VMOT"]
}}</pre>
      </section>
    </div>
  </main>
  <div id="toast" role="status" aria-live="polite"></div>
  <script>
    const search = document.getElementById("search");
    const rows = Array.from(document.querySelectorAll("#label-table tbody tr"));
    const btns = Array.from(document.querySelectorAll(".filter-btn"));
    const toast = document.getElementById("toast");
    let activeCat = "All";

    function applyFilter() {{
      const q = search.value.trim().toLowerCase();
      for (const tr of rows) {{
        const catOk = activeCat === "All" || tr.dataset.cat === activeCat;
        const txtOk = !q || tr.textContent.toLowerCase().includes(q);
        tr.classList.toggle("hidden", !(catOk && txtOk));
      }}
    }}

    btns.forEach(b => b.addEventListener("click", () => {{
      activeCat = b.dataset.filter;
      btns.forEach(x => x.classList.toggle("active", x === b));
      applyFilter();
    }}));
    search.addEventListener("input", applyFilter);

    let timer;
    document.addEventListener("click", async (e) => {{
      const btn = e.target.closest(".lbl-chip");
      if (!btn) return;
      const val = btn.dataset.copy;
      try {{
        await navigator.clipboard.writeText(val);
        toast.textContent = "Copied " + val;
        toast.classList.add("show");
        clearTimeout(timer);
        timer = setTimeout(() => toast.classList.remove("show"), 1200);
      }} catch (_) {{}}
    }});
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_html()
    print(f"Generated {p}")
