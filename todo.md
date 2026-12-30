# Ohmies — what to build next

A working list, most valuable first. Each line was checked against the code when it was written,
not against the README; when the code moves, fix the line rather than trusting it.

Sizes: **small** is a focused change with tests, **medium** touches the router or the placer and
needs new geometry tests, **large** changes what boards the tool can accept at all.

Already promised on the Ohmies site, so not repeated here: BGA escape fanout, push-and-shove
editing, and experimental meander tuning.

Status key: **DONE** shipped and tested, **PARTLY** some of it exists, **TODO** not started.

---

## 1. Route differential pairs as pairs — TODO (medium)

**Today.** Each side of a pair is routed on its own and the shorter side gets trombone meanders
afterwards to equalise skew (`OhmiesRouter._try_add_length_meander`, driven from
`OhmiesRouter.route`). The impedance solver already computes the gap for 90 and 100 ohm pairs
(`ohmies/impedance.py`), and `NetRule.diff_gap_mm` holds it, but the router never reads it as a
constraint. Nothing keeps the two traces side by side.

**Build.** Route the first side, then route its partner against a coupling band: a cost added to
the distance field that is cheapest at `gap + width` from the first side's cells and expensive
closer or much further away. Commit both before moving to the next net. Keep the independent
route as a fallback whenever the band would make the partner unroutable, and keep the meander
pass for whatever skew is left.

**Done when.** A test board with a 90 ohm pair routes both sides with a measured edge-to-edge gap
within 10% of `diff_gap_mm` over the parallel run, the skew the meander pass has to fix is smaller
than with independent routing, and a board where the band cannot work still completes 100%.

---

## 2. Re-route on a board that already has copper — DONE

**Was.** A run started from the bare pad grid and ended by assigning `board.tracks` and
`board.vias` its own output, so a second run threw away everything already routed, hand edits
included. Existing copper was neither an obstacle nor preserved.

**Now.** `ohmies/connectivity.py` works out which pads the copper already on the board joins (a
union-find over pads, tracks and vias, with real layer and contact rules). `OhmiesRouter` keeps
that copper by default, seeds every search from a base grid that contains it, so it blocks other
nets, and only routes the gaps: a net already joined is left alone, a partly routed net has its
islands bridged. A net named in `reroute_nets` (CLI `--reroute NET`) is the only one whose copper
is replaced; `--ignore-existing-copper` restores the old behaviour.

**Tests.** `tests/test_reroute_existing_copper.py` — copper kept, only the gap routed, a new route
of another net cannot cross existing copper on the same layer, a named net is re-routed from
scratch, ignoring restores the old behaviour, and the connectivity rules themselves.

---

## 3. A DRC fix pass — TODO (medium)

**Today.** KiCad's DRC is a button that prints a report (`ohmies/ui/main_dialog.py`) and
`ohmies/standards_engine.py` scores the board. Nothing repairs anything.

**Build.** A bounded repair pass that acts only on what was flagged: widen a trace that fails
current density, open a clearance by nudging or re-routing the shorter of the two segments, move a
silk label off a pad, add a via where the SI report names a return-path break. Re-audit after each
repair, stop when clean or when the budget is spent, and report every change with the violation it
fixed. Never touch copper the user locked.

**Done when.** On a board with seeded violations the pass clears them, every repair is listed with
the rule it satisfied, a board it cannot fix comes back with the remaining violations named rather
than a partial silent edit, and the pass is off unless asked for.

---

## 4. Fab package in one step — TODO (small-medium)

**Today.** There is no gerber, drill, BOM, CPL or panelisation code anywhere in the repo. The
JLCPCB presets and DFM audit exist (`ohmies/jlcpcb.py`), so the checks are there but the files a
fab needs are not.

**Build.** One command that writes the set: gerbers and drill through `kicad-cli` with the
JLCPCB / PCBWay naming, a BOM from footprints and values, a CPL with rotation and side, and a zip
laid out the way the fab's upload page expects. Refuse to write the package while the DFM audit
is a CAM Fail.

**Done when.** A test board produces a package whose files carry the fab's expected names, the
BOM and CPL rows match the footprints on the board, and a board that fails DFM produces no
package and says why.

---

## 5. Stitching and thermal vias — TODO (small-medium)

**Today.** `generate_copper_pours()` in `ohmies/copper_pour.py` emits zone polygons only, and
`ohmies/si_analyzer.py` names return-path breaks without filling them.

**Build.** A stitching pass that fills a pour with vias on a pitch, skipping cells too close to
foreign copper, pads or the board edge; and thermal vias under a pad that needs them, sized from
the pad and the current. Report the count and the resulting via-to-via pitch.

**Done when.** A poured board comes back with stitching vias inside the pour polygon and none
within clearance of other nets, thermal vias land under the named pads, and a board with no pour
is unchanged.

---

## 6. Placement that knows what the router will struggle with — TODO (medium)

**Today.** Placement is netlist and courtyard driven (`ohmies/placer.py`) and routing happens
afterwards, so nothing feeds back. That is why a run can end with "a more optimal layout exists".

**Build.** Route, measure congestion and the unrouted set per region, nudge the footprints that
sit in the worst of it, re-route, and keep the layout that scores better. Bound it: a fixed number
of rounds, and only moves that stay inside Edge.Cuts with no courtyard overlap.

**Done when.** On a board the current placer handles badly, the loop reduces unrouted connections
or total length without breaking a courtyard or an edge rule, and it never returns a layout worse
than the one it started from.

---

## 7. A per-project intent file — DONE

**Was.** Everything was inferred from net names and board measurements, and the only persisted
settings were global design rules. There was no way to say "this trace is a 50 ohm line", "this
area is a patch antenna", or "route only these nets".

**Now.** `ohmies/intent.py` reads `ohmies.intent.json` beside the board (`<board>.ohmies.intent.json`
wins for one board). It sets net width, clearance, priority, via budget, layers, diff partner and
gap, match group and current; adds keepout polygons; moves and locks footprints; and can restrict a
run to named nets (`route_nets`) or force a re-route (`reroute_nets`). Unknown keys, unknown nets
and unknown footprint references are errors that name the closest match, because a silently ignored
`reroute_net` would leave the engineer believing the net was re-routed. `ohmies intent <board>`
validates and prints what the file does; `ohmies route` applies it automatically and `--no-intent`
turns it off.

**Tests.** `tests/test_intent_file.py` — parsing, typo refusal at every level, unknown net and
footprint messages, net width reaching the router, keepouts keeping copper out, `route_nets`
limiting a run, and placement moving pads with the footprint.

---

## 8. Six to eight layers, blind and buried vias, microvias — TODO (large)

**Today.** `SPEC.md` excludes them, `OhmiesRouter` caps at 4 layers (`self.nz = max(1, min(4,
...))`), the stackup table in `ohmies/stackup.py` stops at 4, and the CLI offers
`--layers {1,2,3,4}`. This is the ceiling on who can use the tool at all.

**Build.** Extend the stackup table and the layer discipline, then teach the router about via
spans that do not reach both outer layers, which changes the cost model and the DRC picture.
Microvias need a laser-drill rule set and a stackup that supports them.

**Done when.** An 8-layer board routes with blind and buried vias that only span legal layer
pairs, the stackup is right for the fab preset, and a 6-layer board with through vias only still
routes exactly as it does today.

---

## 9. Enclosure clearance check in the 3D viewer — TODO (small)

**Today.** The 3D RT viewer loads real component heights (`ohmies/raytracer/pcb_mesh.py`) and
draws them, nothing more. It already has the data a clearance check needs.

**Build.** Import an enclosure model or take its inner bounds, flag any component or copper that
crosses it, and show the offenders in the viewer.

**Done when.** A board with a part too tall for its enclosure reports that part by reference and
position, and a board that fits reports nothing.

---

## 10. KiCad 9 support and plugin-manager packaging — TODO (small)

**Today.** The plugin talks to KiCad through the IPC API (`ohmies/kicad_ipc.py`), which is KiCad
10 only, so installs stop at 10. `install_plugin.py` copies files by hand.

**Build.** A KiCad 9 path, and a `plugin.json` that installs from the KiCad Plugin and Content
Manager so a user does not run an installer at all.

**Done when.** The plugin loads on KiCad 9 and 10, and a clean install through the plugin manager
needs no terminal.
