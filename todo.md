# Ohmies — what to build next

A working list, most valuable first. Each line was checked against the code when it was written,
not against the README; when the code moves, fix the line rather than trusting it.

Sizes: **small** is a focused change with tests, **medium** touches the router or the placer and
needs new geometry tests, **large** changes what boards the tool can accept at all.

Already promised on the Ohmies site, so not repeated here: BGA escape fanout, push-and-shove
editing, and experimental meander tuning.

Status key: **DONE** shipped and tested, **PARTLY** some of it exists, **TODO** not started.

---

## 1. Route differential pairs as pairs — DONE

**Was.** Each side of a pair was routed on its own and the shorter side got trombone meanders
afterwards to equalise skew (`OhmiesRouter._try_add_length_meander`). The impedance solver already
computed the gap for 90 and 100 ohm pairs and `NetRule.diff_gap_mm` held it, but the router never
read it as a constraint, so nothing kept the two traces side by side.

**Now.** A pair's two sides are routed back to back. The first side routes normally; the second is
laid beside it by offsetting that run sideways by the trace width plus the gap, mitred at every
corner so the offset stays exactly parallel (`_offset_polyline`). The offset grows in small steps
until the path clears every other net, so the gap achieved is the declared gap or the smallest the
clearance rules allow, and the run reports which. Every attempt ends in exactly one of two
counters - coupled, or fallen back - so a pair that quietly routed independently cannot pass for a
coupled one. `--no-diff-coupling` restores the old behaviour.

**Limit, stated plainly.** The offset cannot express a partner that changes layer, and it needs
room: when the pads are not already at the pair's pitch the two sides would have to converge out of
their pads, which is a fanout this router does not do yet, so that pair falls back to independent
routing plus meanders. Measured on the test pair: coupled gap exactly 0.45 mm with 0.000 mm skew,
against 0.073 mm skew routed independently; with a keepout forcing a detour, 0.225 mm against
0.413 mm.

**Tests.** `tests/test_diff_pair_coupling.py` - the declared gap is held and the pair needs no
length correction, coupling cuts the skew on a detour, every attempt lands in exactly one counter,
a partner that changes layer is refused, and the offset geometry itself.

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

## 3. A DRC fix pass — PARTLY

**Was.** KiCad's DRC was a button that prints a report and the standards engine scores the board.
Nothing repaired anything.

**Now.** `ohmies/drc_fix.py` repairs two kinds of finding, in bounded rounds, re-checking every
repair before it keeps it and reverting one that does not help:

* **Minimum trace width** - a track narrower than its net rule (or the fab floor) is widened to the
  width it should have been, unless widening it would break a clearance rule.
* **Clearance** - two tracks of different nets closer than the rules allow: the shorter of the two
  nets is re-routed on its own at the raised clearance, using the router's `route_nets` /
  `reroute_nets` so the rest of the board is untouched.

Anything it cannot repair is reported with the reason, and a failed repair leaves the board exactly
as it was found. `ohmies drc-fix <board> -o <out>` prints the report, exits 0 when the board ends
clean and 1 when findings remain.

**Still to do in this item.** Two of the four repairs the list named are not here:

* **Return-path break** - needs a reference plane the board has to declare, and the router has no
  model of one yet. Reported as unfixed today.
* **Silk label over a pad** - that is the silkscreen pass's job and its placements are not on the
  `BoardModel`, so the fix pass cannot see them. Reported as unfixed today.

**Tests.** `tests/test_drc_fix.py` - a narrow track widened to its rule, a clearance violation
repaired by re-routing the shorter net, an unfixable finding reported with its reason and no partial
edit left behind, a clean board untouched, and the round budget respected.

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

---

## 11. A cost model that stops preferring vias to the other layer — DONE

**Was.** On 2L–4L boards the router applied a `1.28×` H/V direction penalty even on 2L boards with
no reference plane to protect, collapsed `via_cost` to `6.0` mid-run once any connection needed a
via, never compared a 0-via single-layer route against a mixed-layer route, left dead zero-filled
`congestion` arrays in the cost builder, and dropped multi-layer hops as stacked duplicate vias.
On `make_synthetic_multilayer_board(2)` (six nets, 0.25 mm grid, CPU backend), the run used 10 vias
(182.6 mm) even though 6/6 could finish with 0 vias; a 4L run used 9 vias.

**Now.** `ohmies/router.py` applies neutral `(1.0, 1.0)` direction penalties on 1L/2L (keeping the
`1.28×` H/V discipline only on 3L+ with reference planes), holds the configured `via_cost` steady
across primary passes (rescue uses `max(12.0, via_cost * 0.65)`), compares eligible 0-via
single-layer routes against mixed-layer routes (accepting single-layer when
`len <= mixed * 1.15 + 1.0 mm`, or `1.25 + 1.5 mm` for primary diff-pair legs), removes the dead
`congestion` zero arrays and computes cost fields directly in NumPy, honors
`NetRule.preferred_layers` (soft `+2.0` penalty) and `NetRule.max_vias == 0` (no vias on primary
passes), uses unit-consistent `cost_grid` edge costs and full-span keepout checks in `_backtrack`,
collapses consecutive multi-layer hops at the same `(x, y)` into one through-hole via in
`_cells_to_geometry`, uses `scipy.ndimage.label` to exclude the target pad's entire connected copper
island during rescue `connect_existing_net`, protects coupled diff pairs in both polish (cap raised
18 → 40) and rescue while checking exact segment-segment clearance (`_seg_seg_distance_mm`) and
self-intersection, commits winning-pass diff-pair counters, and uses chamfer-compensated height
bisection (`≤ 0.03 mm` error target) in `_try_add_length_meander`.

**Evidence.** Measured on CPU backend (`grid_step_mm=0.25`, `max_ripup_iterations=8`):
* `2L` synthetic board: `6/6` routed, **`10 → 4` vias**, `201.5 mm`.
* `3L` synthetic board: `6/6` routed, **`2` vias**, `197.3 mm`.
* `4L` synthetic board: `6/6` routed, **`9 → 2` vias**, `197.3 mm`.
* Diff-pair detour (`test_diff_pair_coupling.py`): coupled `skew: 0.0 mm, meanders: 0, gap: 0.2 mm`
  (was `0.225 mm` skew, `0.50 mm` gap) vs independent `skew: 0.000163 mm, meanders: 1` (was `0.413 mm`).

**Tests.** `tests/test_router_cost_model.py` (9 tests) and `tests/test_diff_pair_coupling.py` (6 tests).

**Branch.** The commit-time comparison held on `layer-choice-candidates` (61554d2, de80ab5) is
superseded by `_choose_best_route` here: main has no `_choose_commit_candidate` and no `layer_only`
argument, and a trial merge conflicts in `ohmies/router.py`. The branch is still unmerged and
untouched, and its test imports a `DesignRules.commit_layer_choice` field that main does not have.
