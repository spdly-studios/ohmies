# SPDX-FileCopyrightText: 2026 Shivaprasad V
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Core data models for Ohmies — decoupled from both pcbnew and kipy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class NetRole(str, Enum):
    SIGNAL = "signal"
    POWER = "power"
    GROUND = "ground"
    IMPEDANCE = "impedance"
    DIFF_PAIR = "diff_pair"
    CLOCK = "clock"


class TraceTopology(str, Enum):
    MICROSTRIP = "microstrip"
    STRIPLINE = "stripline"
    CPWG = "cpwg"
    DIFF_MICROSTRIP = "diff_microstrip"
    DIFF_STRIPLINE = "diff_stripline"
    DIFF_CPWG = "diff_cpwg"


@dataclass
class StackupLayer:
    """Single copper layer in a 1-4 layer stackup."""
    name: str  # e.g. "F.Cu", "In1.Cu", "In2.Cu", "B.Cu"
    index: int  # 0 .. num_layers - 1
    role: str = "signal"  # "signal", "ground", "power", "mixed"
    thickness_mm: float = 0.035  # 1 oz ≈ 0.035 mm
    is_outer: bool = True
    dielectric_to_next_mm: float = 1.5  # core/prepreg thickness below this layer
    er_next: float = 4.4
    preferred_dir: str = "any"  # "any", "horizontal", "vertical"


@dataclass
class Stackup:
    """1-4 layer PCB stackup definition."""
    name: str
    layers: List[StackupLayer]
    board_thickness_mm: float = 1.6
    er: float = 4.4
    loss_tangent: float = 0.02
    solder_mask_er: float = 3.8
    solder_mask_thickness_mm: float = 0.02

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def copper_layer_names(self) -> List[str]:
        return [l.name for l in self.layers]

    def layer_by_name(self, name: str) -> Optional[StackupLayer]:
        for layer in self.layers:
            if layer.name == name:
                return layer
        return None

    def layer_index(self, name: str) -> int:
        for i, layer in enumerate(self.layers):
            if layer.name == name:
                return i
        return -1

    def reference_height_for_layer(self, layer_idx: int) -> Tuple[float, str, float]:
        """Return (dielectric_height_mm, topology_hint, er) to nearest reference plane."""
        n = len(self.layers)
        if n == 1:
            # No internal plane: assume coplanar waveguide / board thickness ref
            return (self.board_thickness_mm, TraceTopology.CPWG.value, self.er)
        if n == 2:
            h = self.layers[0].dielectric_to_next_mm or self.board_thickness_mm
            return (h, TraceTopology.MICROSTRIP.value, self.layers[0].er_next or self.er)
        if n == 3:
            if layer_idx == 0:
                return (self.layers[0].dielectric_to_next_mm, TraceTopology.MICROSTRIP.value, self.layers[0].er_next)
            if layer_idx == 2:
                return (self.layers[1].dielectric_to_next_mm, TraceTopology.MICROSTRIP.value, self.layers[1].er_next)
            return (
                min(self.layers[0].dielectric_to_next_mm, self.layers[1].dielectric_to_next_mm),
                TraceTopology.STRIPLINE.value,
                self.er,
            )
        # 4 layers: F.Cu (0), In1.Cu (1), In2.Cu (2), B.Cu (3)
        if layer_idx == 0:
            return (self.layers[0].dielectric_to_next_mm, TraceTopology.MICROSTRIP.value, self.layers[0].er_next)
        if layer_idx == 3:
            return (self.layers[2].dielectric_to_next_mm, TraceTopology.MICROSTRIP.value, self.layers[2].er_next)
        # Inner layers referenced between nearest planes
        h_above = self.layers[max(0, layer_idx - 1)].dielectric_to_next_mm
        h_below = self.layers[layer_idx].dielectric_to_next_mm
        return (min(h_above, h_below), TraceTopology.STRIPLINE.value, self.er)


@dataclass
class DesignRules:
    """Global manufacturing and routing rules."""
    min_trace_width_mm: float = 0.15
    default_signal_width_mm: float = 0.30
    default_power_width_mm: float = 0.50
    default_clearance_mm: float = 0.20
    via_diameter_mm: float = 0.60
    via_drill_mm: float = 0.30
    edge_clearance_mm: float = 2.00
    grid_step_mm: float = 0.125
    temp_rise_c: float = 10.0
    max_ripup_iterations: int = 12
    via_cost: float = 26.0
    bend_cost: float = 0.6
    crosstalk_spacing_multiplier: float = 3.0  # 3W rule
    length_match_tolerance_mm: float = 0.5
    diff_skew_tolerance_mm: float = 0.15
    cpwg_gap_mm: float = 0.20
    diff_gap_mm: float = 0.20
    allow_vias: bool = True
    prefer_gpu: bool = True
    enable_length_matching: bool = True
    enable_smoothing: bool = True
    enable_chamfering: bool = True
    # Route the second side of a differential pair beside the first at the gap the
    # impedance solver chose, instead of routing it independently and adding meanders.
    enable_diff_pair_coupling: bool = True


@dataclass
class NetRule:
    """Per-net electrical, width, clearance, and impedance specification."""
    net_name: str
    role: NetRole = NetRole.SIGNAL
    trace_width_mm: float = 0.25
    clearance_mm: float = 0.20
    current_a: float = 0.1
    voltage_v: float = 3.3
    target_z0_ohm: Optional[float] = None
    target_zdiff_ohm: Optional[float] = None
    achieved_z0_ohm: Optional[float] = None
    diff_partner: Optional[str] = None
    diff_gap_mm: float = 0.20
    match_group: Optional[str] = None
    topology: TraceTopology = TraceTopology.MICROSTRIP
    preferred_layers: List[str] = field(default_factory=list)
    priority: int = 50  # Lower routes first
    max_length_mm: Optional[float] = None
    max_vias: Optional[int] = None
    # Design-rules knowledge-base metadata (populated automatically)
    wire_profile: str = "UART_IO"
    wire_label: str = "Signal / IO"
    isolation_mult_w: float = 2.5
    via_penalty_mult: float = 1.0
    prefer_single_layer: bool = False
    guideline_ref: str = "IPC-2221"
    decision_rationale: str = ""


@dataclass
class Pad:
    """Component pad on the board."""
    ref: str
    pad_number: str
    net_name: str
    x_mm: float
    y_mm: float
    size_x_mm: float
    size_y_mm: float
    shape: str = "rect"  # "rect", "roundrect", "circle", "oval"
    pad_type: str = "smd"  # "smd", "thru_hole", "np_thru_hole"
    drill_mm: float = 0.0
    layers: List[str] = field(default_factory=lambda: ["F.Cu"])
    angle_deg: float = 0.0
    uuid: str = ""

    @property
    def is_through_hole(self) -> bool:
        return self.pad_type == "thru_hole" or "*.Cu" in self.layers or self.drill_mm > 0.0

    def on_layer(self, layer_name: str) -> bool:
        if self.is_through_hole and self.pad_type != "np_thru_hole":
            return True
        return layer_name in self.layers or "*.Cu" in self.layers


@dataclass
class Track:
    """Copper trace segment."""
    net_name: str
    layer: str
    x1_mm: float
    y1_mm: float
    x2_mm: float
    y2_mm: float
    width_mm: float
    uuid: str = ""
    locked: bool = False

    @property
    def length_mm(self) -> float:
        import math
        return math.hypot(self.x2_mm - self.x1_mm, self.y2_mm - self.y1_mm)


@dataclass
class Via:
    """Through-hole via."""
    net_name: str
    x_mm: float
    y_mm: float
    diameter_mm: float = 0.60
    drill_mm: float = 0.30
    start_layer: str = "F.Cu"
    end_layer: str = "B.Cu"
    uuid: str = ""
    locked: bool = False


@dataclass
class Zone:
    """Existing copper zone (used as obstacle or reference plane hint)."""
    net_name: str
    layer: str
    points_mm: List[Tuple[float, float]]
    filled_polys_mm: List[List[Tuple[float, float]]] = field(default_factory=list)


@dataclass
class KeepoutZone:
    """KiCad rule-area / keepout zone restricting tracks, vias, pads, footprints, or pours."""
    name: str = ""
    layers: List[str] = field(default_factory=lambda: ["*.Cu"])
    points_mm: List[Tuple[float, float]] = field(default_factory=list)
    no_tracks: bool = True
    no_vias: bool = True
    no_pads: bool = True
    no_copper_pour: bool = True
    no_footprints: bool = True
    owner_ref: str = ""  # Non-empty for footprint-embedded keepouts (e.g. ESP32 antenna)

    def applies_to_layer(self, layer_name: str) -> bool:
        return "*.Cu" in self.layers or layer_name in self.layers or not self.layers

    def bbox(self) -> Tuple[float, float, float, float]:
        if not self.points_mm:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [p[0] for p in self.points_mm]
        ys = [p[1] for p in self.points_mm]
        return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class CopperPourZone:
    """Generated GND/Power copper pour zone to commit and fill in KiCad."""
    net_name: str
    layer: str
    points_mm: List[Tuple[float, float]]
    clearance_mm: float = 0.30
    min_thickness_mm: float = 0.25
    thermal_gap_mm: float = 0.40
    thermal_bridge_mm: float = 0.40
    priority: int = 0
    name: str = ""


@dataclass
class Footprint:
    """Component footprint position, rotation, exact courtyard bbox, and semantic role."""
    ref: str
    value: str = ""
    x_mm: float = 0.0
    y_mm: float = 0.0
    angle_deg: float = 0.0
    layer: str = "F.Cu"
    width_mm: float = 4.0
    height_mm: float = 4.0
    # Asymmetric courtyard bounds relative to footprint origin (x_mm, y_mm) in world orientation.
    # None means "derive from pad bounds + courtyard margin".
    crtyd_min_x_mm: Optional[float] = None
    crtyd_min_y_mm: Optional[float] = None
    crtyd_max_x_mm: Optional[float] = None
    crtyd_max_y_mm: Optional[float] = None
    has_real_courtyard: bool = False
    pad_indices: List[int] = field(default_factory=list)
    role: str = "component"
    locked: bool = False
    placement_reason: str = ""
    # KiCad footprint metadata for circuit-role & mechanical classification
    lib_id: str = ""
    descr: str = ""
    tags: str = ""
    # Mechanical connector semantics: "", "edge_horizontal", "vertical_header", "internal_header"
    connector_kind: str = ""
    # Current world-oriented unit vector pointing from pins/rear toward plug opening
    mating_dx: Optional[float] = None
    mating_dy: Optional[float] = None
    edge_side: str = ""
    edge_pinned: bool = False

    def world_bbox(self, pad_margin_mm: float = 0.0) -> Tuple[float, float, float, float]:
        """Return exact (x0, y0, x1, y1) world courtyard bounding box."""
        if (
            self.crtyd_min_x_mm is not None
            and self.crtyd_min_y_mm is not None
            and self.crtyd_max_x_mm is not None
            and self.crtyd_max_y_mm is not None
        ):
            return (
                self.x_mm + self.crtyd_min_x_mm - pad_margin_mm,
                self.y_mm + self.crtyd_min_y_mm - pad_margin_mm,
                self.x_mm + self.crtyd_max_x_mm + pad_margin_mm,
                self.y_mm + self.crtyd_max_y_mm + pad_margin_mm,
            )
        hx = self.width_mm * 0.5 + pad_margin_mm
        hy = self.height_mm * 0.5 + pad_margin_mm
        return (self.x_mm - hx, self.y_mm - hy, self.x_mm + hx, self.y_mm + hy)

    def bbox_center(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.world_bbox()
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


@dataclass
class PlacementStats:
    """Summary metrics from an intelligent auto-placement run."""
    components_placed: int = 0
    decoupling_caps_paired: int = 0
    crystals_anchored: int = 0
    connectors_edged: int = 0
    hpwl_before_mm: float = 0.0
    hpwl_after_mm: float = 0.0
    overlaps_resolved: int = 0
    overlaps_remaining: int = 0
    drill_conflicts_remaining: int = 0
    outside_edge_remaining: int = 0
    blocked_connectors: int = 0
    runtime_ms: float = 0.0
    reasons: Dict[str, str] = field(default_factory=dict)
    outside_refs: List[str] = field(default_factory=list)
    blocked_connector_refs: List[str] = field(default_factory=list)

    @property
    def improvement_pct(self) -> float:
        if self.hpwl_before_mm <= 1e-6:
            return 0.0
        return 100.0 * (self.hpwl_before_mm - self.hpwl_after_mm) / self.hpwl_before_mm


@dataclass
class BoardModel:
    """Complete board representation decoupled from KiCad bindings."""
    name: str
    width_mm: float
    height_mm: float
    origin_x_mm: float = 0.0
    origin_y_mm: float = 0.0
    outline_mm: List[Tuple[float, float]] = field(default_factory=list)
    copper_layers: List[str] = field(default_factory=lambda: ["F.Cu", "B.Cu"])
    nets: Dict[str, int] = field(default_factory=dict)  # net_name -> net_code
    pads: List[Pad] = field(default_factory=list)
    footprints: List[Footprint] = field(default_factory=list)
    tracks: List[Track] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    zones: List[Zone] = field(default_factory=list)
    keepouts: List[KeepoutZone] = field(default_factory=list)
    copper_pours: List[CopperPourZone] = field(default_factory=list)
    net_rules: Dict[str, NetRule] = field(default_factory=dict)
    source_path: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    # Real Edge.Cuts polygon (True when parsed from non-trivial outline or rect)
    has_real_outline: bool = False
    placement_stats: Optional[PlacementStats] = None

    def pads_for_net(self, net_name: str) -> List[Pad]:
        return [p for p in self.pads if p.net_name == net_name]

    def routable_nets(self) -> List[str]:
        counts: Dict[str, int] = {}
        for p in self.pads:
            if p.net_name:
                counts[p.net_name] = counts.get(p.net_name, 0) + 1
        return [name for name, c in counts.items() if c >= 2]

    def _rect_bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """Return (x0, y0, x1, y1) when outline_mm is a 4-vertex axis-aligned rectangle, else None."""
        poly = self.outline_mm
        if not poly:
            return (
                self.origin_x_mm,
                self.origin_y_mm,
                self.origin_x_mm + self.width_mm,
                self.origin_y_mm + self.height_mm,
            )
        if len(poly) != 4:
            return None
        p0x, p0y = poly[0]
        p1x, p1y = poly[1]
        p2x, p2y = poly[2]
        p3x, p3y = poly[3]
        x0 = min(p0x, p1x, p2x, p3x)
        x1 = max(p0x, p1x, p2x, p3x)
        y0 = min(p0y, p1y, p2y, p3y)
        y1 = max(p0y, p1y, p2y, p3y)
        if x1 - x0 <= 1e-5 or y1 - y0 <= 1e-5:
            return None
        mask = 0
        for px, py in poly:
            if abs(px - x0) <= 1e-5:
                bx = 0
            elif abs(px - x1) <= 1e-5:
                bx = 1
            else:
                return None
            if abs(py - y0) <= 1e-5:
                by = 0
            elif abs(py - y1) <= 1e-5:
                by = 2
            else:
                return None
            mask |= 1 << (bx | by)
        return (x0, y0, x1, y1) if mask == 15 else None

    def bounds(self) -> Tuple[float, float, float, float]:
        rb = self._rect_bounds()
        if rb is not None:
            return rb
        if self.outline_mm:
            xs = [pt[0] for pt in self.outline_mm]
            ys = [pt[1] for pt in self.outline_mm]
            return min(xs), min(ys), max(xs), max(ys)
        return (
            self.origin_x_mm,
            self.origin_y_mm,
            self.origin_x_mm + self.width_mm,
            self.origin_y_mm + self.height_mm,
        )

    def outline_polygon(self) -> List[Tuple[float, float]]:
        """Return closed polygon vertices (unclosed list of (x, y) pairs)."""
        if len(self.outline_mm) >= 3:
            return self.outline_mm
        x0, y0, x1, y1 = self.bounds()
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def distance_to_outline_mm(self, x: float, y: float) -> float:
        """Unsigned Euclidean distance from point (x, y) to nearest Edge.Cuts segment."""
        import math
        rb = self._rect_bounds()
        if rb is not None:
            rx0, ry0, rx1, ry1 = rb
            if rx0 <= x <= rx1 and ry0 <= y <= ry1:
                return min(x - rx0, rx1 - x, y - ry0, ry1 - y)
            dx = (rx0 - x) if x < rx0 else ((x - rx1) if x > rx1 else 0.0)
            dy = (ry0 - y) if y < ry0 else ((y - ry1) if y > ry1 else 0.0)
            return math.hypot(dx, dy)
        poly = self.outline_polygon()
        n = len(poly)
        best = 1e18
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                d = math.hypot(x - ax, y - ay)
            else:
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
                d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
            if d < best:
                best = d
        return best

    def is_point_inside_outline(self, x: float, y: float, margin_mm: float = 0.0) -> bool:
        """True if (x, y) lies inside Edge.Cuts polygon (and at least margin_mm from border)."""
        rb = self._rect_bounds()
        if rb is not None:
            rx0, ry0, rx1, ry1 = rb
            if not (rx0 <= x <= rx1 and ry0 <= y <= ry1):
                return False
            if margin_mm > 0.0:
                return min(x - rx0, rx1 - x, y - ry0, ry1 - y) >= margin_mm - 1e-5
            return True
        poly = self.outline_polygon()
        n = len(poly)
        if n < 3:
            x0, y0, x1, y1 = self.bounds()
            return (x0 + margin_mm) <= x <= (x1 - margin_mm) and (y0 + margin_mm) <= y <= (y1 - margin_mm)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > y) != (yj > y)):
                dy = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
                if x < (xj - xi) * (y - yi) / dy + xi:
                    inside = not inside
            j = i
        if not inside:
            return False
        if margin_mm > 0.0:
            return self.distance_to_outline_mm(x, y) >= margin_mm - 1e-5
        return True

    def is_bbox_inside_outline(self, bx0: float, by0: float, bx1: float, by1: float, margin_mm: float = 0.0) -> bool:
        """True if all 4 corners and midpoints of an axis-aligned bbox sit safely inside Edge.Cuts."""
        rb = self._rect_bounds()
        if rb is not None:
            rx0, ry0, rx1, ry1 = rb
            if not (rx0 <= bx0 and bx1 <= rx1 and ry0 <= by0 and by1 <= ry1):
                return False
            if margin_mm > 0.0:
                m = margin_mm - 1e-5
                return (bx0 - rx0 >= m) and (rx1 - bx1 >= m) and (by0 - ry0 >= m) and (ry1 - by1 >= m)
            return True
        pts = (
            (bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1),
            (0.5 * (bx0 + bx1), by0), (0.5 * (bx0 + bx1), by1),
            (bx0, 0.5 * (by0 + by1)), (bx1, 0.5 * (by0 + by1)),
        )
        return all(self.is_point_inside_outline(px, py, margin_mm=margin_mm) for px, py in pts)


@dataclass
class RoutingStats:
    """Summary metrics from a routing run."""
    backend_name: str = "CPU (NumPy)"
    gpu_device: str = "None"
    total_nets: int = 0
    routed_nets: int = 0
    total_connections: int = 0
    routed_connections: int = 0
    failed_connections: List[Tuple[str, str, str]] = field(default_factory=list)
    total_length_mm: float = 0.0
    total_vias: int = 0
    iterations_used: int = 0
    runtime_ms: float = 0.0
    gpu_kernel_ms: float = 0.0
    meanders_added: int = 0
    segments_before_opt: int = 0
    segments_after_opt: int = 0
    length_before_opt_mm: float = 0.0
    length_after_opt_mm: float = 0.0
    net_lengths_mm: Dict[str, float] = field(default_factory=dict)
    net_vias: Dict[str, int] = field(default_factory=dict)
    # Differential pairs routed side by side at a held gap, and pairs that fell back to
    # independent routing because the coupled path was blocked
    diff_pairs_coupled: int = 0
    diff_pairs_fallback: int = 0
    achieved_diff_gaps_mm: Dict[str, float] = field(default_factory=dict)
    # Copper that was already on the board before this run and was kept
    existing_tracks_kept: int = 0
    existing_vias_kept: int = 0
    existing_length_mm: float = 0.0
    preserved_nets: List[str] = field(default_factory=list)
    rerouted_nets: List[str] = field(default_factory=list)

    @property
    def completion_pct(self) -> float:
        if self.total_connections == 0:
            return 100.0
        return 100.0 * self.routed_connections / self.total_connections


@dataclass
class SIIssue:
    severity: str  # "info", "warning", "error"
    category: str  # "impedance", "skew", "crosstalk", "return_path", "via", "power_ir", "drc"
    net_name: str
    message: str
    value: Optional[float] = None
    limit: Optional[float] = None


@dataclass
class NetSIMetrics:
    net_name: str
    role: str
    length_mm: float
    width_mm: float
    via_count: int
    layer_list: List[str]
    target_z0_ohm: Optional[float] = None
    achieved_z0_ohm: Optional[float] = None
    z0_error_pct: Optional[float] = None
    delay_ps: float = 0.0
    dc_resistance_ohm: float = 0.0
    ir_drop_mv: float = 0.0
    current_density_a_mm2: float = 0.0
    max_parallel_crosstalk_mm: float = 0.0
    min_neighbor_gap_mm: Optional[float] = None
    return_path_coverage_pct: float = 100.0


@dataclass
class SIReport:
    """Comprehensive Signal Integrity & Power Integrity report."""
    score: int  # 0..100
    board_name: str
    layer_count: int
    stackup_name: str
    net_metrics: Dict[str, NetSIMetrics] = field(default_factory=dict)
    pair_skews_mm: Dict[str, float] = field(default_factory=dict)
    pair_skews_ps: Dict[str, float] = field(default_factory=dict)
    group_skews_mm: Dict[str, float] = field(default_factory=dict)
    issues: List[SIIssue] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)
