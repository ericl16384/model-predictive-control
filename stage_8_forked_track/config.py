"""
Configuration parameters for Stage 8 Zero-Rebuild Algebraic B-Spline MPCC,
Strictly FREE-Only Convex Polygon SFCs, Embedded Contingency Braking Tail
with SFC-Native Reaction Coasting (`t_delay`), Active Blind-Corner Perception (`g_vis`),
Conservative LiDAR Wedge Rasterization, and Multi-Car Side-by-Side Benchmarking
(`WorldConfig` + `CarConfig` + `VisualConfig` + `SimConfig` facade).
"""

from dataclasses import asdict, dataclass, fields, replace
import numpy as np


DEFAULT_CAR_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#e67e22",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#17becf",
)

COMPARISON_PRESETS: tuple[str, ...] = (
    "sfc_poly",
    "sfc_algo",
    "smooth",
    "wall",
    "vis",
    "cubic_cushion",
)


@dataclass
class WorldConfig:
    """Shared environment, track geometry, simulation clock, and grid resolution parameters."""

    # Track selection: "wide_circuit", "forked_track", "simple_forked_track", "blind_loop", "dead_end", "rectangle", "figure8"
    track_type: str = "wide_circuit"
    add_obstacles: bool = True                 # Expose interior circular obstacles toggle

    # Simulation clock
    dt: float = 0.2                            # [s]
    sim_duration: float = 120.0                # [s]

    # Reference path & corridor parameters
    fig8_a: float = 12.0                       # [m]
    fig8_b: float = 6.0                        # [m]
    rect_a: float = 40.0                       # [m]
    rect_b: float = 10.0                       # [m]
    rect_corner_radius: float = 4.0            # [m] (>= R_min = L / tan(max_steer) ~ 3.57 m)
    corridor_half_width: float = 2.5           # [m] default scalar half-width for uniform tracks

    # Occupancy grid spatial parameters
    grid_res: float = 0.25                     # [m/cell]
    grid_pad: float = 4.0                      # [m] padding around track bounding box


@dataclass
class VisualConfig:
    """Consolidated visualization and telemetry dashboard configuration."""

    enable_tiled_view: bool = False            # Deprecated: separate-world tiled comparison view (disabled by default due to render lag)
    show_track_outline: bool = False           # Draw ground-truth track walls and obstacles on the map
    show_track_spline: bool = False            # Draw ground-truth track centerline spline on the map
    show_footprint_circles: bool = False       # Draw 3-circle collision footprint overlay on the map
    match_path_color_to_car: bool = False      # Match driven trail and MPC horizon hue to car color
    show_kamm_circle: bool = False             # Show Kamm's circle panel (single-car mode)
    graph_line_width: float = 1.5              # [pt] primary/focused telemetry graph line width; other graph lines scale proportionally


@dataclass
class CarConfig:
    """Per-car vehicle physics, sensor, perception, planner/SFC, MPCC, and logging parameters."""

    # Identity
    car_name: str = "Car 1"
    car_color: str = "#1f77b4"

    # Vehicle & physics parameters
    wheelbase: float = 2.5                     # [m]
    max_steer: float = np.deg2rad(35.0)        # [rad]
    max_steer_rate: float = np.deg2rad(50.0)   # [rad/s] realistic front-wheel steer rate (~1.4 s lock-to-lock, ~600 deg/s steering wheel on 12:1 rack)
    max_accel: float = 4.5                     # [m/s^2] low-speed torque limit
    max_brake: float = -6.0                    # [m/s^2]
    power_to_mass: float = 44.0                # [W/kg] = P_max / m (caps high-speed accel)
    mu: float = 0.80                           # [-] tire-road friction coefficient
    g: float = 9.81                            # [m/s^2]
    max_speed: float = 30.0                    # [m/s]
    min_speed: float = 0.0                     # [m/s]

    # MPC horizon
    horizon: int = 20                          # [steps]

    # 3-circle footprint enclosing 3.2 m x 1.6 m body (x in [-0.4, 2.8] from rear axle)
    circle_offsets: tuple[float, ...] = (0.1333, 1.2, 2.2667)  # [m] along chassis centerline
    circle_radius: float = 0.962               # [m] circumscribes each 1.067 m x 1.6 m third
    wall_hard_pad: float = 0.05                # [m] mandatory hard clearance beyond 3-circle footprint

    # Placeholders awaiting hardware/noise calibration once sensor noise & actuation latency are modeled
    wall_margin_base: float = 0.15             # [m] placeholder static localization noise (d_0)
    wall_margin_tau: float = 0.08              # [s] placeholder lateral reaction/slip time (tau_lat)
    wall_pin_turn_gain: float = 0.5            # [-] gain on R_min*(1-cos(alpha)) heading-aware wall cushion (0 disables)

    # Anti-ICS contingency braking tail & failsafe parameters
    max_failsafe_steps: int = 2                # [steps] N_failsafe -> coasting/reaction step t_delay = N_failsafe * dt
    a_brake_safe_ratio: float = 0.7            # [-] conservative braking fraction for Anti-ICS
    a_lat_safe_ratio: float = 0.7              # [-] conservative friction fraction for contingency braking tail
    use_contingency_tail: bool = True          # Embedded coarse contingency braking tail (Anti-ICS)
    contingency_knots: int = 10                # [-] N_b coarse braking knots following the coasting step
    contingency_dt: float = 0.6                # [s] coarse time step dt_b per contingency braking knot
    e_psi_term_max: float = np.deg2rad(25.0)   # [rad] tightened terminal heading alignment bound
    force_fail_steps: tuple[int, ...] = ()     # optional tick indices to inject forced solver failures

    # Zero-Rebuild Local Uniform Cubic B-Spline & Min-Curvature Pass
    bspline_n_ctrl: int = 75                   # [-] M control points in local NLP spline window (covers horizon + tail)
    bspline_ctrl_ds: float = 3.0               # [m] nominal arc-length spacing per control point
    bspline_n_back: int = 3                    # [-] control points anchored behind vehicle
    bspline_smooth_iters: int = 0              # [-] temporarily disabled (0) to isolate SFC/control behavior
    bspline_smooth_omega: float = 0.45         # [-] under-relaxation factor for biharmonic update

    # Strictly FREE-Only Per-Knot Safe Flight Corridors (Polygon Decomp or Oriented Rectangles)
    sfc_expansion_mode: str = "polygon_decomp" # "polygon_decomp" (spline-indexed tangent clipping), "three_phase", or "alternating"
    sfc_station_ds: float = 5.0                # [m] arc-length spacing between spline-indexed SFC station segments
    sfc_poly_long_pad: float = 8.0             # [m] longitudinal bbox pad ahead/behind each station segment before clipping
    sfc_core_fwd_pad: float = 1.0              # [m] extra forward buffer beyond front_reach + 0.5*res in Phase 1
    sfc_core_back_pad: float = 0.5             # [m] extra backward buffer beyond back_reach + 0.5*res in Phase 1
    sfc_k_max: int = 8                         # [-] fixed half-space count per knot (padded)
    sfc_max_lat: float = 12.0                  # [m] max lateral expansion per side from seed
    sfc_long_fwd_margin: float = 20.0          # [m] extra buffer beyond footprint + cushion + 1-tick travel
    sfc_max_long_back: float = 5.0             # [m] max backward expansion from seed

    # Active Blind-Corner Perception (Virtual LOS Probe + Programmatic Objective Reward)
    vis_probe_offset: float = 1.5              # [m] lateral offset for virtual LOS probes
    vis_probe_max_ahead: float = 35.0          # [m] max spline lookahead beyond frontier for LOS probe
    vis_probe_lookahead_knot: int = 6          # [-] future horizon knot used as virtual LiDAR origin for peeking
    vis_shift_gamma: float = 0.5               # [-] conservatism scaling on linearized frontier gain
    vis_shift_k_safe: int = 2                  # [-] skip active-perception reward on immediate knots k = 1..k_safe
    vis_shift_max: float = 15.0                # [m] smooth saturation cap on visibility shift
    vis_progress_ratio: float = 0.20           # [-] value of revealing 1 m of unseen road vs. driving 1 m forward

    # 2D LiDAR sensor parameters (270 rays over 270 deg with per-ray phase jitter)
    lidar_n_rays: int = 270                    # [-] number of LiDAR rays per scan
    lidar_fov_deg: float = 270.0               # [deg] forward-centered field of view
    lidar_range: float = 50.0                  # [m] max LiDAR range
    lidar_mount_offset: float = 1.2            # [m] forward offset from rear axle along chassis
    lidar_ray_jitter: bool = True              # per-ray uniform phase offset in [-0.5*dtheta, +0.5*dtheta]
    lidar_seed: int | None = 42                # RNG seed (None for non-deterministic jitter)
    lidar_wedge_d_min: float = 0.75            # [m] min detectable obstacle width for wedge radius cap
    lidar_wedge_pad_cells: float = 1.0         # [cells] radial pad subtracted from wedge endpoints

    # Raw (uninflated) log-odds occupancy grid parameters (static world, clamped)
    log_odds_occ: float = 0.85                 # [log-odds] hit update (p ~ 0.70)
    log_odds_free: float = -0.40               # [log-odds] free-traversal update (p ~ 0.40)
    log_odds_min: float = -5.0                 # [log-odds] lower clamp (prevents overflow)
    log_odds_max: float = 5.0                  # [log-odds] upper clamp (prevents overflow)
    log_odds_free_thresh: float = -0.35        # [log-odds] confirmed FREE if l <= thresh
    log_odds_occ_thresh: float = 0.40          # [log-odds] confirmed OCCUPIED if l >= thresh

    # MPCC cost weights
    w_c: float = 0.01                          # contouring error weight; tiny tie-breaker (corridor-driven)
    w_l: float = 50.0                          # lag error weight (keep >> w_c to lock theta)
    w_prog: float = 10.0                       # progress reward weight (-w_prog * v_theta)
    w_wall: float = 40.0                       # normalized speed-dependent cubic SFC cushion weight (0 disables; keep d_0/tau_lat > 0 to avoid /0)
    w_psi: float = 0.0                         # small heading alignment weight
    w_a: float = 0.05                          # longitudinal acceleration weight
    w_delta_dot: float = 2.0                   # steering rate weight
    w_da: float = 0.3                          # longitudinal accel smoothness
    w_dv_theta: float = 0.01                   # virtual progress speed smoothness
    w_slack_lin: float = 500.0                 # heavy penalty on friction-circle violation
    w_slack_quad: float = 2000.0

    # Exact-penalty safety slack multipliers (never hardcode linear slack weights)
    wall_slack_margin: float = 5.0             # [-] multiplier over max cumulative progress reward
    ics_slack_margin: float = 5.0              # [-] multiplier over max cumulative progress reward
    term_align_slack_margin: float = 5.0       # [-] multiplier for softened terminal alignment bounds
    w_imp: float = 50.0                        # impact kinetic energy penalty (s_wall * v^2)

    # Simulation Event Text Log
    enable_event_log: bool = True              # write notable simulation events to a text log file
    event_log_slow_tick_ms: float = 1500.0     # [ms] threshold for logging SLOW_TICK events
    event_log_slack_thresh: float = 1e-3       # threshold for logging EMERGENCY_BRAKE_ICS slack activations


@dataclass
class SimConfig(CarConfig, WorldConfig, VisualConfig):
    """Unified compatibility facade combining `WorldConfig`, `CarConfig`, and `VisualConfig`."""

    @classmethod
    def from_parts(
        cls,
        world: WorldConfig,
        car: CarConfig,
        visual: VisualConfig | None = None,
    ) -> "SimConfig":
        merged = {}
        merged.update(asdict(world))
        merged.update(asdict(car))
        merged.update(asdict(visual if visual is not None else VisualConfig()))
        return cls(**merged)

    def world_config(self) -> WorldConfig:
        return WorldConfig(**{f.name: getattr(self, f.name) for f in fields(WorldConfig)})

    def car_config(self) -> CarConfig:
        return CarConfig(**{f.name: getattr(self, f.name) for f in fields(CarConfig)})

    def visual_config(self) -> VisualConfig:
        return VisualConfig(**{f.name: getattr(self, f.name) for f in fields(VisualConfig)})

    @property
    def front_reach(self) -> float:
        """Distance from rear axle to the frontmost padded 3-circle boundary."""
        return max(self.circle_offsets) + self.circle_radius + self.wall_hard_pad

    @property
    def back_reach(self) -> float:
        """Distance from rear axle to the rearmost padded 3-circle boundary."""
        return max(0.0, self.circle_radius + self.wall_hard_pad - min(self.circle_offsets))

    @property
    def t_delay(self) -> float:
        return self.max_failsafe_steps * self.dt

    @property
    def a_brake_safe(self) -> float:
        return self.a_brake_safe_ratio * abs(self.max_brake)

    @property
    def a_fric_safe(self) -> float:
        return self.a_lat_safe_ratio * self.mu * self.g

    @property
    def bspline_active_length(self) -> float:
        """Active arc-length span [m] of the local uniform cubic B-spline."""
        return (self.bspline_n_ctrl - 3) * self.bspline_ctrl_ds

    @property
    def frontier_scan_max(self) -> float:
        """Max arc-length to scan along the spline (beyond which Anti-ICS is non-binding at v_max)."""
        horizon_reach = self.horizon * self.dt * self.max_speed + self.front_reach
        stop_dist = self.max_speed * self.t_delay + (self.max_speed ** 2) / (2.0 * self.a_brake_safe)
        return horizon_reach + stop_dist + 5.0

    @property
    def spline_pad_fwd(self) -> float:
        """Programmatic forward spline extension covering horizon, contingency tail, local B-spline, and footprint."""
        tail_reach = (
            (self.t_delay + self.contingency_knots * self.contingency_dt) * self.max_speed
            if self.use_contingency_tail
            else 0.0
        )
        horizon_reach = self.horizon * self.dt * self.max_speed
        return max(self.frontier_scan_max, horizon_reach + tail_reach, self.bspline_active_length) + self.front_reach

    @property
    def sfc_max_long_fwd(self) -> float:
        """Programmatic forward SFC reach: front footprint + half-cell + max cushion + 1-tick travel + margin."""
        max_cushion = self.wall_margin_base + self.wall_margin_tau * self.max_speed if self.w_wall > 0.0 else 0.0
        return (
            self.front_reach
            + 0.5 * self.grid_res
            + max_cushion
            + self.max_speed * self.dt
            + self.sfc_long_fwd_margin
        )

    @property
    def total_horizon_knots(self) -> int:
        """Total NLP knots across the racing horizon and active contingency braking tail (including coast step)."""
        return self.horizon + (self.contingency_knots + 1 if self.use_contingency_tail else 0)

    @property
    def w_wall_lin(self) -> float:
        return self.wall_slack_margin * self.total_horizon_knots * self.w_prog * self.max_speed

    @property
    def w_ics_lin(self) -> float:
        return self.ics_slack_margin * self.total_horizon_knots * self.w_prog * self.max_speed

    @property
    def w_term_align_lin(self) -> float:
        return self.term_align_slack_margin * self.total_horizon_knots * self.w_prog * self.max_speed

    @property
    def min_turn_radius(self) -> float:
        """Minimum kinematic bicycle turning radius R_min = L / tan(delta_max)."""
        return self.wheelbase / float(np.tan(self.max_steer))

    @property
    def w_vis(self) -> float:
        """Programmatic visibility-gain weight scaled to horizon progress reward w_prog / (dt * N_vis)."""
        n_vis = max(1, self.horizon - self.vis_shift_k_safe)
        return self.vis_progress_ratio * self.w_prog / (self.dt * n_vis)

    @property
    def v_seed_min(self) -> float:
        """Minimum SFC seed march speed ensuring horizon SFCs span max(2*station_ds, R_min)."""
        return max(2.0 * self.sfc_station_ds, self.min_turn_radius) / (self.horizon * self.dt)

    @property
    def v_stall_thresh(self) -> float:
        """Kinematic near-stop speed threshold (within 1 tick of a dead stop under safe braking)."""
        return self.a_brake_safe * self.dt


def make_comparison_cars(preset: str, base_car: CarConfig | None = None) -> list[CarConfig]:
    """Builds a list of `CarConfig` instances for common A/B comparison presets."""
    base = CarConfig() if base_car is None else base_car
    presets: dict[str, list[tuple[str, dict]]] = {
        "sfc_poly": [
            ("Polygon SFC", {"sfc_expansion_mode": "polygon_decomp"}),
            ("Rect SFC (3-phase)", {"sfc_expansion_mode": "three_phase"}),
        ],
        "sfc_algo": [
            ("Old SFC", {"sfc_expansion_mode": "alternating"}),
            ("New SFC (3-phase)", {"sfc_expansion_mode": "three_phase"}),
        ],
        "smooth": [
            ("Smooth=0", {"bspline_smooth_iters": 0}),
            ("Smooth=8", {"bspline_smooth_iters": 8}),
        ],
        "wall": [
            ("w_wall=0", {"w_wall": 0.0}),
            ("w_wall=5", {"w_wall": 5.0}),
        ],
        "vis": [
            ("Vis Off", {"vis_shift_gamma": 0.0, "vis_progress_ratio": 0.0}),
            ("Vis On", {"vis_shift_gamma": 0.5, "vis_progress_ratio": base.vis_progress_ratio}),
        ],
        "cubic_cushion": [
            ("Enabled Cubic Cushion", {"w_wall": 40.0}),
            ("Disabled Cubic Cushion", {"w_wall": 0.0}),
        ],
    }
    if preset not in presets:
        valid = ", ".join(sorted(presets))
        raise ValueError(f"Unknown comparison preset '{preset}'. Choose from: {valid}")
    out = []
    for idx, (label, overrides) in enumerate(presets[preset]):
        color = DEFAULT_CAR_COLORS[idx % len(DEFAULT_CAR_COLORS)]
        out.append(replace(base, car_name=label, car_color=color, **overrides))
    return out


def _coerce_field_value(raw: str, default_val):
    if isinstance(default_val, bool):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Expected boolean value, got '{raw}'")
    if isinstance(default_val, int):
        return int(raw)
    if isinstance(default_val, float):
        return float(raw)
    if isinstance(default_val, str) or default_val is None:
        return None if raw.strip().lower() == "none" else raw
    return raw


def parse_car_spec(spec: str, index: int, base_car: CarConfig | None = None) -> CarConfig:
    """Parses comma-separated `key=value` overrides into a `CarConfig`."""
    base = CarConfig() if base_car is None else base_car
    valid_fields = {f.name for f in fields(CarConfig)}
    aliases = {"name": "car_name", "color": "car_color"}
    overrides: dict = {
        "car_name": f"Car {index + 1}",
        "car_color": DEFAULT_CAR_COLORS[index % len(DEFAULT_CAR_COLORS)],
    }
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid car spec token '{item}' (expected key=value)")
        raw_key, raw_val = item.split("=", 1)
        key = aliases.get(raw_key.strip(), raw_key.strip())
        if key not in valid_fields:
            raise ValueError(f"Unknown CarConfig field '{key}' in spec '{spec}'")
        default_val = getattr(base, key)
        overrides[key] = _coerce_field_value(raw_val.strip(), default_val)
    return replace(base, **overrides)
