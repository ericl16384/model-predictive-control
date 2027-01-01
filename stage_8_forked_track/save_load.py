"""
Stage 8 Incremental atomic checkpointing, loading, and thread-safe live simulation buffer.
Includes telemetry for planner/SFC compute timings, active perception visibility gradient g_vis,
local B-spline control points, per-knot SFC polygon corners, and contingency braking tail.
Depends only on `config.py`.
"""

from dataclasses import asdict, fields
from datetime import datetime
import json
import os
from pathlib import Path
import threading
import numpy as np

from config import SimConfig


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def config_to_json(cfg: SimConfig) -> str:
    return json.dumps(asdict(cfg), default=_json_default)


def config_from_json(cfg_json: str) -> SimConfig:
    raw = json.loads(cfg_json)
    defaults = SimConfig()
    kwargs = {}
    for f in fields(SimConfig):
        if f.name in raw:
            val = raw[f.name]
            if isinstance(getattr(defaults, f.name), tuple) and isinstance(val, list):
                val = tuple(val)
            kwargs[f.name] = val
    return SimConfig(**kwargs)


def _encode_opt(arr: np.ndarray | None) -> np.ndarray:
    return np.array([], dtype=float) if arr is None else np.asarray(arr)


def _decode_opt(arr: np.ndarray) -> np.ndarray | None:
    return None if arr.size == 0 else np.array(arr)


def _pack_polylines(polys: list[np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Packs a list of (K_i, 2) polylines into flat (pts, lens) arrays safe for allow_pickle=False."""
    if not polys:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64)
    arrs = [np.asarray(p, dtype=np.float64) for p in polys if len(p) > 0]
    if not arrs:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64)
    lens = np.array([len(a) for a in arrs], dtype=np.int64)
    return np.vstack(arrs), lens


def _unpack_polylines(pts: np.ndarray, lens: np.ndarray) -> list[np.ndarray]:
    """Unpacks flat (pts, lens) arrays back into a list of (K_i, 2) polylines."""
    if lens.size == 0 or pts.size == 0:
        return []
    out: list[np.ndarray] = []
    offset = 0
    for n in lens:
        k = int(n)
        out.append(np.array(pts[offset : offset + k], dtype=np.float64))
        offset += k
    return out


def save_checkpoint(
    filepath: str | Path,
    cfg: SimConfig,
    track: dict,
    track_length: float,
    periodic: bool,
    logs: dict[str, np.ndarray],
    n_completed: int,
    resume_state: dict,
) -> None:
    """Atomically saves simulation logs (including Stage 8 SFCs, contingency tail, g_vis & timings) to `.npz`."""
    path = Path(filepath)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")

    wp_pts, wp_lens = _pack_polylines(track.get("wall_polylines"))
    bc_pts, bc_lens = _pack_polylines(track.get("branch_centers"))

    ws = resume_state.get("mpc_warm_start") or {}
    payload = {
        "cfg_json": np.array(config_to_json(cfg)),
        "n_completed": np.array(n_completed, dtype=np.int64),
        "track_length": np.array(track_length, dtype=np.float64),
        "periodic": np.array(periodic, dtype=bool),
        "track_center": track["center"],
        "track_left": track["left"],
        "track_right": track["right"],
        "track_obstacles": _encode_opt(track.get("obstacles")),
        "track_wall_polylines_pts": wp_pts,
        "track_wall_polylines_lens": wp_lens,
        "track_branch_centers_pts": bc_pts,
        "track_branch_centers_lens": bc_lens,
        # Completed time-series logs
        "states": logs["states"][: n_completed + 1],
        "controls": logs["controls"][:n_completed],
        "v_theta": logs["v_theta"][:n_completed],
        "theta": logs["theta"][:n_completed],
        "progress": logs["progress"][:n_completed],
        "ref_proj": logs["ref_proj"][:n_completed],
        "e_c": logs["e_c"][:n_completed],
        "e_l": logs["e_l"][:n_completed],
        "predictions": logs["predictions"][:n_completed],
        "a_lat": logs["a_lat"][:n_completed],
        "solve_times_ms": logs["solve_times_ms"][:n_completed],
        "lidar_times_ms": logs["lidar_times_ms"][:n_completed],
        "grid_times_ms": logs["grid_times_ms"][:n_completed],
        "planner_times_ms": logs["planner_times_ms"][:n_completed],
        "other_times_ms": logs["other_times_ms"][:n_completed],
        "theta_frontier": logs["theta_frontier"][:n_completed],
        "frontier_xy": logs["frontier_xy"][:n_completed],
        "d_visible": logs["d_visible"][:n_completed],
        "min_clearance": logs["min_clearance"][:n_completed],
        "collisions": logs["collisions"][:n_completed],
        "s_wall_max": logs["s_wall_max"][:n_completed],
        "s_ics": logs["s_ics"][:n_completed],
        "s_term_align": logs["s_term_align"][:n_completed],
        "failsafe_mode": logs["failsafe_mode"][:n_completed],
        "converged": logs["converged"][:n_completed],
        # Stage 5+: per-step LiDAR scans & mapped area telemetry
        "lidar_origins": logs["lidar_origins"][:n_completed],
        "lidar_angles": logs["lidar_angles"][:n_completed],
        "lidar_ranges": logs["lidar_ranges"][:n_completed],
        "lidar_hits": logs["lidar_hits"][:n_completed],
        "mapped_free_area": logs["mapped_free_area"][:n_completed],
        "mapped_occ_area": logs["mapped_occ_area"][:n_completed],
        # Stage 8: visibility gradient, local B-spline, SFCs & contingency tail
        "g_vis": logs["g_vis"][:n_completed],
        "bspline_ctrl": logs["bspline_ctrl"][:n_completed],
        "sfc_corners": logs["sfc_corners"][:n_completed],
        "sfc_tail_corners": logs["sfc_tail_corners"][:n_completed],
        "contingency_preds": logs["contingency_preds"][:n_completed],
        # Exact runner, occupancy grid & warm-start resume state
        "rs_a_prev": np.array(resume_state["a_prev"], dtype=np.float64),
        "rs_v_theta_prev": np.array(resume_state["v_theta_prev"], dtype=np.float64),
        "rs_theta": np.array(resume_state["theta"], dtype=np.float64),
        "rs_total_progress": np.array(resume_state["total_progress"], dtype=np.float64),
        "rs_fail_count": np.array(resume_state["fail_count"], dtype=np.int64),
        "rs_last_valid_U": _encode_opt(resume_state.get("last_valid_U")),
        "rs_last_valid_X": _encode_opt(resume_state.get("last_valid_X")),
        "rs_last_valid_V_theta": _encode_opt(resume_state.get("last_valid_V_theta")),
        "rs_occ_log_odds": _encode_opt(resume_state.get("occ_log_odds")),
        "ws_X": _encode_opt(ws.get("X")),
        "ws_U": _encode_opt(ws.get("U")),
        "ws_Theta": _encode_opt(ws.get("Theta")),
        "ws_V_theta": _encode_opt(ws.get("V_theta")),
    }

    with open(tmp_path, "wb") as f:
        np.savez(f, **payload)
    os.replace(tmp_path, path)


def load_checkpoint(filepath: str | Path) -> dict:
    """Loads a saved `.npz` checkpoint and returns config, track, logs, and resume state."""
    path = Path(filepath)
    if not path.exists() and path.suffix != ".npz":
        path = path.with_suffix(".npz")

    with np.load(path, allow_pickle=False) as d:
        cfg = config_from_json(str(d["cfg_json"].item()))
        n_completed = int(d["n_completed"].item())
        periodic = bool(d["periodic"].item())
        n_tail_steps = cfg.contingency_knots + 1
        obstacles = _decode_opt(d["track_obstacles"]) if "track_obstacles" in d else None
        track = {
            "center": np.array(d["track_center"]),
            "left": np.array(d["track_left"]),
            "right": np.array(d["track_right"]),
            "periodic": periodic,
            "obstacles": obstacles if obstacles is not None else np.empty((0, 3), dtype=np.float64),
        }
        if "track_wall_polylines_pts" in d and "track_wall_polylines_lens" in d:
            wall_polys = _unpack_polylines(d["track_wall_polylines_pts"], d["track_wall_polylines_lens"])
            if wall_polys:
                track["wall_polylines"] = wall_polys
        if "track_branch_centers_pts" in d and "track_branch_centers_lens" in d:
            branch_centers = _unpack_polylines(d["track_branch_centers_pts"], d["track_branch_centers_lens"])
            if branch_centers:
                track["branch_centers"] = branch_centers
        logs = {
            "states": np.array(d["states"]),
            "controls": np.array(d["controls"]),
            "v_theta": np.array(d["v_theta"]),
            "theta": np.array(d["theta"]),
            "progress": np.array(d["progress"]),
            "ref_proj": np.array(d["ref_proj"]),
            "e_c": np.array(d["e_c"]),
            "e_l": np.array(d["e_l"]),
            "predictions": np.array(d["predictions"]),
            "a_lat": np.array(d["a_lat"]),
            "solve_times_ms": np.array(d["solve_times_ms"]),
            "lidar_times_ms": np.array(d["lidar_times_ms"]) if "lidar_times_ms" in d else np.zeros(n_completed),
            "grid_times_ms": np.array(d["grid_times_ms"]) if "grid_times_ms" in d else np.zeros(n_completed),
            "planner_times_ms": np.array(d["planner_times_ms"]) if "planner_times_ms" in d else np.zeros(n_completed),
            "other_times_ms": np.array(d["other_times_ms"]) if "other_times_ms" in d else np.zeros(n_completed),
            "theta_frontier": np.array(d["theta_frontier"]),
            "frontier_xy": np.array(d["frontier_xy"]),
            "d_visible": np.array(d["d_visible"]),
            "min_clearance": np.array(d["min_clearance"]),
            "collisions": np.array(d["collisions"]),
            "s_wall_max": np.array(d["s_wall_max"]),
            "s_ics": np.array(d["s_ics"]),
            "s_term_align": np.array(d["s_term_align"]) if "s_term_align" in d else np.zeros(n_completed),
            "failsafe_mode": np.array(d["failsafe_mode"]),
            "converged": np.array(d["converged"]),
            "lidar_origins": np.array(d["lidar_origins"]),
            "lidar_angles": np.array(d["lidar_angles"]),
            "lidar_ranges": np.array(d["lidar_ranges"]),
            "lidar_hits": np.array(d["lidar_hits"]),
            "mapped_free_area": np.array(d["mapped_free_area"]),
            "mapped_occ_area": np.array(d["mapped_occ_area"]),
            "g_vis": np.array(d["g_vis"]) if "g_vis" in d else np.zeros((n_completed, 2)),
            "bspline_ctrl": (
                np.array(d["bspline_ctrl"])
                if "bspline_ctrl" in d
                else np.zeros((n_completed, 2, cfg.bspline_n_ctrl), dtype=np.float32)
            ),
            "sfc_corners": (
                np.array(d["sfc_corners"])
                if "sfc_corners" in d
                else np.full((n_completed, cfg.horizon, cfg.sfc_k_max, 2), np.nan, dtype=np.float32)
            ),
            "sfc_tail_corners": (
                np.array(d["sfc_tail_corners"])
                if "sfc_tail_corners" in d
                else np.full((n_completed, n_tail_steps, cfg.sfc_k_max, 2), np.nan, dtype=np.float32)
            ),
            "contingency_preds": (
                np.array(d["contingency_preds"])
                if "contingency_preds" in d
                else np.full((n_completed, 5, n_tail_steps + 1), np.nan, dtype=np.float32)
            ),
        }
        resume_state = {
            "a_prev": float(d["rs_a_prev"].item()),
            "v_theta_prev": float(d["rs_v_theta_prev"].item()),
            "theta": float(d["rs_theta"].item()),
            "total_progress": float(d["rs_total_progress"].item()),
            "fail_count": int(d["rs_fail_count"].item()),
            "last_valid_U": _decode_opt(d["rs_last_valid_U"]),
            "last_valid_X": _decode_opt(d["rs_last_valid_X"]),
            "last_valid_V_theta": _decode_opt(d["rs_last_valid_V_theta"]),
            "occ_log_odds": _decode_opt(d["rs_occ_log_odds"]),
            "mpc_warm_start": {
                "X": _decode_opt(d["ws_X"]),
                "U": _decode_opt(d["ws_U"]),
                "Theta": _decode_opt(d["ws_Theta"]),
                "V_theta": _decode_opt(d["ws_V_theta"]),
            },
        }
        return {
            "cfg": cfg,
            "n_completed": n_completed,
            "track": track,
            "track_length": float(d["track_length"].item()),
            "periodic": periodic,
            "logs": logs,
            "resume_state": resume_state,
        }


class LiveSimBuffer:
    """Thread-safe preallocated simulation buffer shared between solver thread and visualizer."""

    _STEP_FIELDS = (
        "controls", "v_theta", "theta", "progress", "ref_proj", "e_c", "e_l",
        "predictions", "a_lat",
        "solve_times_ms", "lidar_times_ms", "grid_times_ms", "planner_times_ms", "other_times_ms",
        "theta_frontier", "frontier_xy",
        "d_visible", "min_clearance", "collisions", "s_wall_max", "s_ics", "s_term_align",
        "failsafe_mode", "converged",
        "lidar_origins", "lidar_angles", "lidar_ranges", "lidar_hits",
        "mapped_free_area", "mapped_occ_area",
        "g_vis", "bspline_ctrl", "sfc_corners", "sfc_tail_corners", "contingency_preds",
    )

    def __init__(
        self,
        cfg: SimConfig,
        n_steps: int,
        track: dict,
        track_length: float,
        periodic: bool,
        init_state: np.ndarray,
    ):
        self.cfg = cfg
        self.n_steps = n_steps
        self.track = track
        self.track_length = track_length
        self.periodic = periodic
        self.time = np.arange(n_steps) * cfg.dt

        self.states = np.zeros((n_steps + 1, 5))
        self.states[0] = init_state
        self.controls = np.zeros((n_steps, 2))
        self.v_theta = np.zeros(n_steps)
        self.theta = np.zeros(n_steps)
        self.progress = np.zeros(n_steps)
        self.ref_proj = np.zeros((n_steps, 2))
        self.e_c = np.zeros(n_steps)
        self.e_l = np.zeros(n_steps)
        self.predictions = np.zeros((n_steps, 5, cfg.horizon + 1))
        self.a_lat = np.zeros(n_steps)
        self.solve_times_ms = np.zeros(n_steps)
        self.lidar_times_ms = np.zeros(n_steps)
        self.grid_times_ms = np.zeros(n_steps)
        self.planner_times_ms = np.zeros(n_steps)
        self.other_times_ms = np.zeros(n_steps)
        self.theta_frontier = np.zeros(n_steps)
        self.frontier_xy = np.zeros((n_steps, 2))
        self.d_visible = np.zeros(n_steps)
        self.min_clearance = np.zeros(n_steps)
        self.collisions = np.zeros(n_steps, dtype=bool)
        self.s_wall_max = np.zeros(n_steps)
        self.s_ics = np.zeros(n_steps)
        self.s_term_align = np.zeros(n_steps)
        self.failsafe_mode = np.zeros(n_steps, dtype=int)
        self.converged = np.zeros(n_steps, dtype=bool)

        # Stage 5+ LiDAR & mapping logs
        self.lidar_origins = np.zeros((n_steps, 2), dtype=np.float64)
        self.lidar_angles = np.zeros((n_steps, cfg.lidar_n_rays), dtype=np.float32)
        self.lidar_ranges = np.zeros((n_steps, cfg.lidar_n_rays), dtype=np.float32)
        self.lidar_hits = np.zeros((n_steps, cfg.lidar_n_rays), dtype=bool)
        self.mapped_free_area = np.zeros(n_steps, dtype=np.float64)
        self.mapped_occ_area = np.zeros(n_steps, dtype=np.float64)

        # Local spline, SFCs, contingency braking tail (1 coast + N_b braking), and active perception logs
        n_tail_steps = cfg.contingency_knots + 1
        self.g_vis = np.zeros((n_steps, 2), dtype=np.float64)
        self.bspline_ctrl = np.zeros((n_steps, 2, cfg.bspline_n_ctrl), dtype=np.float32)
        self.sfc_corners = np.full((n_steps, cfg.horizon, cfg.sfc_k_max, 2), np.nan, dtype=np.float32)
        self.sfc_tail_corners = np.full((n_steps, n_tail_steps, cfg.sfc_k_max, 2), np.nan, dtype=np.float32)
        self.contingency_preds = np.full((n_steps, 5, n_tail_steps + 1), np.nan, dtype=np.float32)

        self.n_completed: int = 0
        self.done: bool = False
        self.error: Exception | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def load_prefix(self, logs: dict[str, np.ndarray], n_completed: int) -> None:
        """Populates the first `n_completed` ticks from a loaded checkpoint."""
        with self.lock:
            self.states[: n_completed + 1] = logs["states"][: n_completed + 1]
            for name in self._STEP_FIELDS:
                if name in logs:
                    dst = getattr(self, name)
                    src = logs[name][:n_completed]
                    if name in ("sfc_corners", "sfc_tail_corners") and src.ndim == 4:
                        n1 = min(src.shape[1], dst.shape[1])
                        n2 = min(src.shape[2], dst.shape[2])
                        dst[:n_completed, :n1, :n2, :] = src[:, :n1, :n2, :]
                    elif name == "contingency_preds" and src.ndim == 3:
                        n2 = min(src.shape[2], dst.shape[2])
                        dst[:n_completed, :, :n2] = src[:, :, :n2]
                    else:
                        dst[:n_completed] = src
            self.n_completed = n_completed

    def record_step(self, k: int, next_state: np.ndarray, **fields_k) -> None:
        with self.lock:
            self.states[k + 1] = next_state
            for name, val in fields_k.items():
                getattr(self, name)[k] = val
            self.n_completed = k + 1

    def status(self) -> tuple[int, bool, Exception | None]:
        with self.lock:
            return self.n_completed, self.done, self.error

    def request_stop(self) -> None:
        self.stop_event.set()

    def _logs_dict(self) -> dict[str, np.ndarray]:
        out = {"states": self.states}
        for name in self._STEP_FIELDS:
            out[name] = getattr(self, name)
        return out

    def save(self, filepath: str | Path, resume_state: dict) -> None:
        with self.lock:
            n = self.n_completed
            logs_copy = {
                name: arr[: n + 1].copy() if name == "states" else arr[:n].copy()
                for name, arr in self._logs_dict().items()
            }
        save_checkpoint(
            filepath, self.cfg, self.track, self.track_length, self.periodic,
            logs_copy, n, resume_state,
        )

    def to_dict(self) -> dict:
        """Returns a standard simulation result dictionary sliced to `n_completed` ticks."""
        with self.lock:
            n = self.n_completed
            out = {
                "cfg": self.cfg,
                "time": self.time[:n].copy(),
                "track": self.track,
                "track_length": self.track_length,
                "periodic": self.periodic,
            }
            for name, arr in self._logs_dict().items():
                out[name] = arr[: n + 1].copy() if name == "states" else arr[:n].copy()
            return out


def default_event_log_path(save_path: str | Path | None) -> Path:
    """Derives the default event log path alongside `save_path` (or `sim_events.log`)."""
    if save_path is not None:
        p = Path(save_path)
        return p.with_name(f"{p.stem}_events.log")
    return Path("sim_events.log")


class SimEventLogger:
    """Immediate-flush plain-text event logger for notable Stage 8 simulation events."""

    def __init__(self, filepath: str | Path, cfg: SimConfig, *, append: bool = False):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        self._fh = open(self.filepath, mode, encoding="utf-8")
        self.counts: dict[str, int] = {}

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        action = "RESUMED" if append else "STARTED"
        self._fh.write(
            f"=== Stage 8 Event Log {action} {ts} | track={cfg.track_type} "
            f"| sfc_mode={cfg.sfc_expansion_mode} use_contingency_tail={cfg.use_contingency_tail} "
            f"w_vis={cfg.w_vis} bspline_smooth_iters={cfg.bspline_smooth_iters} "
            f"w_wall={cfg.w_wall} add_obstacles={cfg.add_obstacles} "
            f"slow_tick_ms={cfg.event_log_slow_tick_ms:.0f} ===\n"
        )
        self._fh.flush()

    def log_event(
        self,
        event_type: str,
        k: int,
        t_sim: float,
        state: np.ndarray,
        lap: float,
        details: str,
    ) -> None:
        if self._fh is None or self._fh.closed:
            return
        self.counts[event_type] = self.counts.get(event_type, 0) + 1
        x, y, v = float(state[0]), float(state[1]), float(state[3])
        self._fh.write(
            f"[k={k:04d} t={t_sim:6.1f}s] {event_type:<20s} | "
            f"pos=({x:6.1f},{y:6.1f}) v={v:5.2f}m/s lap={lap:4.2f} | {details}\n"
        )
        self._fh.flush()

    def write_summary(
        self,
        n_steps_done: int,
        total_progress: float,
        track_length: float,
        min_clr: float,
        mean_solve_ms: float,
        max_solve_ms: float,
    ) -> None:
        if self._fh is None or self._fh.closed:
            return
        laps = total_progress / track_length if track_length > 0.0 else 0.0
        counts_str = (
            ", ".join(f"{name}={cnt}" for name, cnt in sorted(self.counts.items()))
            if self.counts
            else "none"
        )
        self._fh.write(
            f"--- RUN_SUMMARY | steps={n_steps_done} dist={total_progress:.1f}m (lap {laps:.2f}) "
            f"| min_clr={min_clr:+.3f}m | solve_ms mean={mean_solve_ms:.1f} max={max_solve_ms:.1f} "
            f"| events: {counts_str} ---\n"
        )
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
