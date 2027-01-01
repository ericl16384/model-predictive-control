"""Automated tests for Stage 8 localhost web visualizer (`visualize_web.py`).

Uses stdlib `unittest` so it runs cleanly with `python -m unittest` on Python 3.14
and is also discovered automatically by `pytest`.
"""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

import visualize_web as vw
from config import SimConfig


def _make_synthetic_track() -> dict:
    left = np.array([[-5.0, -5.0], [15.0, -5.0], [15.0, 5.0], [-5.0, 5.0], [-5.0, -5.0]], dtype=np.float64)
    right = np.array([[-2.0, -2.0], [12.0, -2.0], [12.0, 2.0], [-2.0, 2.0], [-2.0, -2.0]], dtype=np.float64)
    center = np.array([[-3.5, 0.0], [13.5, 0.0]], dtype=np.float64)
    return {
        "left": left,
        "right": right,
        "center": center,
        "obstacles": np.empty((0, 3), dtype=np.float64),
        "periodic": True,
        "wall_polylines": None,
        "branch_centers": [],
    }


def _make_synthetic_source(name: str = "car_a", n_steps: int = 5) -> dict:
    """Builds a minimal self-contained playback source dict without needing .npz files."""
    cfg = SimConfig()
    cfg.car_name = name
    cfg.track_type = "wide_circuit"
    track = _make_synthetic_track()

    xs = np.linspace(0.0, float(n_steps), n_steps + 1)
    states = np.zeros((n_steps + 1, 5), dtype=np.float64)
    states[:, 0] = xs
    states[:, 3] = 2.0

    controls = np.zeros((n_steps, 2), dtype=np.float64)
    horizon_len = 6
    preds = np.zeros((n_steps, 5, horizon_len), dtype=np.float64)
    for i in range(n_steps):
        preds[i, 0, :] = xs[i] + np.linspace(0.0, 2.0, horizon_len)
        preds[i, 3, :] = 2.0

    n_rays = 4
    return {
        "cfg": cfg,
        "time": np.arange(n_steps, dtype=np.float64) * cfg.dt,
        "track": track,
        "track_length": 100.0,
        "periodic": True,
        "states": states,
        "controls": controls,
        "v_theta": np.full(n_steps, 2.0, dtype=np.float64),
        "progress": np.arange(n_steps, dtype=np.float64),
        "ref_proj": states[:n_steps, :2].copy(),
        "predictions": preds,
        "a_lat": np.zeros(n_steps, dtype=np.float64),
        "solve_times_ms": np.full(n_steps, 5.0, dtype=np.float64),
        "lidar_times_ms": np.full(n_steps, 1.0, dtype=np.float64),
        "grid_times_ms": np.full(n_steps, 1.0, dtype=np.float64),
        "planner_times_ms": np.full(n_steps, 1.0, dtype=np.float64),
        "other_times_ms": np.full(n_steps, 0.5, dtype=np.float64),
        "d_visible": np.full(n_steps, 10.0, dtype=np.float64),
        "min_clearance": np.full(n_steps, 1.5, dtype=np.float64),
        "failsafe_mode": np.zeros(n_steps, dtype=np.int32),
        "lidar_origins": states[:n_steps, :2].copy(),
        "lidar_angles": np.zeros((n_steps, n_rays), dtype=np.float64),
        "lidar_ranges": np.full((n_steps, n_rays), 5.0, dtype=np.float64),
        "lidar_hits": np.zeros((n_steps, n_rays), dtype=bool),
        "mapped_free_area": np.full(n_steps, 25.0, dtype=np.float64),
        "vcap_0": np.full(n_steps, cfg.max_speed, dtype=np.float64),
        "g_vis": np.zeros((n_steps, 2), dtype=np.float64),
        "bspline_ctrl": None,
        "sfc_corners": None,
        "sfc_tail_corners": None,
        "contingency_preds": None,
    }


def _serve_in_thread(session: vw._WebVizSession) -> tuple[ThreadingHTTPServer, int, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), vw._make_handler(session))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, thread


class TestVisualizeWeb(unittest.TestCase):
    def test_single_mode_endpoints_and_scrub_listeners(self) -> None:
        src = _make_synthetic_source("single")
        session = vw._WebVizSession(
            [src],
            mode="single",
            visual=src["cfg"].visual_config(),
            show_kamm_circle=True,
        )
        server, port, thread = _serve_in_thread(session)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
            self.assertEqual(html.count('window.addEventListener("mousemove"'), 1)
            self.assertEqual(html.count('window.addEventListener("mouseup"'), 1)
            self.assertIn("scrub.key", html)
            mouseup_section = html.split('window.addEventListener("mouseup"', 1)[1].split("});", 1)[0]
            self.assertIn("fetchFrame(true)", mouseup_section)

            for path in ("/api/init", "/api/telemetry?focus=0", "/api/frame?frame=0&focus=0"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertIsInstance(payload, dict)

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=5)
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_invalid_query_params_return_400(self) -> None:
        src = _make_synthetic_source("single")
        session = vw._WebVizSession([src], mode="single", visual=src["cfg"].visual_config())
        server, port, thread = _serve_in_thread(session)
        try:
            bad_paths = (
                "/api/frame?frame=abc",
                "/api/frame?focus=xyz",
                "/api/frame?trail=bad",
                "/api/frame?trail=-5",
                "/api/telemetry?focus=abc",
            )
            for path in bad_paths:
                with self.subTest(path=path):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5)
                    self.assertEqual(ctx.exception.code, 400)
                    body = json.loads(ctx.exception.read().decode("utf-8"))
                    ctx.exception.close()
                    self.assertIn("error", body)
                    self.assertIsInstance(body["error"], str)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_compare_mode_endpoints_and_negative_trail_clamp(self) -> None:
        s1 = _make_synthetic_source("car_a")
        s2 = _make_synthetic_source("car_b")
        session = vw._WebVizSession(
            [s1, s2],
            mode="compare",
            visual=s1["cfg"].visual_config(),
            enable_tiled_view=True,
        )
        server, port, thread = _serve_in_thread(session)
        try:
            for path in (
                "/api/init",
                "/api/telemetry?focus=0",
                "/api/frame?frame=2&focus=0&view=overlay",
                "/api/frame?frame=2&focus=0&view=tiled",
            ):
                with self.subTest(path=path):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode("utf-8"))
                        self.assertIsInstance(payload, dict)

            direct = session.get_frame_payload(frame=2, focus=0, trail_steps=-5, view_mode="overlay")
            self.assertFalse(direct["empty"])
            self.assertGreater(len(direct["cars"][0]["trail"][0]), 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_no_white_flash_occ_image_fallback_and_preloading(self) -> None:
        html = vw._DASHBOARD_HTML
        self.assertIn("lastReadyOccBySlot", html)
        self.assertIn("resolveOccImage(", html)
        self.assertIn("preloadFrameOccImages(data)", html)
        self.assertIn("play.fetchSeq", html)
        self.assertIn('occSlotKey: "single"', html)
        self.assertIn('occSlotKey: "overlay"', html)
        self.assertIn("occSlotKey: `tile-${i}`", html)
        # Ensure fallback returns last ready image for the slot while a new PNG decodes.
        resolve_section = html.split("function resolveOccImage(", 1)[1].split("function buildSingleLegendItems", 1)[0]
        self.assertIn("lastReadyOccBySlot.set(slotKey", resolve_section)
        self.assertIn("lastReadyOccBySlot.get(slotKey)", resolve_section)
        # Ensure fetchFrame awaits occupancy image preloading before assigning lastFrameData.
        fetch_section = html.split("async function fetchFrame(", 1)[1].split("// Timeline scrubbing", 1)[0]
        self.assertLess(fetch_section.index("await preloadFrameOccImages(data)"), fetch_section.index("lastFrameData = data"))

    def test_visualize_web_has_no_matplotlib_import(self) -> None:
        import subprocess

        code = (
            f"import sys; sys.path.insert(0, {str(STAGE_DIR)!r}); "
            "import visualize_web; "
            "assert 'matplotlib' not in sys.modules, 'visualize_web should not import matplotlib'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
