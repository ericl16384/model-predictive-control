"""Automated tests for shared Stage 8 visualization core (`viz_common.py`)
and backend parity across `visualize.py` (Matplotlib) and `visualize_web.py` (Web).

Uses stdlib `unittest` so it runs cleanly with `python -m unittest` and is
automatically discovered by `pytest`.
"""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
import colorsys
import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
if str(STAGE_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_DIR))

from config import DEFAULT_CAR_COLORS, SimConfig
import viz_common as vc
import visualize as viz_mpl
import visualize_web as viz_web
from test_visualize_web import _make_synthetic_source


class TestVizCommonAndBackends(unittest.TestCase):
    def test_car_hue_shades_matches_matplotlib_colors(self) -> None:
        for col in (*DEFAULT_CAR_COLORS, "#abc", "teal"):
            with self.subTest(color=col):
                got = vc.car_hue_shades(col)
                r, g, b = to_rgb(col)
                h, s, v = colorsys.rgb_to_hsv(r, g, b)
                exp_body = to_hex((r, g, b))
                exp_tail = to_hex(colorsys.hsv_to_rgb(h, max(s * 0.45, 0.28), min(max(v * 1.15, 0.82), 0.98)))
                exp_tint = to_hex(colorsys.hsv_to_rgb(h, min(s * 0.28, 0.26), 0.97))
                self.assertEqual(got["body"], exp_body)
                self.assertEqual(got["trail"], exp_body)
                self.assertEqual(got["horizon"], exp_body)
                self.assertEqual(got["tail"], exp_tail)
                self.assertEqual(got["tint"], exp_tint)

    def test_playback_state_controls_and_dict_compat(self) -> None:
        play = vc.PlaybackState(n_cars=3, tiled_enabled=False)
        self.assertEqual(play.view_mode, "overlay")
        self.assertFalse(play.toggle_view_mode())

        play_tiled = vc.PlaybackState(n_cars=3, tiled_enabled=True)
        self.assertTrue(play_tiled.toggle_view_mode())
        self.assertEqual(play_tiled["mode"], "tiled")
        self.assertEqual(play_tiled.cycle_focus(), 1)
        self.assertEqual(play_tiled.cycle_focus(), 2)
        self.assertEqual(play_tiled.cycle_focus(), 0)

        self.assertEqual(play.step_frame(+10, n_ready=5), 4)
        self.assertEqual(play.step_frame(-10, n_ready=5), 0)
        self.assertEqual(play.advance_if_playing(frame_view=3, foc_ready=5, foc_done=False), 4)
        self.assertEqual(play.advance_if_playing(frame_view=4, foc_ready=5, foc_done=True), 0)
        play.toggle_pause()
        self.assertTrue(play["paused"])
        self.assertEqual(play.advance_if_playing(frame_view=0, foc_ready=5, foc_done=True), 0)

        self.assertTrue(play.set_trail_from_text("12"))
        self.assertEqual(play.trail_steps, 12)
        self.assertEqual(play.trail_start_index(20), 8)
        self.assertFalse(play.set_trail_from_text("-3"))
        self.assertEqual(play.trail_steps, 12)
        self.assertTrue(play.set_trail_from_text("  "))
        self.assertIsNone(play.trail_steps)
        self.assertEqual(play.trail_start_index(20), 0)

        self.assertEqual(play.resolve_scrub_frame(0.6, dt=0.2, n_ready=5), 3)
        self.assertIsNone(play.resolve_scrub_frame(0.6, dt=0.2, n_ready=0))
        self.assertEqual(play.compute_unready_flags(frame_view=2, readys=[5, 2, 4]), [False, True, False])

    def test_session_overlay_telemetry_and_hud_parity(self) -> None:
        s1 = _make_synthetic_source("alpha", n_steps=6)
        s2 = _make_synthetic_source("beta", n_steps=6)
        s1["g_vis"][2] = np.array([3.0, 4.0])
        s1["lidar_hits"][2, 0] = True
        s1["failsafe_mode"][1] = 2

        session = vc.VizSession([s1], mode="single", show_kamm_circle=True)
        d = session.read_single()
        ov = vc.extract_map_overlays(d, session.cfgs[0], frame=2, u_bspline=session.u_bspline_lists[0], show_circles=True)
        self.assertAlmostEqual(ov.gv_norm, 5.0, places=5)
        self.assertEqual(ov.lidar_x.size, 1)
        self.assertEqual(len(ov.circles), len(session.cfgs[0].circle_offsets))

        cf = vc.extract_car_frame(d, session.cfgs[0], frame=2, start_i=0, use_hue=False, include_splits=True)
        self.assertEqual(cf.car_poly.shape, (4, 2))
        self.assertEqual(cf.trail_x.size, 3)
        self.assertGreater(cf.fs_x.size, 0)

        tel = vc.prepare_single_telemetry(d, session.t_alls[0], session.cfgs[0], n_ready=6, include_kamm=True)
        self.assertIsNotNone(tel)
        self.assertEqual(tel.ts.size, 6)
        self.assertEqual(tel.a_lat.size, 6)

        # Verify web and matplotlib produce identical single-car HUD text for the same frame
        web_single = viz_web._WebVizSession([s1], mode="single", visual=s1["cfg"].visual_config())
        web_frame = web_single.get_frame_payload(frame=2, paused=True)
        expected_hud = vc.format_single_hud(
            d, session.cfgs[0], 2, float(session.t_alls[0][2]),
            session.track_lens[0], session.periodics[0], ov.gv_norm,
            6, 6, True, True,
        )
        self.assertEqual(web_frame["hud"], expected_hud)

        # Verify comparison summary formatting doesn't raise and prints both cars
        s1["collisions"] = np.zeros(6, dtype=bool)
        s2["collisions"] = np.zeros(6, dtype=bool)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            vc.print_comparison_summary([s1, s2])
            vc.print_single_summary(s1, n_steps=6)
        out = buf.getvalue()
        self.assertIn("[alpha]", out)
        self.assertIn("[beta]", out)
        self.assertIn("Stopped/Done", out)

    def test_shared_cli_flags_and_visual_config(self) -> None:
        p_mpl = viz_mpl._build_arg_parser()
        p_web = viz_web._build_arg_parser()
        common_argv = [
            "--track", "forked_track",
            "--obstacles",
            "--show-track-outline",
            "--show-track-spline",
            "--show-footprint-circles",
            "--match-car-color",
            "--kamm",
            "--graph-line-width", "2.0",
        ]
        a_mpl = p_mpl.parse_args(common_argv)
        a_web = p_web.parse_args([*common_argv, "--port", "9090", "--paused", "--start-frame", "3"])
        self.assertEqual(vc.build_visual_config(a_mpl), vc.build_visual_config(a_web))
        self.assertEqual(a_web.port, 9090)
        self.assertTrue(a_web.paused)
        self.assertEqual(a_web.start_frame, 3)

    def test_matplotlib_single_and_compare_smoke(self) -> None:
        s1 = _make_synthetic_source("car_a", n_steps=5)
        s2 = _make_synthetic_source("car_b", n_steps=5)
        vis = s1["cfg"].visual_config()
        vis.show_track_outline = True
        vis.show_track_spline = True
        vis.show_footprint_circles = True

        with mock.patch("viz_components.plt.show"):
            anim_single = viz_mpl.animate_results(s1, show_kamm_circle=True, visual=vis)
            self.assertIsNotNone(anim_single)
            plt.close("all")

            anim_cmp = viz_mpl.animate_comparison([s1, s2], enable_tiled_view=True, visual=vis)
            fig = plt.gcf()
            ctrl = fig._compare_ctrl
            ctrl["update"](0)
            hud_mpl = ctrl["hud_text"].get_text()
            web_cmp = viz_web._WebVizSession([s1, s2], mode="compare", visual=vis, enable_tiled_view=True)
            hud_web = web_cmp.get_frame_payload(frame=0, focus=0, view_mode="overlay", paused=False)["hud"]
            self.assertEqual(hud_mpl, hud_web)

            ctrl["set_focus"](1, redraw=True)
            self.assertEqual(ctrl["play"]["focus"], 1)
            ctrl["toggle_mode"]()
            self.assertEqual(ctrl["play"]["mode"], "tiled")
            ctrl["on_trail_submit"]("3")
            self.assertEqual(ctrl["play"]["trail_steps"], 3)
            ctrl["update"](1)
            self.assertIsNotNone(anim_cmp)
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
