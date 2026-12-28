import importlib
import sys
import types
import unittest
from unittest import mock

import numpy as np


def _import_cosmometer():
    """Import cosmometer even if optional imaging/progress deps are absent."""
    stubs = {}
    for name in ("cv2", "tifffile", "tqdm"):
        if name not in sys.modules:
            try:
                importlib.import_module(name)
            except ImportError:
                mod = types.ModuleType(name)
                if name == "tqdm":
                    mod.tqdm = lambda it, **kwargs: it
                stubs[name] = mod
    with mock.patch.dict(sys.modules, stubs):
        if "cosmometer" in sys.modules:
            del sys.modules["cosmometer"]
        import cosmometer
        return cosmometer


class TestCosmometer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm = _import_cosmometer()

    def test_duration_thresh_filters_mid_stack_stuck_pixel(self):
        images = np.zeros((10, 4, 4), dtype=np.float32)
        # Pixel (1, 1) is stuck ON for 3 consecutive frames mid-stack, then OFF at the end
        images[2:5, 1, 1] = 100.0
        # Pixel (2, 2) is a genuine 1-frame cosmic event
        images[6, 2, 2] = 100.0
        thresh = np.full((4, 4), 50.0, dtype=np.float32)

        event_map, hot_pixels, streak_map, event_list = self.cm.detect_particle_events(
            images, thresh, hot_pixel_thresh=0.9, duration_thresh=1
        )
        self.assertEqual(event_map[1, 1], 0)
        self.assertEqual(event_map[2, 2], 1)
        self.assertEqual(event_list, [(6, 2, 2)])
        self.assertEqual(int(np.sum(streak_map)), 0)

    def test_hot_pixels_removed_from_event_list_and_streak_map(self):
        images = np.zeros((10, 5, 5), dtype=np.float32)
        # 3 adjacent pixels active in every frame -> hot pixels
        images[:, 2, 1:4] = 100.0
        thresh = np.full((5, 5), 50.0, dtype=np.float32)

        event_map, hot_pixels, streak_map, event_list = self.cm.detect_particle_events(
            images, thresh, hot_pixel_thresh=0.5, duration_thresh=100, streak_connectivity=3
        )
        self.assertTrue(np.all(hot_pixels[2, 1:4]))
        self.assertEqual(int(np.sum(event_map)), 0)
        self.assertEqual(int(np.sum(streak_map)), 0)
        self.assertEqual(event_list, [])

    def test_compute_particle_flux_allows_none_sensor_dimensions(self):
        event_map = np.zeros((10, 20), dtype=np.uint32)
        event_map[0, 0] = 4
        flux_px, flux_mm2 = self.cm.compute_particle_flux(
            event_map,
            pixel_size_um=None,
            sensor_width_px=None,
            sensor_height_px=None,
            exposure_time_ms=86400000,
            num_frames=1,
            binning_factor=1,
        )
        self.assertAlmostEqual(flux_px, 4 / 200.0)
        self.assertIsNone(flux_mm2)

    def test_compute_threshold_matrix_handles_short_stack(self):
        images = np.ones((12, 4, 4), dtype=np.float32) * 5.0
        thresh = self.cm.compute_threshold_matrix(images, sample_fraction=0.05)
        self.assertEqual(thresh.shape, (4, 4))
        np.testing.assert_allclose(thresh, 5.0)

    def test_plot_results_unpacks_streak_axes_in_t_y_x_order(self):
        event_map = np.zeros((6, 8), dtype=np.uint32)
        hot_pixels = np.zeros((6, 8), dtype=bool)
        streak_map = np.zeros((15, 6, 8), dtype=np.uint32)
        # t=12, y=3, x=7
        streak_map[12, 3, 7] = 1

        scatter_calls = []

        def fake_scatter(x, y, c=None, **kwargs):
            scatter_calls.append((np.asarray(x), np.asarray(y), np.asarray(c)))

        with mock.patch.object(self.cm.plt, "subplots", return_value=(mock.MagicMock(), [mock.MagicMock(), mock.MagicMock()])), \
             mock.patch.object(self.cm.plt, "figure"), \
             mock.patch.object(self.cm.plt, "xlabel"), \
             mock.patch.object(self.cm.plt, "ylabel"), \
             mock.patch.object(self.cm.plt, "title"), \
             mock.patch.object(self.cm.plt, "show"), \
             mock.patch.object(self.cm.plt, "colorbar"), \
             mock.patch.object(self.cm.plt, "scatter", side_effect=fake_scatter):
            self.cm.plot_results(event_map, hot_pixels, streak_map, [])

        self.assertEqual(len(scatter_calls), 1)
        xs, ys, cs = scatter_calls[0]
        # x-axis = Frame Number (12), y-axis = X Coordinate (7), color = Y Coordinate (3)
        np.testing.assert_array_equal(xs, [12])
        np.testing.assert_array_equal(ys, [7])
        np.testing.assert_array_equal(cs, [3])


if __name__ == "__main__":
    unittest.main()
