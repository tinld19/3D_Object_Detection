import math
import unittest

import torch

from depth_rfdetr.geometry import (alpha_from_ry, backproject_center, bin_value, bin_values, depth_bin,
                                   multibin_decode, multibin_target, project_center, rescale_p2, ry_from_alpha)

P2 = [721.5, 0, 609.5, 44.8, 0, 721.5, 172.8, 0.2, 0, 0, 1, 0.003]


class TestCalib(unittest.TestCase):
    def test_project_backproject_roundtrip(self):
        x, y, z = -2.0, 1.7, 20.0
        u, v = project_center(x, y, z, P2)
        bx, by = backproject_center(u, v, z, P2)
        self.assertAlmostEqual(bx, x, places=4)
        self.assertAlmostEqual(by, y, places=4)

    def test_rescale_p2_scales_rows(self):
        out = rescale_p2(P2, (1242, 375), (1280, 384))
        self.assertAlmostEqual(out[0], P2[0] * 1280 / 1242)
        self.assertAlmostEqual(out[5], P2[5] * 384 / 375)
        self.assertEqual(out[10], 1)

    def test_rescaled_p2_projects_to_rescaled_pixel(self):
        u, v = project_center(1.0, 1.5, 15.0, P2)
        u2, v2 = project_center(1.0, 1.5, 15.0, rescale_p2(P2, (1242, 375), (1280, 384)))
        self.assertAlmostEqual(u2, u * 1280 / 1242, places=3)
        self.assertAlmostEqual(v2, v * 384 / 375, places=3)


class TestOrientation(unittest.TestCase):
    def test_alpha_ry_roundtrip(self):
        for ry in (-3.0, -1.0, 0.0, 1.2, 3.0):
            alpha = alpha_from_ry(ry, 4.0, 15.0)
            self.assertAlmostEqual(math.sin(ry_from_alpha(alpha, 4.0, 15.0)), math.sin(ry), places=6)

    def test_multibin_roundtrip(self):
        for a in (-3.1, -1.0, 0.0, 0.7, 3.1):
            b, r = multibin_target(a, 12)
            self.assertAlmostEqual(math.sin(multibin_decode(b, r, 12)), math.sin(a), places=6)

    def test_multibin_residual_within_half_bin(self):
        _, r = multibin_target(0.3, 12)
        self.assertLessEqual(abs(r), math.pi / 12 + 1e-9)


class TestDepthBins(unittest.TestCase):
    def test_bin_value_inverts_depth_bin(self):
        for z in (2.5, 10.0, 35.0, 59.9):
            i = depth_bin(z)
            self.assertLessEqual(bin_value(i), z)
            self.assertGreater(bin_value(i + 1), z - 1e-6)

    def test_out_of_range_is_none(self):
        self.assertIsNone(depth_bin(1.0))
        self.assertIsNone(depth_bin(61.0))

    def test_bin_values_tensor_matches_scalar(self):
        t = bin_values(80, 2.0, 60.0, torch.zeros(1))
        self.assertAlmostEqual(float(t[10]), bin_value(10), places=4)
        self.assertEqual(t.shape, (80,))


if __name__ == "__main__":
    unittest.main()
