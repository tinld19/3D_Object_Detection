import tempfile
import unittest
from pathlib import Path

import torch

from depth_rfdetr.data import KittiMono3DDataset, collate_mono3d, compute_mean_dims, horizontal_flip
from depth_rfdetr.data.dataset import foreground_depth_targets
from depth_rfdetr.data.kitti_io import read_labels, read_split

from .helpers import make_kitti

SIZE, FEAT = (128, 416), (8, 26)


class TestKittiIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dirs = make_kitti(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_class_policy_drops_van_and_dontcare(self):
        labels = read_labels(Path(self.dirs["label_dir"]) / "000000.txt", 1242, 375)
        self.assertEqual([l["class_name"] for l in labels], ["Car", "Pedestrian"])

    def test_raw_labels_keep_van(self):
        labels = read_labels(Path(self.dirs["label_dir"]) / "000000.txt", 1242, 375, remap=False)
        self.assertIn("Van", [l["class_name"] for l in labels])
        self.assertNotIn("DontCare", [l["class_name"] for l in labels])

    def test_read_split(self):
        self.assertEqual(len(read_split(Path(self.dirs["split_dir"]) / "train.txt")), 4)


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = make_kitti(Path(cls.tmp.name))
        cls.ds = KittiMono3DDataset(d["image_dir"], d["label_dir"], d["calib_dir"], image_size=SIZE,
                                    feature_size=FEAT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sample_shapes_non_square(self):
        s = self.ds[0]
        self.assertEqual(tuple(s["image"].shape), (3, *SIZE))
        self.assertEqual(tuple(s["depth_map_target"].shape), FEAT)
        self.assertEqual(s["p2"].shape, (12,))
        self.assertEqual(s["targets"]["labels"].tolist(), [0, 1])

    def test_targets_normalised(self):
        t = self.ds[0]["targets"]
        self.assertTrue(((t["boxes2d"] >= 0) & (t["boxes2d"] <= 1)).all())
        self.assertAlmostEqual(float(t["depth"][0]), 20.0)

    def test_foreground_painted_inside_car_box(self):
        s = self.ds[0]
        self.assertTrue((s["depth_map_target"] < 80).any())
        self.assertTrue((s["depth_map_target"] == 80).any())

    def test_flip_twice_is_identity(self):
        s = self.ds[0]
        again = horizontal_flip(horizontal_flip(s))
        self.assertTrue(torch.allclose(again["image"], s["image"]))
        self.assertTrue(torch.allclose(again["p2"], s["p2"]))
        self.assertTrue(torch.allclose(again["targets"]["boxes2d"], s["targets"]["boxes2d"], atol=1e-6))
        self.assertTrue(torch.equal(again["targets"]["orient_bin"], s["targets"]["orient_bin"]))

    def test_flip_mirrors_center_projection(self):
        s = self.ds[0]
        f = horizontal_flip(s)
        self.assertTrue(torch.allclose(f["targets"]["center3d"][:, 0], 1 - s["targets"]["center3d"][:, 0]))

    def test_collate(self):
        batch = collate_mono3d([self.ds[0], self.ds[1]])
        self.assertEqual(tuple(batch["image"].shape), (2, 3, *SIZE))
        self.assertEqual(len(batch["targets"]), 2)

    def test_mean_dims_order_and_shape(self):
        md = compute_mean_dims(self.ds.samples)
        self.assertEqual(md.shape, (3, 3))
        self.assertAlmostEqual(float(md[0, 0]), 1.5, places=4)  # Car height
        self.assertAlmostEqual(float(md[2, 0]), 1.0, places=4)  # no Cyclist -> fallback


class TestForegroundTargets(unittest.TestCase):
    def test_nearer_object_occludes_farther(self):
        objs = [{"bbox": [0, 0, 100, 100], "location": [0, 0, 40.0]},
                {"bbox": [0, 0, 50, 50], "location": [0, 0, 10.0]}]
        t, m = foreground_depth_targets(objs, (100, 100), (10, 10), 2.0, 60.0, 80)
        self.assertLess(int(t[0, 0]), int(t[9, 9]))
        self.assertTrue(m.all())

    def test_out_of_range_depth_is_masked(self):
        objs = [{"bbox": [0, 0, 50, 50], "location": [0, 0, 90.0]}]
        t, m = foreground_depth_targets(objs, (100, 100), (10, 10), 2.0, 60.0, 80)
        self.assertFalse(bool(m[0, 0]))
        self.assertEqual(int(t[0, 0]), 80)


if __name__ == "__main__":
    unittest.main()
