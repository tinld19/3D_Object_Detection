import unittest
from kitti_classes import TARGET_CLASSES, remap_class

class RemapClassTest(unittest.TestCase):
    def test_target_classes_pass_through(self):
        for name in TARGET_CLASSES:
            self.assertEqual(name, remap_class(name))

    def test_person_sitting_merges_into_pedestrian(self):
        self.assertEqual("Pedestrian", remap_class("Person_sitting"))

    def test_van_truck_tram_misc_are_dropped(self):
        for name in ("Van", "Truck", "Tram", "Misc"):
            self.assertIsNone(remap_class(name))

    def test_unknown_name_is_dropped(self):
        self.assertIsNone(remap_class("Something_unseen"))
