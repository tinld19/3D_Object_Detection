import unittest

import torch

from mono3d_letterbox import (
    crop_from_letterbox,
    letterbox_to_square,
    unletterbox_boxes,
    wrap_feature_fn,
    wrap_proposal_fn,
)


class LetterboxTest(unittest.TestCase):
    def test_pads_to_square_centered(self):
        images = torch.ones(1, 3, 4, 10)  # H=4, W=10 -> square side 10
        padded, orig_hw = letterbox_to_square(images)
        self.assertEqual((1, 3, 10, 10), tuple(padded.shape))
        self.assertEqual((3, 0, 4, 10), orig_hw)  # top=(10-4)//2=3, left=0
        self.assertTrue(torch.all(padded[:, :, 3:7, :] == 1.0))
        self.assertTrue(torch.all(padded[:, :, :3, :] == 0.0))


class CropFromLetterboxTest(unittest.TestCase):
    def test_crop_from_letterbox_matches_target_feature_size(self):
        feature_map = torch.rand(1, 4, 10, 10)  # square grid from a padded 10x10 image
        out = crop_from_letterbox(feature_map, (3, 0, 4, 10), feature_size=(2, 5))
        self.assertEqual((1, 4, 2, 5), tuple(out.shape))


class UnletterboxBoxesTest(unittest.TestCase):
    def test_box_at_true_frame_center_round_trips(self):
        # True frame is 4 (H) x 10 (W); its center, as a box, is cx=0.5,cy=0.5,w=0.2,h=0.5 in the TRUE frame.
        orig_hw = (3, 0, 4, 10)  # top=3,left=0,H=4,W=10, S=10
        # Same box expressed normalized to the padded 10x10 square frame:
        # true pixel box: cx=5,cy=2,w=2,h=2 -> padded pixel: cx=5,cy=2+3=5,w=2,h=2 -> normalized /10
        padded_box = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
        out = unletterbox_boxes(padded_box, orig_hw)
        torch.testing.assert_close(out, torch.tensor([[0.5, 0.5, 0.2, 0.5]]), atol=1e-5, rtol=0)


class WrapFeatureFnTest(unittest.TestCase):
    def test_square_input_is_a_no_op(self):
        calls = []

        def feature_fn(padded):
            calls.append(tuple(padded.shape))
            return torch.rand(1, 4, 10, 10)

        out = wrap_feature_fn(feature_fn)(torch.rand(1, 3, 20, 20))
        self.assertEqual([(1, 3, 20, 20)], calls)  # already square -> padded == original shape
        self.assertEqual((1, 4, 10, 10), tuple(out.shape))

    def test_non_square_input_pads_square_before_calling_and_crops_proportionally(self):
        calls = []

        def feature_fn(padded):
            calls.append(tuple(padded.shape))
            return torch.rand(1, 4, 10, 10)  # square grid from the padded square image

        out = wrap_feature_fn(feature_fn)(torch.rand(1, 3, 4, 10))  # H=4, W=10 -> S=10
        self.assertEqual([(1, 3, 10, 10)], calls)  # fed a padded square, not the raw 4x10
        self.assertEqual((1, 4, 4, 10), tuple(out.shape))  # cropped back to H:W == 4:10 proportion


class WrapProposalFnTest(unittest.TestCase):
    def test_square_input_is_a_no_op(self):
        calls = []

        def proposal_fn(padded):
            calls.append(tuple(padded.shape))
            return [{"boxes2d": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "scores": torch.tensor([0.9]),
                    "classes": torch.tensor([0])}]

        out = wrap_proposal_fn(proposal_fn)(torch.rand(1, 3, 20, 20))
        self.assertEqual([(1, 3, 20, 20)], calls)
        torch.testing.assert_close(out[0]["boxes2d"], torch.tensor([[0.5, 0.5, 0.2, 0.2]]))

    def test_non_square_input_unletterboxes_boxes2d(self):
        def proposal_fn(padded):
            return [{"boxes2d": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "scores": torch.tensor([0.9]),
                    "classes": torch.tensor([0])}]

        out = wrap_proposal_fn(proposal_fn)(torch.rand(1, 3, 4, 10))  # H=4, W=10 -> S=10
        # Same box math as test_box_at_true_frame_center_round_trips in Step 9.
        torch.testing.assert_close(out[0]["boxes2d"], torch.tensor([[0.5, 0.5, 0.2, 0.5]]), atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
