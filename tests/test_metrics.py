import unittest

import torch

from geometry_segmentation.metrics import mask_dice, mask_iou


class TestMaskMetrics(unittest.TestCase):
    def test_partial_overlap_by_hand(self):
        target = torch.tensor([[1, 1], [0, 0]])
        pred = torch.tensor([[1, 0], [1, 0]])
        self.assertAlmostEqual(mask_iou(pred, target), 1 / 3)
        self.assertAlmostEqual(mask_dice(pred, target), 1 / 2)

    def test_perfect_overlap(self):
        mask = torch.tensor([[[1, 0], [1, 0]]])
        self.assertEqual(mask_iou(mask, mask), 1.0)
        self.assertEqual(mask_dice(mask, mask), 1.0)

    def test_nonempty_disjoint_masks(self):
        target = torch.tensor([[1, 0], [0, 0]])
        pred = torch.tensor([[0, 0], [0, 1]])
        self.assertEqual(mask_iou(pred, target), 0.0)
        self.assertEqual(mask_dice(pred, target), 0.0)

    def test_both_empty(self):
        empty = torch.zeros(2, 2)
        self.assertEqual(mask_iou(empty, empty), 1.0)
        self.assertEqual(mask_dice(empty, empty), 1.0)

    def test_one_empty(self):
        empty = torch.zeros(2, 2)
        foreground = torch.tensor([[1, 0], [0, 0]])
        self.assertEqual(mask_iou(empty, foreground), 0.0)
        self.assertEqual(mask_dice(foreground, empty), 0.0)

    def test_rejects_misaligned_masks(self):
        with self.assertRaises(ValueError):
            mask_iou(torch.zeros(2, 2), torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            mask_dice(torch.zeros(2, 2), torch.zeros(1, 2))


if __name__ == "__main__":
    unittest.main()
