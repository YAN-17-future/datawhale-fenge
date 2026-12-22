from itertools import product
import unittest

import torch

from geometry_segmentation.metrics import mask_dice, mask_iou


class TestMaskMetrics(unittest.TestCase):
    def test_all_two_by_two_binary_pairs(self):
        masks = list(product((0, 1), repeat=4))
        for pred, target in product(masks, repeat=2):
            a = {i for i, value in enumerate(pred) if value}
            b = {i for i, value in enumerate(target) if value}
            intersection = len(a & b)
            x = torch.tensor(pred).reshape(2, 2).bool()
            y = torch.tensor(target).reshape(2, 2).float()
            self.assertAlmostEqual(mask_iou(x, y), intersection / len(a | b) if a or b else 1)
            expected = 2 * intersection / (len(a) + len(b)) if a or b else 1
            self.assertAlmostEqual(mask_dice(x, y), expected)

    def test_probabilities_need_thresholding(self):
        probabilities = torch.tensor([[0.9, 0.1], [0.1, 0.1]])
        target = torch.tensor([[1, 0], [0, 0]])
        for score in (mask_iou, mask_dice):
            with self.assertRaisesRegex(ValueError, "probabilities >= 0.5"):
                score(probabilities, target)
            self.assertEqual(score(probabilities >= 0.5, target), 1.0)

    def test_rejects_invalid_labels_on_either_side(self):
        valid = torch.tensor([[0, 1]])
        for value in (-1, 2, 255, float("nan"), float("inf")):
            invalid = torch.tensor([[value, 1]])
            for score in (mask_iou, mask_dice):
                with self.assertRaisesRegex(ValueError, "pred"):
                    score(invalid, valid)
                with self.assertRaisesRegex(ValueError, "target"):
                    score(valid, invalid)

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
