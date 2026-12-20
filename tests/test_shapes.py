import unittest

import torch

from geometry_segmentation.shapes import ShapesDataset


class TestShapesDataset(unittest.TestCase):
    def test_same_seed_reproduces_every_pair(self):
        samples = ShapesDataset(count=8, seed=2026, size=63)
        repeated = ShapesDataset(count=8, seed=2026, size=63)
        for (image, mask), (other_image, other_mask) in zip(samples, repeated, strict=True):
            self.assertEqual(image.shape, (3, 63, 63))
            self.assertEqual(mask.shape, (1, 63, 63))
            self.assertEqual(set(mask.unique().tolist()), {0.0, 1.0})
            self.assertTrue(torch.equal(image, other_image))
            self.assertTrue(torch.equal(mask, other_mask))

    def test_changing_contrast_only_affects_foreground(self):
        # A shifted mask would disagree with the locations that change in the RGB image.
        bright = ShapesDataset(count=12, seed=2028, contrast=0.65)
        dim = ShapesDataset(count=12, seed=2028, contrast=0.015)
        for (image, mask), (dim_image, dim_mask) in zip(bright, dim, strict=True):
            changed = (image != dim_image).any(dim=0, keepdim=True)
            self.assertTrue(torch.equal(mask, dim_mask))
            self.assertTrue(torch.equal(changed, mask.bool()))


if __name__ == "__main__":
    unittest.main()
