import unittest

import numpy as np
import torch

from geometry_segmentation.shapes import ShapesDataset, generate_sample


class TestShapesDataset(unittest.TestCase):
    def test_generate_one_sample(self):
        image, mask = generate_sample(np.random.default_rng(0), size=32)
        self.assertEqual(image.shape, (3, 32, 32))
        self.assertEqual(mask.shape, (1, 32, 32))
        self.assertEqual(image.dtype, np.float32)
        self.assertEqual(mask.dtype, np.float32)
        self.assertEqual(set(np.unique(mask)), {0, 1})

    def test_rectangle_uses_rows_for_height_and_columns_for_width(self):
        # Reconstruct the expected mask with slices, independently of the grid.
        rng = np.random.default_rng(0)
        height, width = rng.integers(8, 16, size=2)
        top = rng.integers(0, 33 - height)
        left = rng.integers(0, 33 - width)
        expected = np.zeros((32, 32), dtype=np.float32)
        expected[top:top + height, left:left + width] = 1
        _, mask = generate_sample(np.random.default_rng(0), size=32, scene="rectangle")
        np.testing.assert_array_equal(mask[0], expected)

    def test_train_and_test_seeds_change_geometry_and_pixels(self):
        train = ShapesDataset(count=8, seed=2026)
        test = ShapesDataset(count=8, seed=2027)
        for (image, mask), (other_image, other_mask) in zip(train, test, strict=True):
            self.assertFalse(torch.equal(image, other_image))
            self.assertFalse(torch.equal(mask, other_mask))

    def test_challenge_masks_match_drawn_pixels(self):
        for scene in ("circle", "rectangle", "three_circles", "tiny_circle"):
            with self.subTest(scene=scene):
                bright = ShapesDataset(8, seed=2034, scene=scene)
                plain = ShapesDataset(8, seed=2034, scene=scene, contrast=0)
                for (image, mask), (background, other_mask) in zip(bright, plain, strict=True):
                    self.assertTrue(torch.equal(mask, other_mask))
                    changed = (image != background).any(dim=0, keepdim=True)
                    self.assertTrue(torch.equal(changed, mask.bool()))
                    self.assertGreater(mask.sum().item(), 0)
                    if scene == "tiny_circle":
                        self.assertEqual(mask.sum().item(), 49)
                        self.assertLess(mask.mean().item(), 0.02)

    def test_unknown_scene_is_rejected(self):
        with self.assertRaises(ValueError):
            ShapesDataset(1, seed=0, scene="triangle")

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
