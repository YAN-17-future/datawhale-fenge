import unittest

import numpy as np

from geometry_segmentation.pet_data import decode_trimap


class TestPetTrimap(unittest.TestCase):
    def test_maps_foreground_background_and_ignored_boundary(self):
        foreground, valid = decode_trimap(np.array([[1, 2, 3]]))
        np.testing.assert_array_equal(foreground, [[True, False, False]])
        np.testing.assert_array_equal(valid, [[True, True, False]])

    def test_rejects_unknown_values(self):
        with self.assertRaises(ValueError):
            decode_trimap(np.array([[0, 1, 2, 3]]))


if __name__ == "__main__":
    unittest.main()
