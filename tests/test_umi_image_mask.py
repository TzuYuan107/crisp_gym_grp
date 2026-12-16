"""Tests for crisp_gym.umi.image_mask (UMI's gripper mask).

The port must black out exactly the pixels UMI's ``draw_predefined_mask(img, color=(0, 0, 0),
mirror=False, gripper=True, finger=False, use_aa=True)`` does: that call masks the training zarr
(``mask_and_reencode_fastumi_zarr.py``) and the live images of ``eval_real.py`` without ``-ngm``.
The comparison runs against UMI's own code when the UMI repo is next to this one.
"""

from __future__ import annotations

import unittest

import numpy as np

from crisp_gym.umi.image_mask import apply_gripper_mask, gripper_mask_region, gripper_polygons
from tests.umi_test_utils import load_umi_module

CV_UTIL = load_umi_module("umi/common/cv_util.py")
SIZES = [(224, 224), (48, 80), (100, 60), (32, 32)]


def umi_mask(image: np.ndarray) -> np.ndarray:
    """UMI's call, as in mask_and_reencode_fastumi_zarr.py and bimanual_umi_env.py."""
    return CV_UTIL.draw_predefined_mask(
        image.copy(), color=(0, 0, 0), mirror=False, gripper=True, finger=False, use_aa=True
    )


@unittest.skipIf(CV_UTIL is None, "UMI repo (umi/common/cv_util.py) not available")
class TestMatchesUmi(unittest.TestCase):
    """Pixel-for-pixel equality with UMI's draw_predefined_mask."""

    def test_polygons(self):
        """Same canonical gripper polygons."""
        np.testing.assert_array_equal(gripper_polygons(), CV_UTIL.get_gripper_canonical_polygon())

    def test_random_uint8_images(self):
        """Identical output on random uint8 images of several sizes."""
        rng = np.random.default_rng(0)
        for height, width in SIZES:
            image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            with self.subTest(size=(height, width)):
                np.testing.assert_array_equal(apply_gripper_mask(image), umi_mask(image))

    def test_float_images(self):
        """Identical output on float images in [0, 1] (deploy may pass either)."""
        rng = np.random.default_rng(1)
        image = rng.random((224, 224, 3)).astype(np.float32)
        np.testing.assert_array_equal(apply_gripper_mask(image), umi_mask(image))


class TestImageMask(unittest.TestCase):
    """Behaviour that does not need the UMI repo."""

    def test_region_at_224(self):
        """At 224x224: 10741 pixels black (21%), 11076 with the anti-aliased edge; lower half."""
        region = gripper_mask_region(224, 224)
        self.assertEqual(int(region.sum()), 11076)
        black = apply_gripper_mask(np.full((224, 224, 3), 255, dtype=np.uint8))[..., 0] == 0
        self.assertEqual(int(black.sum()), 10741)
        rows = np.nonzero(region.any(axis=1))[0]
        self.assertGreater(rows.min(), 224 // 2)
        self.assertEqual(rows.max(), 223)

    def test_masked_pixels_are_black(self):
        """Inside the polygons (away from the anti-aliased edge) every channel is 0."""
        image = np.full((224, 224, 3), 200, dtype=np.uint8)
        masked = apply_gripper_mask(image)
        self.assertTrue(np.all(masked[-1, :20] == 0))
        self.assertTrue(np.all(masked[-1, -20:] == 0))
        self.assertTrue(np.all(masked[:100] == 200))

    def test_copy_by_default(self):
        """The input is unchanged unless inplace=True."""
        image = np.full((64, 64, 3), 255, dtype=np.uint8)
        masked = apply_gripper_mask(image)
        self.assertTrue(np.all(image == 255))
        self.assertLess(int(masked.min()), 255)
        same = apply_gripper_mask(image, inplace=True)
        self.assertIs(same, image)
        np.testing.assert_array_equal(image, masked)

    def test_rejects_non_rgb(self):
        """Only (H, W, 3) images."""
        with self.assertRaises(ValueError):
            apply_gripper_mask(np.zeros((3, 32, 32), dtype=np.uint8))
        with self.assertRaises(ValueError):
            apply_gripper_mask(np.zeros((32, 32), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
