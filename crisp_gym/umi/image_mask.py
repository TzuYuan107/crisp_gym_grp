"""UMI's gripper mask: black out the region of the camera image where the gripper is.

UMI trains on masked images and masks live images the same way at deploy:

- training data: ``universal_manipulation_interface/scripts/mask_and_reencode_fastumi_zarr.py``
  masks every 224x224 frame of a FastUMI zarr;
- deploy: ``eval_real.py`` without ``-ngm`` masks every live frame after resizing it to 224x224
  (``umi/real_world/bimanual_umi_env.py``).

Both call ``umi.common.cv_util.draw_predefined_mask(img, color=(0, 0, 0), mirror=False,
gripper=True, finger=False, use_aa=True)``. :func:`apply_gripper_mask` is a copy of exactly that
call: the two gripper polygons (left and mirrored right), drawn anti-aliased in black. The polygon
coordinates are relative to the image height and centred horizontally, so the mask depends on the
image size; apply it at the size the policy sees (224x224), as UMI does.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Left gripper polygon in pixels (x, y) of UMI's reference GoPro frame, from
# umi.common.cv_util.get_gripper_canonical_polygon. The right polygon is its mirror image.
GRIPPER_POLYGON_PX = (
    (1352, 1730),
    (1100, 1700),
    (650, 1500),
    (0, 1350),
    (0, 2028),
    (1352, 2704),
)
REFERENCE_RESOLUTION = (2028, 2704)
"""(height, width) of the frame :data:`GRIPPER_POLYGON_PX` was drawn on."""

MASK_COLOR = (0, 0, 0)


def _pixel_to_canonical(pts: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    """Pixels (x, y) -> coordinates relative to the image height, origin at the image centre."""
    return (np.asarray(pts) - np.array(resolution[::-1]) * 0.5) / resolution[0]


def _canonical_to_pixel(coords: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`_pixel_to_canonical` for an image of shape (height, width)."""
    return np.asarray(coords) * image_shape[0] + np.array(image_shape[::-1]) * 0.5


def gripper_polygons() -> np.ndarray:
    """The left and right gripper polygons in canonical coordinates, shape (2, 6, 2)."""
    left = _pixel_to_canonical(GRIPPER_POLYGON_PX, REFERENCE_RESOLUTION)
    right = left.copy()
    right[:, 0] *= -1
    return np.stack([left, right])


@lru_cache(maxsize=8)
def _pixel_polygons(height: int, width: int) -> tuple[np.ndarray, ...]:
    """The polygons in integer pixel coordinates of an image of the given size."""
    return tuple(
        np.round(_canonical_to_pixel(coords, (height, width))).astype(np.int32)
        for coords in gripper_polygons()
    )


def apply_gripper_mask(image: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Black out the gripper region, as UMI's ``draw_predefined_mask`` (gripper only, AA).

    Args:
        image: (H, W, 3) image, uint8 or float.
        inplace: Draw into ``image`` itself (it must be C-contiguous and writable). By default a
            masked copy is returned and ``image`` is left unchanged.

    Returns:
        The masked image.
    """
    import cv2

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got shape {image.shape}")
    out = image if inplace else np.ascontiguousarray(image).copy()
    for pts in _pixel_polygons(out.shape[0], out.shape[1]):
        cv2.fillPoly(out, [pts], color=MASK_COLOR, lineType=cv2.LINE_AA)
    return out


def gripper_mask_region(height: int, width: int) -> np.ndarray:
    """Boolean (H, W) map of the pixels the mask changes (including anti-aliased edges)."""
    white = np.full((height, width, 3), 255, dtype=np.uint8)
    return apply_gripper_mask(white, inplace=True)[..., 0] < 255
