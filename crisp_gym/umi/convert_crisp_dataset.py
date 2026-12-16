r"""Convert a crisp_gym "teleop-umi" recording into the absolute UMI schema used for training.

Teleop-umi data is recorded with ``record_gopro.py`` and ``gopro_panda_follower.yaml``: a GoPro on
the Franka gripper, teleoperated through the regular crisp pipeline. The result has the same
layout as FastUMI's ``convert_zarr_to_lerobot.py`` output, so ``crisp_gym.umi.train`` treats both
the same way and the two can be merged for co-training (docs/umi-lerobot.md, D8):

- ``observation.state`` (7): UMI TCP pose in the robot base frame
  ``[x, y, z, rx, ry, rz]`` (axis-angle) + ``gripper_width_normalized`` (1 = open).
  The TCP is ``T_ee @ X`` with ``X`` the end-effector -> UMI TCP transform (0.09 m along z).
- ``action`` (7): ``observation.state`` of the next frame (the last frame repeats itself), as
  FastUMI's converter does. The recorded crisp action (relative deltas, binary gripper) is dropped.
- ``observation.images.front``: the chosen camera, center-cropped to a square and resized
  (INTER_AREA) to ``image_size``, like FastUMI's 1920x1080 -> 224x224 transform. Then, unless
  ``--no-gripper-mask``, the gripper region is blacked out with UMI's mask, as
  ``mask_and_reencode_fastumi_zarr.py`` does to FastUMI data (:mod:`crisp_gym.umi.image_mask`).

The gripper must be recorded with ``gripper_mode: absolute_continuous`` (``observation.state.gripper``
is then the measured width in metres). Usage::

    pixi run -e jazzy-lerobot python -m crisp_gym.umi.convert_crisp_dataset \
        --src-repo-id <user>/<teleop_umi_dataset> --dst-repo-id <user>/<name>_umi_schema
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from crisp_gym.umi import pose_repr
from crisp_gym.umi.deploy import DEFAULT_EE_TO_TCP_RPY_DEG, DEFAULT_EE_TO_TCP_XYZ
from crisp_gym.umi.gripper import UMI_GRIPPER_MAX_WIDTH
from crisp_gym.umi.image_mask import apply_gripper_mask
from crisp_gym.umi.relative_features import SOURCE_STATE_NAMES

if TYPE_CHECKING:
    from lerobot.datasets import LeRobotDataset

logger = logging.getLogger(__name__)

CARTESIAN_KEY = "observation.state.cartesian"
GRIPPER_KEY = "observation.state.gripper"
IMAGE_PREFIX = "observation.images."
OUTPUT_IMAGE_KEY = "observation.images.front"
UMI_FPS = 20
ORIENTATIONS = ("euler", "angle_axis", "quaternion")


@dataclass
class ConvertConfig:
    """Conversion parameters (all have defaults matching the UMI deploy setup)."""

    camera: str | None = None
    """Source camera name (``observation.images.<camera>``); default: the only camera."""

    image_size: int = 224
    """Output image side length."""

    gripper_max_width: float = UMI_GRIPPER_MAX_WIDTH
    """Width [m] that maps to ``gripper_width_normalized = 1``."""

    ee_to_tcp_xyz: tuple[float, float, float] = DEFAULT_EE_TO_TCP_XYZ
    ee_to_tcp_rpy_deg: tuple[float, float, float] = DEFAULT_EE_TO_TCP_RPY_DEG

    orientation: str | None = None
    """``euler``, ``angle_axis`` or ``quaternion``; default: from ``meta/crisp_meta.json``."""

    use_videos: bool = True
    """Store images as video (as FastUMI's converter does); False stores PNG frames."""

    gripper_mask: bool = True
    """Black out the gripper region after resizing, like ``mask_and_reencode_fastumi_zarr.py``."""

    extra: dict[str, Any] = field(default_factory=dict)
    """Free-form notes written to ``meta/umi_conversion.json``."""


def _enum_suffix(value: str) -> str:
    """``"OrientationRepresentation.EULER"`` -> ``"euler"``."""
    return str(value).rsplit(".", 1)[-1].lower()


def read_crisp_meta(root: Path) -> dict:
    """``meta/crisp_meta.json`` of a crisp recording ({} if absent)."""
    path = Path(root) / "meta" / "crisp_meta.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def resolve_settings(crisp_meta: dict, config: ConvertConfig) -> tuple[str, str]:
    """Orientation representation and gripper mode of the recording.

    Raises:
        ValueError: If the gripper was not recorded as a continuous width, or the orientation is
            unknown.
    """
    env_config = crisp_meta.get("env_config", {})
    orientation = config.orientation or _enum_suffix(
        env_config.get("orientation_representation", "euler")
    )
    if orientation not in ORIENTATIONS:
        raise ValueError(f"unknown orientation representation '{orientation}'")
    gripper_mode = _enum_suffix(env_config.get("gripper_mode", "unknown"))
    if gripper_mode != "absolute_continuous":
        raise ValueError(
            f"gripper_mode is '{gripper_mode}': observation.state.gripper is then the open/closed "
            "status, not a width. Record teleop-umi data with gripper_mode: absolute_continuous "
            "(gopro_panda_follower.yaml)."
        )
    if orientation == "angle_axis":
        logger.warning(
            "angle_axis recordings may contain rotation vectors negated by crisp_gym's sign check, "
            "which is a different rotation far from 180 degrees. Prefer euler recordings."
        )
    return orientation, gripper_mode


def cartesian_to_mats(cartesian: np.ndarray, orientation: str) -> np.ndarray:
    """Crisp ``observation.state.cartesian`` (N, 6|7) -> end-effector poses (N, 4, 4)."""
    cartesian = np.asarray(cartesian, dtype=np.float64)
    mats = np.zeros(cartesian.shape[:-1] + (4, 4))
    mats[..., 3, 3] = 1.0
    mats[..., :3, 3] = cartesian[..., :3]
    if orientation == "euler":
        mats[..., :3, :3] = pose_repr.euler_xyz_to_mat(cartesian[..., 3:6])
    elif orientation == "angle_axis":
        mats[..., :3, :3] = pose_repr.rotvec_to_mat(cartesian[..., 3:6])
    else:
        mats[..., :3, :3] = pose_repr.quat_xyzw_to_mat(cartesian[..., 3:7])
    return mats


def crisp_to_umi_state(
    cartesian: np.ndarray,
    gripper_width: np.ndarray,
    orientation: str,
    config: ConvertConfig,
) -> np.ndarray:
    """Per-frame crisp observations -> absolute UMI schema (N, 7), float32."""
    ee_to_tcp = pose_repr.make_transform(config.ee_to_tcp_xyz, config.ee_to_tcp_rpy_deg)
    tcp = cartesian_to_mats(cartesian, orientation) @ ee_to_tcp
    width = np.clip(np.asarray(gripper_width, dtype=np.float64) / config.gripper_max_width, 0, 1)
    return np.concatenate([pose_repr.mat_to_pose(tcp), width[:, None]], axis=-1).astype(np.float32)


def next_state_action(state: np.ndarray, episode_index: np.ndarray) -> np.ndarray:
    """``action[t] = state[t+1]`` within each episode; the last frame keeps its own state."""
    action = state.copy()
    same_episode = episode_index[1:] == episode_index[:-1]
    action[:-1][same_episode] = state[1:][same_episode]
    return action


def square_resize(image: np.ndarray, size: int) -> np.ndarray:
    """Center-crop an (H, W, 3) image to a square and resize it to (size, size) with INTER_AREA."""
    import cv2

    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    crop = np.ascontiguousarray(image[top : top + side, left : left + side])
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def to_hwc_uint8(image: Any) -> np.ndarray:
    """A LeRobot image (CHW tensor, uint8 or float in [0, 1]) -> HWC uint8 numpy."""
    array = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(np.round(array * 255.0), 0, 255).astype(np.uint8)
    return array


def output_image(image: Any, size: int, gripper_mask: bool) -> np.ndarray:
    """Source frame -> training frame: square crop, resize, then UMI's gripper mask (optional).

    The mask is drawn on the resized image, as ``mask_and_reencode_fastumi_zarr.py`` does on the
    224x224 FastUMI frames and ``eval_real.py`` on the resized live frames.
    """
    resized = square_resize(to_hwc_uint8(image), size)
    return apply_gripper_mask(resized, inplace=True) if gripper_mask else resized


def _vector_column(table: Any, key: str) -> np.ndarray:
    """A numeric column of a pyarrow table as (N, D); shape-(1,) features may be scalars."""
    values = table.column(key).to_numpy(zero_copy_only=False)
    return np.stack(values).reshape(len(values), -1).astype(np.float64)


def pick_camera(features: dict, camera: str | None) -> str:
    """The source image key."""
    keys = [k for k in features if k.startswith(IMAGE_PREFIX)]
    if camera is not None:
        key = IMAGE_PREFIX + camera
        if key not in keys:
            raise ValueError(f"camera '{camera}' not in the dataset; available: {keys}")
        return key
    if len(keys) != 1:
        raise ValueError(f"pass --camera, the dataset has {len(keys)} cameras: {keys}")
    return keys[0]


def convert(
    source: LeRobotDataset,
    dst_repo_id: str,
    dst_root: Path | None,
    config: ConvertConfig,
    crisp_meta: dict | None = None,
) -> LeRobotDataset:
    """Write the converted dataset and return it (finalized).

    Args:
        source: The crisp recording, loaded with ``return_uint8=True``.
        dst_repo_id: Repo id of the new dataset.
        dst_root: Local directory of the new dataset (default: the LeRobot cache).
        config: Conversion parameters.
        crisp_meta: Contents of the recording's ``meta/crisp_meta.json``.
    """
    from lerobot.datasets import LeRobotDataset

    crisp_meta = crisp_meta if crisp_meta is not None else read_crisp_meta(source.root)
    orientation, gripper_mode = resolve_settings(crisp_meta, config)
    for key in (CARTESIAN_KEY, GRIPPER_KEY):
        if key not in source.features:
            raise ValueError(f"{key} not in the dataset; is this a crisp_gym cartesian recording?")
    image_key = pick_camera(source.features, config.camera)
    if source.fps != UMI_FPS:
        logger.warning(
            "The recording is %s fps; FastUMI data is %d fps. Co-training needs the same rate, "
            "and the policy must be deployed at the training rate.",
            source.fps,
            UMI_FPS,
        )

    table = source.hf_dataset.data
    cartesian = _vector_column(table, CARTESIAN_KEY)
    gripper = _vector_column(table, GRIPPER_KEY)[:, 0]
    episode_index = table.column("episode_index").to_numpy()
    state = crisp_to_umi_state(cartesian, gripper, orientation, config)
    action = next_state_action(state, episode_index)

    vector = {"dtype": "float32", "shape": (7,), "names": list(SOURCE_STATE_NAMES)}
    size = config.image_size
    features = {
        "observation.state": dict(vector),
        "action": dict(vector),
        OUTPUT_IMAGE_KEY: {
            "dtype": "video" if config.use_videos else "image",
            "shape": (size, size, 3),
            "names": ["height", "width", "channels"],
        },
    }
    target = LeRobotDataset.create(
        repo_id=dst_repo_id,
        fps=source.fps,
        features=features,
        root=dst_root,
        robot_type=source.meta.robot_type,
        use_videos=config.use_videos,
    )
    current_episode = None
    for i in range(len(source)):
        if current_episode is not None and episode_index[i] != current_episode:
            target.save_episode()
        current_episode = episode_index[i]
        item = source[i]
        target.add_frame(
            {
                "observation.state": state[i],
                "action": action[i],
                OUTPUT_IMAGE_KEY: output_image(item[image_key], size, config.gripper_mask),
                "task": item["task"],
            }
        )
    if current_episode is not None:
        target.save_episode()
    target.finalize()

    notes = {
        "source_repo_id": source.repo_id,
        "source_camera": image_key,
        "orientation_representation": orientation,
        "gripper_mode": gripper_mode,
        "config": {k: v for k, v in asdict(config).items() if k != "extra"},
        **config.extra,
    }
    (Path(target.root) / "meta" / "umi_conversion.json").write_text(json.dumps(notes, indent=2))
    logger.info("Wrote %s: %d episodes, %d frames", target.root, target.num_episodes, len(target))
    return target


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src-repo-id", required=True)
    parser.add_argument("--src-root", default=None, help="Local source dataset directory")
    parser.add_argument("--dst-repo-id", required=True)
    parser.add_argument(
        "--dst-root", default=None, help="Output directory (default: LeRobot cache)"
    )
    parser.add_argument("--camera", default=None, help="Source camera name, e.g. gopro")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--gripper-max-width", type=float, default=UMI_GRIPPER_MAX_WIDTH)
    parser.add_argument("--ee-to-tcp-xyz", type=float, nargs=3, default=DEFAULT_EE_TO_TCP_XYZ)
    parser.add_argument(
        "--ee-to-tcp-rpy-deg", type=float, nargs=3, default=DEFAULT_EE_TO_TCP_RPY_DEG
    )
    parser.add_argument("--orientation", choices=ORIENTATIONS, default=None)
    parser.add_argument("--no-videos", action="store_true", help="Store PNG frames instead")
    parser.add_argument(
        "--no-gripper-mask",
        action="store_true",
        help="Keep the gripper visible (default: mask it like UMI's training data)",
    )
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from lerobot.datasets import LeRobotDataset

    source = LeRobotDataset(args.src_repo_id, root=args.src_root, return_uint8=True)
    config = ConvertConfig(
        camera=args.camera,
        image_size=args.image_size,
        gripper_max_width=args.gripper_max_width,
        ee_to_tcp_xyz=tuple(args.ee_to_tcp_xyz),
        ee_to_tcp_rpy_deg=tuple(args.ee_to_tcp_rpy_deg),
        orientation=args.orientation,
        use_videos=not args.no_videos,
        gripper_mask=not args.no_gripper_mask,
    )
    target = convert(
        source,
        args.dst_repo_id,
        Path(args.dst_root) if args.dst_root else None,
        config,
        read_crisp_meta(source.root),
    )
    if args.push_to_hub:
        target.push_to_hub()


if __name__ == "__main__":
    main()
