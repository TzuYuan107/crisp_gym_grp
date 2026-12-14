"""Rigid-body pose helpers for the UMI relative-pose representation (numpy only).

Conventions follow the UMI code base (``umi/common/pose_util.py`` and
``diffusion_policy/common/pose_repr_util.py``) so that features computed here match what
UMI's ``UmiDataset`` produces:

- A *pose* is a 6-vector ``[x, y, z, rx, ry, rz]`` with the rotation as an axis-angle vector.
- A *pose matrix* is a 4x4 homogeneous transform.
- The 6D rotation ("rot6d") is the first two **rows** of the rotation matrix, flattened
  (``mat[..., :2, :]``); the inverse uses Gram-Schmidt on those rows.
- "Relative" means ``inv(T_base) @ T``: the pose expressed in the frame of the base pose.

Only numpy is used, because this module also runs in the training container, which does not
ship scipy. All functions accept arbitrary leading batch dimensions.
"""

from __future__ import annotations

import numpy as np

_SMALL_ANGLE = 1e-6


def _as_float(array: np.ndarray) -> np.ndarray:
    """Return a floating-point array (float64 unless the input already is a float type)."""
    array = np.asarray(array)
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float64)
    return array


def rotvec_to_mat(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors (..., 3) to rotation matrices (..., 3, 3) (Rodrigues)."""
    rotvec = _as_float(rotvec)
    theta = np.linalg.norm(rotvec, axis=-1)[..., None, None]
    x, y, z = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    zeros = np.zeros_like(x)
    k = np.stack(
        [
            np.stack([zeros, -z, y], axis=-1),
            np.stack([z, zeros, -x], axis=-1),
            np.stack([-y, x, zeros], axis=-1),
        ],
        axis=-2,
    )  # skew(rotvec), not normalized
    small = theta < _SMALL_ANGLE
    safe_theta = np.where(small, 1.0, theta)
    # sin(t)/t and (1-cos(t))/t^2, with Taylor expansions near zero.
    a = np.where(small, 1.0 - theta**2 / 6.0, np.sin(safe_theta) / safe_theta)
    b = np.where(small, 0.5 - theta**2 / 24.0, (1.0 - np.cos(safe_theta)) / safe_theta**2)
    eye = np.broadcast_to(np.eye(3, dtype=rotvec.dtype), k.shape)
    return eye + a * k + b * (k @ k)


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to unit quaternions (..., 4) as ``[x, y, z, w]``.

    Uses the numerically stable branch selection of Shepperd's method; the returned quaternion
    has ``w >= 0``.
    """
    mat = _as_float(mat)
    m00, m11, m22 = mat[..., 0, 0], mat[..., 1, 1], mat[..., 2, 2]
    trace = m00 + m11 + m22
    # Candidate (unnormalized) quaternions, one per branch, each well-conditioned in its branch.
    cands = np.stack(
        [
            np.stack(
                [
                    1.0 + m00 - m11 - m22,
                    mat[..., 0, 1] + mat[..., 1, 0],
                    mat[..., 0, 2] + mat[..., 2, 0],
                    mat[..., 2, 1] - mat[..., 1, 2],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    mat[..., 0, 1] + mat[..., 1, 0],
                    1.0 - m00 + m11 - m22,
                    mat[..., 1, 2] + mat[..., 2, 1],
                    mat[..., 0, 2] - mat[..., 2, 0],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    mat[..., 0, 2] + mat[..., 2, 0],
                    mat[..., 1, 2] + mat[..., 2, 1],
                    1.0 - m00 - m11 + m22,
                    mat[..., 1, 0] - mat[..., 0, 1],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    mat[..., 2, 1] - mat[..., 1, 2],
                    mat[..., 0, 2] - mat[..., 2, 0],
                    mat[..., 1, 0] - mat[..., 0, 1],
                    1.0 + trace,
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )  # (..., 4 candidates, 4)
    choice = np.argmax(np.stack([m00, m11, m22, trace], axis=-1), axis=-1)
    quat = np.take_along_axis(cands, choice[..., None, None], axis=-2)[..., 0, :]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return np.where(quat[..., 3:4] < 0, -quat, quat)


def mat_to_rotvec(mat: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to axis-angle vectors (..., 3), angle in [0, pi]."""
    quat = mat_to_quat(mat)
    xyz, w = quat[..., :3], quat[..., 3]
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, w)
    small = sin_half < _SMALL_ANGLE
    scale = np.where(small, 2.0 / np.where(w == 0, 1.0, w), angle / np.where(small, 1.0, sin_half))
    return xyz * scale[..., None]


def pose_to_mat(pose: np.ndarray) -> np.ndarray:
    """Convert poses (..., 6) ``[pos, axis-angle]`` to 4x4 matrices (..., 4, 4)."""
    pose = _as_float(pose)
    out = np.zeros(pose.shape[:-1] + (4, 4), dtype=pose.dtype)
    out[..., :3, :3] = rotvec_to_mat(pose[..., 3:6])
    out[..., :3, 3] = pose[..., :3]
    out[..., 3, 3] = 1.0
    return out


def mat_to_pose(mat: np.ndarray) -> np.ndarray:
    """Convert 4x4 matrices (..., 4, 4) to poses (..., 6) ``[pos, axis-angle]``."""
    mat = _as_float(mat)
    return np.concatenate([mat[..., :3, 3], mat_to_rotvec(mat[..., :3, :3])], axis=-1)


def invert_transform(mat: np.ndarray) -> np.ndarray:
    """Invert rigid transforms (..., 4, 4) exactly (``R^T``, ``-R^T p``)."""
    mat = _as_float(mat)
    rot_t = np.swapaxes(mat[..., :3, :3], -1, -2)
    out = np.zeros_like(mat)
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -(rot_t @ mat[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def relative_to(base: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """Express ``mats`` in the frame of ``base``: ``inv(base) @ mats`` (UMI ``"relative"``).

    Args:
        base: Base transforms (..., 4, 4).
        mats: Transforms (..., 4, 4); broadcast against ``base``.

    Returns:
        ``inv(base) @ mats``.
    """
    return invert_transform(base) @ _as_float(mats)


def mat_to_rot6d(rot: np.ndarray) -> np.ndarray:
    """First two rows of rotation matrices (..., 3, 3), flattened to (..., 6) (UMI convention)."""
    rot = _as_float(rot)
    return rot[..., :2, :].reshape(rot.shape[:-2] + (6,)).copy()


def _normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, eps)


def rot6d_to_mat(d6: np.ndarray) -> np.ndarray:
    """Inverse of :func:`mat_to_rot6d` with Gram-Schmidt, so any 6-vector gives a valid rotation."""
    d6 = _as_float(d6)
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = _normalize(a1)
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-2)


def mat_to_pose9d(mat: np.ndarray) -> np.ndarray:
    """Convert 4x4 matrices (..., 4, 4) to ``[pos(3), rot6d(6)]`` (..., 9)."""
    mat = _as_float(mat)
    return np.concatenate([mat[..., :3, 3], mat_to_rot6d(mat[..., :3, :3])], axis=-1)


def pose9d_to_mat(pose9d: np.ndarray) -> np.ndarray:
    """Convert ``[pos(3), rot6d(6)]`` (..., 9) to 4x4 matrices (..., 4, 4)."""
    pose9d = _as_float(pose9d)
    out = np.zeros(pose9d.shape[:-1] + (4, 4), dtype=pose9d.dtype)
    out[..., :3, :3] = rot6d_to_mat(pose9d[..., 3:9])
    out[..., :3, 3] = pose9d[..., :3]
    out[..., 3, 3] = 1.0
    return out


def quat_xyzw_to_mat(quat: np.ndarray) -> np.ndarray:
    """Convert unit quaternions (..., 4) in scipy order ``[x, y, z, w]`` to matrices (..., 3, 3)."""
    quat = _as_float(quat)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def euler_xyz_to_mat(euler: np.ndarray) -> np.ndarray:
    """Convert extrinsic ``xyz`` Euler angles (..., 3) to rotation matrices (..., 3, 3).

    Same convention as scipy's ``Rotation.from_euler("xyz", ...)``, which crisp_py uses for
    ``OrientationRepresentation.EULER`` (``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``).
    """
    euler = _as_float(euler)
    zeros = np.zeros_like(euler[..., 0])
    ones = np.ones_like(zeros)

    def axis_rot(angle: np.ndarray, axis: int) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        if axis == 0:
            rows = [[ones, zeros, zeros], [zeros, c, -s], [zeros, s, c]]
        elif axis == 1:
            rows = [[c, zeros, s], [zeros, ones, zeros], [-s, zeros, c]]
        else:
            rows = [[c, -s, zeros], [s, c, zeros], [zeros, zeros, ones]]
        return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)

    return axis_rot(euler[..., 2], 2) @ axis_rot(euler[..., 1], 1) @ axis_rot(euler[..., 0], 0)


def make_transform(
    xyz: np.ndarray | list[float] | tuple[float, ...] = (0.0, 0.0, 0.0),
    rpy_deg: np.ndarray | list[float] | tuple[float, ...] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build a 4x4 transform from a translation and extrinsic ``xyz`` Euler angles in degrees."""
    out = np.eye(4)
    out[:3, :3] = euler_xyz_to_mat(np.deg2rad(np.asarray(rpy_deg, dtype=np.float64)))
    out[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return out
