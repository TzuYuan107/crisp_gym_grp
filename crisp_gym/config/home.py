"""Contains some home configurations."""
# TODO: make the configs robot specific

from enum import Enum

home_close_to_table = [
    -1.73960110e-02,
    9.55319758e-02,
    8.09703053e-04,
    -1.94272034e00,
    -4.01435784e-03,
    2.06584183e00,
    7.97426445e-01,
]

home_front_up = [
    -0.02312892,
    -0.10664185,
    -0.0195703,
    -1.75644521,
    -0.00732298,
    1.68992915,
    0.8040582,
]

# Touch-table home used to record IanHHH698/ian_telop_helloworld_v2. That dataset was recorded
# with crisp_gym_ITR (crisp_gym_version 4.2.0 in its crisp_meta.json), whose TOUCH_TABLE is this
# pose, not this repo's TOUCH_TABLE below. Policies trained on it should start here
# (--home-config TOUCH_TABLE_V1); see docs/lerobot-v0.7.0.md. joint[6] is 0.80 instead of 0.785
# so the settled pose lands inside the dataset's narrow joint[6] range (0.788-0.828).
home_touch_table_v1 = [
    0.0,
    0.066,
    0.04,
    -2.9,
    0.0,
    2.9,
    0.80,
]

home_touch_table = [
    0.14719012847541557,
    0.06743427233534763,
    -0.14547530311439652,
    -2.980726624059626,
    0.176014767534203,
    3.0308150702052647,
    0.6691470556495721,
]

home_gopro = [
    1.7285,
    0.4966,
    -0.1122,
    -2.5958,
    -1.5106,
    1.6474,
    0.743,
]

# Home poses of the UMI real-robot evaluation (universal_manipulation_interface/eval_real.sh,
# --home_joints). Both are kept; crisp_gym/scripts/deploy_umi.sh chooses one with HOME_CONFIG
# (docs/umi-lerobot.md, D19).
# UMI_EVAL: the November 2026 evals (combined and v1 teapot checkpoints).
home_umi_eval = [
    1.4947,
    0.2323,
    0.2581,
    -2.5552,
    -1.3159,
    1.4375,
    0.4515,
]

# UMI_EVAL_20261216: the eval of 2026-12-16 (eval_ian_pick_teapot_v1_umi_20261216). Default of
# deploy_umi.sh (user decision, 2026-12-17). Its UMI TCP is about 12 cm and 8 degrees away from
# UMI_EVAL's.
home_umi_eval_20261216 = [
    1.6669,
    0.5065,
    0.2236,
    -2.3537,
    -1.3439,
    1.4323,
    0.5338,
]


home_panda = [
    0.0,
    -0.785,
    0.0,
    -2.355,
    0.0,
    1.57,
    0.785,
]


class HomeConfig(Enum):
    """Enum for different home configurations."""

    CLOSE_TO_TABLE = home_close_to_table
    TOUCH_TABLE = home_touch_table
    TOUCH_TABLE_V1 = home_touch_table_v1
    FRONT_UP = home_front_up
    PANDA = home_panda
    GOPRO = home_gopro
    UMI_EVAL = home_umi_eval
    UMI_EVAL_20261216 = home_umi_eval_20261216

    def randomize(self, noise: float = 0.01) -> list:
        """Randomize the home configuration."""
        import numpy as np

        return (
            np.array(self.value) + np.random.uniform(-noise, noise, size=len(self.value))
        ).tolist()


# Key in a recording's meta/crisp_meta.json that names the home pose its episodes start from,
# written by record_gopro.py and record_lerobot_format_leader_follower.py (--home-config). The
# joints are stored too, because a pose can change under the same name (TOUCH_TABLE did, see
# TOUCH_TABLE_V1 above). The deploy-time metadata checks skip this key: the env does not know the
# home pose, the deploy script chooses it per run (docs/umi-lerobot.md, D26).
HOME_CONFIG_META_KEY = "home_config"


def home_config_metadata(name: str, noise: float = 0.0) -> dict:
    """Entry for ``meta/crisp_meta.json``: the ``HomeConfig`` pose the episodes start from.

    Args:
        name: Name of a ``HomeConfig`` member, as passed to ``--home-config``.
        noise: The ``--home-config-noise`` that randomizes the pose at every homing.

    Returns:
        ``{"name": name, "joints": [...], "noise": noise}``.

    Raises:
        KeyError: If ``name`` is not a ``HomeConfig`` member.
    """
    joints = [float(joint) for joint in HomeConfig[name].value]
    return {"name": name, "joints": joints, "noise": float(noise)}
