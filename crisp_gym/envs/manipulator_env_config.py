"""General manipulator environment configs."""

import logging
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import yaml
from crisp_py.camera.camera_config import CameraConfig
from crisp_py.gripper.gripper import GripperConfig
from crisp_py.robot.robot_config import FrankaConfig, PandaConfig, RobotConfig, make_robot_config
from crisp_py.sensors.sensor_config import SensorConfig
from crisp_py.utils.geometry import OrientationRepresentation

from crisp_gym.config.path import CRISP_CONFIG_PATH, find_config, list_configs_in_folder
from crisp_gym.util.gripper_mode import GripperMode


class ObservationKeys:
    """Standardized keys for observations in manipulator environments."""

    STATE_OBS = "observation.state"

    GRIPPER_OBS = STATE_OBS + ".gripper"
    JOINT_OBS = STATE_OBS + ".joints"
    CARTESIAN_OBS = STATE_OBS + ".cartesian"
    TARGET_OBS = STATE_OBS + ".target"
    SENSOR_OBS = STATE_OBS + ".sensors"

    IMAGE_OBS = "observation.images"


ALLOWED_STATE_OBS_KEYS = {
    ObservationKeys.GRIPPER_OBS,
    ObservationKeys.JOINT_OBS,
    ObservationKeys.CARTESIAN_OBS,
    ObservationKeys.TARGET_OBS,
    ObservationKeys.SENSOR_OBS,
}


@dataclass(kw_only=True)
class ManipulatorEnvConfig(ABC):
    """Manipulator Gym Environment Configuration.

    This class serves as a base configuration for manipulator environments.
    It includes parameters for control frequency, robot configuration,
    gripper configuration, camera configurations, and control parameters.

    Attributes:
        control_frequency (float): Loop rate in Hz. The record and deploy scripts set it from
            their ``--fps`` (``make_env(..., control_frequency=args.fps)``), so env YAML files
            leave it out; the default only applies to code that builds an env without a rate.
            With ``block=False`` it paces nothing: it labels the recorded videos, is compared
            with the training rate by the UMI policy and gives VLSA its first time step.
        robot_config (RobotConfig): Configuration for the robot.
        gripper_config (GripperConfig | None): Configuration for the gripper, if applicable.
        camera_configs (List[CameraConfig]): List of camera configurations.
        cartesian_control_param_config (Path | None): Path to the Cartesian control parameters configuration file.
        joint_control_param_config (Path | None): Path to the joint control parameters configuration file.
        gripper_threshold (float): Threshold for gripper actions.
        gripper_enabled (bool): Whether the gripper is enabled.
        max_episode_steps (int | None): Maximum number of steps per episode, if applicable.
    """

    # Set from --fps by the record and deploy scripts; env YAML files leave it out.
    # See the docstring above and docs/lerobot-v0.7.0.md ("control_frequency comes from --fps").
    control_frequency: float = 30.0

    # === Core Configurations ===
    robot_config: RobotConfig
    gripper_config: GripperConfig | None
    camera_configs: List[CameraConfig]

    cartesian_control_param_config: Path | None
    joint_control_param_config: Path | None

    sensor_configs: List[SensorConfig] = field(default_factory=lambda: [])

    # Gripper specific configurations
    gripper_mode: GripperMode | str = GripperMode.ABSOLUTE_BINARY
    gripper_threshold: float = 0.1

    gripper_enabled: bool | None = None  # Deprecated, use gripper_mode instead
    gripper_continuous_control: bool | None = None  # Deprecated, use gripper_mode instead

    # Orientation representation
    orientation_representation: OrientationRepresentation = OrientationRepresentation.EULER

    use_relative_actions: bool = True

    # Safety limits
    min_x: None | float = None
    min_y: None | float = None
    min_z: None | float = 0.0  # e.g., table height
    max_x: None | float = None
    max_y: None | float = None
    max_z: None | float = None

    max_episode_steps: int | None = None  # FIXME: This is not used. Remove?

    # Observation configuration (camera and sensor observations are always included if configured)
    observations_to_include_to_state: List[str] = field(
        default_factory=lambda: [
            ObservationKeys.CARTESIAN_OBS,
            ObservationKeys.JOINT_OBS,
            ObservationKeys.GRIPPER_OBS,
            ObservationKeys.TARGET_OBS,
        ]
    )

    def __post_init__(self):
        """Post-initialization checks."""
        if self.gripper_enabled is not None:
            logging.warning(
                "Deprecated: 'gripper_enabled' is deprecated, use 'gripper_mode' instead to set the control mode."
            )
        if self.gripper_continuous_control is not None:
            logging.warning(
                "Deprecated: 'gripper_continuous_control' is deprecated, use 'gripper_mode' instead to set the control mode."
            )

        if isinstance(self.gripper_mode, str):
            self.gripper_mode = GripperMode(self.gripper_mode)

        if (
            self.cartesian_control_param_config is not None
            and not self.cartesian_control_param_config.exists()
        ):
            raise FileNotFoundError(
                f"Cartesian control param config file not found: {self.cartesian_control_param_config}"
            )

        if (
            self.joint_control_param_config is not None
            and not self.joint_control_param_config.exists()
        ):
            raise FileNotFoundError(
                f"Joint control param config file not found: {self.joint_control_param_config}"
            )

        # Validate that the orientation representation is supported
        if isinstance(self.orientation_representation, str):
            self.orientation_representation = OrientationRepresentation(
                self.orientation_representation
            )

        supported_representations = [
            OrientationRepresentation.EULER,
            OrientationRepresentation.QUATERNION,
            OrientationRepresentation.ANGLE_AXIS,
        ]
        if self.orientation_representation not in supported_representations:
            raise ValueError(
                f"Unsupported orientation representation: {self.orientation_representation}. "
                f"Supported: {supported_representations}"
            )

        self.safety_box = {
            "lower": np.array(
                [
                    self.min_x or -float("inf"),
                    self.min_y or -float("inf"),
                    self.min_z or -float("inf"),
                ]
            ),
            "upper": np.array(
                [
                    self.max_x or float("inf"),
                    self.max_y or float("inf"),
                    self.max_z or float("inf"),
                ]
            ),
        }

    def get_metadata(self) -> dict:
        """Get metadata about the environment configuration.

        Returns:
            dict: Metadata dictionary containing control frequency, robot type, gripper type, and camera names.
        """
        return {
            "robot_config": self.robot_config.__dict__,
            "gripper_config": self.gripper_config.__dict__ if self.gripper_config else "None",
            "camera_config": [camera.__dict__ for camera in self.camera_configs],
            "sensor_config": [sensor.__dict__ for sensor in self.sensor_configs],
            "gripper_mode": str(self.gripper_mode),
            "gripper_threshold": self.gripper_threshold,
            "cartesian_control_param_config": str(self.cartesian_control_param_config),
            "joint_control_param_config": str(self.joint_control_param_config),
            "orientation_representation": str(self.orientation_representation),
            "use_relative_actions": self.use_relative_actions,
        }

    @classmethod
    def from_yaml(cls, yaml_path: Path, **overrides) -> "ManipulatorEnvConfig":  # noqa: ANN003
        """Load config from YAML file with optional overrides.

        Args:
            yaml_path: Path to the YAML configuration file
            **overrides: Additional parameters to override YAML values

        Returns:
            ManipulatorEnvConfig: Configured environment instance
        """
        with open(yaml_path, "r") as f:
            original_data = yaml.safe_load(f) or {}

        original_data.update(overrides)

        data = dict(original_data)  # Make a shallow copy to modify

        if "robot_config" in data:
            if not isinstance(data["robot_config"], dict):
                raise ValueError("robot_config must be a dictionary in the YAML file.")

            if "from_yaml" in data["robot_config"]:
                robot_yaml_path = find_config(data["robot_config"]["from_yaml"])
                if robot_yaml_path is None:
                    raise FileNotFoundError(
                        f"Robot config file '{data['robot_config']['from_yaml']}' not found in any CRISP config paths"
                    )
                data["robot_config"] = RobotConfig.from_yaml(yaml_path=robot_yaml_path.resolve())
            else:
                data["robot_config"] = make_robot_config(**data["robot_config"])

        if "gripper_config" in data:
            gripper_cfg = data["gripper_config"]
            if not isinstance(gripper_cfg, dict):
                raise ValueError("gripper_config must be a dictionary in the YAML file.")
            if "from_yaml" in gripper_cfg:
                gripper_yaml_path = find_config(gripper_cfg["from_yaml"])
                if gripper_yaml_path is None:
                    raise FileNotFoundError(
                        f"Gripper config file '{gripper_cfg['from_yaml']}' not found in any CRISP config paths"
                    )
                data["gripper_config"] = GripperConfig.from_yaml(path=gripper_yaml_path.resolve())
            else:
                data["gripper_config"] = GripperConfig(**gripper_cfg)

        if "camera_configs" in data and isinstance(data["camera_configs"], list):
            data["camera_configs"] = []  # Reset to fill in properly
            for camera_cfg in original_data["camera_configs"]:
                if "from_yaml" in camera_cfg:
                    camera_yaml_path = find_config(camera_cfg["from_yaml"])
                    if camera_yaml_path is None:
                        raise FileNotFoundError(
                            f"Camera config file '{camera_cfg['from_yaml']}' not found in any CRISP config paths"
                        )
                    cam_config = CameraConfig.from_yaml(yaml_path=camera_yaml_path.resolve())
                    data["camera_configs"].append(cam_config)
                else:
                    data["camera_configs"].append(
                        CameraConfig(**camera_cfg) if isinstance(camera_cfg, dict) else camera_cfg
                    )

        if "sensor_configs" in data and isinstance(data["sensor_configs"], list):
            data["sensor_configs"] = []
            for sensor_config in original_data["sensor_configs"]:
                if "from_yaml" in sensor_config:
                    sensor_yaml_path = find_config(sensor_config["from_yaml"])
                    if sensor_yaml_path is None:
                        raise FileNotFoundError(
                            f"Sensor config file '{sensor_config['from_yaml']}' not found in any CRISP config paths"
                        )
                    sensor_cfg = SensorConfig.from_yaml(yaml_path=sensor_yaml_path.resolve())
                    data["sensor_configs"].append(sensor_cfg)
                else:
                    data["sensor_configs"].append(
                        SensorConfig(**sensor_config)
                        if isinstance(sensor_config, dict)
                        else sensor_config
                    )

        if (
            "cartesian_control_param_config" in data
            and data["cartesian_control_param_config"] is not None
        ):
            ccp_cfg = data["cartesian_control_param_config"]
            if isinstance(ccp_cfg, dict):
                if "from_yaml" not in ccp_cfg:
                    raise ValueError(
                        "cartesian_control_param_config must be null or a dict with a 'from_yaml' key."
                    )
                ccp_path = find_config(ccp_cfg["from_yaml"])
                if ccp_path is None:
                    raise FileNotFoundError(
                        f"Cartesian control param config file '{ccp_cfg['from_yaml']}' not found in any CRISP config paths"
                    )
                data["cartesian_control_param_config"] = ccp_path.resolve()
            else:
                data["cartesian_control_param_config"] = Path(ccp_cfg)

        if "joint_control_param_config" in data and data["joint_control_param_config"] is not None:
            jcp_cfg = data["joint_control_param_config"]
            if isinstance(jcp_cfg, dict):
                if "from_yaml" not in jcp_cfg:
                    raise ValueError(
                        "joint_control_param_config must be null or a dict with a 'from_yaml' key."
                    )
                jcp_path = find_config(jcp_cfg["from_yaml"])
                if jcp_path is None:
                    raise FileNotFoundError(
                        f"Joint control param config file '{jcp_cfg['from_yaml']}' not found in any CRISP config paths"
                    )
                data["joint_control_param_config"] = jcp_path.resolve()
            else:
                data["joint_control_param_config"] = Path(jcp_cfg)

        return cls(**data)


# === Base classes for environment configs written in Python ===
# Env configs are normally YAML files in crisp_gym/config/envs/. These classes let you write one
# as a Python class instead: they fill in robot_config and the controller parameter files for
# the robot. Subclass one, override the defaults you need, and register it in STRING_TO_CONFIG
# (see the example at the end of this file). FrankaEnvConfig is also used by examples/00-02.
@dataclass(kw_only=True)
class FrankaEnvConfig(ManipulatorEnvConfig, ABC):
    """Franka Robotics FR3 Gym Environment Configuration."""

    control_frequency: float = 30.0

    robot_config: RobotConfig = field(default_factory=lambda: FrankaConfig())

    # Default controller configurations for Franka
    cartesian_control_param_config: Path | None = field(
        default_factory=lambda: (
            find_config("control/default_cartesian_impedance.yaml")
            or CRISP_CONFIG_PATH / "control" / "default_cartesian_impedance.yaml"
        )
    )
    joint_control_param_config: Path | None = field(
        default_factory=lambda: (
            find_config("control/joint_control.yaml")
            or CRISP_CONFIG_PATH / "control" / "joint_control.yaml"
        )
    )


@dataclass(kw_only=True)
class PandaEnvConfig(ManipulatorEnvConfig, ABC):
    """Franka Emika Panda Gym Environment Configuration."""

    control_frequency: float = 30.0

    robot_config: RobotConfig = field(default_factory=lambda: PandaConfig())

    # Default controller configurations for Panda
    cartesian_control_param_config: Path | None = field(
        default_factory=lambda: (
            find_config("control/default_cartesian_impedance.yaml")
            or CRISP_CONFIG_PATH / "control" / "default_cartesian_impedance.yaml"
        )
    )
    joint_control_param_config: Path | None = field(
        default_factory=lambda: (
            find_config("control/joint_control.yaml")
            or CRISP_CONFIG_PATH / "control" / "joint_control.yaml"
        )
    )


def make_env_config(
    env_type: str,
    config_path: Path | str | None = None,
    **overrides,  # noqa: ANN003
) -> ManipulatorEnvConfig:
    """Factory function to create an environment configuration based on the type.

    This function allows for both predefined environment types and custom YAML configurations.
    It will first check if the type is in the predefined set, and if not, it will look for a YAML config file.

    Args:
        env_type: Type of environment configuration
        config_path: Optional path to YAML config file
        **overrides: Additional parameters to override defaults/YAML values

    Returns:
        ManipulatorEnvConfig: Configured environment instance
    """
    config_class = STRING_TO_CONFIG.get(env_type.lower())
    if config_class is None:
        config_path = find_config("envs/" + env_type.lower() + ".yaml")
        if config_path is None:
            raise ValueError(
                f"Unsupported environment type: {env_type}. The list of supported types are: {list_env_configs()}"
            )
        config_class = ManipulatorEnvConfig

    if config_path:
        config_path = Path(config_path) if isinstance(config_path, str) else config_path
        return config_class.from_yaml(config_path, **overrides)

    return config_class(**overrides)


def list_env_configs() -> list[str]:
    """List all available environment configurations.

    Predefined configurations come first, then the YAML configurations found in the ``envs``
    folder of every CRISP config path, sorted by name so the order does not depend on the file
    system.
    """
    predefined = list(STRING_TO_CONFIG.keys())
    other = list_configs_in_folder("envs")
    yaml_configs = sorted({file.stem for file in other if file.suffix == ".yaml"})
    return predefined + yaml_configs


# === Registered Python env configs ===
# Env configs are normally YAML files in crisp_gym/config/envs/; prefer those. Use a Python class
# only when YAML cannot express the config, e.g. a value that has to be computed. To add one,
# subclass PandaEnvConfig or FrankaEnvConfig, override the defaults you need, and register it
# below under a name:
#
#   @dataclass
#   class MyPandaEnvConfig(PandaEnvConfig):
#       """Panda follower with the left gripper and only a wrist camera."""
#
#       gripper_config: GripperConfig | None = field(
#           default_factory=lambda: GripperConfig.from_yaml(
#               path=find_config("grippers/gripper_left.yaml")
#           )
#       )
#       camera_configs: List[CameraConfig] = field(
#           default_factory=lambda: [
#               CameraConfig(
#                   camera_name="wrist",
#                   camera_frame="wrist_link",
#                   resolution=[256, 256],
#                   camera_color_image_topic="/camera/wrist_camera/color/image_raw",
#                   camera_color_info_topic="/camera/wrist_camera/color/camera_info",
#               ),
#           ]
#       )
#       max_episode_steps: int | None = 1000
#
#   STRING_TO_CONFIG = {"my_panda_env": MyPandaEnvConfig}
#
# Then `make_env_config("my_panda_env")` or `--follower-config my_panda_env` selects it.
# - Use a name that has no YAML file in config/envs/: a registered name takes precedence, and
#   the YAML file with that name would be ignored without a warning.
# - make_env_config() builds the class from its defaults; it does not read any YAML file.
#   Keyword overrides still apply, e.g. make_env_config("my_panda_env", control_frequency=15.0).
# - Registered names are listed first in the follower-config prompt.
# Before the YAML files, the Panda configs (LeftPandaEnvConfig, NoCamPandaEnvConfig, ...) were
# classes like this; see `git show 624433d:crisp_gym/envs/manipulator_env_config.py`.
STRING_TO_CONFIG: dict[str, type[ManipulatorEnvConfig]] = {}
