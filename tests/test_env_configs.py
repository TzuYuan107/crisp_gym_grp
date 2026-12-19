"""Tests for the follower environment YAML configurations in crisp_gym/config/envs/.

These only build config objects; no robot, ROS bring-up or GPU is needed.

Run with:
    pixi run -e jazzy-lerobot python -m unittest discover -s tests -v
"""

import ast
import unittest
from pathlib import Path

try:
    import yaml
    from crisp_py.robot.robot_config import PandaConfig

    from crisp_gym.envs.manipulator_env_config import (
        STRING_TO_CONFIG,
        list_env_configs,
        make_env_config,
    )
    from crisp_gym.util.gripper_mode import GripperMode
except ModuleNotFoundError as e:  # e.g. the lint-only "dev" environment
    raise unittest.SkipTest(f"missing dependency: {e.name}") from e

ENVS_DIR = Path(__file__).resolve().parents[1] / "crisp_gym" / "config" / "envs"

# Values of the Python classes these YAML files replaced.
FORMER_CLASS_CONFIGS = {
    "left_frankagripper_panda": {
        "gripper_mode": GripperMode.ABSOLUTE_BINARY,
        "max_episode_steps": 1000,
        "gripper_max_value": 0.08,
        "gripper_joint_state_topic": "/left/gripper/joint_states",
        "cameras": [("primary", [256, 342]), ("wrist", [256, 342])],
    },
    "only_wrist_cam_panda": {
        "gripper_mode": GripperMode.ABSOLUTE_BINARY,
        "max_episode_steps": None,
        "gripper_max_value": 0.065,
        "gripper_joint_state_topic": "gripper/joint_states",
        "cameras": [("camera", [256, 256])],
    },
    "no_cam_panda": {
        "gripper_mode": GripperMode.ABSOLUTE_BINARY,
        "max_episode_steps": None,
        "gripper_max_value": 0.065,
        "gripper_joint_state_topic": "gripper/joint_states",
        "cameras": [],
    },
    "no_cam_no_gripper_panda": {
        "gripper_mode": GripperMode.NONE,
        "max_episode_steps": None,
        "gripper_max_value": 1,
        "gripper_joint_state_topic": "joint_states",
        "cameras": [],
    },
}

# Defaults used by the follower-config prompts in the recording / deploy / replay scripts.
SCRIPT_DEFAULTS = ["left_frankagripper_panda", "general_panda_follower"]


class EnvYamlConfigTest(unittest.TestCase):
    """Checks that the env YAML files load and keep their expected values."""

    def test_every_env_yaml_loads(self):
        """Every YAML file in config/envs builds a ManipulatorEnvConfig."""
        names = sorted(p.stem for p in ENVS_DIR.glob("*.yaml"))
        self.assertTrue(names)
        for name in names:
            with self.subTest(env=name):
                make_env_config(name)

    def test_former_class_configs(self):
        """The YAML files keep the values of the classes they replaced."""
        for name, expected in FORMER_CLASS_CONFIGS.items():
            with self.subTest(env=name):
                config = make_env_config(name)

                # The YAML files have no rate; 30 is the field's default (see below).
                self.assertEqual(config.control_frequency, 30.0)
                self.assertEqual(config.gripper_mode, expected["gripper_mode"])
                self.assertEqual(config.max_episode_steps, expected["max_episode_steps"])

                self.assertEqual(config.robot_config, PandaConfig())

                self.assertEqual(config.gripper_config.min_value, 0)
                self.assertEqual(config.gripper_config.max_value, expected["gripper_max_value"])
                self.assertEqual(
                    config.gripper_config.joint_state_topic, expected["gripper_joint_state_topic"]
                )

                cameras = [(c.camera_name, c.resolution) for c in config.camera_configs]
                self.assertEqual(cameras, expected["cameras"])

                self.assertEqual(
                    config.cartesian_control_param_config.name,
                    "default_cartesian_impedance.yaml",
                )
                self.assertEqual(config.joint_control_param_config.name, "joint_control.yaml")


class ListEnvConfigsTest(unittest.TestCase):
    """Checks the list of env configs shown in the script prompts."""

    def test_yaml_configs_sorted_and_unique(self):
        """YAML configs are sorted without duplicates, independent of the file system."""
        yaml_configs = list_env_configs()[len(STRING_TO_CONFIG) :]
        self.assertEqual(yaml_configs, sorted(set(yaml_configs)))

    def test_contains_former_class_configs(self):
        """The names of the former classes are still selectable."""
        configs = list_env_configs()
        for name in FORMER_CLASS_CONFIGS:
            self.assertIn(name, configs)

    def test_script_defaults_exist(self):
        """The prompt defaults used by the scripts exist."""
        configs = list_env_configs()
        for name in SCRIPT_DEFAULTS:
            self.assertIn(name, configs)



SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "crisp_gym" / "scripts"


class ControlFrequencyFromFpsTest(unittest.TestCase):
    """The loop rate is the script's --fps, which also sets control_frequency.

    The env YAML files leave control_frequency out, so a YAML value can no longer disagree with
    the rate the loop runs at (docs/lerobot-v0.7.0.md, "control_frequency comes from --fps").
    """

    def test_env_yamls_leave_control_frequency_out(self):
        """No env YAML sets control_frequency."""
        for path in sorted(ENVS_DIR.glob("*.yaml")):
            with self.subTest(env=path.stem):
                self.assertNotIn("control_frequency", yaml.safe_load(path.read_text()) or {})

    def test_override_sets_control_frequency(self):
        """make_env_config takes the rate as an override; without one the default applies."""
        self.assertEqual(
            make_env_config("gopro_panda_follower", control_frequency=20.0).control_frequency,
            20.0,
        )
        self.assertEqual(make_env_config("gopro_panda_follower").control_frequency, 30.0)

    def test_scripts_with_fps_pass_it_to_the_env(self):
        """Every script that builds an env and takes --fps passes float(args.fps) to make_env."""
        checked = []
        for path in sorted(SCRIPTS_DIR.glob("*.py")):
            source = path.read_text()
            if '"--fps"' not in source or "make_env(" not in source:
                continue
            checked.append(path.name)
            with self.subTest(script=path.name):
                calls = [
                    node
                    for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "make_env"
                ]
                self.assertTrue(calls)
                for call in calls:
                    keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
                    self.assertEqual(keywords.get("control_frequency"), "float(args.fps)")
        self.assertEqual(
            checked,
            [
                "deploy_policy.py",
                "deploy_vla.py",
                "record_gopro.py",
                "record_lerobot_format_leader_follower.py",
            ],
        )

    def test_teleop_umi_records_at_the_umi_rate(self):
        """record_gopro (default and .sh) and deploy_umi.sh all run at FastUMI's rate."""
        import re

        try:
            from crisp_gym.umi.convert_crisp_dataset import UMI_FPS
        except ModuleNotFoundError as e:
            self.skipTest(f"missing dependency: {e.name}")
        tree = ast.parse((SCRIPTS_DIR / "record_gopro.py").read_text())
        defaults = [
            ast.literal_eval(kw.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--fps"
            for kw in node.keywords
            if kw.arg == "default"
        ]
        self.assertEqual(defaults, [UMI_FPS])
        for script in ("record_gopro.sh", "deploy_umi.sh"):
            with self.subTest(script=script):
                text = (SCRIPTS_DIR / script).read_text()
                match = re.search(r"^FPS=(\d+)", text, flags=re.MULTILINE)
                self.assertIsNotNone(match)
                self.assertEqual(int(match.group(1)), UMI_FPS)


if __name__ == "__main__":
    unittest.main()
