"""Tests for the home pose option of the record and deploy scripts (docs/umi-lerobot.md, D26).

All four scripts choose the home pose the same way: ``HOME_CONFIG`` in the ``.sh`` file is passed
as ``--home-config`` (a ``HomeConfig`` member), and the record scripts save the pose in
``meta/crisp_meta.json``. The scripts are read as text (no robot, ROS bring-up or GPU needed).

Run with:
    pixi run -e jazzy-lerobot python -m unittest discover -s tests -v
"""

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import yaml

    from crisp_gym.config.home import HOME_CONFIG_META_KEY, HomeConfig, home_config_metadata
except ModuleNotFoundError as e:  # e.g. the lint-only "dev" environment
    raise unittest.SkipTest(f"missing dependency: {e.name}") from e

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "crisp_gym" / "scripts"
ENVS = REPO / "crisp_gym" / "config" / "envs"

SHELL_SCRIPTS = [
    "record_leader_follower.sh",
    "record_gopro.sh",
    "deploy_vla.sh",
    "deploy_umi.sh",
]
# Record script -> default of its --home-config (the pose it used before the option existed).
RECORD_SCRIPTS = {
    "record_lerobot_format_leader_follower.py": "TOUCH_TABLE",
    "record_gopro.py": "GOPRO",
}
MEMBER_NAMES = {member.name for member in HomeConfig}


def shell_home_config(script: str) -> str:
    """Value of ``HOME_CONFIG="..."`` in a script under crisp_gym/scripts/."""
    match = re.search(r'^HOME_CONFIG="([^"]*)"', (SCRIPTS / script).read_text(), re.MULTILINE)
    if match is None:
        raise AssertionError(f"{script} does not set HOME_CONFIG")
    return match.group(1)


def home_config_argument(tree: ast.AST) -> ast.Call | None:
    """The ``parser.add_argument("--home-config", ...)`` call of a script, if any."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--home-config"
        ):
            return node
    return None


class TestHomeConfigMetadata(unittest.TestCase):
    """The ``home_config`` entry the record scripts write into ``crisp_meta.json``."""

    def test_entry_holds_name_joints_and_noise(self):
        """Name, joints and noise of the chosen pose, and the entry survives a JSON round trip."""
        entry = home_config_metadata("UMI_EVAL_20261216", 0.01)
        self.assertEqual(entry["name"], "UMI_EVAL_20261216")
        self.assertEqual(entry["joints"], list(HomeConfig.UMI_EVAL_20261216.value))
        self.assertEqual(entry["noise"], 0.01)
        self.assertEqual(json.loads(json.dumps(entry)), entry)

    def test_unknown_name_raises(self):
        """A name that is not a HomeConfig member is refused, not saved."""
        with self.assertRaises(KeyError):
            home_config_metadata("NOT_A_POSE")


class TestScriptsChooseHomeTheSameWay(unittest.TestCase):
    """Record and deploy scripts all take the pose from HOME_CONFIG / --home-config."""

    def test_shell_scripts_pass_home_config(self):
        """Each .sh sets HOME_CONFIG to a HomeConfig member and passes it as --home-config."""
        for script in SHELL_SCRIPTS:
            with self.subTest(script=script):
                self.assertIn(shell_home_config(script), MEMBER_NAMES)
                self.assertIn('--home-config "$HOME_CONFIG"', (SCRIPTS / script).read_text())

    def test_record_scripts_have_the_option_and_no_fixed_pose(self):
        """--home-config keeps the old pose as default; no HomeConfig.<pose> is left in the code."""
        for script, default in RECORD_SCRIPTS.items():
            with self.subTest(script=script):
                tree = ast.parse((SCRIPTS / script).read_text())
                call = home_config_argument(tree)
                self.assertIsNotNone(call, "no --home-config argument")
                keywords = {kw.arg: kw.value for kw in call.keywords}
                self.assertEqual(ast.literal_eval(keywords["default"]), default)
                self.assertIn("choices", keywords)
                fixed = [
                    node.attr
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "HomeConfig"
                    and node.attr in MEMBER_NAMES
                ]
                self.assertEqual(fixed, [], "homing must use --home-config")
                called = {
                    node.func.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertIn("home_config_metadata", called, "pose not saved in crisp_meta.json")

    def test_teleop_umi_records_from_the_deploy_pose(self):
        """Pipeline A: record_gopro.sh and deploy_umi.sh share the pose, and so do the env YAMLs.

        The YAML copies are only a fallback for code that homes without a pose.
        """
        name = shell_home_config("deploy_umi.sh")
        self.assertEqual(shell_home_config("record_gopro.sh"), name)
        for env in ("gopro_panda_follower.yaml", "umi_gopro_panda.yaml"):
            with self.subTest(env=env):
                config = yaml.safe_load((ENVS / env).read_text())
                self.assertEqual(config["robot_config"]["home_config"], HomeConfig[name].value)


class TestDeployMetadataCheckSkipsHomeConfig(unittest.TestCase):
    """The deploy-time crisp_meta.json comparison must not warn about the recording's home pose."""

    MODULES = ("lerobot_policy", "vla_lerobot_policy", "vlsa_lerobot_policy")

    def setUp(self):
        """Write a crisp_meta.json with a home_config entry into a temporary dataset root."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "meta").mkdir()
        meta = {
            "crisp_gym_version": "1.0",
            HOME_CONFIG_META_KEY: home_config_metadata("TOUCH_TABLE"),
        }
        (self.root / "meta" / "crisp_meta.json").write_text(json.dumps(meta))

    def warnings(self, module_name: str, env_metadata: dict) -> list[str]:
        """Warnings that ``_check_dataset_metadata`` of a policy module logs for ``env_metadata``."""
        import importlib

        try:
            module = importlib.import_module(f"crisp_gym.policy.{module_name}")
        except ModuleNotFoundError as e:
            self.skipTest(f"missing dependency: {e.name}")
        train_config = SimpleNamespace(dataset=SimpleNamespace(repo_id="user/dataset"))
        # lerobot_policy takes the env, the other two its metadata.
        env = mock.Mock(get_metadata=mock.Mock(return_value=env_metadata))
        target = env if module_name == "lerobot_policy" else env_metadata
        logger = mock.Mock()
        fake_metadata = mock.Mock(return_value=SimpleNamespace(root=self.root))
        with mock.patch.object(module, "LeRobotDatasetMetadata", fake_metadata):
            module._check_dataset_metadata(train_config, target, logger)
        return [str(call.args[0]) for call in logger.warning.call_args_list]

    def test_home_config_is_not_compared(self):
        """No warning for the home_config key; a real mismatch is still reported."""
        for module_name in self.MODULES:
            with self.subTest(module=module_name):
                self.assertEqual(self.warnings(module_name, {"crisp_gym_version": "1.0"}), [])
                mismatch = self.warnings(module_name, {"crisp_gym_version": "2.0"})
                self.assertEqual(len(mismatch), 1)
                self.assertIn("crisp_gym_version", mismatch[0])


if __name__ == "__main__":
    unittest.main()
