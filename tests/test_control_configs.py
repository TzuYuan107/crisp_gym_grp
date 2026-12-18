"""Checks the controller gain files in crisp_gym/config/control.

See docs/umi-lerobot.md, F11 and D24: a file there is used only if crisp_py has no file of the
same name, the controller clamps stiffness above its caps with only a log warning, and gain
values stay on the controller until it is relaunched.
"""

from __future__ import annotations

import unittest
from importlib.resources import files
from pathlib import Path

import yaml

CONTROL_DIR = Path(__file__).resolve().parents[1] / "crisp_gym" / "config" / "control"
UMI_TEMPLATE = "umi_cartesian_impedance.yaml"
UMI_GAIN_FILES = sorted(p.name for p in CONTROL_DIR.glob("umi_*.yaml"))

# crisp_controllers 0279dc8 (the commit the robot PC builds), src/cartesian_controller.yaml:
# variable_max_stiffness defaults, and the highest values the controller accepts for them.
DEFAULT_CAPS = {"translational": 900.0, "rotational": 60.0}
CAP_BOUNDS = {"translational": 5000.0, "rotational": 100.0}
CAP_KEYS = {f"variable_max_stiffness.{kind}": kind for kind in DEFAULT_CAPS}
AXES = ("x", "y", "z")


def _load(path: Path) -> dict:
    """Read one gains file as a flat dict of parameter name to value."""
    with open(path) as f:
        return yaml.safe_load(f)


def _crisp_py_control_dir() -> Path:
    """Return crisp_py's config/control folder, or skip the test without crisp_py."""
    try:
        return Path(str(files("crisp_py").joinpath("config", "control")))
    except ModuleNotFoundError as e:  # e.g. the lint-only "dev" environment
        raise unittest.SkipTest(f"missing dependency: {e.name}") from e


def _caps(params: dict) -> dict[str, float]:
    """Stiffness caps in force with this file: the controller's defaults unless it sets them."""
    caps = dict(DEFAULT_CAPS)
    for key, kind in CAP_KEYS.items():
        if key in params:
            caps[kind] = float(params[key])
    return caps


def _hardest_pull(params: dict) -> tuple[float, float]:
    """Largest stiffness * error clip over the axes [N] and [Nm]: the pull on a blocked arm."""
    force = max(params[f"task.k_pos_{a}"] * params[f"task.error_clip.{a}"] for a in AXES)
    torque = max(params[f"task.k_rot_{a}"] * params[f"task.error_clip.r{a}"] for a in AXES)
    return force, torque


class ControlConfigTest(unittest.TestCase):
    """Checks that the gain files in crisp_gym are used and applied as written."""

    def test_no_file_shadowed_by_crisp_py(self):
        """No file here shares a name with crisp_py's, which find_config would pick instead."""
        crisp_py_dir = _crisp_py_control_dir()
        for path in sorted(CONTROL_DIR.glob("*.yaml")):
            with self.subTest(file=path.name):
                self.assertFalse(
                    (crisp_py_dir / path.name).exists(),
                    "crisp_py has a file of the same name; edits here would have no effect",
                )

    def test_stiffness_within_caps(self):
        """Stiffness is within the caps in force, so the controller does not clamp it."""
        for path in sorted(CONTROL_DIR.glob("*.yaml")):
            params = _load(path)
            if "task.k_pos_x" not in params:
                continue
            with self.subTest(file=path.name):
                caps = _caps(params)
                for kind, cap in caps.items():
                    self.assertLessEqual(cap, CAP_BOUNDS[kind], f"{kind} cap is refused")
                for a in AXES:
                    self.assertLessEqual(params[f"task.k_pos_{a}"], caps["translational"])
                    self.assertLessEqual(params[f"task.k_rot_{a}"], caps["rotational"])

    def test_umi_files_set_crisp_default_keys(self):
        """UMI gain files set crisp's default keys, plus at most raised stiffness caps.

        A teleop env started later then sets back every value they changed, and they overwrite
        every value an earlier session set.
        """
        default = _load(_crisp_py_control_dir() / "default_cartesian_impedance.yaml")
        for name in UMI_GAIN_FILES:
            with self.subTest(file=name):
                params = _load(CONTROL_DIR / name)
                self.assertEqual(set(params) - set(CAP_KEYS), set(default))
                for key, kind in CAP_KEYS.items():
                    if key in params:
                        self.assertGreaterEqual(params[key], DEFAULT_CAPS[kind])

    def test_raised_caps_set_before_stiffness(self):
        """A file that raises the caps sets them first, so no stiffness is clamped meanwhile.

        crisp_py sends the keys in file order and the controller applies them one at a time.
        """
        for path in sorted(CONTROL_DIR.glob("*.yaml")):
            keys = list(_load(path))
            cap_positions = [keys.index(k) for k in CAP_KEYS if k in keys]
            if not cap_positions:
                continue
            with self.subTest(file=path.name):
                first_stiffness = min(i for i, k in enumerate(keys) if k.startswith("task.k_"))
                self.assertLess(max(cap_positions), first_stiffness)

    def test_umi_template_equals_crisp_default(self):
        """The template has the values of crisp_py's default_cartesian_impedance.yaml."""
        default = _load(_crisp_py_control_dir() / "default_cartesian_impedance.yaml")
        self.assertEqual(_load(CONTROL_DIR / UMI_TEMPLATE), default)

    def test_umi_files_pull_no_harder_than_template(self):
        """On a blocked arm no UMI gains file pulls harder than crisp's defaults (D24)."""
        template_force, template_torque = _hardest_pull(_load(CONTROL_DIR / UMI_TEMPLATE))
        for name in UMI_GAIN_FILES:
            with self.subTest(file=name):
                force, torque = _hardest_pull(_load(CONTROL_DIR / name))
                self.assertLessEqual(force, template_force + 1e-9)
                self.assertLessEqual(torque, template_torque + 1e-9)


if __name__ == "__main__":
    unittest.main()
