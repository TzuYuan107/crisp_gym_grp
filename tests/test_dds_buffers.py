"""Tests for scripts/dds_buffers.sh: the CycloneDDS receive buffer for large images.

The script runs in a clean ``bash`` with ``DDS_RMEM_MAX`` standing in for the kernel's
``net.core.rmem_max``, so no ROS, root or sysctl change is needed. Design log:
docs/dds-large-images.md.
"""

from __future__ import annotations

import os
import subprocess
import unittest

from tests.umi_test_utils import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "dds_buffers.sh"
SET_ENV = REPO_ROOT / "scripts" / "set_env.sh"
FRAGMENT = (
    '<CycloneDDS><Domain><Internal><SocketReceiveBufferSize min="10MB"/>'
    "</Internal></Domain></CycloneDDS>"
)
BIG = str(2147483647)  # value written by "install"
SMALL = str(212992)  # Linux default


def run_bash(
    command: str, rmem: str | None, cyclone_uri: str | None = None, **extra_env: str
) -> subprocess.CompletedProcess:
    """Run ``command`` in a clean bash with a fake kernel limit and optional CYCLONEDDS_URI."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/")}
    if rmem is not None:
        env["DDS_RMEM_MAX"] = rmem
    if cyclone_uri is not None:
        env["CYCLONEDDS_URI"] = cyclone_uri
    env.update(extra_env)
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", command],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def sourced_uri(rmem: str, cyclone_uri: str | None = None, times: int = 1) -> tuple[str, str]:
    """Source the script ``times`` times; return (CYCLONEDDS_URI or <unset>, stderr)."""
    command = f"source {SCRIPT}; " * times + 'printf %s "${CYCLONEDDS_URI-<unset>}"'
    result = run_bash(command, rmem, cyclone_uri)
    return result.stdout, result.stderr


class TestSourced(unittest.TestCase):
    """Sourcing sets the 10 MB setting only when the kernel allows it."""

    def test_large_limit_sets_fragment(self) -> None:
        """With a large kernel limit an unset CYCLONEDDS_URI becomes the 10 MB fragment."""
        uri, err = sourced_uri(BIG)
        self.assertEqual(uri, FRAGMENT)
        self.assertEqual(err, "")

    def test_exactly_10mb_is_enough(self) -> None:
        """The threshold is inclusive: rmem_max == 10 MB sets the fragment."""
        uri, _ = sourced_uri(str(10 * 1024 * 1024))
        self.assertEqual(uri, FRAGMENT)

    def test_existing_config_is_kept(self) -> None:
        """A robot network config is kept and the fragment is appended after a comma."""
        uri, _ = sourced_uri(BIG, "file:///robot/cyclone_config.xml")
        self.assertEqual(uri, "file:///robot/cyclone_config.xml," + FRAGMENT)

    def test_sourcing_twice_adds_once(self) -> None:
        """Nested pixi shells or re-sourcing do not duplicate the fragment."""
        uri, _ = sourced_uri(BIG, "file:///robot/cyclone_config.xml", times=2)
        self.assertEqual(uri.count("SocketReceiveBufferSize"), 1)

    def test_user_buffer_setting_wins(self) -> None:
        """A config that already sets SocketReceiveBufferSize is left as it is."""
        own = '<CycloneDDS><Domain><Internal><SocketReceiveBufferSize min="4MB"/>'
        uri, _ = sourced_uri(BIG, own)
        self.assertEqual(uri, own)

    def test_small_limit_warns_and_leaves_uri(self) -> None:
        """Below 10 MB nothing is set (Cyclone would refuse to start) and a fix is printed."""
        uri, err = sourced_uri(SMALL)
        self.assertEqual(uri, "<unset>")
        self.assertIn("WARNING", err)
        self.assertIn(f"sudo bash {SCRIPT} install", err)

    def test_small_limit_keeps_existing_uri(self) -> None:
        """Below 10 MB an existing CYCLONEDDS_URI is not touched."""
        uri, _ = sourced_uri(SMALL, "file:///robot/cyclone_config.xml")
        self.assertEqual(uri, "file:///robot/cyclone_config.xml")

    def test_unreadable_limit_counts_as_too_small(self) -> None:
        """A non-numeric kernel value is treated as 0: warn, do not set."""
        uri, err = sourced_uri("not-a-number")
        self.assertEqual(uri, "<unset>")
        self.assertIn("WARNING", err)

    def test_no_helpers_left_in_shell(self) -> None:
        """Sourcing leaves no helper functions or variables behind."""
        result = run_bash(f"source {SCRIPT}; declare -F; set", BIG)
        self.assertNotIn("_dds_", result.stdout)

    def test_sourced_from_set_env(self) -> None:
        """The pixi activation script sets the ROS variables and the buffer setting."""
        command = f'source {SET_ENV}; printf "%s|%s|%s" "$ROS_DOMAIN_ID" "$RMW_IMPLEMENTATION" '
        command += '"${CYCLONEDDS_URI-<unset>}"'
        result = run_bash(command, BIG, PIXI_PROJECT_ROOT=str(REPO_ROOT))
        self.assertEqual(result.stdout, f"100|rmw_cyclonedds_cpp|{FRAGMENT}")

    def test_set_env_without_pixi_root(self) -> None:
        """Sourced by hand (no PIXI_PROJECT_ROOT), set_env.sh still finds the script."""
        result = run_bash(f'source {SET_ENV}; printf %s "${{CYCLONEDDS_URI-<unset>}}"', BIG)
        self.assertEqual(result.stdout, FRAGMENT)


class TestExecuted(unittest.TestCase):
    """Running the script shows the status or installs the kernel setting."""

    def test_status_ok(self) -> None:
        """Status exits 0 with a large kernel limit."""
        result = run_bash(f"bash {SCRIPT}", BIG)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("status                   : ok", result.stdout)

    def test_status_too_small(self) -> None:
        """Status exits 1 and prints the fix with the default kernel limit."""
        result = run_bash(f"bash {SCRIPT} status", SMALL)
        self.assertEqual(result.returncode, 1)
        self.assertIn("TOO SMALL", result.stdout)

    @unittest.skipIf(os.geteuid() == 0, "runs as root: install would change the machine")
    def test_install_needs_root(self) -> None:
        """Install refuses without root and says how to run it."""
        result = run_bash(f"bash {SCRIPT} install", SMALL)
        self.assertEqual(result.returncode, 1)
        self.assertIn("needs root", result.stderr)

    def test_unknown_argument(self) -> None:
        """An unknown argument prints the usage and fails."""
        result = run_bash(f"bash {SCRIPT} bogus", BIG)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("usage", result.stderr)


if __name__ == "__main__":
    unittest.main()
