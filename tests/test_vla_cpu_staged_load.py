"""Tests for the CPU-staged checkpoint load of the VLA policy wrapper (no GPU or checkpoint).

Run with:
    pixi run -e jazzy-lerobot python -m unittest discover -s tests -v
"""

import importlib
import unittest
from typing import Any


class CpuStagedLoadTest(unittest.TestCase):
    """Checks that FastWAM checkpoints are read into CPU memory before the GPU copy."""

    def setUp(self) -> None:
        """Import the VLA wrapper, skipping when an optional dependency is missing."""
        try:
            self.vla = importlib.import_module("crisp_gym.policy.vla_lerobot_policy")
        except ModuleNotFoundError as e:
            self.skipTest(f"missing optional dependency: {e.name}")

    def test_weights_are_read_on_cpu(self) -> None:
        """The staged class passes "cpu" to the parent loader, whatever device it is given."""
        calls = []

        class FakePolicy:
            """Records the arguments of the checkpoint loader."""

            @classmethod
            def _load_as_safetensor(
                cls, model: Any, model_file: str, map_location: str, strict: bool
            ) -> Any:
                calls.append((model_file, map_location, strict))
                return model

        staged = self.vla.with_cpu_staged_load(FakePolicy)
        model = object()

        self.assertIs(
            staged._load_as_safetensor(model, "model.safetensors", "cuda:0", False), model
        )
        self.assertEqual(calls, [("model.safetensors", "cpu", False)])
        self.assertTrue(issubclass(staged, FakePolicy))
        self.assertEqual(staged.__name__, "CpuStagedFakePolicy")

    def test_only_fastwam_is_staged(self) -> None:
        """FastWAM is staged on the CPU; the other deployed policies load as before."""
        self.assertIn("fastwam", self.vla.CPU_STAGED_LOAD_POLICY_TYPES)
        for policy_type in ("pi05", "groot", "diffusion"):
            self.assertNotIn(policy_type, self.vla.CPU_STAGED_LOAD_POLICY_TYPES)


if __name__ == "__main__":
    unittest.main()
