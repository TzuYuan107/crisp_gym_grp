"""End-to-end check: ``python -m crisp_gym.umi.train`` -> checkpoint -> UmiPolicyRunner -> adapter.

Trains a tiny diffusion policy for a few steps on CPU on a synthetic dataset in the FastUMI
schema, through LeRobot's real ``lerobot-train`` with the UMI dataset hook, then loads the
checkpoint the way the deploy worker does and runs the deploy adapter on it. This is the test to
run after a LeRobot upgrade (docs/umi-lerobot.md, "Upgrading LeRobot").

Needs the policy environment (diffusers)::

    pixi run -e jazzy-policy python -m unittest tests.test_umi_train_integration -v

It is skipped where diffusers is missing (the default ``jazzy-lerobot`` test environment).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.umi_test_utils import REPO_ROOT

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("lerobot", "diffusers", "torch"))


@unittest.skipUnless(HAS_DEPS, "needs lerobot + diffusers (run in the jazzy-policy environment)")
class TestUmiTrainIntegration(unittest.TestCase):
    """A real (tiny) lerobot-train run with the UMI hook, then deploy-side loading."""

    @classmethod
    def setUpClass(cls):
        """Create the dataset and train for a few steps (once for all tests)."""
        from tests.umi_test_utils import make_synthetic_umi_dataset

        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        dataset_root = tmp / "dataset"
        make_synthetic_umi_dataset(dataset_root, lengths=(30, 26, 24), image_shape=(64, 64, 3))
        cls.output_dir = tmp / "outputs"
        args = [
            "--dataset.repo_id=local/umi_synthetic",
            f"--dataset.root={dataset_root}",
            "--dataset.eval_split=0.34",
            "--policy.type=diffusion",
            "--policy.n_obs_steps=2",
            "--policy.horizon=16",
            "--policy.n_action_steps=8",
            "--policy.drop_n_last_frames=7",
            "--policy.resize_shape=[64,64]",
            "--policy.crop_ratio=0.95",
            "--policy.down_dims=[16,32]",
            "--policy.diffusion_step_embed_dim=16",
            "--policy.spatial_softmax_num_keypoints=8",
            "--policy.pretrained_backbone_weights=null",
            "--policy.use_group_norm=true",
            "--policy.noise_scheduler_type=DDIM",
            "--policy.num_train_timesteps=10",
            "--policy.num_inference_steps=2",
            "--policy.device=cpu",
            "--policy.push_to_hub=false",
            "--umi.start_pose_noise=0.05",
            "--ema.type=warmup",
            f"--output_dir={cls.output_dir}",
            "--job_name=umi_integration",
            "--steps=3",
            "--batch_size=4",
            "--num_workers=0",
            "--persistent_workers=false",
            "--eval_steps=3",
            "--save_checkpoint=true",
            "--save_freq=3",
            "--log_freq=1",
        ]
        env = dict(os.environ)
        env.update(
            PYTHONPATH=f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}",
            HF_HUB_OFFLINE="1",
            HF_LEROBOT_HOME=str(tmp / "hf_lerobot"),
            CUDA_VISIBLE_DEVICES="",
        )
        cls.result = subprocess.run(
            [sys.executable, "-m", "crisp_gym.umi.train", *args],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        found = sorted(cls.output_dir.glob("checkpoints/*/pretrained_model"))
        cls.pretrained = found[-1] if found else None

    @classmethod
    def tearDownClass(cls):
        """Delete the temporary files."""
        cls.tmp.cleanup()

    def _require_checkpoint(self) -> Path:
        """The checkpoint, or a failure with the training log."""
        if self.result.returncode != 0 or self.pretrained is None:
            self.fail(
                f"training failed (exit {self.result.returncode}):\n"
                f"{self.result.stdout[-4000:]}\n{self.result.stderr[-8000:]}"
            )
        return self.pretrained

    def test_checkpoint_has_relative_features(self):
        """The saved policy config has the 16-d state and 10-d action of the UMI features."""
        config = json.loads((self._require_checkpoint() / "config.json").read_text())
        self.assertEqual(config["input_features"]["observation.state"]["shape"], [16])
        self.assertEqual(config["output_features"]["action"]["shape"], [10])
        self.assertIn("observation.images.front", config["input_features"])

    def test_both_splits_wrapped_and_eval_loss_ran(self):
        """Train and held-out splits went through the wrapper, and an eval loss was computed."""
        self._require_checkpoint()
        log = self.result.stdout + self.result.stderr
        self.assertRegex(log, r"UMI relative dataset: \d+ episodes.*start-pose noise 0\.050")
        self.assertRegex(log, r"UMI relative dataset: \d+ episodes.*start-pose noise 0\.000")
        self.assertRegex(log, r"eval_loss=\d")

    def test_runner_and_adapter(self):
        """The deploy runner loads the checkpoint, predicts the full horizon and drives the adapter."""
        from crisp_gym.umi import pose_repr
        from crisp_gym.umi.deploy import UmiDeployAdapter, UmiDeployConfig
        from crisp_gym.umi.inference import UmiPolicyRunner

        runner = UmiPolicyRunner(str(self._require_checkpoint()), device="cpu")
        self.assertEqual(runner.n_obs_steps, 2)
        self.assertEqual(runner.config.n_action_steps, 15)
        self.assertEqual(runner.image_shapes, {"observation.images.front": (3, 64, 64)})

        normalizer = next(
            step for step in runner.preprocessor.steps if hasattr(step, "stats") and step.stats
        )
        state_stats = normalizer.stats["observation.state"]
        self.assertEqual(float(state_stats["min"][3]), -1.0)  # rot6d dims are identity
        self.assertEqual(float(state_stats["max"][15]), 1.0)

        adapter = UmiDeployAdapter(UmiDeployConfig(n_obs_steps=runner.n_obs_steps))
        rng = np.random.default_rng(0)
        ee = pose_repr.make_transform((0.4, 0.0, 0.3), (180.0, 0.0, 0.0))
        for t in range(10):
            image = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            action = adapter.act(ee, 0.06, {"observation.images.front": image}, runner.predict)
            self.assertEqual(action.shape, (7,))
            self.assertTrue(np.isfinite(action).all())
        self.assertEqual(adapter.num_predictions, 2)
        self.assertEqual(adapter.last_chunk.shape, (15, 10))


if __name__ == "__main__":
    unittest.main()
