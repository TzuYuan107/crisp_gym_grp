"""Load a LeRobot checkpoint trained on UMI relative features and predict action chunks.

Only public LeRobot API is used (``PreTrainedConfig.from_pretrained``, ``get_policy_class``,
``make_pre_post_processors``, ``policy.predict_action_chunk``), and the observation window is built
by :class:`crisp_gym.umi.deploy.UmiDeployAdapter`, not by the policy's internal queues. That is
needed because the relative features of every frame in the window depend on the *latest* pose,
which the policy's per-frame queue can not express.

The policy's ``n_action_steps`` is raised to the whole remaining horizon
(``horizon - n_obs_steps + 1``) so the gripper logic sees every predicted step (UMI's
``-gtao`` aggregates the full horizon); the deploy adapter executes only ``steps_per_inference``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from crisp_gym.umi.relative_features import ACTION_DIM, STATE_DIM

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

STATE_KEY = "observation.state"
ACTION_KEY = "action"


def parse_override(value: Any) -> Any:
    """Parse a ``--policy.key=value`` string the way YAML would (``16`` -> 16, ``DDIM`` -> str)."""
    if isinstance(value, str):
        return yaml.safe_load(value)
    return value


def full_horizon_action_steps(config: Any) -> int:
    """Number of actions a chunk can hold after the latest observation."""
    return int(config.horizon) - int(config.n_obs_steps) + 1


class UmiPolicyRunner:
    """A LeRobot policy plus its pre/post-processors, used one chunk at a time."""

    def __init__(
        self,
        pretrained_path: str,
        device: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ):
        """Load the policy.

        Args:
            pretrained_path: Directory with ``config.json``, the weights and the processor files
                (a ``pretrained_model`` folder of a LeRobot training run).
            device: ``cuda``, ``cpu`` ...; default: CUDA when available.
            overrides: Policy config fields to change before the model is built, e.g.
                ``{"num_inference_steps": 16}``. String values are parsed as YAML.
        """
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        config = PreTrainedConfig.from_pretrained(pretrained_path)
        for key, raw_value in (overrides or {}).items():
            if not hasattr(config, key):
                raise ValueError(f"Unknown policy config field: {key}")
            value = parse_override(raw_value)
            logger.warning(
                "Overriding policy config: %s = %s -> %s", key, getattr(config, key), value
            )
            setattr(config, key, value)
        if hasattr(config, "horizon"):
            config.n_action_steps = full_horizon_action_steps(config)
        if hasattr(config, "__post_init__"):
            config.__post_init__()
        self._check_features(config)

        policy = get_policy_class(config.type).from_pretrained(pretrained_path, config=config)
        policy.to(self.device).eval()
        policy.reset()
        self.policy = policy
        self.config = policy.config
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=pretrained_path,
            preprocessor_overrides={"device_processor": {"device": self.device.type}},
        )

    @staticmethod
    def _check_features(config: Any) -> None:
        """Fail early if the checkpoint was not trained on the UMI relative features."""
        state = config.input_features.get(STATE_KEY)
        action = config.output_features.get(ACTION_KEY)
        state_shape = tuple(state.shape) if state is not None else None
        action_shape = tuple(action.shape) if action is not None else None
        if state_shape != (STATE_DIM,) or action_shape != (ACTION_DIM,):
            raise ValueError(
                f"This checkpoint has observation.state {state_shape} and action {action_shape}; "
                f"a UMI relative-pose policy has ({STATE_DIM},) and ({ACTION_DIM},). Train it with "
                "`python -m crisp_gym.umi.train` (docker/docker_train_umi_dp.sh)."
            )

    @property
    def n_obs_steps(self) -> int:
        """Observation frames the policy expects."""
        return int(self.config.n_obs_steps)

    @property
    def image_shapes(self) -> dict[str, tuple[int, ...]]:
        """Policy image key -> (C, H, W) as trained."""
        return {key: tuple(ft.shape) for key, ft in self.config.image_features.items()}

    def to_batch(self, inputs: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Adapter inputs (no batch dim, uint8 HWC images) -> LeRobot batch (float, BTCHW)."""
        torch = self._torch
        batch: dict[str, Any] = {
            STATE_KEY: torch.as_tensor(np.asarray(inputs[STATE_KEY]), dtype=torch.float32)[None]
        }
        for key in self.config.image_features:
            images = np.asarray(inputs[key])
            if images.ndim != 4 or images.shape[-1] != 3:
                raise ValueError(f"{key}: expected (T, H, W, 3) images, got {images.shape}")
            tensor = torch.as_tensor(images).permute(0, 3, 1, 2).to(torch.float32) / 255.0
            batch[key] = tensor[None]
        batch["task"] = [""]
        return batch

    def predict(self, inputs: Mapping[str, np.ndarray]) -> np.ndarray:
        """Predict an un-normalized relative action chunk (K, 10) from one observation window."""
        torch = self._torch
        with torch.inference_mode():
            batch = self.preprocessor(self.to_batch(inputs))
            actions = self.policy.predict_action_chunk(batch)
            actions = self.postprocessor(actions)
        return actions[0].detach().to("cpu", torch.float32).numpy()

    def reset(self) -> None:
        """Reset the policy's internal state (unused queues; kept for API symmetry)."""
        self.policy.reset()
