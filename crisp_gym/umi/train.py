"""Train a LeRobot policy on UMI's relative-pose representation, with LeRobot's own trainer.

Usage (all ``lerobot-train`` arguments are passed through unchanged)::

    python -m crisp_gym.umi.train --dataset.repo_id=<user>/<umi_dataset> --policy.type=diffusion \
        [--umi.start_pose_noise=0.05] [any other lerobot-train argument]

How it hooks into LeRobot (decision D1 in docs/umi-lerobot.md): ``lerobot-train`` builds the
policy shapes, the normalizer stats and the sampler from the datasets returned by
``lerobot.scripts.lerobot_train.make_train_eval_datasets``. This module replaces that one name
with a function that wraps the returned datasets in :class:`UmiRelativeDataset` and then runs
``lerobot_train.main()``. Everything else (EMA, logging, checkpoints, resume, Hub upload) is
LeRobot's. If a future LeRobot renames the hook, :func:`install_dataset_hook` fails loudly
instead of silently training on absolute poses.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from crisp_gym.umi.dataset import DEFAULT_START_POSE_NOISE, UmiRelativeDataset

if TYPE_CHECKING:
    from types import ModuleType

logger = logging.getLogger(__name__)

HOOK_NAME = "make_train_eval_datasets"
TESTED_LEROBOT_VERSIONS = ("0.7.0",)
UMI_ARG_PREFIX = "--umi."


@dataclass
class UmiTrainOptions:
    """Options of the UMI dataset wrapper (``--umi.<name>=<value>`` on the command line)."""

    start_pose_noise: float = DEFAULT_START_POSE_NOISE
    """Std of the noise on the episode start pose for training samples (UMI: 0.05)."""

    eval_start_pose_noise: float = 0.0
    """Same for held-out evaluation samples (0 keeps the eval loss deterministic)."""


def split_umi_args(argv: list[str]) -> tuple[UmiTrainOptions, list[str]]:
    """Separate ``--umi.*`` options from the arguments meant for ``lerobot-train``."""
    parser = argparse.ArgumentParser(prog="crisp_gym.umi.train", add_help=False, allow_abbrev=False)
    defaults = UmiTrainOptions()
    parser.add_argument("--umi.start_pose_noise", type=float, default=defaults.start_pose_noise)
    parser.add_argument(
        "--umi.eval_start_pose_noise", type=float, default=defaults.eval_start_pose_noise
    )
    umi_argv = [a for a in argv if a.startswith(UMI_ARG_PREFIX)]
    rest = [a for a in argv if not a.startswith(UMI_ARG_PREFIX)]
    parsed = parser.parse_args(umi_argv)
    options = UmiTrainOptions(
        start_pose_noise=getattr(parsed, "umi.start_pose_noise"),
        eval_start_pose_noise=getattr(parsed, "umi.eval_start_pose_noise"),
    )
    return options, rest


def wrap_dataset_factory(make_datasets: Callable, options: UmiTrainOptions) -> Callable:
    """Return a ``make_train_eval_datasets`` replacement that wraps both returned datasets."""

    def make_umi_train_eval_datasets(cfg):  # noqa: ANN001, ANN202
        if getattr(cfg.dataset, "streaming", False):
            raise ValueError(
                "UMI relative training needs a map-style dataset; set --dataset.streaming=false."
            )
        train_dataset, eval_dataset = make_datasets(cfg)
        train_dataset = UmiRelativeDataset(train_dataset, start_pose_noise=options.start_pose_noise)
        if eval_dataset is not None:
            # Stats come from the training split only (as UMI); the eval wrapper reuses them.
            eval_dataset = UmiRelativeDataset(
                eval_dataset,
                start_pose_noise=options.eval_start_pose_noise,
                stats={k: train_dataset.meta.stats[k] for k in ("observation.state", "action")},
            )
        return train_dataset, eval_dataset

    make_umi_train_eval_datasets.__wrapped__ = make_datasets
    return make_umi_train_eval_datasets


def install_dataset_hook(train_module: ModuleType, options: UmiTrainOptions) -> None:
    """Patch ``train_module.make_train_eval_datasets`` (``lerobot.scripts.lerobot_train``).

    Raises:
        RuntimeError: If the hook does not exist (LeRobot changed); training on absolute poses by
            accident would be worse than not training.
    """
    original = getattr(train_module, HOOK_NAME, None)
    if not callable(original):
        raise RuntimeError(
            f"{train_module.__name__}.{HOOK_NAME} not found: this LeRobot version is not supported by "
            f"crisp_gym.umi.train (tested with {', '.join(TESTED_LEROBOT_VERSIONS)}). "
            "See docs/umi-lerobot.md, 'Upgrading LeRobot'."
        )
    if getattr(original, "__wrapped__", None) is not None:
        original = original.__wrapped__  # installed twice (e.g. in tests)
    setattr(train_module, HOOK_NAME, wrap_dataset_factory(original, options))


def main(argv: list[str] | None = None) -> None:
    """Parse ``--umi.*`` options, install the dataset hook and run ``lerobot-train``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    options, lerobot_argv = split_umi_args(argv)

    import lerobot
    from lerobot.scripts import lerobot_train

    version = getattr(lerobot, "__version__", "unknown")
    if version not in TESTED_LEROBOT_VERSIONS:
        logger.warning(
            "crisp_gym.umi.train was tested with LeRobot %s, found %s. Run tests/test_umi_train_integration.py.",
            ", ".join(TESTED_LEROBOT_VERSIONS),
            version,
        )
    install_dataset_hook(lerobot_train, options)
    logger.info("UMI relative training: %s", options)

    # lerobot-train parses sys.argv itself (draccus); hand it only its own arguments.
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]] + lerobot_argv
    try:
        lerobot_train.main()
    finally:
        sys.argv = saved_argv


if __name__ == "__main__":
    main()
