"""Print the normalization statistics a policy checkpoint (or a dataset) carries.

Use this to check deployment inputs against what the model was trained on:

- per-dimension ``min``/``max``/``q01``/``q99``/``mean``/``std`` of every state feature and the
  action, with the statistics the policy's normalizer actually uses marked;
- dimensions with a **zero range** (e.g. a gripper that never moved). LeRobot then divides by
  ``eps=1e-8``, so any deploy-time value off the constant normalizes to ~1e4-1e8;
- with ``--home-config``, the normalized joint values of a ``HomeConfig`` pose, to see whether
  the robot starts inside the training distribution.

The path is a local checkpoint folder (with ``policy_preprocessor.json``, e.g. ``models/<name>``
or ``outputs/.../pretrained_model``) or a local LeRobot dataset folder (with ``meta/stats.json``).

Example:
    pixi run -e jazzy-policy python crisp_gym/scripts/inspect_policy_stats.py \
        models/dp_ema_train_local_v0.7.0 --home-config TOUCH_TABLE_V1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STAT_NAMES = ("min", "max", "q01", "q99", "mean", "std")
# Which pair of statistics defines the [-1, 1] range for each normalization mode.
RANGE_STATS = {"MIN_MAX": ("min", "max"), "QUANTILES": ("q01", "q99"), "QUANTILE10": ("q10", "q90")}
EPS = 1e-8  # LeRobot's normalizer eps, used when a range is zero.
NEAR_ZERO_RANGE = 1e-6  # Ranges below this are flagged (e.g. quantiles of a constant ~1e-14).
HOME_TOLERANCE = 1.05  # |norm| above this is reported out of range (allows edge round-off).
JOINTS_KEY = "observation.state.joints"
STATE_KEY = "observation.state"


def load_checkpoint_stats(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Load the stats and normalization modes stored in a checkpoint's preprocessor.

    Args:
        path: Checkpoint folder containing ``policy_preprocessor.json``.

    Returns:
        ``(stats, modes)``: ``stats[feature][stat]`` arrays, and ``modes`` mapping feature type
        (``STATE``/``ACTION``/``VISUAL``) to normalization mode.
    """
    from safetensors.numpy import load_file

    pipeline = json.loads((path / "policy_preprocessor.json").read_text())
    for step in pipeline["steps"]:
        state_file = step.get("state_file")
        if not state_file:
            continue
        flat = load_file(str(path / state_file))
        if not any(k.endswith((".min", ".max")) for k in flat):
            continue
        config = step.get("config", {})
        if "norm_map" in config:
            modes = dict(config["norm_map"])
        elif config.get("normalize_min_max"):
            # GR00T normalizes inside its own pack step instead of a NormalizerProcessorStep.
            mode = "QUANTILES" if config.get("use_percentiles") else "MIN_MAX"
            modes = {"STATE": mode, "ACTION": mode}
        else:
            modes = {}
        return _unflatten(flat), modes
    raise ValueError(f"No normalization statistics found in {path / 'policy_preprocessor.json'}")


def load_dataset_stats(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load ``meta/stats.json`` of a local LeRobot dataset.

    Args:
        path: Dataset root folder.

    Returns:
        ``stats[feature][stat]`` arrays.
    """
    raw = json.loads((path / "meta" / "stats.json").read_text())
    return {
        feature: {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in values.items()}
        for feature, values in raw.items()
        if isinstance(values, dict)
    }


def _unflatten(flat: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """Turn ``{"feature.stat": array}`` into ``{feature: {stat: array}}``."""
    stats: dict[str, dict[str, np.ndarray]] = {}
    for key, value in flat.items():
        feature, stat = key.rsplit(".", 1)
        stats.setdefault(feature, {})[stat] = np.asarray(value, dtype=np.float64).reshape(-1)
    return stats


def state_labels(stats: dict[str, dict[str, np.ndarray]]) -> list[str]:
    """Label each dimension of the concatenated ``observation.state``.

    The order of the sub-features in the concatenated vector is recovered by matching their
    min/max against slices of ``observation.state``'s min/max. Falls back to ``state[i]``.

    Args:
        stats: Statistics per feature.

    Returns:
        One label per ``observation.state`` dimension.
    """
    full = stats.get(STATE_KEY, {})
    if "min" not in full or "max" not in full:
        return []
    size = full["min"].size
    subs = {
        k: v
        for k, v in stats.items()
        if k.startswith(STATE_KEY + ".") and "min" in v and "max" in v
    }
    labels: list[str] = []
    offset = 0
    while offset < size:
        for name, sub in subs.items():
            n = sub["min"].size
            if offset + n <= size and np.allclose(
                sub["min"], full["min"][offset : offset + n]
            ) and np.allclose(sub["max"], full["max"][offset : offset + n]):
                short = name.removeprefix(STATE_KEY + ".")
                labels += [short] if n == 1 else [f"{short}[{i}]" for i in range(n)]
                offset += n
                del subs[name]
                break
        else:
            return [f"state[{i}]" for i in range(size)]
    return labels


def normalize(
    value: np.ndarray, stats: dict[str, np.ndarray], mode: str
) -> np.ndarray | None:
    """Normalize ``value`` the way LeRobot's NormalizerProcessorStep does.

    Args:
        value: Raw values.
        stats: Statistics of the feature.
        mode: ``MIN_MAX``, ``QUANTILES``, ``QUANTILE10`` or ``MEAN_STD``.

    Returns:
        Normalized values, or ``None`` if the mode or its statistics are unavailable.
    """
    if mode == "MEAN_STD" and {"mean", "std"} <= stats.keys():
        return (value - stats["mean"]) / (stats["std"] + EPS)
    if mode in RANGE_STATS and set(RANGE_STATS[mode]) <= stats.keys():
        low, high = (stats[s] for s in RANGE_STATS[mode])
        denom = np.where(high - low == 0, EPS, high - low)
        return 2 * (value - low) / denom - 1
    return None


def print_feature(name: str, feature_stats: dict[str, np.ndarray], mode: str | None,
                  labels: list[str]) -> None:
    """Print one feature's per-dimension statistics and flag zero ranges.

    Args:
        name: Feature key.
        feature_stats: Statistics of the feature.
        mode: Normalization mode used by the policy, if known.
        labels: Per-dimension labels (may be empty).
    """
    size = max(v.size for v in feature_stats.values())
    used = RANGE_STATS.get(mode or "", ("mean", "std") if mode == "MEAN_STD" else ())
    cols = [s for s in STAT_NAMES if s in feature_stats]
    print(f"\n{name}  (normalization: {mode or 'unknown'})")
    header = f"  {'dim':<14}" + "".join(
        f"{(s + '*') if s in used else s:>10}" for s in cols
    ) + f"{'range':>10}  note"
    print(header)
    for i in range(size):
        label = labels[i] if i < len(labels) else f"[{i}]"
        row = f"  {label:<14}" + "".join(f"{feature_stats[s][i]:>10.4f}" for s in cols)
        note = ""
        if len(used) == 2 and used[0] in feature_stats and used[1] in feature_stats:
            width = feature_stats[used[1]][i] - feature_stats[used[0]][i]
            row += f"{width:>10.4g}"
            if width == 0:
                note = "ZERO RANGE: any other value normalizes to ~1/eps"
            elif width < NEAR_ZERO_RANGE:
                note = f"NEAR-ZERO RANGE ({width:.1e}): off-constant values normalize huge"
        print(row + "  " + note)


def print_home_check(stats: dict[str, dict[str, np.ndarray]], mode: str, home_name: str) -> None:
    """Print the normalized joint values of a HomeConfig pose.

    Args:
        stats: Statistics per feature.
        mode: Normalization mode for state features.
        home_name: ``HomeConfig`` member name.
    """
    from crisp_gym.config.home import HomeConfig

    if home_name not in HomeConfig.__members__:
        print(f"\nUnknown home pose '{home_name}'. Choose from: {', '.join(HomeConfig.__members__)}")
        return
    home = np.asarray(HomeConfig[home_name].value, dtype=np.float64)
    if JOINTS_KEY not in stats:
        print(f"\nNo '{JOINTS_KEY}' statistics; cannot check home pose.")
        return
    norm = normalize(home, stats[JOINTS_KEY], mode)
    if norm is None:
        print(f"\nCannot normalize with mode {mode}; statistics missing.")
        return
    print(
        f"\nHome pose {home_name} = {home.round(4).tolist()} normalized with {mode} "
        f"(|x| <= 1 is inside the training range)"
    )
    for i, (raw, value) in enumerate(zip(home, norm)):
        flag = "  OUT OF RANGE" if abs(value) > HOME_TOLERANCE else ""
        print(f"  joint[{i}]  raw={raw:>8.4f}  norm={value:>8.3f}{flag}")


def main() -> None:
    """Parse arguments and print the statistics report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", help="Local checkpoint folder or dataset folder.")
    parser.add_argument("--home-config", default=None,
                        help="HomeConfig name (e.g. TOUCH_TABLE_V1) to normalize and check.")
    parser.add_argument("--norm-mode", default=None,
                        choices=["MIN_MAX", "QUANTILES", "QUANTILE10", "MEAN_STD"],
                        help="Mode for state/action when the path is a dataset "
                             "(default MIN_MAX), or to override a checkpoint's mode.")
    parser.add_argument("--all", action="store_true",
                        help="Also print index/timestamp/image features.")
    args = parser.parse_args()

    if args.path is None:
        args.path = input("Path to a local checkpoint or dataset folder: ").strip()
    path = Path(args.path).expanduser()

    if (path / "policy_preprocessor.json").is_file():
        stats, modes = load_checkpoint_stats(path)
        print(f"Checkpoint: {path}")
        config_file = path / "config.json"
        if config_file.is_file():
            print(f"Policy type: {json.loads(config_file.read_text()).get('type')}")
    elif (path / "meta" / "stats.json").is_file():
        stats, modes = load_dataset_stats(path), {}
        print(f"Dataset: {path}")
    else:
        parser.error(f"{path} has neither policy_preprocessor.json nor meta/stats.json")

    if args.norm_mode:
        modes = {"STATE": args.norm_mode, "ACTION": args.norm_mode, **{
            k: v for k, v in modes.items() if k == "VISUAL"}}
    modes.setdefault("STATE", "MIN_MAX")
    modes.setdefault("ACTION", "MIN_MAX")
    print(f"Normalization modes: {modes}  (* = statistics that define the [-1, 1] range)")

    labels = state_labels(stats)
    for name in sorted(stats):
        is_state = name.startswith(STATE_KEY)
        # The sub-features repeat slices of observation.state (labelled below); show them, and
        # index/timestamp/image stats, only with --all.
        is_sub_state = is_state and name != STATE_KEY and STATE_KEY in stats
        if not args.all and (is_sub_state or not (is_state or name == "action")):
            continue
        mode = modes["STATE"] if is_state else modes["ACTION"] if name == "action" else None
        print_feature(name, stats[name], mode, labels if name == STATE_KEY else [])

    if args.home_config:
        print_home_check(stats, modes["STATE"], args.home_config)


if __name__ == "__main__":
    main()
