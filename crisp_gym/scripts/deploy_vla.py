"""Script showcasing how to record data in Lerobot Format."""

import argparse
import datetime
import logging
import multiprocessing as mp
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

import crisp_gym  # noqa: F401
from crisp_gym.config.home import HomeConfig
from crisp_gym.envs.manipulator_env import make_env
from crisp_gym.envs.manipulator_env_config import list_env_configs
from crisp_gym.policy import make_policy
from crisp_gym.policy.policy import list_policy_configs
from crisp_gym.record.evaluate import Evaluator
from crisp_gym.record.recording_manager import make_recording_manager
from crisp_gym.util import prompt
from crisp_gym.util.gripper_command import open_gripper
from crisp_gym.util.lerobot_features import get_features
from crisp_gym.util.setup_logger import setup_logging


def main():
    """Deploy a pretrained policy and record deployment data in Lerobot Format."""
    parser = argparse.ArgumentParser(
        description="Deploy a pretrained policy and record data in Lerobot Format"
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Repository ID for the dataset",
    )
    parser.add_argument(
        "--robot-type",
        type=str,
        default="panda",
        help="Type of robot being used.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["pick the cube"],
        help="List of task descriptions to record data for, e.g. 'clean red' 'clean green'",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second for recording",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to record",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume recording of an already existing dataset",
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to push the dataset to the Hugging Face Hub.",
    )
    parser.add_argument(
        "--recording-manager-type",
        type=str,
        default="keyboard",
        help="Type of recording manager to use. Currently only 'keyboard' and 'ros' are supported.",
    )
    parser.add_argument(
        "--joint-control",
        action="store_true",
        help="Whether to use joint control for the robot.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logger level.",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Path to the pretrained model (if not provided, a prompt will ask you to select one from 'outputs/train')",
    )
    parser.add_argument(
        "--env-config",
        type=str,
        default=None,
        help="Configuration name for the follower robot. You can define your own configurations, please check https://utiasdsl.github.io/crisp_controllers/misc/create_own_config/.",
    )
    parser.add_argument(
        "--policy-config",
        type=str,
        default=None,
        help="Path to a custom policy configuration file (YAML). If not provided, the default configuration for the selected policy will be used.",
    )
    parser.add_argument(
        "--env-namespace",
        type=str,
        default=None,
        help="Namespace for the follower robot. This is used to identify the robot in the ROS ecosystem.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=False,
        help="Whether to evaluate the performance of the model after each episode.",
    )
    parser.add_argument(
        "--policy-source",
        choices=["hf", "local"],
        default=None,
        help="Whether to load the pretrained model from the Hugging Face Hub or from a local path.",
    )
    parser.add_argument(
        "--home-config-noise",
        type=float,
        default=0.0,
        help="Noise to add to the home configuration when homing the robots to randomize the position a bit.",
    )
    parser.add_argument(
        "--home-config",
        type=str,
        default="TOUCH_TABLE",
        choices=[member.name for member in HomeConfig],
        help="Home pose (HomeConfig member) the robot starts each episode from.",
    )

    args, extra_args = parser.parse_known_args()
    policy_overrides = {}
    for extra in extra_args:
        key, sep, value = extra.partition("=")
        if not (key.startswith("--policy.") and sep):
            parser.error(f"unrecognized argument: {extra}")
        policy_overrides[key.removeprefix("--policy.")] = value
    logger = logging.getLogger(__name__)
    setup_logging(level=args.log_level)
    if policy_overrides:
        logger.info(f"Policy overrides: {policy_overrides}")

    logger.info("-" * 40)
    logger.info("Arguments:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg:<30}: {value}")
    logger.info("-" * 40)

    if args.repo_id is None:
        args.repo_id = prompt.prompt(
            "Please enter the repository ID for the dataset (e.g., 'username/dataset_name'):",
        )
        logger.info(f"Using repository ID: {args.repo_id}")

    if args.policy_source is None:
        args.policy_source = prompt.prompt(
            "Please enter the source of the policy (either 'hf' or 'local'):",
            options=["hf", "local"],
            default="hf",
        )

    if args.policy_source == "hf":
        args.path = prompt.prompt(
            "Please enter the Hugging Face repository ID for the pretrained model (e.g., 'username/model_name'):",
        )
        logger.info(f"Using Hugging Face repository ID: {args.path}")
        snapshot_download(repo_id=args.path, local_dir=f"./models/{args.path.split('/')[-1]}")
        args.path = f"./models/{args.path.split('/')[-1]}"
        logger.info(f"Model downloaded to: {args.path}")

    elif args.policy_source == "local":
        # 1. Ask for manual input first
        manual_path = prompt.prompt(
            "Enter a custom path to a model (or press Enter to see a list of local models):",
            default="",
        )

        if manual_path.strip():
            # User typed something, use it directly
            args.path = manual_path.strip()
            logger.info(f"Using manually entered path: {args.path}")
        else:
            # 2. User pressed Enter, trigger the search logic
            models_path = Path("models")
            outputs_path = Path("outputs")
            all_models = []

            if models_path.exists() or outputs_path.exists():
                # Search 'models' for weight files
                if models_path.is_dir():
                    for weight_file in models_path.glob("**/*.safetensors"):
                        all_models.append(weight_file.parent)

                # Search 'outputs' for specific training folders
                if outputs_path.is_dir():
                    for pm_folder in outputs_path.glob("**/pretrained_model"):
                        if pm_folder.is_dir():
                            all_models.append(pm_folder)

                # Clean duplicates and sort
                all_models_name = sorted(
                    list(set(str(model) for model in all_models)), key=lambda x: x.lower()
                )

                args.path = prompt.prompt(
                    message="Please select a model to use for deployment:",
                    options=all_models_name,
                    default=all_models_name[0] if all_models_name else None,
                )
                logger.info(f"Using model path: {args.path}")

            else:
                logger.error("'outputs' and 'models' directories do not exist.")
                logger.error(
                    "Please provide a valid path to the model using --path or create a new one."
                )
                exit(1)

    if args.env_namespace is None:
        args.env_namespace = prompt.prompt(
            "Please enter the follower robot namespace (e.g., 'left', 'right', ...)",
            default="left",
        )
        logger.info(f"Using follower namespace: {args.env_namespace}")

    if args.env_config is None:
        follower_configs = list_env_configs()
        args.env_config = prompt.prompt(
            "Please enter the follower robot configuration name.",
            options=follower_configs,
            default="left_frankagripper_panda",
        )
        logger.info(f"Using follower configuration: {args.env_config}")

    if args.policy_config is None:
        policy_configs = list_policy_configs()
        args.policy_config = prompt.prompt(
            "Please select the policy configuration to use.",
            options=policy_configs,
            default=policy_configs[1],
        )

    if args.evaluate:
        logger.info("Evaluation mode enabled. Will evaluate the performance after each episode.")
        datetime_now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        evaluation_file = (
            prompt.prompt(
                "Please enter the output file for evaluation results",
                default=f"evaluation_results_{args.path.replace('/', '_')}_{datetime_now}",
            )
            + ".csv"
        )
    else:
        evaluation_file = "evaluation_results.csv"

    home_config = HomeConfig[args.home_config]

    policy = None
    try:
        ctrl_type = "cartesian" if not args.joint_control else "joint"
        env = make_env(
            args.env_config,
            control_type=ctrl_type,
            namespace=args.env_namespace,
            # The loop rate is --fps; the env's control_frequency only labels it.
            control_frequency=float(args.fps),
        )

        # %% Prepare the dataset
        features = get_features(env)

        evaluator = Evaluator(output_file="eval/" + evaluation_file)

        recording_manager = make_recording_manager(
            recording_manager_type=args.recording_manager_type,
            features=features,
            repo_id=args.repo_id,
            robot_type=args.robot_type,
            num_episodes=args.num_episodes,
            fps=args.fps,
            resume=args.resume,
            push_to_hub=args.push_to_hub,
        )
        recording_manager.wait_until_ready()

        # %% Set up multiprocessing for policy inference
        logger.info("Setting up the policy.")
        policy = make_policy(
            name_or_config_name=args.policy_config,
            pretrained_path=args.path,
            env=env,
            overrides=policy_overrides,
        )

        logger.info("Homing robot before starting with recording.")

        env.robot.home(home_config=home_config.randomize(noise=args.home_config_noise))
        # env.home()
        env.reset()

        tasks = list(args.tasks)

        def on_start():
            """Hook function to be called when starting a new episode."""
            env.robot.reset_targets()
            env.robot.home(
                blocking=False, home_config=home_config.randomize(noise=args.home_config_noise)
            )
            # env.robot.home(blocking=True)
            env.reset()
            policy.reset()
            evaluator.start_timer()

        def in_process():
            env.robot.robot_mode_monitor()

        def on_end():
            """Hook function to be called when stopping the recording."""
            if hasattr(policy, "safety_filter"):
                # Flush this episode's debug artifacts (obstacle_points.ply, trajectory.png)
                # now, at the real end of the episode -- otherwise they're only written when
                # the *next* episode starts or the whole run shuts down cleanly, so the most
                # recent episode's files go missing if you stop between runs.
                policy.safety_filter.finalize()
            env.robot.reset_targets()
            # Blocking (not blocking=False like on_start's) -- the next episode's
            # policy.make_data_fn() (deploy_vla.py's main loop, called right after this hook
            # resolves) runs SafetyFilter.reset()'s obstacle re-detection synchronously, using
            # whatever the camera sees *right then* and whatever end-effector pose is current
            # *right then* (to seed z_fixed's initial direction). A non-blocking home here let
            # both of those be captured mid-transit -- gripper still moving through/near the
            # camera's view of the obstacle, ee_pose not yet settled -- instead of at the actual
            # home position. Blocking here guarantees the robot has genuinely arrived before any
            # of that happens, at the cost of delaying the evaluate() prompt below by however
            # long homing takes.
            env.robot.home(
                blocking=True, home_config=home_config.randomize(noise=args.home_config_noise)
            )
            # Not the one-shot Gripper.open(): it publishes "open" once, and crisp_py keeps
            # re-publishing the episode's last close command, which closes the gripper again
            # (docs/umi-lerobot.md, F7).
            open_gripper(env.gripper)

            logger.info("Waiting for user to decide on success/failure if evaluating...")
            if recording_manager.state != "exit":
                evaluator.evaluate(episode=recording_manager.episode_count)

        with evaluator.start_eval(overwrite=True, activate=args.evaluate):
            with recording_manager:
                while not recording_manager.done():
                    logger.info(
                        f"→ Episode {recording_manager.episode_count + 1} / {recording_manager.num_episodes}"
                    )

                    task = (
                        tasks[np.random.randint(0, len(tasks))] if tasks else "No task specified."
                    )
                    logger.info(f"▷ Task: {task}")

                    recording_manager.record_episode(
                        data_fn=policy.make_data_fn(task_description=task),
                        task=task,
                        on_start=on_start,
                        in_process=in_process,
                        on_end=on_end,
                    )

                    logger.info("Episode finished.")

        # Shutdown inference process
        logger.info("Shutting down inference process.")
        policy.shutdown()

        logger.info("Homing robot.")
        env.robot.home(
            blocking=False, home_config=home_config.randomize(noise=args.home_config_noise)
        )

        logger.info("Closing the environment.")
        env.close()

        logger.info("Finished recording.")
    except Exception as e:
        logger.exception(e)
        if policy is not None:
            policy.shutdown()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
        logger = logging.getLogger(__name__)
        logger.debug("Multiprocessing start method set to 'spawn'")
    except RuntimeError:
        pass
    main()
