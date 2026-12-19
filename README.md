# CRISP_GYM

**CRISP_GYM_ITR** is based on **CRISP_GYM** and aims to make fine-tuning and deploying VLAs easy and fast.

## Features

- **Full Support:** Fully supports the CRISP ecosystem and the `CRISP_PY` API.
- **Data Recording:** Records manipulation data in the `LeRobotDataset v3.0` format.
- **Environment & Deployment:** PI0.5 and GR00T N1.7 share one policy environment.

## **Prerequisites**

```jsx
#install pixi 
curl -fsSL https://pixi.sh/install.sh | bash
source ~/.bashrc
```

## Quick Start

```jsx
git clone git@github.com:TzuYuan107/crisp_gym_grp.git
cd crisp_gym_grp

export GIT_LFS_SKIP_SMUDGE=1
```

Create a file named `set_env.sh` and paste the code below into it (or use our default setting). You can also add your own custom configuration paths to this file to suit your local environment.


LeRobot 0.7.0 uses one environment for **PI0.5 and NVIDIA GR00T N1.7**. Use the smaller dataset environment on recording machines. See the [migration and validation notes](docs/lerobot-v0.7.0.md) before reusing a checkpoint.

```bash
# lerobot dataset record env
pixi install -e jazzy-lerobot

# training and deployment (either policy)
pixi install -e jazzy-policy

# deployment with Aegis point-cloud dependencies
pixi install -e jazzy-policy-aegis

# one-time setup for VLSA's point-cloud safety filter (from the repository root)
pixi run -e jazzy-policy-aegis download-groundingdino
# Creates GroundingDINO/, copies GroundingDINO_SwinT_OGC.py, and downloads
# groundingdino_swint_ogc.pth into that folder.
```

Check each environment you installed. A successful import normally produces no output.
`jazzy-policy` replaces the separate PI0.5 and GR00T environments.

```bash
pixi run -e jazzy-lerobot python -c "import crisp_gym"
pixi run -e jazzy-policy python -c "import crisp_gym"
pixi run -e jazzy-policy-aegis python -c "import crisp_gym"

# Check that your configuration loaded correctly
pixi run -e jazzy-lerobot crisp-check-config
```

Once per machine (needs sudo), let ROS 2 receive large camera images such as the 1080p GoPro
stream. Without it, CycloneDDS drops most frames, and `pixi shell` prints a `[dds_buffers] WARNING`.
`scripts/set_env.sh` applies the matching Cyclone setting in every pixi shell. See
[docs/dds-large-images.md](docs/dds-large-images.md).

```bash
sudo bash scripts/dds_buffers.sh install
bash scripts/dds_buffers.sh   # status: should end with "ok"
```

## Dataset Recording

You can start recording your dataset by running the following command:

```bash
# login huggingface, you only do this once
pixi run -e jazzy-lerobot hf auth login 

pixi run -e jazzy-lerobot crisp-record-leader-follower \
   --repo-id huggingface_username/dataset_repo_name --task "the task description" \
   --num-episodes int 
```

Once the recording interface opens, you can select your hardware settings for the teleoperation **leader** and **follower**. For detailed instructions on how to set up your own leader and follower configurations, please check the yaml files in the crisp_gym_grp/crisp_gym/config/envs/general_panda_follower.yaml, crisp_gym_grp/crisp_gym/config/teleop/general_panda_leader.yaml.

**Default setup.** We normally record with this leader and follower:

| Role | Name to select | File |
|---|---|---|
| Leader | `general_panda_leader` | `crisp_gym/config/teleop/general_panda_leader.yaml` |
| Follower | `left_frankagripper_panda` | `crisp_gym/config/envs/left_frankagripper_panda.yaml` |

Deployment uses the same follower config by default (see "Default env config" under Inference).

The follower prompt already suggests `left_frankagripper_panda`. The leader prompt suggests
`right_panda`, a different config that uses the right arm's gripper file
(`grippers/gripper_right.yaml`), so type `general_panda_leader` instead of pressing Enter.
To skip both prompts, pass `--leader-config general_panda_leader --follower-config
left_frankagripper_panda`, or set `LEADER_CONFIG` and `FOLLOWER_CONFIG` at the top of
[record_leader_follower.sh](crisp_gym/scripts/record_leader_follower.sh). That script runs the same
recording with the values set at its top; run it from the repository root:

```bash
pixi run -e jazzy-lerobot bash crisp_gym/scripts/record_leader_follower.sh
```

**Home pose.** The leader and the follower start every episode at the `HomeConfig` pose
(`crisp_gym/config/home.py`) named by `--home-config`, or `HOME_CONFIG` at the top of the script:
`TOUCH_TABLE` by default (`record_gopro.sh`: `UMI_EVAL_20261216`). Both arms also return there
after each episode and at the end. The recording saves the name and the joints in
`meta/crisp_meta.json` under `home_config`. Deploy from the same pose: set the same `HOME_CONFIG`
in the deploy script (see "Home pose" under Inference). The `home_config` in an env YAML is only a
fallback for code that homes without a pose; the record and deploy scripts always name one.

**Rates.** Three rates are involved, and only the first is yours to choose per dataset:

| Rate | Where it is set | Value | What runs at it |
|---|---|---|---|
| Loop | `FPS` in the record/deploy script (`--fps`) | 15 (teleop), 20 (UMI) | One observation, one action, one `env.step`, one recorded frame |
| Target publishing | `robot_config.publish_frequency` in the env YAML (crisp_py default 50) | 50 | crisp_py resends the latest target to the controller |
| Controller | `update_rate` in the robot PC's `pixi_panda_ros2_platform/src/franka_bringup/config/controllers.yaml` | 1000 | The impedance controller computes joint torques |

`FPS` also sets the env's `control_frequency`, so env YAML files leave `control_frequency` out.
It paces nothing itself: it labels the recorded videos, the UMI policy warns if it differs from the
training rate, and VLSA uses it for its first time step. Deploy at the dataset's rate (`fps` in
its `meta/info.json`). Keep `publish_frequency` above `FPS`, so every new target is sent within
one publishing period and none is skipped.

All follower configurations (e.g. `left_frankagripper_panda`, `no_cam_panda`) are YAML files in `crisp_gym/config/envs/`; the name you select is the file name without `.yaml`. The prompt lists them in alphabetical order.

**GoPro on the robot, for UMI training (teleop-umi).** Record with `record_gopro.sh` and the
`gopro_panda_follower` follower instead, then convert the recording. See
[Teleop-umi data](#teleop-umi-data-gopro-on-the-robot).

A follower configuration can also be a Python class, for a config that YAML cannot express (e.g. a value that has to be computed). Subclass `PandaEnvConfig` (or `FrankaEnvConfig` for an FR3) in [manipulator_env_config.py](crisp_gym/envs/manipulator_env_config.py), override the defaults you need, and register it in `STRING_TO_CONFIG`; the comment above `STRING_TO_CONFIG` has a full example. Give it a name that has no YAML file: a registered name takes precedence, and the YAML file with that name is ignored without a warning. Registered classes are listed first in the prompt.

You can use the `--resume` flag to continue recording to an existing dataset. Additionally, use the `--recording-manager-type` argument to choose between `keyboard` or `ros` control. If you select `ros`, you can manage the recording process directly using the buttons on the leader arm.

```bash
pixi run -e jazzy-lerobot crisp-record-leader-follower \
   --repo-id <your_huggingface_account>/<repo_name> --task <the task description> \
   --num-episodes <int> --recording-manager-type "ros"
   
```

When using the ROS manager, you can control the recording using the buttons on the leader arm:

- Press the **Circle** button to start or stop recording an episode.
- Press the **Check** button to save the current recording.
- Press the **Cross** button to delete the current recording.-

![image.png](CRISP_GYM/image.png)

---

## Fine-tuning
We strongly recommend you to train it via docker-style setting.
### Train via Docker
Related filed. Change `<policy>` to the name you want if need new policy in future. Here we support pi05, groot n1.7, diffusion policy (`dp`) and FastWAM (`fastwam`) with one dockerfile.
- `docker/Dockerfile.<policy>`: Define docker environment for policy
- `docker/build_and_run_policy_docker.sh`: Build and run container based on image
- `docker/docker_train_<policy>.sh`: Train specific policy

#### 1. Docker Env Setting (Build image and run container)
PI0.5, GR00T N1.7, Diffusion Policy and FastWAM share **one image** (`Dockerfile.policy` / `policy.def`, installing
`lerobot[pi,groot,diffusion,fastwam,training]==0.7.0`), matching the `jazzy-policy` Pixi environment. Only the
launcher `docker/docker_train_<policy>.sh` differs per policy (dataset/policy IDs and `lerobot-train` arguments).

To simplify the setup, use the provided automation script to build your image and launch the container
(it lists every `docker/Dockerfile.*`):

```bash
# automation script to build your image and launch the container:
./docker/build_and_run_policy_docker.sh
```

#### 2.Train Setting (Build image and run container)
Inside the container, choose one launcher. The container scripts log to Trackio rather than W&B.
Edit `DATASET_REPO` and `POLICY_REPO` directly in `docker/docker_train_pi05.sh` or
`docker/docker_train_groot.sh`; exported repository IDs do not override these values.
```bash
DATASET_REPO=your-huggingface-account/your-dataset-name
POLICY_REPO=your-huggingface-account/your-model-name
```

Training downloads the dataset and base model from, and pushes the trained policy to,
the Hugging Face Hub, so it needs a Hugging Face login with write access. Both launchers
check this by default: if you are not logged in (no saved login and no `HF_TOKEN`), they run
`hf auth login` for you when started from a terminal, or stop with an error when there is
no terminal (e.g. a Slurm job). You can also log in yourself beforehand; note that a
login inside a container is lost when the container is removed. Run one launcher:

```bash
# train script for pi05
./docker/docker_train_pi05.sh
# train script for groot
./docker/docker_train_groot.sh
# train script for diffusion policy
./docker/docker_train_dp.sh
# train script for diffusion policy on UMI handheld data (see "UMI handheld data (FastUMI)")
./docker/docker_train_umi_dp.sh
# train script for FastWAM (needs a large GPU, see "Example: adding FastWAM")
./docker/docker_train_fastwam.sh
```


### Train via Apptainer (`docker/*.sif`)
Related filed. Change `<policy>` to the name you want if need new policy in future. Here we support pi05, groot n1.7, diffusion policy (`dp`) and FastWAM (`fastwam`) with one `.def` file.
- `docker/<policy>.def`: Define apptainer environment for policy
- `docker/build_sif.sh`: Build .sif file based on .def file. Also run sif_common.sif 
- `docker/push_sif.sh`: Push the build .sif file to remote. Allow cluster to download from there.
- `sbatch_policy.sh`: Use slurm to train with apptainer on cluster

#### 1. Apptainer Setting (Build image and run container)
PI0.5, GR00T N1.7, Diffusion Policy and FastWAM share **one def** (`policy.def`, installing
`lerobot[pi,groot,diffusion,fastwam,training]==0.7.0`), matching the `jazzy-policy` Pixi environment.

To simplify the setup, use the provided automation script to build your image and launch the container
(it lists every `docker/~.def*`):

```bash
# automation script to build your image and launch the container:
./docker/build_sif.sh
```
`./docker/build_sif.sh` builds an image from a definition file in `docker/`. It asks
which image to build (every `docker/<name>.def`, currently the shared
[policy.def](docker/policy.def) for PI0.5 and GR00T N1.7) and
whether to run Apptainer directly or through Docker. To support a new policy, add
`docker/<name>.def`; it appears in the menu automatically. The result is
`docker/<name>.sif`, and an existing image is only replaced if you confirm.

- **On the cluster:** choose *Apptainer*. The build uses `--ignore-fakeroot-command`
  to avoid a host/container glibc incompatibility; it still needs suitable
  user-namespace permissions, internet access, and enough temporary and cache space.
- **On a local machine without Apptainer:** choose *Docker*. This runs a
  **privileged** container, so use it only if you trust the builder image.

#### 2. Pass .sif file in Cluster
If the cluster cannot receive file transfers, push the image to an OCI registry
(default GHCR) and pull it on the cluster, which needs only Apptainer.
`./docker/push_sif.sh` asks which built image to push, your registry account, the
registry host (default `ghcr.io`), the tag (default `0.7.0`), and whether to use
Apptainer or Docker.

`<your_account>` is your **GitHub username**. Before pushing, create a GitHub
**personal access token (classic)** at GitHub → Settings → Developer settings →
Personal access tokens → Tokens (classic), with the `write:packages` scope
(`read:packages` is enough for pulling a private image on the cluster). When the
script prompts for a password, paste the token (not your GitHub password).

```bash
# Local machine: answer the prompts, then paste the token when asked for a password
./docker/push_sif.sh

# Cluster: pull into the path used by sbatch_policy.sh (the script prints the exact command)
apptainer pull docker/policy.sif oras://ghcr.io/<your_account>/policy:0.7.0
# example: apptainer pull docker/policy.sif oras://ghcr.io/tzuyuan107/policy:0.7.0
```

A new GHCR package is **private** and GitHub offers no way to change this from the
script, so after the first push of each image make it public once on GitHub
(package → Package settings → Danger Zone → Change visibility; the script prints
the link). Later pushes keep that setting. Otherwise, for a private package, run
`apptainer registry login --username <your_account> oras://ghcr.io` on the cluster first.

See the [migration notes](docs/lerobot-v0.7.0.md#pi05-apptainer-image) for build
prerequisites and image verification.

#### 3. Use slurm to launch training on cluster with apptianer 
For Slurm training (Apptainer), there is no terminal for the login prompt, so the
launcher would stop. Export your Hugging Face token before submitting; `sbatch_policy.sh` forwards `HF_TOKEN` into the container. Use the IDs configured in the policy's `docker/docker_train_<policy>.sh`.
`sbatch_policy.sh` picks the policy from the `POLICY` environment variable (default `pi05`) and runs `docker/docker_train_<policy>.sh` in `docker/<policy>.sif` if that file exists, otherwise in the shared `docker/policy.sif`:

- Set train config in `docker_train_<policy>.sh` (the file must be executable: `chmod +x`)
```bash
DATASET_REPO=huggingface-account/dataset-name
POLICY_REPO=huggingface-account/model-name
OUTPUT_DIR=${OUTPUT_DIR:-/workspace/apptainer_outputs/policy-name}
JOB_NAME=${JOB_NAME:-policy}
```
- Run training with slurm
```bash
export HF_TOKEN=<your Hugging Face token>
# On the cluster, build or pull the LeRobot 0.7.0 Apptainer image first (see below).
mkdir -p .logs # for checking train log
sbatch sbatch_policy.sh                                       # pi05, default
POLICY=groot sbatch --job-name=groot_training sbatch_policy.sh  # GR00T N1.7
POLICY=dp sbatch --job-name=dp_training sbatch_policy.sh        # Diffusion Policy
POLICY=umi_dp sbatch --job-name=umi_dp_training sbatch_policy.sh  # Diffusion Policy, UMI data
# FastWAM: sbatch_policy.sh requests one 24 GB RTX 4090, too small for full fine-tuning.
# Request a larger GPU on the command line (the type name depends on your cluster):
POLICY=fastwam sbatch --job-name=fastwam_training --gres=gpu:<gpu_type>:1 sbatch_policy.sh
```

### Adding a new policy

Replace `<policy>` with your policy name (e.g. `smolvla`). First decide whether the shared image
already covers it:

- **Same dependencies as PI0.5/GR00T** (the usual case): only add
  `docker/docker_train_<policy>.sh` (use `docker_train_pi05.sh` as a template), make it executable
  with `chmod +x docker/docker_train_<policy>.sh` (otherwise `sbatch_policy.sh` fails with
  `FATAL: permission denied`), and list it in the `COPY` line of `docker/Dockerfile.policy`.
  Nothing else changes: `build_sif.sh`,
  `push_sif.sh` and `build_and_run_policy_docker.sh` already offer the shared image, and
  `POLICY=<policy> sbatch sbatch_policy.sh` finds the launcher by name.
- **A new extra that resolves together with current env:** additionally add it to the install line in
  `docker/Dockerfile.policy` and `docker/policy.def` (`lerobot[pi,groot,<extra>,training]==0.7.0`),
  rebuild and re-push the image.
- **Conflicting dependencies** (e.g. a different torch pin): give the policy its own image. Add
  `docker/Dockerfile.<policy>` and `docker/<policy>.def` (use `Dockerfile.policy` / `policy.def`
  as templates) plus the launcher. All scripts discover them automatically
  (`build_sif.sh` lists `*.def`, `build_and_run_policy_docker.sh` lists `Dockerfile.*`, and
  `sbatch_policy.sh` prefers `docker/<policy>.sif` over `policy.sif`).
  Name the `.def` after the policy so `POLICY=<policy>` finds `docker/<policy>.sif`; if the image
  has another name (e.g. `policy-arm64` on GB200), run `IMAGE=<name> POLICY=<policy> sbatch sbatch_policy.sh`.
  `sbatch_policy.sh` prints the chosen image at the start of the job log.

Also check:
- Launchers must use `--trackio.*` (not `--wandb.*`) arguments and keep the Hugging Face
  login check from the existing launchers.
- If dependencies change, update `docker/training-constraints.txt` (shared by all images) and the
  migration notes.
- Optionally add `scripts/train_<policy>.sh` for training outside a container.
- For deployment, check that the policy is covered by the `jazzy-policy` Pixi environment (`pixi.toml`).
- `.sif` files are git-ignored; share a new image through `push_sif.sh` and make its GHCR package public once.

#### Example: adding Diffusion Policy

Diffusion Policy (`--policy.type=diffusion`) was added this way. Unlike pi05/groot it has no pretrained
base model, so it trains from scratch and needs many more steps (e.g. 100k).

1. **Pixi env:** add the extra in `pixi.toml`, then run `pixi install`:
   `lerobot = { version = "==0.7.0", extras = ["training", "pi", "groot", "diffusion"] }`
2. **Docker / Apptainer image:** add `diffusion` to the install line in `docker/Dockerfile.policy`,
   `docker/Dockerfile.policy-arm64` and `docker/policy.def`
   (`lerobot[pi,groot,diffusion,training]==0.7.0`), and add `docker/docker_train_dp.sh` to the `COPY`
   line of the Dockerfiles. Rebuild (and re-push) the image.
3. **Launcher:** `docker/docker_train_dp.sh` runs `lerobot-train` with
   `--policy.type=diffusion --ema.type=warmup` (EMA weights are recommended for diffusion).
   Edit `DATASET_REPO` / `POLICY_REPO`, then run `./docker/docker_train_dp.sh`, or on Slurm
   `POLICY=dp sbatch sbatch_policy.sh`.

#### Example: adding FastWAM

FastWAM (`--policy.type=fastwam`) fits the shared image. Its `fastwam` extra only needs
transformers and diffusers, which `pi`, `groot` and `diffusion` already install. Adding `fastwam`
to `pixi.toml`, `docker/Dockerfile.policy`, `docker/Dockerfile.policy-arm64` and `docker/policy.def`
does not change the installed packages. An image built before this change already trains FastWAM,
because the launchers run from the mounted repository. Rebuild only to have the launcher copied into
the Docker image.

[docker/docker_train_fastwam.sh](docker/docker_train_fastwam.sh) fine-tunes from
`lerobot/fastwam_base`, which is used automatically. Before training, set these at the top of
the file:

- `DATASET_REPO` / `POLICY_REPO`.
- `ACTION_DIM` / `PROPRIO_DIM`: the lengths of `action` and `observation.state` in the dataset's
  `meta/info.json`. The defaults (7 / 20) match `IanHHH698/ian_telop_helloworld_v2`.
- `IMAGE_SIZE`: `[224,448]` for 2 cameras. Each camera is resized to 224 × (448 / number of
  cameras), and the widths must add up exactly, so use `[224,672]` for 3 cameras.
- `LOW_VRAM`: see below.

The first run downloads about 26 GB into the Hugging Face cache: `lerobot/fastwam_base` (12 GB),
the Wan2.2 VAE and UMT5-XXL text encoder (14 GB). None of these repositories is gated. Each
checkpoint holds a ~12 GB model plus the optimizer state, so check your disk quota.

**GPU memory:** full fine-tuning (`LOW_VRAM=false`) trains the ~5B Wan video expert together with
the action expert. By estimate (not measured) this needs an 80 GB-class GPU: the trainable weights
alone are 12 GB in bf16, plus as much again for gradients, the optimizer state and the 11 GB text
encoder. `LOW_VRAM=true` freezes the video
expert, drops the video loss and runs the text encoder on the CPU. Then only the action expert
trains, and each step is slower. It has not been tested on a 24 GB GPU.

---

## Inference

Once you have finished fine-tuning your model or have downloaded a pre-trained policy from the Hugging Face Hub, you can begin running inference to test your policy on the hardware.

Before inference, log in to Hugging Face if you need to access a Hub policy or upload
recorded episodes. Use a token with write access to the dataset repository when pushing
results. A saved login can be reused across Pixi environments.

```bash
# one-time Hugging Face login
pixi run -e jazzy-policy hf auth login

# deploy pi05 policy
# run with sh
# run with
pixi shell -e jazzy-policy-aegis
./crisp_gym/scripts/deploy_vla.sh

# run with command
pixi run -e jazzy-policy crisp-deploy-vla --path <your policy path> --task <the task description> \
--repo-id <your_huggingface_account>/<repo_name>
```

- For VLSA with the point-cloud safety filter, use the `jazzy-policy-aegis` environment
and complete the one-time `download-groundingdino` setup shown above before inference.

- Policy config fields can be overridden with `--policy.<field>=<value>`. The policy runs in
`float32` by default; to use `bfloat16`, add `--policy.dtype=bfloat16` (or set `POLICY_DTYPE="bfloat16"`
in `crisp_gym/scripts/deploy_vla.sh`).

- Use the `vla_config` or `vlsa_config` policy config (`POLICY_CONFIG` in `deploy_vla.sh`).
`default_config` does not apply the checkpoint's normalizer with LeRobot 0.7.0.

- **FastWAM** runs on a 24 GB GPU (measured on an RTX 3090 Ti: 12.6 GB to load, 12.8 GB peak
during inference) with `vla_config` and `POLICY_DTYPE="bfloat16"`. In `float32` the weights alone
are 24 GB. `vla_config` reads the checkpoint into CPU memory before copying it to the GPU; loaded
straight onto the GPU, the 12 GB of weights are held twice and loading runs out of memory. Train
with `LOW_VRAM=true` (or pass `--policy.text_encoder_device=cpu` at deployment) so the 11 GB
UMT5-XXL text encoder stays on the CPU.

- **Default env config:** we deploy with `left_frankagripper_panda`
(`crisp_gym/config/envs/left_frankagripper_panda.yaml`), the same follower config we record with
(see "Default setup" under Dataset Recording). When `--env-config` is not given (`ENV_CONFIG=""`
in `deploy_vla.sh`), the prompt suggests it, so press Enter. To skip the prompt, pass
`--env-config left_frankagripper_panda` or set `ENV_CONFIG="left_frankagripper_panda"`.

- **Use the same env config as for recording.** The env config (`--env-config`, or `ENV_CONFIG` in
`deploy_vla.sh`; by default `crisp_gym/config/envs/left_frankagripper_panda.yaml`) decides how each
observation is computed. A policy only works if it gets inputs computed the same way as its
training data. A mismatch raises no error. The robot just behaves strangely. The dataset records
the env config used for recording in `meta/crisp_meta.json`. At start-up, deployment compares it
with your env and logs `Mismatch in metadata for key '...'` for each difference. Fix these before
deploying.

  Example: `gripper_mode`. With `absolute_binary`, the gripper state is 0.0 or 1.0 (open/closing).
  With `absolute_continuous`, it is the finger position in metres. A dataset recorded with
  `absolute_binary` where the gripper never closed has a gripper state of exactly 0 in every frame.
  Deploying it with `absolute_continuous` fed in 0.0004, which the normalizer scaled to about 80000,
  and Diffusion Policy drove out of the workspace. `general_panda_follower.yaml` now uses
  `gripper_mode: "absolute_binary"` to match `IanHHH698/ian_telop_helloworld_v2`.

- **Home pose:** `--home-config <name>` chooses the `HomeConfig` pose
(`crisp_gym/config/home.py`) that the robot returns to before and after each episode. The default
is `TOUCH_TABLE`. In `deploy_vla.sh`, set `HOME_CONFIG`. Start from the pose the training
dataset was recorded with: a different start pose puts the joints outside the training range, and
a policy such as Diffusion Policy then fails. Use `TOUCH_TABLE_V1` for policies trained on
`IanHHH698/ian_telop_helloworld_v2`. To add a pose, define it in `home.py` and add it to the
`HomeConfig` enum. A recording names its pose in `meta/crisp_meta.json` (`home_config.name`).
Older recordings from this repository have no such entry: they started at `TOUCH_TABLE`
(`record_leader_follower.sh`) or `GOPRO` (`record_gopro.sh`).

```bash
pixi run -e jazzy-policy crisp-deploy-vla --policy-config vla_config \
  --home-config TOUCH_TABLE_V1 --path <your policy path> --repo-id <account>/<repo_name>
```

- **Rate:** set `FPS` in the deploy script to the training dataset's `fps` (`meta/info.json`). It
is the loop rate and also the env's `control_frequency` (see "Rates" under Dataset Recording).

### Debugging a policy that behaves strangely

If a policy moves somewhere unexpected (for example straight up and out of the workspace),
its inputs are often outside the range it was trained on. Two tools help you check this.

#### 1. Check a checkpoint before deploying: `inspect_policy_stats.sh`

Every checkpoint stores the statistics of its training dataset, which its normalizer uses to
scale inputs to about [-1, 1]. [inspect_policy_stats.sh](crisp_gym/scripts/inspect_policy_stats.sh)
prints these statistics. It does not need the robot or a GPU.

```bash
pixi run -e jazzy-policy bash crisp_gym/scripts/inspect_policy_stats.sh
```

1. It lists every checkpoint under `models/` and `outputs/`: every folder that contains
   `policy_preprocessor.json`. Enter a number to choose one. You can also type a path to a
   checkpoint, or to a local LeRobot dataset folder that contains `meta/stats.json`.
2. It lists the home poses in `crisp_gym/config/home.py` and asks which one to check. Press Enter to skip.

The output contains:

- **Normalization modes**, per feature type (`MIN_MAX`, `QUANTILES`, `MEAN_STD`, ...).
- **One table each for `action` and `observation.state`**, with min, max, q01, q99, mean and std
  per dimension, and labels such as `cartesian[3]`, `gripper` and `joints[6]`. A `*` marks the
  pair of statistics the normalizer uses, and the `range` column is the width of that pair.
- **`ZERO RANGE` / `NEAR-ZERO RANGE` notes.** They mark a dimension that never changed in the
  dataset, for example a gripper that never closed. Any deploy-time value that differs from that
  constant normalizes to a huge number. Usually this means the env config differs from the one used
  for recording (see "Use the same env config as for recording" above).
- **The home pose check**, if you chose a pose. It shows each joint's normalized value. A joint
  marked `OUT OF RANGE` means the robot would start outside the training data.

```
Home pose TOUCH_TABLE_V1 = [0.0, 0.066, 0.04, -2.9, 0.0, 2.9, 0.8] normalized with MIN_MAX
  joint[0]  raw=  0.0000  norm=   0.664
  joint[4]  raw=  0.0000  norm=  -0.910
  ...
```

At the top of the script, `SEARCH_DIRS` sets where to look for checkpoints, and `SHOW_ALL=true`
also prints the per-sub-feature, index, timestamp and image statistics. To skip the prompts, call
the Python script directly:

```bash
pixi run -e jazzy-policy python crisp_gym/scripts/inspect_policy_stats.py \
  models/<checkpoint> --home-config TOUCH_TABLE_V1
```

#### 2. Log the policy inputs during deployment: `DEBUG_NORM`

In [deploy_vla.sh](crisp_gym/scripts/deploy_vla.sh), set:

```bash
DEBUG_NORM=true    # default: false
```

Then the inference worker (`vla_config` / `VlaLerobotPolicy`) logs a `[NormDebug]` block for the
first 5 steps of each episode, then every 30th step. Each block shows:

- `raw state` / `norm state`: `observation.state` before and after the normalizer;
- `action norm`: the policy output, in normalized space;
- `action env`: the action actually sent to the robot;
- `OUT OF RANGE`: present only if a normalized state value has |x| > 1.5. The block is then a
  `WARNING` that lists the dimension, for example `joint[6]: raw=0.669 -> norm=-7.1`.

When running `deploy_vla.py` without the shell script, export `CRISP_DEBUG_NORMALIZATION=1` instead.

Values slightly above 1.5 can be harmless; values in the tens or more are not. Some policies,
such as GR00T, normalize inside their own processor step and leave `observation.state` raw. The
log detects this: its preprocessor has no `NormalizerProcessorStep`, so it shows
`range check skipped: policy normalizes internally` and prints no `OUT OF RANGE` warnings. See the
[migration notes](docs/lerobot-v0.7.0.md) for a worked example.

### CRISP_PY

`crisp_py` provides the Python API for controlling the robot, as well as configurations for controller parameters and equipment. Currently, the `crisp_py` version used in this repository is `crisp_py_ITR`. You can also import your own version by replacing the link in the `pixi.toml` file.

```xml
crisp-python = { git = "[https://github.com/brianchang1025/crisp_py_panda](https://github.com/brianchang1025/crisp_py_panda)"}
```

## UMI handheld data (FastUMI)

Policies trained on FastUMI handheld data (GoPro + T265) use UMI's relative-pose
representation: poses relative to the current pose, plus the rotation relative to the episode
start. The dataset on the Hub keeps absolute poses (FastUMI's `convert_zarr_to_lerobot.sh`).
The transform runs on the fly during training and at deploy. Design, decisions and tests:
[docs/umi-lerobot.md](docs/umi-lerobot.md).

```bash
# train: lerobot-train with the UMI dataset wrapper (edit DATASET_REPO / POLICY_REPO / OUTPUT_DIR)
POLICY=umi_dp sbatch sbatch_policy.sh
# deploy: deploy_vla.py with the umi_lerobot_policy and the umi_gopro_panda env (FPS=20)
pixi shell -e jazzy-policy
./crisp_gym/scripts/deploy_umi.sh
# optional: convert teleop-umi recordings (record_gopro.sh) to the same schema for co-training
pixi run -e jazzy-lerobot bash crisp_gym/scripts/convert_teleop_umi.sh
```

- The policy's gripper value is 0 = open, 1 = closed, as in teleop. At deploy, UMI's trend-aware
  gripper logic (`eval_real.py -gb -gtao`) turns the continuous prediction into open/close
  commands. Thresholds are in `crisp_gym/config/policy/umi/umi_config.yaml`.
- The policy predicts poses relative to the gripper. The deploy sends them as per-step changes
  that the env adds to its last target, as for teleop-trained policies (`use_relative_actions:
  true` in `umi_gopro_panda.yaml`, which also uses the teleop follower's 6 s homing).
  With `false` it sends absolute poses built on the measured pose at each prediction, as UMI's
  `eval_real.py`; with that, the arm did not follow small rotations and missed the cup. The env
  needs `orientation_representation: angle_axis`; the policy checks it at start-up and logs a
  warning when the target gets more than 5 cm or 15° from the arm.
- The UMI env has its own, stiffer controller gains, chosen by `from_yaml` in
  `umi_gopro_panda.yaml`: `crisp_gym/config/control/umi_cartesian_impedance_clipped.yaml` (crisp's
  clipped gains, the current one) or `umi_cartesian_impedance_stiffer.yaml`. To try other gains, copy
  `umi_cartesian_impedance.yaml` (crisp's defaults) under a new name and point the env YAML at
  it. A file named like one of crisp_py's has no effect: crisp_py's file is used instead.
- Gripper mask, as in UMI: train on masked images (FastUMI: mask the zarr with UMI's
  `scripts/mask_and_reencode_fastumi_zarr.py`, then convert it; teleop-umi: the converter masks by
  default). The deploy masks live images the same way; set `GRIPPER_MASK=false` in
  `deploy_umi.sh` only for policies trained on unmasked images.
- Each episode starts at `HOME_CONFIG` in `deploy_umi.sh` (default `UMI_EVAL_20261216`, the
  `--home_joints` of the 2026-12-16 UMI eval; `UMI_EVAL` is the November one), with the gripper
  open: the policy opens it after homing (`open_gripper_on_reset` in `umi_config.yaml`).
- Each predicted chunk holds the poses t+1 … t+15. The robot executes t+8 … t+15
  (`ACTION_OFFSET_STEPS=7` in `deploy_umi.sh`, `action_offset_steps` in `umi_config.yaml`), as
  UMI's `eval_real.py` does after its latency handling. With absolute targets, executing
  t+1 … t+8 (`0`) kept them within a few mm of the arm, and it crawled. With the per-step changes,
  the offset only selects which part of each chunk runs: compare 7 and 0.

### Teleop-umi data (GoPro on the robot)

Teleop-umi data is recorded by leader-follower teleop with the GoPro mounted on the Franka
gripper, instead of with the handheld FastUMI gripper. `record_gopro.sh` writes an ordinary crisp
teleop dataset, like `record_leader_follower.sh`: the Euler pose of `panda_hand_tcp`, delta
actions and the 1080×1920 image. The converter turns it into UMI data, so the pipeline depends on
whether you run it:

| | **A. UMI pipeline (recommended)** | B. crisp teleop pipeline |
|---|---|---|
| Record | `record_gopro.sh` | `record_gopro.sh` |
| Convert | `convert_teleop_umi.sh` | none |
| Train | `docker/docker_train_umi_dp.sh` | `docker/docker_train_dp.sh` |
| Deploy | `deploy_umi.sh` | `deploy_vla.sh` with `ENV_CONFIG="gopro_panda_follower"` |
| Can be merged with FastUMI data | yes | no |

Pipeline A:

```bash
# 1. Record: in record_gopro.sh set FOLLOWER_CONFIG="gopro_panda_follower", FPS=20 and
#    HOME_CONFIG equal to deploy_umi.sh's (both UMI_EVAL_20261216)
pixi run -e jazzy-lerobot bash crisp_gym/scripts/record_gopro.sh
# 2. Convert: in convert_teleop_umi.sh set SRC_REPO_ID (the recording) and DST_REPO_ID;
#    PUSH_TO_HUB=true if you train on the cluster
pixi run -e jazzy-lerobot bash crisp_gym/scripts/convert_teleop_umi.sh
# 3. Train: in docker/docker_train_umi_dp.sh set DATASET_REPO to DST_REPO_ID
POLICY=umi_dp sbatch sbatch_policy.sh
# 4. Deploy
pixi shell -e jazzy-policy
./crisp_gym/scripts/deploy_umi.sh
```

- If `FOLLOWER_CONFIG` is left empty, the prompt suggests `general_panda_follower`, which has no
  GoPro camera.
- Record at 1080×1920 (`gopro_panda_follower.yaml`). The converter crops and resizes to 224×224
  and masks the gripper, as FastUMI's `data_processing_tcp_to_dp.py` and mask step do. Only the
  deploy env (`umi_gopro_panda.yaml`) asks for 224×224, because the live image goes straight
  into the policy.
- After conversion the dataset has FastUMI's layout: the absolute UMI TCP pose (axis-angle), the
  gripper opening fraction (1 = open) and `action` = next state. The pose comes from the Franka in
  the robot base frame instead of from the T265. Training makes every pose relative to the
  current one, so the frame cancels and both sources can be merged.
- `record_gopro.sh` uploads the raw recording as a private dataset. The converter uploads with
  your Hub account's default visibility, usually public.
- Keep `EE_TO_TCP_XYZ` in `convert_teleop_umi.sh` equal to `ee_to_tcp_xyz` in `umi_config.yaml`.

Details, the comparison with FastUMI data and checks before training:
[docs/umi-lerobot.md](docs/umi-lerobot.md#teleop-umi-data-which-pipeline-to-follow).

## Acknowledgements

This project is built based on `CRISP_GYM` and `CRISP_PY`. Check their official project website for more detailed information and instructions on how to modify your own CRISP version.

**CRISP :** https://learnsyslab.github.io/crisp_controllers/