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

## Dataset Recording

You can start recording your dataset by running the following command:

```bash
# login huggingface, you only do this once
pixi run -e jazzy-lerobot hf auth login 

pixi run -e jazzy-lerobot crisp-record-leader-follower \
   --repo-id huggingface_username/dataset_repo_name --task "the task description" \
   --num-episodes int 
```

Once the recording interface opens, you can select your hardware settings for the teleoperation **leader** and **follower**. For detailed instructions on how to set up your own leader and follower configurations, please check the yaml files in the crisp_gym_grp/crisp_gym/config/envs/general_panda_follower.yaml and crisp_gym_grp/crisp_gym/config/teleop/general_panda_leader.yaml.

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
Related filed. Change `<policy>` to the name you want if need new policy in future. Here we support pi05, groot n1.7 and diffusion policy (`dp`) with one dockerfile.
- `docker/Dockerfile.<policy>`: Define docker environment for policy
- `docker/build_and_run_policy_docker.sh`: Build and run container based on image
- `docker/docker_train_<policy>.sh`: Train specific policy

#### 1. Docker Env Setting (Build image and run container)
PI0.5, GR00T N1.7 and Diffusion Policy share **one image** (`Dockerfile.policy` / `policy.def`, installing
`lerobot[pi,groot,diffusion,training]==0.7.0`), matching the `jazzy-policy` Pixi environment. Only the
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
```


### Train via Apptainer (`docker/*.sif`)
Related filed. Change `<policy>` to the name you want if need new policy in future. Here we support pi05, groot n1.7 and diffusion policy (`dp`) with one `.def` file.
- `docker/<policy>.def`: Define apptainer environment for policy
- `docker/build_sif.sh`: Build .sif file based on .def file. Also run sif_common.sif 
- `docker/push_sif.sh`: Push the build .sif file to remote. Allow cluster to download from there.
- `sbatch_policy.sh`: Use slurm to train with apptainer on cluster

#### 1. Apptainer Setting (Build image and run container)
PI0.5, GR00T N1.7 and Diffusion Policy share **one def** (`policy.def`, installing
`lerobot[pi,groot,diffusion,training]==0.7.0`), matching the `jazzy-policy` Pixi environment.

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

- Set train config in `docker_train_<policy>.sh`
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
```

### Adding a new policy

Replace `<policy>` with your policy name (e.g. `smolvla`). First decide whether the shared image
already covers it:

- **Same dependencies as PI0.5/GR00T** (the usual case): only add
  `docker/docker_train_<policy>.sh` (use `docker_train_pi05.sh` as a template) and list it in the
  `COPY` line of `docker/Dockerfile.policy`. Nothing else changes: `build_sif.sh`,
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

### CRISP_PY

`crisp_py` provides the Python API for controlling the robot, as well as configurations for controller parameters and equipment. Currently, the `crisp_py` version used in this repository is `crisp_py_ITR`. You can also import your own version by replacing the link in the `pixi.toml` file.

```xml
crisp-python = { git = "[https://github.com/brianchang1025/crisp_py_panda](https://github.com/brianchang1025/crisp_py_panda)"}
```

## Acknowledgements

This project is built based on `CRISP_GYM` and `CRISP_PY`. Check their official project website for more detailed information and instructions on how to modify your own CRISP version.

**CRISP :** https://learnsyslab.github.io/crisp_controllers/