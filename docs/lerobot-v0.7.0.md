# LeRobot 0.4.4 → 0.7.0 migration

## Decision and installation

**Merge the policy environments, not the recording and policy environments.** In [v0.4.4](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml) `pi` used a Transformers Git fork and explicitly conflicted with `groot`. In the [v0.7.0 manifest](https://github.com/huggingface/lerobot/blob/v0.7.0/pyproject.toml), both use `transformers-dep` (`>=5.22,<5.23`). Both policy classes actually load together. Recording needs dataset/video support but not those models; point-cloud deployment additionally needs Aegis.

| Previous environment | Replacement | Purpose |
|---|---|---|
| `jazzy-lerobot` | `jazzy-lerobot` | Recording, dataset tools; `lerobot[dataset]` |
| `jazzy-pi05`, `jazzy-groot` | `jazzy-policy` | Training and deployment; `lerobot[training,pi,groot]` |
| `jazzy-pi05-aegis`, `jazzy-groot-aegis` | `jazzy-policy-aegis` | Either policy with point-cloud safety dependencies |

The plain `jazzy` and `dev` environments remain. Use Pixi from the repo root:

```sh
pixi install --locked -e jazzy-lerobot
pixi install --locked -e jazzy-policy
pixi install --locked -e jazzy-policy-aegis
```

All three environments installed on Linux x86-64 with Pixi 0.84.2. [pixi.lock](../pixi.lock) is the new reproducible solve; `pixi.lock.bak` is **not** an input lock. Post-link scripts for Graphviz/GTK were skipped by Pixi's default policy; no system configuration was changed.

### Dependency changes

| Area | 0.7.0 decision and evidence |
|---|---|
| Python / numeric stack | Upstream now requires Python ≥3.12; Jazzy already uses 3.12. Keep NumPy ≥2,<2.3. The local SciPy ceiling overlaps the `pi` minimum (≥1.14). |
| Distribution | Use the [published 0.7.0 wheel](https://pypi.org/project/lerobot/0.7.0/). Datasets and training are now extras, not implicit core dependencies. `groot` already brings PEFT. |
| GPU / video | Remove local torch/torchvision/torchcodec and Transformers-fork pins; GR00T no longer declares flash-attn, so remove its build-isolation exception, wheel, CUDA toolkit and NVIDIA channel. The installed stack has torch 2.15.0, torchvision 0.29.2, torchcodec 0.17.0, Transformers 5.22.2, PEFT 0.22.0 and datasets 5.2.0. No custom flash-attn build or N1.5 tokenizer-cache patch. |
| ROS / Python overlap | Align conda's OpenCV (<4.14), Pillow (<14), packaging (<27), setuptools (<85) and CMake (<4.2) with the upstream ranges. ROS cv-bridge and the recorder use OpenCV 4.13.0. Keep conda `pynput` for the local recording manager. |
| Training telemetry | `training` includes Accelerate and Trackio, not W&B. Host scripts disable logging; container scripts use Trackio. |

### Training telemetry: W&B → Trackio

The [v0.7.0 release notes](https://github.com/huggingface/lerobot/releases/tag/v0.7.0) list this as a breaking training change: Weights & Biases is replaced by Trackio, and the `training` extra installs `trackio`.

| 0.4.4 | 0.7.0 |
|---|---|
| `--wandb.enable=true` | `--trackio.enable=true` |
| `--wandb.disable_artifact=...` | `--trackio.disable_artifact=...` |
| `--wandb.entity`, `--wandb.mode` | No equivalent |

- Remote jobs with tracking need `--trackio.space_id`.
- Checkpoints are no longer uploaded as artifacts by default.
- `docker/docker_train_pi05.sh` and `docker/docker_train_groot.sh` already use `--trackio.*`.
- **Do not mix interfaces.** An image or environment that still has the pre-0.7.0 training CLI rejects `--trackio.*`.

## Policy Apptainer image (PI0.5 and GR00T N1.7)

For Apptainer training, build the image before submitting the Slurm job. From
the repository root:

```bash
# Optional (cluster): choose locations with enough space for the build and downloads.
export APPTAINER_TMPDIR=/path/to/large/tmp
export APPTAINER_CACHEDIR=/path/to/large/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
./docker/build_sif.sh
```

[build_sif.sh](../docker/build_sif.sh) is interactive. It lists every
`docker/<name>.def` and asks which to build: [policy.def](../docker/policy.def) gives
`docker/policy.sif`, the single image for both PI0.5 and GR00T N1.7. A new `.def` appears
in the menu with no script changes. It then asks
whether to run Apptainer on this machine or through Docker. If `docker/<name>.sif`
already exists you must confirm the replacement, and the existing image is
retained if the build fails.

- **Apptainer (cluster):** uses `--ignore-fakeroot-command` to avoid injecting a host
  fakeroot library that can require a newer glibc than the Ubuntu 22.04 image. This
  does not require sudo if the cluster permits the necessary user namespaces, but may
  fail if its fakeroot configuration is insufficient; ask the cluster administrator
  or use the Docker option.
- **Docker (local):** Docker must be installed and able to run privileged containers.
  The build runs the `kaczmarj/apptainer:latest` builder with `--privileged` and
  mounts the repository; only use it if you trust that image. It needs internet
  access and substantial free space in Docker's storage and the repository
  filesystem. A local `APPTAINER_TMPDIR` or `APPTAINER_CACHEDIR` is not passed into
  the Docker builder.

### One image for both policies

[policy.def](../docker/policy.def) and [Dockerfile.policy](../docker/Dockerfile.policy) install
`lerobot[pi,groot,diffusion,fastwam,training]==0.7.0` under [training-constraints.txt](../docker/training-constraints.txt)
(ffmpeg 8 PPA), mirroring the `jazzy-policy` Pixi environment. The v0.4.4 separate images were needed
because `pi` and `groot` conflicted; in 0.7.0 both share `transformers-dep`, so the Dockerfiles
differed only in the extra. Policy-specific settings live in
`docker/docker_train_<policy>.sh`. [sbatch_policy.sh](../sbatch_policy.sh) selects the policy with
`POLICY` (default `pi05`) and runs `docker/docker_train_<policy>.sh` in `docker/<policy>.sif` if it
exists, else in `docker/policy.sif`: `POLICY=groot sbatch --job-name=groot_training sbatch_policy.sh`.

**Adding a policy:** with the same dependencies, only add `docker/docker_train_<policy>.sh` and list
it in the `COPY` line of `Dockerfile.policy`. For a new compatible extra, add it to the install line
in `Dockerfile.policy` and `policy.def` and rebuild. Only for conflicting dependencies add
`Dockerfile.<policy>` and `<policy>.def`; the build scripts and `sbatch_policy.sh` find them
automatically. See the README section "Adding a new policy".

### Adding FastWAM (`docker/docker_train_fastwam.sh`)

- **Fits the shared image; no new packages.** In the 0.7.0 wheel metadata the `fastwam` extra is
  only `transformers-dep` and `diffusers-dep`, which `pi`, `groot` and `diffusion` already install.
  The FastWAM modules import only torch, einops, transformers, diffusers, safetensors, PIL and
  huggingface_hub. They use PyTorch SDPA, not flash-attn. The upstream doc also lists ftfy, but the
  0.7.0 FastWAM code does not import it.
- **Changes:** `fastwam` added to the LeRobot extras in `pixi.toml` (`policy` feature),
  `Dockerfile.policy`, `Dockerfile.policy-arm64` and `policy.def`; the launcher added to the `COPY`
  line of both Dockerfiles. `pixi install -e jazzy-policy` left `pixi.lock` unchanged.
- **Verified:** in the existing `dp_train:latest` image (built from `Dockerfile.policy` before this
  change), `get_policy_class("fastwam")`, `UMT5EncoderModel` and `AutoencoderKLWan` import (lerobot
  0.7.0, torch 2.9.1, transformers 5.22.2, diffusers 0.39.0). The launchers run from the bind-mounted
  repo, so an existing image does not need a rebuild. `docker/policy.sif` was not checked (no
  Apptainer here); check it with
  `apptainer exec docker/policy.sif python -c "from lerobot.policies.factory import get_policy_class; get_policy_class('fastwam')"`.
- **Base checkpoint:** without `--policy.pretrained_path`, `FastWAMConfig.__post_init__` sets
  `pretrained_path=lerobot/fastwam_base` when the DiT sizes are the defaults. `from_pretrained` loads
  non-strictly and drops shape-mismatched tensors, so a `proprio_dim`/`action_dim` different from the
  base (8 / 7) re-initializes only the proprio encoder or action head. `lerobot-train` replaces the
  base normalizer stats with the dataset stats.
- **Dataset dimensions:** `IanHHH698/ian_telop_helloworld_v2` has cameras `primary` and `wrist`
  (256×256), a 20-dim `observation.state` and a 7-dim `action`, so the launcher sets `action_dim=7`,
  `proprio_dim=20`, `image_size=[224,448]`. Cameras are resized to 224 × (448 / number of cameras),
  and the widths must add up exactly: 3 cameras with width 448 fails validation (3 × 149 = 447).
- **Downloads** (checked 2026-12-11, none gated): `lerobot/fastwam_base` 12.0 GB (trainable DiT,
  bf16), `Wan-AI/Wan2.2-TI2V-5B-Diffusers` `vae/` + `text_encoder/` 14.2 GB, the `google/umt5-xxl`
  tokenizer.
- **Memory (estimate, not measured):** full fine-tuning holds 12 GB of trainable bf16 weights plus
  gradients, AdamW state and the 11 GB UMT5-XXL encoder, so it does not fit the 24 GB RTX 4090 that
  `sbatch_policy.sh` requests; pass a larger `--gres` to `sbatch`. `LOW_VRAM=true` in the launcher
  adds `--policy.freeze_video_expert=true`, `--policy.loss='{"lambda_video": 0.0, "lambda_action": 1.0}'`
  and `--policy.text_encoder_device=cpu`. Whether that fits 24 GB is untested.
- **Launcher check:** the launcher was run with stub `hf` / `lerobot-train` commands. The captured
  arguments, for both `LOW_VRAM` values, were parsed with `draccus.parse(TrainPipelineConfig)` in
  `jazzy-policy`. `set_dataset_feature_metadata` with the dataset's `info.json` validated. No training
  step has been run, and FastWAM deployment through `crisp-deploy-vla` has not been checked.
- **Deployment on a 24 GB GPU (2026-12-16):** loading `models/fastwam_close_drawer_gb200` (trained
  with `LOW_VRAM=true`, so `text_encoder_device=cpu`; 12.0 GB bf16 `model.safetensors`) ran out of
  memory on an RTX 3090 Ti. `PreTrainedPolicy.from_pretrained` builds the model on `config.device`
  and then reads `model.safetensors` onto the same device (`safetensors.torch.load_model(...,
  device="cuda:0")`), so loading holds the weights twice: OOM at 21.8 GB allocated. LeRobot's LaWAM
  loader already stages on the CPU for this reason, but FastWAM does not. `vla_lerobot_policy` now
  loads policy types in `CPU_STAGED_LOAD_POLICY_TYPES` (`fastwam`) through `with_cpu_staged_load`,
  which passes `"cpu"` to `_load_as_safetensor`. The parameters stay on the GPU and are filled from
  CPU tensors. Measured: 12.55 GB peak after loading, 12.79 GB peak during inference, 0.30 s per
  32-step chunk with the episode's prompt cached (~0.7 s when the prompt is encoded on the CPU).
  Building the model on the CPU instead (`--policy.device=cpu`) is no alternative (from the code,
  not run): `FastWAM.device` is fixed at construction and inference creates its tensors there.
  Only the policy load and inference were run (with random images); not yet checked on the robot.

### Transferring the image through a registry (ORAS)

If the cluster cannot receive the file directly, push the locally built image to
an OCI registry with [push_sif.sh](../docker/push_sif.sh) and pull it on the
cluster. The `oras://` protocol needs only Apptainer on the cluster, not Docker.
The script asks which built image to push, the registry account, registry host
(default `ghcr.io`), tag (default `0.7.0`) and whether to use Apptainer or Docker.
`REGISTRY_ACCOUNT`, `REGISTRY_HOST` and `SIF_TAG` set the prompt defaults.

```bash
# Local machine
./docker/push_sif.sh

# Cluster, from the repository root (the script prints the exact command)
apptainer pull docker/policy.sif oras://ghcr.io/<your_account>/policy:0.7.0
# example: apptainer pull docker/policy.sif oras://ghcr.io/tzuyuan107/policy:0.7.0
```

- `<your_account>` is your **GitHub username**.
- **Create a personal access token first:** GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token, with the `write:packages` scope. A token with `read:packages` is enough to pull a private image on the cluster.
- When the script prompts for a password, **paste the token**, not your GitHub password. With the Docker option it is stored only in a throwaway container.
- The registry must support OCI artifacts. GHCR does; Docker Hub support for ORAS artifacts is limited, so GHCR is the recommended default.
- A GHCR package is private by default, and GitHub provides no API to change this from the push script. After the first push of each image (`policy`, ...), make it public once in the web UI (package → Package settings → Danger Zone → Change visibility); the script prints the link. Later pushes keep the setting. Otherwise log in on the cluster first with `apptainer registry login --username <your_account> oras://ghcr.io`.
- Add `--force` to `apptainer pull` to replace a stale `docker/<name>.sif`.
- Pushing sends a multi-GB image, and the pulled file is the same size, so allow for the space and time.

On the cluster, verify the copied or built image before training:

```bash
apptainer exec docker/policy.sif python -c "import lerobot; print(lerobot.__version__)"
apptainer exec docker/policy.sif lerobot-train --help | grep trackio
mkdir -p .logs
sbatch sbatch_policy.sh
```

The version should be `0.7.0`, and the help output should include Trackio
options. Configure the dataset and policy IDs in
[docker_train_pi05.sh](../docker/docker_train_pi05.sh) before submitting.

## Validation evidence

- **Binary stack:** `rclpy`, OpenCV, torch and torchcodec imported in the recording environment. A six-frame synthetic camera/action episode was written, finalized, reopened, and decoded (`[3,48,64]`, expected action and task). A CUDA torchvision NMS kernel ran on the RTX 3090 Ti (driver 595.99.02).
- **Shared policy:** both `get_policy_class("pi05")` and `get_policy_class("groot")` loaded in the same interpreter. This tests import/registration, not checkpoint compatibility or model quality.
- **Metadata warnings:** `pip check` reports missing `colcon-notification` in all three environments. The conda `colcon-common-extensions` recipe does not require it, but the distribution's Python metadata does. Pip also reports decord 0.6.0 as unsupported in policy environments: its internal WHEEL tag is `cp36-cp36m` on Python 3.12; `import decord; decord.cpu(0)` works here. Do not treat these as a clean `pip check`.
- **Auxiliary tools:** the relabeler uses upstream `modify_tasks` to update every episode shard and frame task index on a staged copy. Two synthetic tasks in two episodes (six frames) were changed to one task and read back. Four dataset conversion scripts now use `add_frame(frame)` (`task` inside the frame) and explicit finalization. Their syntax and auxiliary LeRobot imports were checked; those four data-specific conversions were not run or published.

## Checkpoint and dataset decisions

- A LeRobot **package version** is not a **dataset format version**. The tagged [metadata class](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/datasets/dataset_metadata.py) still declares `CODEBASE_VERSION = "v3.0"`. Don't bulk-convert existing v3.0 data just to upgrade the package. Back up a representative recording and test camera decode, state/action names, task strings and episode counts before resuming on the original.
- **GR00T N1.5 checkpoints cannot be loaded by 0.7.0.** The [0.7.0 GR00T configuration](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/groot/configuration_groot.py) explicitly rejects N1.5 and names 0.5.1 as the last supporting release. Keep the former environment/image for N1.5 inference or fine-tune an N1.7 base (`nvidia/GR00T-N1.7-3B`). Renaming an old checkpoint is not a migration.

## On-site testing log

### `pixi run -e jazzy-lerobot crisp-record-leader-follower`

- **Error:** `ImportError: cannot import name 'LeRobotDatasetMetadata' from 'lerobot.policies.factory'` raised from `crisp_gym/policy/lerobot_policy.py` (imported via `crisp_gym/policy/__init__.py`).
- **Cause:** 0.7.0's `lerobot.policies.factory` no longer re-exports `LeRobotDatasetMetadata`; it lives in `lerobot.datasets` (`dataset_metadata.py`).
- **Fix:** import it with `from lerobot.datasets import LeRobotDatasetMetadata` in:
  - `crisp_gym/policy/lerobot_policy.py`
  - `crisp_gym/policy/vla_lerobot_policy.py`
  - `crisp_gym/policy/vlsa_lerobot_policy.py`
  
  `get_policy_class` and `make_pre_post_processors` are still imported from `lerobot.policies.factory`. `async_lerobot_policy.py` needed no change.
- **Verified:** `pixi run -e jazzy-lerobot python -c "import crisp_gym.policy.lerobot_policy"` succeeds. The vla/vlsa modules were edited but not import-tested in this environment (they need the policy environment). The full recording run has not yet been re-run.

### `sbatch sbatch_policy.sh` (pi05 Apptainer training)

- **Error:** `lerobot-train: error: unrecognized arguments: --trackio.enable=true --trackio.disable_artifact=false` (`.logs/job_99079.err`). The usage text in that log lists `--wandb.*` options and no `--trackio.*` options.
- **Cause:** the launcher uses the 0.7.0 flags, but the `lerobot-train` executable inside `docker/pi05.sif` exposes the older W&B interface. Checked inside the image: `lerobot.__version__` is `0.4.4`, and `lerobot-train --help` shows `--wandb.*` options but no `--trackio.*` options. The former `pi05.def` requests `lerobot[pi,training]==0.7.0`, so `docker/pi05.sif` is stale and was built before the definition changed.
- **Fix:** rebuild `docker/pi05.sif` from the current `policy.def`, then repeat the two checks above (`python -c "import lerobot; print(lerobot.__version__)"` should print `0.7.0`; `lerobot-train --help | grep trackio` should match). Keep `--trackio.*`; do not revert to `--wandb.*`.

### `pixi run -e jazzy-policy crisp-deploy-vla` (pi05 checkpoint)

- **Error:** `DecodingError: The fields `eval_freq` are not valid for TrainPipelineConfig`.
- **Cause:** a checkpoint trained with 0.4.4 has `eval_freq` in `train_config.json`; 0.7.0 renamed it to `env_eval_freq`.
- **Fix:** new `crisp_gym/policy/train_config_compat.py` (`load_train_config`) renames the field before parsing; used in `lerobot_policy.py`, `vla_lerobot_policy.py` and `vlsa_lerobot_policy.py`. Not yet re-run on the robot.

### `--policy.dtype=bfloat16` at deploy time

- 0.7.0 supports `dtype` (`float32` or `bfloat16`) on the pi05 and groot configs. Older checkpoints still load.
- `crisp_gym/scripts/deploy_vla.py` now accepts any `--policy.<field>=<value>` and passes it to the inference worker, which applies it to the policy config **before** the model is built (`vla_lerobot_policy.py`). `deploy_vla.sh` exposes it as `POLICY_DTYPE`.
- **Default is `float32`**, as before the upgrade: when no `--policy.dtype` is given, the worker sets `dtype=float32` on the config (only if the policy config has a `dtype` field), regardless of what the checkpoint saved. Pass `--policy.dtype=bfloat16` (or `POLICY_DTYPE="bfloat16"` in `deploy_vla.sh`) to opt in.
- Replaced the old `from_pretrained(..., torch_dtype=float32)` call with `from_pretrained(path, config=cfg)`. Config load/override checked; not yet run on the robot.

### `./crisp_gym/scripts/deploy_vla.sh` (VLSA / Aegis safety filter, `jazzy-policy-aegis`)

- **Error 1:** `AttributeError: 'BertModel' object has no attribute 'get_extended_attention_mask'`, raised from `groundingdino/models/GroundingDINO/bertwarper.py` (`BertModelWarper.__init__`) when `SafetyFilter._ensure_groundingdino_model` calls `load_model`.
- **Cause:** `groundingdino-py` copies `get_extended_attention_mask`, `invert_attention_mask` and `get_head_mask` from a `BertModel`. transformers 5.x (5.22.2 in `jazzy-policy-aegis`) removed them from `ModuleUtilsMixin`. transformers 5 has no public replacement (`masking_utils.create_bidirectional_mask` does not return an additive float mask).
- **Fix:** new `crisp_gym/safety/groundingdino_compat.py` (`patch_bert_for_groundingdino`) re-adds the three methods to `BertModel` if missing. They are ported from transformers v4.57 `ModuleUtilsMixin` (default dtype is the model's own `self.dtype`; decoder branch and 5D head-mask conversion kept). `safety_filter.py::_ensure_groundingdino_model` calls the patch before `load_model`.
- **Verified:** with `jazzy-policy-aegis`, `load_model` with `GroundingDINO/GroundingDINO_SwinT_OGC.py` and `groundingdino_swint_ogc.pth` succeeds. A float32 mask matches the 4.x formula exactly, and masks follow the model dtype in bfloat16. A real GroundingDINO detection and the full robot run have not been re-run.
- **Error 2:** `ModuleNotFoundError: No module named 'groundingdino'`.
- **Cause:** `deploy_vla.sh` calls plain `python`, so it uses whichever environment launched it. `groundingdino-py` is only installed in `jazzy-policy-aegis` (feature `aegis`), not in `jazzy-policy` or `jazzy-lerobot`. The `jazzy-pi05-aegis` and `jazzy-groot-aegis` directories under `.pixi/envs` are not in the current `pixi.toml` and do not have it.
- **Fix:** run `pixi run -e jazzy-policy-aegis bash crisp_gym/scripts/deploy_vla.sh`.

### `deploy_vla.sh` with a Diffusion Policy checkpoint (out-of-distribution inputs)

- **Symptom:** `models/dp_ema_train_local_v0.7.0` drove the arm forward and up out of the
  workspace without approaching the drawer. `models/pi05_testv0.7.0_v1`, trained on the same
  dataset (`IanHHH698/ian_telop_helloworld_v2`), worked with the same settings.
- **Result:** after fixes 1 and 2 below, the Diffusion Policy completes the task.

#### How normalization runs in 0.7.0

Normalization is no longer inside the policy. The checkpoint stores two processor pipelines,
`policy_preprocessor.json` (…→ `normalizer_processor`) and `policy_postprocessor.json`
(`unnormalizer_processor` →…), with the dataset statistics in their `*.safetensors` state files.

| Policy config (`--policy-config`) | Class | Normalizes? |
|---|---|---|
| `vla_config`, `vlsa_config` | `VlaLerobotPolicy`, `VlsaLerobotPolicy` | Yes: `make_pre_post_processors` → preprocessor → `select_action` → postprocessor |
| `default_config` | `LerobotPolicy` | **No.** Calls `select_action` on raw observations and sends the normalized action to the robot. Not fixed; do not use with 0.7.0 checkpoints. |
| `async_default_config` | `AsyncLerobotPolicy` | Calls `policy.normalize_inputs`, removed in 0.7.0. Not fixed. |

- Use `POLICY_CONFIG="vla_config"` (or `vlsa_config`) in `deploy_vla.sh`.
- The policy-config prompt lists files in `iterdir()` order, which is not sorted and changed
  after a checkout; its default is `options[1]`. Set `POLICY_CONFIG` or type the name, not a number.
- `--policy.dtype=bfloat16` has no effect on Diffusion Policy: `dtype` exists on every 0.7.0 config,
  but `modeling_diffusion.py` never reads it. It does not cause errors.

#### Debug log

`vla_lerobot_policy.py` has an optional debug log, off by default. Enable it with
`DEBUG_NORM=true` in `deploy_vla.sh`, or by exporting `CRISP_DEBUG_NORMALIZATION=1`. For the first 5
steps after each reset, then every 30th step, it logs the raw and normalized `observation.state`,
the normalized action and the action sent to the robot. Any normalized state value with |x| > 1.5
triggers a `WARNING` that names the dimension.

- **GR00T false alarm:** GR00T normalizes inside its own `groot_n1_7_pack_inputs_v1` step
  (`normalize_min_max`, `clip_outliers`), and its `normalization_mapping` is `IDENTITY`. The log
  reads `observation.state` after the preprocessor, which for GR00T is still raw, so norm equals
  raw and angles near ±π or ±2.9 were flagged. **Fixed:** the worker checks whether the
  preprocessor contains a `NormalizerProcessorStep`. If not, the log prints
  `range check skipped: policy normalizes internally` and no `OUT OF RANGE` warnings. The raw
  state and the actions are still logged. Checked offline with GR00T-like raw state; not yet
  re-run with GR00T on the robot.

#### Finding 1: gripper state computed differently at deploy than in training (env config mismatch)

**Rule:** deploy with the same env config settings the training dataset was recorded with.
The env config decides how `get_obs()` builds each observation. If a setting differs, the policy
gets inputs computed differently from its training data, even though the keys and shapes match
and nothing raises an error. The dataset's `meta/crisp_meta.json` records the env config used
for recording. At start-up, the inference worker compares it with the deploy env and logs
`Mismatch in metadata for key '...'` for every difference. Treat these warnings as errors.

`gripper_mode` is the example that broke Diffusion Policy:

| `gripper_mode` | `observation.state.gripper` from `get_obs()` ([manipulator_env.py](../crisp_gym/envs/manipulator_env.py)) |
|---|---|
| `absolute_binary` (dataclass default) | `gripper.current_status`: exactly 0.0 (opening) or 1.0 (closing) |
| `absolute_continuous` | `gripper.raw_value`: finger position in metres, e.g. 0.0004 |

- **Recording:** `crisp_meta.json` of `IanHHH698/ian_telop_helloworld_v2` has
  `"gripper_mode": "GripperMode.ABSOLUTE_BINARY"`. The gripper never closes in this task, so the
  gripper state is exactly 0 in every frame. Its statistics are degenerate: min = max = 0, and
  q01 = 4e-16, q99 = 3.96e-14. The quantiles are not real data values. LeRobot estimates them
  from a 5000-bin histogram padded by ±1e-10 and interpolates inside the one occupied bin.
- **Deploy:** `general_panda_follower.yaml` set `gripper_mode: "absolute_continuous"`, a YAML
  override of the dataclass default, so `get_obs()` returned `raw_value = 0.00040779`.
- **Effect:** with a zero range, `MIN_MAX` divides by `eps = 1e-8`, so 0.0004 normalized to
  8.2e4. This one input overwhelmed Diffusion Policy's conditioning. pi05 (`QUANTILES`) got 2e10,
  but its state tokenizer caps that at the top bin (token 255 instead of the training token
  `-1`). A wrong but bounded input, which pi05 tolerated.
- **Fix:** `gripper_mode: "absolute_binary"` in
  [general_panda_follower.yaml](../crisp_gym/config/envs/general_panda_follower.yaml), matching
  the dataset. The gripper state is then exactly 0.0, which normalizes to the training value for
  both policies: DP −1, pi05 −1.02 (token `-1`). A temporary workaround that overwrote the
  gripper state with 0.0 in `vla_lerobot_policy.py` was removed.
- **Note:** `gripper_mode` changes only the observation. `step()` handles the binary and
  continuous gripper actions the same way.
- **Before deploying a checkpoint:** compare its dataset's `crisp_meta.json` with the env config
  you deploy with (`gripper_mode`, cameras, state keys, orientation representation), set `FPS`
  in the deploy script to the dataset's `fps` (`meta/info.json`; the rate is not in
  `crisp_meta.json`, see "`control_frequency` comes from `--fps`" below), and look for
  `ZERO RANGE` / `NEAR-ZERO RANGE` dimensions with `inspect_policy_stats.sh`. Those are the
  dimensions where any mismatch shows up as a huge normalized value.

#### Finding 2: home pose out of the training distribution

- **Cause:** the dataset was recorded with
  `~/Desktop/code/umi_setup/master_thesis_difussion_il/src/crisp_gym_ITR`: its `crisp_meta.json`
  has `crisp_gym_version: 4.2.0`, which is that repo's version, while this repo is `0.1.0`. That
  repo's `TOUCH_TABLE` is `[0.0, 0.066, 0.04, -2.9, 0.0, 2.9, 0.785]`. This repo's `TOUCH_TABLE`
  has been `[0.147, 0.067, -0.145, -2.981, 0.176, 3.031, 0.669]` since `3516088` (2026-08-27), in
  every commit on every branch.
- Some joints barely move in the dataset, so even small pose differences normalize far outside
  [-1, 1] with `MIN_MAX`:

  | Joint | Dataset min → max | This repo's `TOUCH_TABLE` | Normalized |
  |---|---|---|---|
  | joint[0] | −0.156 → 0.032 | 0.147 | 2.2 |
  | joint[4] | −0.002 → 0.039 | 0.176 | 7.7 |
  | joint[6] | 0.788 → 0.828 | 0.669 | −7.1 |

- **Fix:** `HomeConfig.TOUCH_TABLE_V1 = [0.0, 0.066, 0.04, -2.9, 0.0, 2.9, 0.80]` in
  `crisp_gym/config/home.py`. joint[6] is 0.80 because the arm settled at 0.772 when asked for
  0.785, just below the dataset range. `deploy_vla.py` has a new `--home-config` option (default
  `TOUCH_TABLE`) used by all four homing calls; `deploy_vla.sh` sets `HOME_CONFIG="TOUCH_TABLE_V1"`.
  `TOUCH_TABLE` itself is unchanged, so recording keeps its current pose.
- **Verified on the robot:** with fix 2 and the gripper state at 0.0 (then by the temporary
  workaround, now by `absolute_binary`), Diffusion Policy has no normalized state value above 1.5
  and completes the task.
- **Recommendation:** record and deploy from the same repository, or check the home pose with
  `inspect_policy_stats.py` (below) before deploying a checkpoint.

#### Remaining warnings (expected)

- **pi05:** `joint[6]: raw=0.787 → norm=−1.96`. pi05 uses `QUANTILES`, and joint[6]'s q01–q99
  range is only 0.018 rad wide. 0.5° below q01 is harmless after state binning.
- **Diffusion Policy:** `Frame processing took too long: ~0.55 s` about once per 32 steps. The
  checkpoint has `n_action_steps=32` and `num_inference_steps=null`, so it runs 100 DDPM steps per
  chunk. Not a correctness issue; DDIM with fewer steps could speed it up. That needs
  `--policy.<field>` overrides to be parsed to int, because they are currently passed as strings.

#### Checking a checkpoint's statistics

`crisp_gym/scripts/inspect_policy_stats.py` prints the statistics a checkpoint carries, or those in
a local dataset's `meta/stats.json`. It reports per-dimension
min/max/q01/q99/mean/std, marks with `*` the pair the normalizer uses, flags zero and near-zero
ranges, and with `--home-config` shows the normalized joint values of a `HomeConfig` pose:

```bash
pixi run -e jazzy-policy bash crisp_gym/scripts/inspect_policy_stats.sh
```

The launcher lists every checkpoint under `models/` and `outputs/` and asks for a number or a
path; a dataset folder also works. It then asks for a home pose to check (press Enter to skip).
Set `SHOW_ALL=true` in the script to also print sub-features, index, timestamp and image stats.
To call the Python script directly:
`python crisp_gym/scripts/inspect_policy_stats.py <path> [--home-config NAME] [--norm-mode MODE] [--all]`.
`--norm-mode` sets the mode for a dataset folder (default `MIN_MAX`). Tested on the DP, pi05 and
GR00T checkpoints in `models/` and on the cached dataset.

### `control_frequency` comes from `--fps` (record and deploy, 2026-12-19)

- **Question:** which rate does the env's `control_frequency` set? The teleop env YAML files had
  30 while `record_leader_follower.sh` records at 15.
- **Finding:** none, in the record and deploy pipelines.
  - The loop runs at `--fps`: `RecordingManager.record_episode` calls the data function once per
    frame and sleeps for the rest of `1/fps`. The teleop function and every policy call
    `env.step(..., block=False)`, which only stores the new target.
  - crisp_py sends the stored target at `robot_config.publish_frequency` (50 Hz: timers in
    `crisp_py/robot/robot.py`, default in `robot_config.py`). The controller runs at the
    `controller_manager` `update_rate` on the robot PC (1000 Hz,
    `pixi_panda_ros2_platform/src/franka_bringup/config/controllers.yaml`).
  - `control_frequency` created a ROS rate that only the joint env uses, with `block=True`, which
    nothing here does. Otherwise it was a label: `get_features` writes it as
    `video_info.video.fps`. LeRobot 0.7.0 encodes the videos at the dataset `fps`, writes the real
    `info` from the encoded file and treats `video_info` as a legacy key (`feature_utils.py`).
    Example: `IanHHH698/fastwam_v1_close_drawer` has `fps` 15, `video_info.video.fps` 30 and a
    real `info.video.fps` of 15. It also fed the UMI policy's rate warning (`expected_fps`) and
    VLSA's first time step.
  - It is not in `crisp_meta.json` (`ManipulatorEnvConfig.get_metadata` leaves it out), so the
    deploy-time metadata check never compared it.
- **Change (user decision):** `--fps` is the only place the rate is set.
  - `record_gopro.py`, `record_lerobot_format_leader_follower.py`, `deploy_vla.py` and
    `deploy_policy.py` call `make_env(..., control_frequency=float(args.fps))`.
  - `ManipulatorEnvConfig.control_frequency` has a default, 30.0 as in `PandaEnvConfig`. It only
    applies to code that builds an env without a rate (the examples, `leader_follower_teleop.py`).
  - No env YAML file sets it any more. The `FPS` comments in the four `.sh` scripts say that it
    also sets `control_frequency`.
  - The UMI warning reads `deploy rate X Hz (--fps, FPS in deploy_umi.sh) differs from the
    training data (Y Hz)`: it now checks `FPS` itself.
  - `record_gopro.py`'s `--fps` default is 20 (was 15), FastUMI's rate, so it is right also when
    the script runs without `record_gopro.sh`. `record_lerobot_format_leader_follower.py` keeps 15.
- **Not changed:** `publish_frequency` stays at 50 Hz, above every `FPS` used, so each new target
  is sent within 20 ms and none is skipped. The controller's 1 kHz is set on the robot PC.
- **Verified:** `tests/test_env_configs.py` (`ControlFrequencyFromFpsTest`: no env YAML sets it,
  the override applies, every script that builds an env and takes `--fps` passes it) and
  `tests/test_umi_deploy.py::test_env_yaml` (the UMI env at `FPS` from `deploy_umi.sh` passes the
  UMI checks without warnings). Not yet run on the robot.
