# UMI data in the LeRobot pipeline (train and deploy with crisp_gym)

This page explains how FastUMI handheld data (GoPro + T265) is trained with LeRobot and deployed on
the Franka Panda through crisp_gym. It compares this with the existing teleop + LeRobot and UMI
pipelines, records the decisions behind the integration, and lists the files and tests.
Started 2026-12-14 on branch `lerobot_api_v0.7.0` (LeRobot 0.7.0). Deploy review against
`eval_real.py` on 2026-12-17: home pose (D19), gripper open at episode start (D20), F7 and its fix
in `deploy_vla.py` (D21), P9–P12. First robot run, compared with a UMI rollout the same day: the
arm crawled (F8); each chunk now executes the steps UMI executes (D22). With D22 the arm moved but
did not follow small rotations and passed over the cup (F9, 2026-12-18); the chunks now reach the
robot as per-step changes added to the last target, as for crisp teleop policies (D23). Why the
controller follows small targets poorly: F10. With D23 the arm reached the cup and the policy sent
close, but the gripper did not close. This was a low-level control problem, not the policy: the
gripper adapter's 0.07 m "open" threshold is above the 0.0653 m the hand reads when open. With the
threshold at 0.062 m the gripper closes on the robot (F12, 2026-12-18). With both, the arm tilts
and grasps the cup with action offset 0 and 7 (F13). To make the arm lag less, the UMI env now
uses its own, stiffer controller gains from crisp_gym (D24): the arm follows its target about twice
as closely (F14). With crisp's clipped gains, in their own file (D25), it follows within 0.5 cm and
1.8°, 0.1 s behind (F15). Teleop-umi data (GoPro on the robot, `record_gopro.sh`): which pipeline
to follow, how it compares with FastUMI data and why it is recorded at 1080×1920, in §1
(2026-12-18). Both record scripts now take the home pose from `HOME_CONFIG`, as the deploy scripts do,
and save it in `crisp_meta.json`; teleop-umi data starts where `deploy_umi.sh` starts (D26,
2026-12-19). The rate is set only by `FPS` in the scripts, which also sets the env's `control_frequency`
(D28).

Contents: [1. Three pipelines](#1-three-pipelines) ·
[2. Gripper](#2-gripper-continuous-in-training-binary-on-the-robot) ·
[3. Training settings](#3-training-settings-umi-and-this-pipeline) ·
[4. Deploy settings](#4-deploy-settings-eval_robots_configyaml-and-eval_realpy-flags) ·
[5. Decisions](#5-decisions) · [6. Findings](#6-findings-in-the-existing-code) ·
[7. Files](#7-files) · [8. Tests](#8-tests) · [9. Before the first robot run](#9-before-the-first-robot-run) ·
[10. Upgrading LeRobot](#10-upgrading-lerobot) · [11. Open proposals](#11-open-proposals)

## 1. Three pipelines

Before this work the two kinds of data had separate pipelines. Teleop data went through crisp_gym
and LeRobot. FastUMI data went through UMI's own training (`train.py`) and deployment
(`eval_real.py`). The integration keeps FastUMI's recording and runs training and deployment in
crisp_gym + LeRobot, with UMI's relative pose representation and UMI's gripper logic.

### Default commands

**Teleop + LeRobot** (crisp_gym_grp)

```bash
# Collect: leader-follower teleop (follower env, e.g. left_frankagripper_panda)
pixi run -e jazzy-lerobot crisp-record-leader-follower \
    --repo-id <user>/<dataset> --task "<task>" --num-episodes <n>
# Train (cluster): docker/docker_train_dp.sh = lerobot-train --policy.type=diffusion ...
POLICY=dp sbatch sbatch_policy.sh
# Deploy (robot PC): edit the variables at the top of the script, then
pixi shell -e jazzy-policy
./crisp_gym/scripts/deploy_vla.sh
```

**UMI** (FastUMI_Data + universal_manipulation_interface)

```bash
# Collect (FastUMI_Data): data_collection_variable_length_mouse.py -> episode_N.hdf5,
# then data_processing_tcp_to_dp.py -> <zarr_name>.zarr.zip (see ZARR_TO_LEROBOT.md)
# Mask the gripper region in every frame (universal_manipulation_interface)
python scripts/mask_and_reencode_fastumi_zarr.py \
    -i <FastUMI_Data>/dataset/<zarr_name>.zarr.zip -o data/<task>/<zarr_name>.zarr.zip
# Train
python3 -u train.py --config-name=train_diffusion_unet_timm_umi_workspace \
    task.dataset_path=data/<task>/<zarr_name>.zarr.zip \
    val_dataloader.batch_size=64 val_dataloader.num_workers=2 \
    training.val_every=1 training.sample_every=1 task.obs_down_sample_steps=1
# Deploy
python eval_real.py -i data/outputs/<run>/checkpoints/<ckpt>.ckpt \
    -o data/eval_<task>/$(date +%Y%m%d_%H%M%S) -rc example/eval_robots_config.yaml \
    -m data/<task>/<zarr_name>.zarr.zip --frequency 20 -si 8 -gb -nbs -gtao \
    --gripper_open_rise_threshold 0.0011 --num_episodes <n> --home_joints <j0> ... <j6>
```

**This integration**

```bash
# Collect: FastUMI as above, including the mask step; then convert the MASKED zarr to a
# LeRobot v3 dataset (absolute poses) on the Hub (run in FastUMI_Data)
ZARR=../universal_manipulation_interface/data/<task>/<zarr_name>.zarr.zip \
OUT=dataset/lerobot/<task>_masked HF_REPO_ID=<user>/<task>_masked_umi_to_lerobot \
    ./convert_zarr_to_lerobot.sh
# Optional, teleop-umi (GoPro on the robot): record with crisp_gym/scripts/record_gopro.sh,
# then rewrite the recording in the FastUMI dataset's schema; masks the gripper by default
# (all steps: "Teleop-umi data: which pipeline to follow" below)
pixi run -e jazzy-lerobot bash crisp_gym/scripts/convert_teleop_umi.sh
# Train (cluster): docker/docker_train_umi_dp.sh = python -m crisp_gym.umi.train
POLICY=umi_dp sbatch sbatch_policy.sh
# Deploy (robot PC): deploy_vla.py with policy umi_lerobot_policy and env umi_gopro_panda;
# masks the gripper in live images (GRIPPER_MASK=true in the script)
pixi shell -e jazzy-policy
./crisp_gym/scripts/deploy_umi.sh
```

Inside the policy image, the training launcher also runs directly:
`DATASET_REPO=<user>/<dataset> ./docker/docker_train_umi_dp.sh`. Extra `lerobot-train` arguments go
after it (`./docker/docker_train_umi_dp.sh --steps=200000`). UMI-specific training options:
`--umi.start_pose_noise=0.05`, `--umi.eval_start_pose_noise=0.0`. At deploy,
`--policy.<field>=<value>` overrides the checkpoint's policy config (for example
`--policy.num_inference_steps=8`), as for `deploy_vla.sh`.

### Side by side

| | Teleop + LeRobot | UMI (FastUMI) | This integration |
|---|---|---|---|
| Demonstrations | Leader-follower teleop of the Panda | Handheld FastUMI gripper: GoPro + T265 | FastUMI data; optionally teleop-umi (GoPro on the robot) |
| Stored as | LeRobotDataset v3 on the Hub | `zarr.zip` replay buffer | LeRobotDataset v3 on the Hub, converted from the zarr |
| Rate | `FPS` in the record/deploy script (15 in `record_leader_follower.sh` and `deploy_vla.sh`) | 20 Hz (GoPro 60 Hz, every 3rd frame kept) | 20 Hz (`FPS` in `deploy_umi.sh`, D28) |
| Pose in the data | `panda_hand_tcp` in the robot base frame, Euler xyz | TCP pose from the T265, axis-angle | As UMI: absolute `[x y z rx ry rz]` of the TCP |
| Images | Camera images as recorded | 224×224 RGB, gripper region masked black in training data and live images | As UMI (D15): FastUMI zarr masked before conversion, teleop-umi masked by its converter, live images masked at deploy |
| Gripper in the data | `absolute_binary`: open/closed status, 0/1 | Opening as a fraction of the max width (1 = open) | As UMI |
| Action in the data | Pose delta in the base frame (`use_relative_actions`) + gripper 0/1 | Not stored; built from future poses when sampling | Next pose: `action[t] = state[t+1]` |
| What the policy sees | The stored values | Poses relative to the current pose (`inv(T_t) @ T`), rotation as 6D, plus the rotation relative to the episode start | As UMI, computed on the fly: `UmiRelativeDataset` in training, `UmiDeployAdapter` at deploy |
| Training code | `lerobot-train` | `train.py` (Hydra workspace) | `lerobot-train` with one dataset hook (`python -m crisp_gym.umi.train`) |
| Model | LeRobot diffusion, ResNet18 | Diffusion UNet + CLIP ViT-B/16 | LeRobot diffusion, ResNet18, with UMI's horizon, UNet and scheduler settings ([§3](#3-training-settings-umi-and-this-pipeline)) |
| Normalization | LeRobot processors, dataset stats | Min-max for position and gripper, none for the 6D rotation | LeRobot processors with stats of the relative features; none for the 6D rotation |
| Deploy code | `deploy_vla.py` + a policy wrapper; crisp env over ROS 2 | `eval_real.py`; Polymetis; `FrankaInterpolationController` | `deploy_vla.py` + `umi_lerobot_policy`; crisp env `umi_gopro_panda` |
| Executing actions | One action per control step | Timestamped waypoints, interpolated at 200 Hz; late ones dropped | One action per control step, 8 per prediction, as per-step changes added to the env's last target, as in teleop (D23) |
| Gripper command | crisp env: action ≥ 0.5 closes | Gripper state machine (`-gb -gtao`), then grasp or open | UMI's state machine, ported, outputs 0/1 to the crisp env ([§2](#2-gripper-continuous-in-training-binary-on-the-robot)) |

The dataset on the Hub keeps absolute poses, so other pipelines can still use it. The relative
transform runs in a wrapper around LeRobot's dataset during training and in the deploy adapter at
run time. Both call the same functions in `crisp_gym/umi/relative_features.py`.

### Teleop-umi data: which pipeline to follow

Teleop-umi data is recorded on the robot instead of with the handheld gripper: leader-follower
teleop with the GoPro mounted on the Franka gripper (`crisp_gym/scripts/record_gopro.sh`, follower
env `gopro_panda_follower`). The recording is an ordinary crisp teleop dataset, like one from
`record_leader_follower.sh`: the Euler pose of `panda_hand_tcp`, the gripper width in metres,
base-frame delta actions and the full 1080×1920 image. One step decides whether it trains as a
UMI policy or as a crisp teleop policy: the converter (`convert_teleop_umi.sh`, D16).

| | **A. UMI pipeline (recommended)** | B. crisp teleop pipeline |
|---|---|---|
| Record | `record_gopro.sh` | `record_gopro.sh` |
| Convert | `convert_teleop_umi.sh` | none |
| Train | `docker/docker_train_umi_dp.sh`, `DATASET_REPO` = the converted dataset | `docker/docker_train_dp.sh` |
| Deploy | `deploy_umi.sh` (env `umi_gopro_panda`, policy config `umi/umi_config`) | `deploy_vla.sh` with `ENV_CONFIG="gopro_panda_follower"` |
| Can be merged with FastUMI data | yes | no |

Follow A. `record_gopro.py`, `gopro_panda_follower.yaml` and the converter were made for it, and
it gives the same dataset layout as FastUMI. B trains an ordinary crisp teleop policy that happens
to see the GoPro. Its images stay 1080×1920, so shrink them for training (for example with
`--policy.resize_shape`, which resizes inside the model at training and at deploy, without
cropping), and keep the deploy `FPS` equal to the recording `FPS`.

Pipeline A, step by step:

```bash
# 1. Record (robot PC). In record_gopro.sh set FOLLOWER_CONFIG="gopro_panda_follower", FPS=20 and
#    HOME_CONFIG equal to deploy_umi.sh's (both UMI_EVAL_20261216, D26).
#    Left empty, the follower prompt suggests general_panda_follower, which has no GoPro.
#    PUSH_TO_HUB=true uploads the raw recording as a private Hub dataset once all episodes are
#    done; the local copy is ~/.cache/huggingface/lerobot/<REPO_ID>.
pixi run -e jazzy-lerobot bash crisp_gym/scripts/record_gopro.sh
# 2. Convert. In convert_teleop_umi.sh set SRC_REPO_ID to the recording's REPO_ID (the local copy
#    is read if it exists, otherwise the Hub copy) and DST_REPO_ID to a new name.
#    PUSH_TO_HUB=true if you train on the cluster.
pixi run -e jazzy-lerobot bash crisp_gym/scripts/convert_teleop_umi.sh
# 3. Train (cluster). In docker/docker_train_umi_dp.sh set DATASET_REPO to DST_REPO_ID.
POLICY=umi_dp sbatch sbatch_policy.sh
# 4. Deploy (robot PC)
pixi shell -e jazzy-policy
./crisp_gym/scripts/deploy_umi.sh
```

**What the converted dataset holds**, next to FastUMI's:

| | FastUMI (handheld) | Teleop-umi, converted |
|---|---|---|
| Pose in `observation.state` | UMI TCP, axis-angle; from the T265 and the lever arm (`data_processing_to_tcp_corrected.py`) | UMI TCP, axis-angle; from the Franka: `panda_hand_tcp` composed with `EE_TO_TCP_XYZ` (0.09 m along z) |
| Frame | T265 odometry (origin where tracking started) | Robot base |
| Gripper (`gripper_width_normalized`, 1 = open) | ArUco width / 0.07 m | Measured width / 0.0652 m, clipped to [0, 1]: the scale the deploy uses (D8) |
| `action` | Next state | Next state; the recorded crisp action (delta, binary gripper) is dropped |
| Image | 224×224 `front`, masked | 224×224 `front`, masked |
| fps | 20 | 20 (`FPS` in `record_gopro.sh`) |

**Absolute or relative.** Both datasets store absolute poses. In training, `UmiRelativeDataset`
makes every pose relative to the current one (`inv(T_t) @ T`) and the rotation relative to the
episode start (D2). A fixed frame offset cancels in both, so T265-frame and base-frame data train
the same way and can be merged. This is UMI's relative representation, not crisp's base-frame
deltas. At deploy, the adapter turns each predicted chunk into per-step changes that the env adds
to its last target, as for teleop policies (D23). The policy sees and predicts the gripper as
`gripper_closed = 1 - gripper_width_normalized` (D7).

**Images: record at 1080×1920.** Both sources record the full GoPro frame and make the 224×224
image later:

| Step | FastUMI | Teleop-umi |
|---|---|---|
| Record | `data_collection_variable_length_mouse.py`: 1920×1080 into HDF5 | `record_gopro.py`: 1080×1920 (`gopro_panda_follower.yaml`) |
| Center square crop, INTER_AREA resize to 224 | `data_processing_tcp_to_dp.py` | `convert_crisp_dataset.py` (`square_resize`) |
| Gripper mask | `mask_and_reencode_fastumi_zarr.py` | `convert_crisp_dataset.py` |
| LeRobot dataset | `convert_zarr_to_lerobot.py` copies the 224×224 frames unchanged | Written by the converter |

Only the deploy env (`umi_gopro_panda.yaml`) asks crisp for 224×224, because the live image goes
straight into the policy (D11). Keep the recording at 1080×1920:

- The converter crops, then resizes, as FastUMI does. crisp's camera resizes, then crops, so its
  crop starts at source pixel 419.7 instead of 420: close, but not FastUMI's pixels.
- The raw recording can be converted again, with another `IMAGE_SIZE` or without the mask.
- FastUMI keeps the full frame until the zarr for another reason: it measures the gripper width
  from the ArUco markers in it. On the robot the width comes from the gripper.

A 224×224 recording also converts correctly (the crop and resize then change nothing). It is
smaller and cheaper to encode, which helps if `record_gopro.py` logs "Frame processing took too
long" at 20 fps. It does not lower the DDS load: crisp resizes after receiving the frame.

**Check before training on teleop-umi data:**

- `EE_TO_TCP_XYZ` in `convert_teleop_umi.sh` equals `ee_to_tcp_xyz` in
  `crisp_gym/config/policy/umi/umi_config.yaml` (both 0.09 m along z).
- The gripper mask is UMI's fixed outline. It covers the fingers only if the GoPro sits relative
  to the fingers as on the handheld rig. Compare one converted frame with a FastUMI frame.
- `DATASET_REPO` in `docker_train_umi_dp.sh` defaults to the FastUMI teapot dataset.
- The converter calls `push_to_hub()` without `private`, so the converted dataset gets the Hub
  account's default visibility, usually public. The raw recording is private.
- To merge with FastUMI data, fps (20) and image size (224) must match (D16).

### How a chunk reaches the robot (D22, D23)

![Three pose-over-time panels: with perfect tracking both ways give the same targets; before D23
each chunk restarts at the lagging arm; after D23 the chunk's steps continue from the last
target](../media/umi_chunk_anchoring.svg)

The policy's output is the same before and after D23: a chunk of poses relative to the measured
pose at the observation, UMI's "relative trajectory" (UMI paper, Fig. 6). The controller takes
absolute target poses, so the chunk has to be placed in the base frame:

- **Before (D22), as UMI's `eval_real.py`:** on the measured pose.
- **After (D23), as crisp teleop:** the changes between its consecutive poses are added to the
  env's last target.

The figure uses toy numbers and 4 executed steps per chunk (8 on the robot). Its toy arm moves only
once the target is far enough ahead, as the Panda did for small offsets (F8, F9).

- **The arm reaches every target** (left, drawn as in UMI's Fig. 6): the measured pose equals the
  last target, so both ways give the same targets.
- **The arm lags, before D23** (middle): the second chunk restarts at the arm. The part of the
  first chunk the arm had not made is lost.
- **The arm lags, after D23** (right): the target keeps its lead, so the gap grows until the
  controller moves the arm.

The yellow arrows are not UMI's "delta" representation. The policy still predicts the whole chunk
relative to one pose, and only its execution is chained. What carries over between chunks is the
target. The policy corrects it through what it sees (measured pose and image), as crisp teleop
policies do. With chaining, the gap rather than the action offset (D22) puts the target ahead of
the arm. The offset only selects which part of each chunk's motion runs.

## 2. Gripper: continuous in training, binary on the robot

**Training is continuous.** Every observation frame and every action step carries
`gripper_closed = 1 - width_fraction` (0 = open, 1 = closed; D7), min-max normalized. The policy
predicts a continuous value for each future step, as UMI's policy predicts a width. Nothing is
binary in training.

**Deployment turns the prediction into open or close.** Every 8 steps:

```
robot   env.gripper.raw_value: opening in metres (sum of both fingers)
  |     closed = 1 - clip(width / 0.0652, 0, 1)                     UmiDeployAdapter.observe
  v
policy  15 future steps, each with a continuous gripper_closed
  |     width = (1 - closed) * 0.0652, mean over the 15 steps       GripperCommander
  v
state machine (trend_aware = eval_real.py -gb -gtao)
  |     moving average of the last 5 means; GRASP after a 5 mm fall from the highest value
  |     since the last release, OPEN after a 1.1 mm rise from the lowest value since the grasp
  v
action[-1] = 1.0 (closed) or 0.0 (open), held until the next decision
  |     ManipulatorBaseEnv._set_gripper_action: >= 0.5 while open -> set_target_status(True)
  v
crisp_py Gripper: Bool on gripper/gripper_status_commands
  |     crisp_py_gripper_adapter.py (pixi_panda_ros2_platform), low-level control: closes only
  |     if the opening is > 0.062 m, opens only if <= 0.062 m (GripperClient.is_open, F12)
  v
Franka Hand: close = grasp(width 0.0, speed 0.1, force 50 N); open = grasp(width 0.08)
```

- The robot only ever receives open or close. All three `gripper.logic` options in
  `umi_config.yaml` output 0/1 (`passthrough` thresholds the first executed step at 0.5), and the
  crisp env thresholds at 0.5 again.
- `umi_gopro_panda.yaml` uses `gripper_mode: absolute_continuous` only so that the env reports the
  width. It sends commands exactly like `absolute_binary`: both use the same branch of
  `_set_gripper_action`.
- In UMI the same conversion is `umi/common/gripper_grasp_logic.py`, used by `eval_real.py`.
  `crisp_gym/umi/gripper.py` is a copy of it, and a test checks that both make the same decisions.

## 3. Training settings: UMI and this pipeline

UMI = `train_diffusion_unet_timm_umi_workspace.yaml` + `task/umi.yaml` + the training command in
§1. Teleop DP = `docker/docker_train_dp.sh` (mostly LeRobot 0.7.0 defaults). This pipeline =
`docker/docker_train_umi_dp.sh`. Last column: ✅ same as UMI, ≈ close, ✗ differs (see §11).

| Setting | UMI | Teleop DP | This pipeline | |
|---|---|---|---|---|
| Observation window | 2 frames, no down-sampling (`obs_down_sample_steps=1`) | 2 | 2, at 20 Hz | ✅ |
| Predicted / executed steps | 16 / 8 (`-si 8`) | 64 / 32 | 16 / 8 | ✅ |
| Pose representation | relative, 6D rotation, rotation w.r.t. start | absolute | relative (D2) | ✅ |
| Start-pose noise | N(0, 0.05) | – | 0.05 (D3) | ✅ |
| Observation latency shift | none (`dataset_frequeny: 0`) | – | none | ✅ |
| Episode end | `action_padding: False`: no padded actions | `drop_n_last_frames` 7 | `drop_n_last_frames` 7: up to 7 padded steps | ≈ |
| Validation | `val_ratio` 0.05, every epoch (monitoring only) | none | none (LeRobot `eval_split` 0) | – not needed (P1) |
| Image encoder | CLIP ViT-B/16, pretrained, attention pooling, GroupNorm | ResNet18 (ImageNet), spatial softmax, BatchNorm | same as teleop | ✗ LeRobot diffusion supports only ResNet |
| Image size, crop | 224, random crop 0.95 | camera size, no crop | 224, random crop 0.95 | ✅ |
| Color augmentation | ColorJitter (brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08) on every sample | off | off | ✗ |
| Image normalization | ImageNet mean/std | ImageNet stats (`use_imagenet_stats`) | ImageNet stats | ✅ |
| UNet | down_dims 256-512-1024, kernel 5, 8 groups, step embedding 128, FiLM scale | 512-1024-2048 | 256-512-1024, rest same | ✅ |
| Noise scheduler | DDIM, 50 train / 16 inference steps, squaredcos_cap_v2, epsilon, clip | DDPM, 100 | DDIM 50 / 16, rest same | ✅ |
| Input perturbation | `input_pertub` 0.1 | – | not available in LeRobot | ✗ |
| EMA | power 0.75, inv_gamma 1, max 0.9999 | warmup | warmup (same formula and values) | ✅ |
| Optimizer | AdamW, lr 3e-4, betas 0.95/0.999, weight decay 1e-6 | lr 1e-4, rest same | lr 1e-4 | ✗ |
| LR schedule | cosine, 2000 warmup steps | cosine, 500 | cosine, 500 | ≈ |
| Batch size | 64 | 64 | 64 | ✅ |
| Length | 120 epochs ≈ 89k steps on the teapot data (180 episodes, 52,751 frames) | 100k steps | 100k steps ≈ 124 epochs | ✅ |
| Checkpoints | top 20 by train loss + last | every 10k steps | every 10k steps | – |

## 4. Deploy settings: `eval_robots_config.yaml` and `eval_real.py` flags

| UMI setting (value) | What UMI uses it for | This pipeline |
|---|---|---|
| `robot_type`, `robot_ip` | Polymetis connection | Not needed: crisp reaches the robot through ROS 2 (`pixi_panda_ros2_platform`) |
| `tcp_offset` 0.19 | Only the UR5 controller. For Franka the TCP is fixed in `franka_interpolation_controller.py`: flange, Rz(−45°), 0.1934 m | `ee_to_tcp_xyz` [0, 0, 0.09] = 0.1934 − 0.1034 (crisp's `panda_hand_tcp`) (D9) |
| `gripper_max_width` 0.0652 | Scales the predicted fraction to metres; clips commands | `gripper.gripper_max_width` in `umi_config.yaml`: scales the measured width to a fraction, and the prediction to metres for the state machine (D8) |
| `robot_obs_latency`, `robot_action_latency` 0.2, camera latency 0.125 (from the checkpoint) | Align observations by timestamp; send waypoints 0.2 s early. Together with dropping waypoints already in the past, the arm receives the chunk steps t+8/9 … t+15 | No timestamps: crisp reads pose, gripper and image at each step and sends one action per step. The executed window is reproduced by `action_offset_steps: 7`: steps t+8 … t+15 (D22) |
| `max_pos_speed` 0.5, `max_rot_speed` 1.2 | Speed cap in the interpolation controller | Not ported. crisp's impedance controller clips the pose error (0.1 m / 0.5 rad with crisp's defaults; 5 cm / 0.25 rad in `umi_cartesian_impedance_stiffer.yaml`, D24; 1 cm / 0.08 rad in `umi_cartesian_impedance_clipped.yaml`, D25) and limits the torque rate |
| `height_threshold` −0.5 | Table collision: raises a target whose fingertip corners would go below this z (robot base frame, metres). At −0.5 it never triggers | Nothing to match. crisp's equivalent would be the safety box (`min_z` etc. in the env config), which clips the EE position; not set in `umi_gopro_panda.yaml` |
| `sphere_radius`, `sphere_center`, `tx_left_right` | Collision between two arms | Not needed (one arm) |
| `gripper_speed` 0.1, `gripper_force` 20 N | Franka Hand grasp | Fixed in the platform adapter: speed 0.1, force 50 N |
| `grasp_min_width` 0.04 | Grasp target width: a miss stops at 4 cm | The adapter grasps to 0.0: a miss closes fully |
| `gripper_obs_latency`, `gripper_action_latency` | Timestamp alignment (action latency 0 = off) | Not used |

| `eval_real.py` flag | This pipeline |
|---|---|
| `--frequency 20` | `FPS=20` in `deploy_umi.sh`, which also sets the env's `control_frequency` (D28) |
| `-si 8` | `steps_per_inference: 8` in `umi_config.yaml`, executed from the chunk step t+8 (`action_offset_steps: 7`, D22) |
| `-gb -gtao --gripper_open_rise_threshold 0.0011` | `gripper:` block in `umi_config.yaml` ([§2](#2-gripper-continuous-in-training-binary-on-the-robot)) |
| `-nbs` (no BGR swap) | No swap: crisp's camera returns RGB (`rgb8`) and the dataset is RGB |
| no `-ngm` (gripper mask on, matching the masked training zarr) | `GRIPPER_MASK=true` in `deploy_umi.sh` (default; `false` = `-ngm`), or `gripper_mask` in `umi_config.yaml` (D15) |
| `--home_joints ...` | `HOME_CONFIG` in `deploy_umi.sh`: `UMI_EVAL_20261216` (the 2026-12-16 eval, default) or `UMI_EVAL` (November evals) (D19) |
| (no flag) homes only after an episode (`--home_duration` 4 s); before the first one the robot stays where it is; SpaceMouse adjustment, then `c` starts the policy | Homes before the first episode and after every episode (`time_to_home` 6 s, as the teleop follower, D23); the recording key starts the episode; no SpaceMouse phase. Kept: every episode starts at the same pose (user, 2026-12-17) |
| (no flag) opens the gripper to `gripper_max_width` after every home move; the first episode starts open | `open_gripper_on_reset: true` in `umi_config.yaml`: the policy opens the gripper at every episode start and waits until it is open (D20) |
| `--num_episodes` | `NUM_EPISODES` in `deploy_umi.sh` |
| `-m` (match dataset: shows a recorded first frame to set up the scene) | Not ported (P12) |

## 5. Decisions

| # | Decision | Why |
|---|---|---|
| D1 | **Training wraps LeRobot's own trainer.** `crisp_gym.umi.train` replaces one name, `lerobot.scripts.lerobot_train.make_train_eval_datasets`, with a function that wraps the returned datasets in `UmiRelativeDataset`, then calls `lerobot_train.main()`. | Chosen by the user: integrate with LeRobot without depending on its internals more than needed. EMA, logging, checkpoints, resume and Hub upload stay LeRobot's. Only one LeRobot name is touched. If it disappears, training stops with an error instead of silently training on absolute poses. |
| D2 | **UMI's relative representation, computed on the fly.** Per observation frame k: `[pos, rot6d](inv(T_t) @ T_k)`, gripper, `rot6d(inv(T_start) @ T_k)` → 16 values. Per action step j: `[pos, rot6d](inv(T_t) @ T_j)`, gripper → 10 values. `T_t` is the last observation frame and `T_start` the first frame of the episode. rot6d is the first two rows of the rotation matrix (UMI's convention). | Same as UMI's `umi_dataset.py` with `obs_pose_repr = action_pose_repr = relative`. The tests compare it against UMI's own `pose_util` / `pose_repr_util` functions. The Hub dataset stays absolute, so other pipelines can still use it. |
| D3 | **Start-pose noise N(0, 0.05)** on the 6 numbers of `T_start` for training samples; 0 for held-out samples. | UMI's augmentation. Evaluation without noise keeps the eval loss deterministic. |
| D4 | **Normalization.** LeRobot MIN_MAX for state and action, with the stats of the relative features computed from the train split (all frames, no noise). The 12 rot6d dims get `min=-1, max=1`, which makes MIN_MAX the identity. The eval split reuses the train stats. | UMI does not rescale rot6d (identity normalizer). The stats are saved in the checkpoint's processor files, so deployment loads them automatically. |
| D5 | **Timing: 20 Hz, no down-sampling.** 2 obs frames (t-1, t), horizon 16, 8 actions executed per prediction. `action[t] = state[t+1]` (FastUMI converter), so the LeRobot action window is poses t…t+15, like UMI's chunk. | `umi.yaml` has `obs_down_sample_steps: 3`, which assumes UMI's ~60 Hz GoPro zarr. The FastUMI zarr is already 20 Hz (ZARR_TO_LEROBOT.md §7), and UMI's `eval_real.py` runs at `--frequency 20` without down-sampling. |
| D6 | **Gripper logic = UMI `-gb -gtao`** (trend-aware state machine): moving average (5 cycles) of the mean predicted width over the whole predicted horizon; close after a 5 mm fall from the highest value since the last release, open after a 1.1 mm rise from the lowest value since the grasp; persistence 1; the initial state comes from the measured width (< 62.5 mm = closed). `threshold` (`-gb`) and `passthrough` are available in `umi_config.yaml`. | This is the user's default eval (`-gb -gtao --gripper_open_rise_threshold 0.0011`). `crisp_gym/umi/gripper.py` ports UMI's `gripper_grasp_logic.py` unchanged (tested decision by decision against the original), so thresholds tuned in UMI rollouts keep their meaning. |
| D7 | **Gripper polarity: 0 = open, 1 = closed** in the policy (`gripper_closed = 1 - gripper_width_normalized`). The datasets keep `gripper_width_normalized` (1 = open). The deploy command is crisp's: 1.0 = close, 0.0 = open. | User decision: align with the teleop convention (`observation.state.gripper` and the gripper action in crisp_gym). The flip happens only inside the relative features, so the datasets stay compatible with UMI's own tools. |
| D8 | **Gripper observation at deploy:** `1 - clip(width_m / 0.0651879534125328, 0, 1)`, from `env.gripper.raw_value` (sum of both finger positions, metres). This is the policy's input, in the D7 polarity (0 = open). | Same 0–1 scale as the training data. The max width is UMI's `eval_robots_config.yaml` value. The deploy adapter first computes the opening fraction `clip(width_m / 0.0651879534125328, 0, 1)` (`UmiDeployAdapter.width_fraction`, 1 = open, as stored in the datasets and written by the teleop-umi converter); `build_observation_state` then flips it, the same function as in training. |
| D9 | **End-effector → UMI TCP: 0.09 m along the EE z axis, no rotation.** crisp's EE is `panda_hand_tcp` (flange, Rz(-45°), +0.1034 m). UMI's TCP is flange, Rz(-45°), +0.1934 m (`franka_interpolation_controller.py`). UMI's `lerobot_to_dp_zarr.py` uses the same 0.09 m offset. Configurable: `ee_to_tcp_xyz` / `ee_to_tcp_rpy_deg`. | The relative representation removes the world frame but not the tool offset: a rotation about the EE moves the TCP. The user attaches fingertips like the FastUMI gripper's, so the UMI TCP is the right control point. |
| D10 | **Deploy needs its own policy wrapper** (`umi_lerobot_policy`); `deploy_vla.py` is unchanged. | Answer to "can deploy_vla.sh stay as is": the pre/post-processors load automatically, but they cannot do the UMI transform. (a) The features of *every* frame in the observation window depend on the *latest* pose, while `select_action` normalizes and queues each frame on its own. (b) The relative actions must be turned into absolute targets with the pose at prediction time. (c) crisp's relative actions are base-frame deltas, not UMI's EE-frame poses. The wrapper builds the window itself and calls `predict_action_chunk`. |
| D11 | **Env for deploy: `umi_gopro_panda.yaml`**: `use_relative_actions: true` since D23 (absolute actions, `false`, before), `angle_axis`, 20 Hz (since D28 set by `FPS` in `deploy_umi.sh`, not the YAML), `absolute_continuous` gripper (reports the width), camera `front` 224×224, UMI eval home pose (`HomeConfig.UMI_EVAL_20261216`, D19). | The wrapper sends per-step changes since D23 (absolute EE poses before). crisp's camera resize (cover + center crop, INTER_AREA) equals FastUMI's 1920×1080 → 224×224 transform (center square crop, INTER_AREA). |
| D12 | **The pose comes from `env.robot.end_effector_pose`**, not from the env's angle-axis observation. | `ManipulatorBaseEnv._flip_rotation_vector_if_needed` negates the rotation vector to keep its sign consistent. `-r` is the inverse rotation, so this is only equivalent near 180° (finding F3). |
| D13 | **Full predicted horizon for the gripper.** At deploy, `n_action_steps` is set to `horizon - n_obs_steps + 1 = 15`: all predicted steps after the current pose. The first 8 are executed. | UMI's trend logic averages the whole predicted horizon. UMI's 16 include the current pose, ours start one step later. This makes a negligible difference to the mean. |
| D14 | **Model:** LeRobot diffusion with ResNet18 (ImageNet), random crop 0.95, UNet 256-512-1024, DDIM with 50 train / 16 inference steps, warmup EMA (inv_gamma 1, power 0.75 = UMI's EMA), batch 64, 100k steps, LeRobot's lr 1e-4. Full comparison in §3. | LeRobot's diffusion policy supports only ResNet encoders; UMI uses CLIP ViT-B/16 with lr 3e-4. The UNet, scheduler, EMA and horizon follow UMI's workspace config. |
| D15 | **Gripper mask as in UMI; the training data is masked before training, not by the training code.** FastUMI: the zarr is masked with UMI's `mask_and_reencode_fastumi_zarr.py`, then converted with `convert_zarr_to_lerobot.sh`. Teleop-umi: the converter masks each 224×224 frame (default; `--no-gripper-mask` / `GRIPPER_MASK=false` keeps it). Deploy: live 224×224 images are masked (`gripper_mask: true`; `GRIPPER_MASK` in `deploy_umi.sh`, passed as `--policy.gripper_mask`). All three use `crisp_gym/umi/image_mask.py` or UMI's own function, which draw identical pixels. | User decision: align with UMI, which trains on masked data and masks live images (F2), and assume all training data is masked. Masking the data keeps the training code unchanged. The port is tested pixel for pixel against UMI's `draw_predefined_mask`, gives the same pixels with OpenCV 4.7 (UMI env) and 4.13 (pixi), and matches the masked teapot zarr up to JPEG-XL noise. The deploy setting must match the training data: set `GRIPPER_MASK=false` for a policy trained on unmasked images. |
| D16 | **Teleop-umi data: separate converter** to the same absolute schema (`convert_crisp_dataset.py`): TCP = EE ∘ X, Euler/quaternion/axis-angle → axis-angle, width / max width, `action = next state`, the chosen camera square-cropped to 224. Requires `gripper_mode: absolute_continuous`. | User decision: allow LeRobot training on teleop-umi data, with a script separate from FastUMI's. `record_gopro.py` already writes a LeRobot dataset, but in crisp's teleop layout (Euler pose of `panda_hand_tcp`, width in metres, base-frame delta actions, full-size image). One schema means one training path, and the datasets can be merged for co-training when fps (20) and image size match. |
| D17 | **UMI policy config lives in `config/policy/umi/`.** | `deploy_vla.py` offers the second file of `config/policy/` as its prompt default, in directory order. A new top-level file became that default. In a subfolder it is not listed (finding F4). |
| D18 | **Inference runs in a spawned worker; the adapter runs in the control process.** Each 8th step waits for one prediction, as `vla_lerobot_policy` does. | Same structure as the existing wrappers. The adapter is pure numpy and is fully tested without ROS. |
| D19 | **Home pose: `HomeConfig.UMI_EVAL_20261216`**, the `--home_joints` of the 2026-12-16 UMI eval (`1.6669 0.5065 0.2236 -2.3537 -1.3439 1.4323 0.5338`): default `HOME_CONFIG` of `deploy_umi.sh`, and the copy in `umi_gopro_panda.yaml`. `HomeConfig.UMI_EVAL` (`1.4947 0.2323 …`, the November evals) stays. | User decision (2026-12-17): start where the latest UMI eval starts. `UMI_EVAL` was set from an older line of `eval_real.sh`. Both are kept so earlier rollouts can be repeated. The two poses put the UMI TCP about 12 cm and 8° apart (Panda forward kinematics). A test keeps `deploy_umi.sh`, `home.py` and the env YAML in agreement. To compare with UMI, give `eval_real.sh` the same `--home_joints`. |
| D20 | **Gripper open at every episode start.** `UmiLerobotPolicy.reset()` (called by `deploy_vla.py`'s `on_start` after homing) sends `set_target_status(False)` and waits up to 3 s until the gripper reads at least `gripper_max_width` (0.0652 m, fully open for the policy). On timeout it logs a warning and the episode starts anyway. `open_gripper_on_reset: false` turns it off. | Agreed with the user (2026-12-17). UMI's eval opens the gripper after every home move, and its first episode starts open. `deploy_vla.py` opened it only in `on_end`, so the first episode could start closed: the gripper state machine then starts in "closed" and the policy sees a closed gripper at the start, which the training data never has. `set_target_status` instead of `Gripper.open()` because of F7. Done in the UMI policy, so other policies are unchanged. |
| D21 | **`deploy_vla.py` opens the gripper with `crisp_gym.util.gripper_command.open_gripper`** at the end of each episode, instead of `env.gripper.open()`. With open/close status control it sets the stored target status to open (`set_target_status(False)`), which crisp_py keeps re-publishing; with position control it calls `gripper.open()`; no gripper is a no-op. The UMI policy's start-of-episode open (D20) uses the same function. | User decision (2026-12-17): fix F7 for every policy deployed with `deploy_vla.py`, not only UMI. `set_target_status` alone would fail with position control (crisp_py then has no status publisher), so the helper checks `use_binary_status_control`. |
| D22 | **Each chunk executes the steps t+8 … t+15 (`action_offset_steps: 7`), not t+1 … t+8.** The adapter skips the first `action_offset_steps` predicted steps and queues the next `steps_per_inference` (8). The gripper logic is unchanged: whole chunk, first 8 steps as the executed horizon, as in UMI. Set in `umi_config.yaml`; `ACTION_OFFSET_STEPS` in `deploy_umi.sh` overrides it (0 = the previous behaviour). If the offset plus 8 is more than the 15 predicted steps, the rest of the chunk runs (at least its last step) and a warning is logged. | User decision (2026-12-17) after F8: this is the window UMI's `eval_real.py` executes. It timestamps step k at camera frame time + k × 50 ms. When the chunk arrives the frame is 0.19–0.24 s old, so the steps t … t+4 are dropped as past (in the 2026-12-17 rollout the first kept step was 5 in all 132 cycles). `exec_actions` then sends the rest 0.2 s early (`robot_action_latency`), and the interpolator drops waypoints that are now in the past, which leaves t+8/9 … t+15. This last drop is computed from the code and the timing; it is not logged. Our pose observation is fresh, while UMI's is about 0.2 s old, so while moving, 7 puts the target a little further ahead than UMI does: lower it to 5–6 if the arm overshoots or jerks between chunks. The other option discussed, anchoring each chunk on the last commanded target, was dropped: UMI works without it (revisited after F9: D23). A fixed offset is the first step; an offset chosen online is P13. |
| D23 | **The chunk reaches the robot as per-step changes added to the env's last target, as for crisp teleop policies (`use_relative_actions: true` in `umi_gopro_panda.yaml`).** The adapter still builds the absolute targets of the executed steps from the measured pose `T_t`, then queues the changes between consecutive targets: the translation difference and the rotation `R_k R_{k−1}^T`, both in the base frame, which is how the env's relative mode moves its target. The first change of a chunk starts from the chunk step before the executed window (from the measured pose when the window starts at step 0), so chunks join without a jump. The policy's observation is unchanged (measured poses). `use_relative_actions: false` keeps the D22 behaviour (absolute poses from the measured pose, as UMI's `eval_real.py`); the wrapper follows the env's flag and logs the mode at start-up. A warning is logged once when the target gets more than 5 cm or 15° from the arm (e.g. blocked by contact); crisp's error clip (0.1 m / 0.5 rad) limits the force, as for teleop policies. Also as the teleop follower (`gopro_panda_follower.yaml`): `time_to_home` 6 s (was 10 s); the gains were already the same. `ACTION_OFFSET_STEPS` stays 7: with per-step changes it only selects which part of each chunk's motion runs, so test 7 and 0 (teleop policies run from the first step). | User decision (2026-12-18) after F9: align the UMI deploy with the crisp teleop pipeline rather than UMI's `eval_real.py`, so teleop and UMI data train and deploy the same way. crisp teleop records the leader's change per step (`make_teleop_fn`), and at deploy the env adds each predicted change to its last target (`ManipulatorBaseEnv.step`); it never restarts from the measured pose, so when the arm lags the gap grows until the controller moves it. With the same gains, our deploy dropped every rotation the arm had not made at each chunk (F9). |
| D24 | **The UMI env has its own controller gains, in crisp_gym: `control/umi_cartesian_impedance_stiffer.yaml`** (option A): stiffness 900 N/m and 60 Nm/rad (was 600 and 30), rotational damping 5 (was 10), error clip 5 cm / 0.25 rad (was 0.1 m / 0.5 rad); everything else as crisp's default. `control/umi_cartesian_impedance.yaml` is a template with crisp's default values (the D23 runs, F13): for other gains, copy it under a new name and point `umi_gopro_panda.yaml` at the copy; to go back, point it at the template. crisp_gym's copy of `default_cartesian_impedance.yaml` is removed: crisp_py's file of the same name was always used instead (F11), and the teleop envs keep using it, so they are unchanged. `test_control_configs.py` checks the rules below. | User decision (2026-12-18) after F13: a stiffer controller should need less lead and lag less, and the gains must be adjustable from crisp_gym_grp alone (F11). A turns up today's approach within the controller's default caps (900 and 60, so nothing is clamped and no cap changes): a lead of 1.3 cm and 2.9° now makes the pull that took 2 cm and 6° (12 N, 3 Nm), and the rotation is braked half as much (UMI's Polymetis uses damping 2 with 15 Nm/rad). The tighter clip keeps the hardest pull on a blocked arm (stiffness × clip) at 45 N and 15 Nm, against the template's 60 N and 15 Nm; it does not limit normal tracking (the lead was at most 4.1 cm and 9.6°, F13). Rules for gain files: a name crisp_py does not have; exactly the keys of crisp's default file, so each file overwrites what an earlier session set and a teleop env started later sets it all back (values stay on the controller until it is relaunched); stiffness within the caps, which a file may raise up to 5000 N/m and 100 Nm/rad (F11). Homing uses the joint trajectory controller and is unaffected. Option B, if A still lags: crisp's clipped approach (2500 N/m and 100 Nm/rad with the caps raised, damping 100 and 10, clip 1 cm / 0.08 rad), which pulls harder on small errors and at most 25 N and 8 Nm (P10). |
| D25 | **Option B in its own file, `control/umi_cartesian_impedance_clipped.yaml`, now used by `umi_gopro_panda.yaml`:** crisp's clipped approach (crisp_py's `clipped_cartesian_impedance.yaml`): stiffness 2500 N/m and 100 Nm/rad, position damping 100, error clip 1 cm / 0.08 rad (4.6°); rotational damping 10 and everything else as crisp's default. It raises `variable_max_stiffness` to 2500 and 100, as its first keys. The D24 file stays as it was; switching is the env's `from_yaml` line. `test_control_configs.py` now checks every `umi_*.yaml` and that a file raising the caps sets them before any stiffness. | User decision (2026-12-18) after F14, in a separate file. F14: the arm needs about 11 N and 3.3 Nm to move whatever the stiffness, so a stiffer spring shrinks the gap that makes it: about 0.4 cm and 1.9° here, against 1.2 cm and 3.1° with D24. crisp's 200 Nm/rad is above the highest rotational cap the controller accepts (100, F11), so 100. The clip caps the pull at 25 N and 8 Nm (template 60 N and 15 Nm), so on a blocked arm it pulls less than any earlier setting. The largest gaps in F13 and F14 stood for about 25 N, so at such peaks the pull stops growing and the target runs further ahead until the demand drops; watch the gap warning. The caps are set first because crisp_py sends the keys in file order and the controller applies them one at a time; a stiffness set before its cap would be clamped, with a warning, until the cap arrives. Raised caps stay until the controller is relaunched, also for later teleop sessions; harmless, because a cap only limits stiffness above it and every other file stays at or below the default caps. Expected side effect: the arm follows more of the policy's step-to-step jitter (F14). |
| D26 | **The record scripts choose the home pose as the deploy scripts do.** `HOME_CONFIG` in `record_leader_follower.sh` and `record_gopro.sh` is passed as `--home-config` (a `HomeConfig` name). The leader and the follower go there at start-up, before and after each episode, and at the end; the end used each robot's own default before. The Python defaults keep the poses the scripts had fixed (`TOUCH_TABLE`, `GOPRO`); `record_gopro.sh` sets `UMI_EVAL_20261216`, the pose of `deploy_umi.sh` (D19). The pose is saved in `meta/crisp_meta.json` as `home_config: {name, joints, noise}` (`home_config_metadata` in `home.py`). The deploy-time metadata checks of `lerobot_policy`, `vla_lerobot_policy` and `vlsa_lerobot_policy` skip that key. | User decision (2026-12-19): one style for all four scripts. Both record scripts had a fixed pose, so the `home_config` set in `gopro_panda_follower.yaml` had no effect (an env YAML copy is only a fallback for code that homes without a pose). Teleop-umi episodes would have started at `GOPRO`, up to 0.34 rad per joint away from where `deploy_umi.sh` starts. The joints are saved with the name because a pose can change under the same name (`TOUCH_TABLE` did, see `TOUCH_TABLE_V1`). The env does not know the home pose, the deploy script chooses it per run, so comparing the key would always warn "not found in environment metadata". `--resume` rewrites `crisp_meta.json`, as it already did for the env config: resume with the same `HOME_CONFIG`. `test_home_config.py`. |
| D27 | **Teleop-umi recording uses the deploy gains:** `gopro_panda_follower.yaml` loads `control/umi_cartesian_impedance_clipped.yaml`, as `umi_gopro_panda.yaml` does (D25). The other followers (`left_frankagripper_panda`, `general_panda_follower`, ...) keep crisp's defaults. `test_env_yaml` now checks that the two GoPro envs use the same file (it checked that they differ, from D24). | User decision (2026-12-19). The follower then tracks the leader as closely as the arm tracks the policy at deploy. The recorded data does not depend on it: the converter takes the measured poses, not the commands. The clip caps the pull at 25 N, so on fast leader moves the follower lags; teleoperate smoothly. |
| D28 | **The loop rate is set only by `FPS` (`--fps`).** The record and deploy scripts pass it to `make_env` as `control_frequency`; no env YAML sets `control_frequency` any more (default 30.0 for code without a rate). `umi_gopro_panda.yaml` and `gopro_panda_follower.yaml` therefore have no 20 Hz of their own: it is `FPS=20` in `deploy_umi.sh` and `record_gopro.sh`. The UMI policy's `expected_fps` warning now checks `FPS`. `record_gopro.py`'s own `--fps` default is 20 (was 15), so it records at FastUMI's rate also without the `.sh`; `test_env_configs.py` keeps it, `record_gopro.sh` and `deploy_umi.sh` equal to the converter's `UMI_FPS`. | User decision (2026-12-19). `control_frequency` paced nothing (`env.step(block=False)`; the loop sleeps to `1/fps`), so a YAML value could only disagree with the real rate: the teleop YAMLs said 30 while recording ran at 15. Details and the other two rates (target publishing 50 Hz, controller 1 kHz): `docs/lerobot-v0.7.0.md`, "`control_frequency` comes from `--fps`". |

## 6. Findings in the existing code

- **F1: UMI `eval_real.py` gives the policy the gripper width in metres.** `BimanualUmiEnv` stores
  libfranka's `gripper_position` (metres, 0–0.065), and `get_real_umi_obs_dict` passes it to the
  policy unchanged. A FastUMI-trained policy was trained on the 0–1 fraction. The output side is
  rescaled (`-ngs` help), the input side is not. The crisp deployment uses the fraction (D8; a test
  checks that deploy features equal training features), so the same checkpoint behaves
  differently in the two pipelines. A fix in UMI would divide the observation by
  `max_gripper_width` when `--no_gripper_scale` is not set (P7).
- **F2: Gripper masking (corrected).** UMI's flow is consistent. Before training,
  `scripts/mask_and_reencode_fastumi_zarr.py` blacks out the gripper region in the FastUMI zarr
  (checked on `universal_manipulation_interface/data/ian_pick_teapot_v1_combined/`: the region is
  black in every sampled frame). `eval_real.py` without `-ngm` blacks out the same region in live
  images with the same call (`draw_predefined_mask`, gripper polygon only, anti-aliased, on the
  224×224 image). The region covers 21% of the image. Our LeRobot dataset was converted from the
  unmasked zarr in `FastUMI_Data/dataset/` (checked: the region holds normal image content). So
  this pipeline currently trains and deploys without the mask: consistent with itself, but
  different from the UMI checkpoints. An earlier version of this page wrongly reported the UMI
  eval command as inconsistent. Resolved by D15.
- **F3: crisp angle-axis observations.** `_flip_rotation_vector_if_needed` negates the rotation
  vector when its sign changes (and at the first frame when `x < 0`). That is the inverse rotation,
  so the observation is wrong unless the angle is close to 180°. This affects datasets recorded with
  `orientation_representation: angle_axis`. Euler recordings (the default, and
  `gopro_panda_follower.yaml`) are fine. The UMI path avoids it (D12), and the converter warns for
  angle-axis recordings. Not fixed here (out of scope).
- **F4: `deploy_vla.py` prompt default.** `policy_configs[1]` depends on the directory order. That
  order comes from the filesystem, so the default can differ between machines (see D17).
- **F5: Down-sampling.** For FastUMI data, `obs_down_sample_steps` in `umi.yaml` must be 1 (D5;
  already noted in ZARR_TO_LEROBOT.md §7).
- **F6: Gripper adapter open threshold (wrong conclusion of 2026-12-14; fixed in F12).**
  `crisp_py_gripper_adapter.py` acts on a close command only when the measured opening is above
  the threshold of `GripperClient.is_open` (then 0.07 m), and on an open command only when it is
  below. This is the same adapter for teleop, `deploy_vla.sh` and this pipeline. The concern was
  that `eval_robots_config.yaml` records 0.0652 m as the largest opening with the UMI fingertips.
  On 2026-12-14 the user measured 0.0799 m on `gripper/joint_states` with the gripper open, and
  this finding concluded that close commands go through. Every UMI deploy from 2026-12-17 on reads
  0.0653 m when open, so every close command was ignored (F12).
- **F7: `Gripper.open()` can be undone by the re-published close command.** crisp_py's `Gripper`
  stores the last `set_target_status` value (what `_set_gripper_action` uses) and re-publishes it
  on `gripper/gripper_status_commands` at 30 Hz (`publish_frequency`). `Gripper.open()` publishes
  "open" once and leaves the stored value unchanged. If an episode ends with the gripper closed,
  `on_end`'s `env.gripper.open()` makes the adapter open it; once the width passes 0.07 m
  (`GripperClient.is_open`) the next re-published "close" closes it again. The adapter does not
  block while the gripper moves, so nothing prevents this. Found by reading `crisp_py/gripper/gripper.py`
  and `crisp_py_gripper_adapter.py`, not yet seen on the robot. It affects `on_end` for every
  policy deployed with `deploy_vla.py`; a policy whose first action is "open" hides it. Fixed in
  `deploy_vla.py`'s `on_end` and in the UMI policy (D20, D21), and for the follower in
  `record_gopro.py` and `record_lerobot_format_leader_follower.py` (logged in
  `docs/teleoperation_classes.md` §4, item 7; the button-operated leader keeps its one-shot open
  on purpose). Still one-shot: `deploy_policy.py`, `ManipulatorBaseEnv.home()` and
  `teleop_robot.py` (not changed).
- **F8: First robot run: the arm crawled (2026-12-17; fixed by D22).** In a 105 s episode
  (`IanHHH698/eval_dp_umilerobot`) the arm travelled 19.5 cm (0.2 cm/s) and stalled at every
  chunk. Training and data were ruled out: the checkpoint's normalization stats equal the stats
  recomputed from the masked dataset, and on training frames the policy predicts 41.8 mm per 8
  steps vs 41.2 mm in the demos. On the robot the executed targets (t+1 … t+8) were 0.9–6.5 mm
  from the arm at rest. At that distance the Franka under Cartesian impedance barely moves
  (0.5–5% of the offset per 50 ms step), so the arm made 14% of each chunk. The next chunk then
  started again from the measured pose, dropping the rest. The crawling arm looked to the policy
  like a hand that has stopped. In the demos that means a pause: after 5 cm of travel, a hand
  slower than 0.5 mm/frame moves only 3–4 mm in the next 8 frames. So the policy kept planning
  slowly. Its plan did grow with progress (t+8 from 3.5 to 12.6 mm after about 10 cm), but not
  enough to get out of the range where the arm barely moves.
  A UMI rollout the same day (`eval_real.sh`, 2 episodes,
  `data/eval_ian_pick_teapot_v1_umi_20261216/20261217_152136`) used checkpoint 2026.11.10, trained
  on `ian_pick_teapot_v1` with CLIP ViT-B/16. It plans the same slow start (t+8: 3.8–6.6 mm) and
  its arm under Polymetis responds as weakly to small offsets (2–8 mm: 1–5% per step). But it
  executes t+8/9 … t+15 (D22), whose targets are 5–15 mm ahead at the start and 1–3 cm while
  moving. Its arm made about 100% of each plan and travelled 1.0–1.6 m in 25 s.
  Checked and not the cause: image brightness (live 35% brighter than training; a darkened
  replay plans no more), mask position, rotation, inference time (43.5 ms). The analysis
  scripts are not in the repo.
- **F9: With D22 the arm moved but did not tilt down, and passed over the cup (2026-12-18;
  addressed by D23).** Two runs (`eval_dp_umilerobot_action_offset_7` and `_5`) moved 70–80 cm in
  16–21 s, went over the yellow cup and never closed the gripper (predicted closing at most 0.07;
  about 0.5 when holding in the demos). Normalization and frames are fine: on training frames the
  predicted rotation per axis correlates 0.97–0.99 with the demos, and on the robot the policy asks
  for the demos' directions, including tilting the camera down (the demos tilt about 27° by the
  grasp). The arm did not follow the rotations. Summed over all chunks (asked → achieved, in the
  gripper frame): tilt +98° → −15° and +52° → −10° (the camera tilted up), roll +59° → +3° and
  +44° → +4°, yaw +53° → +61° and +59° → +48°. Each chunk asked for about 1° of tilt, about 0.5 Nm
  with `k_rot` 30 Nm/rad, and the next chunk started again from the measured pose, dropping what
  the arm had not done. Moving the arm also dragged the tilt up (offset 7: −0.54° per chunk in the
  faster half of the chunks, −0.18° in the slower half). The policy did react: it asked for more
  tilt as the camera tilted up (correlation −0.95, up to 4.4° per chunk), but the arm only stopped
  drifting at 3.5–4.5° per chunk, after about 15 s, when it had passed the cup. UMI's rollouts also
  restart from the measured pose and get only 18–20% of the tilt they ask for, but there the
  achieved tilt follows the asked one (correlation 0.78–0.82, here 0.33–0.42) and moving does not
  drag it up, so the camera reached +17–20°. The live gains
  (`ros2 param dump /right/cartesian_impedance_controller`; the robot's namespace is `right`) equal
  `default_cartesian_impedance.yaml`. The nullspace pulls the joints toward the home posture
  (crisp_py sets that reference after homing), but the wrong-way tilt is already there in the
  first 10 cm, so it is not the main cause. crisp teleop policies use the same gains without this
  problem because each step is added to the last target (D23). The eval datasets do not record
  joint angles. The analysis scripts are not in the repo.
- **F10: Why crisp's Cartesian impedance controller follows small, slow targets poorly
  (2026-12-18; read from the source, not measured on the robot).** Source:
  `utiasDSL/crisp_controllers` 0279dc8 (2026-08-16), the commit the robot PC builds (checked over
  ssh, no local changes), with our gains (`default_cartesian_impedance.yaml`,
  equal to the live values, F9). The CRISP paper (arXiv 2509.06819, Fig. 2) also shows a
  steady-state error after a step target on an FR3 (CI: 4.7 mm, 0.053 rad), with gains it does not
  list.
  - **A spring and a damper only.** The task torque is `Jᵀ(K e − D J q̇)`
    (`use_operational_space: false`). It has no integral term and no target velocity, so the arm
    settles where the error makes just enough torque to hold it against what the model leaves out.
  - **Small errors make small torques.** 1° gives 0.52 Nm (`k_rot` 30), 3 mm gives 1.8 N
    (`k_pos` 600). The Panda joint friction in crisp's own friction model (Gaz et al.) is 0.1–0.7
    Nm per joint at speed.
  - **The friction compensation barely acts at policy speeds.** It (`use_friction: true`) is zero
    at rest by construction and ramps up around 0.06–0.2 rad/s of joint speed. At the speed the
    policy asks for (1° per chunk ≈ 0.04 rad/s) it supplies 0.03–0.08 Nm per joint, a fifth of
    the friction or less. Its parameters are the published Panda values, not identified on this
    arm.
  - **Heavy rotational damping.** `d_rot` 10 against `k_rot` 30: a target moving 1° per chunk
    trails by rate × d/k ≈ 0.8° even without friction, about one chunk of rotation (time constant
    0.33 s; translation 60/600 = 0.1 s). UMI's Polymetis gains give 2/15 = 0.13 s and
    37/750 = 0.05 s.
  - **Rotation is soft next to translation** (30 Nm/rad vs 600 N/m). While the arm moves, a force
    on the TCP needs a rotation error to balance it. This would fit F9's tilt drift growing with
    speed (not verified).
  - **Gravity, partly checked.** `use_gravity_compensation: false`, so Franka's own compensation
    applies, with the end-effector load set on the robot. The robot state (2026-12-18) reports
    `m_ee` 1.146 kg, more than a bare Franka Hand, so the camera is probably included, but with
    the hand's default centre of mass (−0.01, 0, 0.03 m) and `m_load` 0. At rest, untouched as
    far as known, Franka's external wrench estimate was 1.8 N and 1.1 Nm (`o_f_ext_hat_k`). About
    1 Nm at `k_rot` 30 is a 2° offset, but a cable pull or estimator bias gives similar values.
  - **Not the cause at these sizes.** The target filter: `filter.target_pose` 0.1 per 1 kHz tick
    takes 90% of a new target each millisecond. Also the error clip (0.1 m / 0.5 rad), the torque
    rate limit (`max_delta_tau` 0.5 Nm per tick) and the output-torque filter.
  - **Effect on anchoring.** Restarting each chunk at the measured pose (D22) adds a constant
    tracking offset again at every chunk, so it builds into a drift. Adding the changes to the last
    target (D23) keeps it constant. With an arm that tracks well, both give the same targets
    ([§1 figure](#how-a-chunk-reaches-the-robot-d22-d23)).
- **F11: Where the controller settings come from (2026-12-18).** Three layers; a later one
  overrides only the keys it sets:
  1. Code defaults: `src/crisp_controllers/src/cartesian_controller.yaml` on the robot PC
     (`~/Desktop/ian/code/pixi_panda_ros2_platform`). Changing them needs a rebuild. Among them:
     `filter.target_pose` 0.1, kinematic nullspace projector, `nullspace.max_tau` 5, joint-limit
     repulsion (0.1 rad, 5 Nm), damping 2√k when a `d_*` is not positive, and
     `variable_max_stiffness` 900 N/m and 60 Nm/rad.
  2. Launch values: the `cartesian_impedance_controller` block of
     `src/franka_bringup/config/controllers.yaml` on the robot PC, read at launch. Still in force:
     `filter.q`, `filter.dq`, `filter.output_torque` 0.5. Its `k_pos` 400, `nullspace.stiffness`
     2 and `use_friction: false` are overridden by layer 3.
  3. Env file, set as ROS parameters when the env starts (`ManipulatorBaseEnv.initialize`):
     `cartesian_control_param_config` in the env YAML: `default_cartesian_impedance.yaml` for
     `gopro_panda_follower` and `left_frankagripper_panda`, and for `umi_gopro_panda` until D24.
     `find_config` searches crisp_py's `config/` before crisp_gym's, so the file used is crisp_py's
     copy in the pixi env, not `crisp_gym/config/control/default_cartesian_impedance.yaml`. The
     two were identical; editing the crisp_gym copy had no effect, so D24 removed it. Setting
     `CRISP_CONFIG_PATH` reverses the order (`path.py` reverses the whole list): its folders, then
     crisp_gym's, then crisp_py's, so the crisp_gym copy would then have won. A file with a new
     name in `crisp_gym/config/control/` is found either way. `higher_nullspace_stiffness.yaml`
     there is not used by any env, and its values equal the default (its changes are commented out
     or set back).

  The stiffness caps apply to parameter values too: a `k_pos` above 900 or `k_rot` above 60 is
  clamped with a log warning, not refused. The caps are parameters themselves
  (`variable_max_stiffness.translational` and `.rotational`, not set in the robot PC's
  `controllers.yaml`), so the env file can raise them, but only up to their bounds of 5000 N/m and
  100 Nm/rad. A cap above its bound is refused, and crisp_py's `set_parameters` then raises at env
  start. crisp_py's `clipped_cartesian_impedance.yaml` (`k` 2500 / 200, `d` 100 / 10, clip 1 cm /
  0.08 rad; the robot PC's `testfiles/control/` has the same file) therefore runs at most at 2500 /
  100 with the caps raised; `k_rot` 200 needs a code change (layer 1). The controller re-reads its
  parameters every cycle and recomputes stiffness and damping, so no parameter is read-only and no
  relaunch is needed. The parameters stay set on the controller until it is relaunched, including
  for a later teleop session.
- **F13: D23 on the robot: the arm tilts and grasps the cup with offset 0 and 7 (2026-12-18).**
  One episode each (`eval_dp_umilerobot_action_offset_0_fixed_rotation`, `..._7_fixed_rotation`),
  compared with the two F9 runs. The target is rebuilt by adding the recorded per-step actions to
  the first measured pose.

  | | F9, offset 7 | F9, offset 5 | D23, offset 0 | D23, offset 7 |
  |---|---|---|---|---|
  | Policy sends close (the hand closes since the adapter fix, F12) | never | never | 24.8 s | 23.6 s |
  | Tilt asked → achieved (sum over chunks) | +98° → −15° | +51° → −10° | +26° → +19° | +30° → +28° |
  | Per-chunk correlation, asked vs achieved (3 axes) | 0.5 / 0.3 / 0.6 | 0.6 / 0.4 / 0.4 | 1.0 / 0.7 / 0.9 | 0.9 / 0.8 / 0.9 |
  | Target ahead of the arm (median, max) | 1.3 cm, 2.9 cm; 1.9°, 5.0° | 0.9 cm, 3.3 cm; 1.5°, 4.2° | 1.9 cm, 4.1 cm; 6.4°, 9.6° | 1.9 cm, 3.6 cm; 5.4°, 8.0° |
  | Arm behind the target (best-aligning shift) | 0.25 s | 0.25 s | 0.35 s | 0.35 s |
  | TCP speed | 4.1 cm/s | 4.6 cm/s | 3.4 cm/s | 3.6 cm/s |

  The controller is as slow as before: the arm still runs about 0.35 s behind its target. With
  D23 the target builds a lead of about 2 cm and 6° (12 N and 3 Nm with our gains), and it was
  never more than one chunk with D22 (1–1.5 cm, 2°, 1 Nm). That lead is what overcomes friction
  and damping (F10), so the arm now makes what the policy asks for. The policy no longer has to
  over-ask: it asked for about +30° of tilt in total, close to the demos' 27° by the grasp. The
  gap stayed below the 5 cm / 15° warning. Offset 7 was a little faster and closer on tilt; it
  executes each chunk's plan 7 steps later, which may offset part of the 0.35 s lag. One episode
  each, so this difference is not established.
- **F12: The gripper adapter ignored the close command (2026-12-18; low-level control, fixed in
  the adapter, works on the robot).** A low-level control problem: the policy and crisp_gym sent
  the close command, and the ROS 2 gripper adapter between crisp_py and the Franka Hand
  (`pixi_panda_ros2_platform`) dropped it. In
  `eval_dp_umilerobot_action_offset_5_rotation_debug2` the arm tracked the cup and tilted down,
  and the policy sent close: the recorded gripper action (what `env.step` received) is 1.0 from
  frame 368 (18.4 s) for 72 frames (3.6 s), the first close command of any UMI run. The measured
  opening stayed 0.0653 m (±5 µm) in every frame, and the camera shows the fingertips not moving
  with the cup between them. The env called `set_target_status(True)` and crisp_py re-published it,
  but the adapter closes only when the opening is above its threshold, then 0.07 m. The user then
  read 0.06528 m on `/right/gripper/joint_states` with the gripper open. All UMI eval recordings
  from 2026-12-17 on read 0.0653–0.0654 m open, close to UMI's `gripper_max_width` 0.0652 for this
  robot; the 0.0799 m of F6 no longer holds. The same check also blocked the arm's right button
  from closing. The policy released 3.6 s later, probably because it still saw an open gripper
  (raw predictions are not recorded). Fix (user decision: keep the binary open/close logic, only
  change the threshold): `GripperClient.is_open` in `pixi_panda_ros2_platform`'s
  `src/franka_bringup/scripts/crisp_py_gripper_adapter.py` uses 0.06 m. That is 5 mm below the
  open reading, and as high as possible, because the same check blocks the open command while the
  gripper holds an object wider than the threshold. Checked offline with ROS stubbed out: 0.07 m
  ignores a close at 0.0653 m; 0.06 m closes, and opens when holding 35 mm and 55 mm. Applied on
  the robot PC's clone and the robot launch restarted, without a rebuild: the workspace is built
  with `--symlink-install`, so the installed script is a link to the source file, and Python reads
  it when the node starts. On the robot the gripper now closes on the policy's command (user,
  2026-12-18). Any setup that reads a different open width (other fingertips, a new gripper
  homing) must keep the threshold below that width: check `gripper/joint_states` with the gripper
  open.
- **F14: D24 on the robot: the arm tracks closer; the remaining gap is mostly a constant load,
  not delay (2026-12-18).** One episode at offset 0 (`eval_dp_umilerobot_action_offset_0_stiff900`),
  compared with F13's offset-0 run (crisp's default gains). Measured as in F13.

  | | F13, offset 0 (600 N/m, 30 Nm/rad) | D24, offset 0 (900 N/m, 60 Nm/rad) |
  |---|---|---|
  | Target ahead of the arm (median, max) | 1.9 cm, 4.1 cm; 6.4°, 9.6° | 1.2 cm, 2.8 cm; 3.1°, 4.0° |
  | Arm behind the target (best-aligning shift) | 0.35 s | 0.25 s |
  | Tilt asked → achieved (sum over chunks) | +26° → +19° (70%) | +23° → +20° (88%) |
  | Per-chunk correlation, asked vs achieved (3 axes) | 1.0 / 0.7 / 0.9 | 1.0 / 0.8 / 1.0 |
  | Gap as pull (median, stiffness × gap) | 11.6 N, 3.4 Nm | 11.0 N, 3.3 Nm |
  | Speed while moving, commanded / arm | 4.0 / 3.9 cm/s | 3.7 / 3.5 cm/s |
  | Policy sends close | 24.8 s | 27.6 s |
  | Change of rotation per frame (RMS), arm / commanded | 0.04° / 0.17° | 0.08° / 0.17° |

  - **The gains were in force:** the gap shrank by the stiffness ratio (1.5× and 2×), and the
    pull it stands for stayed at about 11 N and 3.3 Nm. The arm needs that pull to move,
    whatever the stiffness; a stiffer spring makes it from a smaller gap. The clip (5 cm, 14°)
    never engaged.
  - **The remaining gap is mostly a constant load, not delay:** of the 1.2 cm, a median 1.0 cm
    is along the direction of motion and 0.8 cm across it. The rotation gap is mostly a steady
    +2.6° about the tilt axis, while the tilt turns about 1°/s; the 0.25 s lag and the damping
    explain less than 0.3° of that. So most of it is a static resistance: friction at low speed
    (crisp's friction model gives almost nothing near zero velocity) or a gravity or payload
    model mismatch (F10). Holding the same pull with crisp's clipped gains (B) would take about
    0.4 cm and 1.9°. A controller with an integral term would remove it, but crisp's has none.
  - **More jitter, but no oscillation:** the arm now follows more of the policy's step-to-step
    jitter (rotation 2×, position 1.5×). The commanded targets are rougher still, and there is
    no new frequency peak and no alternating sign, so this is the arm following the targets more
    closely, not the controller ringing.
  - **The episode was slower because of the policy:** it commanded 3.7 cm/s instead of 4.0, and
    the arm kept up with that. It also asked for less rotation (tilt +23° instead of +26°, yaw +5°
    instead of +13°), perhaps because the arm now does what it asks. With one episode each, this
    is not established.
- **F15: D25 on the robot: the arm follows its target within 0.5 cm and 1.8°, 0.1 s behind;
  the jitter that remains comes from the chunk joins (2026-12-18).** One episode at offset 0
  (`eval_dp_umilerobot_action_offset_0_stiff2500`), compared with F13's and F14's offset-0 runs.

  | | crisp default (F13) | D24, 900 / 60 (F14) | D25, 2500 / 100 |
  |---|---|---|---|
  | Target ahead of the arm (median, max) | 1.9 cm, 4.1 cm; 6.4°, 9.6° | 1.2 cm, 2.8 cm; 3.1°, 4.0° | 0.5 cm, 1.1 cm; 1.8°, 3.4° |
  | Arm behind the target (best-aligning shift) | 0.35 s | 0.25 s | 0.10 s |
  | Pull (median, from the clipped error) | 11.6 N, 3.4 Nm | 11.0 N, 3.3 Nm | 12.4 N, 3.1 Nm |
  | Error clip reached | never | never | never |
  | Speed while moving, commanded / arm | 4.0 / 3.9 cm/s | 3.7 / 3.5 cm/s | 4.3 / 4.2 cm/s |
  | Policy sends close | 24.8 s | 27.6 s | 22.8 s |
  | Change of velocity per frame (RMS), arm / commanded | 0.33 / 0.96 mm | 0.48 / 1.08 mm | 0.84 / 0.99 mm |

  - **The gains were in force, with the raised caps:** the gap shrank by the stiffness ratio
    again; clamped at the default caps it would have stayed at F14's 1.2 cm and 3.1°. The pull
    stayed at about 12 N and 3.1 Nm, a third run with the same constant load (F14). The error clip
    (1 cm, 4.6° per axis, gripper frame) was never reached, so the pull was never limited and the
    target never ran away: the largest gap was 1.1 cm and 3.4°, far from the 5 cm / 15° warning.
  - **Asked and achieved now agree:** over the chunks the target turned +15° about the tilt
    axis and the arm +19°; the difference is the gap at the start and end, now a few degrees. The
    camera tilted +23° from start to end (demos: 27° by the grasp).
  - **Fastest of the three:** the policy commanded 4.3 cm/s and the arm kept up (4.2 cm/s); it
    sent close at 22.8 s. One episode each, so the speed order is not established.
  - **The arm now passes on almost all of the policy's jitter (position 85%), and that jitter sits
    at the chunk joins.** The commanded velocity changes most at the step from one chunk to the
    next (1.2–1.9 mm against about 0.7 mm inside a chunk), and the arm's one frame later (1.7 mm
    against about 0.6 mm; with D24 0.8 against 0.4). Eight steps per chunk at 20 Hz is the
    2.5 Hz peak seen in every run's spectrum. Each new chunk starts at a slightly different speed
    than the last one ended, and a stiff arm follows that step. Rotation shows a little more fast
    motion than before (71% of its frame-to-frame change above 4 Hz, against 56–58%) and a slight
    alternating sign (lag-1 correlation −0.18). The recording is at 20 Hz, so it cannot show an
    oscillation above 10 Hz; buzzing would be heard rather than seen in this data. Smoothing the
    joins is P14.

## 7. Files

`crisp_gym/umi/` imports only numpy, torch and LeRobot (no ROS, no crisp_py), so it runs in the
training image and in tests. The training image imports it from the bind-mounted source tree.

**Training**

| File | What it is for |
|---|---|
| `docker/docker_train_umi_dp.sh` | Training launcher (`POLICY=umi_dp`): UMI's model settings plus the same logging and checkpoint flags as `docker_train_dp.sh` |
| `crisp_gym/umi/train.py` | Entry point `python -m crisp_gym.umi.train`: takes the `--umi.*` options, installs the dataset hook, then runs `lerobot-train` with the remaining arguments |
| `crisp_gym/umi/dataset.py` | `UmiRelativeDataset`: wraps a LeRobot dataset and returns UMI's relative features for each sample; computes their normalization stats |
| `crisp_gym/umi/relative_features.py` | Feature layout (16-d state, 10-d action) and the transforms shared by training and deployment |
| `crisp_gym/umi/pose_repr.py` | numpy pose maths: axis-angle, quaternion, Euler xyz, 6D rotation, relative transforms |

**Deployment**

| File | What it is for |
|---|---|
| `crisp_gym/scripts/deploy_umi.sh` | Deploy launcher: `deploy_vla.py` with the UMI policy config, env and home pose, 20 Hz, gripper mask and action offset (`ACTION_OFFSET_STEPS`, D22) |
| `crisp_gym/policy/umi_lerobot_policy.py` | crisp policy `umi_lerobot_policy`: runs the model in a worker process, checks the env at start-up, opens the gripper at each episode start (D20), reads pose, gripper and image at each step; follows the env's `use_relative_actions` and warns when the target gets far from the arm (D23) |
| `crisp_gym/umi/deploy.py` | `UmiDeployAdapter`: robot pose → relative features → policy → EE targets, queued as per-step changes (`relative_actions`, D23) or absolute poses; 8 actions from the chunk step t+8 (`action_offset_steps`, D22); gripper decisions; target-gap warning. No ROS |
| `crisp_gym/umi/inference.py` | `UmiPolicyRunner`: loads the checkpoint and its pre/post-processors, predicts one chunk |
| `crisp_gym/umi/gripper.py` | UMI's gripper state machines, ported, and `GripperCommander` (prediction → open/close) |
| `crisp_gym/umi/image_mask.py` | UMI's gripper mask (`draw_predefined_mask`, gripper polygon, anti-aliased), used on live images and by the teleop-umi converter (D15) |
| `crisp_gym/util/gripper_command.py` | `open_gripper`: opens the gripper with the command crisp_py keeps re-publishing (F7, D21); used by `deploy_vla.py`, the UMI policy and the follower in both recording scripts |
| `crisp_gym/scripts/deploy_vla.py` (changed) | `on_end` opens the gripper with `open_gripper` (D21) |
| `crisp_gym/config/policy/umi/umi_config.yaml` | Deploy parameters: steps per inference, action offset (D22), TCP offset, gripper logic, live gripper mask, gripper open at episode start |
| `crisp_gym/config/envs/umi_gopro_panda.yaml` | Deploy env (rate from `FPS`, D28): axis-angle actions added to the last target (`use_relative_actions: true`, D23), homing time (6 s) as the teleop follower, own gains (`umi_cartesian_impedance_clipped.yaml` since D25, before that `_stiffer`, D24), GoPro `front` 224×224, home pose `UMI_EVAL_20261216` |
| `crisp_gym/config/control/umi_cartesian_impedance.yaml` | Template with crisp's default gains (the D23 runs, F13) and notes on how gain files are found and applied; copy it under a new name for other gains (D24) |
| `crisp_gym/config/control/umi_cartesian_impedance_stiffer.yaml` | Option A (D24, F14): stiffness at the controller's default caps, half the rotational damping, tighter error clip |
| `crisp_gym/config/control/umi_cartesian_impedance_clipped.yaml` | Option B, the UMI env's gains since D25: crisp's clipped approach, 2500 N/m and 100 Nm/rad with the caps raised, clip 1 cm / 0.08 rad |
| `crisp_gym/config/control/default_cartesian_impedance.yaml` (removed) | Was a copy of crisp_py's file of the same name, which was always used instead (F11, D24) |
| `crisp_gym/config/home.py` (changed) | Adds `HomeConfig.UMI_EVAL_20261216` (default) and `UMI_EVAL`: the `--home_joints` of the user's UMI evals (D19); `HOME_CONFIG_META_KEY` and `home_config_metadata`, the home pose entry of `crisp_meta.json` (D26) |
| `crisp_gym/policy/lerobot_policy.py`, `vla_lerobot_policy.py`, `vlsa_lerobot_policy.py` (changed) | `_check_dataset_metadata` skips the recording's `home_config` entry (D26) |
| `crisp_gym/policy/__init__.py` (changed) | Registers `UmiLerobotPolicy` |

**Teleop-umi data**

| File | What it is for |
|---|---|
| `crisp_gym/umi/convert_crisp_dataset.py` | Rewrites a `record_gopro.py` recording in the FastUMI dataset's schema (D16) and masks the gripper (D15) |
| `crisp_gym/scripts/convert_teleop_umi.sh` | Wrapper with the source/destination settings at the top |
| `crisp_gym/scripts/record_gopro.py`, `record_gopro.sh` (changed) | `--home-config` / `HOME_CONFIG` for leader and follower, saved in `crisp_meta.json`; the script sets `UMI_EVAL_20261216` (D26). `record_lerobot_format_leader_follower.py` and `record_leader_follower.sh` got the same option (default `TOUCH_TABLE`) |

**Tests and docs**: `tests/test_umi_*.py` (§8), `tests/umi_test_utils.py` (synthetic trajectories,
loading UMI's modules for comparison), this page, its figure `media/umi_chunk_anchoring.svg` (§1),
and the "UMI handheld data (FastUMI)" section of the README.

## 8. Tests

| Test | Checks |
|---|---|
| `test_umi_pose_repr.py` (13) | pose maths against scipy and UMI's `pose_util`; one sample equals UMI's `UmiDataset` computation; action round trip equals UMI's `convert_pose_mat_rep` backward; world-frame invariance |
| `test_umi_dataset.py` (10) | every wrapped sample equals the reference (including episode padding); images and `_is_pad` pass through; stats; noise touches only the `wrt_start` dims; pickling; episode subsets |
| `test_umi_gripper.py` (12) | ported state machines decide exactly as UMI's on random sequences; polarity; horizon aggregation |
| `test_umi_deploy.py` (42) | deploy features equal training features on the same trajectory; a perfect policy reproduces the true future EE poses through the TCP offset, with action offset 0 and 7; with relative actions (D23) the changes added to the target trace the true future poses, rebuild each chunk's targets (offset 0 and 7), keep advancing when the arm lags (absolute targets start over) and match crisp's own update (scipy); the target-gap warning fires once per excursion and in the wrapper; executed window, offsets past the chunk, invalid offsets, gripper horizon unchanged, `--policy.action_offset_steps` and `deploy_umi.sh` (D22); reset/start pose; live images masked by default and passed through with the mask off; `--policy.gripper_mask`; env checks; YAML configs; `deploy_umi.sh` sets the mask; gripper opened at episode start with the re-published command, waiting, timeout and switch (D20); home pose the same in `deploy_umi.sh`, `home.py` and the env YAML (D19); env YAML aligned with the teleop follower: relative actions, 6 s homing (D23); own gains file from crisp_gym (D24) |
| `test_control_configs.py` (6) | gain files in `crisp_gym/config/control/`: none shares a name with crisp_py's (it would be used instead); stiffness within the caps in force and caps within the controller's bounds; every `umi_*.yaml` sets exactly crisp's default keys (raised caps allowed); raised caps come before any stiffness (D25); the template equals crisp's default; no UMI file pulls harder on a blocked arm than the template (D24) |
| `test_gripper_command.py` (5) | `open_gripper` sets the re-published status with status control, uses `open()` with position control, ignores no gripper; `deploy_vla.py` and both recording scripts no longer call `env.gripper.open()` (D21); the recording scripts keep the leader's one-shot open |
| `test_umi_image_mask.py` (7) | the mask equals UMI's `draw_predefined_mask` pixel for pixel (uint8 and float, several sizes; skipped without the UMI repo); masked area at 224×224; input not modified |
| `test_umi_train.py` (8) | argument split (misspelled `--umi.` options fail); hook installation; the installed LeRobot still has the hook; both splits wrapped |
| `test_umi_convert.py` (9) | converter output against scipy; gripper fraction; next-state action; center crop then gripper mask (or no mask with the option off); result trains with the wrapper |
| `test_home_config.py` (6) | the `crisp_meta.json` home entry (name, joints, noise; unknown names refused); all four record/deploy `.sh` pass a valid `HOME_CONFIG` as `--home-config`; both record scripts have the option with the old pose as default and no fixed `HomeConfig.<pose>` left; `record_gopro.sh`, `deploy_umi.sh` and both GoPro env YAMLs share the pose; the three deploy metadata checks skip `home_config` but still report a real mismatch (D26) |
| `test_umi_real_dataset.py` (4) | on the local teapot dataset (skipped if absent): finite, ranges, metres per 50 ms step, bimodal gripper |
| `test_umi_train_integration.py` (3) | real `lerobot-train` (tiny model, CPU) through the hook with an eval split → checkpoint with 16-d state / 10-d action and identity rot6d stats → `UmiPolicyRunner` predicts 15×10 → adapter outputs actions |

```bash
pixi run -e jazzy-lerobot python -m unittest discover -s tests -v       # all; integration skipped
pixi run -e jazzy-policy python -m unittest tests.test_umi_train_integration -v
```

Results on 2026-12-18 (after D23): 144 tests in `jazzy-lerobot`, all passed, 7 skipped: the 3
integration tests (no diffusers there) and the 4 `test_umi_real_dataset.py` tests, whose default
path (`FastUMI_Data/dataset/lerobot/ian_pick_teapot_v1_combined`, unmasked) no longer exists. With
`UMI_LEROBOT_DATASET` pointing at the masked `ian_pick_teapot_v1_combined_masked_tag`, those 4 pass.
In `jazzy-policy` the 3 integration tests and `test_umi_deploy.py` (45 tests) passed. `ruff check .` passes.

After D25: 150 tests in `jazzy-lerobot`, 7 skipped as above, and 1 failure:
`test_deploy_script_sets_action_offset`, because the local `deploy_umi.sh` has
`ACTION_OFFSET_STEPS=0` for the F13 and F14 runs, and the test expects the committed default of
7. In `jazzy-policy`, `test_umi_deploy.py`, `test_control_configs.py` and `test_env_configs.py`
(53 tests) gave the same one failure. `ruff check .` passes.

After D26 (2026-12-19): 156 tests in `jazzy-lerobot`, 7 skipped as above, 2 failures, both from
local settings, not from D26: `test_deploy_script_sets_action_offset` as above, and
`test_env_yaml`, which expected the deploy env's gains to differ from the teleop follower's (D24)
while the local `gopro_panda_follower.yaml` uses the same `umi_cartesian_impedance_clipped.yaml`.
In `jazzy-policy`, `test_home_config.py`, `test_umi_deploy.py`, `test_env_configs.py` and
`test_control_configs.py` (59 tests) gave the same two failures. `ruff check .` passes.
After D27, `test_env_yaml` checks the same file and passes; only
`test_deploy_script_sets_action_offset` still fails, as above. After D28: 159 tests in
`jazzy-lerobot`, 7 skipped, the same one failure; `test_env_yaml` builds the UMI env at `FPS`
from `deploy_umi.sh`, and `test_env_configs.py` checks that the rate comes from `--fps`.

## 9. Before the first robot run

- **Training data and mask agree:** the checkpoint must come from a masked dataset while
  `GRIPPER_MASK=true` (D15). A policy trained on the current unmasked Hub dataset
  (`pick_teapot_v1_combined_umi_to_lerobot`) needs `GRIPPER_MASK=false`.
- **Home pose:** `UMI_EVAL_20261216` (D19). When comparing with a UMI rollout, use the same
  `--home_joints` in `eval_real.sh`, and its combined checkpoint (the training data of this policy).
- **TCP offset:** measure it if the fingertips on the robot differ from the FastUMI gripper
  (`ee_to_tcp_xyz`).
- **Gripper scale:** the policy expects the same opening fraction on the robot as on the FastUMI
  gripper for the same object. In the teapot data, holding is about 0.45–0.55 open. With
  `gripper_max_width` 0.0652 m that is a Franka width of about 30–36 mm. Compare with the handle.
- **Gripper force:** the adapter grasps with 50 N; UMI's eval used 20 N (§4).
- **Latency:** each prediction blocks one control step (logged as "Frame processing took too long").
  UMI's eval schedules actions by timestamp and drops actions already in the past. Here actions are
  executed one per step from the prediction time, starting at the chunk step t+8, the first step
  UMI executes (D22). The start-up line `[UMI] Policy loaded: {...}`
  shows `warmup_ms`, the time of one prediction: below about 40 ms it fits in the 50 ms step (P9).
  Run the first rollouts slowly and with a hand on the stop button.
- **Arm motion:** UMI's controller (Polymetis Cartesian impedance, stiffness 750 N/m and 15 Nm/rad,
  damping 37 and 2, targets interpolated at 1 kHz, speed cap 0.5 m/s and 1.2 rad/s) differs from
  crisp's `default_cartesian_impedance.yaml` (600 N/m and 30 Nm/rad, damping 60 and 10, a new
  target every 50 ms, error clip 0.1 m / 0.5 rad, no speed cap). Since D24 the UMI env uses
  `umi_cartesian_impedance_stiffer.yaml` instead (900 N/m and 60 Nm/rad, damping 60 and 5, clip
  5 cm / 0.25 rad), and since D25 `umi_cartesian_impedance_clipped.yaml` (2500 N/m and
  100 Nm/rad, damping 100 and 10, clip 1 cm / 0.08 rad). Watch for lag or jerks (P10).
  On the first run, both arms barely moved toward targets only a few mm away (F8). With D22
  the arm did not follow small rotations (F9). With D23 the target keeps moving when the arm
  lags, as for teleop policies; the log warns once when it gets more than 5 cm or 15° from the
  arm.
- **Camera stream:** the 224×224 center crop matches FastUMI's only if `/gopro/image_raw` is the
  full 1920×1080 frame in the same GoPro lens mode as the FastUMI recordings
  (`ros2 topic echo --once /gopro/camera_info`).
- `deploy_vla.py` warns about env/policy mismatches at start-up (`[UMI] ...`). The
  `umi_gopro_panda` env produces no warnings.

## 10. Upgrading LeRobot

The UMI path uses these LeRobot names: `lerobot.scripts.lerobot_train.make_train_eval_datasets`
and `main`, `LeRobotDataset.delta_timestamps` / `hf_dataset` / `meta` / `episodes`,
`PreTrainedConfig.from_pretrained`, `get_policy_class`, `make_pre_post_processors`,
`policy.predict_action_chunk`, and the diffusion config fields used in `docker_train_umi_dp.sh`.
After an upgrade run `test_umi_train.py` (hook still there) and `test_umi_train_integration.py`
(full train → deploy path) in `jazzy-policy`, and add the version to
`TESTED_LEROBOT_VERSIONS` in `crisp_gym/umi/train.py`.

## 11. Open proposals

Not implemented; waiting for a decision.

| # | Proposal | Closes the gap in |
|---|---|---|
| P1 | Dropped (user decision): no validation split, as in most robot-learning training. UMI's validation loss only monitored training; it picked checkpoints by train loss | – |
| P2 | Color augmentation: `--dataset.image_transforms.enable=true`. LeRobot's default set applies 3 of brightness, contrast, saturation, hue, sharpness and a small affine per sample, with smaller ranges than UMI's ColorJitter | §3 Color augmentation |
| P3 | UMI's learning rate: `--policy.optimizer_lr=3e-4 --policy.scheduler_warmup_steps=2000` | §3 Optimizer, LR schedule |
| P4 | No padded actions: `--policy.drop_n_last_frames=15` (the last action of an episode repeats the final pose) | §3 Episode end |
| P5 | Dropped: UMI's `height_threshold` (−0.5) is off, so there is nothing to match. A floor (`min_z` in `umi_gopro_panda.yaml`) stays possible as extra safety | – |
| P6 | Dropped: the robot was thought to read 0.0799 m when open, above the adapter's 0.07 m threshold (F6); it reads 0.0653 m, and the threshold is now 0.06 m (F12). Grasp force (50 N vs UMI's 20 N) and minimum width stay as in teleop. The FastUMI width calibration (ArUco, nominal max 0.07 m) is close enough to 0.0652 m (user) | – |
| P7 | UMI `eval_real.py`: divide the gripper observation by `max_gripper_width` (F1) | F1 |
| P8 | Done (D15): masked training data (FastUMI zarr masked before conversion; teleop-umi converter), live mask at deploy with a switch (`GRIPPER_MASK`, default on). The masked teapot zarr was converted and uploaded on 2026-12-14 as `IanHHH698/pick_teapot_v1_combined_mask_umi_to_lerobot` (checked: the mask area is black), the default of `docker_train_umi_dp.sh`. Its upload stopped before LeRobot's `v3.0` tag, which `lerobot-train` requires. Fixed the same day: FastUMI's new `push_lerobot_to_hub.py` (now the upload step of `convert_zarr_to_lerobot.sh`) added the card and the tag and checked every file at the tag; see `ZARR_TO_LEROBOT.md` §9 | F2 |
| P9 | Inference time: if a prediction does not fit in one 50 ms step, the arm pauses every 8 steps and the rollout runs slower than the demonstrations. Options: fewer DDIM steps (`NUM_INFERENCE_STEPS`), skip the actions already in the past as UMI does, or predict in the background. First run: a prediction takes 43.5 ms, and the late-frame warnings are 0–6 ms. The skipping is covered by D22 | §9 Latency |
| P10 | Tune the UMI env's controller gains on the robot. History: not needed after the first run (F8); after F9, D23 was tried first; F10 explains the lag. Now: option A is D24; one run tracked closer (gap 1.2 cm and 3.1° instead of 1.9 cm and 6.4°), and the rest of the gap is mostly a constant load of about 11 N and 3.3 Nm, not delay (F14). Compare each run with the F13 measures (lag, lead, tilt asked → achieved, time to close), same action offset, one gains change at a time. B, crisp's clipped approach, is D25: gap 0.5 cm and 1.8°, lag 0.1 s, the clip never reached, more jitter from the chunk joins (F15). Next: check the end-effector centre of mass on the robot (the mass already looks like it includes the camera); measure small step and ramp targets (1–5°, 2–10 mm). New gain files: copy `umi_cartesian_impedance.yaml` under a new name (D24, F11) | §9 Arm motion, F10, D24 |
| P11 | Done (D21): `deploy_vla.py` `on_end` opens the gripper with a command that stays in force | F7 |
| P12 | Port UMI's `-m`: show the first frame of a training episode over the live image, to set up the scene | §4 `-m` |
| P13 | Choose the action offset online instead of a fixed 7, e.g. from the measured prediction time and the arm's lag (target − measured pose), or so that the first target is a set distance ahead of the arm. Next, after D22 is tested on the robot (user, 2026-12-17). With D23 the offset only selects which part of each chunk runs; 7 and 0 both work (F13) | D22, F8 |
| P14 | Smooth the joins between chunks. Each chunk starts at a slightly different speed than the last ended; with stiff gains (D25) the arm follows that step, most of its remaining jitter (F15). Options: blend the old and the new chunk over the first few steps (e.g. a linear crossfade of the per-step changes); average the overlapping predictions (temporal ensembling, as ACT); or low-pass the target in the controller (`filter.target_pose`, now 0.1 per 1 kHz tick, so about 1 ms; 0.98 would be about 50 ms, which also adds that much lag). That key is not in crisp's default file, so a teleop env would not set it back (F11). UMI's `eval_real.py` does none of these; its controller interpolates the waypoints at 1 kHz. Only if the jitter matters on the robot (noise, wear, grasp precision) | F15, D23, D25 |
