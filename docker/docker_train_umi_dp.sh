#!/bin/bash
# Train a diffusion policy on UMI's relative-pose representation (FastUMI handheld data, or
# teleop-umi data converted with crisp_gym/scripts/convert_teleop_umi.sh).
# Same as docker_train_dp.sh, but runs `python -m crisp_gym.umi.train`, which wraps the dataset
# of lerobot-train in crisp_gym.umi.dataset.UmiRelativeDataset (docs/umi-lerobot.md, D1).
#
#   POLICY=umi_dp sbatch sbatch_policy.sh      # cluster (uses docker/policy.sif)
#   ./docker/docker_train_umi_dp.sh            # inside the policy image, from the repo root
#
# The repo must be the working directory (sbatch_policy.sh binds it to /workspace): crisp_gym.umi
# is imported from the source tree and needs only numpy, torch and LeRobot (no ROS).
set -eu

# The deploy masks the gripper in live images by default (deploy_umi.sh GRIPPER_MASK=true), so
# train on a masked dataset: FastUMI zarr masked with UMI's mask_and_reencode_fastumi_zarr.py,
# then converted; teleop-umi data is masked by its converter. See docs/umi-lerobot.md (D15).
DATASET_REPO=${DATASET_REPO:-IanHHH698/pick_teapot_v1_combined_mask_umi_to_lerobot}
POLICY_REPO=${POLICY_REPO:-IanHHH698/dp_train_umi_data_docker}

OUTPUT_DIR=${OUTPUT_DIR:-/workspace/outputs/logs/dp_umi}
JOB_NAME=${JOB_NAME:-umi_dp}

: "${DATASET_REPO:?Set DATASET_REPO to the training dataset Hub ID}"
: "${POLICY_REPO:?Set POLICY_REPO to the destination policy Hub ID}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the local model path}"

# Trained from scratch (except the ImageNet ResNet18): ~120 UMI epochs of the teapot dataset.
STEPS=${STEPS:-100000}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Some cluster runners drop the image's ENV PATH; make sure the venv tools (hf, python) resolve.
if [ -d /lerobot/.venv/bin ]; then
    export PATH="/lerobot/.venv/bin:$PATH"
fi

# Training needs Hugging Face access; log in interactively unless HF_TOKEN or a saved login exists.
if ! hf auth whoami >/dev/null 2>&1; then
    if [ -t 0 ]; then
        hf auth login
    else
        echo "Not logged in to Hugging Face. Set HF_TOKEN or run 'hf auth login' first." >&2
        exit 1
    fi
fi

echo "DATASET_REPO=$DATASET_REPO"
echo "POLICY_REPO=$POLICY_REPO"

# UMI settings (umi.yaml / train_diffusion_unet_timm_umi_workspace.yaml) mapped to LeRobot:
#   2 obs frames, 16-step horizon, 8 executed (eval -si 8), 20 Hz without down-sampling (the
#   FastUMI zarr is already 20 Hz), DDIM with 50 train / 16 inference steps, UNet 256-512-1024,
#   random crop 0.95, warmup EMA (power 0.75). Vision: LeRobot's ResNet18 (UMI uses CLIP ViT-B/16).
#   drop_n_last_frames = horizon - n_action_steps - n_obs_steps + 1 = 7.
#   --umi.start_pose_noise: noise on the episode start pose (UMI: 0.05).
cd "$REPO_ROOT"
exec python -m crisp_gym.umi.train \
    --dataset.repo_id="$DATASET_REPO" \
    --policy.type=diffusion \
    --policy.n_obs_steps=2 \
    --policy.horizon=16 \
    --policy.n_action_steps=8 \
    --policy.drop_n_last_frames=7 \
    --policy.resize_shape="[224,224]" \
    --policy.crop_ratio=0.95 \
    --policy.down_dims="[256,512,1024]" \
    --policy.noise_scheduler_type=DDIM \
    --policy.num_train_timesteps=50 \
    --policy.num_inference_steps=16 \
    --umi.start_pose_noise=0.05 \
    --ema.type=warmup \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --policy.repo_id="$POLICY_REPO" \
    --trackio.enable=true \
    --trackio.disable_artifact=false \
    --steps=$STEPS \
    --policy.device=cuda:0 \
    --batch_size=64 \
    --save_checkpoint true \
    --save_freq 10000 \
    --log_freq=100 "$@"
