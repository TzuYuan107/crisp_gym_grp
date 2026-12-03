#!/bin/bash
# Wrapper for scripts/lerobot_policy_upload.py -- uploads a locally trained policy
# checkpoint folder to the Hugging Face Hub (creates the model repo if needed).
# Edit the variables below, then run from the repo root:
#   bash scripts/lerobot_policy_upload.sh

# Hub model repo id (hf_username/model_repo_name)
REPO_ID="IanHHH698/dp_ema_train_local_v0.7.0"
# Path to the trained policy folder
LOCAL_FOLDER="/home/ianhuang/Desktop/code/teleop_setup/crisp_gym_grp/outputs/dp/checkpoints/last/pretrained_model_ema"

# Pixi environment to use
PIXI_ENV="jazzy-lerobot"

pixi run -e "$PIXI_ENV" python scripts/lerobot_policy_upload.py \
    --repo-id "$REPO_ID" \
    --local-folder "$LOCAL_FOLDER"
