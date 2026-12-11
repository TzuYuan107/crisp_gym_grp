#!/bin/bash
# Diffusion Policy training (trained from scratch, no pretrained base model).
# replace with your dataset repo e.g. cbrian/dp_test_dataset
DATASET_REPO=IanHHH698/ian_telop_helloworld_v2

# replace with your policy repo e.g. cbrian/dp_test_trained_policy
POLICY_REPO=IanHHH698/dp_train_in_gb200
set -eu

# Some cluster runners drop the image's ENV PATH; make sure the venv tools (hf, lerobot-train) resolve.
if [ -d /lerobot/.venv/bin ]; then
    export PATH="/lerobot/.venv/bin:$PATH"
fi
: "${DATASET_REPO:?Set DATASET_REPO to the training dataset Hub ID}"
: "${POLICY_REPO:?Set POLICY_REPO to the destination policy Hub ID}"
OUTPUT_DIR=${OUTPUT_DIR:-/data/workspace/dp_close_drawer_gb200}
JOB_NAME=${JOB_NAME:-dp_close_drawer_gb200}

# Diffusion policy is trained from scratch, so it needs far more steps than fine-tuning pi05/groot.
STEPS=100000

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

exec lerobot-train \
    --dataset.repo_id="$DATASET_REPO" \
    --policy.type=diffusion \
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
