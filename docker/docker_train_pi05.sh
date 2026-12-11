#!/bin/bash
set -eu

DATASET_REPO=your_hf_name/dataset_repo
POLICY_REPO=your_hf_name/policy_repo

OUTPUT_DIR=${OUTPUT_DIR:-/path/to/local_model}
JOB_NAME=${JOB_NAME:-job_name}

: "${DATASET_REPO:?Set DATASET_REPO to the training dataset Hub ID}"
: "${POLICY_REPO:?Set POLICY_REPO to the destination policy Hub ID}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the local model path}"


STEPS=20000

# Some cluster runners drop the image's ENV PATH; make sure the venv tools (hf, lerobot-train) resolve.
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

exec lerobot-train \
    --dataset.repo_id="$DATASET_REPO" \
    --policy.type=pi05 \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --policy.repo_id="$POLICY_REPO" \
    --policy.pretrained_path=lerobot/pi05_libero \
    --policy.compile_model=false \
    --policy.gradient_checkpointing=true \
    --trackio.enable=true \
    --trackio.disable_artifact=false \
    --policy.dtype=bfloat16 \
    --policy.freeze_vision_encoder=false \
    --policy.train_expert_only=true \
    --steps=$STEPS \
    --policy.device=cuda:0 \
    --batch_size=32 \
    --save_checkpoint true \
    --save_freq 5000 "$@"