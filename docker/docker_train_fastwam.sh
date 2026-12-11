#!/bin/bash
set -eu

DATASET_REPO=your_hf_name/dataset_repo
POLICY_REPO=your_hf_name/policy_repo

OUTPUT_DIR=${OUTPUT_DIR:-/path/to/local_model}
JOB_NAME=${JOB_NAME:-job_name}

: "${DATASET_REPO:?Set DATASET_REPO to the training dataset Hub ID}"
: "${POLICY_REPO:?Set POLICY_REPO to the destination policy Hub ID}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the local model path}"

# FastWAM fine-tunes from lerobot/fastwam_base, which it selects by itself when no
# --policy.pretrained_path is given. It also downloads the frozen Wan2.2 VAE and UMT5-XXL text
# encoder (Wan-AI/Wan2.2-TI2V-5B-Diffusers) and the google/umt5-xxl tokenizer: about 26 GB in
# the Hugging Face cache. Each checkpoint holds a ~12 GB model plus the optimizer state.
STEPS=20000

# Must match the dataset (meta/info.json): ACTION_DIM = length of `action`,
# PROPRIO_DIM = length of `observation.state`. fastwam_base: 7 / 8; ian_telop_helloworld_v2: 7 / 20.
# A dimension that differs from fastwam_base starts from random weights in its encoder/head.
ACTION_DIM=7
PROPRIO_DIM=20
# Height and total width of all cameras placed side by side. Every camera is resized to
# HEIGHT x (WIDTH / number of cameras); 2 cameras -> 224x224 each, as in fastwam_base.
# WIDTH must be divisible by the number of cameras (e.g. use [224,672] for 3 cameras).
IMAGE_SIZE='[224,448]'

# Full fine-tuning (false) also trains the ~5B Wan video expert with the video loss, and needs a
# large GPU (estimated 80 GB class, not measured). LOW_VRAM=true freezes the video expert, drops
# the video loss and runs the text encoder on the CPU (slower steps), so that only the action
# expert and the proprio encoder train. Use it for smaller GPUs.
LOW_VRAM=false

LOW_VRAM_ARGS=()
if [ "$LOW_VRAM" = true ]; then
    LOW_VRAM_ARGS=(
        --policy.freeze_video_expert=true
        --policy.loss='{"lambda_video": 0.0, "lambda_action": 1.0}'
        --policy.text_encoder_device=cpu
    )
fi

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
echo "LOW_VRAM=$LOW_VRAM"

exec lerobot-train \
    --dataset.repo_id="$DATASET_REPO" \
    --policy.type=fastwam \
    --policy.action_dim=$ACTION_DIM \
    --policy.proprio_dim=$PROPRIO_DIM \
    --policy.image_size="$IMAGE_SIZE" \
    --policy.action_horizon=32 \
    --policy.n_action_steps=10 \
    --policy.use_gradient_checkpointing=true \
    "${LOW_VRAM_ARGS[@]}" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --policy.repo_id="$POLICY_REPO" \
    --trackio.enable=true \
    --trackio.disable_artifact=false \
    --steps=$STEPS \
    --policy.device=cuda:0 \
    --batch_size=8 \
    --save_checkpoint true \
    --save_freq 5000 \
    --log_freq=100 "$@"
