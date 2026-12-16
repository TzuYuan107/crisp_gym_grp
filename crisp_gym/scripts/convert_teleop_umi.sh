#!/bin/bash
# Convert a teleop-umi recording (record_gopro.sh, gopro_panda_follower.yaml) into the absolute
# UMI schema of FastUMI's convert_zarr_to_lerobot.sh, so it can be trained with
# docker/docker_train_umi_dp.sh (alone, or merged with FastUMI data). See docs/umi-lerobot.md.
# Edit the values below, then run:  pixi run -e jazzy-lerobot bash crisp_gym/scripts/convert_teleop_umi.sh

# ============================ EDIT HERE ============================
SRC_REPO_ID="IanHHH698/teleop_umi_pick_teapot"     # crisp recording (Hub id or local name)
SRC_ROOT=""                                         # local copy of it (empty = Hub / cache)
DST_REPO_ID="IanHHH698/teleop_umi_pick_teapot_umi_schema"
DST_ROOT=""                                         # output directory (empty = LeRobot cache)
CAMERA="gopro"                                      # source camera name
IMAGE_SIZE=224
EE_TO_TCP_XYZ="0 0 0.09"                            # panda_hand_tcp -> UMI TCP [m]
GRIPPER_MASK=true                                   # black out the gripper like UMI's training data
PUSH_TO_HUB=false
# ===================================================================

ARGS=(
    --src-repo-id "$SRC_REPO_ID"
    --dst-repo-id "$DST_REPO_ID"
    --camera "$CAMERA"
    --image-size "$IMAGE_SIZE"
    --ee-to-tcp-xyz $EE_TO_TCP_XYZ
)
[[ -n "$SRC_ROOT" ]] && ARGS+=(--src-root "$SRC_ROOT")
[[ -n "$DST_ROOT" ]] && ARGS+=(--dst-root "$DST_ROOT")
[[ "$GRIPPER_MASK" == true ]] || ARGS+=(--no-gripper-mask)
[[ "$PUSH_TO_HUB" == true ]] && ARGS+=(--push-to-hub)

echo "Running: python -m crisp_gym.umi.convert_crisp_dataset ${ARGS[*]}"
python -m crisp_gym.umi.convert_crisp_dataset "${ARGS[@]}"
