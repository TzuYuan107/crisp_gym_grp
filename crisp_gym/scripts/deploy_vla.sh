#!/bin/bash
# Deploy a VLA policy and record episodes.
# Edit the values below, then run:  bash crisp_gym/scripts/deploy_vla.sh
# Leave a value empty ("") to use the default from deploy_vla.py.

# ============================ EDIT HERE ============================
REPO_ID="IanHHH698/eval_groot_vlsa_v1_0.7.0"      # evaluation result repo
TASK="close_drawer"        # language instruction
NUM_EPISODES=1                       # number of episodes to record
FPS=15                                # loop rate, must match the training data;
                                      # also sets the env's control_frequency

POLICY_SOURCE=""                      # "hf" or "local" (empty = prompt)
POLICY_PATH=""                        # model path / HF repo (empty = prompt)
POLICY_CONFIG=""                      # custom policy YAML (optional)
ENV_CONFIG=""                         # follower robot config name (optional)
ENV_NAMESPACE=""                      # follower robot ROS namespace (optional)
ROBOT_TYPE="panda"
RECORDING_MANAGER="keyboard"          # "keyboard" or "ros"
HOME_NOISE=0.0                        # noise on home configuration
HOME_CONFIG="TOUCH_TABLE_V1"          # HomeConfig name: TOUCH_TABLE, TOUCH_TABLE_V1, PANDA, ...
DEBUG_NORM=false                      # true = log raw vs. normalized policy inputs
LOG_LEVEL="INFO"                      # DEBUG | INFO | WARNING | ERROR | CRITICAL
POLICY_DTYPE="bfloat16"                       # "bfloat16" or "float32" (empty = checkpoint default)

# Flags: true / false
PUSH_TO_HUB=true
RESUME=false
JOINT_CONTROL=false
EVALUATE=false
# ===================================================================

# Previous tasks (copy into TASK above):
#   "put the sponge into the basket"
#   deploy_task2_ID_PND1_epi_20

ARGS=(
    --repo-id "$REPO_ID"
    --tasks "$TASK"
    --num-episodes "$NUM_EPISODES"
    --fps "$FPS"
    --robot-type "$ROBOT_TYPE"
    --recording-manager-type "$RECORDING_MANAGER"
    --home-config-noise "$HOME_NOISE"
    --home-config "$HOME_CONFIG"
    --log-level "$LOG_LEVEL"
)

[[ -n "$POLICY_SOURCE" ]] && ARGS+=(--policy-source "$POLICY_SOURCE")
[[ -n "$POLICY_PATH"   ]] && ARGS+=(--path "$POLICY_PATH")
[[ -n "$POLICY_CONFIG" ]] && ARGS+=(--policy-config "$POLICY_CONFIG")
[[ -n "$ENV_CONFIG"    ]] && ARGS+=(--env-config "$ENV_CONFIG")
[[ -n "$ENV_NAMESPACE" ]] && ARGS+=(--env-namespace "$ENV_NAMESPACE")
[[ -n "$POLICY_DTYPE"  ]] && ARGS+=("--policy.dtype=$POLICY_DTYPE")

[[ "$PUSH_TO_HUB"   == true ]] && ARGS+=(--push-to-hub) || ARGS+=(--no-push-to-hub)
[[ "$RESUME"        == true ]] && ARGS+=(--resume)
[[ "$JOINT_CONTROL" == true ]] && ARGS+=(--joint-control)
[[ "$EVALUATE"      == true ]] && ARGS+=(--evaluate)

[[ "$DEBUG_NORM" == true ]] && export CRISP_DEBUG_NORMALIZATION=1

echo "Running: python crisp_gym/scripts/deploy_vla.py ${ARGS[*]}"
python crisp_gym/scripts/deploy_vla.py "${ARGS[@]}"
