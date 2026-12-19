#!/bin/bash
# Deploy a UMI relative-pose policy (trained with docker/docker_train_umi_dp.sh) and record
# episodes. Same deploy_vla.py as for VLAs; the UMI parts are the policy config
# (crisp_gym/config/policy/umi/umi_config.yaml) and the env config (umi_gopro_panda).
# Edit the values below, then run:  bash crisp_gym/scripts/deploy_umi.sh
# Leave a value empty ("") to use the default from deploy_vla.py. See docs/umi-lerobot.md.

# ============================ EDIT HERE ============================
REPO_ID="IanHHH698/eval_dp_umilerobot_action_offset_0_stiff2500_round2"   # evaluation result repo
TASK="close_drawer"                     # recorded with the episodes (the policy ignores it)
NUM_EPISODES=1                                # number of episodes to record
FPS=20                                        # must match the training data (FastUMI: 20 Hz);
                                              # also sets the env's control_frequency

POLICY_SOURCE=""                      # "hf" or "local" (empty = prompt)
POLICY_PATH=""                        # model path / HF repo (empty = prompt)
POLICY_CONFIG="umi/umi_config"        # gripper logic, steps per inference, TCP offset
ENV_CONFIG="umi_gopro_panda"          # 224x224 "front" camera, per-step relative actions
                                      # like crisp teleop (D23; use_relative_actions in the YAML)
ENV_NAMESPACE=""                      # follower robot ROS namespace (optional)
ROBOT_TYPE="panda"
RECORDING_MANAGER="keyboard"          # "keyboard" or "ros"
HOME_NOISE=0.0                        # noise on home configuration
HOME_CONFIG="UMI_EVAL_20261216"       # HomeConfig name = eval_real.sh --home_joints of 2026-12-16;
                                      # UMI_EVAL = the November evals (crisp_gym/config/home.py)
LOG_LEVEL="INFO"                      # DEBUG | INFO | WARNING | ERROR | CRITICAL
NUM_INFERENCE_STEPS=""                # DDIM steps (empty = the checkpoint's, 16 for umi_dp)
ACTION_OFFSET_STEPS=0                 # predicted steps skipped per chunk: 7 executes t+8 .. t+15
                                      # like UMI eval_real.py (D22); 0 = t+1 .. t+8, as teleop
                                      # policies; with relative actions try both (D23)

# Flags: true / false
GRIPPER_MASK=true                     # mask the gripper in live images (UMI eval without -ngm);
                                      # false only for policies trained on unmasked data
PUSH_TO_HUB=true
RESUME=false
EVALUATE=false
# ===================================================================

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
[[ -n "$NUM_INFERENCE_STEPS" ]] && ARGS+=("--policy.num_inference_steps=$NUM_INFERENCE_STEPS")
ARGS+=("--policy.gripper_mask=$GRIPPER_MASK")
ARGS+=("--policy.action_offset_steps=$ACTION_OFFSET_STEPS")

[[ "$PUSH_TO_HUB" == true ]] && ARGS+=(--push-to-hub) || ARGS+=(--no-push-to-hub)
[[ "$RESUME"      == true ]] && ARGS+=(--resume)
[[ "$EVALUATE"    == true ]] && ARGS+=(--evaluate)

echo "Running: python crisp_gym/scripts/deploy_vla.py ${ARGS[*]}"
python crisp_gym/scripts/deploy_vla.py "${ARGS[@]}"
