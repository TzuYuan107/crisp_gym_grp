#!/bin/bash
# Record leader-follower episodes with GoPro in LeRobot format.
# Edit the values below, then run:  bash crisp_gym/scripts/record_gopro.sh
# Leave a value empty ("") to use the default from record_gopro.py.

# ============================ EDIT HERE ============================
REPO_ID="IanHHH698/data_umi_teleop_lerobot_pick_cup"   # dataset repo id
TASK="pick tea cup to the plate"              # language instruction
NUM_EPISODES=2                                    # number of episodes to record
FPS=20                                             # loop and recording rate (FastUMI: 20 Hz);
                                                   # also sets the env's control_frequency

LEADER_CONFIG="general_panda_leader"                      # leader robot config name (empty = prompt)
FOLLOWER_CONFIG="gopro_panda_follower"                    # follower robot config name (empty = prompt)
LEADER_NAMESPACE=""                   # leader robot ROS namespace (empty = prompt)
FOLLOWER_NAMESPACE=""                 # follower robot ROS namespace (empty = prompt)
ROBOT_TYPE="panda"
RECORDING_MANAGER="ros"               # "keyboard" or "ros"
HOME_NOISE=0.0                        # noise on home configuration
HOME_CONFIG="UMI_EVAL_20261216"       # HomeConfig name for leader and follower (crisp_gym/config/home.py);
                                      # same as HOME_CONFIG in deploy_umi.sh (GOPRO = the old pose)
LOG_LEVEL="INFO"                      # DEBUG | INFO | WARNING | ERROR | CRITICAL

# Flags: true / false
PUSH_TO_HUB=true
RESUME=false
JOINT_CONTROL=false
USE_STREAMED_TELEOP=false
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

[[ -n "$LEADER_CONFIG"      ]] && ARGS+=(--leader-config "$LEADER_CONFIG")
[[ -n "$FOLLOWER_CONFIG"    ]] && ARGS+=(--follower-config "$FOLLOWER_CONFIG")
[[ -n "$LEADER_NAMESPACE"   ]] && ARGS+=(--leader-namespace "$LEADER_NAMESPACE")
[[ -n "$FOLLOWER_NAMESPACE" ]] && ARGS+=(--follower-namespace "$FOLLOWER_NAMESPACE")

[[ "$PUSH_TO_HUB"         == true ]] && ARGS+=(--push-to-hub) || ARGS+=(--no-push-to-hub)
[[ "$RESUME"              == true ]] && ARGS+=(--resume)
[[ "$JOINT_CONTROL"       == true ]] && ARGS+=(--joint-control)
[[ "$USE_STREAMED_TELEOP" == true ]] && ARGS+=(--use-streamed-teleop)

echo "Running: python crisp_gym/scripts/record_gopro.py ${ARGS[*]}"
python crisp_gym/scripts/record_gopro.py "${ARGS[@]}"
