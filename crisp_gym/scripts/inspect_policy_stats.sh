#!/bin/bash
# Show the normalization statistics a policy checkpoint (or a local dataset) was trained with,
# flag zero-range dimensions, and check a home pose against the training range.
# Run from the repository root:
#   pixi run -e jazzy-policy bash crisp_gym/scripts/inspect_policy_stats.sh
# It lists the checkpoints under models/ and outputs/ and asks which one to inspect.

# ============================ EDIT HERE ============================
SEARCH_DIRS=(models outputs)   # where to look for checkpoints
SHOW_ALL=false                 # true = also print sub-features, index, timestamp, image stats
# ===================================================================

# Checkpoints are folders that contain policy_preprocessor.json.
mapfile -t CHECKPOINTS < <(
    for dir in "${SEARCH_DIRS[@]}"; do
        [[ -d "$dir" ]] && find "$dir" -name policy_preprocessor.json -printf '%h\n'
    done | sort
)

echo "Checkpoints found:"
for i in "${!CHECKPOINTS[@]}"; do
    printf "  %2d) %s\n" "$((i + 1))" "${CHECKPOINTS[$i]}"
done
[[ ${#CHECKPOINTS[@]} -eq 0 ]] && echo "  (none under ${SEARCH_DIRS[*]})"

read -r -p "Enter a number, or a path to a checkpoint or dataset folder: " CHOICE
if [[ "$CHOICE" =~ ^[0-9]+$ ]] && (( CHOICE >= 1 && CHOICE <= ${#CHECKPOINTS[@]} )); then
    TARGET="${CHECKPOINTS[$((CHOICE - 1))]}"
else
    TARGET="${CHOICE/#\~/$HOME}"
fi
if [[ -z "$TARGET" ]]; then
    echo "No checkpoint selected." >&2
    exit 1
fi

HOME_CONFIGS=$(python -c "from crisp_gym.config.home import HomeConfig; print(' '.join(m.name for m in HomeConfig))" 2>/dev/null)
echo "Home poses: ${HOME_CONFIGS:-unavailable}"
read -r -p "Home pose to check (press Enter to skip): " HOME_CONFIG

ARGS=("$TARGET")
[[ -n "$HOME_CONFIG" ]] && ARGS+=(--home-config "$HOME_CONFIG")
[[ "$SHOW_ALL" == true ]] && ARGS+=(--all)

echo "Running: python crisp_gym/scripts/inspect_policy_stats.py ${ARGS[*]}"
python crisp_gym/scripts/inspect_policy_stats.py "${ARGS[@]}"
