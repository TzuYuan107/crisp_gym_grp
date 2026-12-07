#!/bin/bash

# Get the script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_PATH="$(cd "$SCRIPT_DIR/.." && pwd)"

# Build the image for the invoking host user, so files the container writes to the
# workspace are owned by them. Under sudo, use the real user rather than root.
HOST_UID="${SUDO_UID:-$(id -u)}"
HOST_GID="${SUDO_GID:-$(id -g)}"
HOST_USER="${SUDO_USER:-$(id -un)}"
if [ "$HOST_UID" -eq 0 ]; then
    echo "Run this script as your normal user, not root."
    exit 1
fi

# Available Dockerfiles
declare -a DOCKERFILES=()
for f in "$SCRIPT_DIR"/Dockerfile.*; do
    [ -e "$f" ] && DOCKERFILES+=("$(basename "$f")")
done
[ ${#DOCKERFILES[@]} -gt 0 ] || { echo "No Dockerfile.* found in $SCRIPT_DIR"; exit 1; }

echo "======================================"
echo "  Docker Build and Run Script"
echo "======================================"
echo ""

# Menu to select Dockerfile
echo "Available Docker configurations:"
for i in "${!DOCKERFILES[@]}"; do
    echo "$((i+1)). ${DOCKERFILES[$i]}"
done
echo ""

read -p "Select Dockerfile (1-${#DOCKERFILES[@]}): " dockerfile_choice

# Validate choice
if ! [[ "$dockerfile_choice" =~ ^[0-9]+$ ]] || [ "$dockerfile_choice" -lt 1 ] || [ "$dockerfile_choice" -gt ${#DOCKERFILES[@]} ]; then
    echo "Invalid choice. Exiting."
    exit 1
fi

DOCKERFILE="${DOCKERFILES[$((dockerfile_choice-1))]}"
echo "Selected: $DOCKERFILE"
echo ""

# Images and containers are shared by everyone on this Docker daemon, and the image
# is built for one uid, so default to per-user names.
DEFAULT_IMAGE_NAME="crisp-policy-${HOST_USER}"
DEFAULT_CONTAINER_NAME="crisp-policy-container-${HOST_USER}"

# Get image name
read -p "Enter Docker image name (default: $DEFAULT_IMAGE_NAME): " IMAGE_NAME
IMAGE_NAME="${IMAGE_NAME:-$DEFAULT_IMAGE_NAME}"

# Get container name
read -p "Enter Docker container name (default: $DEFAULT_CONTAINER_NAME): " CONTAINER_NAME
CONTAINER_NAME="${CONTAINER_NAME:-$DEFAULT_CONTAINER_NAME}"

echo ""
echo "Configuration Summary:"
echo "  Dockerfile: $DOCKERFILE"
echo "  Image Name: $IMAGE_NAME:latest"
echo "  Container Name: $CONTAINER_NAME"
echo "  Workspace: $WORKSPACE_PATH"
echo "  Container user: uid=$HOST_UID gid=$HOST_GID ($HOST_USER)"
echo ""

read -p "Proceed with build and run? (y/n): " confirm
if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
    echo "Cancelled."
    exit 0
fi

echo ""
echo "Building Docker image: $IMAGE_NAME"
docker build -f "$SCRIPT_DIR/$DOCKERFILE" -t "$IMAGE_NAME:latest" \
    --build-arg USER_UID="$HOST_UID" \
    --build-arg USER_GID="$HOST_GID" \
    "$SCRIPT_DIR/.."

if [ $? -eq 0 ]; then
    echo ""
    echo "Docker image built successfully."

    # No chmod needed: the container user has the same uid/gid as the host user.
    echo "Running Docker container: $CONTAINER_NAME"
    docker run -it \
        --ipc=host \
        --gpus all \
        --name "$CONTAINER_NAME" \
        -v "$WORKSPACE_PATH:/workspace" \
        -w /workspace \
        "$IMAGE_NAME:latest"
        
else
    echo "Docker build failed. Exiting."
    exit 1
fi
