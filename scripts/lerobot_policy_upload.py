"""Upload a locally trained policy checkpoint to the Hugging Face Hub."""

import argparse
import os

from huggingface_hub import HfApi

REPO_ID = "hf_username/model_repo_name"
LOCAL_FOLDER_PATH = "/path/to/model-folder/checkpoints/last/pretrained_model"


def upload_policy(repo_id: str, local_folder_path: str) -> None:
    """Create the model repository if needed, then upload the checkpoint folder."""
    api = HfApi()

    # 1. Ensure the repo exists (uses cached token automatically)
    print(f"Verifying repository: {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    # 2. Upload the entire folder
    print(f"Uploading files from {local_folder_path}...")
    api.upload_folder(
        folder_path=local_folder_path,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update trained policy from ROS 2 node",
    )

    print(f"Done! Check it out at: https://huggingface.co/{repo_id}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", default=REPO_ID, help="Hub repo id, e.g. hf_username/model_repo_name"
    )
    parser.add_argument(
        "--local-folder",
        default=LOCAL_FOLDER_PATH,
        help="Path to the trained policy folder (checkpoints/last/pretrained_model)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if os.path.exists(args.local_folder):
        upload_policy(args.repo_id, args.local_folder)
    else:
        print(f"Error: Local folder not found: {args.local_folder}. Check your path!")
