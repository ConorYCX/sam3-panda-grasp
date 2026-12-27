#!/usr/bin/env python3
"""Fetch the GraspGenX checkpoints and the Panda gripper description.

GraspGenX normally clones these with ``git clone`` on first import, which needs
``git-lfs``. When ``git-lfs`` is unavailable the LFS payloads silently arrive as
pointer files, so this script downloads the same content through
``huggingface_hub.snapshot_download`` (resumable, verified) instead.

Layout produced (matching ``graspgenx/_setup_dependencies.py``):

    <GraspGenX>/ext/graspgenx_checkpoints/release/{gen,dis}/
    <GraspGenX>/ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/franka_panda/

Usage:
    python scripts/download_graspgenx_assets.py [--repo PATH] [--checkpoints-only]
                                               [--grippers-only] [--verify-only]
    Default --repo is the project-local GraspGenX/ (override with --repo or
    the GRASPGENX_REPO environment variable).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parents[1] / "GraspGenX"
CHECKPOINT_REPO = "adithyamurali/GraspGenXModel"
GRIPPER_REPO = "adithyamurali/gripper_descriptions"
GRIPPER_NAME = "franka_panda"
# Only the Panda asset is needed for this project; the full dataset is ~750 files.
GRIPPER_PATTERNS = [
    "gripper_descriptions/*.py",
    f"gripper_descriptions/assets/x_grippers/{GRIPPER_NAME}/**",
]


def _download(repo_id: str, local_dir: Path, patterns: list[str] | None,
              repo_type: str = "model") -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=patterns,
        max_workers=4,
    )


def _check(checkpoints_dir: Path, gripper_dir: Path, gripper: str) -> bool:
    expected = [
        checkpoints_dir / "release/gen/config.yaml",
        checkpoints_dir / "release/dis/config.yaml",
        checkpoints_dir / "release/gen/epoch_736.pth",
        checkpoints_dir / "release/dis/epoch_1056.pth",
        gripper_dir / "gripper_descriptions/assets/x_grippers" / gripper / "config.json",
        gripper_dir / "gripper_descriptions/assets/x_grippers" / gripper / "gripper.urdf",
    ]
    ok = True
    for path in expected:
        exists = path.is_file()
        # LFS pointer files are ~130 bytes; real weights are hundreds of MB.
        size = path.stat().st_size if exists else 0
        good = exists and (path.suffix != ".pth" or size > 10_000_000)
        print(f"{'OK ' if good else 'BAD'} {size:>12,} B  {path}", flush=True)
        ok &= good
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(
        os.environ.get("GRASPGENX_REPO", DEFAULT_REPO)),
        help="GraspGenX checkout that owns ext/ (default: %(default)s)")
    parser.add_argument("--gripper", default=GRIPPER_NAME)
    parser.add_argument("--checkpoints-only", action="store_true")
    parser.add_argument("--grippers-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    ext = args.repo.expanduser().resolve() / "ext"
    checkpoints_dir = Path(os.environ.get("GRASPGENX_CHECKPOINT_DIR", ext / "graspgenx_checkpoints"))
    gripper_dir = Path(os.environ.get("GRASPGENX_GRIPPER_CFG_DIR", ext / "gripper_descriptions"))

    if not args.verify_only:
        if not args.grippers_only:
            print(f"Downloading {CHECKPOINT_REPO} -> {checkpoints_dir}", flush=True)
            _download(CHECKPOINT_REPO, checkpoints_dir, patterns=None)
        if not args.checkpoints_only:
            print(f"Downloading {GRIPPER_REPO} -> {gripper_dir}", flush=True)
            _download(GRIPPER_REPO, gripper_dir, GRIPPER_PATTERNS, repo_type="dataset")

    print("\nVerifying:", flush=True)
    return 0 if _check(checkpoints_dir, gripper_dir, args.gripper) else 1


if __name__ == "__main__":
    sys.exit(main())