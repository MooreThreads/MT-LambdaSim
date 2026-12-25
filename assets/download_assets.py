#!/usr/bin/env python3
# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Usage: python assets/download_assets.py
"""Download the LambdaAssetDock asset tree into assets."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/MooreThreads/MT-LambdaAssetDock.git"
BRANCH = "master"
ASSET_PATH = "asset"
DEFAULT_DEST = Path(__file__).resolve().parent / "lambda-assetdock"


def _run_git(args: list[str], *, cwd: Path | None = None) -> None:
    command = ["git", *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _require_tools() -> None:
    if shutil.which("git") is None:
        raise SystemExit("git is required but was not found on PATH")
    if subprocess.run(["git", "lfs", "version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        raise SystemExit("git-lfs is required but is not available via 'git lfs'")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination directory (default: assets/lambda-assetdock)")
    args = parser.parse_args()
    dest = args.dest.expanduser().resolve()
    if dest.exists():
        raise SystemExit(f"destination already exists: {dest}")
    if ASSET_PATH != "asset" and not ASSET_PATH.startswith("asset/"):
        raise SystemExit(f"ASSET_PATH must be 'asset' or under asset/: {ASSET_PATH}")
    _require_tools()
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run_git([
            "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
            "--branch", BRANCH, "--single-branch", REPO_URL, str(dest),
        ])
        _run_git(["sparse-checkout", "init", "--cone"], cwd=dest)
        _run_git(["sparse-checkout", "set", "--cone", ASSET_PATH], cwd=dest)
        _run_git(["lfs", "install", "--local"], cwd=dest)
        _run_git(["checkout", "-q", BRANCH], cwd=dest)
        _run_git(["lfs", "pull", "--include", f"{ASSET_PATH}/**"], cwd=dest)
    except subprocess.CalledProcessError as exc:
        print(f"download failed (exit code {exc.returncode}); partial checkout left at {dest}", flush=True)
        raise SystemExit(1) from exc
    asset_root = dest / ASSET_PATH
    if not asset_root.is_dir():
        raise SystemExit(f"asset directory missing after checkout: {asset_root}")
    files = [path for path in asset_root.rglob("*") if path.is_file()]
    if not files:
        raise SystemExit(f"no asset files found under {asset_root}")
    pointers = [
        path for path in files
        if path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1")
    ]
    if pointers:
        raise SystemExit(f"Git LFS content not downloaded: {pointers[0]} (and {len(pointers) - 1} more)")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    print(f"repo: {REPO_URL}")
    print(f"branch: {BRANCH}")
    print(f"commit: {commit}")
    print(f"assets: {asset_root}")
    print(f"files: {len(files)}")


if __name__ == "__main__":
    main()