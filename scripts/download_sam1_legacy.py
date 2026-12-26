#!/usr/bin/env python3
"""Download and verify the original Meta SAM ViT-B checkpoint (standard library only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
EXPECTED_BYTES = 375_042_383
# SHA-256 recorded from the complete checkpoint obtained from Meta's official HTTPS URL.
EXPECTED_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path) -> None:
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        raise RuntimeError(f"Checkpoint size mismatch: {size} != {EXPECTED_BYTES}: {path}")
    actual = sha256(path)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {actual} != {EXPECTED_SHA256}: {path}")


def download_once(partial: Path, timeout: float) -> None:
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == EXPECTED_BYTES:
        return
    if offset > EXPECTED_BYTES:
        raise RuntimeError(f"Partial checkpoint exceeds expected size; remove {partial} and retry")
    headers = {"User-Agent": "panda-pick-place/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(URL, headers=headers), timeout=timeout) as response:
        mode = "ab" if offset and response.status == 206 else "wb"
        if mode == "ab":
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise RuntimeError(f"Unexpected server range response: {content_range}")
        else:
            offset = 0
        next_report = offset + 16 * 1024 * 1024
        with partial.open(mode) as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                offset += len(chunk)
                if offset >= next_report:
                    print(f"SAM checkpoint: {offset / EXPECTED_BYTES:.0%} ({offset / 1024**2:.1f} MiB)", flush=True)
                    next_report = offset + 16 * 1024 * 1024


def write_receipt(path: Path) -> None:
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{EXPECTED_SHA256}  {path.name}\n", encoding="utf-8"
    )
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(
            {
                "model": "SAM ViT-B",
                "source_url": URL,
                "size_bytes": EXPECTED_BYTES,
                "sha256": EXPECTED_SHA256,
                "license": "Apache-2.0",
                "source_repository": "https://github.com/facebookresearch/segment-anything",
                "source_commit": "dca509fe793f601edb92606367a655c15ac00fdf",
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing checkpoint without network access")
    parser.add_argument("--timeout", type=float, default=60.0, help="Timeout for individual socket operations (seconds)")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if output.exists() or args.verify_only:
        verify(output)
        if not args.verify_only:
            write_receipt(output)
        print(f"Verified SAM checkpoint: {output}\nSHA-256: {EXPECTED_SHA256}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    for attempt in range(1, 5):
        try:
            download_once(partial, args.timeout)
            verify(partial)
            os.replace(partial, output)
            write_receipt(output)
            print(f"Downloaded and verified: {output}\nSHA-256: {EXPECTED_SHA256}")
            return
        except (OSError, URLError) as exc:
            if attempt == 4:
                raise
            print(f"Download interrupted ({exc}); retry {attempt}/3; keeping {partial}", file=sys.stderr)
            time.sleep(attempt)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, URLError) as exc:
        raise SystemExit(str(exc)) from exc
