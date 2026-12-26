#!/usr/bin/env python3
"""Download authorized SAM 3 weights; never substitute SAM 1 weights."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'checkpoints/sam3.pt')
    parser.add_argument('--verify-only', action='store_true', help='Compare an existing file against its saved download receipt')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    receipt = output.with_suffix(output.suffix + '.json')
    if args.verify_only:
        if not output.is_file() or not receipt.is_file():
            parser.error(f'Checkpoint and receipt are required: {output}, {receipt}')
        expected = json.loads(receipt.read_text())['sha256']
        if sha256(output) != expected:
            raise RuntimeError(f'SAM 3 checkpoint checksum mismatch: {output}')
        print(f'SAM 3 checksum verified: {output}')
        return 0
    try:
        from huggingface_hub import hf_hub_download
        output.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(hf_hub_download(repo_id='facebook/sam3', filename='sam3.pt',
                                      local_dir=str(output.parent)))
    except Exception as error:
        raise RuntimeError(
            f'Cannot download SAM 3: {error}. Request access at '
            'https://huggingface.co/facebook/sam3 and authenticate using HF_TOKEN or '
            'hf auth login. If you already have sam3.pt, use run.py --checkpoint /path/to/sam3.pt.'
        ) from error
    if cached != output:
        shutil.copy2(cached, output)
    receipt.write_text(json.dumps({'model': 'sam3', 'repository': 'facebook/sam3',
                                   'filename': 'sam3.pt', 'size_bytes': output.stat().st_size,
                                   'sha256': sha256(output)}, indent=2) + '\n')
    print(f'Downloaded SAM 3: {output}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
