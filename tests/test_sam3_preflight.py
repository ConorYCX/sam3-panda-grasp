"""Deployment validation must detect incomplete weights without loading SAM 3."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_sam3.py"


@pytest.mark.parametrize("failure", [None, "truncated", "checksum"])
def test_weights_only_preflight_accepts_native_file_and_rejects_corruption(tmp_path, failure):
    header = json.dumps({"detector.weight": {"dtype": "F32", "shape": [1],
                                            "data_offsets": [0, 4]}}).encode()
    content = len(header).to_bytes(8, "little") + header + b"\0" * (2 if failure == "truncated" else 4)
    path = tmp_path / "sam3.safetensors"
    path.write_bytes(content)
    expected = "0" * 64 if failure == "checksum" else hashlib.sha256(content).hexdigest()
    completed = subprocess.run([sys.executable, "-I", str(SCRIPT), "--weights-only",
                                "--checkpoint", str(tmp_path), "--sha256", expected],
                               text=True, capture_output=True, timeout=20)
    if failure:
        assert completed.returncode != 0
        assert ("payload" if failure == "truncated" else "SHA-256 mismatch") in completed.stderr
    else:
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        assert report["native_detector_tensors"] == 1
        assert report["sha256"] == expected
        assert report["model_loaded"] is False
        assert report["inference_run"] is False
