#!/usr/bin/env python3
"""Compare SAM 3 text prompts against the scene's ground-truth object centres.

Colour names are ambiguous for the five irregular objects (a teal body reads as
"green"), so this probe captures one RGB-D frame, keeps a single SAM 3 model
loaded and reports, for every candidate prompt, how many pixels were returned
and which object the mask centroid lands on.

Usage:
    python scripts/probe_sam_prompts.py ["red object" "teal object" ...]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_PROMPTS = ["red object", "green object", "dark green object", "yellow object",
                   "purple object", "magenta object", "teal object", "cyan object"]
# Ground-truth XY of the bodies in assets/scene.xml; height comes from the mesh file.
OBJECTS = {"object_a": (0.50, -0.33), "object_b": (0.62, -0.16), "object_c": (0.70, 0.03),
           "object_d": (0.33, 0.03), "object_e": (0.28, -0.18)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompts", nargs="*", default=DEFAULT_PROMPTS)
    parser.add_argument("--scene", type=Path, default=ROOT / "assets/scene.xml")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Local sam3.pt (default: use cli.resolve_checkpoint)")
    parser.add_argument("--basket-prompt", default="orange container")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")

    import mujoco
    import numpy as np
    from panda_pick_place.camera import RGBDCamera
    from panda_pick_place.cli import resolve_checkpoint
    from panda_pick_place.vision import SAMSegmenter, extract_object_point_cloud

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    camera = RGBDCamera(model, data)
    frame = camera.capture()

    segmenter = SAMSegmenter(checkpoint=resolve_checkpoint(args.checkpoint),
                             prompt="blue cube", basket_prompt=args.basket_prompt)
    for prompt in args.prompts or DEFAULT_PROMPTS:
        segmenter.text_prompts = {"cube": prompt, "basket": args.basket_prompt}
        try:
            segments = segmenter.segment(frame.rgb)
        except Exception as error:  # noqa: BLE001 - the failure mode is the result
            print(f"{prompt:22s} -> no mask ({error})", flush=True)
            continue
        mask = segments["cube"].mask
        cloud = extract_object_point_cloud(frame, camera.calibration, mask)
        centre = cloud.mean(axis=0)
        nearest = min(OBJECTS.items(),
                      key=lambda item: (item[1][0] - centre[0]) ** 2 + (item[1][1] - centre[1]) ** 2)
        distance = float(np.hypot(nearest[1][0] - centre[0], nearest[1][1] - centre[1]))
        print(f"{prompt:22s} -> {int(mask.sum()):4d} px  centroid=({centre[0]:.3f}, "
              f"{centre[1]:.3f})  nearest={nearest[0]} ({distance * 100:.1f} cm)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())