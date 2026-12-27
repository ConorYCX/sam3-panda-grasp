#!/usr/bin/env python3
"""Sweep initial cube positions through the unchanged perception/control pipeline.

Only the initial free-joint pose is changed, after resetting the home keyframe.
Ground truth is recorded for evaluation, never supplied as a motion target.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import site
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class CaseViewer:
    """Per-case GUI lifetime and simulation pacing, independent of inference."""

    def __init__(self, model, data, *, viewer=False, realtime=False):
        self.model, self.data = model, data
        self.show_viewer, self.realtime = viewer, realtime
        self.viewer = None
        self.cancelled = False
        self.reset_clock()

    def reset_clock(self):
        # Model inference takes wall time while simulation is paused. Reset
        # before motion so real-time playback never tries to catch up to it.
        self.wall_origin, self.sim_origin = time.monotonic(), self.data.time
        self.next_sync = self.data.time

    def __enter__(self):
        if self.show_viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.lookat[:] = [.35, 0, .15]
            self.viewer.cam.distance = 1.65
            self.viewer.cam.azimuth = 135
            self.viewer.cam.elevation = -35
            self.viewer.sync()
        self.reset_clock()
        return self

    def on_step(self):
        if self.viewer is not None:
            if not self.viewer.is_running():
                self.cancelled = True
                raise RuntimeError("MuJoCo viewer closed before this case completed")
            if self.data.time >= self.next_sync:
                self.viewer.sync()
                self.next_sync = self.data.time + 1 / 30
        if self.realtime:
            delay = self.wall_origin + self.data.time - self.sim_origin - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, .02))

    def keep_open(self):
        if self.viewer is not None:
            print("Case finished. Close the MuJoCo window to exit.", flush=True)
            while self.viewer.is_running():
                self.viewer.sync()
                time.sleep(1 / 30)

    def __exit__(self, *_):
        if self.viewer is not None:
            self.viewer.close()


def cases(seed: int, random_count: int) -> list[dict]:
    import numpy as np

    points = [{"id": "default", "kind": "reference", "xyz": [.45, -.18, .0205]}]
    for i, x in enumerate([.18, .25, .35, .45, .55, .65, .73]):
        for j, y in enumerate([-.42, -.30, -.18, 0., .12, .30, .42]):
            points.append({"id": f"grid_{i}_{j}", "kind": "grid", "xyz": [x, y, .0205]})
    rng = np.random.default_rng(seed)
    for i in range(random_count):
        xy = rng.uniform([.17, -.43], [.74, .43])
        points.append({"id": f"random_{i:02d}", "kind": "random", "xyz": [*xy.tolist(), .0205]})
    for name, xyz in [
        ("outside_x_low", [.10, -.18, .0205]),
        ("outside_x_high", [.80, -.18, .0205]),
        ("outside_y", [.45, -.48, .0205]),
        ("basket_center", [.45, .20, .0355]),
        ("initially_elevated", [.45, -.18, .12]),
    ]:
        points.append({"id": name, "kind": "special", "xyz": xyz})
    return points


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["sam", "color"], default="sam")
    p.add_argument("--device", default="cuda", help="SAM 3 CUDA device, e.g. cuda:0")
    p.add_argument("--prompt", help="SAM 3 text description of the object to pick")
    p.add_argument("--basket-prompt", default="basket", help="SAM 3 text description of the destination")
    p.add_argument("--checkpoint", type=Path, help="Local native SAM 3 file or directory; otherwise auto-detect checkpoints/")
    p.add_argument("--sam-threshold", type=float, default=0.5)
    p.add_argument("--width", type=int, default=640, help="Camera image width in pixels")
    p.add_argument("--height", type=int, default=480, help="Camera image height in pixels")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/position_validation_20261017/sweep")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--random-count", type=int, default=12)
    p.add_argument("--only", nargs="+", help="Run only these case IDs")
    p.add_argument("--cube-xyz", type=float, nargs=3, action="append", metavar=("X", "Y", "Z"),
                   help="Test a custom initial cube center (metres); repeat for multiple positions")
    p.add_argument("--positions-file", type=Path,
                   help="JSON list of {id, xyz} cases, e.g. configs/validation_10.json")
    p.add_argument("--viewer", action="store_true", help="Show the MuJoCo GUI for each position")
    p.add_argument("--realtime", action="store_true", help="Pace physics to wall time")
    p.add_argument("--keep-open", action="store_true", help="Keep the last case's GUI open after saving results")
    p.add_argument("--gl", choices=["egl", "glfw", "osmesa"], help="Renderer backend; default: glfw with GUI, otherwise egl")
    args = p.parse_args(argv)
    if args.backend == "sam" and (args.prompt is None or not args.prompt.strip()):
        p.error("--backend sam uses SAM 3 and requires --prompt")
    if args.keep_open and not args.viewer:
        p.error("--keep-open requires --viewer")
    if not args.basket_prompt.strip():
        p.error("--basket-prompt must not be empty")
    if not 0 < args.sam_threshold < 1:
        p.error("--sam-threshold must be strictly between 0 and 1")
    if args.width < 1 or args.height < 1:
        p.error("--width and --height must be positive")
    os.environ["MUJOCO_GL"] = args.gl or ("glfw" if args.viewer else os.environ.get("MUJOCO_GL", "egl"))
    import cv2
    import mujoco
    import numpy as np
    from panda_pick_place.camera import RGBDCamera
    from panda_pick_place.cli import evaluate_success, resolve_checkpoint
    from panda_pick_place.control import PandaController, pick_and_place
    from panda_pick_place.vision import build_segmenter, locate_targets, segmentation_overlay

    selected = cases(args.seed, args.random_count)
    if args.positions_file is not None:
        if args.cube_xyz is not None:
            p.error("Choose --positions-file or --cube-xyz")
        selected = json.loads(args.positions_file.read_text(encoding="utf-8"))
        if not isinstance(selected, list) or not selected:
            p.error("Positions file must contain a nonempty list")
        for case in selected:
            if (not isinstance(case, dict) or not isinstance(case.get("id"), str)
                    or re.fullmatch(r"[A-Za-z0-9_-]+", case["id"]) is None
                    or np.asarray(case.get("xyz", [])).shape != (3,)
                    or not np.isfinite(case["xyz"]).all()):
                p.error("Each case needs a safe id and three finite xyz coordinates")
            case.setdefault("kind", "acceptance")
        if len({case["id"] for case in selected}) != len(selected):
            p.error("Case IDs must be unique")
    if args.cube_xyz is not None:
        if not np.isfinite(args.cube_xyz).all():
            p.error("--cube-xyz must be finite")
        selected = [{"id": f"custom_{i:02d}", "kind": "custom", "xyz": xyz}
                    for i, xyz in enumerate(args.cube_xyz)]
    if args.only:
        known = {case["id"] for case in selected}
        if set(args.only) - known:
            p.error(f"Unknown case IDs: {sorted(set(args.only) - known)}")
        selected = [case for case in selected if case["id"] in args.only]
    args.output.mkdir(parents=True, exist_ok=True)

    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    source_paths = [ROOT / "assets/scene.xml", ROOT / "assets/panda_scene.xml",
                    *sorted((ROOT / "src/panda_pick_place").glob("*.py")), Path(__file__)]
    meta = {"started_utc": datetime.now(timezone.utc).isoformat(),
            "backend": args.backend, "seed": args.seed, "python": sys.executable,
            "viewer": args.viewer, "realtime": args.realtime, "keep_open": args.keep_open,
            "gl": os.environ["MUJOCO_GL"],
            "python_version": sys.version, "user_site_enabled": site.ENABLE_USER_SITE,
            "sys_path": sys.path,
            "versions": {name: importlib.metadata.version(name) for name in
                         ["mujoco", "numpy", *(["torch", "torchvision", "sam3"] if args.backend == "sam" else [])]},
            "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in source_paths},
            "cube_rotation": "identity at initialization; physics free thereafter",
            "basket_xyz": [.45, .20, 0.], "width": args.width, "height": args.height,
            "cases": selected,
            "success_definition": "both finger contacts at grasp/lift, cube lift >0.20 m, then original evaluate_success",
            "limitations": "finite samples in an ideal static simulation; not proof for all coordinates"}
    checkpoint = resolve_checkpoint(args.checkpoint) if args.backend == "sam" else None
    segmenter = build_segmenter(args.backend, checkpoint, device=args.device,
                               prompt=args.prompt, basket_prompt=args.basket_prompt,
                               confidence_threshold=args.sam_threshold)
    actual_device = str(segmenter.device) if args.backend == "sam" else "cpu"
    meta["device"] = actual_device
    meta["model"] = "sam3" if args.backend == "sam" else "color"
    meta["prompts"] = dict(segmenter.text_prompts) if args.backend == "sam" else None
    write_json(args.output / "metadata.json", meta)
    results = []
    started = time.monotonic()
    for index, case in enumerate(selected, 1):
        case_start = time.monotonic()
        out = args.output / case["id"]
        out.mkdir(exist_ok=True)
        model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/scene.xml"))
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        adr = model.jnt_qposadr[model.joint("cube_joint").id]
        data.qpos[adr:adr + 7] = [*case["xyz"], 1., 0., 0., 0.]
        mujoco.mj_forward(model, data)
        with CaseViewer(model, data, viewer=args.viewer, realtime=args.realtime) as display:
            c = PandaController(model, data, on_step=display.on_step)
            result = dict(case, device=actual_device, success=False, grasp_success=False, lift_success=False, stages={})
            phase = "settle"
            try:
                c.hold(.5)
                result["settled_xyz"] = data.body("blue_cube").xpos.copy().tolist()
                result["settled_rotation"] = data.body("blue_cube").xmat.copy().tolist()
                with RGBDCamera(model, data, width=args.width, height=args.height) as camera:
                    phase = "perception"
                    frame = camera.capture()
                    cv2.imwrite(str(out / "rgb.png"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                    np.save(out / "depth_m.npy", frame.depth)
                    camera.calibration.save(out / "calibration.json")
                    targets = locate_targets(frame, camera.calibration, segmenter)
                    write_json(out / "targets.json", targets.as_dict())
                    cv2.imwrite(str(out / "segmentation.png"), cv2.cvtColor(
                        segmentation_overlay(frame.rgb, targets.segments), cv2.COLOR_RGB2BGR))
                    cube = model.geom("blue_cube_geom").id
                    floor = model.geom("basket_floor").id
                    cube_top = data.geom_xpos[cube] + np.array([0., 0., model.geom_size[cube, 2]])
                    floor_top = data.geom_xpos[floor] + np.array([0., 0., model.geom_size[floor, 2]])
                    result["perception"] = {
                        "Coor1": targets.coor1.tolist(), "Coor2": targets.coor2.tolist(),
                        "coor1_error_m": float(np.linalg.norm(targets.coor1 - cube_top)),
                        "coor2_error_m": float(np.linalg.norm(targets.coor2 - floor_top))}

                    def on_stage(stage):
                        result["stages"][stage] = {
                            "cube_xyz": data.body("blue_cube").xpos.copy().tolist(),
                            "finger_contacts": c.finger_contacts(), "time_s": float(data.time)}
                        if stage == "grasp":
                            result["grasp_success"] = len(c.finger_contacts()) == 2
                        if stage == "lift":
                            result["lift_success"] = bool(len(c.finger_contacts()) == 2 and
                                                           data.body("blue_cube").xpos[2] > .20)

                    display.reset_clock()
                    phase = "control"
                    result["control"] = pick_and_place(c, targets.coor1, targets.coor2,
                        cube_size=float(2 * model.geom_size[cube, 0]), on_stage=on_stage)
                    phase = "placement"
                    result["placement"] = evaluate_success(model, data)
                    result["success"] = bool(result["grasp_success"] and result["lift_success"] and
                                             result["placement"]["success"])
                    final_frame = camera.capture()
                    cv2.imwrite(str(out / "rgb_final.png"), cv2.cvtColor(final_frame.rgb, cv2.COLOR_RGB2BGR))
            except (RuntimeError, ValueError) as exc:
                result["error"] = str(exc)
                result["failure_phase"] = phase
            if not result["success"]:
                error = result.get("error", "")
                result["failure_category"] = next((category for phrase, category in [
                    ("viewer closed", "viewer_closed"),
                    ("outside the configured", "workspace_rejected"),
                    ("IK failed", "ik_failed"),
                    ("tracking error", "tracking_error"),
                    ("Grasp failed", "missed_grasp"),
                    ("slipped", "slipped")]
                    if phrase in error), "perception_failed" if phase == "perception" else "placement_failed")
            result["motions_completed"] = [vars(item) for item in c.results]
            result["contacts_at_end"] = [
                {"geom1": model.geom(contact.geom1).name,
                 "geom2": model.geom(contact.geom2).name, "distance_m": float(contact.dist)}
                for contact in data.contact]
            result["final_evaluation"] = evaluate_success(model, data)
            result["wall_seconds"] = round(time.monotonic() - case_start, 3)
            write_json(out / "result.json", result)
            results.append(result)
            summary = {"backend": args.backend, "device": actual_device, "total": len(results), "planned": len(selected),
                       "successes": sum(r["success"] for r in results),
                       "grasps": sum(r["grasp_success"] for r in results),
                       "lifts": sum(r["lift_success"] for r in results),
                       "failures_by_phase": dict(Counter(r.get("failure_phase", "placement")
                                                          for r in results if not r["success"])),
                       "failures_by_category": dict(Counter(r["failure_category"] for r in results
                                                             if not r["success"])),
                       "elapsed_seconds": round(time.monotonic() - started, 3), "results": results}
            write_json(args.output / "summary.json", summary)
            print(f"CASE {index}/{len(selected)} {case['id']} {case['xyz']} "
                  f"success={result['success']} grasp={result['grasp_success']} "
                  f"lift={result['lift_success']} {result.get('error', '')}", flush=True)
            if args.keep_open and index == len(selected):
                display.keep_open()
        if display.cancelled:
            break
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "kind", "x", "y", "z", "success", "grasp", "lift", "failure_phase", "error"])
        for r in results:
            writer.writerow([r["id"], r["kind"], *r["xyz"], r["success"], r["grasp_success"],
                             r["lift_success"], r.get("failure_phase", ""), r.get("error", "")])
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    # Nonzero denotes a refuted all-positions hypothesis, not a broken harness.
    return 0 if summary["successes"] == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
