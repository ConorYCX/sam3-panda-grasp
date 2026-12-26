#!/usr/bin/env python3
"""Replay one GraspGenX grasp from a saved run and print gripper diagnostics.

Loads the RGB-D + cube mask saved by a ``--grasp-backend graspgenx`` run, asks
GraspGenX for candidates again (deterministic seeding), then walks the grasp
stages while printing finger-joint travel, contacts and object drift. This
isolates "did the gripper actually pinch the object" from perception errors.

Usage:
    python scripts/debug_graspgenx_grasp.py outputs/graspgenx_object_a [--index N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from panda_pick_place.camera import CameraCalibration, RGBDFrame  # noqa: E402
from panda_pick_place.control import PandaController, valid_grasp_pose  # noqa: E402
from panda_pick_place.vision import GraspGenXSamplerPlanner, extract_object_point_cloud  # noqa: E402

_counter = 0


def close_gripper(controller: PandaController, model, data, travel: float | None,
                  mode: str = "full", object_body: str = "blue_cube") -> list[str]:
    """Close fully, stop at ``travel`` metres per finger, or stop at first contact."""
    if mode == "contact":
        return controller.close_until_contact(object_body)
    if travel is None:
        controller.close()
        return controller.finger_contacts(object_body)
    data.ctrl[model.actuator("actuator8").id] = float(np.clip(255.0 * travel / 0.04, 0.0, 255.0))
    controller.hold(1.0)
    return controller.finger_contacts(object_body)


def load_calibration(path: Path) -> CameraCalibration:
    data = json.loads(path.read_text())
    return CameraCalibration(
        width=data["width"], height=data["height"], K=np.array(data["K"]),
        T_base_camera=np.array(data["T_base_camera"]),
        camera_name=data.get("camera_name", "eye_to_hand"),
        base_body=data.get("base_body", "link0"))


def main(argv: list[str] | None = None) -> int:
    global _counter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="output dir of a previous run")
    parser.add_argument("--object", default="object_a", help="MuJoCo body name")
    parser.add_argument("--index", type=int, default=-1,
                        help="candidate index to try; -1 = first table-safe, reachable one")
    parser.add_argument("--scan", type=int, default=0,
                        help="try up to N table-safe candidates and report which ones hold")
    parser.add_argument("--trace", action="store_true",
                        help="log gripper/object state every 20 physics steps")
    parser.add_argument("--scene", type=Path, default=ROOT / "assets/scene.xml")
    parser.add_argument("--clearance", type=float, default=.12)
    parser.add_argument("--lift", type=float, default=.10)
    parser.add_argument("--depth", type=float, default=0.0,
                        help="shift the grasp this far along +approach (compensates single-view clouds)")
    parser.add_argument("--down", type=float, default=.60,
                        help="minimum downward component of the approach axis (default: 0.60) "
                             "used when pre-filtering candidates")
    parser.add_argument("--close", type=float, default=None,
                        help="stop closing at this finger travel in metres instead of fully "
                             "closing (0.04 = open, 0.0 = fully closed)")
    parser.add_argument("--close-mode", choices=["full", "contact"], default="full",
                        help="full = drive the fingers to 0; contact = stop at first "
                             "two-pad contact (default: full)")
    args = parser.parse_args(argv)

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    image = cv2.imread(str(args.run / "rgb.png"))[:, :, ::-1]
    frame = RGBDFrame(image, np.load(args.run / "depth_m.npy"))
    calibration = load_calibration(args.run / "calibration.json")
    mask = np.load(args.run / "mask_cube.npy")
    points = extract_object_point_cloud(frame, calibration, mask)
    print(f"mask pixels={int(mask.sum())}, cloud points={len(points)}, "
          f"bbox={points.min(0).round(3)} .. {points.max(0).round(3)}", flush=True)

    planner = GraspGenXSamplerPlanner()
    poses, scores = planner.plan(points)
    controller = PandaController(model, data)
    controller.hold(.2)
    safe = [i for i, pose in enumerate(poses)
            if valid_grasp_pose(controller, pose, min_downward=args.down)]
    print(f"table-safe, reachable candidates: {len(safe)}", flush=True)

    if args.scan:
        return scan_candidates(model, data, points, poses, scores, safe[:args.scan],
                               args.object, args.clearance, args.lift, args.depth, args.close,
                               args.close_mode)

    if args.index >= 0:
        index = args.index
    else:
        index = safe[0] if safe else -1
    if index < 0:
        print("no table-safe, IK-reachable candidate")
        return 1
    pose, score = poses[index], float(scores[index])
    pose = pose.copy()
    pose[:3, 3] += args.depth * pose[:3, 2]
    position, rotation = pose[:3, 3], pose[:3, :3]
    approach = rotation[:, 2]
    print(f"candidate #{index} score={score:.3f}")
    print(f"  tcp={position.round(4)} approach={approach.round(3)} "
          f"jaw={rotation[:, 1].round(3)}", flush=True)

    body = model.body(args.object).id
    finger_qadr = [model.jnt_qposadr[model.joint(name).id]
                   for name in ("finger_joint1", "finger_joint2")]

    def report(tag: str) -> None:
        fingers = data.qpos[finger_qadr]
        print(f"[{tag}] fingers={np.round(fingers, 4)} opening={fingers.sum():.4f} m "
              f"contacts={controller.finger_contacts(args.object)} "
              f"obj={np.round(data.xpos[body], 4)} "
              f"tcp={np.round(controller.tcp_position(), 4)}", flush=True)

    controller.open()
    report("open")
    controller.move(position - args.clearance * approach, 2.0, "approach", rotation=rotation)
    report("approach")
    controller.move(position, 2.0, "descend", rotation=rotation)
    report("descend")

    if args.trace:
        original_on_step = controller.on_step
        def trace() -> None:
            if original_on_step is not None:
                original_on_step()
            global _counter
            _counter += 1
            if _counter % 20:
                return
            contacts = controller.finger_contacts(args.object)
            print(f"    t={data.time:6.3f} fingers={np.round(data.qpos[finger_qadr], 4)} "
                  f"obj={np.round(data.xpos[body], 4)} ncon={data.ncon} "
                  f"touching={contacts}", flush=True)
        controller.on_step = trace

    controller.close()
    report("close")
    controller.move(position - args.lift * approach, 2.0, "lift", rotation=rotation)
    report("lift")
    return 0


def scan_candidates(model, data, points, poses, scores, indices, object_body,
                    clearance: float, lift: float, depth: float = 0.0,
                    travel: float | None = None, close_mode: str = "full") -> int:
    """Attempt each candidate from a clean keyframe and report hold/slip."""
    body = model.body(object_body).id
    home = data.qpos.copy()
    held = 0
    for index in indices:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        pose = poses[index].copy()
        pose[:3, 3] += depth * pose[:3, 2]
        position, rotation = pose[:3, 3], pose[:3, :3]
        approach = rotation[:, 2]
        controller = PandaController(model, data)
        controller.hold(.1)
        try:
            controller.open()
            controller.move(position - clearance * approach, 2.0, "approach", rotation=rotation)
            controller.move(position, 2.0, "descend", rotation=rotation)
            close_gripper(controller, model, data, travel, close_mode, object_body)
            pre_lift = data.xpos[body].copy()
            controller.move(position - lift * approach, 2.0, "lift", rotation=rotation)
            risen = float(data.xpos[body][2] - pre_lift[2])
            contacts = controller.finger_contacts(object_body)
            ok = risen > .02 and len(contacts) == 2
            held += bool(ok)
            print(f"#{index:>3} score={float(scores[index]):.3f} "
                  f"z={position.round(3)} az={approach[2]:+.2f} "
                  f"jaw_z={rotation[1, 2]:+.2f} rise={risen * 1000:+.0f} mm "
                  f"contacts={len(contacts)} -> {'HOLD' if ok else 'SLIP'}", flush=True)
        except RuntimeError as error:
            print(f"#{index:>3} score={float(scores[index]):.3f} "
                  f"z={position.round(3)} -> ERROR {error}", flush=True)
    print(f"\n{held}/{len(indices)} candidates held the object", flush=True)
    data.qpos[:] = home
    return 0 if held else 1


if __name__ == "__main__":
    sys.exit(main())