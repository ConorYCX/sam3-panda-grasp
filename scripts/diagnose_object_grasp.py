#!/usr/bin/env python3
"""Replay saved GraspGenX candidates and measure pads vs object, stage by stage.

This is the instrument behind the "closed the jaws and touched nothing" failure:
for each candidate it prints how far the object has been pushed by the approach,
where the finger pads actually are, and the true pad-to-object distance from
``mj_geomDistance`` (the contact list alone cannot tell "2 mm away" from
"10 cm away").

Usage:
    python scripts/diagnose_object_grasp.py outputs/graspgenx_object_a object_a [--top 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def geom_world_aabb(model, data, geom_id: int):
    """World-space AABB of a geom (meshes included, unlike geom_size)."""
    import numpy as np

    if model.geom_type[geom_id] == 7:  # mjGEOM_MESH
        mesh = model.geom_dataid[geom_id]
        vertex_adr, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        local = model.mesh_vert[vertex_adr:vertex_adr + count]
        rot = data.geom_xmat[geom_id].reshape(3, 3)
        world = local @ rot.T + data.geom_xpos[geom_id]
        return world.min(axis=0), world.max(axis=0)
    size = model.geom_size[geom_id]
    center = data.geom_xpos[geom_id]
    return center - size, center + size


def pad_distances(model, data, object_body: str) -> dict[str, float]:
    """Signed pad -> object distance per pad geom, negative when overlapping."""
    import mujoco
    import numpy as np

    body = model.body(object_body).id
    object_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
    pads = [g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("pad_1")]
    fromto = np.zeros(6)
    worst: dict[str, float] = {}
    for pad in pads:
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, pad)
        best = np.inf
        for obj in object_geoms:
            try:
                value = float(mujoco.mj_geomDistance(model, data, pad, obj, 0.5, fromto))
            except Exception:  # noqa: BLE001 - older bindings
                value = float("nan")
            if np.isfinite(value):
                best = min(best, value)
        worst[name] = best
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("object_body")
    parser.add_argument("--top", type=int, default=6, help="How many table-safe candidates to replay")
    parser.add_argument("--mode", choices=["full", "step"], default="full")
    parser.add_argument("--scene", type=Path, default=ROOT / "assets/scene.xml")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")

    import cv2
    import mujoco
    import numpy as np
    from panda_pick_place.camera import CameraCalibration, RGBDFrame
    from panda_pick_place.control import PandaController, valid_grasp_pose
    from panda_pick_place.vision import extract_object_point_cloud, verticalize_grasp

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    body = model.body(args.object_body).id
    obj_geom = model.geom(f"{args.object_body}_geom").id

    stored = json.loads((args.run / "grasp_candidates.json").read_text())
    poses, scores = np.array(stored["poses"]), np.array(stored["scores"])
    cal = json.loads((args.run / "calibration.json").read_text())
    calibration = CameraCalibration(width=cal["width"], height=cal["height"],
                                    K=np.array(cal["K"]),
                                    T_base_camera=np.array(cal["T_base_camera"]))
    frame = RGBDFrame(cv2.imread(str(args.run / "rgb.png"))[:, :, ::-1],
                      np.load(args.run / "depth_m.npy"))
    mask = np.load(args.run / "mask_cube.npy")
    points = extract_object_point_cloud(frame, calibration, mask)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    geom_low, geom_high = geom_world_aabb(model, data, obj_geom)
    print(f"mask {int(mask.sum())} px, cloud {len(points)} pts, "
          f"cloud xyz min {points.min(0).round(3)} max {points.max(0).round(3)}")
    print(f"object body xpos {data.xpos[body].round(4)}")
    print(f"object geom aabb {geom_low.round(4)} .. {geom_high.round(4)}")

    controller = PandaController(model, data)
    # Mirror the CLI: snap each candidate to a straight-down approach first, then
    # check that the pose is table-safe and reachable.
    poses = np.array([vertical if (vertical := verticalize_grasp(pose)) is not None else pose
                      for pose in poses])
    safe = [i for i, pose in enumerate(poses)
            if valid_grasp_pose(controller, pose, min_downward=.60, max_closing_vertical=.75)]
    print(f"{len(safe)} / {len(poses)} candidates table-safe and reachable: {safe[:20]}")
    if not safe:
        return 1

    for index in safe[:args.top]:
        pose = poses[index]
        position, rotation = pose[:3, 3], pose[:3, :3]
        approach = rotation[:, 2]
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        start = data.xpos[body].copy()
        print(f"\n--- candidate #{index} score={scores[index]:.3f} tcp={position.round(4)} "
              f"down={rotation[2, 2]:.2f} jaw_z={rotation[1, 2]:.2f}")
        controller.results.clear()
        controller.hold(.3)
        controller.open()
        try:
            controller.move(position - .12 * approach, 2.0, "approach", rotation=rotation)
            controller.move(position, 1.5, "descend", rotation=rotation)
        except RuntimeError as error:
            print(f"    unreachable: {error}")
            continue
        moved = float(np.linalg.norm(data.xpos[body] - start))
        print(f"    object moved {moved * 1000:.1f} mm during approach+descend; "
              f"xpos {data.xpos[body].round(4)}")
        print(f"    pad->object {pad_distances(model, data, args.object_body)}")

        if args.mode == "full":
            controller.close()
        else:
            gap = .04
            while gap > 0:
                gap = max(0., gap - .002)
                data.ctrl[controller.gripper] = 255. * gap / .04
                controller.hold(.06)
                if len(controller.finger_contacts(args.object_body)) == 2:
                    break
        contact_list = controller.finger_contacts(args.object_body)
        joints = [model.joint(f"finger_joint{i}").id for i in (1, 2)]
        gaps = data.qpos[model.jnt_qposadr[joints]]
        print(f"    after close: contacts={contact_list} finger_qpos={gaps.round(4)} "
              f"pad->object {pad_distances(model, data, args.object_body)}")
        print(f"    object xpos {data.xpos[body].round(4)}")
        before = data.xpos[body].copy()
        try:
            controller.move(position - .10 * approach, 1.5, "lift", rotation=rotation)
        except RuntimeError as error:
            print(f"    lift unreachable: {error}")
            continue
        print(f"    lift rise={(data.xpos[body][2] - before[2]) * 1000:+.0f} mm "
              f"contacts={controller.finger_contacts(args.object_body)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())