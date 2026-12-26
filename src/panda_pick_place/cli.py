"""Application orchestration and reproducible run artifacts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]


def resolve_checkpoint(checkpoint: Path | None) -> Path | None:
    """Prefer downloaded native weights; accept the mirror directory directly."""
    directories = [checkpoint.expanduser()] if checkpoint is not None else [
        ROOT / "checkpoints", ROOT / "checkpoints/sam3-mirror"]
    if checkpoint is not None and not directories[0].is_dir():
        return directories[0]
    for directory in directories:
        for filename in ("sam3.pt", "sam3.safetensors"):
            path = directory / filename
            if path.is_file():
                return path
    if checkpoint is not None:
        raise FileNotFoundError(f"No sam3.pt or sam3.safetensors in {checkpoint}")
    return None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Panda: SAM 3 text-prompted RGB-D pick and place")
    p.add_argument("--scene", type=Path, default=ROOT / "assets/scene.xml")
    p.add_argument("--backend", choices=["sam", "color"], default="sam",
                   help="sam uses SAM 3 text prompts; color is an explicit diagnostic baseline")
    p.add_argument("--prompt", help="SAM 3 text description of the object to pick, e.g. 'blue cube'")
    p.add_argument("--basket-prompt", default="basket", help="SAM 3 destination description (default: basket)")
    p.add_argument("--sam-threshold", type=float, default=0.5, help="SAM 3 confidence threshold, strictly between 0 and 1")
    p.add_argument("--checkpoint", type=Path, help="Local native SAM 3 file or directory; automatically checks checkpoints/ and checkpoints/sam3-mirror/")
    p.add_argument("--device", default="cuda", help="SAM 3 CUDA device: cuda (default), cuda:0, cuda:1, ...")
    p.add_argument("--viewer", action="store_true", help="Show an interactive MuJoCo viewer")
    p.add_argument("--realtime", action="store_true", help="Pace physics to wall time")
    p.add_argument("--keep-open", action="store_true", help="Keep viewer open after completion")
    p.add_argument("--gl", choices=["egl", "glfw", "osmesa"], help="Offscreen rendering backend")
    p.add_argument("--perception-only", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/latest")
    p.add_argument("--record", action="store_true", help="Write overview.mp4 at 20 fps")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--grasp-backend", choices=["heuristic", "graspgenx"], default="heuristic",
                   help="heuristic = SAM 3 top-face pick_and_place (default); graspgenx = learned 6-DOF grasps")
    p.add_argument("--grasp-checkpoint", type=Path,
                   help="GraspGenX checkpoint root containing gen/ and dis/")
    p.add_argument("--grasp-assets", type=Path,
                   help="GraspGenX gripper assets dir containing x_grippers/ and proc_grippers/")
    p.add_argument("--grasp-gripper", default="franka_panda", help="GraspGenX gripper name")
    p.add_argument("--grasp-num-grasps", type=int, default=100, help="GraspGenX diffusion samples")
    p.add_argument("--grasp-topk", type=int, default=100, help="Keep this many top-scoring grasps")
    p.add_argument("--grasp-attempts", type=int, default=8,
                   help="Max grasp attempts before giving up (default: 8)")
    p.add_argument("--grasp-min-downward", type=float, default=0.60,
                   help="Minimum downward component of the grasp approach axis; lower it "
                        "to allow side grasps on tall bodies (default: 0.60)")
    p.add_argument("--grasp-max-closing-vertical", type=float, default=0.75,
                   help="Cap on the vertical component of the jaw axis (pose column 1). "
                        "The effective limit also shrinks as the tcp nears the table, so "
                        "the open lower finger never sweeps below it (default: 0.75)")
    p.add_argument("--grasp-verticalize", action=argparse.BooleanOptionalAction, default=True,
                   help="Snap every candidate to a straight-down approach while keeping its "
                        "grasp point and closing direction (default: on). GraspGenX proposes "
                        "mostly sideways approaches, which a tabletop parallel jaw cannot "
                        "execute: the lower finger sweeps the tabletop")
    p.add_argument("--grasp-max-lateral", type=float, default=0.010,
                   help="Max distance between the body centre and the tcp along the pad "
                        "width direction (pose column 0). Off-centre tangs close on air, "
                        "so this is the sharpest filter on the candidate list (default: 0.010)")
    p.add_argument("--grasp-replan", action=argparse.BooleanOptionalAction, default=True,
                   help="After a failed attempt that moved the body, capture a fresh frame "
                        "and re-plan, so the arm picks the body up where it lies instead "
                        "of retrying candidates that describe its old pose (default: on)")
    p.add_argument("--grasp-replan-drift", type=float, default=0.006,
                   help="Body displacement, in metres, that triggers re-planning "
                        "(default: 0.006)")
    p.add_argument("--object", default="blue_cube",
                   help="MuJoCo body name used for GraspGenX execution and success evaluation")
    p.add_argument("--grasp-sequence", metavar="BODY:PROMPT", nargs="+",
                   help="GraspGenX only: pick several props one after another in a single "
                        "unreset scene, e.g. object_a:'red object' object_c:'yellow "
                        "object'. Every body is re-perceived under its own prompt right "
                        "before it is grasped, and one body that will not come off the "
                        "table does not stop the ones behind it")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.grasp_sequence:
        if args.grasp_backend != "graspgenx":
            parser().error("--grasp-sequence is only executed by --grasp-backend graspgenx")
        if args.backend != "sam":
            parser().error("--grasp-sequence asks SAM 3 one prompt per body, so it needs "
                           "--backend sam")
        # The segmenter is built with a query, and the sequence carries one per
        # body: adopt the first entry's wording so --prompt stays optional here.
        if not (args.prompt or "").strip():
            args.prompt = args.grasp_sequence[0].partition(":")[2].strip()
    if args.backend == "sam" and (args.prompt is None or not args.prompt.strip()):
        parser().error("--backend sam uses SAM 3 and requires --prompt, e.g. --prompt 'blue cube'")
    if not args.basket_prompt.strip():
        parser().error("--basket-prompt must not be empty")
    if not 0 < args.sam_threshold < 1:
        parser().error("--sam-threshold must be strictly between 0 and 1")
    os.environ["MUJOCO_GL"] = args.gl or ("glfw" if args.viewer else "egl")
    if args.keep_open and not args.viewer:
        parser().error("--keep-open requires --viewer")
    if args.width < 64 or args.height < 64:
        parser().error("Image dimensions must be at least 64")
    args.output.mkdir(parents=True, exist_ok=True)
    request_metadata = {
        "backend": args.backend,
        "model": "sam3" if args.backend == "sam" else "color",
        "prompts": {"cube": args.prompt.strip(), "basket": args.basket_prompt.strip()}
        if args.backend == "sam" else None,
    }
    # A failed/interrupted new run must never leave an earlier success report.
    (args.output / "result.json").write_text(
        json.dumps({"success": False, "status": "running", **request_metadata}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    try:
        return run(args)
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        message = {"success": False, "status": "failed", "error": str(exc), **request_metadata}
        (args.output / "result.json").write_text(json.dumps(message, indent=2), encoding="utf-8")
        print(f"ERROR: {exc}", flush=True)
        return 1


def run(args: argparse.Namespace) -> int:
    import cv2
    import mujoco
    import numpy as np
    from .camera import RGBDCamera
    from .control import PandaController, pick_and_place
    from .vision import build_segmenter, locate_targets

    if not args.scene.is_file():
        raise FileNotFoundError(f"Scene missing: {args.scene}. Run python scripts/download_assets.py")
    # Fail early on missing SAM dependencies/weights before opening a viewer.
    checkpoint = resolve_checkpoint(args.checkpoint) if args.backend == "sam" else None
    segmenter = build_segmenter(backend=args.backend, checkpoint=checkpoint,
                                device=args.device, prompt=args.prompt,
                                basket_prompt=args.basket_prompt, confidence_threshold=args.sam_threshold)
    actual_device = str(segmenter.device) if args.backend == "sam" else "cpu"
    perception_metadata = {"model": "sam3" if args.backend == "sam" else "color",
                           "prompts": dict(segmenter.text_prompts) if args.backend == "sam" else None,
                           "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
                           "model_inputs": ["rgb_image", "text"] if args.backend == "sam" else ["rgb_image"]}
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    output = args.output

    def write_json(name: str, value: dict) -> None:
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_rgb(name: str, rgb: np.ndarray) -> None:
        if not cv2.imwrite(str(output / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to write {output / name}")

    with ExitStack() as stack:
        viewer = None
        if args.viewer:
            import mujoco.viewer
            viewer = stack.enter_context(mujoco.viewer.launch_passive(model, data))
            viewer.cam.lookat[:] = [.35, 0, .15]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -35
        camera = RGBDCamera(model, data, width=args.width, height=args.height)
        stack.callback(camera.close)
        overview = stack.enter_context(mujoco.Renderer(model, height=480, width=640))
        video = None
        if args.record:
            video = cv2.VideoWriter(str(output / "overview.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
            if not video.isOpened():
                raise RuntimeError("OpenCV cannot open the mp4v video writer")
            stack.callback(video.release)
        next_frame = 0.0
        next_sync = 0.0
        wall_origin, sim_origin = time.monotonic(), data.time

        def render_overview() -> np.ndarray:
            overview.update_scene(data, camera="overview")
            return overview.render().copy()

        def hold_viewer() -> None:
            """Idle with the window open so the finished pose can be inspected.

            Both grasp backends call this: the learned path returns straight out
            of the shared context, so without it --keep-open only held the viewer
            for the heuristic sequence.
            """
            if viewer is not None and args.keep_open:
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(1 / 30)

        def on_step() -> None:
            nonlocal next_frame, next_sync
            if viewer is not None and data.time >= next_sync:
                if not viewer.is_running():
                    raise RuntimeError("Viewer closed before task completed")
                viewer.sync()
                next_sync = data.time + 1 / 30
            if video is not None and data.time >= next_frame:
                video.write(cv2.cvtColor(render_overview(), cv2.COLOR_RGB2BGR))
                next_frame += .05
            if args.realtime:
                remaining = wall_origin + (data.time - sim_origin) - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, .02))

        controller = PandaController(model, data, on_step=on_step)
        controller.hold(.5)
        frame = camera.capture()
        calibration = camera.calibration
        calibration.save(output / "calibration.json")
        write_rgb("rgb.png", frame.rgb)
        write_rgb("overview_initial.png", render_overview())
        np.save(output / "depth_m.npy", frame.depth)
        print(f"Perception backend: {args.backend}; computing masks and RGB-D coordinates...", flush=True)
        if args.grasp_backend == "graspgenx":
            status = _run_graspgenx(args, model, data, controller, frame, calibration,
                                    output, camera, render_overview, write_json, write_rgb,
                                    segmenter, perception_metadata, actual_device)
            hold_viewer()
            return status
        targets = locate_targets(frame, calibration, segmenter)
        coor1, coor2 = targets.coor1, targets.coor2
        overlay = frame.rgb.copy()
        for name, segmentation in targets.segments.items():
            mask = segmentation.mask
            np.save(output / f"mask_{name}.npy", mask)
            tint = np.array([40, 255, 80] if name == "cube" else [255, 40, 180])
            overlay[mask] = (.55 * overlay[mask] + .45 * tint).astype(np.uint8)
        for name, point in [("Coor1", coor1), ("Coor2", coor2)]:
            projected, _ = calibration.project(np.asarray(point).reshape(1, 3))
            uv = np.rint(projected[0]).astype(int)
            cv2.drawMarker(overlay, tuple(uv), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(overlay, name, tuple(uv + [10, -10]), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (255, 255, 255), 1, cv2.LINE_AA)
        write_rgb("segmentation.png", overlay)
        target_report = {"frame": "link0", "unit": "metre", "backend": args.backend,
                         **perception_metadata,
                         "Coor1_top_surface": coor1.tolist(), "Coor2_basket_floor": coor2.tolist(),
                         "diagnostics": targets.diagnostics,
                         "segmentation": targets.as_dict()["segmentation"]}
        write_json("targets.json", target_report)
        print(f"Coor1 (top surface, base frame): {coor1.round(5)} m", flush=True)
        print(f"Coor2 (basket floor, base frame): {coor2.round(5)} m", flush=True)
        # Ground truth is used only for evaluating the vision result.
        base_r = data.xmat[model.body("link0").id].reshape(3, 3)
        base_p = data.xpos[model.body("link0").id]
        cube_geom = model.geom("blue_cube_geom").id
        cube_truth = data.geom_xpos[cube_geom] + np.array([0., 0., model.geom_size[cube_geom, 2]])
        floor_geom = model.geom("basket_floor").id
        floor_truth = data.geom_xpos[floor_geom] + np.array([0., 0., model.geom_size[floor_geom, 2]])
        evaluation = {
            "coor1_error_m": float(np.linalg.norm(coor1 - base_r.T @ (cube_truth - base_p))),
            "coor2_error_m": float(np.linalg.norm(coor2 - base_r.T @ (floor_truth - base_p))),
        }
        write_json("perception_evaluation.json", evaluation)
        if args.perception_only:
            write_json("result.json", {"success": True, "perception_only": True,
                                      "backend": args.backend, "device": actual_device,
                                      **perception_metadata, "evaluation": evaluation})
            return 0
        # SAM inference is outside simulated time; reset real-time pacing origin.
        wall_origin, sim_origin = time.monotonic(), data.time

        def on_stage(name: str) -> None:
            write_rgb(f"overview_{name}.png", render_overview())

        motions = pick_and_place(controller, coor1, coor2,
                                 cube_size=float(model.geom_size[cube_geom, 0] * 2), on_stage=on_stage)
        result = evaluate_success(model, data)
        result.update({"backend": args.backend, "device": actual_device, **perception_metadata,
                       "perception": evaluation, "control": motions})
        write_json("result.json", result)
        write_rgb("rgb_final.png", camera.capture().rgb)
        print(f"Success: {result['success']}; final cube center={result['cube_center_world']}", flush=True)
        print(f"Artifacts: {output.resolve()}", flush=True)
        hold_viewer()
        return 0 if result["success"] else 2


def evaluate_success(model, data) -> dict:
    """Require the entire resting cube to lie inside the basket interior."""
    import numpy as np
    cube = model.geom("blue_cube_geom").id
    floor = model.geom("basket_floor").id
    position = data.geom_xpos[cube]
    rotation = data.geom_xmat[cube].reshape(3, 3)
    extents = np.abs(rotation) @ model.geom_size[cube]
    floor_top = data.geom_xpos[floor, 2] + model.geom_size[floor, 2]
    bounds = []
    for axis, label in enumerate(["x", "y"]):
        low_wall = model.geom(f"basket_wall_{label}_neg").id
        high_wall = model.geom(f"basket_wall_{label}_pos").id
        bounds.append([data.geom_xpos[low_wall, axis] + model.geom_size[low_wall, axis],
                       data.geom_xpos[high_wall, axis] - model.geom_size[high_wall, axis]])
    bounds = np.asarray(bounds)
    inside_xy = bool(np.all(position[:2] - extents[:2] > bounds[:, 0]) and
                     np.all(position[:2] + extents[:2] < bounds[:, 1]))
    bottom = float(position[2] - extents[2])
    resting = bool(abs(bottom - floor_top) < .006)
    joint = model.joint("cube_joint").id
    dof = model.jnt_dofadr[joint]
    speed = float(np.linalg.norm(data.qvel[dof:dof + 3]))
    return {"success": inside_xy and resting and speed < .03,
            "cube_center_world": position.tolist(), "inside_basket_xy": inside_xy,
            "cube_bottom_z": bottom, "basket_floor_z": float(floor_top),
            "resting_on_floor": resting, "cube_speed_m_s": speed,
            "simulation_time_s": float(data.time)}


def grasp_sequence_targets(entries, model) -> list[tuple[str, str]]:
    """Split ``--grasp-sequence BODY:PROMPT`` entries and check the bodies exist.

    The prompt is everything after the first colon, so a description may contain
    spaces ("green object on the right") but not a second colon.
    """
    targets = []
    for entry in entries:
        body, separator, prompt = entry.partition(":")
        if not separator or not body.strip() or not prompt.strip():
            raise ValueError(f"--grasp-sequence wants BODY:PROMPT pairs, got {entry!r}; "
                             "e.g. object_a:'red object' object_c:'yellow object'")
        try:
            model.body(body.strip())
        except Exception as error:  # MuJoCo raises its own error type here
            raise ValueError(f"--grasp-sequence names an unknown MuJoCo body "
                             f"{body.strip()!r}") from error
        targets.append((body.strip(), prompt.strip()))
    names = [name for name, _ in targets]
    if len(set(names)) != len(names):
        raise ValueError(f"--grasp-sequence lists a body twice: {names}")
    return targets


def _run_graspgenx(args, model, data, controller, frame, calibration, output,
                   camera, render_overview, write_json, write_rgb, segmenter,
                   perception_metadata, actual_device) -> int:
    """GraspGenX 6-DOF backend: SAM 3 masks -> base-frame cloud -> learned grasps."""
    import numpy as np
    from .control import (TRANSFER_Z, grasp_and_place_with_pose, over_basket, rewind_arm,
                          transfer_reachable, valid_grasp_pose)
    from .vision import (GraspGenXSamplerPlanner, estimate_basket_floor, grasp_pinch,
                         plan_grasp_candidates_from_segments, segmentation_overlay,
                         verticalize_grasp)

    planner = GraspGenXSamplerPlanner(
        checkpoints=args.grasp_checkpoint, assets_dir=args.grasp_assets,
        gripper=args.grasp_gripper, num_grasps=args.grasp_num_grasps,
        topk=args.grasp_topk)

    # The basket is measured once per process and reused: neither the camera nor
    # the container moves, and after the first body has been dropped into it a
    # fresh floor estimate would read the body instead of the floor.
    basket_state: list = []

    def executable_from(candidates, floor):
        """Keep only the candidates a tabletop parallel jaw can execute."""
        executable = []
        verticalized = 0
        over_rim = 0
        blocked = 0
        for index, pose in enumerate(candidates.poses_base_tcp):
            # Keep the candidate's grasp point and yaw, but always come straight
            # down: GraspGenX's sideways approaches put the low finger through
            # the tabletop.
            vertical = verticalize_grasp(pose) if args.grasp_verticalize else pose
            if vertical is None:
                continue
            verticalized += 1
            pinch = grasp_pinch(candidates.points_base, vertical,
                                max_lateral=args.grasp_max_lateral)
            if pinch is None:
                continue
            # Re-centre the tcp on the material the pads will close on, then
            # validate the shifted pose. The shift is taken along the jaw axis
            # (column 1), which this filter keeps nearly horizontal, so
            # reachability is re-checked.
            shifted = vertical.copy()
            shifted[:3, 3] += pinch["shift_m"] * vertical[:3, 1]
            # The open jaws span ~9 cm, so a grasp point inside the basket's
            # footprint drives a pad into the rim on the way down (measured as
            # 3-13 cm descend errors). Props only end up there after being shoved.
            if np.linalg.norm(shifted[:2, 3] - np.asarray(floor)[:2]) < .12:
                over_rim += 1
                continue
            if not valid_grasp_pose(controller, shifted,
                                    min_downward=args.grasp_min_downward,
                                    max_closing_vertical=args.grasp_max_closing_vertical):
                continue
            # The transfer reuses this yaw, so it has to survive the trip. This
            # is checked from the grasp solution rather than from home: a
            # candidate that passes here but not there ends up turning the wrist
            # up to 90 deg while it holds the body.
            if not transfer_reachable(controller, shifted, np.asarray(floor)[:2], TRANSFER_Z):
                blocked += 1
                continue
            executable.append((index, shifted, pinch))
        if not executable:
            raise RuntimeError(
                f"None of the {len(candidates.poses_base_tcp)} GraspGenX candidates is "
                f"table-safe, IK-reachable and pinches the observed body "
                f"({verticalized} kept a usable yaw, {over_rim} sat over the basket, "
                f"{blocked} cannot hold their yaw over the basket); "
                f"try a different --prompt mask")
        # The fingertip pad is only 1.7 cm tall and 1.7 cm wide, so a grasp placed
        # NEAR the top of a 6-7 cm body squeezes it out, and a grasp offset
        # sideways puts the body under one pad only (the jaws then close on air).
        # Replaying 400 candidates made the second effect dominant: |lateral| <=
        # ~7 mm always held the lift, >= ~7 mm always failed. So the lateral
        # offset leads the sort, then the mid-body band, then the widest chord:
        # the jaws close on ~50 N/m of stiffness, so a 4 cm span grips several
        # times harder than a 1.5 cm sliver. The sort is stable, so scores still
        # break ties.
        observed_low = float(candidates.points_base[:, 2].min())
        observed_high = float(candidates.points_base[:, 2].max())
        body = max(observed_high - observed_low, 1e-3)
        mid_low, mid_high = observed_low + .25 * body, observed_low + .75 * body
        executable.sort(key=lambda item: (
            round(item[2]["lat_m"], 3),
            not (mid_low <= item[1][2, 3] <= mid_high),
            -round(item[2]["width_m"], 3),
            round(item[2]["penalty"], 2)))
        middle = sum(mid_low <= pose[2, 3] <= mid_high for _, pose, _ in executable)
        print(f"GraspGenX: {len(executable)} of {len(candidates.poses_base_tcp)} candidates "
              f"pinch the body, are table-safe and reachable; {middle} of them grasp the "
              f"[{mid_low:.3f}, {mid_high:.3f}] m mid-body band"
              + (f"; {blocked} turned down because the wrist cannot hold their yaw "
                 f"over the basket" if blocked else ""), flush=True)
        return executable

    def perceive(fresh, tag: str = "", cube_prompt: str | None = None):
        """SAM 3 masks -> base-frame cloud -> table-safe candidates.

        The basket segmentation and floor are measured on the first call and
        reused afterwards, so a re-plan -- or the next body of a
        --grasp-sequence run -- only re-segments the body. Otherwise the arm
        hovering over the basket, or a body that fell into it, either removes
        the basket prompt's mask or hides the floor, and that used to abort the
        run with attempts to spare.
        """
        known = basket_state[0] if basket_state else None
        names = None if known is None else ("cube",)
        prompts = None if cube_prompt is None else {"cube": cube_prompt}
        segments = segmenter.segment(fresh.rgb, names=names, prompts=prompts)
        if known is not None:
            segments["basket"] = known[0]
        found = plan_grasp_candidates_from_segments(
            fresh, calibration, segments, planner, target="cube")
        floor = known[1] if known is not None else estimate_basket_floor(
            fresh, calibration, segments["basket"])
        if not basket_state:
            basket_state.append((segments["basket"], floor))
        for name, segmentation in segments.items():
            np.save(output / f"mask_{name}{tag}.npy", segmentation.mask)
        write_rgb(f"segmentation{tag}.png", segmentation_overlay(fresh.rgb, segments))
        write_json(f"grasp_candidates{tag}.json", found.as_dict())
        write_json(f"targets{tag}.json", {
            "frame": "link0", "unit": "metre", "backend": args.backend,
            "grasp_backend": "graspgenx", "Coor2_basket_floor": floor.tolist(),
            **found.as_dict(), **perception_metadata})
        print(f"GraspGenX: {len(found.scores)} candidates, "
              f"best={found.scores[0]:.3f}; basket floor={floor.round(4)} m", flush=True)
        return found, floor, executable_from(found, floor), segments

    # SAM 3 segmentation is still reused; only the grasp generation changes. One
    # process can work through several props without resetting the scene, so the
    # bodies pile up in the basket exactly as they would on a real bench.
    targets = (grasp_sequence_targets(args.grasp_sequence, model)
               if args.grasp_sequence else [(args.object, args.prompt)])

    if args.perception_only:
        for index, (object_name, cube_prompt) in enumerate(targets):
            tag = f"_{object_name}" if len(targets) > 1 else ""
            perceive(camera.capture() if index else frame, tag=tag,
                     cube_prompt=cube_prompt)
        write_json("result.json", {"success": True, "perception_only": True,
                                  "backend": args.backend, "device": actual_device,
                                  "grasp_backend": "graspgenx",
                                  "objects": [name for name, _ in targets],
                                  **perception_metadata})
        return 0

    def grasp_one(object_name: str, cube_prompt: str | None, tag: str,
                  first_frame) -> dict:
        """Perceive one body and run its grasp-and-place until it is placed."""
        object_id = model.body(object_name).id
        frame = first_frame

        def on_stage(name: str) -> None:
            write_rgb(f"overview{tag}_{name}.png", render_overview())

        candidates, coor2, executable, _ = perceive(frame, tag=tag,
                                                   cube_prompt=cube_prompt)

        # Convex, single-view objects often slip out of a parallel jaw, so a failed
        # attempt is not fatal. Only the ARM is rewound: the body keeps the pose
        # physics gave it. Rewinding the whole keyframe teleported the body back to
        # its start position on the very next frame, which read as the object
        # climbing back into the jaws. Once the body has drifted far enough that the
        # candidate list no longer describes it, a fresh frame is captured and the
        # grasp re-planned, so the arm goes and picks the body up where it lies.
        attempts: list[dict] = []
        chosen_index, chosen_pose, motions = -1, None, None
        queue = list(executable)
        reference = data.xpos[object_id].copy()
        rounds = 0
        placed_directly = False
        while queue and len(attempts) < max(1, args.grasp_attempts):
            # A body that was shoved into the basket by an earlier attempt is
            # already placed. Going back for it would drive the open jaws into
            # the rim.
            if over_basket(controller, coor2, object_name):
                print("The body already sits inside the basket", flush=True)
                placed_directly = True
                break
            index, pose, pinch = queue.pop(0)
            print(f"Attempting GraspGenX candidate #{index} "
                  f"(score {candidates.scores[index]:.3f}, shift "
                  f"{pinch['shift_m'] * 1000:+.1f} mm, lat {pinch['lat_m'] * 1000:.1f} mm, "
                  f"chord {pinch['width_m'] * 1000:.1f} mm)",
                  flush=True)
            controller.results.clear()
            try:
                motions = grasp_and_place_with_pose(controller, pose, coor2,
                                                   object_body=object_name, on_stage=on_stage)
                chosen_index, chosen_pose = index, pose
                attempts.append({"grasp_index": int(index),
                                "grasp_score": float(candidates.scores[index]),
                                "pinch": pinch, "result": "held",
                                "perception_round": rounds})
                print(f"Candidate #{index} completed the grasp-and-place sequence", flush=True)
                break
            except RuntimeError as error:
                drift = float(np.linalg.norm(data.xpos[object_id] - reference))
                attempts.append({"grasp_index": int(index),
                                "grasp_score": float(candidates.scores[index]),
                                "pinch": pinch, "result": "failed", "error": str(error),
                                "object_drift_m": drift, "perception_round": rounds})
                print(f"Candidate #{index} failed ({error}); the body is "
                      f"{drift * 1000:.1f} mm from the frame it was planned on", flush=True)
                rewind_arm(controller)
                # A body that came out of the jaws over the basket is placed, even
                # though the motion sequence ended in an error. Check it here: the
                # re-perception below can fail and break out of the loop, which used
                # to turn a dropped-into-the-basket body into a reported slip.
                if over_basket(controller, coor2, object_name):
                    print("The body fell inside the basket; counting the drop as placed",
                          flush=True)
                    placed_directly = True
                    break
                if not args.grasp_replan or drift <= args.grasp_replan_drift:
                    continue
                # Back off to a safe height before re-planning, so the new approach
                # does not sweep sideways through the body lying next to the jaws.
                recover = controller.tcp_position().copy()
                recover[2] = min(max(float(recover[2]), .16), .26)
                try:
                    controller.move(recover, 1.0, "recover",
                                    rotation=controller.tcp_rotation())
                except RuntimeError:
                    pass
                try:
                    frame = camera.capture()
                    write_rgb(f"rgb{tag}_attempt{len(attempts)}.png", frame.rgb)
                    candidates, coor2, fresh, _ = perceive(
                        frame, tag=f"{tag}_round{rounds + 1}", cube_prompt=cube_prompt)
                except (RuntimeError, ValueError) as perception_error:
                    print(f"Re-perception failed ({perception_error}); the body left a "
                          f"reachable pose, stopping", flush=True)
                    attempts[-1]["replan_error"] = str(perception_error)
                    break
                rounds += 1
                reference = data.xpos[object_id].copy()
                queue = list(fresh)
                print(f"Re-planned from a fresh frame: {len(queue)} candidates "
                      f"(perception round {rounds})", flush=True)
        if chosen_pose is not None:
            print(f"GraspGenX candidate #{chosen_index} (score "
                  f"{candidates.scores[chosen_index]:.3f}) after {len(attempts) - 1} "
                  f"rejected attempt(s)", flush=True)
        if chosen_pose is None and not placed_directly:
            # The per-candidate diagnostics live in their own file, so a body that
            # beat the retry budget can be inspected without losing the run.
            write_json(f"grasp_attempts{tag}.json", {"attempts": attempts})
        result = evaluate_object_in_basket(model, data, object_name)
        result.update({"backend": args.backend, "device": actual_device,
                       "grasp_backend": "graspgenx", "gripper": args.grasp_gripper,
                       "grasp_prompt": cube_prompt,
                       "grasp_index": int(chosen_index),
                       "grasp_score": (float(candidates.scores[chosen_index])
                                       if chosen_pose is not None else None),
                       "grasp_attempts": attempts, "placed_without_grasp": placed_directly,
                       "control": motions, **perception_metadata})
        write_json(f"result{tag}.json" if tag else "result.json", result)
        write_rgb(f"rgb_final{tag}.png" if tag else "rgb_final.png", camera.capture().rgb)
        print(f"{object_name}: "
              f"{'placed in the basket' if result['success'] else 'left on the table'}",
              flush=True)
        return result

    results = []
    for index, (object_name, cube_prompt) in enumerate(targets):
        tag = f"_{object_name}" if len(targets) > 1 else ""
        if tag:
            print(f"\n=== Target {index + 1} of {len(targets)}: {object_name} "
                  f"({cube_prompt!r}) ===", flush=True)
            if index:
                # Stow the arm where the overhead camera sees the whole table, so
                # the next body is photographed without links in the way.
                rewind_arm(controller)
        if len(targets) > 1:
            try:
                results.append(grasp_one(object_name, cube_prompt, tag,
                                         frame if index == 0 else camera.capture()))
            except (RuntimeError, ValueError) as error:
                # A body that cannot be described at all - too few visible points
                # for the sampler, or no table-safe candidate - used to end the
                # whole run. Here it only costs its own pickup.
                print(f"{object_name}: skipped ({error})", flush=True)
                results.append({"object": object_name, "grasp_prompt": cube_prompt,
                                "success": False, "error": str(error),
                                "grasp_attempts": []})
        else:
            results.append(grasp_one(object_name, cube_prompt, tag, frame))
    if len(targets) > 1:
        write_rgb("rgb_final.png", camera.capture().rgb)
        result = {"success": all(item["success"] for item in results),
                  "backend": args.backend, "device": actual_device,
                  "grasp_backend": "graspgenx", "gripper": args.grasp_gripper,
                  "placed": [item["object"] for item in results if item["success"]],
                  "left_on_table": [item["object"] for item in results
                                    if not item["success"]],
                  "objects": results, **perception_metadata}
        write_json("result.json", result)
    else:
        result = results[0]
    if len(targets) == 1 and not result["success"]:
        raise RuntimeError(
            f"All {len(result['grasp_attempts'])} GraspGenX attempts slipped; "
            "try another object or a different --prompt mask")
    print(f"Success: {result['success']}", flush=True)
    print(f"Artifacts: {output.resolve()}", flush=True)
    return 0 if result["success"] else 2


def evaluate_object_in_basket(model, data, object_body: str = "blue_cube") -> dict:
    """Approximate success: the object body rests inside the basket interior."""
    import numpy as np
    body_id = model.body(object_body).id
    position = data.body(object_body).xpos
    floor = model.geom("basket_floor").id
    floor_top = data.geom_xpos[floor, 2] + model.geom_size[floor, 2]
    bounds = []
    for axis, label in enumerate(["x", "y"]):
        low = model.geom(f"basket_wall_{label}_neg").id
        high = model.geom(f"basket_wall_{label}_pos").id
        bounds.append([data.geom_xpos[low, axis] + model.geom_size[low, axis],
                       data.geom_xpos[high, axis] - model.geom_size[high, axis]])
    bounds = np.asarray(bounds)
    inside_xy = bool(np.all(position[:2] > bounds[:, 0]) and np.all(position[:2] < bounds[:, 1]))
    height_ok = bool(-0.02 <= float(position[2] - floor_top) <= 0.12)
    speed = 0.0
    base = int(model.body_jntadr[body_id])
    for k in range(int(model.body_jntnum[body_id])):
        if int(model.jnt_type[base + k]) == 0:  # free joint
            dof = int(model.jnt_dofadr[base + k])
            speed = float(np.linalg.norm(data.qvel[dof:dof + 3]))
            break
    return {"success": bool(inside_xy and height_ok and speed < 0.05),
            "object": object_body, "object_center_world": position.tolist(),
            "inside_basket_xy": inside_xy, "height_in_basket": height_ok,
            "object_speed_m_s": speed, "basket_floor_z": float(floor_top),
            "simulation_time_s": float(data.time)}


if __name__ == "__main__":
    raise SystemExit(main())
