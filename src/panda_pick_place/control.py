"""Jacobian IK and smooth position control; the object moves only by contact."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np


DOWNWARD = np.diag([1.0, -1.0, -1.0])
# Height the body is carried at on its way to the basket. The planner re-checks
# reachability there, so the two must agree.
TRANSFER_Z = .22
# Open finger pad offsets from the tcp, used to keep the lower jaw off the table.
JAW_REACH = .046
TABLE_CLEARANCE = .006


@dataclass
class MotionResult:
    stage: str
    target: list[float]
    position_error_m: float


class PandaController:
    """Targets are expressed in link0 coordinates, in metres."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 on_step: Callable[[], None] | None = None):
        self.model, self.data, self.on_step = model, data, on_step
        self.joints = np.array([model.joint(f"joint{i}").id for i in range(1, 8)])
        self.qadr = model.jnt_qposadr[self.joints]
        self.dadr = model.jnt_dofadr[self.joints]
        self.actuators = np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self.gripper = model.actuator("actuator8").id
        self.tcp = model.site("tcp").id
        self.base = model.body("link0").id
        self.ik_data = mujoco.MjData(model)
        self.ik_data.qpos[:] = data.qpos
        self.limits = model.jnt_range[self.joints]
        self.results: list[MotionResult] = []
        self.data.ctrl[self.actuators] = data.qpos[self.qadr]
        self.data.ctrl[self.gripper] = 255.0

    def base_to_world(self, point: np.ndarray) -> np.ndarray:
        return self.data.xpos[self.base] + self.data.xmat[self.base].reshape(3, 3) @ point

    def tcp_position(self) -> np.ndarray:
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return rotation.T @ (self.data.site_xpos[self.tcp] - self.data.xpos[self.base])

    def tcp_rotation(self) -> np.ndarray:
        """Current tcp orientation expressed in the link0 frame."""
        rotation = self.data.xmat[self.base].reshape(3, 3)
        return rotation.T @ self.data.site_xmat[self.tcp].reshape(3, 3)

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            # Gravity/Coriolis compensation applies only to arm joints.
            self.data.qfrc_applied[self.dadr] = self.data.qfrc_bias[self.dadr]
            mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all():
                raise RuntimeError("Non-finite simulation state")
            if self.on_step is not None:
                self.on_step()

    def hold(self, seconds: float) -> None:
        self.step(round(seconds / self.model.opt.timestep))

    def solve_ik(self, position: np.ndarray, rotation: np.ndarray = DOWNWARD,
                 seed: np.ndarray | None = None) -> np.ndarray:
        """Damped least squares with joint limits and full orientation error."""
        d, m = self.ik_data, self.model
        d.qpos[:] = self.data.qpos
        if seed is not None:
            d.qpos[self.qadr] = seed
        target_p = self.base_to_world(np.asarray(position, dtype=float))
        target_r = self.data.xmat[self.base].reshape(3, 3) @ rotation
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        quat, rotvec = np.empty(4), np.empty(3)
        for _ in range(350):
            mujoco.mj_forward(m, d)
            ep = target_p - d.site_xpos[self.tcp]
            delta_r = target_r @ d.site_xmat[self.tcp].reshape(3, 3).T
            mujoco.mju_mat2Quat(quat, delta_r.ravel())
            if quat[0] < 0:
                quat *= -1
            mujoco.mju_quat2Vel(rotvec, quat, 1.0)
            if np.linalg.norm(ep) < 0.00015 and np.linalg.norm(rotvec) < 0.001:
                return d.qpos[self.qadr].copy()
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.dadr], 0.4 * jr[:, self.dadr]])
            error = np.concatenate([ep, 0.4 * rotvec])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.002**2 * np.eye(6), error)
            dq *= min(1.0, 0.12 / max(np.max(np.abs(dq)), 1e-9))
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + dq,
                                       self.limits[:, 0] + .002, self.limits[:, 1] - .002)
        # Accept a pose the solver has effectively reached. The pad clearance is
        # 3.5 mm, so 2 mm and 12 mrad are far below what the gripper can resolve
        # (12 mrad tilts the tcp by 0.7 deg). Tightening the angular bound to
        # 0.001 rad would reject reachable waypoints that still carry 0.0030-0.0071 rad
        # residual orientation error after the full 350 iterations,
        # at the start of the way down into the basket. Genuinely unreachable
        # poses land an order of magnitude higher (0.09 rad for a candidate yaw
        # the wrist cannot hold over the basket), so 12 mrad still separates them.
        if np.linalg.norm(ep) < 0.002 and np.linalg.norm(rotvec) < 0.012:
            return d.qpos[self.qadr].copy()
        raise RuntimeError(f"IK failed at {position}: position error {np.linalg.norm(ep):.4f} m, "
                           f"orientation error {np.linalg.norm(rotvec):.4f} rad")

    def move(self, target: np.ndarray, duration: float, stage: str,
             tolerance: float = .015, rotation: np.ndarray = DOWNWARD) -> MotionResult:
        target = np.asarray(target, dtype=float)
        start = self.tcp_position()
        base_r = self.data.xmat[self.base].reshape(3, 3)
        start_r = base_r.T @ self.data.site_xmat[self.tcp].reshape(3, 3)
        start_q, end_q = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(start_q, start_r.ravel())
        mujoco.mju_mat2Quat(end_q, rotation.ravel())
        if start_q @ end_q < 0:
            end_q *= -1
        angle = np.arccos(np.clip(start_q @ end_q, -1., 1.))
        seed = self.data.qpos[self.qadr].copy()
        # Check reachability before advancing the simulation.
        self.solve_ik(target, rotation, seed=seed)
        steps_per_update = max(1, round(.02 / self.model.opt.timestep))
        updates = max(1, round(duration / (steps_per_update * self.model.opt.timestep)))
        planned: list[np.ndarray] = []
        for i in range(1, updates + 1):
            t = i / updates
            blend = 10 * t**3 - 15 * t**4 + 6 * t**5
            desired = start + blend * (target - start)
            if angle < 1e-5:
                quat = (1 - blend) * start_q + blend * end_q
            else:
                quat = (np.sin((1 - blend) * angle) * start_q + np.sin(blend * angle) * end_q) / np.sin(angle)
            quat /= np.linalg.norm(quat)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, quat)
            seed = self.solve_ik(desired, rotation.reshape(3, 3), seed=seed)
            planned.append(seed)
        # Validate the entire segment in isolated IK data before advancing
        # physics. An unreachable intermediate pose must not leave the robot
        # partway down a failed approach.
        for seed in planned:
            self.data.ctrl[self.actuators] = seed
            self.step(steps_per_update)
        self.hold(.25)
        error = float(np.linalg.norm(target - self.tcp_position()))
        result = MotionResult(stage, target.tolist(), error)
        self.results.append(result)
        print(f"[{stage}] TCP={self.tcp_position().round(4)}, error={error*1000:.2f} mm", flush=True)
        if error > tolerance:
            raise RuntimeError(f"{stage}: TCP tracking error {error:.4f} m exceeds {tolerance:.4f} m")
        return result

    def open(self) -> None:
        self.data.ctrl[self.gripper] = 255.0
        self.hold(.6)

    def close(self, width: float | None = None, squeeze: float = .0015) -> None:
        """Close the jaws, optionally stopping at a jaw gap instead of crushing.

        ``width`` limits the jaw gap; passing it avoids the full 100 N closing
        force that ejects an irregular convex body.
        """
        if width is None:
            self.data.ctrl[self.gripper] = 0.0
        else:
            finger = min(.04, max(0., .5 * (width - 2 * squeeze)))
            self.data.ctrl[self.gripper] = 255. * finger / .04
        self.hold(.8)

    def close_until_contact(self, object_body: str = "blue_cube", step: float = .002,
                            settle: float = .06, squeeze: float = .4) -> list[str]:
        """Sweep the jaws shut, then keep pressing once both pads touch.

        The gripper actuator is a ~50 N/m spring, so the holding force grows with
        how far the pads stay open. Stopping the servo *at* the contact gap leaves
        almost no force and the body slides out during the lift, so after the
        first two-pad contact the jaws are driven to full closure and held there
        (still only ~4 N, well below the 87 N arm limit).
        """
        travel = .04
        contacts = self.finger_contacts(object_body=object_body)
        while travel > 0 and len(contacts) < 2:
            travel = max(0., travel - step)
            self.data.ctrl[self.gripper] = 255. * travel / .04
            self.hold(settle)
            contacts = self.finger_contacts(object_body=object_body)
        if len(contacts) == 2:
            self.data.ctrl[self.gripper] = 0.0
            self.hold(squeeze)
            contacts = self.finger_contacts(object_body=object_body)
        return contacts

    def finger_contacts(self, object_body: str = "blue_cube") -> list[str]:
        """Contact diagnostics used to detect missed grasps, never to position them."""
        body = self.model.body(object_body).id
        fingers = {self.model.body(name).id: name for name in ["left_finger", "right_finger"]}
        touching = set()
        for contact in self.data.contact:
            b1, b2 = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if b1 == body and b2 in fingers:
                touching.add(fingers[b2])
            if b2 == body and b1 in fingers:
                touching.add(fingers[b1])
        return sorted(touching)


def pick_and_place(controller: PandaController, coor1: np.ndarray, coor2: np.ndarray,
                   cube_size: float = .04, clearance_z: float = .28,
                   on_stage: Callable[[str], None] | None = None) -> dict:
    """Pick from top-surface Coor1; place above interior-floor Coor2."""
    c = controller
    coor1, coor2 = np.asarray(coor1), np.asarray(coor2)
    if not all(np.isfinite(p).all() and .15 < p[0] < .75 and abs(p[1]) < .45
               and -.02 < p[2] < .16 for p in [coor1, coor2]):
        raise ValueError("Detected target is outside the configured tabletop workspace")
    grasp = coor1 - np.array([0., 0., cube_size / 2])
    release = coor2 + np.array([0., 0., cube_size / 2 + .035])
    above_cube = np.array([grasp[0], grasp[1], clearance_z])
    above_basket = np.array([release[0], release[1], clearance_z])
    # Near the base, a vertical wrist has a disconnected reachable column.
    # Pitch the palm outward while retaining the cube-aligned closing axis.
    pitch = np.deg2rad(45. if np.linalg.norm(grasp[:2]) < .30 else 0.)
    cp, sp = np.cos(pitch), np.sin(pitch)
    grasp_rotation = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]]) @ DOWNWARD

    def stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    c.open()
    c.move(above_cube, 2.0, "approach", rotation=grasp_rotation)
    c.move(grasp, 2.0, "descend", rotation=grasp_rotation)
    c.close()
    contacts = c.finger_contacts()
    if len(contacts) != 2:
        raise RuntimeError(f"Grasp failed: expected both finger contacts, got {contacts}")
    stage("grasp")
    c.move(above_cube, 2.0, "lift", rotation=grasp_rotation)
    if len(c.finger_contacts()) != 2:
        raise RuntimeError("Cube slipped during lift")
    stage("lift")
    c.move(above_basket, 2.8, "transfer")
    c.move(release, 2.0, "lower")
    c.open()
    stage("release")
    c.move(above_basket, 1.8, "retreat")
    c.hold(1.5)
    stage("finished")
    return {"grasp_contacts": contacts, "grasp_tcp_base": grasp.tolist(),
            "grasp_pitch_degrees": float(np.rad2deg(pitch)),
            "release_tcp_base": release.tolist(),
            "motions": [vars(result) for result in c.results]}


def valid_grasp_pose(controller: PandaController, pose_base_tcp: np.ndarray, *,
                     min_downward: float = .60, max_closing_vertical: float = .75,
                     z_limits: tuple[float, float] = (.008, .12),
                     xy_limits: tuple[float, float] = (.15, .75),
                     max_abs_y: float = .45) -> bool:
    """Return True when a 6-DOF tcp pose is geometrically sound and reachable.

    GraspGenX happily returns side grasps, but the Panda cannot execute them on
    a tabletop: the hand would drive into the table. Two orientation guards keep
    the search honest before the (expensive) IK attempt:

    * ``min_downward``: the approach axis (column 2) must point down by at least
      this fraction, i.e. the palm stays above the object.
    * ``max_closing_vertical``: the jaw axis (column 1 -- ``GRASP_TO_TCP`` maps
      the grasp frame's closing +X onto the hand's +Y) must stay horizontal
      enough that the lower finger clears the table while the jaws are open.
      The bound follows the geometry: the open pad sits ``JAW_REACH`` from the
      tcp, so it stays above the table while
      ``|jaw_z| <= (tcp_z - clearance) / JAW_REACH``. Testing column 0 with a
      constant bound used to let 40 deg-tilted jaws through, and the low finger
      then hit the table mid-approach.

    ``z_limits`` keeps the tcp above the table for the same reason: the pad is
    1.7 cm tall and sits level with the tcp, so its lower edge is 9 mm below the
    tcp and a grasp much lower than that drives the pad into the tabletop, where
    the jaws close on air (measured on a toppled 2 cm body: 12 attempts, every
    one reported "both finger contacts missing"). The floor is 8 mm rather than
    the pad's own 9 mm because a 1.76 cm plate sits its mid-body grasp at 8.8 mm:
    demanding 12 mm rejected every candidate for the flattest body in the set,
    and MuJoCo's soft contact absorbs the remaining 1 mm.
    """
    pose = np.asarray(pose_base_tcp, dtype=float)
    if pose.shape != (4, 4):
        raise ValueError("pose_base_tcp must be a 4x4 homogeneous matrix")
    position, rotation = pose[:3, 3], pose[:3, :3]
    if not np.isfinite(pose).all():
        return False
    if rotation[:, 2][2] > -min_downward:
        return False
    tilt_limit = min(max_closing_vertical, max(.15, (position[2] - TABLE_CLEARANCE) / JAW_REACH))
    if abs(rotation[:, 1][2]) > tilt_limit:
        return False
    if not z_limits[0] <= position[2] <= z_limits[1]:
        return False
    if not xy_limits[0] <= position[0] <= xy_limits[1] or abs(position[1]) > max_abs_y:
        return False
    try:
        controller.solve_ik(position, rotation)
        return True
    except RuntimeError:
        return False


def transfer_reachable(controller: PandaController, pose_base_tcp: np.ndarray,
                       basket_xy: np.ndarray, transfer_z: float = TRANSFER_Z) -> bool:
    """True when the wrist can also hold this grasp's yaw above the basket.

    ``solve_ik`` is seeded from the arm's current pose, so asking it once, from
    the home pose, says nothing about the state the transfer actually starts in.
    Chaining the two solves -- the grasp pose seeds the basket waypoint -- does.
    A candidate rejected here could only reach the basket by turning the wrist
    up to 90 deg with the body already in the jaws, and that turn twists the
    body out from between the pads half way across the table.
    """
    pose = np.asarray(pose_base_tcp, dtype=float)
    target = np.array([basket_xy[0], basket_xy[1], transfer_z])
    try:
        seed = controller.solve_ik(pose[:3, 3], pose[:3, :3])
        controller.solve_ik(target, pose[:3, :3], seed=seed)
    except RuntimeError:
        return False
    return True


def rewind_arm(controller: PandaController, keyframe: int = 0) -> None:
    """Restore the arm and jaws to a keyframe, leaving the free bodies alone.

    ``mj_resetDataKeyframe`` rewinds every qpos, including the six free-floating
    props. After a failed attempt that dropped or shoved the body, that made the
    body teleport back to its start pose on the very next frame -- which reads as
    the object climbing back into the jaws instead of staying where it fell. Only
    hinged/sliding joints (the 7 arm joints and the 2 fingers) are rewound here,
    so the caller can re-perceive and go and pick the body up where it actually
    is.

    The actuator targets are realigned because a keyframe restores qpos/qvel but
    not ``data.ctrl``; without that the arm keeps driving toward the pose of the
    failed attempt.
    """
    model, data = controller.model, controller.data
    key_qpos = np.asarray(model.key_qpos[keyframe], dtype=float)
    key_qvel = np.asarray(model.key_qvel[keyframe], dtype=float)
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) == 0:  # free joint: belongs to a prop
            continue
        qadr, dadr = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        data.qpos[qadr] = key_qpos[qadr]
        data.qvel[dadr] = key_qvel[dadr]
    mujoco.mj_forward(model, data)
    data.ctrl[controller.actuators] = data.qpos[controller.qadr]
    controller.open()


def over_basket(controller: PandaController, coor2: np.ndarray,
                object_body: str, radius: float = .09,
                ceiling: float = .15) -> bool:
    """True when the free body currently sits over the basket interior.

    ``ceiling`` bounds how far above the basket floor the body must be; raise it
    to also match a body that is still falling after the grasp was lost.
    """
    position = controller.data.xpos[controller.model.body(object_body).id]
    floor = float(np.asarray(coor2)[2])
    horizontal = float(np.linalg.norm(position[:2] - np.asarray(coor2)[:2]))
    return horizontal <= radius and floor - .02 <= float(position[2]) <= floor + ceiling


def grasp_and_place_with_pose(controller: PandaController, pose_base_tcp: np.ndarray,
                              coor2: np.ndarray, *, object_body: str,
                              approach_clearance: float = .12,
                              lift_clearance: float = .10, transfer_z: float = TRANSFER_Z,
                              place_clearance: float = .09,
                              speed_scale: float = 1.0,
                              on_stage: Callable[[str], None] | None = None) -> dict:
    """Execute a GraspGenX 6-DOF grasp, then drop the object into the basket.

    ``pose_base_tcp`` is a 4x4 homogeneous tcp-site pose in the link0 frame, as
    produced by ``vision.GraspCandidates``. The grasp frame's +Z axis is the
    approach direction, so the arm backs off along -Z for the pre-grasp and lift
    waypoints. The place target reuses the existing top-down basket motion.
    """
    c = controller
    pose = np.asarray(pose_base_tcp, dtype=float)
    if pose.shape != (4, 4):
        raise ValueError("pose_base_tcp must be a 4x4 homogeneous matrix")
    position, rotation = pose[:3, 3].copy(), pose[:3, :3].copy()
    approach = rotation[:, 2]
    pre_grasp = position - approach_clearance * approach
    lift = position - lift_clearance * approach
    above_basket = np.array([coor2[0], coor2[1], transfer_z])
    release = np.asarray(coor2, dtype=float) + np.array([0., 0., place_clearance])

    def stage(name: str) -> None:
        if on_stage:
            on_stage(name)

    def require_grasp(phase: str) -> None:
        """A released object must abort the attempt so the caller can retry."""
        if len(c.finger_contacts(object_body=object_body)) != 2:
            raise RuntimeError(f"Object slipped during {phase}")

    c.open()
    c.move(pre_grasp, 2.0 / speed_scale, "approach", rotation=rotation)
    c.move(position, 2.0 / speed_scale, "descend", rotation=rotation)
    # Sweep the jaws shut instead of driving them to full closure in one step.
    # ``close`` snaps to the 100 N servo limit, which can eject an irregular convex
    # body before the arm lifts it (the heuristic path also sweeps the jaws closed).
    # This presses to full closure only once both pads have found the body.
    contacts = c.close_until_contact(object_body=object_body)
    if len(contacts) != 2:
        raise RuntimeError(f"Grasp failed: expected both finger contacts, got {contacts}")
    stage("grasp")
    c.move(lift, 2.0 / speed_scale, "lift", rotation=rotation)
    require_grasp("lift")
    stage("lift")
    # The grasp pose is already verticalised (approach straight down, the
    # candidate's yaw kept), so the hand can normally enter the basket without
    # turning at all -- and the 18 cm interior does not care which way the jaws
    # point. Some candidate yaws nevertheless cannot hold a pose over the basket:
    # the wrist is asked for 0.5-0.8 rad it does not have, and the transfer is
    # rejected outright. Only then turn the wrist to the canonical yaw, and do it
    # here, in place, above the pick site: a body lost in the turn falls back on
    # the table next to where it started instead of 22 cm into the basket.
    try:
        c.move(above_basket, 2.6 / speed_scale, "transfer", rotation=rotation)
    except RuntimeError:
        # ``move`` checks the whole segment before advancing the simulation, so
        # nothing has moved yet: turn the wrist at the lift height and retry.
        c.move(lift, 1.6 / speed_scale, "align", rotation=DOWNWARD)
        require_grasp("align")
        rotation = DOWNWARD
        c.move(above_basket, 2.6 / speed_scale, "transfer", rotation=rotation)
    # The hand is now directly over the basket interior, so a body that comes
    # out of the jaws here falls into it. Only a body left outside the basket
    # footprint means the attempt really failed, and the vertical band is
    # widened because the body is still falling when the move completes.
    if len(c.finger_contacts(object_body=object_body)) != 2 and not over_basket(
            c, coor2, object_body, ceiling=transfer_z):
        raise RuntimeError("Object slipped during transfer outside the basket")
    stage("transfer")
    c.move(release, 2.0 / speed_scale, "lower", rotation=rotation)
    placed = len(c.finger_contacts(object_body=object_body)) == 2 or over_basket(c, coor2, object_body)
    if not placed:
        raise RuntimeError("Object slipped during lower outside the basket")
    c.open()
    stage("release")
    c.move(above_basket, 1.8, "retreat", rotation=rotation)
    c.hold(2.5)
    stage("finished")
    return {"grasp_tcp_base": position.tolist(), "grasp_rotation": rotation.tolist(),
            "grasp_contacts": contacts, "release_tcp_base": release.tolist(),
            "motions": [vars(result) for result in c.results]}


def return_home(controller: PandaController, keyframe: int = 0,
                clearance_z: float = TRANSFER_Z, duration: float = 2.0,
                on_stage: Callable[[str], None] | None = None) -> None:
    """Open the jaws, lift straight up, then travel back to the keyframe home pose.

    ``rewind_arm`` teleports the arm joints, which reads as the arm snapping back
    to its start pose within a single frame. This walks the same route in
    simulated time instead: the jaws open first so nothing stays gripped, the tcp
    rises straight up so the hand leaves the body or the basket rim without
    sweeping sideways, and only then does it cross the table to the home pose.
    Free joints are never reset, exactly as in ``rewind_arm``; the arm itself
    only moves through the physics step, so a body it brushes past is pushed
    rather than teleported.

    A segment the arm cannot reach falls back to ``rewind_arm``, so a run never
    dies on the way home. ``on_stage`` is called once with ``"home"`` when the
    arm is back, which is what the pipeline screenshots.
    """
    c = controller
    model, data = c.model, c.data
    key_qpos = np.asarray(model.key_qpos[keyframe], dtype=float)
    # Home tcp pose in the link0 frame, from forward kinematics on the scratch IK
    # data so the live simulation state stays untouched.
    scratch = c.ik_data
    scratch.qpos[:] = data.qpos
    scratch.qpos[c.qadr] = key_qpos[c.qadr]
    mujoco.mj_forward(model, scratch)
    base_r = scratch.xmat[c.base].reshape(3, 3)
    home_position = base_r.T @ (scratch.site_xpos[c.tcp] - scratch.xpos[c.base])
    home_rotation = base_r.T @ scratch.site_xmat[c.tcp].reshape(3, 3)

    if float(data.ctrl[c.gripper]) < 255.:
        c.open()
    current = c.tcp_position()
    if float(np.linalg.norm(current - home_position)) > .01:
        lift = current.copy()
        lift[2] = max(float(current[2]) + .04, clearance_z)
        try:
            c.move(lift, .6 * duration, "lift_clear", rotation=c.tcp_rotation())
        except RuntimeError as error:
            print(f"[return_home] lift skipped ({error})", flush=True)
        try:
            c.move(home_position, duration, "return_home", rotation=home_rotation)
        except RuntimeError as error:
            print(f"[return_home] smooth return failed ({error}); rewinding the arm",
                  flush=True)
            rewind_arm(c, keyframe)
    if on_stage:
        on_stage("home")
