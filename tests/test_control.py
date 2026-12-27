"""Real contact regressions, including a changed object/target arrangement."""
from pathlib import Path

import mujoco
import numpy as np
import pytest

from panda_pick_place.cli import evaluate_success, grasp_sequence_targets
from panda_pick_place.control import (DOWNWARD, PandaController, pick_and_place,
                                      return_home, transfer_reachable)


SCENE = Path(__file__).resolve().parents[1] / "assets/scene.xml"


@pytest.mark.parametrize("cube_xy,basket_xy", [([.45, -.18], [.45, .20]),
                                               ([.42, -.22], [.48, .18]),
                                               ([.18, -.18], [.45, .20]),
                                               ([.18, 0.], [.45, .20]),
                                               ([.18, .12], [.45, .20]),
                                               ([.25, 0.], [.45, .20]),
                                               ([.2043836, .0087016], [.45, .20])])
def test_physical_pick_place(cube_xy, basket_xy):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    cube_qpos = model.jnt_qposadr[model.joint("cube_joint").id]
    data.qpos[cube_qpos:cube_qpos + 2] = cube_xy
    model.body_pos[model.body("basket").id, :2] = basket_xy
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    controller.hold(.5)
    heights = {}

    def checkpoint(stage):
        heights[stage] = data.body("blue_cube").xpos[2]

    result = pick_and_place(controller, np.array([*cube_xy, .04]),
                            np.array([*basket_xy, .015]), on_stage=checkpoint)
    assert len(result["grasp_contacts"]) == 2
    assert heights["lift"] > .20
    assert evaluate_success(model, data)["success"]
    assert max(item["position_error_m"] for item in result["motions"]) < .004


def test_grasp_sequence_targets_splits_body_from_prompt():
    """--grasp-sequence entries are checked against the scene's body names."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    assert grasp_sequence_targets(["object_a:red object",
                                   "object_b:green object on the right"], model) == [
        ("object_a", "red object"), ("object_b", "green object on the right")]
    for entry, message in ((["object_a"], "BODY:PROMPT"),
                           (["nope:red"], "unknown MuJoCo body"),
                           (["object_a:x", "object_a:y"], "twice")):
        with pytest.raises(ValueError, match=message):
            grasp_sequence_targets(entry, model)


def test_transfer_reachable_starts_from_the_grasp_solution():
    """The basket waypoint is chained off the grasp solve, not solved alone."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    pose = np.eye(4)
    pose[:3, :3] = DOWNWARD
    pose[:3, 3] = [.50, -.33, .03]
    qpos = data.qpos.copy()
    assert transfer_reachable(controller, pose, np.array([.45, .20]))
    assert not transfer_reachable(controller, pose, np.array([3., .20]))
    np.testing.assert_array_equal(data.qpos, qpos)


def test_return_home_lifts_first_and_leaves_props_alone():
    """The arm walks back to the keyframe pose in simulated time, props untouched."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    home = controller.tcp_position().copy()
    controller.move(np.array([.45, .20, .22]), 1.0, "transfer")
    cube_qpos = model.jnt_qposadr[model.joint("cube_joint").id]
    prop_before = data.qpos[cube_qpos:cube_qpos + 7].copy()
    controller.results.clear()
    started = data.time

    return_home(controller)

    stages = [result.stage for result in controller.results]
    assert stages == ["lift_clear", "return_home"]
    assert controller.results[0].target[2] > .22  # 先向上，再横移回起点
    assert np.linalg.norm(controller.tcp_position() - home) < .02
    assert data.time - started > 1.5
    np.testing.assert_allclose(data.qpos[cube_qpos:cube_qpos + 7], prop_before, atol=1e-9)


def test_unreachable_ik_does_not_change_live_state():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    qpos = data.qpos.copy()
    with pytest.raises(RuntimeError, match="IK failed"):
        controller.solve_ik(np.array([3., 0., .2]))
    np.testing.assert_array_equal(data.qpos, qpos)
    assert data.time == 0


def test_intermediate_ik_failure_does_not_start_motion(monkeypatch):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = PandaController(model, data)
    original = controller.solve_ik
    qpos, ctrl = data.qpos.copy(), data.ctrl.copy()
    calls = 0

    def fail_in_middle(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("IK failed at intermediate pose")
        return original(*args, **kwargs)

    monkeypatch.setattr(controller, "solve_ik", fail_in_middle)
    with pytest.raises(RuntimeError, match="intermediate pose"):
        controller.move(np.array([.45, -.18, .28]), 2., "approach")
    np.testing.assert_array_equal(data.qpos, qpos)
    np.testing.assert_array_equal(data.ctrl, ctrl)
    assert data.time == 0
