"""Custom-position GUI lifecycle tests; fake windows and no SAM inference."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/validate_positions.py"


@pytest.fixture
def positions():
    spec = importlib.util.spec_from_file_location("position_validation_gui_tests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_realtime_clock_resets_after_inference_pause(monkeypatch, positions):
    now, sleeps = [100.], []
    monkeypatch.setattr(positions.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(positions.time, "sleep", sleeps.append)
    data = SimpleNamespace(time=10.)
    with positions.CaseViewer(None, data, realtime=True) as display:
        data.time = 10.05
        display.on_step()
        assert sleeps[-1] == .02
        now[0] = 400.  # Image inference paused simulated time for 300 seconds.
        display.reset_clock()
        data.time += .002
        display.on_step()
        assert sleeps[-1] == pytest.approx(.002)


def test_gui_sync_is_throttled_and_close_stops_motion_and_releases_window(monkeypatch, positions):
    import mujoco.viewer
    viewer = SimpleNamespace(cam=SimpleNamespace(lookat=np.zeros(3)), running=True, syncs=0, closed=False)
    def sync(): viewer.syncs += 1
    viewer.sync = sync
    viewer.is_running = lambda: viewer.running
    viewer.close = lambda: setattr(viewer, "closed", True)
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *args: viewer)
    data = SimpleNamespace(time=0.)
    with positions.CaseViewer(None, data, viewer=True) as display:
        for value in [.002, .004, .006]:
            data.time = value
            display.on_step()
        assert viewer.syncs == 2  # Initial frame and first physics callback.
        data.time = .04
        display.on_step()
        assert viewer.syncs == 3
        viewer.running = False
        with pytest.raises(RuntimeError, match="viewer closed"):
            display.on_step()
        assert display.cancelled
    assert viewer.closed


def test_keep_open_requires_a_viewer_before_creating_outputs(positions, tmp_path):
    with pytest.raises(SystemExit) as error:
        positions.main(["--backend", "color", "--keep-open", "--output", str(tmp_path)])
    assert error.value.code == 2
    assert not (tmp_path / "metadata.json").exists()


@pytest.mark.parametrize("gui", [False, True])
def test_custom_position_runs_and_saves_results_before_keep_open(monkeypatch, positions, tmp_path, gui):
    import mujoco.viewer
    handles = []
    result_path = tmp_path / "custom_00/result.json"
    class FakeWindow:
        def __init__(self, model, data):
            self.cam = SimpleNamespace(lookat=np.zeros(3))
            self.closed = False
            self.syncs = self.final_checks = 0
            adr = model.jnt_qposadr[model.joint("cube_joint").id]
            self.initial_xyz = data.qpos[adr:adr+3].copy()
        def sync(self): self.syncs += 1
        def is_running(self):
            if result_path.exists():
                self.final_checks += 1
                # Close after displaying the saved final state once.
                return self.final_checks < 2
            return True
        def close(self): self.closed = True
    def launch(model, data):
        handles.append(FakeWindow(model, data))
        return handles[-1]
    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    monkeypatch.setattr(positions.time, "sleep", lambda seconds: None)
    # The existing diagnostic segmenter tests GUI/control plumbing without SAM.
    argv = ["--backend", "color", "--cube-xyz", "0.18", "-0.18", "0.0205",
            "--output", str(tmp_path), "--gl", "egl"]
    if gui: argv += ["--viewer", "--realtime", "--keep-open"]
    assert positions.main(argv) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert summary["total"] == summary["successes"] == 1
    assert json.loads(result_path.read_text())["xyz"] == [.18, -.18, .0205]
    assert metadata["viewer"] == gui
    assert (tmp_path / "summary.csv").exists()
    if gui:
        assert len(handles) == 1 and handles[0].closed and handles[0].syncs > 2
        assert handles[0].final_checks == 2
        np.testing.assert_allclose(handles[0].initial_xyz, [.18, -.18, .0205])
    else:
        assert handles == []


def test_closed_window_saves_failure_and_cancels_remaining_positions(monkeypatch, positions, tmp_path):
    import mujoco.viewer
    window = SimpleNamespace(cam=SimpleNamespace(lookat=np.zeros(3)), closed=False,
                             sync=lambda: None, is_running=lambda: False)
    window.close = lambda: setattr(window, "closed", True)
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *args: window)
    assert positions.main(["--backend", "color", "--viewer", "--gl", "egl",
                           "--cube-xyz", ".45", "-.18", ".0205",
                           "--cube-xyz", ".42", "-.22", ".0205", "--output", str(tmp_path)]) == 2
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["total"] == 1 and summary["planned"] == 2
    assert summary["results"][0]["failure_category"] == "viewer_closed"
    assert not (tmp_path / "custom_01").exists()
    assert window.closed
