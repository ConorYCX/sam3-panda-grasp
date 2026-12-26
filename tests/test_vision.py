"""RGB-D geometry and the SAM 3 text-only contract, without model downloads."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from panda_pick_place.camera import CameraCalibration, RGBDFrame
from panda_pick_place.cli import main, parser, resolve_checkpoint
from panda_pick_place.vision import (
    ColorSegmenter, PerceptionError, SAMSegmenter, build_segmenter,
    locate_targets, segmentation_overlay,
)


def synthetic_scene():
    rgb = np.full((120, 160, 3), 100, dtype=np.uint8)
    depth = np.full((120, 160), 1.35)
    rgb[80:92, 65:77] = [20, 40, 200]
    depth[80:92, 65:77] = 1.31
    rgb[25:56, 95:131] = [230, 110, 20]
    depth[25:56, 95:131] = 1.25
    depth[30:51, 100:126] = 1.335
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.4, 0, 1.35]
    K = np.array([[100., 0, 79.5], [0, 100., 59.5], [0, 0, 1.]])
    return RGBDFrame(rgb, depth), CameraCalibration(160, 120, K, T)


def test_cube_top_and_basket_floor_correct_perspective_center():
    frame, calibration = synthetic_scene()
    result = locate_targets(frame, calibration, ColorSegmenter())
    expected_cube = calibration.backproject([70.5, 85.5], 1.31)
    expected_rim = calibration.backproject([112.5, 40.], 1.25)
    np.testing.assert_allclose(result.coor1, expected_cube, atol=1e-12)
    np.testing.assert_allclose(result.coor2, [*expected_rim[:2], .015], atol=1e-12)
    wrong_center = calibration.backproject([112.5, 40.], 1.335)
    assert np.linalg.norm(wrong_center[:2] - result.coor2[:2]) > .02


def test_occluded_basket_floor_is_rejected():
    frame, calibration = synthetic_scene()
    frame.depth[38:40, 109:116] = .6
    with pytest.raises(PerceptionError, match="occluded"):
        locate_targets(frame, calibration, ColorSegmenter())


def test_sam_requires_text_and_never_falls_back_to_color(tmp_path):
    with pytest.raises(ValueError, match="--prompt"):
        build_segmenter("sam")
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        build_segmenter("sam", tmp_path / "missing.pt", prompt="cube")
    assert isinstance(build_segmenter("color"), ColorSegmenter)


def test_sam1_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "sam_vit_b_01ec64.pth"
    checkpoint.touch()
    with pytest.raises(ValueError, match="SAM 1"):
        SAMSegmenter(checkpoint, prompt="cube")


def test_sam3_reports_unsupported_python_before_model_import(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10))
    with pytest.raises(RuntimeError, match="Python 3.12"):
        SAMSegmenter(prompt="cube")


class FakeProcessor:
    """Implements only the upstream text API; geometric prompting is unavailable."""
    def __init__(self, scores=(.9,), empty_for=None):
        self.scores = scores
        self.empty_for = empty_for
        self.queries = []
        self.images = 0
        self.resets = 0

    def set_image(self, image):
        assert isinstance(image, Image.Image)
        assert image.mode == "RGB"
        self.shape = (image.height, image.width)
        self.images += 1
        return {"backbone_out": {}}

    def reset_all_prompts(self, state):
        assert "backbone_out" in state
        state.pop("geometric_prompt", None)
        state.pop("masks", None)
        self.resets += 1

    def set_text_prompt(self, *, state, prompt):
        assert "geometric_prompt" not in state
        self.queries.append(prompt)
        count = 0 if prompt == self.empty_for else len(self.scores)
        masks = np.zeros((count, 1, *self.shape), dtype=bool)
        if count:
            if prompt == "small blue cube":
                masks[:, 0, 80:92, 65:77] = True
            else:
                masks[:, 0, 25:56, 95:131] = True
        state["geometric_prompt"] = "upstream empty placeholder"
        state["masks"] = masks
        state["scores"] = np.array(self.scores[:count])
        return state


def fake_segmenter(monkeypatch, **kwargs):
    fake_torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda **kw: nullcontext())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    segmenter = object.__new__(SAMSegmenter)
    segmenter.processor = FakeProcessor(**kwargs)
    segmenter.device = SimpleNamespace(type="cuda")
    segmenter._dtype = object()
    segmenter.text_prompts = {"cube": "small blue cube", "basket": "orange basket"}
    segmenter.confidence_threshold = .5
    return segmenter


def test_text_queries_only_and_rgbd_geometry(monkeypatch):
    import panda_pick_place.vision as vision
    frame, calibration = synthetic_scene()
    reference = locate_targets(frame, calibration, ColorSegmenter())
    # Even on a grayscale image, no color prompt or point computation may run.
    frame.rgb[:] = 100
    def forbidden(*args, **kwargs):
        raise AssertionError("SAM 3 called a color/point helper")
    monkeypatch.setattr(vision, "color_prompts", forbidden)
    monkeypatch.setattr(vision, "_point_on_mask", forbidden)
    segmenter = fake_segmenter(monkeypatch)
    result = locate_targets(frame, calibration, segmenter)
    np.testing.assert_allclose(result.coor1, reference.coor1)
    np.testing.assert_allclose(result.coor2, reference.coor2)
    assert segmenter.processor.images == 1
    assert segmenter.processor.resets == 2
    assert segmenter.processor.queries == ["small blue cube", "orange basket"]
    report = result.as_dict()["segmentation"]
    assert report["cube"]["backend"] == "sam3"
    assert report["cube"]["prompt_text"] == "small blue cube"
    assert "prompt_uv" not in report["cube"]
    assert segmentation_overlay(frame.rgb, result.segments).shape == frame.rgb.shape


def test_no_text_match_is_reported_without_color_fallback(monkeypatch):
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, empty_for="small blue cube")
    with pytest.raises(PerceptionError, match="small blue cube"):
        segmenter.segment(frame.rgb)


def test_per_call_prompts_override_the_configured_query(monkeypatch):
    """--grasp-sequence asks for a different body per call, weights untouched."""
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch)
    segments = segmenter.segment(frame.rgb, names=("cube",), prompts={"cube": "red object"})
    assert segmenter.processor.queries == ["red object"]
    assert segments["cube"].prompt == "red object"
    # The configured default survives a per-call override.
    assert segmenter.text_prompts["cube"] == "small blue cube"
    with pytest.raises(ValueError, match="Unknown segmentation role"):
        segmenter.segment(frame.rgb, prompts={"vase": "red object"})


def test_highest_confidence_instance_is_selected(monkeypatch):
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, scores=(.55, .95, .8))
    assert segmenter.segment(frame.rgb)["cube"].score == .95


def test_low_confidence_or_tiny_masks_are_rejected(monkeypatch):
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, scores=(.2,))
    with pytest.raises(PerceptionError, match="no valid cube"):
        segmenter.segment(frame.rgb)
    output = {"masks": np.ones((1, 1, 2, 2)), "scores": np.array([.95])}
    with pytest.raises(PerceptionError, match="no valid cube"):
        segmenter._select_mask(output, (2, 2), "cube")


def test_cli_accepts_manual_text_and_rejects_missing_prompt(tmp_path, capsys):
    args = parser().parse_args(["--backend", "sam", "--prompt", "blue cube",
                               "--basket-prompt", "orange basket", "--viewer",
                               "--realtime", "--keep-open", "--output", str(tmp_path)])
    assert args.prompt == "blue cube"
    assert args.basket_prompt == "orange basket"
    assert args.checkpoint is None
    with pytest.raises(SystemExit) as error:
        main(["--backend", "sam", "--output", str(tmp_path)])
    assert error.value.code == 2
    assert "requires --prompt" in capsys.readouterr().err
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("threshold", ["0", "1", "nan"])
def test_cli_rejects_invalid_threshold(threshold, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--prompt", "cube", "--sam-threshold", threshold])
    assert error.value.code == 2
    assert "--sam-threshold" in capsys.readouterr().err


@pytest.mark.parametrize('local_checkpoint', [None, 'sam3.pt', 'sam3.safetensors'])
def test_constructor_uses_official_text_model_api(monkeypatch, tmp_path, local_checkpoint):
    from unittest.mock import Mock
    import types
    monkeypatch.setattr(sys, 'version_info', (3, 12, 0))
    device = SimpleNamespace(type='cuda', index=0)
    fake_cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                                synchronize=Mock(), get_device_name=lambda d: 'test GPU',
                                is_bf16_supported=lambda: True, device=lambda d: nullcontext())
    fake_torch = SimpleNamespace(__version__='2.7.1+cu128', cuda=fake_cuda,
                                 device=lambda *args: device, zeros=Mock(),
                                 bfloat16='bf16', float16='fp16')
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    model.modules.return_value = []
    builder = Mock(return_value=model)
    processor_factory = Mock()
    modules = {
        'torch': fake_torch,
        'sam3': types.ModuleType('sam3'),
        'sam3.model': types.ModuleType('sam3.model'),
        'sam3.model_builder': types.ModuleType('sam3.model_builder'),
        'sam3.model.sam3_image_processor': types.ModuleType('sam3.model.sam3_image_processor'),
    }
    modules['sam3.model_builder'].build_sam3_image_model = builder
    modules['sam3.model.sam3_image_processor'].Sam3Processor = processor_factory
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    checkpoint = tmp_path / local_checkpoint if local_checkpoint else None
    if checkpoint: checkpoint.touch()
    safe_loader = Mock()
    monkeypatch.setattr(SAMSegmenter, '_load_safetensors', safe_loader)
    segmenter = SAMSegmenter(checkpoint, prompt='  blue cube  ', basket_prompt='orange basket')
    assert segmenter.text_prompts == {'cube': 'blue cube', 'basket': 'orange basket'}
    builder.assert_called_once_with(device='cpu', checkpoint_path=str(checkpoint)
                                    if checkpoint and checkpoint.suffix != '.safetensors' else None,
                                    load_from_HF=checkpoint is None, enable_inst_interactivity=False)
    fake_torch.zeros.assert_called_once_with(1, device=device)
    processor_factory.assert_called_once_with(model, device=str(device), confidence_threshold=.5)
    model.eval.assert_called_once()
    model.to.assert_called_once_with(device)
    model.bfloat16.assert_called_once_with()
    if checkpoint and checkpoint.suffix == '.safetensors':
        safe_loader.assert_called_once_with(model, checkpoint)
    else:
        safe_loader.assert_not_called()


def test_bfloat16_scores_are_converted_before_numpy():
    torch = pytest.importorskip('torch')
    scores = SAMSegmenter._numpy(torch.tensor([.75], dtype=torch.bfloat16))
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(scores, [.75])
    masks = SAMSegmenter._numpy(torch.tensor([True, False]))
    assert masks.dtype == np.bool_


@pytest.mark.parametrize('dtype_name', ['float16', 'bfloat16'])
def test_precision_conversion_preserves_complex_rotary_frequencies(dtype_name):
    torch = pytest.importorskip('torch')
    model = torch.nn.Linear(2, 2)
    frequencies = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64)
    model.register_buffer('freqs_cis', frequencies.clone())
    model.add_module('norm', torch.nn.LayerNorm(2))
    dtype = getattr(torch, dtype_name)
    result = SAMSegmenter._prepare_model(model, torch.device('cpu'), dtype)
    assert result.weight.dtype == dtype
    assert result.norm.weight.dtype == torch.float32
    assert result.freqs_cis.dtype == torch.complex64
    torch.testing.assert_close(result.freqs_cis, frequencies)
    assert not result.training


@pytest.mark.parametrize('relative', ['sam3.pt', 'sam3.safetensors', 'sam3-mirror/sam3.safetensors'])
def test_checkpoint_auto_discovery_including_native_mirror(monkeypatch, tmp_path, relative):
    import panda_pick_place.cli as cli
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    checkpoint = tmp_path / 'checkpoints' / relative
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    assert resolve_checkpoint(None) == checkpoint
    assert resolve_checkpoint(checkpoint.parent) == checkpoint


def test_checkpoint_resolution_prioritizes_explicit_path_and_never_downloads_for_bad_directory(monkeypatch, tmp_path):
    import panda_pick_place.cli as cli
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    assert resolve_checkpoint(None) is None
    missing_file = tmp_path / 'missing.pt'
    assert resolve_checkpoint(missing_file) == missing_file
    with pytest.raises(FileNotFoundError, match='No sam3.pt'):
        resolve_checkpoint(tmp_path)
    local = tmp_path / 'checkpoints/sam3.pt'
    local.parent.mkdir()
    local.touch()
    mirror = tmp_path / 'checkpoints/sam3-mirror/sam3.safetensors'
    mirror.parent.mkdir()
    mirror.touch()
    assert resolve_checkpoint(None) == local
    assert resolve_checkpoint(mirror.parent) == mirror


@pytest.mark.parametrize('explicit', [False, True])
def test_cli_reuses_local_checkpoint_and_honors_override(monkeypatch, tmp_path, explicit):
    import panda_pick_place.cli as cli
    import panda_pick_place.vision as vision
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    local = tmp_path / 'checkpoints/sam3.pt'
    local.parent.mkdir()
    local.touch()
    scene = tmp_path / 'assets/scene.xml'
    scene.parent.mkdir()
    scene.touch()
    captured = {}
    def intercept(**kwargs):
        captured.update(kwargs)
        raise RuntimeError('stop before model loading')
    monkeypatch.setattr(vision, 'build_segmenter', intercept)
    argv = ['--prompt', 'blue cube']
    custom = tmp_path / 'another/sam3.pt'
    if explicit: argv += ['--checkpoint', str(custom)]
    with pytest.raises(RuntimeError, match='stop before model loading'):
        cli.run(cli.parser().parse_args(argv))
    assert captured['checkpoint'] == (custom if explicit else local)


def fake_safetensors_loader(monkeypatch, tensors):
    from unittest.mock import Mock
    import types
    package = types.ModuleType('safetensors')
    module = types.ModuleType('safetensors.torch')
    module.load_file = Mock(return_value=tensors)
    monkeypatch.setitem(sys.modules, 'safetensors', package)
    monkeypatch.setitem(sys.modules, 'safetensors.torch', module)
    return module.load_file


def test_native_safetensors_loads_detector_without_tracker_or_conversion(monkeypatch, tmp_path):
    from unittest.mock import Mock
    tensor = object()
    loader = fake_safetensors_loader(monkeypatch, {'detector.backbone.weight': tensor,
                                                  'tracker.backbone.weight': object()})
    model = Mock()
    model.load_state_dict.return_value = SimpleNamespace(missing_keys=[], unexpected_keys=[])
    path = tmp_path / 'sam3.safetensors'
    SAMSegmenter._load_safetensors(model, path)
    loader.assert_called_once_with(str(path), device='cpu')
    model.load_state_dict.assert_called_once_with({'backbone.weight': tensor}, strict=False)
    assert not list(tmp_path.iterdir())


def test_transformers_safetensors_is_rejected(monkeypatch, tmp_path):
    from unittest.mock import Mock
    fake_safetensors_loader(monkeypatch, {'detector_model.backbone.weight': object()})
    model = Mock()
    with pytest.raises(ValueError, match='detector_model'):
        SAMSegmenter._load_safetensors(model, tmp_path / 'model.safetensors')
    model.load_state_dict.assert_not_called()


def test_incomplete_safetensors_cannot_leave_random_model_parameters(monkeypatch, tmp_path):
    from unittest.mock import Mock
    fake_safetensors_loader(monkeypatch, {'detector.backbone.weight': object()})
    model = Mock()
    model.load_state_dict.return_value = SimpleNamespace(missing_keys=['decoder.weight'], unexpected_keys=[])
    with pytest.raises(ValueError, match='decoder.weight'):
        SAMSegmenter._load_safetensors(model, tmp_path / 'sam3.safetensors')
