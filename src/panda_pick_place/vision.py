"""SAM 3 text-only segmentation and RGB-D localization in the Panda base frame.

The SAM backend sends user-provided text directly to SAM 3. It never calls the
color baseline, generates point/box prompts, or reads simulator object poses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any, Protocol

import numpy as np

from .camera import CameraCalibration, RGBDFrame


class PerceptionError(RuntimeError):
    """No sufficiently supported target geometry was found in the image."""


@dataclass(frozen=True)
class Segmentation:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]  # inclusive xyxy bounds
    prompt: str | tuple[float, float]
    backend: str
    score: float = 1.0


@dataclass(frozen=True)
class TargetCoordinates:
    coor1: np.ndarray  # cube upper face center, in robot base coordinates
    coor2: np.ndarray  # basket inner floor center, in robot base coordinates
    segments: dict[str, Segmentation]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"Coor1": self.coor1.tolist(), "Coor2": self.coor2.tolist(),
                "frame": "robot_base", "units": "meters",
                "Coor1_definition": "cube upper-face center",
                "Coor2_definition": "basket inner-floor center",
                "diagnostics": self.diagnostics,
                "segmentation": {name: {"backend": segment.backend, "score": segment.score,
                                        "bbox_xyxy": list(segment.bbox),
                                        **({"prompt_text": segment.prompt} if isinstance(segment.prompt, str)
                                           else {"prompt_uv": list(segment.prompt)}),
                                        "mask_pixels": int(segment.mask.sum())}
                                 for name, segment in self.segments.items()}}


class Segmenter(Protocol):
    def segment(self, rgb: np.ndarray,
                names: tuple[str, ...] | None = None,
                prompts: dict[str, str] | None = None) -> dict[str, Segmentation]: ...


def _largest_component(binary: np.ndarray, min_pixels: int = 24) -> np.ndarray:
    """Keep the largest 4-connected region without an OpenCV dependency."""
    remaining = np.asarray(binary, dtype=bool).copy()
    height, width = remaining.shape
    best: list[tuple[int, int]] = []
    for v, u in zip(*np.nonzero(remaining)):
        if not remaining[v, u]:
            continue
        remaining[v, u] = False
        component = [(int(v), int(u))]
        cursor = 0
        while cursor < len(component):
            row, column = component[cursor]
            cursor += 1
            for nv, nu in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)):
                if 0 <= nv < height and 0 <= nu < width and remaining[nv, nu]:
                    remaining[nv, nu] = False
                    component.append((nv, nu))
        if len(component) > len(best):
            best = component
    if len(best) < min_pixels:
        raise PerceptionError(f"Color prompt has only {len(best)} connected pixels; expected >= {min_pixels}")
    result = np.zeros_like(remaining)
    rows, columns = np.asarray(best).T
    result[rows, columns] = True
    return result


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise PerceptionError("Empty segmentation mask")
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def _point_on_mask(mask: np.ndarray) -> tuple[float, float]:
    rows, columns = np.nonzero(mask)
    # The nearest foreground pixel remains a valid positive point even for a ring.
    distances = (rows - np.median(rows)) ** 2 + (columns - np.median(columns)) ** 2
    chosen = int(np.argmin(distances))
    return float(columns[chosen]), float(rows[chosen])


def color_prompts(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Find the configured blue cube and orange basket's color prompt regions."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB image")
    red, green, blue = np.moveaxis(image.astype(np.float32), -1, 0)
    # cube_blue 材质 (0.025,0.12,0.9) 是纯饱和蓝（红通道极低，blue/red≈38）；
    # 强门限 blue>9*red 保证 cube 掩码只包含高纯度蓝色区域，
    # 避免环境杂色或钢蓝物体混入后 _largest_component 选错连通域。
    cube = (blue > 60) & (blue > 9.0 * red) & (blue > 2.2 * green)
    basket = (red > 70) & (red > 1.25 * green) & (green > 1.20 * blue)
    prompts = {}
    for name, mask in (("cube", cube), ("basket", basket)):
        try:
            prompts[name] = _largest_component(mask)
        except PerceptionError as error:
            raise PerceptionError(f"Cannot find {name} color prompt: {error}") from error
    return prompts


class ColorSegmenter:
    """Explicit color-only smoke-test backend; never represented as SAM."""

    def segment(self, rgb: np.ndarray,
                names: tuple[str, ...] | None = None,
                prompts: dict[str, str] | None = None) -> dict[str, Segmentation]:
        # ``prompts`` is accepted for interface parity only: this backend has no
        # language query, it thresholds the two configured material colours.
        prompts = color_prompts(rgb)
        return {name: Segmentation(mask, _bbox(mask), _point_on_mask(mask), "color")
                for name, mask in prompts.items()
                if names is None or name in names}


class SAMSegmenter:
    """SAM 3 adapter: image + two text queries -> cube and basket masks.

    ``bbox`` in Segmentation is an output derived from a predicted mask. No
    geometric prompt is passed to SAM 3, and RGB color thresholds are never used.
    """

    def __init__(self, checkpoint: str | Path | None = None, *, prompt: str,
                 basket_prompt: str = "basket", device: str = "cuda",
                 confidence_threshold: float = 0.5) -> None:
        if not prompt.strip() or not basket_prompt.strip():
            raise ValueError("SAM 3 requires nonempty --prompt and --basket-prompt text")
        if not 0 < confidence_threshold < 1:
            raise ValueError("SAM 3 confidence threshold must be between 0 and 1")
        checkpoint_path = Path(checkpoint).expanduser() if checkpoint is not None else None
        if checkpoint_path is not None and not checkpoint_path.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint_path}")
        if checkpoint_path is not None and checkpoint_path.name.startswith("sam_vit_"):
            raise ValueError("SAM 1 sam_vit_* weights cannot be used by SAM 3; use sam3.pt")
        if sys.version_info < (3, 12):
            raise RuntimeError(
                f"SAM 3 requires Python 3.12+ (official supported environment); current Python: "
                f"{sys.executable}. Use a Python 3.12 conda environment and requirements.txt.")
        try:
            import torch
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as error:
            raise ImportError(
                f"SAM 3 import failed in {sys.executable}: {type(error).__name__}: {error}. "
                "Install requirements.txt in this Python 3.12+ environment."
            ) from error
        torch_version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
        if torch_version < (2, 7):
            raise RuntimeError("SAM 3 requires PyTorch >=2.7; install requirements.txt")
        try:
            torch_device = torch.device(device)
        except RuntimeError as error:
            raise ValueError(f"Invalid torch device: {device}") from error
        if torch_device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("SAM 3 text inference requires an available CUDA GPU in this project")
        self.device = torch.device("cuda", torch_device.index if torch_device.index is not None
                                   else torch.cuda.current_device())
        # Test a real kernel before allocating the model; CUDA availability alone
        # does not mean the installed wheel supports a new GPU architecture.
        try:
            torch.zeros(1, device=self.device).add_(1)
            torch.cuda.synchronize(self.device)
        except RuntimeError as error:
            raise RuntimeError(
                f"CUDA kernel check failed on {torch.cuda.get_device_name(self.device)}: {error}. "
                "RTX 50/sm_120 needs a CUDA 12.8 PyTorch build such as requirements.txt."
            ) from error
        self.text_prompts = {"cube": prompt.strip(), "basket": basket_prompt.strip()}
        self.confidence_threshold = confidence_threshold
        native_safetensors = checkpoint_path is not None and checkpoint_path.suffix == ".safetensors"
        try:
            with torch.cuda.device(self.device):
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                self.model = build_sam3_image_model(
                    device="cpu", checkpoint_path=str(checkpoint_path)
                    if checkpoint_path is not None and not native_safetensors else None,
                    load_from_HF=checkpoint_path is None, enable_inst_interactivity=False,
                )
                if native_safetensors:
                    self._load_safetensors(self.model, checkpoint_path)
            # Load on the host, then transfer directly at inference precision.
            # Avoid a full FP32 allocation on the GPU before casting.
            self.model = self._prepare_model(self.model, self.device, self._dtype)
            self.processor = Sam3Processor(self.model, device=str(self.device),
                                           confidence_threshold=confidence_threshold)
        except Exception as error:
            raise RuntimeError(
                f"SAM 3 initialization failed ({type(error).__name__}): {error}. "
                "For automatic weight download, obtain access to "
                "facebook/sam3 and authenticate with HF_TOKEN or hf auth login; alternatively "
                "pass --checkpoint /path/to/sam3.pt or a native SAM 3 .safetensors checkpoint."
            ) from error
        print(f"SAM 3 device: {self.device}; {torch.cuda.get_device_name(self.device)}; "
              f"torch {torch.__version__}", flush=True)
        print(f"SAM 3 text prompts: {self.text_prompts}", flush=True)

    @staticmethod
    def _prepare_model(model, device, dtype):
        import torch

        # Module.to(dtype=...) also casts complex RoPE buffers to real and loses
        # their imaginary part. half()/bfloat16() cast only floating tensors.
        if dtype == torch.bfloat16:
            model.bfloat16()
        else:
            model.half()
        # FP32 positional features enter residual paths in SAM 3. Keep norms
        # in FP32 so mixed precision also accepts those FP32 activations.
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm) or type(module).__name__ == "LayerNorm2d":
                module.float()
            # Upstream decoder.forward_ffn disables autocast and receives FP32
            # residuals. Its two projections must therefore retain FP32 too.
            if type(module).__name__ == "TransformerDecoderLayer":
                module.linear1.float()
                module.linear2.float()
        return model.to(device).eval()

    @staticmethod
    def _load_safetensors(model, checkpoint: Path) -> None:
        """Load native detector.* weights directly, without a second .pt copy.

        The official builder currently torch.loads checkpoint_path, so it cannot
        directly read safetensors despite some mirror model cards suggesting it.
        Transformers-format detector_model.* files use a different architecture.
        """
        from safetensors.torch import load_file

        tensors = load_file(str(checkpoint), device="cpu")
        detector = {key.removeprefix("detector."): value for key, value in tensors.items()
                    if key.startswith("detector.")}
        if not detector:
            raise ValueError(
                "Expected native SAM 3 safetensors keys starting with 'detector.'. "
                "Transformers-format 'detector_model.*' weights are not compatible with this builder."
            )
        incompatible = model.load_state_dict(detector, strict=False)
        if incompatible.missing_keys:
            raise ValueError(
                f"SAM 3 safetensors is missing {len(incompatible.missing_keys)} required model keys: "
                f"{incompatible.missing_keys[:5]}"
            )

    @staticmethod
    def _numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
            # CUDA autocast can produce bfloat16 scores, which NumPy cannot
            # represent directly. Preserve boolean masks and normalize floats.
            if value.is_floating_point():
                value = value.float()
            value = value.numpy()
        return np.asarray(value)

    def _select_mask(self, output: dict, shape: tuple[int, int], name: str,
                     text: str | None = None) -> Segmentation:
        masks = self._numpy(output["masks"])
        scores = self._numpy(output["scores"]).reshape(-1)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3 or masks.shape[1:] != shape or len(masks) != len(scores):
            raise PerceptionError(f"Unexpected SAM 3 output shapes: masks={masks.shape}, scores={scores.shape}")
        valid_instances = []
        for mask, score in zip(masks, scores):
            mask = mask > 0.5
            if np.isfinite(score) and score >= self.confidence_threshold and mask.sum() >= 24:
                valid_instances.append((float(score), mask))
        # A caller that overrides the query per call (--grasp-sequence asks one
        # prompt per prop) must not be reported against the configured default.
        if text is None:
            text = self.text_prompts[name]
        if not valid_instances:
            raise PerceptionError(
                f"SAM 3 found no valid {name} for text {text!r}; "
                "use a more specific object description or adjust --sam-threshold."
            )
        score, mask = max(valid_instances, key=lambda item: item[0])
        return Segmentation(mask.copy(), _bbox(mask), text, "sam3", score)

    def segment(self, rgb: np.ndarray,
                names: tuple[str, ...] | None = None,
                prompts: dict[str, str] | None = None) -> dict[str, Segmentation]:
        """Segment the configured roles, optionally under different wording.

        ``prompts`` replaces the query text for the named roles for this call
        only, which is how one process asks for several different props without
        rebuilding the segmenter (and its weights) per object.
        """
        from PIL import Image
        import torch

        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        texts = dict(self.text_prompts)
        if prompts:
            unknown = sorted(set(prompts) - set(texts))
            if unknown:
                raise ValueError(f"Unknown segmentation role(s) in prompts: {unknown}")
            texts.update({name: text.strip() for name, text in prompts.items()})
        segments = {}
        with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=self._dtype, enabled=self.device.type == "cuda"):
            # PIL preserves H/W correctly in the upstream SAM 3 processor.
            state = self.processor.set_image(Image.fromarray(rgb))
            for name, text in texts.items():
                if names is not None and name not in names:
                    continue
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(state=state, prompt=text)
                segments[name] = self._select_mask(output, rgb.shape[:2], name, text)
        return segments


def build_segmenter(backend: str = "sam", checkpoint: str | Path | None = None,
                    device: str = "cuda", *, prompt: str | None = None,
                    basket_prompt: str = "basket", confidence_threshold: float = 0.5) -> Segmenter:
    if backend == "color":
        return ColorSegmenter()
    if backend != "sam":
        raise ValueError("backend must be 'sam' or 'color'")
    if prompt is None or not prompt.strip():
        raise ValueError("--backend sam uses SAM 3 and requires --prompt, e.g. --prompt 'blue cube'")
    return SAMSegmenter(checkpoint, prompt=prompt, basket_prompt=basket_prompt, device=device,
                        confidence_threshold=confidence_threshold)


def locate_targets(frame: RGBDFrame, calibration: CameraCalibration,
                   segmenter: Segmenter, plane_tolerance: float = 0.003) -> TargetCoordinates:
    """Estimate cube top and basket floor from RGB, metric depth and SAM masks.

    Basket height means its *inside bottom*, so the controller can explicitly
    add cube half-height and release clearance. Wall pixels do not set Coor2.z.
    The fixed overhead scene has horizontal cube and basket floor surfaces.
    """
    if frame.depth.shape != frame.rgb.shape[:2] or frame.depth.shape != (calibration.height, calibration.width):
        raise ValueError("RGB, depth and calibration image dimensions must match")
    segments = segmenter.segment(frame.rgb)
    mask = segments["cube"].mask
    valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
    rows, columns = np.nonzero(valid)
    if len(rows) < 24:
        raise PerceptionError("Cube mask has too few valid depth samples")
    points = calibration.backproject(np.column_stack((columns, rows)), frame.depth[rows, columns])
    upper_height = float(np.quantile(points[:, 2], 0.90))
    upper_points = points[np.abs(points[:, 2] - upper_height) <= plane_tolerance]
    if len(upper_points) < max(16, 0.10 * len(points)):
        raise PerceptionError("Cube upper face is not a stable horizontal plane")
    coor1 = np.median(upper_points, axis=0)
    coor2, basket_diagnostics = _basket_floor(frame, calibration, segments["basket"], plane_tolerance)
    diagnostics = {"cube_top_plane_pixels": len(upper_points),
                   "cube_top_plane_z_std_m": float(upper_points[:, 2].std()),
                   **basket_diagnostics}
    return TargetCoordinates(coor1, coor2, segments, diagnostics)


def segmentation_overlay(rgb: np.ndarray, segments: dict[str, Segmentation]) -> np.ndarray:
    """Create a labeled-in-color RGB mask overlay without modifying the input.

    Roles that are absent from ``segments`` are skipped, so a caller that only
    re-segmented the body (the basket mask is cached elsewhere) can still draw
    an overlay.
    """
    output = rgb.copy()
    for name, color in (("cube", np.array([0, 255, 255])), ("basket", np.array([255, 0, 255]))):
        segment = segments.get(name)
        if segment is None:
            continue
        output[segment.mask] = (0.55 * output[segment.mask] + 0.45 * color).astype(np.uint8)
        x0, y0, x1, y1 = segment.bbox
        output[y0:y1 + 1, [x0, x1]] = color
        output[[y0, y1], x0:x1 + 1] = color
        if not isinstance(segment.prompt, str):
            u, v = np.rint(segment.prompt).astype(int)
            output[max(0, v - 3):v + 4, u] = [255, 255, 255]
            output[v, max(0, u - 3):u + 4] = [255, 255, 255]
    return output


# ---------------------------------------------------------------------------
# GraspGenX integration.
#
# The default grasp backend is "heuristic"; the code below runs when the caller
# selects --grasp-backend graspgenx or uses the GraspGenX planning tools.
# ---------------------------------------------------------------------------


def _quat_xyzw_to_matrix(quaternion) -> np.ndarray:
    """Return a 3x3 rotation matrix from an (x, y, z, w) quaternion."""
    x, y, z, w = (float(value) for value in quaternion)
    norm = x * x + y * y + z * z + w * w
    if norm <= 0.0:
        raise ValueError("Quaternion must be non-zero")
    s = 2.0 / norm
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
    ])


# GraspGenX's grasp frame closes along +X; the Panda hand closes along +Y, so
# end2end/robots/franka_panda.yaml applies a +90 deg rotation about Z
# (grasp_to_tool_transform, quaternion_xyzw = [0, 0, 0.7071, 0.7071]).
_GRASP_TO_HAND = np.eye(4)
_GRASP_TO_HAND[:3, :3] = _quat_xyzw_to_matrix((0.0, 0.0, 0.7071068, 0.7071068))
# The Panda `tcp` site sits 0.1034 m along the hand's +Z at the fingertip pinch
# centre (assets/panda_scene.xml). Folding it in lets us drive the tcp site
# directly with the GraspGenX pose.
_HAND_TO_TCP = np.eye(4)
_HAND_TO_TCP[:3, 3] = (0.0, 0.0, 0.1034)
GRASP_TO_TCP = _GRASP_TO_HAND @ _HAND_TO_TCP
_DOWN = np.array([0.0, 0.0, -1.0])


def verticalize_grasp(pose_base_tcp: np.ndarray) -> np.ndarray | None:
    """Keep a candidate's grasp point and closing direction, approach straight down.

    GraspGenX is trained on tabletop and shelf scenes, so it happily proposes
    sideways approaches: on the 4-5 cm bodies here the median approach axis is
    ~-0.1 vertical. The Panda cannot execute those over a table. Replaying them
    produced finger/table contacts, 2-5 mm descend tracking errors and several
    millimetres of object shoving before the jaws even closed.

    A parallel jaw on a tabletop only has the vertical approach, so the yaw of
    the candidate -- which faces to close on -- is kept and the approach axis is
    snapped to straight down. The ``grasp_pinch`` test then re-checks the
    resulting pose against the observed cloud and re-centres it on the body.
    Returns None when the candidate's jaw axis is already nearly vertical, i.e.
    when it carries no usable yaw.
    """
    pose = np.asarray(pose_base_tcp, dtype=float)
    if pose.shape != (4, 4):
        raise ValueError("pose_base_tcp must be a 4x4 homogeneous matrix")
    jaw = pose[:3, 1] - _DOWN * float(pose[:3, 1] @ _DOWN)
    norm = float(np.linalg.norm(jaw))
    if norm < .25:
        return None
    jaw /= norm
    vertical = pose.copy()
    vertical[:3, :3] = np.column_stack([np.cross(jaw, _DOWN), jaw, _DOWN])
    return vertical


@dataclass(frozen=True)
class GraspCandidates:
    """Ranked 6-DOF grasps from GraspGenX, expressed for the Panda tcp site."""

    poses_base_tcp: np.ndarray  # (K, 4, 4), link0 frame, tcp-site convention
    scores: np.ndarray          # (K,) discriminator confidences in [0, 1]
    points_base: np.ndarray     # (N, 3) object cloud that was fed to GraspGenX
    gripper: str = "franka_panda"
    frame: str = "link0"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"gripper": self.gripper, "frame": self.frame,
                "num_candidates": int(len(self.scores)),
                "best_score": float(self.scores[0]) if len(self.scores) else None,
                "num_points": int(len(self.points_base)),
                "diagnostics": self.diagnostics,
                "scores": self.scores.tolist(),
                "poses": self.poses_base_tcp.tolist()}


def grasp_pinch(points_base: np.ndarray, pose_base_tcp: np.ndarray, *,
                jaw_max: float = .075, closed_half: float = .0015,
                margin: float = .004, inside: float = .001,
                max_shift: float = .012, max_lateral: float = .010,
                samples: int = 241) -> dict | None:
    """Measure the material the jaws would actually pinch on one candidate.

    GraspGenX was trained on complete clouds, but a fixed top view only sees the
    upper surface. Some of its poses therefore put the tcp just outside the real
    body, or across a face that exists on one side only: the pads then close on
    air (no contact at all) or on a single face, which twists the object out of
    the jaws instead of holding it.

    The convex hull of the observed cloud stands in for the body (it is a subset
    of the true hull, so the test errs on the safe side). A pose is accepted
    when the tcp lies inside that hull and the chord through it along the jaw
    axis (column 1, the hand's +Y after ``GRASP_TO_TCP``) is solid on both sides
    of the closed jaw gap and narrow enough for the open jaws. The returned shift
    re-centres the tcp on the middle of that chord, so both pads arrive together.

    The chord length is reported because the gripper's closing force grows with
    how far the pads are held open (``F ~ 50 * gap`` newtons in this model), so a
    wide chord is both a two-sided grip and a strong one.

    ``lateral_m`` is how far the body's centre sits from the tcp along column 0,
    the pad's own width direction (the hull vertices stand in for the centre).
    Replaying 400 candidates showed the split cleanly: every pose with a centre
    within ~7 mm of the tcp held through the lift, while every pose past ~7 mm
    closed on nothing or dropped at once. The pads are only 17 mm wide, so an
    off-centre tcp leaves the body under one pad and the fingers just skate past
    it. Column 0 is horizontal once the approach is vertical, so this distance is
    not distorted by the top-only view (which biases the vertical centroid low).
    ``axial_m`` along the approach axis is reported for context only, since a
    vertical offset mostly moves the grip up or down the body.
    """
    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(points_base, dtype=float)
    pose = np.asarray(pose_base_tcp, dtype=float)
    if pose.shape != (4, 4) or len(points) < 8:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:  # a near-planar cloud has no volume to pinch
        return None
    centre, closing = pose[:3, 3], pose[:3, 1]
    if float((hull.equations[:, :3] @ centre + hull.equations[:, 3]).max()) > -inside:
        return None
    middle = samples // 2
    span = np.linspace(-2 * jaw_max, 2 * jaw_max, samples)
    inside = ((hull.equations[:, :3] @ (centre + span[:, None] * closing).T
               + hull.equations[:, 3:4]) <= 0).all(axis=0)
    if not inside[middle]:
        return None
    # The hull is convex, so the body occupies one contiguous run around the tcp.
    low = middle
    while low > 0 and inside[low - 1]:
        low -= 1
    high = middle
    while high < samples - 1 and inside[high + 1]:
        high += 1
    s_low, s_high = float(span[low]), float(span[high])
    width = s_high - s_low
    if s_low > -(closed_half + margin) or s_high < closed_half + margin:
        return None
    if width > jaw_max - 2 * margin:
        return None
    local = (points[hull.vertices] - centre) @ pose[:3, :3]
    lateral = float(abs(local[:, 0].mean()))
    if lateral > max_lateral:
        return None
    offset = .5 * (s_low + s_high)
    shift = float(np.clip(-offset, -max_shift, max_shift))
    return {"shift_m": shift, "width_m": width, "offset_m": float(abs(offset)),
            "residual_m": float(abs(offset + shift)),
            "lat_m": lateral, "axial_m": float(abs(local[:, 2].mean())),
            "penalty": float(abs(offset) / max(width, 1e-6))}


def extract_object_point_cloud(frame: RGBDFrame, calibration: CameraCalibration,
                               mask: np.ndarray, *, min_points: int = 64,
                               max_points: int | None = None) -> np.ndarray:
    """Back-project an object mask + metric depth into a base-frame point cloud.

    This is the GraspGenX counterpart of ``locate_targets``: instead of reducing
    the object to one horizontal top-face centre, it keeps the whole visible
    surface so a 6-DOF grasp generator can reason about arbitrary shapes.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != frame.depth.shape:
        raise ValueError("Mask and depth image dimensions must match")
    valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
    rows, columns = np.nonzero(valid)
    if len(rows) < min_points:
        raise PerceptionError(
            f"Object mask has only {len(rows)} valid depth samples; expected >= {min_points}")
    points = calibration.backproject(np.column_stack((columns, rows)),
                                     frame.depth[rows, columns])
    if max_points is not None and len(points) > max_points:
        stride = int(np.ceil(len(points) / max_points))
        points = points[::stride]
    return np.ascontiguousarray(points, dtype=np.float64)


class GraspGenXSamplerPlanner:
    """In-process GraspGenX planner built on ``GraspGenXSampler`` (no ZMQ).

    All heavy imports happen lazily here, so importing ``vision`` never needs
    GraspGenX/Torch to be installed and the SAM 3 heuristic path keeps working.
    """

    DEFAULT_CHECKPOINTS = str(
        Path(__file__).resolve().parents[2] / "GraspGenX/ext/graspgenx_checkpoints/release")
    # Root that directly contains x_grippers/ (GraspGenX keeps the downloaded
    # gripper descriptions inside a nested `gripper_descriptions/` package dir).
    DEFAULT_ASSETS = str(
        Path(__file__).resolve().parents[2]
        / "GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets")

    def __init__(self, *, checkpoints: str | Path | None = None,
                 assets_dir: str | Path | None = None, gripper: str = "franka_panda",
                 num_grasps: int = 100, topk: int = 100, obb_grasps: int = 50,
                 use_fast_inference: bool = False) -> None:
        try:
            from graspgenx.grasp_server import GraspGenXSampler
            from graspgenx.utils.checkpoint_io import load_model_cfg
        except ImportError as error:
            raise ImportError(
                "GraspGenX is not importable in this interpreter. Install it with "
                "`pip install -e /path/to/GraspGenX` plus `diffusers omegaconf trimesh`, "
                "or run the default backend (--grasp-backend heuristic)."
            ) from error
        checkpoint_root = self._resolve_checkpoints(checkpoints)
        gen_dir, dis_dir = checkpoint_root / "gen", checkpoint_root / "dis"
        for directory in (gen_dir, dis_dir):
            if not (directory / "config.yaml").is_file():
                raise FileNotFoundError(
                    f"GraspGenX checkpoint file missing: {directory / 'config.yaml'}. "
                    "Download adithyamurali/GraspGenXModel or pass --grasp-checkpoint.")
        cfg = load_model_cfg(str(gen_dir), str(dis_dir), None, None)
        self.gripper = gripper
        self.num_grasps = int(num_grasps)
        self.topk = int(topk)
        self._sampler = GraspGenXSampler(
            cfg, gripper, assets_dir=self._resolve_assets(assets_dir),
            use_fast_inference=use_fast_inference,
            diffusion_grasps=self.num_grasps, obb_grasps=int(obb_grasps))
        self._run_inference = GraspGenXSampler.run_inference

    @classmethod
    def _resolve_checkpoints(cls, checkpoints: str | Path | None) -> Path:
        if checkpoints is not None:
            return Path(checkpoints).expanduser()
        env = os.environ.get("GRASPGENX_CHECKPOINT_DIR")
        if env:
            return Path(env).expanduser()
        try:
            from graspgenx import get_checkpoints_version_dir
            return Path(get_checkpoints_version_dir())
        except Exception:
            return Path(cls.DEFAULT_CHECKPOINTS)

    @classmethod
    def _resolve_assets(cls, assets_dir: str | Path | None) -> str:
        if assets_dir is not None:
            return str(Path(assets_dir).expanduser())
        env = os.environ.get("GRASPGENX_ASSETS_DIR")
        if env and Path(env).is_dir():
            return env
        # Let GraspGenX report where its gripper checkout lives, because the
        # path honours $GRASPGENX_GRIPPER_CFG_DIR and defaults to
        # <repo>/ext/gripper_descriptions/gripper_descriptions/assets.
        try:
            from graspgenx._setup_dependencies import get_gripper_descriptions_assets
            candidate = Path(get_gripper_descriptions_assets()).parent
            if candidate.is_dir():
                return str(candidate)
        except Exception:
            pass
        return cls.DEFAULT_ASSETS

    def plan(self, points_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(poses_base_tcp (M,4,4), scores (M,))`` sorted by score."""
        points = np.ascontiguousarray(points_base, dtype=np.float32)
        grasps, confidences = self._run_inference(
            points, self._sampler, grasp_threshold=-1.0,
            num_grasps=self.num_grasps, topk_num_grasps=self.topk)
        poses = self._to_numpy(grasps)
        scores = self._to_numpy(confidences).reshape(-1)
        if len(poses) == 0:
            return np.empty((0, 4, 4)), np.empty((0,))
        poses = np.matmul(poses, GRASP_TO_TCP)  # grasp frame -> tcp-site frame
        order = np.argsort(-scores)
        return poses[order], scores[order]

    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    def close(self) -> None:
        self._sampler = None
        self._run_inference = None


def plan_grasp_candidates_from_segments(frame: RGBDFrame, calibration: CameraCalibration,
                                        segments: dict[str, Segmentation],
                                        planner: GraspGenXSamplerPlanner, *,
                                        target: str = "cube", min_points: int = 64,
                                        max_points: int | None = 20000) -> GraspCandidates:
    """Reuse existing SAM masks to build the cloud and ask GraspGenX for grasps."""
    if target not in segments:
        raise PerceptionError(f"Segmentation has no {target!r} entry; have {sorted(segments)}")
    points = extract_object_point_cloud(frame, calibration, segments[target].mask,
                                        min_points=min_points, max_points=max_points)
    poses, scores = planner.plan(points)
    if len(poses) == 0:
        raise PerceptionError("GraspGenX returned no grasps for the object point cloud")
    return GraspCandidates(
        poses, scores, points, gripper=planner.gripper,
        diagnostics={"prompt": str(segments[target].prompt),
                     "mask_pixels": int(segments[target].mask.sum()),
                     "candidate_count": int(len(scores))})


def select_executable_grasps(candidates: GraspCandidates, basket_floor: np.ndarray, controller, *,
                             min_downward: float = .60, max_closing_vertical: float = .75,
                             max_lateral: float = .010, verticalize: bool = True,
                             ) -> tuple[list[tuple[int, np.ndarray, dict]], dict[str, float]]:
    """Reduce GraspGenX candidates to the ones a tabletop parallel jaw can execute.

    Every candidate passes the same funnel, cheapest test first: verticalise the
    approach, check that the jaws would pinch observed material, keep clear of
    the basket footprint, solve IK at the pick, then solve the basket waypoint
    chained off that solution. ``stats`` counts where candidates were lost, so a
    run that ends with nothing executable can say why.

    Survivors are ranked by centring error, then by whether the grasp sits in the
    middle band of the body, then by chord width. The pads are only 17 mm wide,
    so an off-centre tcp leaves the body under one pad and the jaws close on air;
    that outweighs the discriminator score, which never saw the underside of the
    body and only breaks ties here. A wide chord grips harder as well, because
    the closing force grows with the gap the pads are held open at.
    """
    from .control import TRANSFER_Z, transfer_reachable, valid_grasp_pose

    floor_xy = np.asarray(basket_floor, dtype=float)[:2]
    executable: list[tuple[int, np.ndarray, dict]] = []
    stats = {"total": len(candidates.poses_base_tcp), "verticalized": 0, "over_rim": 0, "blocked": 0}
    for index, pose in enumerate(candidates.poses_base_tcp):
        vertical = verticalize_grasp(pose) if verticalize else pose
        if vertical is None:
            continue
        stats["verticalized"] += 1
        pinch = grasp_pinch(candidates.points_base, vertical, max_lateral=max_lateral)
        if pinch is None:
            continue
        # Re-centre the tcp on the material the pads will close on. The shift
        # runs along the jaw axis, so reachability has to be re-checked.
        shifted = vertical.copy()
        shifted[:3, 3] += pinch["shift_m"] * vertical[:3, 1]
        # The open jaws span ~9 cm, so a grasp point inside the basket's
        # footprint drives a pad into the rim on the way down. Props only end up
        # there after being shoved.
        if np.linalg.norm(shifted[:2, 3] - floor_xy) < .12:
            stats["over_rim"] += 1
            continue
        if not valid_grasp_pose(controller, shifted, min_downward=min_downward,
                                max_closing_vertical=max_closing_vertical):
            continue
        # The transfer reuses this yaw, so it has to survive the trip. This is
        # checked from the grasp solution rather than from home: a candidate
        # that passes here but not there turns the wrist while it holds the body.
        if not transfer_reachable(controller, shifted, floor_xy, TRANSFER_Z):
            stats["blocked"] += 1
            continue
        executable.append((index, shifted, pinch))
    observed_low = float(candidates.points_base[:, 2].min())
    observed_high = float(candidates.points_base[:, 2].max())
    body = max(observed_high - observed_low, 1e-3)
    mid_low, mid_high = observed_low + .25 * body, observed_low + .75 * body
    executable.sort(key=lambda item: (
        round(item[2]["lat_m"], 3),
        not (mid_low <= item[1][2, 3] <= mid_high),
        -round(item[2]["width_m"], 3),
        round(item[2]["penalty"], 2)))
    stats["executable"] = len(executable)
    stats["mid_body"] = sum(mid_low <= pose[2, 3] <= mid_high for _, pose, _ in executable)
    stats["mid_low"], stats["mid_high"] = mid_low, mid_high
    return executable, stats


def estimate_basket_floor(frame: RGBDFrame, calibration: CameraCalibration,
                          basket: Segmentation, plane_tolerance: float = 0.003) -> np.ndarray:
    """Basket inner-floor centre in the base frame from a basket mask."""
    return _basket_floor(frame, calibration, basket, plane_tolerance)[0]


def _basket_floor(frame: RGBDFrame, calibration: CameraCalibration, basket: Segmentation,
                  plane_tolerance: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Basket inner-floor centre plus the measurements it was derived from.

    The horizontal centre comes from the rim's 3-D extent rather than from the
    rim's pixel bounding box: under perspective the image centre of the rim and
    the image centre of the floor do not coincide, so mixing the two biases the
    release point sideways.
    """
    basket_valid = basket.mask & np.isfinite(frame.depth) & (frame.depth > 0)
    basket_rows, basket_columns = np.nonzero(basket_valid)
    if len(basket_rows) < 24:
        raise PerceptionError("Basket mask has too few valid depth samples")
    basket_points = calibration.backproject(np.column_stack((basket_columns, basket_rows)),
                                            frame.depth[basket_rows, basket_columns])
    rim_height = float(np.quantile(basket_points[:, 2], .95))
    rim_points = basket_points[np.abs(basket_points[:, 2] - rim_height) <= plane_tolerance]
    if len(rim_points) < 16:
        raise PerceptionError("Cannot resolve the basket's horizontal rim")
    rim_bounds = np.quantile(rim_points[:, :2], [.005, .995], axis=0)
    basket_xy = rim_bounds.mean(axis=0)
    x0, y0, x1, y1 = basket.bbox
    center_uv = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    radius = max(2, int(min(x1 - x0 + 1, y1 - y0 + 1) * 0.10))
    u, v = np.rint(center_uv).astype(int)
    patch = frame.depth[max(0, v - radius):min(calibration.height, v + radius + 1),
                        max(0, u - radius):min(calibration.width, u + radius + 1)]
    floor_depths = patch[np.isfinite(patch) & (patch > 0)]
    if floor_depths.size < 9:
        raise PerceptionError("Basket center patch has too few valid depth samples")
    floor_depth = float(np.median(floor_depths))
    depth_spread = float(np.quantile(floor_depths, .9) - np.quantile(floor_depths, .1))
    if depth_spread > 2 * plane_tolerance:
        raise PerceptionError("Basket center is occluded or its floor is not a stable plane")
    floor_height = float(calibration.backproject(center_uv, floor_depth)[2])
    if rim_height - floor_height <= 2 * plane_tolerance:
        raise PerceptionError("Basket center patch does not resolve an inside floor below its rim")
    floor = np.array([basket_xy[0], basket_xy[1], floor_height])
    floor_uv, _ = calibration.project(floor)
    return floor, {"basket_center_uv": floor_uv.tolist(), "basket_floor_depth_m": floor_depth,
                   "basket_rim_height_m": rim_height, "basket_rim_plane_pixels": len(rim_points),
                   "basket_floor_depth_spread_m": depth_spread,
                   "basket_floor_patch_radius_pixels": radius}
