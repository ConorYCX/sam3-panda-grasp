"""Tool layer for the LLM agent: wraps camera/vision/control into callable actions.

Each tool method returns a JSON-serializable dict so the agent can reason about
results without touching NumPy arrays or MuJoCo internals directly.

It reuses the pipeline's vision and control functions inside a live simulation
context equivalent to what cli.run() sets up internally.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .camera import RGBDCamera, RGBDFrame
from .control import DOWNWARD, PandaController, grasp_and_place_with_pose, rewind_arm
from .vision import (
    GraspCandidates,
    GraspGenXSamplerPlanner,
    PerceptionError,
    Segmentation,
    build_segmenter,
    estimate_basket_floor,
    plan_grasp_candidates_from_segments,
    segmentation_overlay,
    select_executable_grasps,
)


# ---------------------------------------------------------------------------
# Appearance helpers: turn MuJoCo body metadata into the list_scene_objects
# inventory the agent reasons over.
# ---------------------------------------------------------------------------

_COLOR_MAP = [
    ((0.8, 0.0, 0.0), "red"),
    ((0.0, 0.5, 0.0), "green"),
    ((0.0, 0.0, 0.8), "blue"),
    ((0.9, 0.8, 0.0), "yellow"),
    ((0.6, 0.0, 0.6), "purple"),
    ((0.9, 0.5, 0.0), "orange"),
    ((0.0, 0.5, 0.5), "teal"),
    ((0.5, 0.5, 0.5), "gray"),
    ((1.0, 1.0, 1.0), "white"),
    ((0.0, 0.0, 0.0), "black"),
]


def _rgba_to_color_name(rgba) -> str:
    """Map an RGBA array to the closest basic color name."""
    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    best_name, best_dist = "unknown", 999.0
    for (cr, cg, cb), name in _COLOR_MAP:
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist, best_name = dist, name
    return best_name


def _mesh_name_to_shape(mesh_name: str) -> str:
    """Map mesh asset names to human-readable shape descriptions."""
    mapping = {
        "hex_prism_mesh": "hexagonal prism",
        "square_frustum_mesh": "square frustum",
        "tri_prism_mesh": "triangular prism",
        "truncated_pyramid_mesh": "truncated pyramid",
    }
    return mapping.get(mesh_name, mesh_name.replace("_mesh", "").replace("_", " "))


# 提示词映射依据（960x720 分辨率下的实测得分）：圆柱用 "object" 得分最高；棱柱/棱台
# 用具体形状名比笼统的 "block" 更稳（如 purple block 低于 0.5，而 purple triangular prism 约 0.76）。
_SAM3_PROMPT_MAP = {
    "box": "cube",
    "cylinder": "object",
    "sphere": "ball",
    "hexagonal prism": "hexagonal prism",
    "square frustum": "frustum",
    "triangular prism": "triangular prism",
    "truncated pyramid": "cone",
    "mesh": "object",
}


def _sam3_friendly_prompt(color: str, shape: str) -> str:
    """Generate a SAM3-friendly prompt from color and shape."""
    sam3_shape = _SAM3_PROMPT_MAP.get(shape, "object")
    return f"{color} {sam3_shape}"


# ---------------------------------------------------------------------------
# RobotTools: holds a live simulation and exposes tools as methods.
# ---------------------------------------------------------------------------


@dataclass
class _SegmentCache:
    """Cached perception results from the most recent capture_and_segment call."""
    frame: RGBDFrame | None = None
    segments: dict[str, Segmentation] = field(default_factory=dict)
    basket_floor: np.ndarray | None = None
    basket_prompt: str = ""  # SAM3 prompt used for the cached basket floor
    basket_floors: dict[str, np.ndarray] = field(default_factory=dict)  # prompt -> floor
    candidates: GraspCandidates | None = None
    executable: list[tuple[int, np.ndarray, dict]] = field(default_factory=list)
    target_body: str = ""  # Resolved MuJoCo body name of the segmented target
    stale: bool = False  # True once the arm may have moved the object


class RobotTools:
    """Live simulation context with tool methods for the LLM agent.

    Usage:
        tools = RobotTools(scene_path="assets/scene.xml", ...)
        result = tools.list_scene_objects()
        result = tools.capture_and_segment(prompt="red object")
        ...
    """

    def __init__(
        self,
        *,
        scene: Path,
        backend: str = "sam",
        checkpoint: Path | None = None,
        device: str = "cuda",
        sam_threshold: float = 0.30,
        width: int = 640,
        height: int = 480,
        grasp_checkpoint: Path | None = None,
        grasp_assets: Path | None = None,
        grasp_gripper: str = "franka_panda",
        grasp_num_grasps: int = 100,
        grasp_topk: int = 100,
        viewer: bool = False,
        realtime: bool = False,
        record: Path | None = None,
    ) -> None:
        import mujoco

        # --- MuJoCo 仿真初始化 ---
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)

        # --- 可选 viewer（必须在 import mujoco 之前设好 MUJOCO_GL）---
        self._viewer = None
        self._viewer_next_sync = 0.0
        if viewer:
            import subprocess
            # 强制 X11 避免 Wayland 缩放问题
            os.environ.setdefault("GLFW_PLATFORM", "x11")
            import glfw
            import mujoco.viewer
            glfw.window_hint(glfw.MAXIMIZED, glfw.TRUE)
            glfw.window_hint(glfw.SCALE_TO_MONITOR, glfw.TRUE)
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.cam.lookat[:] = [.35, 0, .15]
            self._viewer.cam.distance = 1.65
            self._viewer.cam.azimuth = 135
            self._viewer.cam.elevation = -35
            glfw.window_hint(glfw.MAXIMIZED, glfw.FALSE)
            # 尝试用 wmctrl/xdotool 最大化窗口（Linux 桌面环境）
            try:
                subprocess.Popen(
                    ["xdotool", "search", "--name", "MuJoCo", "windowsize", "100%", "100%"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                pass  # xdotool not installed, hints should suffice

        # --- 相机 ---
        self.camera = RGBDCamera(self.model, self.data, width=width, height=height)

        # --- 录像与实时节拍（on_step 每步回调，状态必须先于控制器就绪）---
        self._realtime = realtime
        self._wall_origin, self._sim_origin = time.monotonic(), self.data.time
        self._video = None
        self._overview = None
        self._record_dir: Path | None = None
        self._next_frame = 0.0
        self._frame_count = 0
        self._capture_index = 0
        if record is not None:
            import cv2

            self._cv2 = cv2
            record = Path(record)
            record.parent.mkdir(parents=True, exist_ok=True)
            self._video = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"),
                                          20, (640, 480))
            if not self._video.isOpened():
                raise RuntimeError(f"OpenCV cannot open the mp4v video writer: {record}")
            # 先确认能写视频再申请离屏 GL 上下文，失败时不留下没人回收的 Renderer。
            self._overview = mujoco.Renderer(self.model, height=480, width=640)
            self._record_dir = record.parent

        # --- 控制器 ---
        self.controller = PandaController(self.model, self.data, on_step=self._on_step)
        self.controller.hold(0.5)  # settle

        # --- SAM3 分割器（懒初始化，首次 segment 时构建）---
        self._backend = backend
        self._checkpoint = checkpoint
        self._device = device
        self._sam_threshold = sam_threshold
        self._segmenter = None

        # 自动解析 checkpoint（复用 cli.py 的查找逻辑）
        if self._backend == "sam" and self._checkpoint is None:
            from .cli import resolve_checkpoint
            self._checkpoint = resolve_checkpoint(None)

        # --- GraspGenX 规划器（懒初始化）---
        self._grasp_checkpoint = grasp_checkpoint
        self._grasp_assets = grasp_assets
        self._grasp_gripper = grasp_gripper
        self._grasp_num_grasps = grasp_num_grasps
        self._grasp_topk = grasp_topk
        self._planner = None

        # --- 状态缓存 ---
        self._cache = _SegmentCache()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_step(self) -> None:
        """One physics step: viewer sync, video frame and optional real-time pacing."""
        if (self._viewer is not None and self._viewer.is_running()
                and self.data.time >= self._viewer_next_sync):
            self._viewer.sync()
            self._viewer_next_sync = self.data.time + 1.0 / 30.0
        if self._video is not None and self.data.time >= self._next_frame:
            self._video.write(self._cv2.cvtColor(self._render_overview(), self._cv2.COLOR_RGB2BGR))
            self._next_frame += 0.05
            self._frame_count += 1
        if self._realtime:
            remaining = self._wall_origin + (self.data.time - self._sim_origin) - time.monotonic()
            if remaining > 0:
                time.sleep(min(remaining, 0.02))
            elif remaining < -0.25:
                # Segmentation and LLM calls do not advance simulated time, so a
                # gap this large is idle time rather than lag: re-anchor instead
                # of letting the arm fast-forward to catch up with the wall clock.
                self._wall_origin, self._sim_origin = time.monotonic(), self.data.time

    @property
    def frame_count(self) -> int:
        """Frames written to the overview video so far; 0 when not recording.

        The agent log stores this next to every step, so a recording can be
        annotated with the thought and action that produced each stretch of
        frames without guessing how wall-clock time maps onto simulated time.
        """
        return self._frame_count

    def _render_overview(self) -> np.ndarray:
        """Third-person overview frame, the same camera the fixed pipeline records."""
        self._overview.update_scene(self.data, camera="overview")
        return self._overview.render().copy()

    def _write_capture(self, rgb: np.ndarray, segments: dict[str, Segmentation]) -> None:
        """Keep every perception round as an RGB image plus its mask overlay."""
        cv2 = self._cv2
        stem = f"capture_{self._capture_index:02d}"
        cv2.imwrite(str(self._record_dir / f"{stem}_rgb.png"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        overlay = segmentation_overlay(rgb, segments)
        cv2.imwrite(str(self._record_dir / f"{stem}_segmentation.png"),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    def _resolve_target_body(self, segment, frame) -> str:
        """Match segmented mask centroid to the nearest MuJoCo free body by pixel distance."""
        # Compute centroid from mask
        mask = segment.mask
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return ""
        centroid_px = np.array([xs.mean(), ys.mean()])
        calibration = self.camera.calibration
        best_name, best_dist = "", 1e9
        for i in range(self.model.nbody):
            name = self.model.body(i).name
            if not name or name in ("world", "basket", "table"):
                continue
            if name.startswith(("link", "hand", "finger")):
                continue
            n_joints = int(self.model.body_jntnum[i])
            if n_joints == 0:
                continue
            jnt_adr = int(self.model.body_jntadr[i])
            if not any(int(self.model.jnt_type[jnt_adr + k]) == 0 for k in range(n_joints)):
                continue
            # Project body 3D position to pixel
            pos_3d = self.data.xpos[i].reshape(1, 3)
            try:
                uv, _ = calibration.project(pos_3d)
            except (ValueError, RuntimeError):
                continue
            px = uv[0]  # first (only) point
            dist = float(np.linalg.norm(px - centroid_px))
            if dist < best_dist:
                best_dist, best_name = dist, name
        return best_name

    def _get_segmenter(self, prompt: str, basket_prompt: str):
        """Build or reconfigure the SAM segmenter for the given prompts."""
        if self._segmenter is None:
            self._segmenter = build_segmenter(
                backend=self._backend,
                checkpoint=self._checkpoint,
                device=self._device,
                prompt=prompt,
                basket_prompt=basket_prompt,
                confidence_threshold=self._sam_threshold,
            )
        return self._segmenter

    def _get_planner(self) -> GraspGenXSamplerPlanner:
        """Lazily build the GraspGenX planner on first use."""
        if self._planner is None:
            self._planner = GraspGenXSamplerPlanner(
                checkpoints=self._grasp_checkpoint,
                assets_dir=self._grasp_assets,
                gripper=self._grasp_gripper,
                num_grasps=self._grasp_num_grasps,
                topk=self._grasp_topk,
            )
        return self._planner

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def list_scene_objects(self) -> dict[str, Any]:
        """列出场景中所有自由物体的“清单先验”（相当于人类告诉智能体桌上有什么）。

        只返回外观信息：名称、颜色、形状、尺寸、建议的 SAM3 提示词。
        刻意不返回位置坐标——“物体在哪里、怎么夹取”必须由 Agent 调用
        capture_and_segment 用相机视觉自己确认，保持定位/抓取链路纯视觉。
        """
        objects = []
        for i in range(self.model.nbody):
            body_name = self.model.body(i).name
            if body_name in ("world", "") or body_name.startswith(("link", "hand", "finger")):
                continue
            n_joints = int(self.model.body_jntnum[i])
            if n_joints == 0:
                continue
            jnt_adr = int(self.model.body_jntadr[i])
            has_free = any(
                int(self.model.jnt_type[jnt_adr + k]) == 0 for k in range(n_joints)
            )
            if not has_free:
                continue
            # 只读取外观信息（颜色、形状、尺寸）作为“清单先验”，
            # 不读取位置——物体在哪里由 Agent 用相机视觉自己确认。
            # 获取几何信息（颜色、形状、尺寸）
            geom_id = -1
            for g in range(self.model.ngeom):
                if int(self.model.geom_bodyid[g]) == i:
                    geom_id = g
                    break
            shape_desc = "unknown"
            color_name = "unknown"
            size_desc = ""
            if geom_id >= 0:
                # Geom type: 0=plane,2=sphere,3=capsule,4=ellipsoid,5=cylinder,6=box,7=mesh
                geom_type = int(self.model.geom_type[geom_id])
                type_names = {2: "sphere", 3: "capsule", 5: "cylinder", 6: "box", 7: "mesh"}
                shape_desc = type_names.get(geom_type, f"type_{geom_type}")
                # Size
                sizes = self.model.geom_size[geom_id]
                if geom_type == 6:  # box: half-extents
                    dims = (sizes * 2 * 100).round(1)
                    size_desc = f"{dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f} cm"
                elif geom_type == 5:  # cylinder: radius, halfheight
                    size_desc = f"r={sizes[0]*100:.1f}cm, h={sizes[1]*200:.1f}cm"
                elif geom_type == 7:  # mesh
                    size_desc = f"mesh ~{sizes[0]*100:.1f}cm"
                # Color from material RGBA
                mat_id = int(self.model.geom_matid[geom_id])
                if mat_id >= 0:
                    rgba = self.model.mat_rgba[mat_id]
                    color_name = _rgba_to_color_name(rgba)
                else:
                    rgba = self.model.geom_rgba[geom_id]
                    color_name = _rgba_to_color_name(rgba)
                # Refine shape for meshes
                if geom_type == 7:
                    mesh_name = self.model.mesh(int(self.model.geom_dataid[geom_id])).name
                    shape_desc = _mesh_name_to_shape(mesh_name)

            objects.append({
                "name": body_name,
                "color": color_name,
                "shape": shape_desc,
                "size": size_desc,
                "suggested_prompt": _sam3_friendly_prompt(color_name, shape_desc),
            })
        return {
            "objects": objects,
            "count": len(objects),
            "hint": "这是场景清单（有什么），不含位置。用 suggested_prompt 调 capture_and_segment 让相机定位物体",
        }

    def _segment_with_fallback(self, segmenter, rgb: np.ndarray,
                               names: tuple[str, ...] | None,
                               prompts: dict[str, str],
                               ) -> tuple[dict[str, Segmentation], float]:
        """Segment at the configured threshold, then retry once at a lower one.

        An object the gripper has already pushed can score below the configured
        threshold while still being clearly in view; the retry recovers that
        case, and the threshold that finally worked is returned so the caller
        can tell a shaky detection from a solid one.
        """
        original = getattr(segmenter, "confidence_threshold", None)
        processor = getattr(segmenter, "processor", None)
        original_processor = getattr(processor, "confidence_threshold", None)
        last: PerceptionError | None = None
        try:
            for threshold in (self._sam_threshold, max(0.15, self._sam_threshold * 0.6)):
                if original is not None:
                    segmenter.confidence_threshold = threshold
                if original_processor is not None:
                    processor.confidence_threshold = threshold
                try:
                    return segmenter.segment(rgb, names=names, prompts=prompts), threshold
                except PerceptionError as error:
                    last = error
        finally:
            if original is not None:
                segmenter.confidence_threshold = original
            if original_processor is not None:
                processor.confidence_threshold = original_processor
        raise last

    def capture_and_segment(self, prompt: str, basket_prompt: str = "orange box") -> dict[str, Any]:
        """拍摄 RGB-D 帧并用 SAM3 分割目标物体和篮子。

        篮子只在首次调用时分割并缓存（因为物体放入篮子后会遮挡篮底，
        后续帧无法重新估计篮底位置）。后续调用只分割目标物体，复用缓存的 basket_floor。
        如果传入不同的 basket_prompt，则重新分割篮子。

        这是唯一会重新拍照的工具，因此也是物体被夹爪移动后唯一可信的定位来源：
        调用成功会刷新缓存，任何失败都会让缓存保持过期，plan_grasps 与
        execute_grasp 会拒绝继续使用旧帧。
        """
        frame = self.camera.capture()
        segmenter = self._get_segmenter(prompt, basket_prompt)
        # 从这里起旧缓存一律不可信，失败时不能让旧帧继续驱动抓取
        self._cache.stale = True

        # 每个篮子的 SAM3 底面估计只算一次（物体入篮后会遮挡篮底，无法重估）
        basket_floors = dict(self._cache.basket_floors)
        known_basket = basket_prompt in basket_floors
        segments, threshold = self._segment_with_fallback(
            segmenter, frame.rgb,
            names=("cube",) if known_basket else None,
            prompts=({"cube": prompt} if known_basket
                     else {"cube": prompt, "basket": basket_prompt}),
        )
        if not known_basket:
            basket_floors[basket_prompt] = estimate_basket_floor(
                frame, self.camera.calibration, segments["basket"])
        basket_floor = basket_floors[basket_prompt]

        # 缓存结果供后续 plan_grasps 使用（stale 复位：这一帧就是当前真实状态）
        self._cache = _SegmentCache(
            frame=frame,
            segments=segments,
            basket_floor=basket_floor,
            basket_prompt=basket_prompt,
            basket_floors=basket_floors,
            target_body=self._resolve_target_body(segments["cube"], frame),
        )

        if self._record_dir is not None:
            self._capture_index += 1
            self._write_capture(frame.rgb, segments)

        # 构建返回值
        result: dict[str, Any] = {"status": "ok", "prompt": prompt}
        for name, seg in segments.items():
            result[name] = {
                "mask_pixels": int(seg.mask.sum()),
                "bbox_xyxy": list(seg.bbox),
                "score": round(float(seg.score), 3),
            }
        result["basket_floor_xyz_m"] = [round(float(v), 4) for v in basket_floor]
        result["target_body"] = self._cache.target_body
        result["threshold_used"] = round(float(threshold), 3)
        if threshold < self._sam_threshold:
            result["hint"] = ("得分低于常规阈值，可能是物体被夹爪移动或被部分遮挡；"
                              "确认 target_body 无误后再 plan_grasps")
        else:
            result["hint"] = "已用当前帧重新定位物体；接下来调用 plan_grasps 生成候选"
        return result

    def plan_grasps(
        self,
        min_downward: float = 0.60,
        max_lateral: float = 0.010,
    ) -> dict[str, Any]:
        """基于缓存的分割结果生成并筛选抓取候选。"""
        if self._cache.frame is None or not self._cache.segments:
            return {"status": "error", "message": "必须先调用 capture_and_segment"}
        if self._cache.stale:
            return {
                "status": "error",
                "message": "缓存的分割结果已过期：物体可能已被夹爪移动",
                "hint": "先调用 capture_and_segment 重新定位物体，再 plan_grasps",
            }

        planner = self._get_planner()
        frame = self._cache.frame
        calibration = self.camera.calibration
        segments = self._cache.segments
        basket_floor = self._cache.basket_floor

        candidates = plan_grasp_candidates_from_segments(
            frame, calibration, segments, planner, target="cube"
        )
        self._cache.candidates = candidates

        # 与固定流水线共用同一个候选漏斗：竖直化 → 两侧夹到料 → 避开篮口 → IK → 转运可达
        executable, stats = select_executable_grasps(
            candidates, basket_floor, self.controller,
            min_downward=min_downward, max_lateral=max_lateral)
        self._cache.executable = executable

        # 构建摘要返回
        summaries = []
        for rank, (orig_idx, pose, pinch) in enumerate(executable[:10]):
            summaries.append({
                "rank": rank,
                "original_index": int(orig_idx),
                "score": round(float(candidates.scores[orig_idx]), 3),
                "grasp_point_xyz": [round(float(v), 4) for v in pose[:3, 3]],
                "lateral_offset_mm": round(pinch["lat_m"] * 1000, 1),
                "chord_width_mm": round(pinch["width_m"] * 1000, 1),
            })

        return {
            "status": "ok",
            "total_raw_candidates": stats["total"],
            "executable_count": len(executable),
            "rejected": {"no_usable_yaw": stats["total"] - stats["verticalized"],
                         "over_basket_rim": stats["over_rim"],
                         "cannot_hold_yaw_over_basket": stats["blocked"]},
            "top_candidates": summaries,
            "hint": "用 execute_grasp(candidate_index=rank) 执行排名靠前的候选",
        }

    def execute_grasp(self, candidate_index: int = 0, target_basket: str = "basket") -> dict[str, Any]:
        """执行指定排名的抓取候选，放入指定篮子。"""
        if self._cache.stale:
            return {
                "status": "error",
                "message": "上一次的抓取已经移动了物体，旧候选已作废",
                "hint": "先 capture_and_segment 重新定位，再 plan_grasps 生成新候选",
            }
        if not self._cache.executable:
            return {"status": "error", "message": "没有可执行的候选，请先调用 plan_grasps"}
        if candidate_index < 0 or candidate_index >= len(self._cache.executable):
            return {
                "status": "error",
                "message": f"candidate_index {candidate_index} 超出范围 "
                           f"[0, {len(self._cache.executable) - 1}]",
            }

        orig_idx, pose, pinch = self._cache.executable[candidate_index]

        # 解析目标篮子的放置位置（来自 SAM3 视觉估计，不读 MuJoCo 真值）
        _BASKET_PROMPTS = {"basket": "orange box", "basket_b": "black box"}
        if target_basket not in _BASKET_PROMPTS:
            return {"status": "error", "message": f"篮子 '{target_basket}' 不存在，可用: 'basket', 'basket_b'"}
        prompt_key = _BASKET_PROMPTS[target_basket]
        if prompt_key in self._cache.basket_floors:
            basket_floor = self._cache.basket_floors[prompt_key]
        elif self._cache.frame is not None:
            # 目标篮子还没用 SAM3 分割过：对当前缓存帧补分割（失败直接报错）
            segmenter = self._get_segmenter("object", prompt_key)
            seg = segmenter.segment(self._cache.frame.rgb, names=("basket",),
                                    prompts={"basket": prompt_key})
            basket_floor = estimate_basket_floor(
                self._cache.frame, self.camera.calibration, seg["basket"])
            self._cache.basket_floors[prompt_key] = basket_floor
        else:
            return {"status": "error",
                    "message": f"篮子 '{target_basket}' 尚未经 SAM3 定位，请先调用 capture_and_segment"}

        self.controller.results.clear()
        object_body = self._cache.target_body or "blue_cube"
        try:
            motions = grasp_and_place_with_pose(
                self.controller, pose, basket_floor,
                object_body=object_body,
                on_stage=None,
                speed_scale=1.0,  # 与固定流水线相同的正常速度
            )
            return {
                "status": "success",
                "message": "抓取并放置完成",
                "object_body": object_body,
                "grasp_point_xyz": [round(float(v), 4) for v in pose[:3, 3]],
                "motion_stages": [m["stage"] for m in motions.get("motions", [])],
                "hint": f"下一步必须调用 check_success(object_name=\"{object_body}\") "
                        f"确认是否真的入篮；未确认前不要处理下一个物体，也不要给 Final Answer",
            }
        except RuntimeError as error:
            return {
                "status": "failed",
                "message": str(error),
                "object_body": object_body,
                "hint": "先调用 check_success 确认物体当前位置，再 rewind_arm 收回手臂，"
                        "然后必须重新 capture_and_segment + plan_grasps"
                        "（物体可能已被夹爪推动，旧候选已作废）",
            }
        finally:
            # 无论成败，夹爪都可能已经推动了物体：旧帧与旧候选不能再用
            self._cache.stale = True
            self._cache.executable = []
            self._cache.candidates = None

    def check_success(self, object_name: str = "blue_cube", basket_name: str = "") -> dict[str, Any]:
        """检查物体是否已在篮中（物理裁判，允许读 MuJoCo 真值）。

        basket_name 留空时自动检查所有篮子并报告物体实际所在的那个，避免
        LLM 漏传 basket_name 时默认查错篮子导致假阴性（物体明明在目标篮却
        因查橙篮而被判失败）。显式传入则只查该篮。
        """
        try:
            body_id = self.model.body(object_name).id
        except Exception:
            return {"status": "error", "message": f"未知 body 名称: {object_name}"}

        position = self.data.xpos[body_id]
        # 物体速度（静止才算成功入篮）
        speed = 0.0
        base = int(self.model.body_jntadr[body_id])
        for k in range(int(self.model.body_jntnum[body_id])):
            if int(self.model.jnt_type[base + k]) == 0:
                dof = int(self.model.jnt_dofadr[base + k])
                speed = float(np.linalg.norm(self.data.qvel[dof:dof + 3]))
                break

        def _eval(bn: str) -> dict[str, Any] | None:
            """用篮子 geom 边界判定物体是否在 bn 篮内；geom 不存在返回 None。"""
            prefix = "basket" if bn == "basket" else "basket_b"
            try:
                floor_geom = self.model.geom(f"{prefix}_floor").id
                floor_top = self.data.geom_xpos[floor_geom, 2] + self.model.geom_size[floor_geom, 2]
                bounds = []
                for axis, label in enumerate(["x", "y"]):
                    low = self.model.geom(f"{prefix}_wall_{label}_neg").id
                    high = self.model.geom(f"{prefix}_wall_{label}_pos").id
                    bounds.append([
                        self.data.geom_xpos[low, axis] + self.model.geom_size[low, axis],
                        self.data.geom_xpos[high, axis] - self.model.geom_size[high, axis],
                    ])
            except Exception:
                return None
            b = np.asarray(bounds)
            inside_xy = bool(np.all(position[:2] > b[:, 0]) and np.all(position[:2] < b[:, 1]))
            height_ok = bool(-0.02 <= float(position[2] - floor_top) <= 0.12)
            return {"inside_basket_xy": inside_xy, "height_ok": height_ok,
                    "success": inside_xy and height_ok and speed < 0.05}

        candidates = [basket_name] if basket_name else ["basket", "basket_b"]
        per_basket: dict[str, bool] = {}
        in_basket: str | None = None
        detail: dict[str, Any] = {}
        for bn in candidates:
            ev = _eval(bn)
            if ev is None:
                continue
            per_basket[bn] = ev["success"]
            if ev["success"] and in_basket is None:
                in_basket = bn
                detail = ev
        if not detail:
            # 不在任何篮内；用首个候选篮的几何给出诊断详情
            detail = _eval(candidates[0]) or {"inside_basket_xy": False, "height_ok": False}

        return {
            "success": in_basket is not None,
            "object_name": object_name,
            "basket_name": in_basket or (candidates[0] if candidates else ""),
            "inside_basket_xy": detail.get("inside_basket_xy"),
            "height_ok": detail.get("height_ok"),
            "speed_m_s": round(speed, 4),
            "position_xyz": [round(float(v), 4) for v in position],
            "per_basket": per_basket,
        }

    def rewind_arm(self) -> dict[str, Any]:
        """平滑地将机械臂移回 home 位置（不做瞬移重置）。"""
        # Home 位姿的 TCP 坐标（从 keyframe 的臂关节角度前推）
        home_tcp = np.array([0.30, 0.0, 0.35])  # 安全高度，桌面中心上方
        try:
            self.controller.open()
            self.controller.move(home_tcp, 2.0, "rewind", rotation=DOWNWARD)
            return {"status": "ok", "message": "手臂已平滑移回安全位置，夹爪已张开"}
        except RuntimeError as exc:
            # 如果平滑移动失败（IK 不可达等），回退到 keyframe 局部重置
            rewind_arm(self.controller)
            return {"status": "ok", "message": f"手臂已回收到初始位置 ({exc})"}

    # ------------------------------------------------------------------
    # Dispatch: route a tool call from the agent to the right method
    # ------------------------------------------------------------------

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name and return its result dict."""
        method = getattr(self, tool_name, None)
        if method is None or tool_name.startswith("_"):
            return {"status": "error", "message": f"未知工具: {tool_name}"}
        try:
            return method(**args)
        except (PerceptionError, RuntimeError, ValueError, OSError) as exc:
            return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        except Exception as exc:
            return {"status": "error", "message": f"未预期错误: {type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release simulation resources, flushing the recording first."""
        if self._video is not None:
            if self._record_dir is not None:
                self._cv2.imwrite(str(self._record_dir / "overview_final.png"),
                                  self._cv2.cvtColor(self._render_overview(),
                                                     self._cv2.COLOR_RGB2BGR))
            self._video.release()
            self._video = None
        if self._overview is not None:
            self._overview.close()
            self._overview = None
        self.camera.close()
        if self._viewer is not None:
            self._viewer.close()
        if self._planner is not None:
            self._planner.close()
