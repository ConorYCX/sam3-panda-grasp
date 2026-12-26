"""Tool layer for the LLM agent: wraps camera/vision/control into callable actions.

Each tool method returns a JSON-serializable dict so the agent can reason about
results without touching NumPy arrays or MuJoCo internals directly.

Design principle: this module NEVER modifies the existing pipeline files. It only
imports and calls them, holding a live simulation context equivalent to what
cli.run() sets up internally.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import os

from .camera import RGBDCamera, CameraCalibration, RGBDFrame
from .control import (
    DOWNWARD, TRANSFER_Z,
    PandaController,
    grasp_and_place_with_pose,
    over_basket,
    rewind_arm,
    transfer_reachable,
    valid_grasp_pose,
)
from .vision import (
    GraspCandidates,
    GraspGenXSamplerPlanner,
    PerceptionError,
    Segmentation,
    build_segmenter,
    estimate_basket_floor,
    grasp_pinch,
    plan_grasp_candidates_from_segments,
    segmentation_overlay,
    verticalize_grasp,
)


# ---------------------------------------------------------------------------
# Tool schemas: these are what the LLM sees in its system prompt.
# Each schema follows the OpenAI function-calling JSON format.
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_scene_objects",
            "description": (
                "列出场景中所有可抓取物体的清单（相当于人类告诉你桌上有什么）："
                "名称、颜色、形状、尺寸和建议的 SAM3 提示词。不含位置——"
                "物体在哪里、怎么夹，需要你调用 capture_and_segment 用相机自己确认。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "capture_and_segment",
            "description": (
                "用摄像头拍摄一帧 RGB-D 图像，然后用 SAM3 按给定文本 prompt 分割目标物体和篮子。"
                "返回每个分割区域的像素数、bbox 和置信度。这是感知的第一步。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "SAM3 文本提示，描述要抓取的物体，如 'red object' 或 'blue cube'",
                    },
                    "basket_prompt": {
                        "type": "string",
                        "description": "篮子的文本提示（默认 'orange basket'，场景中的篮子是橙色方形容器）",
                        "default": "orange basket",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_grasps",
            "description": (
                "基于上一步的分割结果，用 GraspGenX 生成抓取候选位姿，再经物理可行性漏斗筛选。"
                "返回可执行候选的数量、排名和每个候选的摘要信息。"
                "必须先调用 capture_and_segment 才能使用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_downward": {
                        "type": "number",
                        "description": "接近轴最小向下分量（默认 0.60）",
                        "default": 0.60,
                    },
                    "max_lateral": {
                        "type": "number",
                        "description": "最大横向偏心距离（默认 0.010 m）",
                        "default": 0.010,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_grasp",
            "description": (
                "执行指定序号的抓取候选：机械臂移动到物体上方、下降、夹取、提起、转移到篮子上方、释放。"
                "成功返回放置信息；失败返回错误原因。"
                "必须先调用 plan_grasps 获得候选列表。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_index": {
                        "type": "integer",
                        "description": "要执行的候选序号（0 = 最优）",
                    },
                    "target_basket": {
                        "type": "string",
                        "description": "放置目标篮子: 'basket'(橙色,默认) 或 'basket_b'(蓝色)",
                        "default": "basket",
                    },
                },
                "required": ["candidate_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_success",
            "description": (
                "检查指定物体是否已成功放入指定篮子中（在篮内 XY 范围、高度合理、速度近零）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_name": {
                        "type": "string",
                        "description": "MuJoCo body 名称，如 'object_a' 或 'blue_cube'",
                    },
                    "basket_name": {
                        "type": "string",
                        "description": "目标篮子: 'basket'(橙色) 或 'basket_b'(蓝色)，默认 'basket'",
                        "default": "basket",
                    },
                },
                "required": ["object_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rewind_arm",
            "description": (
                "将机械臂回收到初始安全位置（keyframe），张开夹爪。"
                "抓取失败后使用此工具重置手臂状态再重试。不会移动桌上的物体。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ---------------------------------------------------------------------------
# Helper functions for visual description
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


# SAM3 understands simple visual words better than technical geometry terms.
_SAM3_PROMPT_MAP = {
    "box": "cube",
    "cylinder": "object",
    "sphere": "ball",
    "hexagonal prism": "block",
    "square frustum": "block",
    "triangular prism": "block",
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
        sam_threshold: float = 0.15,
        width: int = 640,
        height: int = 480,
        grasp_checkpoint: Path | None = None,
        grasp_assets: Path | None = None,
        grasp_gripper: str = "franka_panda",
        grasp_num_grasps: int = 100,
        grasp_topk: int = 100,
        viewer: bool = False,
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
        """Sync viewer at ~30fps based on simulation time (not every physics step)."""
        if self._viewer is not None:
            if not self._viewer.is_running():
                return  # viewer window was closed by user
            if self.data.time >= self._viewer_next_sync:
                self._viewer.sync()
                self._viewer_next_sync = self.data.time + 1.0 / 30.0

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

    def capture_and_segment(self, prompt: str, basket_prompt: str = "orange box") -> dict[str, Any]:
        """拍摄 RGB-D 帧并用 SAM3 分割目标物体和篮子。

        篮子只在首次调用时分割并缓存（因为物体放入篮子后会遮挡篮底，
        后续帧无法重新估计篮底位置）。后续调用只分割目标物体，复用缓存的 basket_floor。
        如果传入不同的 basket_prompt，则重新分割篮子。
        """
        frame = self.camera.capture()
        segmenter = self._get_segmenter(prompt, basket_prompt)

        # 每个篮子的 SAM3 底面估计只算一次（物体入篮后会遮挡篮底，无法重估）
        basket_floors = dict(self._cache.basket_floors)
        if basket_prompt not in basket_floors:
            # 分割目标 + 篮子（失败直接报错）
            segments = segmenter.segment(
                frame.rgb,
                prompts={"cube": prompt, "basket": basket_prompt},
            )
            basket_floors[basket_prompt] = estimate_basket_floor(
                frame, self.camera.calibration, segments["basket"])
        else:
            # 只分割目标物体，复用缓存的篮子底面
            segments = segmenter.segment(
                frame.rgb,
                names=("cube",),
                prompts={"cube": prompt},
            )
        basket_floor = basket_floors[basket_prompt]

        # 缓存结果供后续 plan_grasps 使用
        self._cache = _SegmentCache(
            frame=frame,
            segments=segments,
            basket_floor=basket_floor,
            basket_prompt=basket_prompt,
            basket_floors=basket_floors,
            target_body=self._resolve_target_body(segments["cube"], frame),
        )

        # 构建返回值
        result: dict[str, Any] = {"status": "ok", "prompt": prompt}
        for name, seg in segments.items():
            result[name] = {
                "mask_pixels": int(seg.mask.sum()),
                "bbox_xyxy": list(seg.bbox),
                "score": round(float(seg.score), 3),
            }
        result["basket_floor_xyz_m"] = [round(float(v), 4) for v in basket_floor]
        return result

    def plan_grasps(
        self,
        min_downward: float = 0.60,
        max_lateral: float = 0.010,
    ) -> dict[str, Any]:
        """基于缓存的分割结果生成并筛选抓取候选。"""
        if self._cache.frame is None or not self._cache.segments:
            return {"status": "error", "message": "必须先调用 capture_and_segment"}

        planner = self._get_planner()
        frame = self._cache.frame
        calibration = self.camera.calibration
        segments = self._cache.segments
        basket_floor = self._cache.basket_floor

        # 生成原始候选
        candidates = plan_grasp_candidates_from_segments(
            frame, calibration, segments, planner, target="cube"
        )
        self._cache.candidates = candidates

        # 物理可行性漏斗筛选（复用 cli.py 中的逻辑）
        executable = []
        for index, pose in enumerate(candidates.poses_base_tcp):
            vertical = verticalize_grasp(pose)
            if vertical is None:
                continue
            pinch = grasp_pinch(candidates.points_base, vertical, max_lateral=max_lateral)
            if pinch is None:
                continue
            shifted = vertical.copy()
            shifted[:3, 3] += pinch["shift_m"] * vertical[:3, 1]
            # 排除落在篮口附近的候选
            if np.linalg.norm(shifted[:2, 3] - np.asarray(basket_floor)[:2]) < 0.12:
                continue
            if not valid_grasp_pose(self.controller, shifted, min_downward=min_downward):
                continue
            if not transfer_reachable(self.controller, shifted,
                                      np.asarray(basket_floor)[:2], TRANSFER_Z):
                continue
            executable.append((index, shifted, pinch))

        self._cache.executable = executable

        # 按经验排序键排列
        if executable:
            observed_low = float(candidates.points_base[:, 2].min())
            observed_high = float(candidates.points_base[:, 2].max())
            body = max(observed_high - observed_low, 1e-3)
            mid_low, mid_high = observed_low + 0.25 * body, observed_low + 0.75 * body
            executable.sort(key=lambda item: (
                round(item[2]["lat_m"], 3),
                not (mid_low <= item[1][2, 3] <= mid_high),
                -round(item[2]["width_m"], 3),
                round(item[2]["penalty"], 2),
            ))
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
            "total_raw_candidates": len(candidates.scores),
            "executable_count": len(executable),
            "top_candidates": summaries,
            "hint": "用 execute_grasp(candidate_index=rank) 执行排名靠前的候选",
        }

    def execute_grasp(self, candidate_index: int = 0, target_basket: str = "basket") -> dict[str, Any]:
        """执行指定排名的抓取候选，放入指定篮子。"""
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
        _BASKET_PROMPTS = {"basket": "orange box", "basket_b": "blue box"}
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
        try:
            motions = grasp_and_place_with_pose(
                self.controller, pose, basket_floor,
                object_body=self._cache.target_body or "blue_cube",
                on_stage=None,
                speed_scale=0.6,  # 慢速执行，确保稳定
            )
            return {
                "status": "success",
                "message": "抓取并放置完成",
                "grasp_point_xyz": [round(float(v), 4) for v in pose[:3, 3]],
                "motion_stages": [m["stage"] for m in motions.get("motions", [])],
            }
        except RuntimeError as error:
            return {
                "status": "failed",
                "message": str(error),
                "hint": "可调用 rewind_arm 重置手臂，然后尝试下一个候选或重新感知",
            }

    def check_success(self, object_name: str = "blue_cube", basket_name: str = "") -> dict[str, Any]:
        """检查物体是否已在篮中（物理裁判，允许读 MuJoCo 真值）。

        basket_name 留空时自动检查所有篮子并报告物体实际所在的那个，避免
        LLM 漏传 basket_name 时默认查错篮子导致假阴性（物体明明在蓝篮却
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
        """Release simulation resources."""
        self.camera.close()
        if self._viewer is not None:
            self._viewer.close()
        if self._planner is not None:
            self._planner.close()
