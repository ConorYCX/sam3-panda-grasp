# MuJoCo Panda：SAM 3 + GraspGenX + LLM 智能体抓取放置

在 MuJoCo 仿真桌面上，用一台 Franka Panda 7-DOF 机械臂完成抓取放置任务。项目提供**两种运行方式**：

- **LLM 智能体（主推）**：用自然语言下指令（如"把红色物体放进橙色篮子，绿色圆柱放进蓝色篮子"），大模型按 ReAct 循环自主调用感知/规划/控制工具完成闭环，支持多物体分拣。
- **固定流水线 CLI**：命令行指定目标与提示词，跑"感知→定位→抓取→放置→评估"的确定性流程，含 heuristic（上表面中心竖直下抓）与 GraspGenX（6-DOF 学习抓取）两个后端。

感知前端是 **SAM 3 文本提示分割**：只向模型输入图像和文本，不用颜色阈值、不给前景点或输入框、不调用 Grounding DINO。所有三维长度单位为米，坐标系基于 Panda `link0`。

> 另一台电脑的安装、权重迁移与 GUI 启动详见 [SAM 3 部署说明](docs/deploy_sam3.md)；坐标数学与模块边界见 [架构说明](docs/architecture.md)；GraspGenX 后端见 [GraspGenX 抓取说明](docs/graspgenx_grasping.md)。

---

## 架构总览

五层单向依赖，上层调用下层，下层不感知上层：

```
用户自然语言指令
      │
      ▼
① 智能体层  agent.py        LLM 推理（ReAct: Thought→Action→Observation），决定下一步
      │ dispatch(工具名, 参数)
      ▼
② 工具层    tools.py        RobotTools 持有活仿真，暴露 6 个 JSON 工具给 LLM
      │
      ├──────────────┬──────────────┐
      ▼              ▼              ▼
③ 相机层 camera.py  ④ 感知层 vision.py  ⑤ 控制层 control.py
  RGB-D 采集+标定     SAM3 分割+3D 反投影   IK+轨迹跟踪+物理步进
      └──────────────┴──────────────┘
                     ▼
        MuJoCo 仿真 (assets/scene.xml)
```

另有旧流水线 `cli.py`（`python run.py` 入口）绕过 LLM 直接编排 ③④⑤ 层。工具层的设计原则是**纯追加、不修改旧流水线**，两条路径共用底层。所有重型依赖（mujoco / torch+sam3 / graspgenx / openai）均在函数体内惰性 import。

### 视觉与真值的边界（核心设计原则）

真实机器人没有"查询场景里有什么"的 API，只能靠相机看。本项目据此严格划分：

| 环节 | 数据来源 | 说明 |
|---|---|---|
| **物体清单**（有什么） | MuJoCo 真值 | `list_scene_objects` 相当于"人类监督者告诉智能体桌上有什么"，只给外观（名称/颜色/形状/尺寸/建议提示词），**刻意不给位置** |
| **定位/抓取/放置**（在哪里、怎么夹） | ✅ 纯视觉 | SAM3 掩码 → 深度反投影 → 点云/坐标，实测篮底估计误差约 0.2 mm，不读物体真值坐标 |
| **成功判定**（成没成） | MuJoCo 真值 | `check_success` 当"裁判"，符合"真值仅用于独立评估"的原则 |

---

## 场景内容

`assets/scene.xml` 当前包含 5 个自由刚体物体和 2 个篮子：

| body 名 | 外观 | 几何 | 建议 SAM3 提示词 |
|---|---|---|---|
| `blue_cube` | 蓝色正方体 4 cm | box | `blue cube` |
| `object_a` | 红色正六棱柱 | mesh | `red block` |
| `object_b` | 绿色圆柱 r=2.5 cm h=5 cm | cylinder | `green object` |
| `object_c` | 黄色正四棱台 | mesh | `yellow block` |
| `object_d` | 紫色正三棱柱 | mesh | `purple block` |

| 篮子 body | 颜色 | 位置 (x, y) | SAM3 提示词 |
|---|---|---|---|
| `basket` | 橙色 | 0.45, 0.20 | `orange box` |
| `basket_b` | 蓝色 | 0.75, 0.20 | `blue box` |

**SAM3 提示词经验**：英文、2-3 词、"颜色 + 形状"。篮子务必用 `box` 而非 `basket`/`container`/`bin`——实测 `orange box`/`blue box` 得分约 0.91，而 `basket` 仅约 0.15。几何术语要降级成 SAM3 认识的简单词（`hexagonal prism`→`block`、`cylinder`→`object`），`list_scene_objects` 的 `suggested_prompt` 已自动完成这一映射。因篮子得分偏低，`sam_threshold` 默认取 **0.15**。

---

## 快速开始

### 1. 安装环境与权重

SAM 3 要求 Python 3.12+、PyTorch 2.7+、CUDA GPU。本项目固定 PyTorch 2.10.0+cu128 / torchvision 0.25.0+cu128，支持 RTX 5080 Laptop 等 `sm_120` 架构。SAM 3 官方包要求 NumPy `<2`，故同步使用 NumPy 1.26.4、OpenCV 4.11.0.86。**建议为本项目新建独立环境**，不要与旧 SAM 1 项目混装。

```bash
conda create -n mujoco_sam3 python=3.12 pip -y --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate mujoco_sam3
python -I -m pip --isolated install --no-user -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 10
```

**SAM 3 权重需访问授权**：在 [facebook/sam3](https://huggingface.co/facebook/sam3) 获取权限后认证并下载（token 不要写进代码或发到聊天中，也可用环境变量 `HF_TOKEN`）：

```bash
hf auth login
python -I scripts/download_sam.py
```

不指定 `--checkpoint` 时，按顺序查找 `checkpoints/sam3.pt` → `checkpoints/sam3.safetensors` → `checkpoints/sam3-mirror/`。镜像 safetensors 权重（保留官方 `detector.*`/`tracker.*` 键名）、下载空间迁移与 SHA-256 校验细节见 [部署说明](docs/deploy_sam3.md)。

Agent 功能需额外安装可选依赖：

```bash
python -I -m pip install -e .[agent]     # 引入 openai>=1.0
```

### 2. 配置 LLM

三级优先级（高→低）：**命令行参数 > 环境变量 > 代码默认值**。

```bash
export AGENT_LLM_API_KEY="sk-your-key"
export AGENT_LLM_MODEL="qwen-plus"                                  # 可选
export AGENT_LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"  # 可选
```

默认指向通义千问 DashScope 兼容接口（`src/panda_pick_place/agent.py` 顶部的 `DEFAULT_LLM_*` 常量）。任何兼容 `/v1/chat/completions` 的后端（OpenAI、本地 Ollama 等）都可直接用，只需改 `BASE_URL`。

---

## 运行方式 A：LLM 智能体（主推）

```bash
# 先干跑检查环境（不发起 LLM 请求、不启动仿真）
python scripts/run_agent.py --instruction "把红色物体放进篮子里" --dry-run

# 单物体，带可视化窗口 + 实时播放
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" --viewer --realtime

# 多物体分拣到不同篮子
python scripts/run_agent.py \
  --instruction "把红色物体放进橙色篮子，绿色圆柱放进蓝色篮子" \
  --viewer --realtime

# 全部物体放进同一个篮子
python scripts/run_agent.py --instruction "把桌上所有物体都放进橙色篮子" --viewer --realtime
```

常用参数：`--max-steps`（最大推理步数，默认 15）、`--sam-threshold`（默认 0.15）、`--backend sam|color`、`--grasp-checkpoint`/`--grasp-assets`（GraspGenX 权重）、`--output`（日志目录，默认 `outputs/agent_demo`）。运行日志（每步 Thought/Action/Observation）落盘到 `outputs/agent_demo/agent_log.json`。

### 智能体可用的 6 个工具

| 工具 | 参数 | 作用 |
|---|---|---|
| `list_scene_objects` | 无 | 返回物体清单（有什么，**不含位置**） |
| `capture_and_segment` | `prompt`, `basket_prompt` | 拍照 + SAM3 分割物体与篮子，视觉定位 |
| `plan_grasps` | 无 | GraspGenX 生成候选 + 物理漏斗筛选 |
| `execute_grasp` | `candidate_index`, `target_basket` | 执行抓取并放入 `basket`/`basket_b` |
| `check_success` | `object_name`, `basket_name` | 裁判：物体是否静止在篮内 |
| `rewind_arm` | 无 | 平滑回收机械臂到安全位（失败重试用） |

标准流程：`list_scene_objects` →（匹配指令确定目标）→ `capture_and_segment` → `plan_grasps` → `execute_grasp` → `check_success`；失败则 `rewind_arm` 换下一个候选，连续 3 次失败重新感知。

---

## 运行方式 B：固定流水线 CLI

默认 heuristic 后端（单方块上表面中心竖直下抓）：

```bash
python run.py --backend sam --viewer --realtime --keep-open \
  --output outputs/gui_single --prompt "blue cube" --basket-prompt "orange box"
```

- `--prompt` 抓取目标短文本，`--basket-prompt` 目标筐短文本（默认 `basket`，建议显式写 `orange box`）。
- 无自然语言任务解析器——两个角色分别由这两个参数指定。
- `--perception-only` 只输出 RGB/深度/掩码/三维坐标不抓放；`--record` 无窗口录像输出 `overview.mp4`；`--sam-threshold` 调置信度阈值（严格 0~1）。
- 也可 `bash run_gui.sh --prompt "blue cube" --basket-prompt "orange box"`（已内置 `--viewer --realtime --keep-open`）。

### GraspGenX 学习抓取

`--grasp-backend graspgenx` 从 SAM 3 掩码反投影的点云生成 6-DOF 抓取，替代上表面中心抓取。依赖外部 `graspgenx` 包与权重（不在 `requirements.txt` 内），安装与候选过滤细节见 [GraspGenX 抓取说明](docs/graspgenx_grasping.md)。

```bash
# 单物体
python run.py --backend sam --grasp-backend graspgenx --object blue_cube \
  --prompt "blue cube" --basket-prompt "orange box" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --record --output outputs/graspgenx_single

# 多物体连续抓取（同进程顺序抓、场景不重置），带 GUI 动画
bash run_gui.sh --backend sam --basket-prompt "orange box" --grasp-backend graspgenx \
  --grasp-sequence "object_a:red block" "object_b:green object" \
    "object_c:yellow block" "object_d:purple block" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/graspgenx_sequence_gui
```

`--grasp-sequence` 每项写成 `BODY:PROMPT`，只与 `--grasp-backend graspgenx` + `--backend sam` 组合使用；未给 `--prompt` 时用第一条的 PROMPT 构建段器。每个物体抓取前重新拍照并按自己的提示词分割，某个物体抓不起来只记入 `result.json` 的 `left_on_table`，不影响后续。**多物体建议 `--width 960 --height 720`**：GraspGenX 要求物体点云至少 100 点，640×480 下窄体会直接失败。

---

## 感知流程细节

1. `Sam3Processor.set_image()` 对当前 RGB 计算一次图像特征（PIL RGB，保留正确宽高）。
2. 对抓取目标和筐分别 `set_text_prompt()`，两次查询之间清除前一次提示与结果。
3. 每个角色选满足置信度阈值且至少 24 像素的最高分实例。
4. 用掩码中的有效深度反投影到 `link0` 基座系；物体点云交给 GraspGenX，启发式路径压成顶面中心单点 `Coor1`。
5. 用筐沿三维边界得 XY 中心，采样筐内底面得 `Coor2`；物体遮挡、深度无效或底面不稳定时明确报错（`PerceptionError`）。

**篮子掩码只估一次**：相机与篮子静止，物体入篮后会遮挡篮底，故首次分割并缓存 `basket_floor`，后续只重分割目标物体、复用缓存。任何移动相机或需重估篮底的扩展都必须打破这个复用分支。

`targets.json` / `result.json` 记录 `model: sam3`、实际设备、权重路径、`model_inputs: ["rgb_image", "text"]` 与两条文本提示。

---

## 修改场景

修改 `assets/scene.xml` 中物体 body 的 `pos` 时，**必须同步修改 `home` 关键帧 `qpos` 中对应的 7 项**（XYZ + 四元数），否则启动加载关键帧会覆盖 body 的 `pos`。

`qpos` 共 **44 项**，顺序为：7 个臂关节 + 2 个夹爪 + 5 个自由刚体（`blue_cube`、`object_a`~`object_d`）各 7 项。桌面为 Z=0，`blue_cube` 边长 0.04 m，默认位置 `(0.45, -0.18, 0.0205)`。物体网格与元数据在 `assets/meshes/`（`objects_meta.json` 记录来源、PCA 方向、尺寸、质量等）。

无需改 XML 即可指定初始中心并显示 GUI：

```bash
python -I scripts/validate_positions.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange box" --checkpoint checkpoints/sam3-mirror \
  --cube-xyz 0.18 -0.18 0.0205 --viewer --realtime --keep-open --output outputs/single_custom_gui
```

`--cube-xyz` 只初始化仿真位置，不传给 SAM 3。批量坐标验证用 `--positions-file configs/validation_10.json`。

---

## 输出与测试

输出目录含 RGB、米制深度、标定、掩码、文本提示、感知坐标、阶段截图、真实接触与最终放置评估；`--record` 额外存 `overview.mp4`。GraspGenX 多物体模式为每个物体存 `result_{body}.json`、`grasp_candidates_{body}.json` 与阶段截图，聚合 `result.json` 记录 `placed`/`left_on_table`/`objects`。智能体模式存 `agent_log.json`（完整 ReAct 轨迹）。

```bash
# 禁止加载系统 ROS 等外部 pytest 插件，离屏渲染跑测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -I -m pytest -q
```

文本适配测试用接口替身验证提示与掩码流转、用合成 RGB-D 检查三维坐标，不能代替真实 SAM 3 权重推理；真实接触测试覆盖控制器。当前迁移的实际验证结果与限制见 [SAM 3 迁移记录](docs/sam3_migration.md)。历史性的 [SAM 1 GPU 记录](docs/gpu_validation.md)、[10 位置抓放验收](docs/optimization_20261017.md) **不作为 SAM 3 检测或抓放成功率证明**。

---

## 许可与来源

机器人来自 [MuJoCo Menagerie 官方 Panda 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)，来源、许可证与资产校验见 [第三方说明](assets/THIRD_PARTY.md)。SAM 3 代码与权重遵循 [官方 SAM 许可证](https://github.com/facebookresearch/sam3/blob/main/LICENSE)。
