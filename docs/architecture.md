# 架构与坐标约定

本文说明项目的模块划分、视觉到三维坐标的换算、机械臂控制与两类抓取执行路径，以及智能体层的视觉/真值边界。

项目把**感知、坐标变换、运动控制、物理评估**分开：运动目标全部来自相机 RGB-D 图像与模型推理；仿真物体真值只用于定位误差统计、重试位移检测和最终放置验收。相机内参/位姿与机器人运动学参数是仿真环境提供的已知量。

```mermaid
flowchart LR
    Scene[MuJoCo 场景] --> RGBD[固定相机 RGB 与深度]
    Scene --> Calib[相机内参及外参]
    Text[文本提示 prompt / basket-prompt] --> SAM[SAM 3 文本分割]
    RGBD --> SAM
    Text --> COL[颜色分割 ColorSegmenter]
    RGBD --> COL
    SAM --> Points[深度反投影与平面中心]
    COL --> Points
    Calib --> Points
    Points --> Targets[Coor1 与 Coor2 启发式目标]
    Targets --> IK[姿态约束 IK 与轨迹插值]
    SAM --> Cloud[目标可见表面点云]
    COL --> Cloud
    RGBD --> Cloud
    Calib --> Cloud
    Cloud --> GGX[GraspGenX 6-DOF 抓取候选]
    GGX --> Filters[竖直化、捏合、桌面与筐沿、搬运可达过滤]
    Filters --> IK
    IK --> Control[关节位置控制与夹爪控制]
    Control --> Physics[MuJoCo 接触与摩擦]
    Physics --> Scene
    Scene --> Eval[真值仅用于误差、位移与最终放置裁判]
```

## 1. 模块边界

| 模块 | 主要接口 | 职责 |
| --- | --- | --- |
| `camera.py` | `RGBDCamera.capture()` | 同一仿真时刻采集 `RGBDFrame(rgb, depth)` |
| `camera.py` | `CameraCalibration.from_mujoco()` | 计算内参 `K` 和外参 `T_base_camera` |
| `camera.py` | `backproject()`、`project()` | 像素/米制深度与基座三维坐标互换 |
| `vision.py` | `build_segmenter()` | 按参数创建 `SAMSegmenter`（`sam`）或 `ColorSegmenter`（`color`） |
| `vision.py` | `SAMSegmenter.segment()` | 对单张 RGB 提一次特征，按 `prompts` 覆盖逐条文本查询并选出目标掩码 |
| `vision.py` | `locate_targets()` | 从图像、标定和掩码计算 `Coor1`、`Coor2`（`TargetCoordinates`） |
| `vision.py` | `GraspGenXSamplerPlanner.plan()`、`plan_grasp_candidates_from_segments()` | 目标点云到 6 自由度抓取候选（GraspGenX 扩散采样 + 判别器打分） |
| `vision.py` | `verticalize_grasp()`、`grasp_pinch()`、`estimate_basket_floor()` | 抓取姿态竖直化、捏合弦宽校验与篮底高度估计 |
| `vision.py` | `select_executable_grasps()` | 候选漏斗与排序，固定流水线与智能体工具层共用同一实现 |
| `control.py` | `PandaController.solve_ik()`、`move()` | 姿态约束逆运动学与平滑位置控制 |
| `control.py` | `grasp_and_place_with_pose()`、`transfer_reachable()`、`return_home()`、`rewind_arm()` | 按候选位姿抓放、搬运可达预检、平滑抬升回起点、只回卷机械臂与手指的兜底 |
| `control.py` | `pick_and_place()` | 启发式预抓取、下降、闭合、抬升、转移、释放与撤离 |
| `cli.py` | `main()`、`run()`、`_run_graspgenx()` | 参数校验、资源上下文、GraspGenX 编排、多物体序列与结果输出 |
| `cli.py` | `evaluate_success()`、`evaluate_object_in_basket()` | 基于仿真状态的最终放置物理判定 |
| `tools.py` | `RobotTools` 六个工具方法 | 为智能体封装清单、分割、规划、执行、裁判、回卷；内部用 `_SegmentCache` 缓存当前帧、候选与各篮子底面，抓取后把缓存标记为过期并拒绝继续规划；可选按仿真时间录像并保存每次拍照的 RGB 与分割叠加图 |
| `agent.py` | `LLMClient`、`agent_loop()`、`load_env_file()` | OpenAI 兼容接口客户端、ReAct 循环、步数上限控制与 `.env` 加载；循环层强制「抓取后必须先 `check_success` 确认同一物体」，违规动作不执行工具 |

### 视觉与真值的边界

- `vision.py` 不接收 `MjModel` 或 `MjData`，不能查询物体或篮子的真值位姿，也不读取 MuJoCo 的几何分割 ID。
- 启发式路径的 `pick_and_place()` 只接收感知得到的两个三维坐标与已知方块边长；运行时的接触传感器只用于判断手指是否夹住/滑落，不用于替代视觉定位。
- 智能体工具层中：
  - `list_scene_objects` 只读取自由刚体的外观元信息（名称、颜色、形状、尺寸、`suggested_prompt`），**刻意不返回位置坐标**。
  - 定位、篮底估计、点云与抓取位姿全部来自相机 RGB-D 与分割模型。工具内部 `_resolve_target_body` 会用掩码质心反查最接近的刚体名称，仅供裁判工具 `check_success` 核对名字使用，不参与运动计算。
  - `check_success` 读取物体在指定篮子内的物理状态做独立裁判。智能体最终 `success` 只认裁判结果：执行过抓取的每个物体都要被确认入篮，且没有任何物体最近一次裁判为失败；LLM 文本自述只用于识别它自己声明的失败。

`GraspGenXSamplerPlanner` 对 GraspGenX 的导入是惰性的：未安装 `graspgenx` 包时，纯 SAM 3（`heuristic`）和纯颜色基线仍可正常使用。

## 2. 坐标系与相机标定

长度单位为米，关节角单位为弧度。`base` 指 Panda 的 `link0`；默认场景中它与 MuJoCo 世界坐标系重合，桌面为 `z=0`。TCP site 定义在 `hand` 局部 `(0, 0, 0.1034)` 处，对应两指指腹附近的夹持中心。

相机为透视相机，默认 `W=640`、`H=480`、`fovy=50°`（可通过 `--width`、`--height` 调整分辨率）。内参按像素中心计算：

```text
f = (H / 2) / tan(fovy / 2)
cx = (W - 1) / 2
cy = (H - 1) / 2

K = [[f, 0, cx],
     [0, f, cy],
     [0, 0,  1]]
```

MuJoCo 相机局部坐标轴为 `+X` 向右、`+Y` 向上、沿 `-Z` 观察；OpenCV 图像约定为 `+X` 向右、`+Y` 向下、沿 `+Z` 向前。因此在 MuJoCo 相机旋转矩阵后需右乘 `diag(1,-1,-1)`。详见 [MuJoCo 相机文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera)。

设 `R_world_base`、`p_world_base` 为机器人基座位姿，`R_world_mjcam`、`p_world_camera` 为相机位姿，则：

```text
R_base_camera = R_world_base.T @ R_world_mjcam @ diag(1, -1, -1)
t_base_camera = R_world_base.T @ (p_world_camera - p_world_base)

T_base_camera = [[R_base_camera, t_base_camera],
                 [0, 0, 0, 1]]
```

`T_base_camera` 表示“OpenCV 相机坐标 → 机器人基座坐标”。默认场景中 `R_base_camera=diag(1,-1,-1)`、`t_base_camera=(0.40, 0, 1.35)`，相机光轴沿基座 `(0,0,-1)` 竖直向下。

深度 `d` 是沿相机光轴方向的轴向深度（不是到光心的欧氏距离）。像素 `(u, v)` 的反投影为：

```text
p_camera = ((u - cx) * d / fx, (v - cy) * d / fy, d)
p_base   = R_base_camera @ p_camera + t_base_camera
```

`backproject(pixels_uv, depth)` 支持单点和批量输入（深度须有限且为正），`project(points_base)` 返回 `(pixels_uv, axial_depth)`。仿真使用精确相机位姿计算外参，不含标定误差、深度噪声或畸变；迁移到真实 RGB-D 相机时，需用实际内参和外参标定结果替换，并保持矩阵方向与单位一致。

## 3. 分割与三维目标中心

### 分割后端

- **`sam`（SAM 3 文本分割）**：只向模型输入 RGB 图像和 `--prompt` / `--basket-prompt` 文本，不拼接颜色阈值、不给框/点前景点提示，也不使用 Grounding DINO。同一张 RGB 只计算一次图像特征，随后每条文本查询前调用 `reset_all_prompts` 清除前次提示再 `set_text_prompt`。每个槽位在置信度 `score >= sam_threshold` 且掩码像素数不少于 24 的候选实例中取分数最高者。找不到合格实例时抛出 `PerceptionError`，不静默回退到颜色分割。文本原样送入模型，命令式自然语言解析由上层智能体负责。
  - **槽位命名约定**：内部 `segments` 字典的键固定使用 `"cube"` 表示抓取目标（历史命名），抓不规则物体时同样叫 `"cube"`；物体语义完全由当次传入的 `prompts={"cube": 本次文本}` 决定，`Segmentation.prompt` 记录实际生效的文本。
- **`color`（颜色分割基线）**：`ColorSegmenter` 用 HSV/RGB 颜色规则定位蓝色方块和橙色篮子，不加载任何神经网络权重。它既可以单独配合 `heuristic` 做控制诊断，也可以作为模式 ②（`--backend color --grasp-backend graspgenx`）为 GraspGenX 提供掩码来源。颜色掩码只覆盖蓝方块与橙篮两个固定颜色规则（蓝方块要求纯饱和蓝），所以它适合“蓝方块 → 橙篮”，不适合任意文本指定的多颜色物体。

### `Coor1` 与 `Coor2` 计算

- `Coor1`（抓取目标上表面中心）：
  1. 提取目标掩码内的有效米制深度并反投影到基座系。
  2. 用高度分位数识别上表面，保留水平面容差内的点。
  3. 对保留点各坐标求中位数。
- `Coor2`（目标篮子内底面中心）：
  1. 将篮子掩码内有效深度反投影，按高度分位数提取水平篮沿。
  2. 由篮沿三维点的稳健 XY 包围范围得到篮子水平中心。
  3. 在篮图像包围盒中心的小区域取深度中位数，确认深度分布平稳并反投影得到底面高度 Z。
  4. 组合三维篮沿的 XY 中心与底面 Z。篮子底面必须低于篮沿，否则报错。

XY 中心使用三维篮沿范围而非篮沿像素中心，是因为透视俯视下篮沿像素中心和篮底像素中心投影位置不同，直接混用会引入水平偏差。该方法适用于当前固定俯视相机、空篮和水平底面场景；篮底被遮挡后的重估问题由调用方（多物体序列和智能体缓存）避免。

## 4. 机械臂控制

Panda 保留官方 7 个关节的位置执行器 `actuator1..7`，`actuator8` 驱动联动夹爪（命令 `255` 张开、`0` 闭合），两指由官方等式约束保持同步。

- **逆运动学**：在独立 `MjData` 上计算位置误差、旋转误差与 TCP 雅可比，用阻尼最小二乘迭代并限制关节范围（每路点最多 350 次迭代）。启发式路径的基准 TCP 目标姿态在基座系为 `diag(1,-1,-1)`；抓取中心 XY 半径小于 0.30 m 时绕基座 Y 轴向外倾斜 45°，转移向篮子时恢复竖直。
- **轨迹生成**：笛卡尔空间五次插值生成路点，逐点 IK 求解并全部预解成功后才推进物理仿真。物理步长 `0.002 s`，位置控制指令约每 `0.02 s` 更新一次，并施加 `qfrc_bias` 补偿重力与科氏项。
- **启发式抓放**：抓取中心为 `Coor1` 减去半个方块高度；释放中心为 `Coor2` 加上半个方块高度和 `0.035 m` 离底间隙。默认转移安全高度 `0.28 m`（高于 `0.10 m` 篮沿）。闭合后要求两指均有接触，抬升后复查接触；超出工作空间（大致 `0.15 < x < 0.75`、`|y| < 0.45`、`-0.02 < z < 0.16`）、IK 失败、跟踪误差超限或滑落均会终止并报错。
- **位姿抓放（GraspGenX）**：`grasp_and_place_with_pose()` 按候选 4×4 位姿接近与下降，用 `close_until_contact()` 渐进闭合至出现接触，抬升、搬运、下放过程中检查接触状态。每次尝试结束（成功或失败）都调用 `return_home()`：先张开夹爪，竖直抬升到安全高度，再按仿真时间平滑移动回 keyframe `home` 位姿，不再瞬移。`rewind_arm()` 仅在平滑路径不可达时作为兜底：只恢复 7 个臂关节和 2 根手指的关节位置/速度并对齐 `data.ctrl`，**跳过所有 `mjJNT_FREE` 自由关节**，因此物体保持物理给出的真实位置，不会出现整场景 keyframe 复位导致的“物体瞬移回初始点”。固定流水线与智能体工具层调用它时都用 `speed_scale=1.0`，单次抓放约 14–15 s 仿真时间。

## 5. GraspGenX 抓取与多物体序列

`--grasp-backend graspgenx` 复用前端掩码和相机标定，把抓取点与朝向交给 GraspGenX 生成：

1. 目标掩码与有效深度反投影得到 `link0` 系下的可见表面点云（`extract_object_point_cloud()`，超过上限会等间隔下采样）。
2. GraspGenX 生成 6-DOF 候选与判别器分数，经 `GRASP_TO_TCP` 转为 Panda `tcp` site 位姿（GraspGenX 沿 +X 闭合，Panda 手沿 +Y 闭合，故先绕 Z 转 90° 再叠加 `(0,0,0.1034)` 偏移）。
3. 候选过滤与排序全部在 `select_executable_grasps()` 里完成，固定流水线与智能体工具层调用同一个函数：竖直化接近轴 → 凸包捏合弦宽与居中校验 → 剔除篮占地 0.12 m 内候选 → `valid_grasp_pose()` 检查 IK、向下分量与桌面间隙 → `transfer_reachable()` 从抓取 IK 解链式预检篮上方航点可达性 → 按居中偏差、物体中段高度、弦宽排序。函数同时返回各环节的淘汰计数，运行没有可执行候选时能直接说明原因。

`--grasp-sequence BODY:PROMPT ...` 在同一进程内按顺序抓取多个物体，场景不重置：

- 每个目标结束后（成功、跳过或抛错）都调用 `return_home()` 抬升并回到 `home`，下一个目标采集新 RGB-D 时俯视相机无遮挡。
- 篮掩码与篮底坐标只在首帧测量一次并全程复用，避免把篮内已有物体的顶面当成篮底。
- 后续目标用 `segment(rgb, names=("cube",), prompts={"cube": 当前提示词})` 逐次覆盖文本查询，SAM 3 权重只加载一次。
- 单个目标感知失败或尝试耗尽只记入聚合结果的 `left_on_table`，继续处理后续目标。

## 6. 场景资产与修改方式

主场景为 `assets/scene.xml`，通过 `assets/panda_scene.xml` 引入官方 Panda 模型。`panda_scene.xml` 由 `scripts/download_assets.py` 生成（补 `tcp` site、指腹摩擦等），如需调整应修改脚本中的 `prepare_scene_include()` 后重新运行；桌子、篮子、相机和物体参数直接在 `scene.xml` 修改。

| 参数 | 默认值 |
| --- | --- |
| 蓝方块 `blue_cube` 边长 / 质量 | `0.04 m` / `0.055 kg` |
| 蓝方块初始中心 | `(0.45, -0.18, 0.0205) m`（启动后自由落稳） |
| 几何物体 | `object_a`（红六棱柱）、`object_b`（绿圆柱）、`object_c`（黄四棱台）、`object_d`（紫三棱柱），尺寸约 4–5 cm，质量均 `0.05 kg` |
| 橙篮 `basket` 中心 / 内底面 Z | XY `(0.45, 0.20)` m，内底面 Z 约 `0.015 m` |
| 黑篮 `basket_b` 中心 | XY `(0.75, 0.20)` m，规格与橙篮相同（黑色材质 `basket_black`，避免与蓝方块撞色） |
| 篮内侧半宽 / 篮沿高度 | `0.085 m` / `0.10 m` |
| TCP 局部位置 | `hand` 下 `(0, 0, 0.1034) m` |
| 积分器 / 物理时间步长 | `implicitfast` / `0.002 s` |

两个篮子都是由一块底板和四面墙组成的五面敞口容器（不是实心盒）。场景共 5 个自由刚体，均有自由关节；运行中只通过接触动力学移动，不改写自由刚体 `qpos`、不使用 mocap 或 weld。

修改物体初始位置时，需同时更新 `scene.xml` 中 body 的 `pos` 和 `<keyframe name="home">` 里对应的 7 个数值（XYZ + 四元数），否则加载 `home` 关键帧会覆盖新位置。`home` 的 `qpos` 共 **44 项**：7 个臂关节 + 2 个夹爪关节 + `blue_cube` 和 `object_a`~`object_d` 各 7 项。也可不修改 XML，直接用 `scripts/validate_positions.py --cube-xyz X Y Z`（支持重复传入多个位置、`--positions-file` 批量列表和 `--width/--height`）做位置验收。

## 7. 输出文件与成功判定

- **启发式路径**：`calibration.json`、`targets.json`、`segmentation.png`、掩码 `.npy`、`perception_evaluation.json`（真值误差）、各阶段截图与 `result.json`。`evaluate_success()` 检查方块完整包围盒在篮内、方块底面与篮底高度差小于 `0.006 m`、平移速度低于 `0.03 m/s`。
- **GraspGenX 路径**：不计算 `Coor1`，保存 `grasp_candidates.json`、`grasp_attempts.json`（重规划时另有 `_roundN` 文件）；多物体模式每个目标带 `_{body}` 后缀另存一套，并写聚合 `result.json`（含 `success`、`placed`、`left_on_table`、`objects`）。成功判定用 `evaluate_object_in_basket()`：物体中心在篮内壁范围内、相对篮底高度在 `-0.02..0.12 m`、速度低于 `0.05 m/s`（不规则物体没有可靠的轴对齐包围盒）。
- **智能体路径**：`agent_log.json` 记录指令、每步 Thought/Action/Observation 与该步工具执行前后的录像帧号 `frame_start` / `frame_end`（未录像时为 0）、最终 `success`，以及 `confirmed_objects` / `unconfirmed_objects` / `rejected_objects`（已确认入篮、抓过但未确认、最近一次裁判失败的物体）；加 `--record` 时额外输出 `overview.mp4`（640×480、20 fps，按仿真时间取帧）、`overview_final.png` 以及每次拍照的 `capture_NN_rgb.png` / `capture_NN_segmentation.png`。进程退出码：`run.py` 全部成功为 `0`、多物体部分成功或未达标为 `2`、异常为 `1`；`run_agent.py` 全部目标确认入篮为 `0`、否则为 `2`。`scripts/annotate_agent_video.py --log agent_log.json --video overview.mp4 --output annotated.mp4` 按帧号把每步的 Action / Thought / Observation 画到画面右侧的终端面板，文字逐行出现（`--line-interval`）并在每步结束后停顿（`--hold`），README 的演示动图即由它生成。
- `--perception-only` 只验证感知链路、不执行机械臂动作；`--record` 在无窗口下额外输出 `overview.mp4`（640×480、20 fps），两个入口都支持。对比实验建议使用独立的 `--output` 目录并保存对应运行日志。

## 8. 运行精度与显存

SAM 3 权重先在 CPU 加载，转换为半精度后移到 CUDA 设备，推理时使用 autocast（BF16/FP16）与复数位置编码/FP32 归一化参数保留策略；MuJoCo 动力学和相机几何计算在 CPU 上进行。SAM 3 与 GraspGenX 同时驻留建议 ≥ 8 GB 显存。模型加载和推理都在 Python 3.12+ 环境进行，固定依赖见根目录 `requirements.txt`。
