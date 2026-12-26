# 架构与坐标约定

项目把感知、坐标变换、控制和评估分开。运动目标来自图像感知；仿真物体真值用于误差统计和结果验收。相机位姿与机器人运动学是仿真提供的已知参数。

```mermaid
flowchart LR
    Scene[MuJoCo 场景] --> RGBD[固定相机 RGB 与深度]
    Scene --> Calib[相机内参及外参]
    Text[启动参数 prompt 与 basket-prompt] --> SAM[SAM 3 文本分割]
    RGBD --> SAM
    SAM --> Points[深度反投影与平面中心]
    Calib --> Points
    Points --> Targets[Coor1 与 Coor2]
    Targets --> IK[姿态约束 IK 与轨迹插值]
    SAM --> Cloud[完整可见表面点云]
    RGBD --> Cloud
    Calib --> Cloud
    Cloud --> GGX[GraspGenX 6-DOF 抓取候选]
    GGX --> Filters[竖直化、捏合、桌面与筐沿、搬运可达过滤]
    Filters --> IK
    IK --> Control[关节位置控制与夹爪控制]
    Control --> Physics[MuJoCo 接触与摩擦]
    Physics --> Scene
    Scene --> Eval[真值仅用于误差及最终放置评估]
```

## 模块边界

| 模块 | 主要接口 | 职责 |
| --- | --- | --- |
| `camera.py` | `RGBDCamera.capture()` | 同一仿真时刻采集 `RGBDFrame(rgb, depth)` |
| `camera.py` | `CameraCalibration.from_mujoco()` | 计算 `K` 和 `T_base_camera` |
| `camera.py` | `backproject()`、`project()` | 像素/米制深度与基座三维坐标互换 |
| `vision.py` | `build_segmenter()` | 按参数创建 `SAMSegmenter` 或显式颜色基线 |
| `vision.py` | `locate_targets()` | 从图像、标定和掩码计算 `TargetCoordinates` |
| `vision.py` | `GraspGenXSamplerPlanner.plan()`、`plan_grasp_candidates_from_segments()` | 可见表面点云到 6 自由度抓取候选（GraspGenX） |
| `vision.py` | `verticalize_grasp()`、`grasp_pinch()`、`estimate_basket_floor()` | 桌面可执行的竖直抓取、捏合校验与筐底估计 |
| `control.py` | `PandaController.solve_ik()`、`move()` | 朝下姿态约束逆解与平滑位置控制 |
| `control.py` | `grasp_and_place_with_pose()`、`transfer_reachable()`、`rewind_arm()` | 按候选位姿执行抓放、搬运可达预检与只回卷机械臂 |
| `control.py` | `pick_and_place()` | 预抓取、下降、闭合、抬升、转移、释放与撤离 |
| `cli.py` | `main()`、`run()` | 参数、上下文资源、输出、窗口与录像 |
| `cli.py` | `evaluate_success()` | 用仿真状态评估最终放置 |
| `cli.py` | `_run_graspgenx()`、`grasp_sequence_targets()` | GraspGenX 抓取编排与多物体序列解析 |

`vision.py` 不接收 `MjModel` 或 `MjData`，不能查询方块、筐的真值位姿或 MuJoCo 分割 ID。`pick_and_place()` 接收感知得到的两个坐标及已知方块尺寸。运行时的接触状态用于判断是否夹住或滑落，不用于替代视觉定位。

`GraspGenXSamplerPlanner` 的重依赖导入是惰性的，解释器里没装 GraspGenX 也能使用默认的 `--grasp-backend heuristic` 路径。

## 坐标与相机标定

所有长度以米表示，关节角以弧度表示。`base` 为 Panda 的 `link0`；当前场景令它与世界坐标系重合，桌面为 `z=0`。TCP site 位于 `hand` 的局部 `(0,0,0.1034)`，对应两指指腹附近的夹持中心。

相机为透视模型，默认 `W=640`、`H=480`、`fovy=50°`，内参按像素中心计算：

```text
f = (H / 2) / tan(fovy / 2)
cx = (W - 1) / 2
cy = (H - 1) / 2

K = [[f, 0, cx],
     [0, f, cy],
     [0, 0,  1]]
```

MuJoCo 相机局部 `+X` 向右、`+Y` 向上、沿 `-Z` 观察。图像处理统一使用 OpenCV 的 `+X` 向右、`+Y` 向下、`+Z` 向前。因此要在 MuJoCo 相机旋转后乘 `diag(1,-1,-1)`。该约定见 [MuJoCo 相机文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera)。

设 `R_world_base`、`p_world_base` 是机器人基座位姿，`R_world_mjcam`、`p_world_camera` 是相机位姿，则：

```text
R_base_camera = R_world_base.T @ R_world_mjcam @ diag(1, -1, -1)
t_base_camera = R_world_base.T @ (p_world_camera - p_world_base)

T_base_camera = [[R_base_camera, t_base_camera],
                 [0, 0, 0, 1]]
```

`T_base_camera` 的方向是“OpenCV 相机坐标 → 机器人基座坐标”。默认场景有 `R_base_camera=diag(1,-1,-1)`、`t_base_camera=(0.40,0,1.35)`。相机光轴在基座坐标下为 `(0,0,-1)`，与桌面法线平行。

深度 `d` 是相机光轴方向的米制深度，而非到光心的欧氏距离。像素 `(u,v)` 的反投影为：

```text
p_camera = ((u-cx)*d/fx, (v-cy)*d/fy, d)
p_base = R_base_camera @ p_camera + t_base_camera
```

`project(points_base)` 返回 `(pixels_uv, axial_depth)` 两个数组。`backproject(pixels_uv, depth)` 支持单点或批量点；输入深度必须有限且为正数。

这里使用仿真的精确位姿计算外参，没有加入标定误差、深度噪声、镜头畸变，也没有实现实体标定板采集流程。迁移到真实 RGB-D 相机时，需要用实际内参与相机到基座的标定结果替换这部分数据，同时保持上述矩阵方向和单位。

## SAM 与三维目标中心

[SAM 3 官方接口](https://github.com/facebookresearch/sam3) 支持文本提示。本项目通过 `--prompt`、`--basket-prompt` 分别传入抓取目标和筐的文字描述。SAM 3 后端不调用颜色阈值，不生成前景点或输入包围框，也不使用 Grounding DINO。

SAM 3 对同一张 RGB 仅计算一次图像特征，然后分别执行两个文本查询。查询间清除前次提示，每个角色使用符合置信度阈值、至少 24 像素的最高分模型实例。最终包围框从模型输出掩码计算，仅用于结果记录和底面采样；不会作为模型的几何提示。没有检测到有效目标时抛出 `PerceptionError`，不自动退回颜色基线。

文本提示按原样传入模型，命令式自然语言的任务解析不在当前接口范围。`--backend color` 保留为显式的独立几何/控制诊断基线，不参与 SAM 3 推理。

`Coor1` 的计算：

1. 提取方块掩码内的有效米制深度，反投影到基座坐标系。
2. 用高度分位数识别上表面，保留位于该水平面容差内的点。
3. 对上表面点求各坐标的中位数，得到上表面中心。

`Coor2` 的计算：

1. 将筐掩码内的有效深度反投影，按高度分位数提取水平筐沿。
2. 由筐沿三维点的稳健 XY 包围范围得到筐的水平中心。
3. 在筐图像包围框中心的小区域取得深度中位数，检查深度分布是否平稳，并反投影得到底面高度 Z。
4. 合并三维筐沿的 XY 中心与底面 Z，得到筐内底面中心。

XY 中心使用筐沿的三维范围，是因为透视相机下，筐沿图像中心和底面图像中心并不相同；直接用筐沿的像素中心和底面深度反投影，会引入水平坐标偏差。底面还需低于筐沿，否则报错。

这两个估计适用于当前固定俯视、轴对齐方块、空筐和水平底面的场景。筐中心被其他物体遮挡、目标旋转造成几何歧义或多个同色目标出现时，需要扩展目标选择及几何拟合。诊断信息包括方块上表面点数、平面高度标准差、筐中心像素和底面深度范围。

## 机械臂控制

Panda 保留官方 7 个关节的位置执行器 `actuator1..7`；`actuator8` 驱动联动夹爪，命令 `255` 张开、`0` 闭合。夹爪的两指仍由官方关节等式约束保持同步，该约束只作用于两根手指。

逆运动学在独立 `MjData` 中使用位置误差与旋转误差、TCP 雅可比、阻尼最小二乘更新，并限制关节范围。默认 TCP 目标姿态在基座系中为 `diag(1,-1,-1)`。抓取中心 XY 半径小于 0.30 m 时，绕基座 Y 轴向外倾斜 45°，保持夹爪闭合方向与方块侧面对应；靠近、下降、抬升保持该姿态，向筐转移时恢复竖直。运动轨迹按五次插值生成笛卡尔路点，每个路点通过 IK 变为关节目标；物理仿真步长为 `0.002 s`，位置指令约每 `0.02 s` 更新。每个 IK 路点最多迭代 350 次；每段轨迹在独立 IK 数据中全部预求解，全部可解后才推进仿真。机械臂关节施加 `qfrc_bias` 补偿重力和科氏项。

抓取中心由 `Coor1` 减去半个方块高度得到；释放中心由 `Coor2` 加上半个方块高度和 `0.035 m` 离底间隙得到。默认安全高度为 `0.28 m`，高于 `0.10 m` 的筐沿。转移时先抬升、后水平移动；靠近目标和离开目标均使用竖直路径。

夹爪闭合后要求两根手指都与方块接触；抬升后再次检查接触。若逆解失败、跟踪误差超过阈值、目标超出配置的桌面范围或方块滑落，流程终止并写入错误信息。这是针对当前场景的分段轨迹，没有通用碰撞规划器。

## GraspGenX 抓取路径

`--grasp-backend graspgenx` 保留同一套感知与执行，只把“上表面中心 + 竖直下抓”替换为 GraspGenX 生成的 6 自由度位姿。当前 `graspgenx` 路径仍在 `cli.py` 的 `_run_graspgenx()` 内编排，不改变 heuristic 的 `pick_and_place()`。安装、参数与实测限制见 [GraspGenX 抓取说明](graspgenx_grasping.md)。

流程为：SAM 3 目标掩码 → 掩码内有效深度反投影得到 `link0` 下的完整可见表面点云 → GraspGenX 扩散采样与判别器排序 → 候选过滤 → `grasp_and_place_with_pose()` 执行。位姿是 Panda `tcp` site 的 4×4 齐次矩阵，由 GraspGenX 抓取坐标系经 `GRASP_TO_TCP` 换算：GraspGenX 沿 +X 闭合，Panda 手沿 +Y 闭合，因此先绕 Z 转 90°，再叠加 `(0, 0, 0.1034) m` 的 hand→tcp 偏移。矩阵各列含义固定：第 0 列为指垫宽度方向，第 1 列为夹爪闭合轴，第 2 列为接近轴。

候选过滤全部使用观测点云与运动学，不读取物体真值：

1. `verticalize_grasp()` 保留抓取点与偏航，把接近轴扳成竖直向下；偏航无可用分量的候选丢弃。
2. `grasp_pinch()` 用点云凸包判断 tcp 两侧是否都有实体、弦宽是否在张开行程内，并沿闭合轴把 tcp 居中到弦的中点。
3. `valid_grasp_pose()` 检查 IK、接近轴向下分量、闭合轴竖直上限，以及最低指端不扫到桌面。
4. 落在筐占地 0.12 m 内的候选被剔除，否则张开的夹爪下降时会撞筐沿。
5. `transfer_reachable()` 从抓取位姿的 IK 解链式求解筐上方航点，保证夹住物体后不需要转腕 90° 才能搬运。
6. 排序优先级为 `|lateral|`、物体高度中段、弦宽降序与居中残差；判别器分数只用于打破同分。

执行阶段使用 `close_until_contact()` 逐步闭合，抬升、搬运、下放均复查两指接触。失败重试只调用 `rewind_arm()` 回卷 7 个臂关节与 2 根手指，跳过所有自由关节，因此物体保留物理给出的姿态；物体被推动超过 `--grasp-replan-drift` 后才重新拍照并重规划。

`--grasp-sequence BODY:PROMPT ...` 在一个进程内按顺序抓取多个物体：每个目标抓取前先把机械臂收回 home 再采集新帧，SAM 3 按该目标的提示词逐次覆盖查询；筐掩码与筐底只在首帧测量一次并全程复用，避免筐内已有物体时把物体顶面当成筐底。成功判定使用 `evaluate_object_in_basket()`：物体中心在筐内壁范围内、相对筐底高度在 `-0.02..0.12 m`、平移速度低于 `0.05 m/s`。多物体模式中某物体感知失败或尝试耗尽只记入 `left_on_table`，不终止后续目标。

## 场景资产与修改方式

主场景为 `assets/scene.xml`，通过 `assets/panda_scene.xml` 引用官方 Panda 模型。原始模型固定提交和各文件 SHA256 位于 `assets/robots/franka_emika_panda/manifest.json`。

`panda_scene.xml` 是下载脚本生成文件，修改 TCP 或指腹配置时应修改 `scripts/download_assets.py` 的 `prepare_scene_include()`，再运行脚本生成。桌子、筐、相机和物块的参数直接在 `scene.xml` 中修改。

| 参数 | 默认值 |
| --- | --- |
| 方块边长 / 质量 | `0.04 m` / `0.055 kg` |
| 方块初始中心 | `(0.45,-0.18,0.0205) m`，随后在桌面上稳定 |
| 不规则物体 | `object_a`..`object_e`，网格在 `assets/meshes/`，质量 `0.05 kg`，最长 PCA 轴约 `0.06 m` |
| 筐内底面中心 | `(0.45,0.20,0.015) m` |
| 筐内侧半宽 / 筐沿高度 | `0.085 m` / `0.10 m` |
| TCP 局部位置 | hand 下 `(0,0,0.1034) m` |
| 积分器 / 时间步长 | `implicitfast` / `0.002 s` |

筐由底板和四面墙共五个 box 碰撞体组成，不是实心盒。方块与 5 个不规则物体各有自由关节；开始运行时允许通过初始关键帧设置场景，此后仅通过接触动力学移动物体。运动中不会改写任何物体 `qpos`、使用 mocap 搬运或把物体 weld 到手上。

移动物体的初始位置时，应同步更新 `scene.xml` 的 body 初始位置与 `home` 关键帧中该物体自由关节的 7 个数值；关键帧 `qpos` 顺序为 7 个臂关节 + 2 个夹爪 + `blue_cube` 与 `object_a`..`object_e` 各 7 项。修改筐尺寸、高度或整个基座姿态时，还需检查控制器安全高度、工作空间边界、抓取姿态约定及结果评估中的筐内尺寸假设。SAM 3 使用启动时的文本描述；修改物体颜色后可相应修改 `--prompt`，不需要调整颜色阈值。

## 输出与结果解释

`calibration.json` 保存标定来源和坐标约定；`targets.json` 保存真正传入控制器的目标坐标；分割掩码和 RGB-D 图像用于复现感知输入。`perception_evaluation.json` 在感知完成后才读取物体真值，计算坐标误差。GraspGenX 路径不生成 `Coor1`，改为保存 `grasp_candidates.json`（全部候选位姿与分数）与 `targets.json`（筐底坐标）；`--grasp-sequence` 多物体模式再按 `_{body}` 后缀为每个物体各存一套，并写聚合 `result.json`。

heuristic 路径的最终成功评估检查方块完整包围盒位于筐内、方块底面与筐底高度相差小于 `0.006 m`，并且平移速度低于 `0.03 m/s`。GraspGenX 路径改用 `evaluate_object_in_basket()`：物体中心在筐内壁范围内、相对筐底高度在 `-0.02..0.12 m`、平移速度低于 `0.05 m/s`，因为不规则物体没有可依赖的轴对齐包围盒。`result.json` 同时记录机械臂各阶段位置误差和夹持接触。`--perception-only` 不执行动作，其结果只代表感知流程完成。

每次比较实验应使用独立 `--output` 目录，并连同命令行参数、权重型号和模型版本保存结果。相机标定的正确性、分割质量与动力学抓取是否成功是三个可以分别检查的环节，不能仅凭一张末帧图片推断整条流程已通过。

## SAM 3 GPU 环境

SAM 3 使用独立的 Python 3.12+ 环境，完整依赖为 `requirements.txt`；与保留 SAM 1 的 zts_mujoco_sort 环境分开。部署配置为 PyTorch 2.10.0+cu128 / torchvision 0.25.0+cu128。CLI 和位置验收脚本默认设备为 cuda，记录实际设备、权重路径与文本提示。权重先在主机加载，再转 BF16/FP16 后移到 GPU，复数位置编码和 FP32 归一化参数保留；推理启用 autocast。MuJoCo 动力学和 RGB-D 几何在 CPU 上计算。该优化不表示 4GB 显存足以完成 SAM 3 推理。
