# GraspGenX 学习抓取与多物体连续抓取

`--grasp-backend graspgenx` 把原来的“取方块上表面中心再竖直下抓”换成“从点云生成 6 自由度抓取位姿”。感知仍由 SAM 3 提供掩码，深度反投影仍走 `camera.py` 的同一套标定，区别只在抓取点与抓取朝向来自 GraspGenX 的扩散采样与判别器排序，而不是上表面中位数。

默认 `--grasp-backend heuristic`，原 `pick_and_place()` 路径保持不动；两条路径共用 `PandaController`、姿态约束 IK、真实接触检查和筐内放置评估。

## 依赖与权重

GraspGenX 不在 `requirements.txt` 里，是可选的外部包。当前环境为 editable 安装自 `/home/conor/GraspGenX-main`（发行版 1.0.0），额外依赖 diffusers 0.43.0、omegaconf 2.4.0、trimesh 4.5.3，PyTorch 2.10.0+cu128、NumPy 1.26.4、MuJoCo 3.12.0。

```bash
conda activate mujoco_sam3
pip install -e /home/conor/GraspGenX-main
pip install diffusers omegaconf trimesh
```

权重根目录（含 `gen/`、`dis/`）与夹爪描述目录（含 `x_grippers/`、`proc_grippers/`）按以下顺序解析：

1. `--grasp-checkpoint`、`--grasp-assets`；
2. 环境变量 `GRASPGENX_CHECKPOINT_DIR`、`GRASPGENX_ASSETS_DIR`；
3. graspgenx 包自身报告的路径；
4. 内置回退 `/home/conor/GraspGenX-main/ext/graspgenx_checkpoints/release` 与 `ext/gripper_descriptions/gripper_descriptions/assets`。

换机器时必须同时迁移这两处目录，否则启动即报 `GraspGenX checkpoint file missing`。没有安装 GraspGenX 的解释器仍可运行 heuristic 路径：`vision.py` 的 GraspGenX 导入是惰性的。

## 运行命令

单物体（蓝色方块）：

```bash
python run.py --backend sam --grasp-backend graspgenx \
  --prompt "blue cube" --basket-prompt "orange container" --object blue_cube \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/graspgenx_single
```

多物体连续抓取 + MuJoCo 窗口动画（演示用，`run_gui.sh` 已内置 `--viewer --realtime --keep-open`）：

```bash
bash run_gui.sh \
  --backend sam --basket-prompt "orange container" \
  --grasp-backend graspgenx \
  --grasp-sequence "object_a:red object" "object_b:green object on the right" \
    "object_c:yellow object" "object_d:purple object" "object_e:teal object" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/graspgenx_sequence_gui
```

多物体连续抓取 + 离屏录像（不弹窗，输出 `overview.mp4`）：

```bash
python run.py --backend sam --basket-prompt "orange container" \
  --grasp-backend graspgenx \
  --grasp-sequence "object_a:red object" "object_b:green object on the right" \
    "object_c:yellow object" "object_d:purple object" "object_e:teal object" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --record --output outputs/graspgenx_sequence5
```

只跑感知（每个目标一份候选与掩码，机械臂不动）：

```bash
python run.py --backend sam --basket-prompt "orange container" \
  --grasp-backend graspgenx --perception-only \
  --grasp-sequence "object_a:red object" "object_c:yellow object" \
  --width 960 --height 720 --output outputs/graspgenx_perception
```

`--grasp-sequence` 的约定：

- 只接受 `--grasp-backend graspgenx` 与 `--backend sam` 的组合；
- 每条为 `BODY:PROMPT`，PROMPT 是第一个冒号之后的全部文本，可以含空格；
- BODY 必须是场景中存在的 MuJoCo body，重复列出会报错；
- 未显式给 `--prompt` 时，用第一条的 PROMPT 兜底以构建 SAM 段器；筐仍使用 `--basket-prompt`；
- 场景不重置，物体按物理真实姿态逐个堆进筐里，不是重新摆一遍再抓。

运行结果退出码：全部成功为 `0`，多物体部分成功为 `2`，运行期异常为 `1`；参数组合错误（如漏配 `--backend sam`）由 argparse 直接拒绝。

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--grasp-backend` | `heuristic` | `heuristic` 为原上表面抓取；`graspgenx` 为学习抓取 |
| `--grasp-checkpoint` | 自动解析 | GraspGenX 权重根目录，含 `gen/`、`dis/` |
| `--grasp-assets` | 自动解析 | 夹爪描述目录，含 `x_grippers/`、`proc_grippers/` |
| `--grasp-gripper` | `franka_panda` | GraspGenX 夹爪配置名 |
| `--grasp-num-grasps` | `100` | 扩散采样数；本场景取 `400` |
| `--grasp-topk` | `100` | 保留的高分候选数；本场景取 `400` |
| `--grasp-attempts` | `8` | 单个物体的最大尝试次数；本场景取 `12` |
| `--grasp-min-downward` | `0.60` | 接近轴向下分量下限 |
| `--grasp-max-closing-vertical` | `0.75` | 夹爪闭合轴竖直分量上限，且随 tcp 接近桌面自动收紧 |
| `--grasp-verticalize` | 开 | 保留候选偏航、把接近轴扳成竖直向下；`--no-grasp-verticalize` 关闭 |
| `--grasp-max-lateral` | `0.010` | tcp 与物体中心沿指垫宽度方向的最大偏差，最锋利的过滤项 |
| `--grasp-replan` | 开 | 物体被推动超过阈值后重新拍照重规划 |
| `--grasp-replan-drift` | `0.006` | 触发重规划的位移阈值（米） |
| `--object` | `blue_cube` | 单物体模式的 MuJoCo body 名 |
| `--grasp-sequence` | 无 | 多物体模式，`BODY:PROMPT` 列表 |

## 候选流水线

1. **点云**：`extract_object_point_cloud()` 把目标掩码内的有效深度反投影到 `link0`，保留整块可见表面（默认至少 64 点、最多 20000 点），而不是只取上表面。
2. **生成**：`GraspGenXSamplerPlanner.plan()` 在进程内调用 `GraspGenXSampler`（不走 ZMQ），返回抓取坐标系位姿与判别器分数，再用 `GRASP_TO_TCP` 换算到 Panda `tcp` site：GraspGenX 沿 +X 闭合，Panda 手沿 +Y 闭合，故先绕 Z 转 90°，再叠加 `(0,0,0.1034) m` 的 hand→tcp 偏移。位姿各列语义固定：第 0 列为指垫宽度方向，第 1 列为闭合轴，第 2 列为接近轴。
3. **竖直化**：`verticalize_grasp()` 保留候选的抓取点与偏航，把接近轴扳成竖直向下。GraspGenX 在桌面/货架数据上训练，会给出大量侧向接近（本场景中接近轴竖直分量中位数约 -0.1），桌上平行夹爪执行这些位姿会让下指穿过桌面。偏航本身无可用分量的候选被丢弃。
4. **捏合校验**：`grasp_pinch()` 用观测点云凸包代表物体，要求 tcp 在凸包内、沿闭合轴的弦两侧都有实体且宽度不超过张开行程；随后沿闭合轴把 tcp 重新居中到弦的中点，让两指同时到达。顶视只看到上半表面，所以这一步也会剔除“跨在单侧面上”的候选。`lateral_m` 是物体中心相对 tcp 沿第 0 列的偏差，实测 7 mm 是分水岭：以内都提起来了，以外一指夹空或立刻掉落。
5. **桌面与筐沿约束**：`valid_grasp_pose()` 检查 IK、向下分量、闭合轴竖直上限，以及 tcp 高度对应的最低指端不扫到桌面。候选若落在筐占地 0.12 m 内也剔除，否则下降时张开的 9 cm 夹爪会撞筐沿（实测 3-13 cm 跟踪误差）。
6. **搬运可达性**：`transfer_reachable()` 从抓取位姿的 IK 解**链式**再解筐上方航点。`solve_ik()` 依赖种子，用 home 位姿预检没有意义；在这里被拒的候选原本只能在夹住物体后转腕最多 90°，而那一下会把物体从两指间拧出去。
7. **排序**：先按 `|lateral_m|`（保留到毫米），再按抓取点是否落在物体高度的 25%-75% 中段，再按弦宽降序（夹爪刚度约为 `50 N/m × 开度`），最后按居中残差。判别器分数只用于打破同分。

## 执行与重试

- 闭合使用 `close_until_contact()` 逐步扫到接触，而不是一步给 100 N；后者会在抬升前把不规则凸体弹出去。
- 抬升、搬运、下放后都复查两指接触；物体滑出但落在筐内时按“已放置”处理（`over_basket()`），不再回去捡。
- 失败后只回卷机械臂：`rewind_arm()` 恢复 7 个臂关节和 2 根手指并重新张开，**跳过所有自由关节**。整场景 `mj_resetDataKeyframe` 会把 5 个物体瞬移回初始位置，表现出来就是“物体掉了又自动回到夹爪里”。
- 物体被推动超过 `--grasp-replan-drift`（默认 6 mm）时，先退到 0.16-0.26 m 安全高度，再重新拍照、重新感知、重新规划，让机械臂去物体真实所在的位置抓。
- 单物体模式尝试耗尽后抛错并以退出码 1 结束；多物体模式只把该物体记为失败并继续下一个。

## 连续抓取

- 一个进程按 `--grasp-sequence` 顺序处理，场景不重置。
- 每个目标抓取前先用 `rewind_arm()` 把机械臂收回到 home，让顶视相机无遮挡地拍到整个桌面，再重新采集 RGB-D。
- 筐掩码与筐底高度只在第一帧测量一次并全程复用：相机和筐都不动，而筐里已有物体时再估筐底会读到物体顶面。
- 每个目标用 SAM 3 的**逐次 prompt 覆盖**（`segment(rgb, prompts={"cube": ...})`）重新分割，同一份权重不重建。
- 某个目标无法感知（点云不足、没有桌面安全候选）只记 `skipped` 并继续，不再终止整轮。

## 输出

单物体模式沿用原文件名；多物体模式在每个名字后加 `_{body}` 后缀，另写聚合 `result.json`。

| 文件 | 内容 |
| --- | --- |
| `rgb.png`、`depth_m.npy`、`calibration.json` | 首帧 RGB-D 与标定 |
| `mask_cube{tag}.npy`、`mask_basket{tag}.npy` | 目标与筐掩码 |
| `segmentation{tag}.png` | 掩码叠加图 |
| `grasp_candidates{tag}.json` | 全部候选位姿、分数、点云规模与诊断 |
| `targets{tag}.json` | 筐底坐标与感知元数据 |
| `grasp_candidates{tag}_roundN.json` | 第 N 次重规划的候选 |
| `rgb{tag}_attemptN.png` | 重规划前的现场照片 |
| `grasp_attempts{tag}.json` | 每次尝试的候选号、分数、捏合参数、失败原因与位移 |
| `result{tag}.json` | 单个物体的最终结果与控制过程 |
| `result.json` | 多物体聚合：`success`、`placed`、`left_on_table`、`objects[]` |
| `rgb_final{tag}.png`、`overview{tag}_{stage}.png` | 末帧与各阶段截图 |
| `overview.mp4` | `--record` 生成，20 fps、640×480、每 0.05 s 仿真时间一帧 |

`overview{tag}_{stage}.png` 的阶段名依次为 `approach`、`descend`、`grasp`、`lift`、`transfer`、`align`（仅转腕兜底时）、`lower`、`release`、`retreat`。

## 已知限制与实测

- **成功率有物理方差**：同一 5 物体命令（`--grasp-attempts 12`）多次运行出现 5/5 与 3/5；多轮统计每个物体约 87%。失败集中在 `object_b`、`object_e` 这类扁薄曲面壳：一旦被碰翻平躺，17 mm 高的指垫从顶部捏不住，只能靠重试碰到有高度的一侧；提高 `--grasp-attempts` 是最直接的缓解。
- **分辨率下限**：GraspGenX 采样要求物体点云至少 100 点。640×480 下窄体（如 `object_e`）只有 84-87 点会直接失败，因此多物体序列建议 `--width 960 --height 720`。
- **没有通用碰撞规划**：只靠接近轴竖直化、指端高度上限、筐占地剔除和链式 IK 预检避免碰撞，不是运动规划器。
- **顶视单视角**：只看得到上半表面，被自身遮挡的抓取无法评估；候选是否正确仍以真实接触结果为准。
- **显存**：SAM 3 与 GraspGenX 同时在 CUDA 上，本机以 BF16/FP16 运行；4 GB 显存不足以完成完整推理。
- `heuristic` 路径完全不经过以上代码，原校准、坐标计算与抓放评估不受影响。

## 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -I -m pytest -q
```

当前 54 项通过，其中与本路径相关的有：`--grasp-sequence` 的解析与校验、SAM 3 逐次 prompt 覆盖、`transfer_reachable()` 必须从抓取位姿的 IK 解链式求解。GraspGenX 采样与真实抓取成功率没有单元测试能替代，必须以端到端运行为准。
