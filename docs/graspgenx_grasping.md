# GraspGenX 学习抓取与多物体连续抓取

`--grasp-backend graspgenx` 使用 GraspGenX 从目标物体的三维点云生成 6 自由度抓取位姿，替代启发式路径的“取上表面中心 + 固定竖直下抓”。它与默认的 `--grasp-backend heuristic` 共用 `PandaController`、姿态约束 IK、真实接触检查和篮内放置评估。

GraspGenX 本身只接收目标点云、不接收整张 RGB 图像，因此它前面需要一个提供目标掩码的分割后端：

- `--backend sam`：SAM 3 文本分割，支持任意颜色/形状提示词、单物体和多物体序列。
- `--backend color`：颜色分割，**完全不需要 SAM 3 权重和 SAM 3 显存**，适合蓝方块放橙篮（`--object blue_cube`）。

## 1. 代码来源、许可证、安装与资源下载

### 1.1 代码来源与许可证

本仓库已在根目录 **`GraspGenX/`** 随附上游 [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX) 的源码（官方 README、LICENSE、`mcp/` 以及上游自带测试目录 `tests/` 和 `cpp_runtime/tests/` 等全部按上游原样保留），**无需再克隆 GraspGenX 代码仓库**。对应上游 commit：`16349a5c5d5cea1da6c3b0541d60c8312f0b0db6`。

使用或二次分发前，请留意**代码和模型权重的许可证并不相同**：

| 组件 | 许可证 | 你需要知道的事 |
| --- | --- | --- |
| GraspGenX 源码（`GraspGenX/` 中的代码） | **Apache-2.0**（版权归 NVIDIA 所有） | 完整条款见 `GraspGenX/LICENSE`。上游 README 还提到 `pointnet2_ops` 等第三方组件，商业用途请一并核对它们各自的许可证 |
| 模型权重（需自行下载） | **NVIDIA Open Model License**（不是 Apache-2.0） | 协议全文：<https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/> |
| 夹爪描述数据（需自行下载） | **MIT License** | 可在 Hugging Face 数据集页的元数据 `license: mit` 查看 |
| 上游演示素材 `assets/`（可选下载） | 遵循上游仓库说明 | 见官方 `GraspGenX/README.md` 的 Third-Party Software 一节 |

如需在论文或报告中引用 GraspGenX，官方 BibTeX（与 `GraspGenX/README.md` 的 Citation 一节相同）如下：

```bibtex
@inproceedings{graspgenx2026,
  title     = {GraspGen-X: Cross-Embodiment 6-DOF Diffusion-based Grasping},
  author    = {Han, Beining and Chao, Yu-Wei and Coumans, Erwin and Eppner, Clemens and Sundaralingam, Balakumar and Deng, Jia and Birchfield, Stan and Murali, Adithyavairavan},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
}
```

### 1.2 还需要下载什么、放在哪里

有三部分内容**不在本仓库的 git 里**，其中前两项是运行 GraspGenX 功能**必须下载**的，第三项**本项目用不到、可以不下载**：

| 内容 | 具体文件与大小 | 放到哪里 | 来源与原因 |
| --- | --- | --- | --- |
| **① 模型权重**（必需） | `release/gen/epoch_736.pth`（约 1.21 GB）+ `config.yaml`；`release/dis/epoch_1056.pth`（约 0.48 GB）+ `config.yaml`，共约 1.6 GB | `GraspGenX/ext/graspgenx_checkpoints/`（完整路径形如 `.../graspgenx_checkpoints/release/gen/epoch_736.pth`） | 单个权重超过 GitHub 普通 git 单文件 100 MB 上限，且许可证与源码不同。来源：HF 模型仓库 [`adithyamurali/GraspGenXModel`](https://huggingface.co/adithyamurali/GraspGenXModel) |
| **② Franka Panda 夹爪描述**（必需） | `gripper.urdf`、`config.json`、碰撞/视觉网格及辅助 Python 代码。项目脚本只下 `franka_panda` 这一款（63 个文件、约 5 MB）；HF 完整仓库还含其他型号夹爪 | `GraspGenX/ext/gripper_descriptions/`（内部结构为 `.../gripper_descriptions/gripper_descriptions/assets/x_grippers/franka_panda/`） | 独立维护的 HF 数据集仓库。来源：[`adithyamurali/gripper_descriptions`](https://huggingface.co/datasets/adithyamurali/gripper_descriptions) |
| **③ 上游演示素材** `assets/`（可选） | 上游 git 跟踪 869 个文件，其中 513 个大文件由 Git LFS 托管（真实内容合计约 171 MiB），是上游示例的物体网格、点云和封面图 | `GraspGenX/assets/` | **本项目运行完全不读取它**。只有想单独运行上游自带 demo 时才需要 |

### 1.3 安装与资源下载步骤

推荐直接使用项目自带脚本下载（方法 A，使用 `huggingface_hub.snapshot_download` 拉取真实权重文件，支持断点续传，不需要 git-lfs）：

```bash
conda activate mujoco_sam3

# 1. 安装随附的 graspgenx 包（--no-deps 避免覆盖已安装好的 torch/numpy）
python -m pip install --no-deps -e ./GraspGenX
python -m pip install diffusers==0.43.0 omegaconf==2.4.0 trimesh==4.5.3 addict==2.4.0

# 2. 下载权重与夹爪描述到 GraspGenX/ext/
#    国内网络不佳时可先执行：export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_graspgenx_assets.py

# 3. 只做本地完整性检查（不联网）：应输出 6 行 OK，退出码为 0
python scripts/download_graspgenx_assets.py --verify-only

# 4. 导入自检（应输出 GraspGenX import OK）：
python -c "import diffusers, omegaconf, trimesh, addict; from graspgenx.grasp_server import GraspGenXSampler; print('GraspGenX import OK')"
```

脚本还支持 `--checkpoints-only`（只下权重）、`--grippers-only`（只下夹爪描述）、`--repo /自定义/GraspGenX路径`（改变下载根目录）。注意：`--repo` 只改变下载脚本的写入目录；若要把 GraspGenX 放到项目外的其他目录，请用 `python -m pip install --no-deps -e /路径/GraspGenX` 安装该位置，并配合下文的路径解析顺序。

#### 手动下载方式（方法 B：git-lfs 或网页下载）

以下命令都在**本项目根目录**执行。如果已安装 `git-lfs`（例如 `sudo apt install git-lfs && git lfs install`），也可以直接克隆 HF 资源仓库：

```bash
# 1. 权重仓库的根目录下就是 release/，直接克隆到目标位置即可
git clone https://huggingface.co/adithyamurali/GraspGenXModel \
  GraspGenX/ext/graspgenx_checkpoints

# 2. 注意：这样克隆的是完整多夹爪数据集，体积比方法 A 大得多
git clone https://huggingface.co/datasets/adithyamurali/gripper_descriptions \
  GraspGenX/ext/gripper_descriptions
```

使用 git 克隆时注意：
- 没装 `git-lfs` 时，`.pth` 权重只会下载成约 130 字节的文本指针文件，无法加载。必须安装 `git-lfs` 后进入对应目录执行 `git lfs pull`。
- 克隆后的目录里会多一个嵌套 `.git` 文件夹，不影响运行，也可以自行删除。
- 不想用 git 的话，也可以打开 HF 网页的 **Files and versions** 页签，手动下载 `release/gen/epoch_736.pth`、`release/gen/config.yaml`、`release/dis/epoch_1056.pth`、`release/dis/config.yaml` 四个文件，按 1.2 节表格的目录结构放好。

> 补充：GraspGenX 包在首次 `import` 且找不到 `ext/` 资源时，自带的 `_setup_dependencies.py` 也会尝试自动 `git clone` 上述两个仓库。它要求 `git-lfs` 配置完好，否则会留下指针文件导致加载失败；用它拉下来的若是坏文件，重跑一次方法 A 即可覆盖修复。

#### 可选：下载上游演示素材 `assets/`

本项目运行不需要这一步。只有想跑上游官方示例时，请另选临时目录拉取上游 LFS 素材再拷回来（不要在本仓库的 `GraspGenX/` 里直接跑 `git lfs pull`，因为它不是上游的 git 工作目录）：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/GraspGenX.git /tmp/graspgenx-upstream
git -C /tmp/graspgenx-upstream checkout 16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
git -C /tmp/graspgenx-upstream lfs pull
cp -r /tmp/graspgenx-upstream/assets ./GraspGenX/assets
```

### 1.4 权重与夹爪路径解析顺序

GraspGenX 推理需要两个目录：

- **权重根目录**：内含 `gen/config.yaml`、`dis/config.yaml`，默认在 `GraspGenX/ext/graspgenx_checkpoints/release/`。
- **夹爪描述资产目录**：直接包含 `x_grippers/` 的那一级目录，默认在 `GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets`。

解析优先级（从高到低）：

1. 命令行 `--grasp-checkpoint`、`--grasp-assets`；
2. 环境变量 `GRASPGENX_CHECKPOINT_DIR`、`GRASPGENX_ASSETS_DIR`（GraspGenX 包内部也识别 `GRASPGENX_GRIPPER_CFG_DIR`）；
3. 已安装 `graspgenx` 包自身按安装位置推导出的 `<GraspGenX根>/ext/...` 路径（只要 `ext/` 与 `graspgenx/` 包保持在同一个 GraspGenX 目录里即可自动命中）；
4. 本项目根目录下的默认路径 `GraspGenX/ext/graspgenx_checkpoints/release` 和 `GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets`。

## 2. 运行命令示例

以下命令都在项目根目录执行。无窗口环境下不加 `--viewer` 即使用 EGL 离屏渲染，可加 `--record` 保存 `overview.mp4`。

### 2.1 不用 SAM 3 的 GraspGenX（颜色分割掩码 + GraspGenX）

```bash
python run.py --backend color --grasp-backend graspgenx --object blue_cube \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/ggx_color_only
```

该模式完全不加载 `sam3.pt`，因此没有 SAM 3 的 `--prompt` 参数要求。颜色分割只识别蓝方块与橙篮，目标固定为 `--object blue_cube`。

### 2.2 SAM 3 + GraspGenX 单物体

`--object` 指定场景中的 MuJoCo body 名（决定抓放执行对象与成功判定对象），`--prompt` 指定 SAM 3 分割文本，**两者必须指向同一个物体**（漏写 `--object` 时默认是 `blue_cube`）：

```bash
# 蓝方块 → 橙篮
python run.py --backend sam --grasp-backend graspgenx --object blue_cube \
  --prompt "blue cube" --basket-prompt "orange box" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/ggx_cube

# 红色六棱柱 object_a → 橙篮
python run.py --backend sam --grasp-backend graspgenx --object object_a \
  --prompt "red hexagonal prism" --basket-prompt "orange box" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/ggx_hex
```

### 2.3 多物体连续抓取

带窗口动画（`run_gui.sh` 已内置 `--viewer --realtime --keep-open`）：

```bash
bash run_gui.sh \
  --backend sam --basket-prompt "orange box" \
  --grasp-backend graspgenx \
  --grasp-sequence "object_a:red hexagonal prism" "object_b:green object" \
    "object_c:yellow frustum" "object_d:purple triangular prism" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/ggx_sequence_gui
```

无窗口离屏运行并录像（也可把 `--record` 换成 `--viewer` 直接看）：

```bash
python run.py --backend sam --basket-prompt "orange box" \
  --grasp-backend graspgenx \
  --grasp-sequence "blue_cube:blue cube" "object_a:red hexagonal prism" \
    "object_c:yellow frustum" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --record --output outputs/ggx_sequence_record
```

只跑感知不驱动机械臂（生成每个目标的掩码与候选列表）：

```bash
python run.py --backend sam --basket-prompt "orange box" \
  --grasp-backend graspgenx --perception-only \
  --grasp-sequence "object_a:red hexagonal prism" "object_c:yellow frustum" \
  --width 960 --height 720 --output outputs/ggx_perception
```

`--grasp-sequence` 规则：

- 仅支持 `--grasp-backend graspgenx` 与 `--backend sam` 组合。
- 每项格式为 `BODY:PROMPT`；`PROMPT` 是第一个冒号后的全部文字（可含空格）。`BODY` 必须是场景中存在的自由刚体名，重复列出会报参数错误。
- 未单独传 `--prompt` 时，自动取第一条的 `PROMPT` 初始化分割器；篮子提示词仍由 `--basket-prompt` 决定。
- 场景全程不重置，物体按物理真实轨迹逐个放入同一个篮子。

退出码：`0` = 全部成功；`2` = 多物体部分成功或最终评估未达标；`1` = 运行期异常；参数组合不合法由 argparse 直接拒绝并退出 `2`。

## 3. 主要参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--grasp-backend` | `heuristic` | `heuristic` 为启发式上表面竖直抓；`graspgenx` 为 GraspGenX 6-DOF 学习抓取 |
| `--grasp-checkpoint` | 自动解析 | GraspGenX 权重根目录（含 `gen/`、`dis/`） |
| `--grasp-assets` | 自动解析 | 夹爪描述目录（含 `x_grippers/`） |
| `--grasp-gripper` | `franka_panda` | GraspGenX 夹爪配置名 |
| `--grasp-num-grasps` | `100` | 扩散采样数；本场景推荐 `400` |
| `--grasp-topk` | `100` | 保留的高分候选数；本场景推荐 `400` |
| `--grasp-attempts` | `8` | 单个物体的最大抓取尝试次数；本场景推荐 `12` 或更高 |
| `--grasp-min-downward` | `0.60` | 接近轴向下分量下限 |
| `--grasp-max-closing-vertical` | `0.75` | 闭合轴竖直分量上限（随接近桌面自动收紧） |
| `--grasp-verticalize` | 开 | 保留候选偏航并把接近轴扳为竖直向下；`--no-grasp-verticalize` 关闭 |
| `--grasp-max-lateral` | `0.010` | tcp 与物体中心沿指垫宽度方向允许的最大偏差（米） |
| `--grasp-replan` | 开 | 物体被推离原位后重新拍照并重规划 |
| `--grasp-replan-drift` | `0.006` | 触发重规划的物体位移阈值（米） |
| `--object` | `blue_cube` | 单物体模式的目标 MuJoCo body 名 |

## 4. 候选生成与筛选流水线

第 3–7 步全部在 `vision.select_executable_grasps()` 里实现，`run.py` 的 GraspGenX 路径与智能体的 `plan_grasps` 工具共用这一份代码；函数同时返回每个环节的淘汰计数，运行没有可执行候选时能直接说明原因。

1. **点云提取**：`extract_object_point_cloud()` 把目标掩码内的有效深度反投影到 `link0`，保留整块可见表面（默认 64~20000 点，超上限等间隔下采样）。GraspGenX 采样器内部要求不少于 100 点，点数不足会报错。
2. **模型生成与坐标系转换**：`GraspGenXSamplerPlanner.plan()` 在进程内直接调用 `GraspGenXSampler`（不走 ZMQ 服务），得到抓取坐标系位姿和判别器分数，再经 `GRASP_TO_TCP` 换算为 Panda `tcp` 位姿：先绕 Z 转 90°（GraspGenX +X 闭合 → Panda +Y 闭合），再叠加 `(0, 0, 0.1034) m` 的 hand→tcp 偏移。位姿矩阵第 0 列为指垫宽度方向、第 1 列为夹爪闭合轴、第 2 列为接近轴。
3. **竖直化**：`verticalize_grasp()` 保留抓取点与偏航，把接近轴扳为竖直向下。桌面场景里 GraspGenX 原始输出常带侧向接近分量，桌面上平行夹爪若侧向接近会让下指穿模桌面；偏航无可用分量的候选直接丢弃。
4. **捏合校验**：`grasp_pinch()` 以观测点云凸包近似物体，要求 tcp 位于凸包内、闭合轴弦两侧都有实体且弦宽不超过夹爪张开行程，再沿闭合轴把 tcp 居中到弦中点，保证两指同时接触。顶视只看到上半表面，这一步会剔除落在单侧斜面上的假候选。居中偏差 `lateral_m` 是关键指标（默认阈值 10 mm）。
5. **桌面与篮沿保护**：`valid_grasp_pose()` 检查 IK 可解、向下分量、闭合轴竖直上限和最低指端不碰桌面；落在篮占地 0.12 m 范围内的候选会被剔除，避免张开夹爪下降时撞击篮沿。
6. **搬运可达性**：`transfer_reachable()` 从抓取位姿的 IK 解链式求解篮子上方航点的 IK（`solve_ik` 依赖种子，不能用 home 位姿做预检），提前排除夹住物体后必须大幅转腕才能搬运的候选。
7. **排序**：依次按 `|lateral_m|`（毫米级精度）、是否位于物体高度 25%–75% 中段、弦宽降序、居中残差排序；模型判别器分数用于同分决胜。

## 5. 执行、失败重试与多物体衔接

- **渐进闭合**：使用 `close_until_contact()` 逐步增加闭合力直到两指接触物体，避免一步到位大力闭合把不规则凸体弹出。
- **接触复查**：抬升、搬运、下放后均检查两指接触；若物体在篮子上方滑出且已落入篮内（`over_basket()`），按已放置处理，不再回抓。
- **平滑回起点**：每次尝试结束（成功或失败）都调用 `return_home()`——先张开夹爪、竖直抬升到安全高度，再按仿真时间平滑移动回 keyframe `home`，不再瞬移；`rewind_arm()` 只在平滑路径不可达时兜底。两者都**绝不重置自由关节**，所以物体的真实位置保持不变。
- **按需重规划**：物体被推动距离超过 `--grasp-replan-drift`（默认 6 mm）时，机械臂已回到 `home` 不会横扫物体，直接重新采集 RGB-D、重新分割与生成候选。
- **单物体与多物体的失败处理**：单物体模式尝试次数耗尽会抛异常并以退出码 `1` 结束；多物体模式把该物体记入 `left_on_table`（感知或点云不足记 `skipped`）后继续下一个目标。
- **多物体感知缓存**：每个目标结束后机械臂回到 `home` 消除遮挡，下一个目标拍照时相机无遮挡；篮底坐标只在首帧估计一次并缓存复用（避免篮内物体遮挡篮底）；目标分割通过 `segment(..., names=("cube",), prompts={"cube": 当前提示词})` 覆盖文本，无需重复加载模型权重。
- **智能体工具层的缓存作废**：`RobotTools` 的 `_SegmentCache` 带 `stale` 标志：`execute_grasp` 无论成败都会作废当前帧与候选，`plan_grasps` / `execute_grasp` 遇到过期缓存直接报错要求重新 `capture_and_segment`；分割在常规阈值失败时自动降到 0.6×（下限 0.15）重试一次，并在返回值里报告实际阈值与 `target_body`。

## 6. 输出文件说明

单物体模式文件名不带后缀；多物体模式为每个目标保存带 `_{body}` 后缀的文件，并额外写聚合 `result.json`。

| 文件 | 内容 |
| --- | --- |
| `rgb.png`、`depth_m.npy`、`calibration.json` | 首帧 RGB-D 图像与相机标定 |
| `mask_cube{tag}.npy`、`mask_basket{tag}.npy` | 目标与篮子掩码 |
| `segmentation{tag}.png` | 掩码叠加可视化 |
| `grasp_candidates{tag}.json` | 原始候选位姿、模型分数、点云规模与过滤诊断 |
| `grasp_candidates{tag}_roundN.json` | 第 N 次重规划产生的候选 |
| `targets{tag}.json` | 篮底坐标与感知元数据 |
| `rgb{tag}_attemptN.png` | 触发重规划前的现场图像 |
| `grasp_attempts{tag}.json` | 每次尝试使用的候选号、捏合参数、失败原因与物体位移 |
| `result{tag}.json` | 单个目标最终结果与控制阶段记录 |
| `result.json` | 聚合结果：`success`、`placed`、`left_on_table`、`objects[]` |
| `overview{tag}_{stage}.png` | 各执行阶段截图（`grasp`、`lift`、`transfer`、`release`、`finished`）与手臂回到起点后的 `home` |
| `overview.mp4` | 加 `--record` 时生成，20 fps、640×480（相机输入分辨率不受影响） |

## 7. 使用注意与限制

- **提示词选择**：默认 `--sam-threshold 0.5` 下，建议按 README 的提示词实测表传参。蓝方块用 `"blue cube"`；橙篮必须显式传 `--basket-prompt "orange box"`（默认字面量 `basket` 得分低于 0.5 会检不出）。`green cylinder`、`purple block` 在该场景下分数不足 0.5，分别改用 `green object` 和 `purple triangular prism`。
- **分辨率与点云数**：GraspGenX 要求目标点云至少 100 点。640×480 下窄小物体容易点数不足而报错或被记为 `skipped`；多物体序列建议统一加 `--width 960 --height 720`（`run.py` 会自动扩容 MuJoCo 离屏缓冲 `offwidth`/`offheight`）。
- **物理方差**：多物体连续抓取存在真实的碰撞与滚动方差。圆柱 `object_b` 和三棱柱 `object_d` 被夹爪碰后可能滚动或改变朝向，使旧候选失效；提高 `--grasp-attempts` 并保留重规划开关是最有效的手段，不同轮次间放置个数可能有少量波动。
- **无通用碰撞规划器**：避碰依赖接近轴竖直化、指端高度约束、篮占地剔除和链式 IK 预检，不是完整的全臂碰撞运动规划。
- **顶视单视角**：只能从单一俯视相机看到物体上半表面，被遮挡面的候选质量无法评估，最终仍以真实接触和篮内裁判结果为准。
- **显存要求**：SAM 3 与 GraspGenX 同时加载时建议 ≥ 8 GB 显存；仅用 `color` 后端 + GraspGenX 可省去 SAM 3 的显存开销。

## 8. 测试建议

```bash
# 离线单元测试（不需要 GPU 推理或 GraspGenX 权重）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q

# 端到端冒烟验证（真实权重 + 真实物理接触，结果看 result.json 的 success）
python run.py --backend sam --grasp-backend graspgenx --object blue_cube \
  --prompt "blue cube" --basket-prompt "orange box" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/ggx_smoke
```

单元测试覆盖序列参数解析、逐次提示词覆盖、链式搬运可达性等逻辑，但无法替代真实模型推理和接触物理仿真；验证抓取效果请以端到端运行产物为准。
