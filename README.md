<div align="center">

# 🦾 MuJoCo Panda 抓取放置

**SAM 3 文本分割 · GraspGenX 6-DOF 抓取 · LLM 智能体闭环**

给机械臂一句自然语言指令，它自己拍照、定位、规划、抓取、放置，并用物理状态验收结果。

[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.12-orange.svg)](https://mujoco.readthedocs.io)
[![SAM 3](https://img.shields.io/badge/SAM_3-Meta-blueviolet.svg)](https://github.com/facebookresearch/sam3)
[![GraspGenX](https://img.shields.io/badge/GraspGenX-NVIDIA-76B900.svg)](https://github.com/NVlabs/GraspGenX)

[部署指南](docs/deploy_sam3.md) · [架构与坐标](docs/architecture.md) · [GraspGenX 细节](docs/graspgenx_grasping.md)

</div>

---

## 🎬 效果

指令：`把红色物体放进橙色篮子，绿色物体放进黑色篮子`

<img src="docs/media/agent_sort_two.gif" width="820" alt="智能体跨篮子分拣：红六棱柱入橙篮、绿圆柱入黑篮，右侧终端面板同步显示每步 Thought / Action / Observation">

> ▶ 10 步、63 s 完成，两个物体都通过物理裁判（动图 59 s / 4.8 MB，[原片 mp4](docs/media/agent_sort_two.mp4)）。右侧面板按录像帧号对齐，文字像终端一样逐行出现：青色是当前步骤，绿色是该步的工具返回。

<table>
<tr>
<td align="center"><b>模式 ① 纯 SAM 3</b><br><img src="docs/media/sam3_only.gif" width="260"><br>分割叠加 · <a href="docs/media/sam3_only.mp4">原片</a></td>
<td align="center"><b>模式 ③ SAM 3 + GraspGenX</b><br><img src="docs/media/ggx_sequence.gif" width="260"><br>三物体入篮、手臂回起点 · <a href="docs/media/ggx_sequence.mp4">原片</a></td>
<td align="center"><b>模式 ② 颜色分割 + GraspGenX</b><br><img src="docs/media/ggx_color_only.gif" width="260"><br>蓝方块入篮、手臂回起点 · <a href="docs/media/ggx_color_only.mp4">原片</a></td>
</tr>
</table>

> GitHub 不内嵌播放 mp4，所以这里用 GIF 展示；`docs/media/*.mp4` 保留为原片。智能体动图里的终端面板由 `scripts/annotate_agent_video.py` 按 `agent_log.json` 的 `frame_start` / `frame_end` 烧进画面：每行文字隔 `--line-interval` 帧出现一步，每步结束后画面停 `--hold` 帧供阅读，所以动图比原片长。

## ✨ 特性

- 👁️ **只给文字的视觉**：SAM 3 文本提示分割，输入只有 RGB 图像和一句描述，不给框/点提示，也不叠颜色阈值。
- 🦾 **两种抓取方式**：启发式顶面竖直抓，或 GraspGenX 扩散生成的 6 自由度位姿 + 七步物理漏斗筛选。
- 🤖 **ReAct 智能体**：6 个工具闭环决策，物体定位全部来自相机，只有裁判工具读仿真真值。
- 🎯 **物理裁判验收**：抓过的每个物体都要被确认入篮才算成功，不采信 LLM 的文字自述。
- 🎥 **无显示器可跑**：默认 EGL 离屏渲染，`--record` 输出 mp4，`--viewer` 开窗口实时观看。

所有三维坐标单位为米，默认基于机械臂基座 `link0`（本场景与世界系重合，桌面 `z=0`）。

## 🧭 流程

```mermaid
flowchart LR
    A[📷 RGB-D + 文本提示] --> B[SAM 3 / 颜色分割]
    B --> C[点云与篮底估计]
    C --> D[启发式目标/GraspGenX候选]
    D --> E[姿态约束 IK + 轨迹]
    E --> F[🦾 接触抓取与放置]
    F --> G[⚖️ 物理裁判 check_success]
    G -->|失败| A
```

## 🚀 快速开始

```bash
conda create -n mujoco_sam3 python=3.12 -y && conda activate mujoco_sam3
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# GraspGenX 源码随仓库附带，只需安装并补运行依赖
python -m pip install --no-deps -e ./GraspGenX
python -m pip install diffusers==0.43.0 omegaconf==2.4.0 trimesh==4.5.3 addict==2.4.0

# 权重不入库，需自行下载（约 3.45 GB + 1.6 GB）
python scripts/download_sam.py                 # SAM 3 → checkpoints/sam3.pt
python scripts/download_graspgenx_assets.py    # GraspGenX 权重与 franka_panda 夹爪

python run.py --backend sam --prompt "blue cube" --basket-prompt "orange box" --output outputs/demo
```

SAM 3 权重需要 Hugging Face 授权（`hf auth login`），国内网络可用 ModelScope 镜像；跨机器部署、显存要求与排错见 [部署指南](docs/deploy_sam3.md)。

## 🧩 四种运行模式

| 模式 | 分割来源 | 抓取生成 | SAM 3 | GraspGenX | 入口 |
|---|---|---|---|---|---|
| ① 纯 SAM 3 | SAM 3 文本掩码 | 启发式顶面竖直抓 | ✅ | ❌ | `run.py --backend sam --grasp-backend heuristic` |
| ② 无 SAM 3 的 GraspGenX | 颜色分割（蓝方块 + 橙篮） | GraspGenX 6-DOF | ❌ | ✅ | `run.py --backend color --grasp-backend graspgenx` |
| ③ SAM 3 + GraspGenX | SAM 3 文本掩码（单物体或多物体序列） | GraspGenX 6-DOF | ✅ | ✅ | `run.py --backend sam --grasp-backend graspgenx` |
| ④ LLM 智能体 | 默认 SAM 3，可换 `--backend color` | GraspGenX + 物理筛选 | 取决于后端 | ✅ | `scripts/run_agent.py --instruction ...` |

```bash
# ① 蓝方块 → 橙篮
python run.py --backend sam --grasp-backend heuristic \
  --prompt "blue cube" --basket-prompt "orange box" --width 960 --height 720 --output outputs/sam3_only

# ② 不加载 SAM 3 权重
python run.py --backend color --grasp-backend graspgenx --object blue_cube \
  --width 960 --height 720 --output outputs/ggx_color_only

# ③ 多物体序列：同一进程、场景不重置，逐个放进同一个篮子
python run.py --backend sam --grasp-backend graspgenx --basket-prompt "orange box" \
  --grasp-sequence "blue_cube:blue cube" "object_a:red hexagonal prism" "object_c:yellow frustum" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --record --output outputs/ggx_sequence

# ④ 智能体
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" --output outputs/agent_demo
```

模式 ② 的颜色分割只认蓝方块与橙篮两个固定颜色规则，所以它只用于“蓝方块 → 橙篮”；任意文本目标走模式 ③。多物体序列建议固定 `--width 960 --height 720`（GraspGenX 要求目标点云不少于 100 点）。每次尝试结束（成功或失败）机械臂都会先张开夹爪、竖直抬升，再平滑回到 `home` 位姿，不会瞬移回原点。完整参数表、候选漏斗七步与输出文件清单见 [GraspGenX 细节](docs/graspgenx_grasping.md)。

## 🎯 提示词速查

| body | 外观 | 推荐提示词（实测得分） | body | 外观 | 推荐提示词（实测得分） |
|---|---|---|---|---|---|
| `blue_cube` | 蓝色正方体 4 cm | `blue cube`（0.84） | `object_c` | 黄色四棱台 | `yellow frustum`（0.90） |
| `object_a` | 红色六棱柱 | `red hexagonal prism`（0.81） | `object_d` | 紫色三棱柱 | `purple triangular prism`（0.76） |
| `object_b` | 绿色圆柱 | `green object`（0.86） | `basket` / `basket_b` | 橙篮 / 黑篮 | `orange box`（0.91）/ `black box`（0.82） |

- `--basket-prompt` 必须显式传：默认值 `basket` 得分低于 CLI 阈值 `0.5`，检测不到篮子。
- 部分直觉词得分偏低：`green cylinder` 约 0.05、`purple block` 约 0.50，改用上表的词。
- CLI 默认阈值 `0.5`，智能体默认 `0.3`（`--sam-threshold`）：有效提示词实测 0.50~0.91，0.3 不漏目标，同时滤掉 0.15~0.24 的低分误检。

## 🤖 智能体

在项目根目录建 `.env`（已被 git 忽略）：

```dotenv
AGENT_LLM_API_KEY=sk-你的真实密钥
# 下面两行不写就用默认值：阿里云百炼工作空间接口 + qwen3.8-max（agent.py 的 DEFAULT_LLM_*）
# 换用公共 DashScope 时两行要一起写，模型名也要换成该接口下存在的：
# AGENT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# AGENT_LLM_MODEL=qwen-plus
```

```bash
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" --dry-run          # 只查配置
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" --viewer --realtime # 带窗口
python scripts/run_agent.py --instruction "把红色物体放进橙色篮子，绿色物体放进黑色篮子" \
  --max-steps 25 --record --output outputs/agent_sort_two                             # 跨篮子分拣 + 录像
```

| 工具 | 作用 | 工具 | 作用 |
|---|---|---|---|
| `list_scene_objects` | 物体清单（外观与建议提示词，**不含坐标**） | `execute_grasp` | 执行候选并放进 `basket` / `basket_b` |
| `capture_and_segment` | 拍照并分割目标与篮子 | `check_success` | 物理裁判：物体是否静止在篮内 |
| `plan_grasps` | GraspGenX 候选 + 物理漏斗排序 | `rewind_arm` | 平滑收回机械臂，准备重新感知 |

- 优先级：命令行 `--api-key/--base-url/--model` > 环境变量（含 `.env`）> `agent.py` 的 `DEFAULT_LLM_*`。
- `--max-steps` 默认 15（多物体建议 20~30），`--sam-threshold` 默认 0.3，`--record` 写 `overview.mp4` 与每次拍照的 `capture_NN_*.png`。
- 抓取会推动物体：每次 `execute_grasp` 后工具层作废旧帧与旧候选，重试必须重新 `capture_and_segment` + `plan_grasps`；分割在常规阈值失败时自动降到 0.6×（下限 0.15）重试一次并报告实际阈值。
- 循环层硬约束：抓取后下一步必须是 `check_success` 确认同一物体，违规动作不执行工具（连续两次后放行）；这两条守卫由 `tests/test_agent_guard.py` 覆盖。
- 成功判定：抓过的每个物体都要被 `check_success` 确认入篮、且没有物体最近一次裁判失败；`agent_log.json` 里的 `confirmed_objects` / `unconfirmed_objects` / `rejected_objects` 给出逐物体结论，进程退出码 `0` / `2` 对应全部确认 / 未全部确认。

## 🗂️ 目录

```text
run.py  run_gui.sh          主入口与 GUI 包装
src/panda_pick_place/       camera 相机 · vision 分割与候选 · control 运动控制
                            cli 流水线 · tools 智能体工具 · agent ReAct 循环
scripts/                    环境安装、权重下载、预检、位置校验、智能体入口
assets/                     场景 XML、自建网格、官方 Panda 模型（见 THIRD_PARTY.md）
GraspGenX/                  上游源码（Apache-2.0，原样随附）
docs/                       部署、架构、GraspGenX 三篇文档与演示媒体
tests/                      离线单元测试
```

## 📊 实测结果

环境：RTX 4060 Laptop 8 GB、Python 3.12、PyTorch 2.10.0+cu128，命令同上并加 `--record`。

| 模式 | 任务 | 结果 | 关键数据 |
|---|---|---|---|
| ① 纯 SAM 3 | 蓝方块 → 橙篮 | ✅ | `Coor1` 误差 0.98 mm，`Coor2` 误差 0.20 mm |
| ② 颜色分割 + GraspGenX | 蓝方块 → 橙篮 | ✅ | 100 候选中 7 个可执行，首个候选一次抓起（动图 23 s） |
| ③ SAM 3 + GraspGenX | 蓝方块、红六棱柱、黄四棱台依次入橙篮 | ✅ 3/3 | 三个物体各用 1 次尝试（动图 68 s） |
| ④ LLM 智能体 | 红 → 橙篮、绿 → 黑篮 | ✅ | 10 步、63 s，两个物体均经裁判确认 |

GraspGenX 采样带随机性，每次运行的可执行候选数与尝试次数会变；表中 ②③ 两行对应 `docs/media` 里的动图。

## 🧪 测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q   # 65 passed，离线、不需要权重
```

单元测试用接口替身与合成 RGB-D 验证感知、坐标数学、IK 与工具解析，不能替代真实权重与真实接触的端到端运行；端到端验收看各模式 `result.json` / `agent_log.json` 的 `success`。

## 📄 许可与开源使用

本项目代码采用 [MIT License](LICENSE)，直接使用或随附了以下开源内容：

| 开源内容 | 用途 | 许可证 | 位置与说明 |
|---|---|---|---|
| [MuJoCo Menagerie Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) | 机器人模型 | Apache-2.0 | `assets/robots/franka_emika_panda/` 原件未改，改动仅在生成的 `assets/panda_scene.xml`，见 [assets/THIRD_PARTY.md](assets/THIRD_PARTY.md) |
| [Meta SAM 3](https://github.com/facebookresearch/sam3) | 文本提示分割 | [Meta SAM 许可证](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | 代码由 `requirements.txt` 安装，权重自行下载到 `checkpoints/` |
| [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX) | 6-DOF 抓取生成 | 源码 Apache-2.0；权重 NVIDIA Open Model License；夹爪数据 MIT | 源码随附于 `GraspGenX/`（上游原样），权重与夹爪需下载，见 [GraspGenX 细节](docs/graspgenx_grasping.md#11-代码来源与许可证) |
| [MuJoCo](https://github.com/google-deepmind/mujoco) · [NumPy](https://numpy.org/) · [OpenCV](https://opencv.org/) · [PyTorch](https://pytorch.org/) · [OpenAI Python SDK](https://github.com/openai/openai-python) | 物理仿真、数组与图像、模型推理、LLM 接口 | 各自开源许可证 | 由 `requirements.txt` / `pyproject.toml` 声明安装，不随仓库分发 |

场景中的桌子、五个自由物体、两个五面容器与相机由本项目创建，没有复制其他教程的场景资产；[lerobot-mujoco-tutorial](https://github.com/jeongeun980906/lerobot-mujoco-tutorial) 仅作任务背景参考，未使用其代码或资产。
