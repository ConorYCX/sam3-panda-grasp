# 部署与自检指南

本文说明如何在一台新机器上克隆本仓库、安装依赖、下载模型权重与第三方资源，并完成单元测试和四类模式的端到端验收。

项目支持四类运行组合（完整对照表见根目录 [README](../README.md)）：

1. **纯 SAM 3**：SAM 3 文本分割 + 启发式顶面抓放，不加载 GraspGenX。
2. **无 SAM 3 的 GraspGenX**：颜色分割提供掩码 + GraspGenX 6 自由度抓取，不加载 SAM 3 权重。
3. **SAM 3 + GraspGenX**：SAM 3 分割单个或多个目标 + GraspGenX 6 自由度抓取。
4. **LLM 智能体**：大语言模型按自然语言指令调用分割、GraspGenX 规划和物理执行工具。

## 1. 硬件与系统要求

- **操作系统**：Linux（在 Ubuntu 22.04 上验证）。
- **Python**：运行 SAM 3 需要 **Python ≥ 3.12**；只跑颜色分割基线时 `pyproject.toml` 的基础依赖对 Python 版本更宽松。
- **GPU**：推荐 NVIDIA GPU。纯 SAM 3 模式需要能容纳 SAM 3 的显存；SAM 3 与 GraspGenX 同时驻留（模式 ③ 与智能体默认模式）建议 **≥ 8 GB 显存**（已在 RTX 4060 Laptop 8 GB 上完整跑通）。显存仅 4 GB 的卡不足以同时运行 SAM 3 与 GraspGenX。
- **CUDA**：`requirements.txt` 固定 `torch==2.10.0+cu128`、`torchvision==0.25.0+cu128`，要求主机 NVIDIA 驱动支持 CUDA 12.8。
- **显示环境**：服务器或无桌面会话可以不接显示器运行（默认使用 `egl` 离屏渲染）；只有加 `--viewer` 或运行 `run_gui.sh` 时才需要图形桌面和 OpenGL 窗口环境。

## 2. 安装 Python 环境

### 2.1 完整环境（支持 SAM 3 全部模式）

在项目根目录执行（可直接手动执行命令，或用 `scripts/setup_env.sh`）：

```bash
conda create -n mujoco_sam3 python=3.12 pip -y
conda activate mujoco_sam3

# 方式一：直接 pip 安装固定依赖清单（根目录 requirements.txt）
python -m pip install -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 10

# 方式二：使用安装脚本（安装 requirements.txt；若本地已有 sam3.pt 则复用，否则尝试从 HF 下载）
# bash scripts/setup_env.sh --skip-checkpoint   # 加 --skip-checkpoint 表示稍后自己下权重
```

需要运行 **LLM 智能体** 时，再安装 `openai` SDK（`agent` 可选依赖组）：

```bash
python -m pip install -e .[agent]
```

### 2.2 轻量基础环境（只跑颜色分割或无 SAM 3 的 GraspGenX）

如果暂时不装 PyTorch 和 SAM 3，只想跑 `color` 感知或模式 ②（颜色分割 + GraspGenX），可以只装基础依赖：

```bash
python -m pip install -e .
# 等价脚本方式：bash scripts/setup_env.sh --base-only
```

基础依赖包括 MuJoCo、NumPy、OpenCV（见 `pyproject.toml`）。模式 ② 仍需按下文 4.2 节安装 GraspGenX 包及其运行依赖（PyTorch 等由 GraspGenX 推理本身需要，可单独安装 CUDA 版 PyTorch 后跳过 SAM 3 安装）。

## 3. SAM 3 权重下载与放置

**权重文件不随 GitHub 仓库分发**：`.gitignore` 已排除 `checkpoints/`、`*.pt` 和 `*.safetensors`。克隆代码后请自行下载，推荐放到：

```text
checkpoints/sam3.pt      （约 3.45 GB）
```

### 下载方式 A：ModelScope（免 Hugging Face 授权，国内网络方便）

```bash
pip install modelscope
modelscope download --model facebook/sam3 sam3.pt --local_dir checkpoints
```

### 下载方式 B：Hugging Face 官方源

先在 [facebook/sam3](https://huggingface.co/facebook/sam3) 页面申请访问权限并通过审核，然后：

```bash
pip install "huggingface-hub>=0.24"
hf auth login            # 或 export HF_TOKEN=你的token（请勿把 token 写进代码或提交）
python scripts/download_sam.py
```

`scripts/download_sam.py` 默认下载到 `checkpoints/sam3.pt`，可用 `--output /其他路径/sam3.pt` 修改目标位置。

### 权重查找顺序与 `--checkpoint` 规则

不指定 `--checkpoint` 时，程序按以下顺序自动查找，找到即止：

1. `checkpoints/sam3.pt`
2. `checkpoints/sam3.safetensors`
3. `checkpoints/sam3-mirror/` 目录下的 `sam3.pt` 或 `sam3.safetensors`

若权重放在自定义位置，可传文件路径（`--checkpoint /data/sam3.pt`）或包含权重文件的目录（`--checkpoint /data`）。显式指定的路径不存在时程序会直接报错，不会静默回退或自动联网下载。

## 4. GraspGenX 资源准备（模式 ②、③ 和智能体需要）

### 4.1 源码与未上传资源

本仓库已随附与上游逐字节一致的 GraspGenX 纯源码（`GraspGenX/`，Apache-2.0，上游文件原样保留），**没有上传**的是：模型权重（`gen/epoch_736.pth` 1.21 GB、`dis/epoch_1056.pth` 0.48 GB）、`franka_panda` 夹爪描述（约 5 MB）以及可选的上游演示素材 `GraspGenX/assets/`（本项目运行不读取）。

各文件的精确路径、许可证（权重为 NVIDIA Open Model License，夹爪为 MIT License）、来源链接以及 `git-lfs` 手动下载方式统一见 **[docs/graspgenx_grasping.md 第 1 节](graspgenx_grasping.md#12-还需要下载什么放在哪里)**。

### 4.2 安装与下载步骤

本仓库已附带纯源码，**无需重新 `git clone` GraspGenX**（如果你从上游自行克隆，请避免把它的 `ext/` 大文件误提交进本仓库）：

```bash
conda activate mujoco_sam3

# 1. 安装随附的 graspgenx 包与运行依赖
#    --no-deps 防止 pip 自动覆盖已固定好的 PyTorch / NumPy 版本
python -m pip install --no-deps -e ./GraspGenX
python -m pip install diffusers==0.43.0 omegaconf==2.4.0 trimesh==4.5.3 addict==2.4.0

# 2. 下载权重与夹爪描述到 GraspGenX/ext/（支持断点续传）
#    国内访问 Hugging Face 较慢时可先执行：export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_graspgenx_assets.py

# 3. 只做本地完整性检查（不下载）：
python scripts/download_graspgenx_assets.py --verify-only
```

`download_graspgenx_assets.py` 还支持 `--checkpoints-only`（只下模型权重）、`--grippers-only`（只下夹爪描述）和 `--repo /路径/GraspGenX`（改变下载根目录）。如需用 `git-lfs` 手动克隆，或下载可选的上游 `assets/` 演示素材，按 [graspgenx_grasping.md 的手动下载说明](graspgenx_grasping.md#13-安装与资源下载步骤) 执行。

## 5. LLM 智能体密钥配置

智能体入口 `scripts/run_agent.py` 会自动读取项目根目录的 `.env` 文件。请新建 `.env`（无扩展名）并写入：

```dotenv
AGENT_LLM_API_KEY=sk-你的真实密钥
# 下面两行不写就用默认值：阿里云百炼工作空间接口 + qwen3.8-max（agent.py 的 DEFAULT_LLM_*）
# 换用公共 DashScope 时两行要一起写，模型名也要换成该接口下存在的：
# AGENT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# AGENT_LLM_MODEL=qwen-plus
```

配置优先级：**命令行参数（`--api-key` / `--base-url` / `--model`）> 当前环境变量 > `.env` 补入的值 > 代码默认常量**。shell 中已 `export` 的同名变量不会被 `.env` 覆盖。

`.env` 与 `.env.*` 已在 `.gitignore` 中忽略，不会上传到 GitHub。任何兼容 OpenAI Chat Completions 协议的云端服务或本地推理服务（如 vLLM、Ollama 的兼容接口）都可以使用。

## 6. 自检与测试

建议按由轻到重的顺序自检：

```bash
# 1. 脚本语法与静态编译检查
python -m compileall -q src scripts tests run.py
bash -n run_gui.sh scripts/setup_env.sh

# 2. 单元测试（离线运行，不需要真实模型权重或 LLM 密钥）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest -q

# 3. SAM 3 权重与导入检查（未装好 PyTorch 时加 --weights-only 只查文件）
python scripts/check_sam3.py --checkpoint checkpoints/sam3.pt

# 4. GraspGenX 权重与夹爪完整性检查
python scripts/download_graspgenx_assets.py --verify-only

# 5. 智能体配置检查（只打印模型、接口与密钥前 8 位，不发请求、不加载仿真）
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" --dry-run
```

## 7. 四类模式的最小验收命令

所有命令在项目根目录执行。无窗口环境下不加 `--viewer` 即使用 EGL 离屏渲染；想保存视频可加 `--record`（生成 `overview.mp4`；智能体入口还会保存每次拍照的 `capture_NN_rgb.png` 与 `capture_NN_segmentation.png`）。

```bash
# 模式 ①：纯 SAM 3（SAM 3 分割 + 启发式抓放，不加载 GraspGenX）
python run.py --backend sam --grasp-backend heuristic \
  --prompt "blue cube" --basket-prompt "orange box" \
  --width 960 --height 720 --output outputs/accept_sam3_only

# 模式 ②：完全不用 SAM 3 的 GraspGenX（颜色分割给掩码，不需要 sam3.pt）
python run.py --backend color --grasp-backend graspgenx --object blue_cube \
  --width 960 --height 720 --output outputs/accept_color_ggx

# 模式 ③：SAM 3 + GraspGenX（单物体或多物体序列）
python run.py --backend sam --grasp-backend graspgenx --object blue_cube \
  --prompt "blue cube" --basket-prompt "orange box" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/accept_sam3_ggx

python run.py --backend sam --grasp-backend graspgenx \
  --basket-prompt "orange box" \
  --grasp-sequence "blue_cube:blue cube" "object_a:red hexagonal prism" "object_c:yellow frustum" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/accept_ggx_seq

# 模式 ④：LLM 智能体（需先配置好 .env）
python scripts/run_agent.py --instruction "把蓝色方块放进橙色篮子" \
  --max-steps 15 --record --output outputs/accept_agent
```

检查通过标准：前三类的 `result.json` 中 `success` 为 `true`；智能体的 `agent_log.json` 中 `success` 为 `true`（执行过抓取的每个物体都经物理裁判 `check_success` 确认入篮）。智能体每次任务允许在最大步数内重试，但抓取会推动物体：工具层在每次 `execute_grasp` 后作废旧候选，重试必须重新 `capture_and_segment` + `plan_grasps`；抓取后未先 `check_success` 确认同一物体的下一步会被循环直接拒绝（连续两次后放行）。个别物体对抓取参数敏感时可在指令中明确目标并适当增加 `--max-steps`。`run_agent.py` 的 `--realtime` 把物理节拍对齐墙钟时间，无窗口时也生效，只是整轮跑得更慢。

带窗口观察动画：

```bash
# 方式一：用包装脚本（默认开启 --viewer --realtime --keep-open）
bash run_gui.sh --backend sam --prompt "blue cube" --basket-prompt "orange box" \
  --width 960 --height 720

# 方式二：直接给 run.py 加窗口参数
python run.py --backend sam --prompt "blue cube" --basket-prompt "orange box" \
  --width 960 --height 720 --viewer --realtime --keep-open --output outputs/gui_check
```

`run_gui.sh` 默认使用当前激活 conda 环境的 Python；未激活环境时会退回系统 `python`，若报找不到模块或解释器，请先 `conda activate mujoco_sam3`，或显式指定 `PANDA_PYTHON=/你的/python路径 bash run_gui.sh ...`。

## 8. 常见问题排查

| 现象 | 原因与处理 |
|---|---|
| `ModuleNotFoundError: No module named 'sam3'` 或 `torch` | 未激活安装依赖的环境，或 `python` 指向系统解释器。确认 `which python` 指向你的 conda 环境 |
| 提示 `--backend sam uses SAM 3 and requires --prompt` | `--backend sam` 必须显式提供 `--prompt`；多物体序列可用 `--grasp-sequence` 提供 |
| 报找不到篮子（`PerceptionError`） | CLI 的 `--basket-prompt` 默认字面量是 `basket`，在本场景置信度低于默认阈值 0.5。橙篮请显式传 `--basket-prompt "orange box"`，黑篮 `basket_b` 传 `"black box"`（`black basket` 也检不出） |
| 某些物体在 GraspGenX 模式下被 `skipped` / 点云不足 | GraspGenX 采样器要求目标点云不少于 100 点。多物体序列请加 `--width 960 --height 720`（640×480 下窄物体点数可能不够） |
| `--checkpoint` 报错文件不存在 | 显式传入的路径拼写有误或目录内没有 `sam3.pt` / `sam3.safetensors`；程序对显式路径不做回退 |
| GUI 窗口报错 `GLFW` / `DISPLAY` | 无桌面或 SSH 会话不能开窗口。去掉 `--viewer`（自动用 `egl` 离屏渲染），或改用 `--record` 输出视频 |
| 偶发 `cudaGetDeviceCount ... Error 304` | 笔记本 GPU 电源状态切换引起的瞬时驱动错误，确认 `nvidia-smi` 正常后重跑命令即可 |
