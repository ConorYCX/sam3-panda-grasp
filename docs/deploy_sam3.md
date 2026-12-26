# SAM 3 单方块项目部署

本版本的 `--backend sam` 只向 SAM 3 提供当前 RGB 和两条文本。没有前景点、候选点、输入框、颜色阈值提示或 Grounding DINO。模型输出掩码结合深度生成机械臂运动目标；不把仿真物体真值送入模型。

## 复制项目和真实权重

复制完整 `zts_mujoco` 项目，包括 `assets`、`src`、`scripts`、`requirements.txt` 和权重。当前机器的 `checkpoints/sam3-mirror` 是指向 `/var/tmp/robot-sam3/sam3-mirror` 的软链接，普通保留链接的复制会在另一台机器上失效。

复制时需跟随链接（例如 `rsync -aL`），或单独将实际的 `sam3.safetensors` 放到新机器的 `checkpoints/sam3-mirror/` 中。无需复制旧 conda 环境、验证临时环境和 `outputs`。

已下载的镜像文件为 3,449,860,632 字节，SHA-256：

```text
127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026
```

## 安装

在项目目录执行。创建环境的命令必须整行复制：

```bash
conda create -n mujoco_sam3 python=3.12 pip -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate mujoco_sam3
python -I -m pip --isolated install --no-user -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 10
```

依赖使用 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、NumPy 1.26.4 和官方固定版本 SAM 3，适配 CUDA 12.8/RTX 50 系列。需要兼容的 NVIDIA 驱动与足够显存。安装后复用本地 `.safetensors`，不需要重新下载模型或进行 Hugging Face 登录。

## 无模型推理检查

下面只检查文件、包导入、API 和设备信息，不加载大模型，不运行图像推理：

```bash
python -I scripts/check_sam3.py --checkpoint checkpoints/sam3-mirror --sha256 127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026
python -I -m compileall -q src scripts tests run.py
bash -n run_gui.sh scripts/setup_env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -I -m pytest -q
```

尚未安装完整环境时，可加 `--weights-only` 仅检查本地权重。

## 在目标 GPU 上验收和展示

先检查文本分割与 RGB-D 定位：

```bash
python -I run.py --backend sam --prompt "blue cube" --basket-prompt "orange basket" --checkpoint checkpoints/sam3-mirror --perception-only --output outputs/sam3_perception
```

检查 `segmentation.png`、`targets.json` 和 `perception_evaluation.json`。识别不正确时调整自己的文本或 `--sam-threshold`；无有效目标会明确报错，不会自动回退到颜色分割。

启动完整单方块抓放和 MuJoCo GUI：

```bash
python -I run.py --backend sam --prompt "blue cube" --basket-prompt "orange basket" --checkpoint checkpoints/sam3-mirror --viewer --realtime --keep-open --output outputs/gui_single
```

指定初始方块中心并显示完整抓放：

```bash
python -I scripts/validate_positions.py --backend sam \
  --prompt "blue cube" --basket-prompt "orange basket" \
  --checkpoint checkpoints/sam3-mirror \
  --cube-xyz 0.18 -0.18 0.0205 \
  --viewer --realtime --keep-open \
  --output outputs/single_custom_gui
```

位置仅在场景初始化时设置。感知仍只给 SAM 3 图像和文本，运动目标由输出掩码和深度计算。结果写入 `outputs/single_custom_gui/custom_00/` 和该输出目录的 `summary.json`；窗口关闭后汇总 CSV 完成写出。

也可以使用：

```bash
bash run_gui.sh --prompt "blue cube" --basket-prompt "orange basket"
```

启动脚本使用当前激活的环境。已支持自动查找 `checkpoints/sam3.pt`、`checkpoints/sam3.safetensors`、`checkpoints/sam3-mirror/sam3.pt`、`checkpoints/sam3-mirror/sam3.safetensors`；显式 `--checkpoint` 优先。

GUI 需在有桌面显示的会话中启动。`--keep-open` 会在抓放完成后保持窗口；无窗口运行时去掉 `--viewer --realtime --keep-open` 即可。

## 可选的 GraspGenX 后端

`--grasp-backend graspgenx` 是可选的学习抓取路径，依赖外部的 `graspgenx` 包与权重，不在 `requirements.txt` 内；安装、权重目录与参数说明见 [GraspGenX 抓取说明](graspgenx_grasping.md)。不装它时默认的 heuristic 路径不受影响。

多物体连续抓取并显示 MuJoCo 动画（同一进程、场景不重置）：

```bash
bash run_gui.sh --backend sam --basket-prompt "orange container" \
  --grasp-backend graspgenx \
  --grasp-sequence "object_a:red object" "object_b:green object on the right" \
    "object_c:yellow object" "object_d:purple object" "object_e:teal object" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --output outputs/graspgenx_sequence_gui
```

无窗口验收时去掉 `run_gui.sh` 的窗口开关，改用 `--record` 保存 `overview.mp4`：

```bash
python -I run.py --backend sam --basket-prompt "orange container" \
  --grasp-backend graspgenx \
  --grasp-sequence "object_a:red object" "object_c:yellow object" \
  --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
  --width 960 --height 720 --record --output outputs/graspgenx_sequence
```

多物体序列必须使用 960×720 或更高分辨率：GraspGenX 要求物体点云至少 100 点，640×480 下窄体会被跳过。

本机已用真实 SAM 3 权重完成单物体与多物体序列的端到端抓放；4 GB 显存的旧机器仍不足以完成推理。静态检查、接口测试和物理控制回归不能代替目标机器上的完整模型验收。
