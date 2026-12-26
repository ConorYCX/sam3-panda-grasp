# RTX 5080 · SAM 3 / MuJoCo 部署与启动说明

部署日期：2026-10-19。服务器：`10.25.10.166`，用户：`l`。

**已完成部署：两个项目均在新环境下通过无窗口完整运行和 MuJoCo 实时窗口演示；分类任务两种模式均完成 6/6。**

## 环境与目录

| 项目 | 实际配置 |
| --- | --- |
| 单方块抓放 | `/home/l/zts_mujoco` |
| 六方块分类 | `/home/l/zts_mujoco_sort` |
| SAM 3 权重目录 | `/home/l/robot-sam3` |
| 权重文件 | `/home/l/robot-sam3/sam3.safetensors` |
| 新虚拟环境 | `/home/l/envs/mujoco_sam3` |
| Python | 3.12.15 |
| Python 可执行文件 | `/home/l/envs/mujoco_sam3/bin/python` |
| PyTorch / torchvision | `2.10.0+cu128` / `0.25.0+cu128` |
| PyTorch CUDA 运行时 | 12.8 |
| MuJoCo / NumPy | `3.12.0` / `1.26.4` |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU，约 16GB 显存 |
| NVIDIA 驱动 | 580.119.02 |
| 依赖清单 | `/home/l/requirements_mujoco_sam3.txt` |
| 已安装版本完整记录 | `/home/l/deploy_logs/requirements.lock.txt` |

此处新建的是独立 Python venv，使用下面的 `source` 命令激活。不要使用原文档中的 `conda activate mujoco_sam3`；服务器上原有 conda 环境仍然保留。requirements 注释中的 3.12.13 是原验证机器版本，本机实际安装的是同属 Python 3.12 的 3.12.15，所有明确固定的依赖版本均按用户提供的清单核对通过。

`nvidia-smi` 显示的 CUDA 13.0 是驱动支持上限；本环境实际使用的 `torch.version.cuda` 为 **12.8**。系统也已有 `/usr/local/cuda-12.8`。

## 最快启动

在服务器的图形桌面终端，分别启动两个项目：

```bash
bash /home/l/start_zts_mujoco.sh
```

```bash
bash /home/l/start_zts_mujoco_sort.sh
```

两个入口均固定使用新环境和 `/home/l/robot-sam3` 权重，包含 `--viewer --realtime --keep-open`。运行结束后窗口会保留，手动关闭即可；建议逐个运行，关闭前一个后再启动另一个。

通过 SSH 执行上述入口时，窗口显示在服务器已有的图形桌面 `:0` 上，不会自动显示到 Windows 本机。入口默认使用 `/home/l/.Xauthority`，也支持继承已有的 `DISPLAY` 与 `XAUTHORITY`。

## 手动启动命令

### 公共准备

```bash
ssh l@10.25.10.166
source /home/l/envs/mujoco_sam3/bin/activate
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/l/.Xauthority}"
```

### 工程 1：单方块抓放

无窗口，执行 SAM 3 文本定位和完整抓取放置：

```bash
cd /home/l/zts_mujoco
python -I run.py --backend sam \
  --checkpoint /home/l/robot-sam3 \
  --prompt "blue cube" --basket-prompt "orange basket" --sam-threshold 0.2 \
  --output outputs/single_run
```

图形展示：

```bash
cd /home/l/zts_mujoco
python -I run.py --backend sam \
  --checkpoint /home/l/robot-sam3 \
  --prompt "blue cube" --basket-prompt "orange basket" --sam-threshold 0.2 \
  --viewer --realtime --keep-open \
  --output outputs/gui_single
```

指定方块初始坐标：

```bash
cd /home/l/zts_mujoco
python -I scripts/validate_positions.py --backend sam \
  --checkpoint /home/l/robot-sam3 \
  --prompt "blue cube" --basket-prompt "orange basket" --sam-threshold 0.2 \
  --cube-xyz 0.18 -0.18 0.0205 \
  --viewer --realtime --keep-open \
  --output outputs/single_custom_gui
```

### 工程 2：六方块分类

无窗口，执行完整分类抓放：

```bash
cd /home/l/zts_mujoco_sort
python -I run.py --backend sam \
  --checkpoint /home/l/robot-sam3 \
  --output outputs/sort_run
```

图形展示：

```bash
cd /home/l/zts_mujoco_sort
python -I run.py --backend sam \
  --checkpoint /home/l/robot-sam3 \
  --viewer --realtime --keep-open \
  --output outputs/gui_sam3
```

本次分类目标描述已调整为 `blue open box`、`red open box`、`green open box`，阈值仍为默认的 0.5，分别对应仿真场景中的三个同色容器；方块描述与每色两个方块的任务不变。文本任务配置位于 `/home/l/zts_mujoco_sort/configs/sam3_tasks.json`；方块坐标、随机区域和最小间距位于 `/home/l/zts_mujoco_sort/configs/layout.json`。

检查 seed=42 的随机布局，不加载模型：

```bash
cd /home/l/zts_mujoco_sort
python -I run.py --shuffle --seed 42 --layout-only \
  --output outputs/layout_seed42
```

展示固定随机布局：

```bash
bash /home/l/start_zts_mujoco_sort.sh \
  --shuffle --seed 42 --output outputs/gui_seed42
```

指定坐标和随机完整抓放命令供后续使用；本次完整抓放验收使用项目默认布局。

## 验证结果

四次完整运行均使用真实 SAM 3 文本推理，记录为 `backend=sam`、`model=sam3`、`device=cuda:0`、`success=true`，进程退出码均为 0。分类任务在两种模式下均为 `sorted_count=6`，三个任务各完成 2 个方块。

| 项目 | 模式 | 结果 | 总耗时 | 进程显存峰值 | 进程内存峰值（RSS） |
| --- | --- | --- | --- | --- | --- |
| 单方块抓放 | 无窗口 | 通过 | 9.26 秒 | 2.94 GiB | 3.87 GiB |
| 单方块抓放 | 实时 GUI | 通过 | 28.79 秒 | 3.15 GiB | 5.23 GiB |
| 六方块分类 | 无窗口 | 通过 | 14.39 秒 | 2.94 GiB | 6.88 GiB |
| 六方块分类 | 实时 GUI | 通过 | 141.94 秒 | 3.15 GiB | 4.08 GiB |

峰值按约 1 秒间隔采样，为本次运行观测值，未计入桌面和其他程序的占用。总耗时包含模型加载；GUI 模式按照实时物理速度展示。自动验收使用 `--viewer --realtime`，完成后自动退出；日常启动入口额外包含 `--keep-open`。

- 单方块项目：51 项测试通过；分类项目：52 项测试通过，共 103 项。包含本次新增的 4 项精度回归测试。
- 调整分类文本后，13 项配置与命令行相关测试再次通过。
- CUDA 实际矩阵运算、SAM 3 导入与 API、代码编译、启动脚本语法检查通过。
- `seed=42` 随机布局的 `--layout-only` 检查通过。

完整运行产物保存在以下服务器目录，可查看 `result.json`、分割图和场景图：

```text
/home/l/zts_mujoco/outputs/deploy_20261019_headless/
/home/l/zts_mujoco/outputs/deploy_20261019_gui/
/home/l/zts_mujoco_sort/outputs/deploy_20261019_headless/
/home/l/zts_mujoco_sort/outputs/deploy_20261019_gui/
```

验证总记录：`/home/l/deploy_logs/validation_summary.json`。逐次运行日志为该目录下的 `single_headless.log`、`single_gui.log`、`sort_headless.log`、`sort_gui.log`；资源采样记录为同名的 `.metrics.json`。


## 文件变更、备份与空间

部署前可用空间约 9.6GiB，最终可用空间 **12.56GiB**（`df -h` 显示约 13G）。

安装期间清理了约 11.5GB 可重新生成的 pip 缓存，并移除了本次解压的约 1.1GB 安装临时文件。保留了项目、旧环境、旧备份、权重，以及原始 `wheels.tar`、Python 解释器压缩包和 SAM 3 源码压缩包。新环境约占 7.5GB，独立 Python 解释器目录约占 228MB。

### 已处理的问题

- 单方块项目的 `checkpoints/sam3-mirror` 原来指向旧机器的 `/var/tmp/robot-sam3/sam3-mirror`，已改为 `/home/l/robot-sam3`，共用一份约 3.3GB 的权重。
- 旧离线依赖包缺少 PyTorch 的部分 CUDA 库，且包含 `iopath==0.1.9`；已补齐 CUDA 依赖并安装清单要求的 `iopath==0.1.10`。
- 两个项目的 `src/panda_pick_place/vision.py` 均已修正精度转换：SAM 3 解码器关闭 autocast 的 FFN 投影保留 FP32，其余模型仍使用混合精度。修复实际推理中的 `Float and BFloat16` 类型冲突，并各增加两项调用真实解码器的回归测试。
- 单方块命令使用 `--sam-threshold 0.2`：原 `orange basket` 在该仿真图像中的得分约为 0.27，低于原默认阈值 0.5；保留原文本并调整阈值后，完整抓放通过。
- 分类配置将容器描述由 `颜色 basket` 改为 `颜色 open box`，以匹配场景外观并区分同色方块；初始场景的目标容器得分约 0.84–0.93，可使用默认阈值 0.5。
- 新增 `/home/l/start_zts_mujoco.sh` 和 `/home/l/start_zts_mujoco_sort.sh`，固定解释器、权重路径与图形展示参数。

变更前的文件保存在 `/home/l/backup_deploy_20261019_1545/`；先前的完整备份 `/home/l/backup_deploy_20261019_140551/` 保留。原有 conda 环境保留。

### 使用时注意

- 请激活 `/home/l/envs/mujoco_sam3`；不要激活项目自带的旧 `.venv`，它仍带有原主机的解释器路径。
- 原 `/home/l/install_mujoco_sam3.sh` 是依赖不完整的旧安装入口，不需要再次执行。日常启动直接使用上面的两个入口即可。
- `--keep-open` 下，任务结束后进程仍会等待窗口关闭，这是正常行为。
- 指定新的 `--output` 可保留每次结果；重复使用同一个输出目录会覆盖同名结果文件。
- 日志中的 `pkg_resources`、`timm.models.layers` 弃用提示不影响本次已验证的运行。
- 服务器外网下载曾遇到 HTTPS 证书校验错误，本次通过本机下载后传入安装；已部署的两个项目可使用本地权重离线启动。后续重装或新增依赖时，需要恢复正常的下载连接或准备离线包。

本说明另存于服务器：`/home/l/DEPLOYMENT_20261019.md`。
