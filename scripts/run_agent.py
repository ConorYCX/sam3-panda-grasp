#!/usr/bin/env python3
"""LLM Agent 演示入口：用自然语言指令驱动机器人抓取。

Usage:
    python scripts/run_agent.py --instruction "把红色物体放进篮子里"
    python scripts/run_agent.py --instruction "pick up the blue cube" --viewer
    python scripts/run_agent.py --instruction "依次抓取黄色和绿色物体" --max-steps 20

Environment variables (also read from project-root .env if present):
    AGENT_LLM_BASE_URL  - OpenAI-compatible API endpoint (default: see agent.py DEFAULT_LLM_BASE_URL)
    AGENT_LLM_API_KEY   - API key (required; .env file is git-ignored)
    AGENT_LLM_MODEL     - Model name (default: qwen3.8-max)
    MUJOCO_GL           - Rendering backend (auto-set to egl for headless)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running from the project root without installation
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="LLM Agent 驱动 Panda 机械臂完成抓取任务（课程演示）"
    )
    p.add_argument("--instruction", required=True,
                   help="自然语言任务指令，如 '把红色物体放进篮子里'")
    p.add_argument("--scene", type=Path, default=ROOT / "assets/scene.xml",
                   help="MuJoCo 场景文件路径")
    p.add_argument("--backend", choices=["sam", "color"], default="sam",
                   help="感知后端 (default: sam)")
    p.add_argument("--checkpoint", type=Path,
                   help="SAM3 权重路径（默认自动查找 checkpoints/）")
    p.add_argument("--device", default="cuda",
                   help="推理设备 (default: cuda)")
    p.add_argument("--sam-threshold", type=float, default=0.3,
                   help="SAM3 置信度阈值 (default: 0.3)。本场景有效提示词实测得分 0.50~0.91，"
                        "0.3 能保留全部有效目标，同时滤掉 0.15~0.24 的低分误检")
    p.add_argument("--width", type=int, default=960,
                   help="相机渲染宽度（GraspGenX 需 ≥960 以保证点云足够，否则候选全被筛掉）")
    p.add_argument("--height", type=int, default=720,
                   help="相机渲染高度（GraspGenX 需 ≥720）")
    p.add_argument("--grasp-checkpoint", type=Path,
                   help="GraspGenX 权重根目录")
    p.add_argument("--grasp-assets", type=Path,
                   help="GraspGenX 夹爪资产目录")
    p.add_argument("--viewer", action="store_true",
                   help="显示 MuJoCo 可视化窗口")
    p.add_argument("--realtime", action="store_true",
                   help="把物理仿真节拍对齐墙钟时间（无窗口时也能用，只是跑得慢）")
    p.add_argument("--record", action="store_true",
                   help="把整轮仿真写成 overview.mp4（640x480、20 fps），"
                        "并保存每次拍照的 RGB 与分割叠加图")
    p.add_argument("--max-steps", type=int, default=15,
                   help="Agent 最大推理步数 (default: 15)")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/agent_demo",
                   help="输出目录 (default: outputs/agent_demo)")
    p.add_argument("--model", default=None,
                   help="LLM 模型名（覆盖 AGENT_LLM_MODEL 环境变量）")
    p.add_argument("--base-url", default=None,
                   help="LLM API 地址（覆盖 AGENT_LLM_BASE_URL 环境变量）")
    p.add_argument("--api-key", default=None,
                   help="LLM API Key（覆盖 AGENT_LLM_API_KEY 环境变量）")
    p.add_argument("--dry-run", action="store_true",
                   help="仅验证环境配置，不实际运行 agent")

    args = p.parse_args(argv)

    # --- Set rendering backend (MUST be before any mujoco import) ---
    # viewer 模式需要 glfw（窗口渲染），headless 用 egl（离屏渲染）
    gl_backend = "glfw" if args.viewer else "egl"
    os.environ["MUJOCO_GL"] = gl_backend

    # .env 只能补入未设置的键，且必须在任何 panda_pick_place 导入之前完成：
    # agent → tools → control 会拉起 mujoco，而 mujoco 在首次导入时就冻结 MUJOCO_GL。
    from panda_pick_place.agent import load_env_file
    load_env_file(ROOT / ".env")

    # --- Validate scene ---
    if not args.scene.is_file():
        print(f"ERROR: 场景文件不存在: {args.scene}")
        print("请先运行: python scripts/download_assets.py")
        return 1

    # --- Resolve SAM checkpoint ---
    from panda_pick_place.cli import resolve_checkpoint
    checkpoint = resolve_checkpoint(args.checkpoint) if args.backend == "sam" else None

    # --- Dry run: just check imports and config ---
    if args.dry_run:
        print("=== Dry Run: 环境检查 ===")
        print(f"Scene: {args.scene} (exists)")
        print(f"Backend: {args.backend}")
        print(f"Checkpoint: {checkpoint}")
        print(f"Device: {args.device}")
        print(f"Viewer: {args.viewer}")
        try:
            import openai
            print(f"OpenAI SDK: {openai.__version__}")
        except ImportError:
            print("OpenAI SDK: NOT INSTALLED (pip install openai)")
            return 1
        from panda_pick_place.agent import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_LLM_API_KEY
        model = args.model or os.environ.get("AGENT_LLM_MODEL") or DEFAULT_LLM_MODEL
        base_url = args.base_url or os.environ.get("AGENT_LLM_BASE_URL") or DEFAULT_LLM_BASE_URL
        api_key = args.api_key or os.environ.get("AGENT_LLM_API_KEY") or DEFAULT_LLM_API_KEY
        key_display = api_key[:8] + "..." if len(api_key) > 8 else api_key
        print(f"LLM Model: {model}")
        print(f"LLM Base URL: {base_url}")
        print(f"LLM API Key: {key_display}")
        if not api_key or api_key == "sk-placeholder":
            print("\n提示：API Key 未配置。正式运行前请任选一种方式设置：")
            print("  方法1（推荐）: 在项目根目录 .env 文件写入 AGENT_LLM_API_KEY=sk-your-key")
            print("  方法2: export AGENT_LLM_API_KEY='sk-your-key'")
            print("  方法3: 命令行加 --api-key sk-your-key")
        print("\n=== Dry Run 完成 ===")
        return 0

    # --- Import heavy modules ---
    print(f"正在初始化仿真环境...")
    from panda_pick_place.tools import RobotTools
    from panda_pick_place.agent import LLMClient, agent_loop

    # --- Build tools ---
    args.output.mkdir(parents=True, exist_ok=True)
    tools = RobotTools(
        scene=args.scene,
        backend=args.backend,
        checkpoint=checkpoint,
        device=args.device,
        sam_threshold=args.sam_threshold,
        width=args.width,
        height=args.height,
        grasp_checkpoint=args.grasp_checkpoint,
        grasp_assets=args.grasp_assets,
        viewer=args.viewer,
        realtime=args.realtime,
        record=args.output / "overview.mp4" if args.record else None,
    )

    # --- Build LLM client ---
    llm = LLMClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )

    # --- Run agent ---
    print(f"\n{'#'*60}")
    print(f"# LLM Agent 抓取演示")
    print(f"# 指令: {args.instruction}")
    print(f"# 模型: {llm.model}")
    print(f"{'#'*60}\n")

    try:
        result = agent_loop(
            instruction=args.instruction,
            tools=tools,
            llm=llm,
            max_steps=args.max_steps,
            verbose=True,
        )
    except KeyboardInterrupt:
        print("\n用户中断")
        result = {"success": False, "final_answer": "用户中断", "steps": []}
    finally:
        tools.close()

    # --- Save log ---
    log_path = args.output / "agent_log.json"
    log_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n日志已保存: {log_path}")

    return 0 if result.get("success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
