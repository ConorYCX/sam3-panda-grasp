"""ReAct agent loop: LLM reasons about robot state and calls tools to act.

The agent follows the Thought -> Action -> Observation cycle:
1. LLM receives the task instruction and tool results so far
2. LLM outputs a thought (reasoning) and an action (tool call)
3. The tool is executed, its result becomes the next observation
4. Repeat until the LLM outputs a final answer or max steps is reached

LLM backend: any OpenAI-compatible API (GPT-4o, Claude via proxy, local Ollama).
Configure via environment variables:
    AGENT_LLM_BASE_URL  (default: https://api.openai.com/v1)
    AGENT_LLM_API_KEY   (default: empty)
    AGENT_LLM_MODEL     (default: gpt-4o)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

from .tools import TOOL_SCHEMAS, RobotTools


# ---------------------------------------------------------------------------
# System prompt: tells the LLM its role, available tools, and output format
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
你是一个机器人抓取任务规划智能体。你控制一台 Franka Panda 7-DOF 机械臂，\
在 MuJoCo 仿真桌面上完成抓取放置任务。

## 相机配置
采用“眼在手外”（eye-to-hand）固定俰视相机，位于桌面正上方 1.35m，\
不会随机械臂移动。每次拍照都能看到全桌面。

## 可用工具（参数名必须完全一致）

1. list_scene_objects()
   - 无参数。返回物体清单（相当于人类告诉你的先验）：name/color/shape/size/suggested_prompt
   - 注意：清单不含位置。物体在哪里、怎么夹，必须靠 capture_and_segment 用相机自己确认

2. capture_and_segment(prompt, basket_prompt)
   - prompt: str — 英文描述目标物体，如 "red block"
   - basket_prompt: str — 英文描述篮子，橙色篮子用 "orange box"，蓝色篮子用 "blue box"

3. plan_grasps()
   - 无参数。基于上次分割结果生成抓取候选

4. execute_grasp(candidate_index, target_basket)
   - candidate_index: int — 候选排名，从 0 开始
   - target_basket: str — 放置目标篮子名，"basket"(橙色) 或 "basket_b"(蓝色)，默认 "basket"

5. check_success(object_name)
   - object_name: str — MuJoCo body 名称，如 "object_a", "blue_cube"

6. rewind_arm()
   - 无参数。平滑回收机械臂到安全位置

## 工作流程
1. 调用 list_scene_objects 获取物体清单（知道“有什么”，但不知道“在哪里”）
2. 将用户指令与物体属性对应，确定目标 body name
3. capture_and_segment(prompt=物体的 suggested_prompt) —— 这一步才用相机真正定位物体
4. plan_grasps()
5. execute_grasp(candidate_index=0, target_basket="目标篮子")
6. check_success(object_name="body名")
7. 失败则 rewind_arm → 尝试下一个 candidate_index

## 多物体分拣
当用户要求把不同物体放到不同篮子时，对每个物体重复步骤 3-6，\
在 execute_grasp 中指定不同的 target_basket。

## SAM3 Prompt 规则
- 英文，2-3 个词，"颜色 + 形状"
- 直接用 list_scene_objects 返回的 suggested_prompt
- 篮子: "orange box" 或 "blue box"（SAM3 对 box 这个词得分最高）

## 重试策略
- 失败后 rewind_arm，尝试下一个 candidate_index
- 连续 3 次失败后重新 capture_and_segment + plan_grasps
- 最多 5 次，超过报告失败

## 输出格式
每步:
Thought: <推理>
Action: {"tool": "工具名", "args": {参数}}

结束:
Thought: <总结>
Final Answer: <结果>
"""


# ---------------------------------------------------------------------------
# LLM client wrapper
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 默认 LLM 配置（修改这里即可换模型/换平台）
# ---------------------------------------------------------------------------
# 默认使用阿里通义千问 DashScope 兼容接口
# API Key 申请地址: https://dashscope.console.aliyun.com/apiKey
# 安全提示：切勿把真实 API Key 硬编码进源码（会随 Git 仓库公开泄漏）。
# 运行前用环境变量传入：export AGENT_LLM_API_KEY=sk-xxx
# 若用专属工作空间接口，另设：export AGENT_LLM_BASE_URL=https://.../compatible-mode/v1
DEFAULT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LLM_MODEL = "qwen3.8-max"  # 可选: qwen-turbo(快/便宜), qwen-plus(均衡), qwen-max(强)
DEFAULT_LLM_API_KEY = ""  # 留空，强制通过环境变量/命令行传入，避免密钥入库


class LLMClient:
    """Thin wrapper around any OpenAI-compatible chat completion API.

    配置优先级（高→低）:
        1. 代码直传参数:  LLMClient(api_key="sk-xxx")
        2. 命令行参数:    --api-key sk-xxx --model qwen-plus --base-url ...
        3. 环境变量:      AGENT_LLM_API_KEY / AGENT_LLM_MODEL / AGENT_LLM_BASE_URL
        4. 本文件顶部默认值: DEFAULT_LLM_*
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        from openai import OpenAI  # lazy import: only needed when agent is used

        self.model = (
            model
            or os.environ.get("AGENT_LLM_MODEL")
            or DEFAULT_LLM_MODEL
        )
        self.client = OpenAI(
            base_url=(
                base_url
                or os.environ.get("AGENT_LLM_BASE_URL")
                or DEFAULT_LLM_BASE_URL
            ),
            api_key=(
                api_key
                or os.environ.get("AGENT_LLM_API_KEY")
                or DEFAULT_LLM_API_KEY
            ),
        )

    def chat(self, messages: list[dict[str, str]], tools: list[dict] | None = None) -> str:
        """Send messages and return the assistant's text response."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        # Handle tool_calls in the response (OpenAI function calling format)
        if choice.message.tool_calls:
            # Convert tool calls to our text format for uniform parsing
            tc = choice.message.tool_calls[0]
            return f"Action: {tc.function.name}({tc.function.arguments})"
        return choice.message.content or ""


# ---------------------------------------------------------------------------
# ReAct parsing
# ---------------------------------------------------------------------------


def parse_react(text: str) -> tuple[str, dict | None]:
    """Parse LLM output into (thought, action_dict_or_None).

    Expected format:
        Thought: ...
        Action: {"tool": "name", "args": {...}}
    or:
        Thought: ...
        Final Answer: ...

    Returns action=None when a Final Answer is detected.
    """
    thought = ""
    action = None

    lines = text.strip().split("\n")
    thought_lines = []
    action_line = ""

    for line in lines:
        if line.startswith("Thought:"):
            thought_lines.append(line[len("Thought:"):].strip())
        elif line.startswith("Action:"):
            action_line = line[len("Action:"):].strip()
        elif line.startswith("Final Answer:"):
            # Final answer detected — no more actions
            thought_lines.append(line)
            action = None
            break
        elif thought_lines and not action_line:
            thought_lines.append(line.strip())

    thought = "\n".join(thought_lines)

    if action_line:
        action = _parse_action(action_line)

    return thought, action


def _parse_action(action_str: str) -> dict | None:
    """Parse various action formats into {"tool": ..., "args": ...}."""
    # Format 1: {"tool": "name", "args": {...}}
    # Format 2: name({"key": "value"})  (from OpenAI tool_calls conversion)
    # Format 3: name(key=value)

    action_str = action_str.strip()

    # Try JSON format first
    if action_str.startswith("{"):
        try:
            parsed = json.loads(action_str)
            if "tool" in parsed:
                return {"tool": parsed["tool"], "args": parsed.get("args", {})}
        except json.JSONDecodeError:
            pass

    # Try function-call format: name({...}) or name(args)
    paren_idx = action_str.find("(")
    if paren_idx > 0 and action_str.endswith(")"):
        func_name = action_str[:paren_idx].strip()
        args_str = action_str[paren_idx + 1:-1].strip()
        try:
            args = json.loads(args_str) if args_str else {}
        except json.JSONDecodeError:
            args = {}
        return {"tool": func_name, "args": args if isinstance(args, dict) else {}}

    # Fallback: treat the whole string as a tool name with no args
    if action_str and not action_str.startswith("{"):
        return {"tool": action_str.split()[0], "args": {}}

    return None


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


@dataclass
class AgentStep:
    """One step of the agent loop, for logging."""
    step_number: int
    thought: str
    action: dict | None
    observation: dict | None
    timestamp: float


def agent_loop(
    instruction: str,
    tools: RobotTools,
    llm: LLMClient,
    *,
    max_steps: int = 15,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the ReAct loop until completion or max_steps.

    Args:
        instruction: Natural language task, e.g. "把红色物体放进篮子里"
        tools: Live RobotTools instance
        llm: Configured LLM client
        max_steps: Safety limit on reasoning iterations
        verbose: Print each step to stdout

    Returns:
        {"success": bool, "final_answer": str, "steps": [...], "total_time_s": float}
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"任务指令: {instruction}\n\n请开始执行。"},
    ]

    steps: list[AgentStep] = []
    start_time = time.time()
    final_answer = ""
    success = False
    # 物理裁判确认已入篮的物体（来自 check_success 的真实返回，不依赖 LLM 文案）
    confirmed_objects: set[str] = set()

    for step_num in range(1, max_steps + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Step {step_num}/{max_steps}")
            print(f"{'='*60}")

        # Ask the LLM what to do next
        try:
            response_text = llm.chat(messages)
        except Exception as exc:
            final_answer = f"LLM 调用失败: {exc}"
            break

        # Parse the response
        thought, action = parse_react(response_text)

        if verbose and thought:
            print(f"Thought: {thought}")

        # Check for final answer
        if "Final Answer:" in response_text:
            final_answer = response_text.split("Final Answer:")[-1].strip()
            if verbose:
                print(f"Final Answer: {final_answer}")
            steps.append(AgentStep(step_num, thought, None, None, time.time()))
            break

        if action is None:
            # LLM didn't produce a valid action — nudge it
            messages.append({"role": "assistant", "content": response_text})
            messages.append({
                "role": "user",
                "content": "请输出一个 Action（JSON 格式）或 Final Answer 来结束任务。",
            })
            steps.append(AgentStep(step_num, thought, None, None, time.time()))
            continue

        # Execute the tool
        tool_name = action["tool"]
        tool_args = action.get("args", {})
        if verbose:
            print(f"Action: {tool_name}({json.dumps(tool_args, ensure_ascii=False)})")

        observation = tools.dispatch(tool_name, tool_args)
        if verbose:
            print(f"Observation: {json.dumps(observation, ensure_ascii=False, indent=2)}")

        # 记录物理裁判确认的入篮物体（check_success 返回 success=true）
        if tool_name == "check_success" and isinstance(observation, dict) and observation.get("success"):
            confirmed_objects.add(str(observation.get("object_name", "?")))

        steps.append(AgentStep(step_num, thought, action, observation, time.time()))

        # Feed observation back to LLM
        messages.append({"role": "assistant", "content": response_text})
        messages.append({
            "role": "user",
            "content": f"Observation: {json.dumps(observation, ensure_ascii=False)}",
        })

    else:
        final_answer = f"达到最大步数 {max_steps}，任务未完成"

    # 成功判定：以物理裁判为主（至少一个物体被 check_success 确认入篮）。
    # 文案只看“开头结论”是否声明失败——LLM 通常先给总体结论（任务完成/任务失败），
    # 中间“经历N次失败后成功”这类重试描述不应否决物理已确认的结果。
    answer_head = final_answer.strip()[:12]
    declared_failure = answer_head.startswith(
        ("任务失败", "失败", "无法", "未能", "未完成", "很抱歉", "抱歉"))
    success = bool(confirmed_objects) and not declared_failure

    total_time = time.time() - start_time
    if verbose:
        print(f"\n{'='*60}")
        print(f"Agent 结束 | 成功: {success} | 已入篮: {sorted(confirmed_objects)} "
              f"| 耗时: {total_time:.1f}s | 步数: {len(steps)}")
        print(f"{'='*60}")

    return {
        "success": success,
        "final_answer": final_answer,
        "confirmed_objects": sorted(confirmed_objects),
        "total_time_s": round(total_time, 2),
        "num_steps": len(steps),
        "steps": [
            {
                "step": s.step_number,
                "thought": s.thought,
                "action": s.action,
                "observation": s.observation,
            }
            for s in steps
        ],
    }
