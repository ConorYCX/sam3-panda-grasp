"""ReAct agent loop: LLM reasons about robot state and calls tools to act.

The agent follows the Thought -> Action -> Observation cycle:
1. LLM receives the task instruction and tool results so far
2. LLM outputs a thought (reasoning) and an action (tool call)
3. The tool is executed, its result becomes the next observation
4. Repeat until the LLM outputs a final answer or max steps is reached

LLM backend: any OpenAI-compatible API (Qwen, GPT-4o, local Ollama, ...).
Precedence: CLI flags > AGENT_LLM_* environment variables (.env fills unset keys)
            > the DEFAULT_LLM_* constants below.
    AGENT_LLM_BASE_URL  (default: Aliyun Bailian workspace endpoint, see DEFAULT_LLM_BASE_URL)
    AGENT_LLM_MODEL     (default: qwen3.8-max, see DEFAULT_LLM_MODEL)
    AGENT_LLM_API_KEY   (default: empty, must be provided)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tools import RobotTools


def load_env_file(path: str | Path | None = None) -> dict[str, str]:
    """Load ``KEY=VALUE`` lines from ``.env`` into ``os.environ`` (never overriding set vars).

    Missing files are ignored. Supports blank lines, ``#`` comments, an optional
    ``export `` prefix and surrounding single/double quotes. Returns the values
    read from the file (not all environment variables).
    """
    env_path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)
            loaded[key] = value
    return loaded


# ---------------------------------------------------------------------------
# System prompt: tells the LLM its role, available tools, and output format
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
你是一个机器人抓取任务规划智能体。你控制一台 Franka Panda 7-DOF 机械臂，\
在 MuJoCo 仿真桌面上完成抓取放置任务。

## 相机配置
采用“眼在手外”（eye-to-hand）固定俯视相机，位于桌面正上方 1.35m，\
不会随机械臂移动。每次拍照都能看到全桌面。

## 可用工具（参数名必须完全一致）

1. list_scene_objects()
   - 无参数。返回物体清单（相当于人类告诉你的先验）：name/color/shape/size/suggested_prompt
   - 注意：清单不含位置。物体在哪里、怎么夹，必须靠 capture_and_segment 用相机自己确认

2. capture_and_segment(prompt, basket_prompt)
   - prompt: str — 英文描述目标物体，如 "red block"
   - basket_prompt: str — 英文描述篮子，橙色篮子用 "orange box"，黑色篮子用 "black box"

3. plan_grasps()
   - 无参数。基于上次分割结果生成抓取候选

4. execute_grasp(candidate_index, target_basket)
   - candidate_index: int — 候选排名，从 0 开始
   - target_basket: str — 放置目标篮子名，"basket"(橙色) 或 "basket_b"(黑色)，默认 "basket"

5. check_success(object_name)
   - object_name: str — MuJoCo body 名称，如 "object_a", "blue_cube"
   - basket_name 可省略，省略时自动报告物体实际所在的篮子

6. rewind_arm()
   - 无参数。平滑回收机械臂到安全位置

## 工作流程
1. 调用 list_scene_objects 获取物体清单（知道“有什么”，但不知道“在哪里”）
2. 将用户指令与物体属性对应，确定目标 body name
3. capture_and_segment(prompt=物体的 suggested_prompt) —— 这一步才用相机真正定位物体
4. plan_grasps()
5. execute_grasp(candidate_index=0, target_basket="目标篮子")
6. check_success(object_name="body名")
7. 失败则 rewind_arm → 重新 capture_and_segment + plan_grasps → 再 execute_grasp
   （抓取会推动物体，旧候选一律作废，不许直接换 candidate_index 复用）

## 多物体分拣
当用户要求把不同物体放到不同篮子时，对每个物体重复步骤 3-6，\
在 execute_grasp 中指定不同的 target_basket。已经 check_success 成功的物体不要再处理。

## 结束条件
- execute_grasp 每次返回后，下一步必须是 check_success(object_name=它返回的 object_body)，\
不得跳过、不得改做别的工具、不得直接给 Final Answer
- 任务涉及的每个目标物体都要调用一次 check_success 并得到 success=true，之后才能给 Final Answer
- 只要有一个目标没能确认入篮，Final Answer 必须以“任务失败”开头，并说明是哪个物体

## SAM3 Prompt 规则
- 英文，2-3 个词，"颜色 + 形状"
- 直接用 list_scene_objects 返回的 suggested_prompt
- 篮子: "orange box" 或 "black box"（SAM3 对 box 这个词得分最高）

## 重试策略
- execute_grasp 失败后：check_success → rewind_arm → capture_and_segment → plan_grasps → execute_grasp
- 抓取会推动物体，所以每次重试都必须重新感知；plan_grasps / execute_grasp 若报“已过期/已作废”，
  说明你漏了 capture_and_segment
- 同一个物体最多重试 3 次，仍失败就跳过它继续下一个物体，最后在 Final Answer 里说明

## 输出格式
每步:
Thought: <推理>
Action: {"tool": "工具名", "args": {参数}}

结束:
Thought: <总结>
Final Answer: <结果>
"""


# ---------------------------------------------------------------------------
# 默认 LLM 配置（优先级最低的兜底值）
# ---------------------------------------------------------------------------
# 生效顺序：命令行 --base-url/--model/--api-key > 环境变量 AGENT_LLM_*（.env 会补入未设置的键）
#          > 下面三个常量。只要命令行或环境变量给了值，改这里就不会生效。
# 默认接口是阿里云百炼的专属工作空间地址（OpenAI 兼容协议），默认模型 qwen3.8-max。
# 换平台时接口与模型名要成套替换，例如公共 DashScope：
#   export AGENT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
#   export AGENT_LLM_MODEL=qwen-plus
# 密钥不要写进代码，用 .env 或环境变量传入：AGENT_LLM_API_KEY=sk-xxx
DEFAULT_LLM_BASE_URL = "https://ws-taaf5d3ibt69psyh.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_LLM_MODEL = "qwen3.8-max"
DEFAULT_LLM_API_KEY = ""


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

        load_env_file()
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
            timeout=120.0,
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
    frame_start: int = 0  # 录像帧号：工具开始执行前
    frame_end: int = 0    # 录像帧号：工具执行完成后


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
    # 物理裁判状态：attempted 记录执行过抓取的物体，checked 记录每个物体最近一次裁判结果
    attempted_objects: set[str] = set()
    checked_objects: dict[str, bool] = {}
    # 硬约束：execute_grasp 之后必须先用 check_success 确认同一个物体。
    # 提示语管不住的模型在这里被拦住，否则它会去反复感知一个已经入篮的物体。
    pending_check: str | None = None
    refused_checks = 0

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
            steps.append(AgentStep(step_num, thought, None, None, time.time(),
                                   tools.frame_count, tools.frame_count))
            break

        if action is None:
            # LLM didn't produce a valid action — nudge it
            messages.append({"role": "assistant", "content": response_text})
            messages.append({
                "role": "user",
                "content": "请输出一个 Action（JSON 格式）或 Final Answer 来结束任务。",
            })
            steps.append(AgentStep(step_num, thought, None, None, time.time(),
                                   tools.frame_count, tools.frame_count))
            continue

        # Execute the tool
        tool_name = action["tool"]
        tool_args = action.get("args", {})
        if verbose:
            print(f"Action: {tool_name}({json.dumps(tool_args, ensure_ascii=False)})")

        frame_start = tools.frame_count
        violating = (pending_check is not None
                     and not (tool_name == "check_success"
                              and str(tool_args.get("object_name", "")) == pending_check))
        if violating and refused_checks < 2:
            # 不执行工具，把违规动作退回给模型
            refused_checks += 1
            observation = {
                "status": "error",
                "message": f"违反流程：上一步抓取的是 {pending_check}，必须先确认它是否入篮",
                "hint": f"下一步只能调用 check_success(object_name=\"{pending_check}\")",
            }
        else:
            if violating:
                # 连续拒绝两次后放行，避免模型在同一个死循环里耗尽步数
                pending_check = None
            observation = tools.dispatch(tool_name, tool_args)
        if verbose:
            print(f"Observation: {json.dumps(observation, ensure_ascii=False, indent=2)}")

        # 记录抓过的物体与每个物体最近一次裁判结果（只认物理返回，不看 LLM 文案）
        if tool_name == "execute_grasp" and isinstance(observation, dict):
            body = observation.get("object_body")
            if body:
                attempted_objects.add(str(body))
                pending_check = str(body)
                refused_checks = 0
        if (tool_name == "check_success" and isinstance(observation, dict)
                and "success" in observation):
            checked_name = str(observation.get("object_name", "?"))
            checked_objects[checked_name] = bool(observation["success"])
            if pending_check == checked_name:
                pending_check = None

        steps.append(AgentStep(step_num, thought, action, observation, time.time(),
                               frame_start, tools.frame_count))

        # Feed observation back to LLM
        messages.append({"role": "assistant", "content": response_text})
        messages.append({
            "role": "user",
            "content": f"Observation: {json.dumps(observation, ensure_ascii=False)}",
        })

    else:
        final_answer = f"达到最大步数 {max_steps}，任务未完成"

    # 成功判定：抓过的每个物体都要被裁判确认入篮，且没有任何物体最近一次裁判为失败。
    # 文案只用来识别 LLM 自己声明的失败，避免“经历N次失败后成功”这类重试描述否决物理结果。
    confirmed_objects = {name for name, ok in checked_objects.items() if ok}
    unconfirmed_objects = sorted(attempted_objects - confirmed_objects)
    rejected_objects = sorted(name for name, ok in checked_objects.items() if not ok)
    answer_head = final_answer.strip()[:12]
    declared_failure = answer_head.startswith(
        ("任务失败", "失败", "无法", "未能", "未完成", "很抱歉", "抱歉"))
    success = (bool(attempted_objects) and not unconfirmed_objects
               and not rejected_objects and not declared_failure)

    total_time = time.time() - start_time
    if verbose:
        print(f"\n{'='*60}")
        print(f"Agent 结束 | 成功: {success} | 已入篮: {sorted(confirmed_objects)} "
              f"| 未确认: {unconfirmed_objects} | 裁判失败: {rejected_objects} "
              f"| 耗时: {total_time:.1f}s | 步数: {len(steps)}")
        print(f"{'='*60}")

    return {
        "success": success,
        "final_answer": final_answer,
        "confirmed_objects": sorted(confirmed_objects),
        "unconfirmed_objects": unconfirmed_objects,
        "rejected_objects": rejected_objects,
        "total_time_s": round(total_time, 2),
        "num_steps": len(steps),
        "steps": [
            {
                "step": s.step_number,
                "thought": s.thought,
                "action": s.action,
                "observation": s.observation,
                "frame_start": s.frame_start,
                "frame_end": s.frame_end,
            }
            for s in steps
        ],
    }
