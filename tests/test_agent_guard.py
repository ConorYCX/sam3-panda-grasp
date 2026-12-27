"""Guards that keep the agent honest about objects the gripper may have moved.

No simulation, GPU or network here: the tool layer is exercised through a bare
``RobotTools`` shell holding only a cache, and the loop through scripted tools
and a scripted LLM.
"""
import json

from panda_pick_place.agent import agent_loop
from panda_pick_place.tools import RobotTools, _SegmentCache


class _FakeTools:
    """Records dispatch calls and replays canned observations."""

    def __init__(self, results):
        self.results = results
        self.calls = []
        self.frame_count = 0

    def dispatch(self, tool_name, args):
        self.calls.append((tool_name, args))
        return self.results.get(tool_name, {"status": "ok"})


class _ScriptedLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self.model = "scripted"

    def chat(self, messages, tools=None):
        if not self._replies:
            return "Thought: 收尾\nFinal Answer: 任务成功"
        return self._replies.pop(0)


def _action(tool, **args):
    return ("Thought: 调用 " + tool + "\nAction: "
            + json.dumps({"tool": tool, "args": args}, ensure_ascii=False))


_GRASP_OK = {
    "execute_grasp": {"status": "success", "object_body": "object_a"},
    "check_success": {"success": True, "object_name": "object_a"},
}


def test_grasp_must_be_confirmed_before_any_other_tool():
    tools = _FakeTools(_GRASP_OK)
    llm = _ScriptedLLM([
        _action("execute_grasp", candidate_index=0),
        _action("capture_and_segment", prompt="green object"),
        _action("check_success", object_name="object_a"),
        "Thought: 完成\nFinal Answer: 任务成功",
    ])

    result = agent_loop("把红色物体放进篮子", tools, llm, max_steps=6, verbose=False)

    # The unconfirmed capture never reaches the tool layer.
    assert [name for name, _ in tools.calls] == ["execute_grasp", "check_success"]
    refused = result["steps"][1]
    assert refused["observation"]["status"] == "error"
    assert "check_success" in refused["observation"]["hint"]
    assert result["success"] is True


def test_two_refusals_then_the_tool_runs():
    tools = _FakeTools(_GRASP_OK)
    llm = _ScriptedLLM([
        _action("execute_grasp", candidate_index=0),
        _action("capture_and_segment", prompt="green object"),
        _action("capture_and_segment", prompt="green object"),
        _action("capture_and_segment", prompt="green object"),
        _action("check_success", object_name="object_a"),
        "Thought: 完成\nFinal Answer: 任务成功",
    ])

    result = agent_loop("把红色物体放进篮子", tools, llm, max_steps=8, verbose=False)

    assert [name for name, _ in tools.calls] == [
        "execute_grasp", "capture_and_segment", "check_success"]
    assert result["steps"][1]["observation"]["status"] == "error"
    assert result["steps"][2]["observation"]["status"] == "error"
    # 第三次违规放行，避免模型在同一个死循环里耗尽步数
    assert result["steps"][3]["observation"]["status"] == "ok"


def _tools_with_stale_cache(stale):
    tools = RobotTools.__new__(RobotTools)  # 不启动仿真，只测缓存守卫
    tools._cache = _SegmentCache(frame=object(), segments={"cube": object()}, stale=stale)
    return tools


def test_stale_cache_blocks_planning_and_grasping():
    tools = _tools_with_stale_cache(True)

    planned = tools.plan_grasps()
    executed = tools.execute_grasp(candidate_index=0)

    assert planned["status"] == "error" and "过期" in planned["message"]
    assert executed["status"] == "error" and "作废" in executed["message"]
