import json
import unittest
from unittest.mock import MagicMock, patch

from openai.types.chat import ChatCompletionMessage
from agentsprint.agent_loop import run_agent


def tool_request(name, arguments, call_id):
    return ChatCompletionMessage(
        role="assistant", content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments),
        }}],
    )


class AgentLoopTests(unittest.TestCase):
    def test_direct_answer(self):
        messages = [{"role": "user", "content": "你好"}]
        final = ChatCompletionMessage(role="assistant", content="你好！")
        with patch("agentsprint.agent_loop.request_with_tools", return_value=final) as request:
            self.assertEqual(run_agent(MagicMock(), "test-model", messages), "你好！")
            self.assertEqual(request.call_count, 1)
        self.assertIs(messages[-1], final)

    def test_two_consecutive_career_tools(self):
        messages = [{"role": "user", "content": "演示岗位 demo-agent-intern，候选人只会 Python，分析技能缺口。"}]
        first = tool_request("get_demo_job_requirements", {"job_id": "demo-agent-intern"}, "call_1")
        second = tool_request("find_skill_gaps", {"required_skills": "Python, RAG, FastAPI", "candidate_skills": "Python"}, "call_2")
        final = ChatCompletionMessage(role="assistant", content="缺少 RAG 和 FastAPI。")
        history = []
        replies = iter([first, second, final])

        def next_response(client, model, current_messages):
            history.append(list(current_messages))
            return next(replies)

        with patch("agentsprint.agent_loop.request_with_tools", side_effect=next_response) as request:
            self.assertEqual(run_agent(MagicMock(), "test-model", messages), "缺少 RAG 和 FastAPI。")
            self.assertEqual(request.call_count, 3)
        self.assertEqual([len(h) for h in history], [1, 3, 5])
        self.assertEqual(history[1][-1], {"role": "tool", "tool_call_id": "call_1", "content": "Python, RAG, FastAPI"})
        self.assertEqual(history[2][-1], {"role": "tool", "tool_call_id": "call_2", "content": "RAG, FastAPI"})
        self.assertIs(messages[-1], final)

    def test_round_limit(self):
        messages = [{"role": "user", "content": "重复工具调用"}]
        call = tool_request("add", {"a": 1, "b": 2}, "call_1")
        with patch("agentsprint.agent_loop.request_with_tools", return_value=call) as request:
            with self.assertRaises(RuntimeError):
                run_agent(MagicMock(), "test-model", messages, max_rounds=2)
            self.assertEqual(request.call_count, 2)
        self.assertEqual(len(messages), 3, "最后一次请求仍要求工具时，不应执行无后续反馈的工具调用")
