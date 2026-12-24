"""无需真实 API 的框架版求职 Agent 测试。"""

import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

from agentsprint.framework_agent import build_career_agent


class ToolCallingFakeModel(FakeMessagesListChatModel):
    """模拟预定的模型响应；工具仍由真实框架执行。"""

    def bind_tools(self, tools, **kwargs):
        return self


class FrameworkAgentTests(unittest.TestCase):
    def test_two_career_tools(self):
        model = ToolCallingFakeModel(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "get_demo_job_requirements", "args": {"job_id": "demo-agent-intern"},
                "id": "call_1", "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "find_skill_gaps", "args": {
                    "required_skills": "Python, RAG, FastAPI", "candidate_skills": "Python",
                }, "id": "call_2", "type": "tool_call",
            }]),
            AIMessage(content="建议学习 RAG 和 FastAPI。"),
        ])
        agent = build_career_agent(model)
        result = agent.invoke({"messages": [{"role": "user", "content": "分析演示岗位技能差距"}]},
                              config={"recursion_limit": 15})
        messages = result["messages"]
        tools = [message for message in messages if isinstance(message, ToolMessage)]
        self.assertEqual([message.tool_call_id for message in tools], ["call_1", "call_2"])
        self.assertEqual([message.content for message in tools], ["Python, RAG, FastAPI", "RAG, FastAPI"])
        self.assertEqual(messages[-1].content, "建议学习 RAG 和 FastAPI。")
