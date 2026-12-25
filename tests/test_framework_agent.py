"""无需真实 API 的框架版求职 Agent 测试。"""

import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.documents import Document

from agentsprint.framework_agent import build_career_agent, build_matching_agent
from agentsprint.matching import MatchReport, RequirementMatch
from agentsprint.knowledge import build_retrieval_tool, build_vector_store
from tests.test_knowledge import DemoEmbeddings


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


    def test_agent_retrieval_tool(self):
        store = build_vector_store([
            Document(page_content="Python 开发经验", metadata={"source": "demo.md"})
        ], DemoEmbeddings())
        retrieval_tool = build_retrieval_tool(store)
        model = ToolCallingFakeModel(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "search_knowledge", "args": {"query": "Python"},
                "id": "search_1", "type": "tool_call",
            }]),
            AIMessage(content="岗位要求 Python 开发经验，来源：demo.md。"),
        ])
        agent = build_career_agent(model, retrieval_tool=retrieval_tool)
        result = agent.invoke({"messages": [{"role": "user", "content": "岗位技能要求是什么？"}]},
                              config={"recursion_limit": 15})
        messages = result["messages"]
        tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].tool_call_id, "search_1")
        self.assertIn("Python 开发经验", tool_messages[0].content)
        self.assertIn("demo.md", tool_messages[0].content)
        self.assertEqual(messages[-1].content, "岗位要求 Python 开发经验，来源：demo.md。")


    def test_matching_agent_returns_structured_report(self):
        store = build_vector_store([
            Document(page_content="Python 开发经验", metadata={"source": "candidate_demo.md"})
        ], DemoEmbeddings())
        retrieval_tool = build_retrieval_tool(store)
        model = ToolCallingFakeModel(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "search_knowledge", "args": {"query": "Python"},
                "id": "search_1", "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "MatchReport", "args": {"matches": [{
                    "requirement": "Python",
                    "jd_quote": "熟悉 Python 开发",
                    "status": "supported",
                    "candidate_quotes": ["Python 开发经验"],
                }]},
                "id": "report_1", "type": "tool_call",
            }]),
        ])
        agent = build_matching_agent(model, retrieval_tool)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "JD：熟悉 Python 开发"}]},
            config={"recursion_limit": 15},
        )
        report = result["structured_response"]
        self.assertIsInstance(report, MatchReport)
        self.assertEqual(len(report.matches), 1)
        self.assertIsInstance(report.matches[0], RequirementMatch)
        self.assertEqual(report.matches[0].candidate_quotes, ["Python 开发经验"])
        tool_messages = [
            message for message in result["messages"]
            if isinstance(message, ToolMessage) and message.tool_call_id == "search_1"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("candidate_demo.md", tool_messages[0].content)
        self.assertIn("Python 开发经验", tool_messages[0].content)
