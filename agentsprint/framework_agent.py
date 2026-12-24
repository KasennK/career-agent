"""任务 04：使用 LangChain 组件和 LangGraph 运行时构建求职 Agent。"""

import os

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek

from agentsprint.career_tools import get_demo_job_requirements, find_skill_gaps


def build_chat_model():
    """读取现有环境变量，构造 DeepSeek 模型组件（不发起请求）。"""
    return ChatDeepSeek(
        model=os.environ["LLM_MODEL"],
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        timeout=30,
        max_retries=0,
    )


def build_career_agent(model):
    """接收模型组件，返回可以 invoke 的编译后 Agent。"""

    # TODO：使用 create_agent 注册两项已有求职函数，并设置求职助手的系统提示词。
    agent = create_agent(
        model=model,
        tools=[get_demo_job_requirements, find_skill_gaps],
        system_prompt="你需要负责分析岗位要求和候选人的技能差距，并且目前使用的是虚构岗位数据")
    return agent
# raise NotImplementedError("任务 04：请实现 build_career_agent")
