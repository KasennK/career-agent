"""使用真实 API 运行框架版求职 Agent；岗位数据仍为虚构演示。"""

from agentsprint.framework_agent import build_chat_model, build_career_agent


def main():
    agent = build_career_agent(build_chat_model())
    result = agent.invoke(
        {"messages": [{"role": "user", "content": (
            "请查询演示岗位 demo-agent-intern 的要求，调用技能差距工具比较仅掌握 Python "
            "的虚构候选人，最后给出建议。"
        )}]},
        config={"recursion_limit": 15},
    )
    for message in result["messages"]:
        print(message.type, message.content)
        for call in getattr(message, "tool_calls", []):
            print("工具调用：", call)


if __name__ == "__main__":
    main()
