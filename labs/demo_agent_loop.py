"""真实 API 演示：使用固定的演示岗位与技能信息进行多轮工具调用。"""

import os
from openai import OpenAI
from agentsprint.agent_loop import run_agent


def main():
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        timeout=30,
        max_retries=0,
    )
    messages = [{"role": "user", "content": (
        "请分析演示岗位 demo-agent-intern 与仅掌握 Python 的虚构候选人之间的技能差距。"
        "先调用岗位查询工具获取要求，再根据查询结果调用技能差距比较工具，最后给出建议。"
    )}]
    answer = run_agent(client, os.environ["LLM_MODEL"], messages, max_rounds=5)
    for message in messages:
        if isinstance(message, dict):
            if message.get("role") == "tool":
                print("工具结果:", message["content"])
        else:
            for call in message.tool_calls or []:
                print("模型选择:", call.function.name)
    print("最终回答:", answer)


if __name__ == "__main__":
    main()
