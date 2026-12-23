"""Live demo: one tool-selection and result-return round, not an agent loop."""

import os
from openai import OpenAI
from agentsprint.tool_calling import request_with_tools, append_tool_results


def main():
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        timeout=30,
        max_retries=0,
    )
    model = os.environ["LLM_MODEL"]
    messages = [{"role": "user", "content": "请使用 add 工具计算 123 + 456。"}]
    message = request_with_tools(client, model, messages)
    if not message.tool_calls:
        print("模型未选择工具:", message.content)
        return

    print("模型选择:", [call.function.name for call in message.tool_calls])
    append_tool_results(messages, message)
    for item in messages:
        if isinstance(item, dict) and item.get("role") == "tool":
            print("工具执行结果:", item["content"])
    final_message = request_with_tools(client, model, messages)
    if final_message.tool_calls:
        print("模型要求继续调用工具；本演示仅执行一轮。")
    else:
        print("最终回答:", final_message.content)


if __name__ == "__main__":
    main()
