"""Live demo: inspect one model tool-selection response, without executing tools."""

import os
from openai import OpenAI
from agentsprint.tool_calling import request_with_tools


def main():
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ["LLM_BASE_URL"],
        timeout=30,
        max_retries=0,
    )
    messages = [{"role": "user", "content": "请使用 add 工具计算 123 + 456。"}]
    message = request_with_tools(client, os.environ["LLM_MODEL"], messages)
    print("content:", message.content)
    for call in message.tool_calls or []:
        print("tool:", call.function.name)
        print("arguments:", call.function.arguments)
        print("tool_call_id:", call.id)


if __name__ == "__main__":
    main()
