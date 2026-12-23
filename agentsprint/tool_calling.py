"""任务 02：使用 OpenAI Python SDK 将本地工具接入大模型。"""

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

from agentsprint.tools import TOOLS, execute_tool


def request_with_tools(client: OpenAI, model: str, messages: list) -> ChatCompletionMessage:
    """发起一次模型请求，保留文本回复和工具调用指令。"""
    # 将工具描述传给模型，并返回第一个候选回复中的完整消息。
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )
    return response.choices[0].message


def append_tool_results(messages: list, message: ChatCompletionMessage) -> None:
    """追加助手消息，执行每个请求的工具，并追加工具执行结果。"""
    # 保存助手消息，并逐个执行工具调用、记录工具结果。
    messages.append(message)
    # 调试时可取消下一行注释，以查看完整消息结构。
    # print(message.model_dump_json(indent=2))
    for tool_call in message.tool_calls:
        tool_result = execute_tool(
            tool_call.function.name,
            tool_call.function.arguments)
        messages.append({"role": "tool",
                         "tool_call_id": tool_call.id,
                         "content": str(tool_result)})
    # 原占位异常已取消。
