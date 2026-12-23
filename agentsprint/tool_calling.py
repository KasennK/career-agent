"""Task 02: connect local tools to the LLM using the OpenAI Python SDK."""

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage

from agentsprint.tools import TOOLS, execute_tool


def request_with_tools(client: OpenAI, model: str, messages: list) -> ChatCompletionMessage:
    """Request one model turn, retaining its text and tool calls."""
    # TODO: call client.chat.completions.create with TOOLS and return its first message.
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )
    return response.choices[0].message


def append_tool_results(messages: list, message: ChatCompletionMessage) -> None:
    """Append the assistant message and execute/append each requested tool result."""
    # TODO: preserve the assistant message, execute each tool call, append its result.
    messages.append(message)
    # print(message.model_dump_json(indent=2))
    for tool_call in message.tool_calls:
        tool_result = execute_tool(
            tool_call.function.name,
            tool_call.function.arguments)
        messages.append({"role": "tool",
                         "tool_call_id": tool_call.id,
                         "content": str(tool_result)})
    # raise NotImplementedError("Task 02: implement append_tool_results")
