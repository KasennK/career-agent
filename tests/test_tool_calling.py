import unittest
from unittest.mock import MagicMock

from openai.types.chat import ChatCompletionMessage

from agentsprint.tool_calling import request_with_tools, append_tool_results
from agentsprint.tools import TOOLS


class ToolSelectionTests(unittest.TestCase):
    def test_send_tools_and_return_message(self):
        client = MagicMock()
        message = ChatCompletionMessage(
            role="assistant",
            content=None,
            tool_calls=[{
                "id": "call_test",
                "type": "function",
                "function": {"name": "add", "arguments": '{"a": 123, "b": 456}'},
            }],
        )
        client.chat.completions.create.return_value.choices[0].message = message
        messages = [{"role": "user", "content": "123 + 456 等于多少？"}]
        actual = request_with_tools(client, "test-model", messages)
        create = client.chat.completions.create
        create.assert_called_once()
        self.assertEqual(create.call_args.args, ())
        kwargs = create.call_args.kwargs
        self.assertEqual(
            set(kwargs), {"model", "messages", "tools", "tool_choice"},
            "SDK 请求参数名称不匹配",
        )
        self.assertEqual(kwargs["model"], "test-model", "model 不匹配")
        self.assertEqual(kwargs["messages"], messages, "messages 不匹配")
        self.assertEqual(kwargs["tools"], TOOLS, "tools 工具描述不匹配")
        self.assertEqual(kwargs["tool_choice"], "auto", "tool_choice 应为 auto")
        self.assertIs(actual, message)
        self.assertEqual(actual.tool_calls[0].function.name, "add")


class ToolResultTests(unittest.TestCase):
    def test_append_tool_results(self):
        user = {"role": "user", "content": "Calculate two sums"}
        messages = [user]
        assistant = ChatCompletionMessage(
            role="assistant", content=None,
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {
                    "name": "add", "arguments": '{"a": 123, "b": 456}'}},
                {"id": "call_2", "type": "function", "function": {
                    "name": "add", "arguments": '{"a": 1, "b": 2}'}},
            ],
        )
        append_tool_results(messages, assistant)
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[0], user)
        self.assertIs(messages[1], assistant)
        self.assertEqual(messages[2], {"role": "tool", "tool_call_id": "call_1", "content": "579"})
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "call_2", "content": "3"})
