"""任务 02：本地工具及提供给模型的工具描述。"""

import json

from agentsprint.career_tools import CAREER_TOOLS, CAREER_TOOL_REGISTRY


def add(a: int, b: int) -> int:
    return a + b


# 使用 Chat Completions 的工具描述格式定义 add。
# 工具描述列表，供大模型选择工具。
TOOLS = [{
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "The first integer."},
                "b": {"type": "integer", "description": "The second integer."}
            },
            "required": ["a", "b"]
        }
    }
}]


# 工具注册表：将模型识别的工具名称映射到实际的本地 Python 函数。
TOOLS.extend(CAREER_TOOLS)
TOOL_REGISTRY = {"add": add, **CAREER_TOOL_REGISTRY}


def execute_tool(name: str, arguments: str) -> int | str:
    """解析模型提供的 JSON 参数，并执行已注册的工具。"""
    # 拒绝未注册的工具，解析参数并调用对应函数。
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool name: {name}")
    args = json.loads(arguments)
    return TOOL_REGISTRY[name](**args)
