"""Task 02: local tools and their descriptions exposed to the model."""

import json


def add(a: int, b: int) -> int:
    return a + b


# Step 1: describe add using the Chat Completions function-tool schema.
# TODO: fill this list with the tool description yourself.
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


# The registry maps model-visible names to actual local Python functions.
TOOL_REGISTRY = {"add": add}


def execute_tool(name: str, arguments: str) -> int:
    """Execute a registered tool using the JSON arguments from the model."""
    # TODO: reject unknown names with ValueError; parse arguments and call the tool.
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool name: {name}")
    args = json.loads(arguments)
    return TOOL_REGISTRY[name](**args)
