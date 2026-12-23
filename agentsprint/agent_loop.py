"""任务 03：带轮数限制的原生 Agent Loop。"""

from openai import OpenAI

from agentsprint.tool_calling import request_with_tools, append_tool_results


def run_agent(client: OpenAI, model: str, messages: list, max_rounds: int = 5) -> str:
    """返回模型的最终回答；max_rounds 限制模型请求次数。

    每次重新请求模型前，追加所有工具执行结果，并保存最终助手消息。
    如果最后一次允许的请求仍要求调用工具，则抛出 RuntimeError，
    避免执行无法在下一轮回传结果的工具。
    """
    # 实现 Agent Loop：重复请求模型，直到得到最终答案或达到轮数上限。
    for round in range(max_rounds):
        message = request_with_tools(client, model, messages)
        if not message.tool_calls:
            messages.append(message)
            return message.content
        if round == max_rounds - 1:
            raise RuntimeError("达到最大轮数，但模型仍要求调用工具。")
        append_tool_results(messages, message)

    # 原占位异常已取消。
