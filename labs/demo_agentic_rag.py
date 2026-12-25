"""真实 API 演示：Career Agent 按需检索虚构岗位资料。"""
from agentsprint.framework_agent import build_career_agent, build_chat_model
from agentsprint.knowledge import (
    build_embeddings, build_retrieval_tool, build_vector_store, load_documents, split_documents,
)


def main():
    chunks = split_documents(load_documents("data/demo_knowledge/agent_intern.md"))
    store = build_vector_store(chunks, build_embeddings())
    agent = build_career_agent(build_chat_model(), retrieval_tool=build_retrieval_tool(store))
    result = agent.invoke({"messages": [{"role": "user", "content": (
        "请检索知识库中的演示岗位资料，告诉我 Agent 开发实习需要掌握哪些技术，注明资料来源。"
    )}]}, config={"recursion_limit": 15})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []):
            print("模型选择工具：", call["name"], call["args"])
        if message.type == "tool":
            print("工具结果：", message.content)
    print("最终回答：", result["messages"][-1].content)


if __name__ == "__main__":
    main()
