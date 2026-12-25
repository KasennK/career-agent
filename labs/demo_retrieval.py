"""真实 API 检索演示：仅使用虚构岗位资料。"""
from agentsprint.knowledge import (
    build_embeddings, build_vector_store, load_documents, split_documents,
)


def main():
    chunks = split_documents(load_documents("data/demo_knowledge/agent_intern.md"))
    store = build_vector_store(chunks, build_embeddings())
    query = "Agent 实习需要掌握哪些技术？"
    print("查询：", query)
    results = store.similarity_search(query, k=2)
    for i, doc in enumerate(results, 1):
        print(f"\n检索结果 {i}，来源：{doc.metadata['source']}")
        print(doc.page_content)


if __name__ == "__main__":
    main()
