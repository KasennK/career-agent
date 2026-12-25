"""真实 Gemini API 演示：仅发送虚构的演示岗位资料与查询。"""

from agentsprint.knowledge import build_embeddings, load_documents, split_documents


def main():
    embeddings = build_embeddings()
    chunks = split_documents(load_documents("data/demo_knowledge/agent_intern.md"))
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    query_vector = embeddings.embed_query("Agent 开发实习需要掌握什么技能？")
    print("文档分块数量：", len(chunks))
    print("文档向量数量：", len(vectors))
    for index, vector in enumerate(vectors, 1):
        print(f"Chunk {index} 向量维度：", len(vector))
    print("查询向量维度：", len(query_vector))
    print("查询向量前五个值：", query_vector[:5])


if __name__ == "__main__":
    main()
