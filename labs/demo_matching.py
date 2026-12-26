"""真实岗位匹配演示。默认仅检查本地文件，明确授权后才调用 API。"""

import argparse
from pathlib import Path

from langchain_core.documents import Document

from agentsprint.framework_agent import build_chat_model, build_matching_agent, run_matching_agent
from agentsprint.knowledge import build_embeddings, build_retrieval_tool, build_vector_store, split_documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jd", type=Path, default=Path("data/private/jd.md"))
    parser.add_argument("--candidate", type=Path, default=Path("data/private/candidate.md"))
    parser.add_argument("--send-to-api", action="store_true", help="允许将指定资料发送至已配置的模型服务")
    args = parser.parse_args()

    jd_text = args.jd.read_text(encoding="utf-8")
    candidate_text = args.candidate.read_text(encoding="utf-8")
    if not jd_text.strip() or not candidate_text.strip():
        parser.error("JD 与候选人资料都不能为空")
    print(f"已读取 JD：{len(jd_text)} 字符；候选人资料：{len(candidate_text)} 字符。")
    if not args.send_to_api:
        print("本地检查完成，未发起任何 API 请求。")
        return

    # 唯一候选人原文同时用于检索索引和本地证据核对。
    documents = [Document(page_content=candidate_text, metadata={"source": "candidate.md"})]
    chunks = split_documents(documents)
    store = build_vector_store(chunks, build_embeddings())
    retrieval_tool = build_retrieval_tool(
        store, description="检索候选人简历与项目经历，返回相关原文和来源，用于核对岗位要求。",
    )
    agent = build_matching_agent(build_chat_model(), retrieval_tool)
    report = run_matching_agent(agent, jd_text, candidate_text)
    print(report.model_dump_json(indent=2))
    print("原文引用检查通过；仍需人工核对语义和岗位要求覆盖情况。")


if __name__ == "__main__":
    main()
