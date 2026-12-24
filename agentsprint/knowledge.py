"""任务 05：Career Agent 知识库。"""

from pathlib import Path

from langchain_core.documents import Document


def load_documents(path: str | Path) -> list[Document]:
    """读取一个 UTF-8 文本文档，返回包含正文和来源的 Document 列表。"""
    # TODO：读取文件，构造 Document，保存文件名作为来源，然后返回列表。
    file = Path(path)
    content = file.read_text(encoding="utf-8")
    doc = Document(
        page_content=content,
        metadata={"source": file.name}
    )
    return [doc]
    # raise NotImplementedError("任务 05.1：请实现 load_documents")
