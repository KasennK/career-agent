"""任务 05：Career Agent 知识库。"""

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool
from langchain_core.tools.retriever import create_retriever_tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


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


def split_documents(
    documents: list[Document], chunk_size: int = 200, chunk_overlap: int = 30
) -> list[Document]:
    """将文档分成较小的 Document，保留原始来源信息。"""
    # TODO：创建文本分块器，使用两个传入的参数，再对 documents 分块。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    return chunks
    # raise NotImplementedError("任务 05.2：请实现 split_documents")


def build_embeddings() -> GoogleGenerativeAIEmbeddings:
    """从环境变量构造 Gemini 文本 Embedding 组件，不发起网络请求。"""
    # TODO：从环境变量读取 GOOGLE_API_KEY 和 EMBEDDING_MODEL，创建并返回模型对象。
    return GoogleGenerativeAIEmbeddings(
        model=os.environ["EMBEDDING_MODEL"],
        api_key=os.environ["GOOGLE_API_KEY"]
    )
    # raise NotImplementedError("任务 05.3：请实现 build_embeddings")


def build_vector_store(
    chunks: list[Document], embeddings: Embeddings
) -> InMemoryVectorStore:
    """构建内存向量库，将文本块及其来源与 Embedding 向量一起保存。"""
    # TODO：创建向量库，添加文档块，再返回向量库对象。
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(documents=chunks)
    return store
    # raise NotImplementedError("任务 05.4：请实现 build_vector_store")


def build_retrieval_tool(
    store: InMemoryVectorStore,
    *,
    description: str = "检索求职知识库中的岗位职责和技能要求，返回相关文档正文及来源。",
) -> BaseTool:
    """将已有向量库封装为 search_knowledge 工具，只接收查询字符串。"""
    # 模型看到的工具结果必须包含来源和正文，便于引用。
    document_prompt = PromptTemplate.from_template(
        "来源：{source}\n正文：{page_content}")
    # TODO：将 store 转换为检索器（k=2），创建 search_knowledge 工具并返回。
    retriever = store.as_retriever(
        search_kwargs={"k": 2}
    )
    tool = create_retriever_tool(
        retriever=retriever,
        name="search_knowledge",
        description=description,
        document_prompt=document_prompt
    )
    return tool
    # raise NotImplementedError("任务 05.5：请实现 build_retrieval_tool")
