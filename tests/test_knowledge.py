"""知识库测试：只使用临时文本文件，不调用真实模型。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from agentsprint.knowledge import build_embeddings, build_retrieval_tool, build_vector_store, load_documents, split_documents


class DocumentLoadingTests(unittest.TestCase):
    def test_load_utf8_document_with_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.md"
            content = "# 演示岗位\n要求：Python、RAG。\n"
            path.write_text(content, encoding="utf-8")
            documents = load_documents(path)
            self.assertIsInstance(documents, list)
            self.assertEqual(len(documents), 1)
            self.assertIsInstance(documents[0], Document)
            self.assertEqual(documents[0].page_content, content)
            self.assertEqual(documents[0].metadata["source"], path.name)

    def test_load_string_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "demo.md"
            path.write_text("测试正文", encoding="utf-8")
            documents = load_documents(str(path))
            self.assertEqual(documents[0].page_content, "测试正文")
            self.assertEqual(documents[0].metadata["source"], "demo.md")

    def test_missing_file(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_documents(str(Path(directory) / "missing.md"))


class DocumentSplittingTests(unittest.TestCase):
    def test_split_preserves_source_and_size(self):
        documents = [Document(page_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ", metadata={"source": "demo.md"})]
        chunks = split_documents(documents, chunk_size=10, chunk_overlap=2)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertIsInstance(chunk, Document)
            self.assertLessEqual(len(chunk.page_content), 10)
            self.assertEqual(chunk.metadata["source"], "demo.md")
        self.assertEqual(chunks[0].page_content[-2:], chunks[1].page_content[:2])
        self.assertEqual(chunks[-1].page_content[-1], "Z")

    def test_empty_documents(self):
        self.assertEqual(split_documents([]), [])


class EmbeddingConfigurationTests(unittest.TestCase):
    def test_build_embeddings_from_env(self):
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key", "EMBEDDING_MODEL": "models/gemini-embedding-001"}, clear=True):
            embeddings = build_embeddings()
            self.assertIsInstance(embeddings, GoogleGenerativeAIEmbeddings)
            self.assertEqual(embeddings.model, "models/gemini-embedding-001")


class DemoEmbeddings(Embeddings):
    """仅供测试的固定二维向量，并非真实语义模型。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if "Python" in text:
            return [1.0, 0.0]
        return [0.0, 1.0]


class VectorStoreTests(unittest.TestCase):
    def test_build_and_search(self):
        chunks = [
            Document(page_content="Python 开发经验", metadata={"source": "developer.md"}),
            Document(page_content="烹饪和食材", metadata={"source": "cooking.md"}),
        ]
        store = build_vector_store(chunks, DemoEmbeddings())
        self.assertIsInstance(store, InMemoryVectorStore)
        results = store.similarity_search("如何学习 Python？", k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].page_content, "Python 开发经验")
        self.assertEqual(results[0].metadata["source"], "developer.md")
        self.assertEqual(len(store.similarity_search("食材", k=2)), 2)

    def test_empty_store(self):
        store = build_vector_store([], DemoEmbeddings())
        self.assertEqual(store.similarity_search("Python", k=1), [])


class RetrievalToolTests(unittest.TestCase):
    def test_tool_returns_top_two_with_sources(self):
        chunks = [
            Document(page_content="Python 开发", metadata={"source": "python.md"}),
            Document(page_content="Python 测试", metadata={"source": "testing.md"}),
            Document(page_content="烹饪", metadata={"source": "cooking.md"}),
        ]
        tool = build_retrieval_tool(build_vector_store(chunks, DemoEmbeddings()))
        self.assertEqual(tool.name, "search_knowledge")
        result = tool.invoke({"query": "Python"})
        self.assertIn("Python 开发", result)
        self.assertIn("python.md", result)
        self.assertIn("Python 测试", result)
        self.assertIn("testing.md", result)
        self.assertNotIn("cooking.md", result)
