"""知识库测试：只使用临时文本文件，不调用真实模型。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.documents import Document

from agentsprint.knowledge import load_documents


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
