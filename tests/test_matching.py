"""岗位匹配数据结构测试，仅使用明确标记的合成测试数据。"""

import unittest

from pydantic import ValidationError

from agentsprint.matching import RequirementMatch, verify_evidence


class RequirementMatchTests(unittest.TestCase):
    def test_supported_requirement(self):
        item = RequirementMatch(
            requirement="Python",
            jd_quote="熟悉 Python 开发",
            status="supported",
            candidate_quotes=["课程项目使用 Python 处理数据"],
        )
        self.assertEqual(item.requirement, "Python")
        self.assertEqual(item.model_dump()["candidate_quotes"], ["课程项目使用 Python 处理数据"])
        self.assertEqual(item.status, "supported")

    def test_unverified_requirement(self):
        item = RequirementMatch.model_validate({
            "requirement": "FastAPI",
            "jd_quote": "了解 FastAPI",
            "status": "unverified",
            "candidate_quotes": [],
        })
        self.assertEqual(item.candidate_quotes, [])

    def test_invalid_status(self):
        with self.assertRaises(ValidationError) as raised:
            RequirementMatch(requirement="Python", jd_quote="熟悉 Python", status="expert", candidate_quotes=[])
        self.assertTrue(any(e["loc"] == ("status",) and e["type"] == "literal_error" for e in raised.exception.errors()))

    def test_missing_required_field(self):
        with self.assertRaises(ValidationError) as raised:
            RequirementMatch(requirement="Python", status="unverified", candidate_quotes=[])
        self.assertTrue(any(e["loc"] == ("jd_quote",) and e["type"] == "missing" for e in raised.exception.errors()))

    def test_wrong_evidence_type(self):
        with self.assertRaises(ValidationError) as raised:
            RequirementMatch(requirement="Python", jd_quote="熟悉 Python", status="supported", candidate_quotes="一条证据")
        self.assertTrue(any(e["loc"] == ("candidate_quotes",) and e["type"] == "list_type" for e in raised.exception.errors()))


class EvidenceConsistencyTests(unittest.TestCase):
    def test_positive_status_needs_evidence(self):
        for status in ("supported", "partial"):
            with self.subTest(status=status):
                with self.assertRaises(ValidationError):
                    RequirementMatch(requirement="Python", jd_quote="熟悉 Python", status=status, candidate_quotes=[])

    def test_blank_quote_is_invalid(self):
        for quote in ("", "   "):
            with self.subTest(quote=quote):
                with self.assertRaises(ValidationError):
                    RequirementMatch(requirement="Python", jd_quote="熟悉 Python", status="supported", candidate_quotes=[quote])

    def test_partial_with_evidence(self):
        item = RequirementMatch(requirement="Python 工程开发", jd_quote="有 Python 工程开发经验", status="partial", candidate_quotes=["使用 Python 完成课程练习"])
        self.assertEqual(item.status, "partial")


class EvidenceGroundingTests(unittest.TestCase):
    def setUp(self):
        # 固定合成测试资料，不代表用户的真实能力或真实 JD。
        self.jd = "熟悉 Python 开发，了解 FastAPI。"
        self.candidate = "课程项目使用 Python 处理数据。曾完成 HTTP API 练习。"

    def test_valid_quotes(self):
        match = RequirementMatch(requirement="Python", jd_quote="熟悉 Python 开发", status="supported",
                                 candidate_quotes=["使用 Python 处理数据", "完成 HTTP API 练习"])
        self.assertIsNone(verify_evidence(match, self.jd, self.candidate))

    def test_fabricated_jd_quote(self):
        match = RequirementMatch(requirement="RAG", jd_quote="精通 RAG", status="unverified", candidate_quotes=[])
        with self.assertRaises(ValueError):
            verify_evidence(match, self.jd, self.candidate)

    def test_blank_jd_quote(self):
        for quote in ("", " "):
            with self.subTest(quote=quote):
                match = RequirementMatch(requirement="Python", jd_quote=quote, status="unverified", candidate_quotes=[])
                with self.assertRaises(ValueError):
                    verify_evidence(match, self.jd, self.candidate)

    def test_fabricated_candidate_quote(self):
        match = RequirementMatch(requirement="FastAPI", jd_quote="了解 FastAPI", status="supported",
                                 candidate_quotes=["使用 Python 处理数据", "了解 FastAPI"])
        with self.assertRaises(ValueError):
            verify_evidence(match, self.jd, self.candidate)

    def test_unverified_without_candidate_evidence(self):
        match = RequirementMatch(requirement="FastAPI", jd_quote="了解 FastAPI", status="unverified", candidate_quotes=[])
        self.assertIsNone(verify_evidence(match, self.jd, self.candidate))
