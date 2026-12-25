"""岗位匹配数据结构测试，仅使用明确标记的合成测试数据。"""

import unittest

from pydantic import ValidationError

from agentsprint.matching import RequirementMatch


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
