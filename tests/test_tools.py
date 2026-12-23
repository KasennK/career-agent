import unittest

from agentsprint.tools import TOOLS, add, execute_tool


class ToolDescriptionTests(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(3, 7), 10)

    def test_add_schema(self):
        tool = next(t for t in TOOLS if t["function"]["name"] == "add")
        self.assertEqual(tool["type"], "function")
        function = tool["function"]
        self.assertEqual(function["name"], "add")
        self.assertTrue(function["description"].strip())
        params = function["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertEqual(set(params["properties"]), {"a", "b"})
        for name in ("a", "b"):
            self.assertEqual(params["properties"][name]["type"], "integer")
        self.assertEqual(set(params["required"]), {"a", "b"})


class ToolExecutionTests(unittest.TestCase):
    def test_execute_add(self):
        self.assertEqual(execute_tool("add", '{"a": 123, "b": 456}'), 579)

    def test_reject_unknown_tool(self):
        with self.assertRaises(ValueError):
            execute_tool("unknown", '{}')

    def test_career_tools(self):
        requirements = execute_tool("get_demo_job_requirements", '{"job_id":"demo-agent-intern"}')
        self.assertEqual(requirements, "Python, RAG, FastAPI")
        self.assertEqual(execute_tool("find_skill_gaps", '{"required_skills":"Python, RAG, FastAPI","candidate_skills":"Python"}'), "RAG, FastAPI")
