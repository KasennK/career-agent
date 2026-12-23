import io
import json
import os
import unittest
from unittest.mock import patch

from agentsprint.llm import call_llm


class LLMClientTests(unittest.TestCase):
    def test_request_and_response(self):
        config = {
            "LLM_BASE_URL": "https://example.invalid/v1/",
            "LLM_API_KEY": "test-key-not-real",
            "LLM_MODEL": "test-model",
        }
        messages = [{"role": "user", "content": "Hello"}]
        response = {"choices": [{"message": {"role": "assistant", "content": "Hi!"}}]}
        with patch.dict(os.environ, config, clear=True), patch(
            "agentsprint.llm.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(response).encode("utf-8")),
        ) as urlopen:
            self.assertEqual(call_llm(messages), "Hi!")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key-not-real")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"], messages)
        self.assertGreater(urlopen.call_args.kwargs["timeout"], 0)

    def test_missing_configuration(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "agentsprint.llm.urllib.request.urlopen"
        ) as urlopen:
            with self.assertRaises(ValueError):
                call_llm([{"role": "user", "content": "Hello"}])
            urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
