"""Minimal LLM client (Task 01)."""

import json
import os
import urllib.request


def call_llm(messages: list[dict[str, str]]) -> str:
    """Send messages to an LLM and return the assistant's text."""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    if not (base_url and api_key and model):
        raise ValueError("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL must all be set")

    data = json.dumps({"model": model, "messages": messages}).encode("utf-8")
    request = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response_data = json.load(response)
        return response_data["choices"][0]["message"]["content"]
