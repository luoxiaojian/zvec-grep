"""Check the actual OpenAI SDK wire format locally with a fake HTTP transport."""

import json
import os
import sys
import unittest
from unittest.mock import patch

import httpx2 as httpx
from dotenv import dotenv_values
from openai import AsyncOpenAI

import bench


class QwenTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        bench.check_harness()
        sys.path.insert(0, str(bench.OMNI / "scripts"))

    def test_template_uses_one_key_and_workspace(self):
        from io import StringIO

        template = (bench.HERE / ".env.example").read_text()
        text = template.replace("DASHSCOPE_WORKSPACE_ID=\n", "DASHSCOPE_WORKSPACE_ID=ws-demo\n")
        values = dotenv_values(stream=StringIO(text.replace("DASHSCOPE_API_KEY=\n", "DASHSCOPE_API_KEY=test\n")))
        for stage in ("ANSWER", "EVAL"):
            self.assertEqual(values[f"{stage}_API_KEY"], "test")
            self.assertEqual(values[f"{stage}_BASE_URL"],
                             "https://ws-demo.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")

    async def test_both_stages_disable_thinking_only_for_qwen(self):
        from utils.llm_client import create_async_openai_client

        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/compatible-mode/v1/chat/completions")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "mock", "object": "chat.completion", "created": 0, "model": requests[-1]["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "mocked"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            })

        def fake_client(**kwargs):
            return AsyncOpenAI(http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)), **kwargs)

        for stage in ("ANSWER", "EVAL"):
            for model in ("qwen3.7-max", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-plus-2026-05-26", "other"):
                config = {f"{stage}_MODEL": model, f"{stage}_API_KEY": "mock",
                          f"{stage}_BASE_URL": "https://example.invalid/compatible-mode/v1"}
                with self.subTest(stage=stage, model=model), patch.dict(os.environ, config), \
                        patch("utils.llm_client.AsyncOpenAI", fake_client):
                    client, selected = create_async_openai_client(stage)
                    try:
                        resp = await client.chat.completions.create(
                            model=selected, temperature=0, messages=[dict(role="user", content="synthetic")])
                    finally:
                        await client.close()
                    body = requests[-1]
                    self.assertEqual(body["model"], model)
                    self.assertEqual(resp.choices[0].message.content, "mocked")
                    if model == "other":
                        self.assertNotIn("enable_thinking", body)
                    else:
                        self.assertIs(body["enable_thinking"], False)
