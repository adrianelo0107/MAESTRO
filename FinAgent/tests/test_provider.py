"""通过本地 HTTP transport 验证真实 SDK 请求格式，测试不调用外部服务。"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

from cufel.provider import APIProvider
from finagent.prompt.custom import Prompt
from finagent.prompt.trading.decision import DecisionTrading


VALID_RESPONSE = (
    '<output><string name="action">BUY</string>'
    '<string name="reasoning">test response</string></output>'
)
MESSAGES = [
    {"role": "system", "content": "Follow the XML format."},
    {"role": "user", "content": [
        {"type": "text", "text": '<string name="action">BUY or SELL or HOLD</string>'},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,dGVzdA=="}},
    ]},
]


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="finagent-provider-test-")
        self.directory = Path(self.temporary.name).resolve()
        self.assertEqual(self.directory.parent, Path(gettempdir()).resolve())
        self.env_file = self.directory / ".env"
        self.env_file.write_text(
            "FINAGENT_LLM_BASE_URL=https://chat.test/v1\n"
            "FINAGENT_LLM_API_KEY=test-key\n"
            "FINAGENT_LLM_MODEL=test-chat\n"
            "FINAGENT_VISION_MODEL=test-vision\n"
            "FINAGENT_EMBEDDING_BASE_URL=https://embed.test/v1\n"
            "FINAGENT_EMBEDDING_MODEL=test-embedding\n",
            encoding="utf-8",
        )
        self.requests = []
        self.response_text = VALID_RESPONSE
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.factory = patch("cufel.provider.OpenAI", side_effect=self.client)
        self.factory.start()

    def tearDown(self):
        self.factory.stop()
        self.environment.stop()
        self.temporary.cleanup()

    def client(self, **kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(self.respond)))

    def respond(self, request):
        payload = json.loads(request.content)
        self.requests.append((str(request.url), payload))
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={
                "object": "list", "model": payload["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [3.0, 4.0]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })
        return httpx.Response(200, json={
            "id": "test-completion", "object": "chat.completion", "created": 0,
            "model": payload["model"], "choices": [{"index": 0,
                "message": {"role": "assistant", "content": self.response_text},
                "finish_reason": "stop"}],
        })

    def test_model_routing_embeddings_and_persistent_cache(self):
        cache = self.directory / "cache.sqlite"
        provider = APIProvider(self.env_file, cache, vision_enabled=True)
        try:
            provider.create_completion(MESSAGES, model=provider.vision_model)
            provider.create_completion(MESSAGES, model=provider.vision_model)
            vector = provider.embed_query("历史新闻检索")
            provider.embed_query("历史新闻检索")
            self.assertAlmostEqual(vector[0], 0.6)
            self.assertAlmostEqual(vector[1], 0.8)
            self.assertEqual(len(self.requests), 2)
            url, payload = self.requests[0]
            self.assertEqual(url, "https://chat.test/v1/chat/completions")
            self.assertEqual(payload["model"], "test-vision")
            self.assertEqual(payload["messages"][1]["content"][1]["type"], "image_url")
            self.assertIn("next trading-day open", payload["messages"][0]["content"])
            self.assertEqual(self.requests[1][0], "https://embed.test/v1/embeddings")
            self.assertEqual(provider.stats["cache_hits"], 2)
        finally:
            provider.close()
        provider = APIProvider(self.env_file, cache, vision_enabled=True)
        try:
            provider.create_completion(MESSAGES, model=provider.vision_model)
            self.assertEqual(len(self.requests), 2)
            self.assertEqual(provider.stats["cache_hits"], 1)
        finally:
            provider.close()

    def test_text_only_mode_removes_image_payload(self):
        provider = APIProvider(self.env_file, self.directory / "cache.sqlite", vision_enabled=False)
        try:
            provider.create_completion(MESSAGES)
            payload = self.requests[0][1]
            self.assertIsInstance(payload["messages"][1]["content"], str)
            self.assertEqual(payload["model"], "test-chat")
        finally:
            provider.close()

    def test_invalid_response_is_not_cached(self):
        provider = APIProvider(self.env_file, self.directory / "cache.sqlite", vision_enabled=True)
        try:
            self.response_text = '<output><string name="action">SHORT</string></output>'
            with self.assertRaises(ValueError):
                provider.create_completion(MESSAGES)
            self.assertEqual(provider.cache.execute("SELECT count(*) FROM responses").fetchone()[0], 0)
            self.response_text = VALID_RESPONSE
            provider.create_completion(MESSAGES)
            self.assertEqual(len(self.requests), 2)
        finally:
            provider.close()

    def test_missing_api_settings_fail_before_request(self):
        self.env_file.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "FINAGENT_LLM_API_KEY"):
            APIProvider(self.env_file, self.directory / "cache.sqlite", vision_enabled=True)
        self.assertEqual(self.requests, [])


class PromptRegressionTests(unittest.TestCase):
    def test_text_module_placeholders_are_substituted(self):
        template = ('<div class="message" role="system"><p>System</p></div>'
                    '<div class="message" role="user"><p class="text">'
                    'Summarize $$asset_name$$ and $$asset_symbol$$.</p></div>')
        messages, _ = Prompt().to_message(
            params={"asset_name": "平安银行", "asset_symbol": "000001"}, template=template
        )
        self.assertEqual(messages[1]["content"][0]["text"], "Summarize 平安银行 and 000001.")

    def test_first_day_without_trading_chart(self):
        template = ('<div class="message" role="system"><p>System</p></div>'
                    '<div class="message" role="user"><img src="$$trading_path$$"/></div>')
        messages, _ = Prompt().to_message(params={"trading_path": None}, template=template)
        self.assertIn("no figure", messages[1]["content"][0]["text"])

    def test_daily_return_is_distinct_from_cumulative_return(self):
        info = {"price": 10, "cash": 1000, "position": 100,
                "total_profit": 15, "total_return": 0.15, "ret": -0.02}
        params = DecisionTrading().convert_to_params({}, info, {"trader_preference": "moderate"})
        self.assertEqual(params["asset_return"], "a decrease of 2.00%")
        self.assertEqual(params["asset_profit"], "15.00%")


if __name__ == "__main__":
    unittest.main()
