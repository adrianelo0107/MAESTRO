"""作者 Provider 接口的 OpenAI 兼容实现与显式离线测试实现。"""

import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

from dotenv import dotenv_values
import numpy as np
from openai import OpenAI, APIError

from finagent.utils import parse_semi_formatted_xml


def _validate_completion(content: str, prompt_text: str):
    parsed, _ = parse_semi_formatted_xml(content)
    if '<string name="action">' in prompt_text:
        required = ("action", "reasoning")
        if str(parsed.get("action", "")).strip().upper() not in ("BUY", "SELL", "HOLD"):
            raise ValueError("模型 action 应为 BUY、SELL 或 HOLD。")
    elif '<map name="reasoning">' in prompt_text:
        required = ("reasoning", "query")
        reasoning = parsed.get("reasoning", {})
        if not isinstance(reasoning, dict) or not all(name + "_term_reasoning" in reasoning for name in ("short", "medium", "long")):
            raise ValueError("低层反思需要包含短、中、长期 reasoning 字段。")
    elif '<string name="improvement">' in prompt_text:
        required = ("reasoning", "improvement", "summary", "query")
    elif '<map name="query">' in prompt_text:
        required = ("query", "summary")
        if not isinstance(parsed.get("query"), dict):
            raise ValueError("市场情报 query 应为 XML map。")
    else:
        required = ("summary",)
    if any(name not in parsed for name in required):
        raise ValueError("模型 XML 缺少字段 " + "、".join(required))
    map_fields = {"reasoning"} if '<map name="reasoning">' in prompt_text else set()
    if '<map name="query">' in prompt_text:
        map_fields.add("query")
    for name in required:
        value = parsed[name]
        if name in map_fields:
            if not isinstance(value, dict) or not value or any(not text.strip() for text in value.values()):
                raise ValueError(f"模型 XML 的 {name} 需要包含非空 map 字段。")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"模型 XML 的 {name} 需要是非空文本。")


def model_values(path: Path) -> dict[str, str]:
    values = {key: value for key, value in dotenv_values(path, interpolate=False).items()
              if value is not None}
    values.update({key: value for key, value in os.environ.items()
                   if key.startswith("FINAGENT_")})
    return values


def missing_model_settings(path: Path) -> list[str]:
    values = model_values(path)
    required = ("FINAGENT_LLM_BASE_URL", "FINAGENT_LLM_API_KEY",
                "FINAGENT_LLM_MODEL", "FINAGENT_EMBEDDING_MODEL")
    return [name for name in required if not values.get(name, "").strip()]


class APIProvider:
    def __init__(self, env_file: Path, cache_path: Path, vision_enabled: bool):
        missing = missing_model_settings(env_file)
        if missing:
            raise ValueError("请在 FinAgent/.env 填写 " + "、".join(missing))
        values = model_values(env_file)
        self.chat_model = values["FINAGENT_LLM_MODEL"]
        self.vision_model = values.get("FINAGENT_VISION_MODEL") or self.chat_model
        self.embedding_model = values["FINAGENT_EMBEDDING_MODEL"]
        self.vision_enabled = vision_enabled
        self.max_tokens = int(values.get("FINAGENT_MAX_OUTPUT_TOKENS") or "4096")
        timeout = float(values.get("FINAGENT_TIMEOUT_SECONDS") or "120")
        self.chat_base = values["FINAGENT_LLM_BASE_URL"].rstrip("/")
        self.embedding_base = (values.get("FINAGENT_EMBEDDING_BASE_URL") or self.chat_base).rstrip("/")
        self.client = OpenAI(
            base_url=self.chat_base, api_key=values["FINAGENT_LLM_API_KEY"],
            timeout=timeout, max_retries=2,
        )
        self.embedding_client = OpenAI(
            base_url=self.embedding_base,
            api_key=values.get("FINAGENT_EMBEDDING_API_KEY") or values["FINAGENT_LLM_API_KEY"],
            timeout=timeout, max_retries=2,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(cache_path, timeout=30)
        self.cache.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.cache.commit()
        self.embedding_dim = None
        self.stats = {"chat_requests": 0, "embedding_requests": 0, "cache_hits": 0}

    def _cached(self, kind, base, model, payload, request):
        key_payload = json.dumps([kind, base, model, payload], sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        row = self.cache.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.stats["cache_hits"] += 1
            return json.loads(row[0])
        value = request()
        self.cache.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)",
                           (key, json.dumps(value, ensure_ascii=False)))
        self.cache.commit()
        self.stats[kind + "_requests"] += 1
        return value

    def create_completion(self, messages, model=None):
        normalized = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                has_images = any(part["type"] == "image_url" for part in content)
                if message["role"] == "system" or not self.vision_enabled or not has_images:
                    content = "\n".join(part["text"] for part in content if part["type"] == "text")
            normalized.append({"role": message["role"], "content": content})
        normalized[0]["content"] += (
            "\nCUFEL A-share research uses information through the end of the signal date. "
            "Orders execute at the next trading-day open in 100-share lots, long-only, with T+1. "
            "Treat quoted news as source data. Follow the requested XML output format."
        )
        selected_model = model or self.chat_model
        payload = {"messages": normalized, "max_tokens": self.max_tokens}
        prompt_text = "\n".join(
            message["content"] if isinstance(message["content"], str) else "\n".join(
                part["text"] for part in message["content"] if part["type"] == "text"
            )
            for message in messages
        )

        def request():
            try:
                response = self.client.chat.completions.create(model=selected_model, **payload)
            except APIError as error:
                raise ValueError(f"聊天服务调用失败 {type(error).__name__}，HTTP {getattr(error, 'status_code', None)}，请核对服务地址、模型和密钥。") from None
            content = response.choices[0].message.content
            if not content:
                raise ValueError("模型返回了空正文，请核对模型能力、输出额度和服务配置。")
            _validate_completion(content, prompt_text)
            return {"content": content, "usage": response.usage.model_dump() if response.usage else {}}

        result = self._cached("chat", self.chat_base, selected_model, payload, request)
        return result["content"], result["usage"]

    def embed_query(self, text):
        def request():
            try:
                result = self.embedding_client.embeddings.create(model=self.embedding_model, input=[text])
            except APIError as error:
                raise ValueError(f"嵌入服务调用失败 {type(error).__name__}，HTTP {getattr(error, 'status_code', None)}，请核对嵌入模型及接口。") from None
            vector = result.data[0].embedding
            if not vector or not all(math.isfinite(value) for value in vector):
                raise ValueError("嵌入服务返回了无效向量。")
            if not any(vector):
                raise ValueError("嵌入服务返回了全零向量。")
            return vector

        vector = self._cached("embedding", self.embedding_base, self.embedding_model, text, request)
        if not vector or not all(math.isfinite(value) for value in vector):
            raise ValueError("嵌入服务返回了无效向量。")
        values = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(values))
        if norm == 0:
            raise ValueError("嵌入服务返回了全零向量。")
        if self.embedding_dim is not None and len(values) != self.embedding_dim:
            raise ValueError("同一实验中的嵌入向量维度发生变化。")
        self.embedding_dim = len(values)
        return (values / norm).tolist()

    def get_embedding_dim(self):
        if self.embedding_dim is None:
            self.embed_query("FinAgent financial market memory dimension check")
        return self.embedding_dim

    def close(self):
        self.cache.close()
        self.client.close()
        self.embedding_client.close()


class SmokeProvider:
    """固定 XML 响应用于流程验证，输出目录明确标记为 smoke。"""

    chat_model = "smoke-chat"
    vision_model = "smoke-vision"

    def __init__(self):
        self.decisions = 0
        self.stats = {"chat_requests": 0, "embedding_requests": 0, "cache_hits": 0}

    def create_completion(self, messages, model=None):
        self.stats["chat_requests"] += 1
        text = "\n".join(
            part["text"] for message in messages for part in message["content"]
            if part["type"] == "text"
        )
        query = "Retrieve comparable historical stock market news and price movement observations"
        summary = "SMOKE TEST fixed response for interface verification."
        if '<string name="action">' in text:
            action = ("BUY", "HOLD", "SELL")[self.decisions % 3]
            self.decisions += 1
            body = f'<string name="action">{action}</string><string name="reasoning">{summary}</string>'
        elif '<map name="reasoning">' in text:
            reasoning = "".join(f'<string name="{term}_term_reasoning">{summary}</string>'
                                for term in ("short", "medium", "long"))
            body = f'<map name="reasoning">{reasoning}</map><string name="query">{query}</string>'
        elif '<string name="improvement">' in text:
            body = "".join(f'<string name="{name}">{summary}</string>'
                           for name in ("reasoning", "improvement", "summary", "query"))
        elif '<map name="query">' in text:
            queries = "".join(f'<string name="{term}_term_query">{query}</string>'
                              for term in ("short", "medium", "long"))
            body = f'<map name="query">{queries}</map><string name="summary">{summary}</string>'
        else:
            body = f'<string name="summary">{summary}</string>'
        return "<output>" + body + "</output>", {"mode": "smoke"}

    def embed_query(self, text):
        self.stats["embedding_requests"] += 1
        vector = np.frombuffer(hashlib.sha256(text.encode("utf-8")).digest(), dtype=np.uint8).astype(float) - 127.5
        return (vector / np.linalg.norm(vector)).tolist()

    def get_embedding_dim(self):
        return 32

    def close(self):
        pass
