"""Bound the real provider to the local research harness; keep secrets out of exchange files."""
import json
import re
from time import monotonic
from urllib.parse import urlsplit

from arena_sdk.llm.openai_client import OpenAICompatibleLLMClient
from dotenv import dotenv_values


class DeepSeekClient(OpenAICompatibleLLMClient):
    def _token_parameter(self):
        return "max_tokens"

    def _request(self, body):
        # The daily decision is a short JSON object. Leave the token budget for the answer.
        return super()._request({**body,"thinking":{"type":"disabled"}})

class AuditedLLM:
    def __init__(self, env, audit):
        cfg = dotenv_values(env)
        endpoint = cfg["ARENA_LLM_BASE_URL"]
        cls = DeepSeekClient if urlsplit(endpoint).hostname == "api.deepseek.com" else OpenAICompatibleLLMClient
        self.client = cls(base_url=endpoint, model=cfg["ARENA_LLM_MODEL"], api_key=cfg["ARENA_LLM_API_KEY"],
            json_mode=cfg.get("ARENA_LLM_JSON_MODE") or "json_object",
            timeout_seconds=float(cfg.get("ARENA_LLM_TIMEOUT_SECONDS") or 120), ca_file=cfg.get("ARENA_LLM_CA_FILE") or None)
        self.audit = audit.resolve()
        self.audit.parent.mkdir(parents=True,exist_ok=True)
        self.attempts = 0
        self.successes = 0
        self.last_vote = None

    def generate_text(self, prompt, max_output_tokens=None):
        return self.client.generate_text(prompt, max_output_tokens)

    def generate_json(self, prompt, schema, max_output_tokens=None):
        start = monotonic()
        self.attempts += 1
        event = dict(model=self.client.model, provider=urlsplit(self.client.base_url).hostname, prompt=prompt)
        try:
            result = self.client.generate_json(prompt, schema, max_output_tokens)
            self.last_vote = dict(result.content)
            event.update(ok=True, decision=self.last_vote)
            self.successes += 1
            return result
        except Exception as exc:
            status = re.search(r'HTTP \d{3}',str(exc))
            info = getattr(exc, "error_info", None)
            event.update(ok=False,error=type(exc).__name__,http=status.group() if status else None,
                         code=getattr(info,"code",None))
            raise
        finally:
            event["seconds"] = round(monotonic()-start,3)
            with self.audit.open("a",encoding="utf-8") as f:
                f.write(json.dumps(event,ensure_ascii=False,default=str)+"\n")
