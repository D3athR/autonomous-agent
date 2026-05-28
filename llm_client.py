"""
LLM 客户端 — Worker 和 Critic 共用底层，不同参数实例化
"""

import json
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

from config import Config


class LLMClient:
    def __init__(self, cfg: Config, temperature: float, max_tokens: int):
        self.base_url = cfg.llm_base_url.rstrip("/")
        self.api_key = cfg.llm_api_key
        self.model = cfg.llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages: list[dict]) -> str:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }, ensure_ascii=False).encode("utf-8")

        req = Request(url, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }, method="POST")

        try:
            with urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except URLError as e:
            raise RuntimeError(f"LLM 调用失败: {e}")


def create_clients(cfg: Config) -> tuple[LLMClient, LLMClient]:
    """创建 Worker 和 Critic 两个独立客户端"""
    worker = LLMClient(cfg, cfg.worker_temperature, cfg.worker_max_tokens)
    critic = LLMClient(cfg, cfg.critic_temperature, cfg.critic_max_tokens)
    return worker, critic
