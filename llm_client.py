"""
LLM Client — supports tiered models (cheap/powerful) with cost tracking.
"""

import json
from dataclasses import dataclass, field
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

from config import Config, ModelTier


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    @property
    def cost(self) -> float:
        """Estimated cost in USD based on DeepSeek official pricing (May 2026)
        Source: https://api-docs.deepseek.com/quick_start/pricing
        """
        # V4-Flash: $0.14/$0.28 per 1M I/O
        input_price = 0.14
        output_price = 0.28
        # V4-Pro: $0.435/$0.87 per 1M I/O
        if "pro" in self.model.lower():
            input_price = 0.435
            output_price = 0.87
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1_000_000


class LLMClient:
    def __init__(self, tier: ModelTier, temperature: float, max_tokens: int):
        self.base_url = tier.base_url.rstrip("/")
        self.api_key = tier.api_key
        self.model = tier.model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cost = 0.0

    @property
    def total_tokens(self) -> int:
        return self._total_input_tokens + self._total_output_tokens

    @property
    def total_cost(self) -> float:
        return self._total_cost

    def chat(self, messages: list[dict]) -> LLMResponse:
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
                choice = data["choices"][0]
                usage = data.get("usage", {})
                input_tok = usage.get("prompt_tokens", 0)
                output_tok = usage.get("completion_tokens", 0)

                resp = LLMResponse(
                    text=choice["message"]["content"],
                    input_tokens=input_tok,
                    output_tokens=output_tok,
                    model=self.model,
                )

                self._total_input_tokens += input_tok
                self._total_output_tokens += output_tok
                self._total_cost += resp.cost
                return resp

        except URLError as e:
            raise RuntimeError(f"LLM call failed: {e}")


def create_clients(cfg: Config, use_powerful: bool = False) -> tuple[LLMClient, LLMClient]:
    """Create Worker and Critic clients. Pass use_powerful=True for complex milestones."""
    tier = cfg.powerful_model if use_powerful else cfg.cheap_model
    worker = LLMClient(tier, cfg.worker_temperature, cfg.worker_max_tokens)
    critic = LLMClient(tier, cfg.critic_temperature, cfg.critic_max_tokens)
    return worker, critic
