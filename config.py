"""
Autonomous Agent System Configuration
Supports tiered models, parallel DAG execution, and rule injection.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelTier:
    """A model configuration for a specific complexity tier"""
    model: str
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""


@dataclass
class Config:
    # ── Tiered Models ──
    # cheap: DeepSeek V4-Flash (non-thinking), ~$0.14/$0.28 per 1M I/O
    cheap_model: ModelTier = field(default_factory=lambda: ModelTier(model="deepseek-v4-flash"))
    # powerful: DeepSeek V4-Pro, ~$0.435/$0.87 per 1M I/O
    powerful_model: ModelTier = field(default_factory=lambda: ModelTier(model="deepseek-v4-pro"))

    # Worker defaults (can be overridden per milestone)
    worker_temperature: float = 0.2
    worker_max_tokens: int = 4096

    # Critic defaults
    critic_temperature: float = 0.5
    critic_max_tokens: int = 2048

    # ── DAG Scheduling ──
    max_parallel_milestones: int = 3

    # ── Task Control ──
    max_retries_per_milestone: int = 3
    max_total_iterations: int = 50
    idle_timeout_minutes: int = 30

    # ── Guard Thresholds ──
    guard_max_output_repeat: int = 3
    guard_similarity_threshold: float = 0.9
    guard_min_output_chars: int = 20
    guard_max_output_chars: int = 16000

    # ── Checkpoint ──
    checkpoint_dir: str = ".checkpoints"

    # ── Cost Tracking (DeepSeek official pricing, May 2026) ──
    # Source: https://api-docs.deepseek.com/quick_start/pricing
    cheap_input_price: float = 0.14    # V4-Flash
    cheap_output_price: float = 0.28
    powerful_input_price: float = 0.435  # V4-Pro
    powerful_output_price: float = 0.87

    @classmethod
    def from_env(cls) -> "Config":
        import os
        api_key = os.getenv("LLM_API_KEY", "")
        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

        cheap = ModelTier(
            model=os.getenv("CHEAP_MODEL", "deepseek-v4-flash"),
            base_url=base_url,
            api_key=api_key
        )
        powerful = ModelTier(
            model=os.getenv("POWERFUL_MODEL", "deepseek-v4-pro"),
            base_url=base_url,
            api_key=api_key
        )

        return cls(cheap_model=cheap, powerful_model=powerful)
