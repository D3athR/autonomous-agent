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
    # cheap: fast, low-cost model for simple milestones (e.g. DeepSeek-V3)
    cheap_model: ModelTier = field(default_factory=lambda: ModelTier(model="deepseek-chat"))
    # powerful: high-capability model for complex milestones (e.g. DeepSeek-R1)
    powerful_model: ModelTier = field(default_factory=lambda: ModelTier(model="deepseek-chat"))

    # Worker defaults (can be overridden per milestone)
    worker_temperature: float = 0.2
    worker_max_tokens: int = 4096

    # Critic defaults
    critic_temperature: float = 0.5
    critic_max_tokens: int = 2048

    # ── DAG Scheduling ──
    # Max parallel milestones when using DAG mode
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

    # ── Cost Tracking ──
    # Approximate pricing per 1M tokens (input/output)
    cheap_input_price: float = 0.27   # DeepSeek-V3
    cheap_output_price: float = 1.10
    powerful_input_price: float = 0.55  # DeepSeek-R1
    powerful_output_price: float = 2.19

    @classmethod
    def from_env(cls) -> "Config":
        import os
        api_key = os.getenv("LLM_API_KEY", "")
        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

        cheap = ModelTier(
            model=os.getenv("CHEAP_MODEL", "deepseek-chat"),
            base_url=base_url,
            api_key=api_key
        )
        powerful = ModelTier(
            model=os.getenv("POWERFUL_MODEL", "deepseek-chat"),
            base_url=base_url,
            api_key=api_key
        )

        return cls(cheap_model=cheap, powerful_model=powerful)
