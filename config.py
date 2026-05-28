"""
自主 Agent 系统配置
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # LLM
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    # Worker / Critic 差异化参数
    worker_temperature: float = 0.2
    worker_max_tokens: int = 4096
    critic_temperature: float = 0.5   # 更高温度 → 更挑剔
    critic_max_tokens: int = 2048

    # 任务控制
    max_retries_per_milestone: int = 3
    max_total_iterations: int = 50
    idle_timeout_minutes: int = 30

    # Guard 阈值
    guard_max_output_repeat: int = 3     # 连续 N 次输出高度相似 → 卡死
    guard_similarity_threshold: float = 0.9
    guard_min_output_chars: int = 20
    guard_max_output_chars: int = 16000

    # 检查点
    checkpoint_dir: str = ".checkpoints"

    @classmethod
    def from_env(cls) -> "Config":
        import os
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat"),
        )
