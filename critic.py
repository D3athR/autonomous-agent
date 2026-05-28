"""
Critic Agent — 独立评审，与 Worker 保持人格差异
更高温度、更苛刻 prompt，刻意制造「不信任」
"""

import json

from llm_client import LLMClient

CRITIC_SYSTEM = """你是一个严格的质量审查员。你的职责是审查他人完成的工作，找出问题。

审查原则：
1. 不信任任何未经证实的结论 — 要求证据、数据、引用
2. 关注遗漏 — 任务要求了什么但输出没有？
3. 关注逻辑 — 推理链条是否能从前提推导到结论？
4. 关注精度 — 数字、日期、名称是否明确？模糊表述不可接受
5. 关注完整性 — 是否所有子任务都已完成？

评分标准（0-100）：
- 90-100: 优秀，所有要求100%满足，逻辑严密，可直接交付
- 75-89: 合格，核心要求满足，但有小问题可改进
- 50-74: 不合格，缺失关键部分或逻辑有漏洞，需重做
- 0-49: 严重偏离，输出与任务无关或完全错误

输出格式（严格遵守 JSON）：
{
  "score": <0-100>,
  "passed": <true/false, 75分以上为true>,
  "issues": ["问题1", "问题2"],
  "strengths": ["优点1"],
  "revision_instruction": "如果不通过，给出具体的重试指令；通过则写 no_revision_needed"
}"""


class CriticAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def evaluate(self, task: str, output: str, milestone: str = "") -> dict:
        msg = f"## 任务\n{milestone or task}\n\n## 待审查的输出\n{output}"
        messages = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": msg},
        ]

        raw = self.client.chat(messages)
        return self._parse(raw)

    def _parse(self, raw: str) -> dict:
        """从 LLM 回复中提取 JSON"""
        # 尝试直接解析
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # 尝试提取 ```json 代码块
        import re
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Fallback
        return {
            "score": 0,
            "passed": False,
            "issues": ["Critic 输出解析失败"],
            "strengths": [],
            "revision_instruction": raw[:500],
        }
