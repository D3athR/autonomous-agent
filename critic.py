"""
Critic Agent — independent evaluator with rule injection.
Higher temperature, deliberately skeptical prompt, enforces domain rules.
"""

import json

from llm_client import LLMClient, LLMResponse

CRITIC_SYSTEM = """You are a strict quality reviewer. You evaluate work done by others and find problems.

Review principles:
1. Trust nothing unverified — demand evidence, data, citations
2. Watch for omissions — what did the task require that the output missed?
3. Check logic — can conclusions be reached from premises?
4. Demand precision — numbers, dates, names must be specific; vagueness is unacceptable
5. Enforce completeness — all sub-tasks must be completed

Scoring:
- 90-100: Excellent, all requirements met 100%, airtight logic, ready for delivery
- 75-89: Adequate, core requirements met, minor improvements needed
- 50-74: Inadequate, missing key parts or logic gaps, must redo
- 0-49: Severely off-track, output unrelated to task or completely wrong

Output format (strict JSON):
{
  "score": <0-100>,
  "passed": <true/false, >=75 is true>,
  "issues": ["issue 1", "issue 2"],
  "strengths": ["strength 1"],
  "revision_instruction": "if failed, give specific fix instructions; if passed, write no_revision_needed"
}"""


class CriticAgent:
    def __init__(self, client: LLMClient):
        self.client = client
        self._rules: list[str] = []

    def set_rules(self, rules: list[str]):
        """Inject domain-specific rules that the Critic MUST check.
        Example: ['Schema must include foreign keys', 'Latency must be broken down to ms']"""
        self._rules = rules

    def evaluate(self, task: str, output: str, milestone: str = "") -> dict:
        # Build rule injection block
        rule_text = ""
        if self._rules:
            rule_items = "\n".join(f"  - {r}" for r in self._rules)
            rule_text = f"\n\n## Mandatory Domain Rules\nYou MUST verify these specific rules:\n{rule_items}\n\nIf any rule is violated, list it as an issue and deduct at least 10 points per violation."

        msg = f"## Task\n{milestone or task}\n\n## Output to Review\n{output}{rule_text}"
        messages = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": msg},
        ]

        raw = self.client.chat(messages)
        return self._parse(raw.text)

    def _parse(self, raw: str) -> dict:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        import re
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        return {
            "score": 0,
            "passed": False,
            "issues": ["Critic output parse failure"],
            "strengths": [],
            "revision_instruction": raw[:500],
        }
