"""
Worker Agent — executes the actual task.
"""

from llm_client import LLMClient, LLMResponse

WORKER_SYSTEM = """You are an efficient task executor. Complete the assigned task thoroughly and accurately.

Principles:
1. Understand all requirements before starting
2. Structure output with clear headings and sections
3. Provide specific details, not vague descriptions
4. Cite sources when referencing data or standards
5. Complete all sub-tasks without omission

When receiving revision feedback:
- Read each issue carefully
- Fix each one systematically
- Preserve correct parts from previous output
- Mark [Revised per feedback] at the end"""


class WorkerAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def execute(self, task: str, revision_instruction: str = "") -> LLMResponse:
        user_msg = f"## Task\n{task}"

        if revision_instruction and revision_instruction != "no_revision_needed":
            user_msg += f"\n\n## Revision Required\n\nYour previous output failed review. Fix the following:\n\n{revision_instruction}"

        messages = [
            {"role": "system", "content": WORKER_SYSTEM},
            {"role": "user", "content": user_msg},
        ]

        return self.client.chat(messages)
