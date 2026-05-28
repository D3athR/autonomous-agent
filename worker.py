"""
Worker Agent — 执行实际任务
专注于产出，不自我评价
"""

from llm_client import LLMClient

WORKER_SYSTEM = """你是一个高效的任务执行者。你的目标是完整、准确地完成交给你的任务。

工作原则：
1. 先理解任务的全部要求，再开始
2. 结构化输出，使用清晰的标题和分段
3. 给出具体细节而非模糊描述
4. 如果需要数据或引用，明确标注来源
5. 完成所有子任务，不遗漏

当你收到 revision 反馈时：
- 仔细阅读问题列表
- 逐一修正每个问题
- 保留原有的正确部分
- 在输出末尾标注 [已根据反馈修正]"""


class WorkerAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def execute(self, task: str, revision_instruction: str = "") -> str:
        user_msg = f"## 任务\n{task}"

        if revision_instruction and revision_instruction != "no_revision_needed":
            user_msg += f"\n\n## 上一轮评审反馈\n\n你的上次输出未通过审查。请根据以下指令修正：\n\n{revision_instruction}"

        messages = [
            {"role": "system", "content": WORKER_SYSTEM},
            {"role": "user", "content": user_msg},
        ]

        return self.client.chat(messages)
