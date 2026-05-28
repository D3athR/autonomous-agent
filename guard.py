"""
Guard 层 — 纯规则检查，零 LLM 消耗
检测低级翻车：空输出、死循环、内容重复
"""

import re
from difflib import SequenceMatcher

from config import Config


class GuardResult:
    def __init__(self, passed: bool, reason: str = ""):
        self.passed = passed
        self.reason = reason


class Guard:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._recent_outputs: list[str] = []

    def check(self, output: str) -> GuardResult:
        # 1. 长度检查
        if len(output.strip()) < self.cfg.guard_min_output_chars:
            return GuardResult(False, "输出过短，可能为无效响应")

        if len(output) > self.cfg.guard_max_output_chars:
            return GuardResult(False, f"输出超长 ({len(output)} chars)")

        # 2. JSON 完整性检查（仅当输出看起来像 JSON 时）
        if output.strip().startswith("{") or output.strip().startswith("["):
            try:
                import json
                json.loads(output.strip())
            except json.JSONDecodeError as e:
                return GuardResult(False, f"JSON 解析失败: {e}")

        # 3. 与最近输出重复检查（检测死循环）
        for prev in self._recent_outputs[-self.cfg.guard_max_output_repeat:]:
            similarity = SequenceMatcher(None, output, prev).ratio()
            if similarity > self.cfg.guard_similarity_threshold:
                return GuardResult(False,
                    f"输出与历史记录高度重复 (相似度 {similarity:.2%})，可能陷入循环")

        self._recent_outputs.append(output)
        return GuardResult(True)

    def check_file(self, filepath: str) -> GuardResult:
        """检查输出文件是否存在且合理"""
        import os
        if not os.path.exists(filepath):
            return GuardResult(False, f"输出文件不存在: {filepath}")

        size = os.path.getsize(filepath)
        if size == 0:
            return GuardResult(False, f"输出文件为空: {filepath}")
        if size > 50 * 1024 * 1024:  # 50MB
            return GuardResult(False, f"输出文件过大 ({size / 1024 / 1024:.1f} MB)")

        return GuardResult(True)

    def check_code(self, code: str) -> GuardResult:
        """检查生成的代码是否包含明显的危险调用"""
        dangerous = [
            (r"os\.system\(", "os.system() 调用"),
            (r"subprocess\.(call|Popen)\(", "subprocess 调用"),
            (r"eval\(", "eval() 调用"),
            (r"exec\(", "exec() 调用"),
            (r"rm\s+-rf\s+/", "rm -rf / 危险命令"),
            (r"__import__\(", "__import__() 调用"),
        ]
        for pattern, desc in dangerous:
            if re.search(pattern, code):
                return GuardResult(False, f"检测到危险调用: {desc}")

        return GuardResult(True)
