"""
CLI Worker — wraps any command-line tool as a supervised worker.
"""

import subprocess
import shlex

from workers.base import BaseWorker


class CLIWorker(BaseWorker):
    """Worker that executes a shell command.

    Use {task} and {revision} placeholders in the command template.
    Example: python my_agent.py --prompt "{task}" --feedback "{revision}"
    """

    def __init__(self, command_template: str, timeout: int = 300, name: str = "CLI Worker"):
        super().__init__(name)
        self.command_template = command_template
        self.timeout = timeout

    def execute(self, task: str, revision: str = "") -> str:
        cmd = self.command_template.replace("{task}", shlex.quote(task))
        cmd = cmd.replace("{revision}", shlex.quote(revision or ""))

        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True,
                timeout=self.timeout, encoding="utf-8", errors="replace",
            )
            output = result.stdout.strip() or result.stderr.strip()
            self._last_output = output
            return output
        except subprocess.TimeoutExpired:
            self._last_output = f"[TIMEOUT] Command exceeded {self.timeout}s limit"
            return self._last_output
        except Exception as e:
            self._last_output = f"[ERROR] {e}"
            return self._last_output
