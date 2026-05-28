"""
Python Worker — wraps any Python callable as a supervised worker.
"""

from workers.base import BaseWorker


class PythonWorker(BaseWorker):
    """Worker that calls a Python function.

    The function receives (task: str, revision: str) and returns str.
    """

    def __init__(self, fn, name: str = "Python Worker"):
        super().__init__(name)
        self.fn = fn

    def execute(self, task: str, revision: str = "") -> str:
        try:
            output = self.fn(task, revision)
            self._last_output = str(output)
            return str(output)
        except Exception as e:
            self._last_output = f"[PYTHON ERROR] {e}"
            return self._last_output
