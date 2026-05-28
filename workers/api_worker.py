"""
API Worker — wraps an HTTP API endpoint as a supervised worker.
"""

import json
from urllib.request import Request, urlopen
from urllib.error import URLError

from workers.base import BaseWorker


class APIWorker(BaseWorker):
    """Worker that calls an HTTP API endpoint.

    The endpoint receives JSON: {"task": "...", "revision": "..."}
    and should return JSON: {"output": "..."}
    """

    def __init__(self, endpoint: str, headers: dict = None, timeout: int = 60, name: str = "API Worker"):
        super().__init__(name)
        self.endpoint = endpoint.rstrip("/")
        self.headers = headers or {"Content-Type": "application/json"}
        self.timeout = timeout

    def execute(self, task: str, revision: str = "") -> str:
        body = json.dumps({
            "task": task,
            "revision": revision or "",
        }, ensure_ascii=False).encode("utf-8")

        req = Request(
            self.endpoint, data=body,
            headers=self.headers, method="POST",
        )

        try:
            with urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                output = data.get("output", data.get("result", json.dumps(data)))
                self._last_output = output
                return output
        except URLError as e:
            self._last_output = f"[API ERROR] {e}"
            return self._last_output
        except Exception as e:
            self._last_output = f"[ERROR] {e}"
            return self._last_output
