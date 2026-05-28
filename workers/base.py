"""
Base Worker — interface for pluggable agents.
Subclass this to wrap any external agent/tool/API under supervision.
"""

from abc import ABC, abstractmethod
from typing import Optional


class BaseWorker(ABC):
    """Abstract worker that any supervised agent must implement."""

    def __init__(self, name: str = "worker"):
        self.name = name
        self._last_output: Optional[str] = None

    @abstractmethod
    def execute(self, task: str, revision: str = "") -> str:
        """Execute the task. Called by Supervisor.

        Args:
            task: The task description / input to the agent
            revision: Revision instructions from Critic (empty on first attempt)

        Returns:
            The agent's output as a string
        """
        ...

    @property
    def last_output(self) -> Optional[str]:
        return self._last_output

    def __repr__(self):
        return f"{self.__class__.__name__}({self.name})"
