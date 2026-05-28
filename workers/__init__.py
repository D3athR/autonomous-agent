"""
Pluggable Worker Interface — wrap any agent for supervision.
"""

from workers.base import BaseWorker
from workers.llm_worker import LLMWorker
from workers.cli_worker import CLIWorker
from workers.api_worker import APIWorker
from workers.python_worker import PythonWorker

__all__ = ["BaseWorker", "LLMWorker", "CLIWorker", "APIWorker", "PythonWorker"]
