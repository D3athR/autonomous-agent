"""
Supervisor — 编排引擎
管理里程碑、检查点、重试、熔断
不依赖 LLM，纯规则驱动
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import Config
from guard import Guard

# ── 里程碑定义 ──

@dataclass
class Milestone:
    name: str
    description: str
    validation_hint: str  # 给 Critic 的额外审查指引


@dataclass
class MilestoneResult:
    milestone: Milestone
    output: str
    score: int
    passed: bool
    issues: list[str]
    retries: int
    duration_seconds: float


# ── 检查点 ──

@dataclass
class Checkpoint:
    milestone_index: int
    milestone_name: str
    output: str
    score: int
    timestamp: str


# ── 运行状态 ──

@dataclass
class RunState:
    task: str
    milestones: list[Milestone]
    current_milestone: int = 0
    results: list[MilestoneResult] = field(default_factory=list)
    total_iterations: int = 0
    started_at: str = ""
    last_activity: float = 0.0

    def is_complete(self) -> bool:
        return self.current_milestone >= len(self.milestones)

    def is_stuck(self, timeout_minutes: int) -> bool:
        if not self.last_activity:
            return False
        return (time.time() - self.last_activity) > timeout_minutes * 60

    def is_exhausted(self, max_iterations: int) -> bool:
        return self.total_iterations >= max_iterations


# ── Supervisor ──

class Supervisor:
    def __init__(self, cfg: Config, worker, critic):
        self.cfg = cfg
        self.worker = worker
        self.critic = critic
        self.guard = Guard(cfg)
        self.state: Optional[RunState] = None
        self.callback = None  # 每步回调，供 UI 使用

    def run(self, task: str, milestones: list[Milestone],
            resume_from_checkpoint: bool = True) -> list[MilestoneResult]:
        """
        主循环：遍历里程碑，每步执行 Worker → Guard → Critic 流水线
        """
        self.state = RunState(
            task=task,
            milestones=milestones,
            started_at=datetime.now().isoformat(),
            last_activity=time.time(),
        )

        # 尝试恢复检查点
        if resume_from_checkpoint:
            self._restore()

        while not self.state.is_complete():
            if self._should_abort():
                break

            ms = self.state.milestones[self.state.current_milestone]
            result = self._process_milestone(ms)
            self.state.results.append(result)
            self.state.last_activity = time.time()

            if result.passed:
                self._save_checkpoint()
                self.state.current_milestone += 1
                self._notify("milestone_passed", {
                    "name": ms.name, "score": result.score,
                    "retries": result.retries,
                })
            else:
                self._notify("milestone_failed", {
                    "name": ms.name, "score": result.score,
                    "issues": result.issues,
                })
                break

        return self.state.results

    def _process_milestone(self, ms: Milestone) -> MilestoneResult:
        t0 = time.time()
        output = ""
        revision = ""
        score = 0
        passed = False
        issues = []
        retries = 0

        for attempt in range(self.cfg.max_retries_per_milestone + 1):
            retries = attempt
            self.state.total_iterations += 1

            # Step 1: Worker 执行
            self._notify("worker_start", {"milestone": ms.name, "attempt": attempt + 1})
            output = self.worker.execute(ms.description, revision)
            self._notify("worker_done", {"output_preview": output[:200] + "..."})

            # Step 2: Guard 硬约束检查
            guard_result = self.guard.check(output)
            if not guard_result.passed:
                revision = f"[系统检查未通过] {guard_result.reason}。请修正后重新输出。"
                self._notify("guard_failed", {"reason": guard_result.reason})
                continue

            # Step 3: Critic 评审
            self._notify("critic_start", {})
            critic_output = self.critic.evaluate(
                self.state.task, output,
                f"{ms.name}: {ms.description}\n审查重点: {ms.validation_hint}"
            )
            score = critic_output.get("score", 0)
            passed = critic_output.get("passed", False)
            issues = critic_output.get("issues", [])
            revision = critic_output.get("revision_instruction", "")

            self._notify("critic_done", {"score": score, "passed": passed, "issues": issues})

            if passed:
                break

        duration = time.time() - t0
        return MilestoneResult(
            milestone=ms, output=output, score=score,
            passed=passed, issues=issues, retries=retries,
            duration_seconds=duration,
        )

    def _should_abort(self) -> bool:
        if self.state.is_exhausted(self.cfg.max_total_iterations):
            self._notify("abort", {"reason": "超过最大迭代次数"})
            return True
        if self.state.is_stuck(self.cfg.idle_timeout_minutes):
            self._notify("abort", {"reason": "超过空闲超时"})
            return True
        return False

    # ── 检查点 ──

    def _checkpoint_path(self) -> str:
        task_hash = str(abs(hash(self.state.task)))[:8]
        return os.path.join(self.cfg.checkpoint_dir, f"ckpt_{task_hash}.json")

    def _save_checkpoint(self):
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        ckpt = {
            "task": self.state.task,
            "current_milestone": self.state.current_milestone + 1,
            "total_iterations": self.state.total_iterations,
            "started_at": self.state.started_at,
            "results": [
                {
                    "milestone": r.milestone.name,
                    "output": r.output,
                    "score": r.score,
                    "passed": r.passed,
                    "issues": r.issues,
                    "retries": r.retries,
                    "duration": r.duration_seconds,
                }
                for r in self.state.results
            ],
        }
        with open(self._checkpoint_path(), "w", encoding="utf-8") as f:
            json.dump(ckpt, f, ensure_ascii=False, indent=2)

    def _restore(self):
        path = self._checkpoint_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                ckpt = json.load(f)

            self.state.current_milestone = ckpt["current_milestone"]
            self.state.total_iterations = ckpt["total_iterations"]
            self.state.started_at = ckpt.get("started_at", self.state.started_at)
            self.state.results = [
                MilestoneResult(
                    milestone=self.state.milestones[min(i, len(self.state.milestones) - 1)],
                    output=r["output"], score=r["score"],
                    passed=r["passed"], issues=r["issues"],
                    retries=r["retries"], duration_seconds=r.get("duration", 0),
                )
                for i, r in enumerate(ckpt["results"])
            ]
            self._notify("checkpoint_restored", {
                "milestone": self.state.current_milestone,
                "completed": len(self.state.results),
            })
        except Exception as e:
            self._notify("checkpoint_error", {"error": str(e)})

    # ── 回调 ──

    def on_event(self, callback):
        self.callback = callback

    def _notify(self, event: str, data: dict):
        if self.callback:
            self.callback(event, data)
