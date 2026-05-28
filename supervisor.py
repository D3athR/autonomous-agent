"""
Supervisor — Orchestrator with DAG scheduling, tiered models, and rule injection.
Purely rule-driven, no LLM dependency.
"""

import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable

from config import Config
from guard import Guard

# ── Milestone ──

@dataclass
class Milestone:
    name: str
    description: str
    validation_hint: str = ""
    rules: list[str] = field(default_factory=list)  # Domain rules for Critic
    depends_on: list[int] = field(default_factory=list)  # Indices of prerequisite milestones
    use_powerful_model: bool = False  # Use powerful model for complex milestones


@dataclass
class MilestoneResult:
    milestone: Milestone
    output: str
    score: int
    passed: bool
    issues: list[str]
    retries: int
    duration_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


@dataclass
class RunState:
    task: str
    milestones: list[Milestone]
    completed: set[int] = field(default_factory=set)  # Indices of completed milestones
    in_progress: set[int] = field(default_factory=set)
    results: dict[int, MilestoneResult] = field(default_factory=dict)
    total_iterations: int = 0
    started_at: str = ""
    total_cost: float = 0.0
    total_tokens: int = 0
    last_activity: float = field(default_factory=time.time)

    @property
    def total_count(self) -> int:
        return len(self.milestones)

    @property
    def completed_count(self) -> int:
        return len(self.completed)

    @property
    def progress(self) -> float:
        return len(self.completed) / max(len(self.milestones), 1)

    def is_complete(self) -> bool:
        return len(self.completed) >= len(self.milestones)

    def is_stuck(self, timeout_minutes: int) -> bool:
        return (time.time() - self.last_activity) > timeout_minutes * 60

    def is_exhausted(self, max_iterations: int) -> bool:
        return self.total_iterations >= max_iterations

    def get_ready(self) -> list[int]:
        """Return milestone indices with all dependencies satisfied"""
        ready = []
        for i, ms in enumerate(self.milestones):
            if i in self.completed or i in self.in_progress:
                continue
            if all(d in self.completed for d in ms.depends_on):
                ready.append(i)
        return ready

    def sorted_results(self) -> list[MilestoneResult]:
        return [self.results[i] for i in range(len(self.milestones)) if i in self.results]


# ── Supervisor ──

class Supervisor:
    def __init__(self, cfg: Config, worker_factory: Callable = None, critic_factory: Callable = None):
        """
        Args:
            cfg: Configuration
            worker_factory: fn(use_powerful: bool) -> WorkerAgent
            critic_factory: fn(use_powerful: bool) -> CriticAgent
        """
        self.cfg = cfg
        self._worker_factory = worker_factory
        self._critic_factory = critic_factory
        self.guard = Guard(cfg)
        self.state: Optional[RunState] = None
        self.callback = None
        self._executor = None

    def run(self, task: str, milestones: list[Milestone],
            resume_from_checkpoint: bool = True,
            use_dag: bool = True) -> list[MilestoneResult]:
        """
        Main loop with optional DAG parallel execution.
        """
        self.state = RunState(
            task=task,
            milestones=milestones,
            started_at=datetime.now().isoformat(),
        )

        if resume_from_checkpoint:
            self._restore()

        max_workers = self.cfg.max_parallel_milestones if use_dag else 1
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="agent_")

        try:
            if use_dag and len(milestones) > 1:
                self._run_dag()
            else:
                self._run_sequential()

            self._save_checkpoint()
        finally:
            self._executor.shutdown(wait=False)

        return self.state.sorted_results()

    def _run_sequential(self):
        """Original sequential execution"""
        while not self.state.is_complete():
            if self._should_abort():
                break
            ready = self.state.get_ready()
            if not ready:
                break
            idx = ready[0]
            ms = self.state.milestones[idx]
            idx, result = self._process_one(idx, ms)
            self._apply_result(idx, result)

    def _run_dag(self):
        """DAG-based parallel execution"""
        from concurrent.futures import wait, FIRST_COMPLETED
        pending = set()

        while not self.state.is_complete():
            if self._should_abort():
                for f in pending:
                    f.cancel()
                break

            ready = self.state.get_ready()
            if not ready and not pending:
                break

            # Submit new tasks up to parallelism limit
            slots = self.cfg.max_parallel_milestones - len(pending)
            for idx in ready[:slots]:
                ms = self.state.milestones[idx]
                self.state.in_progress.add(idx)
                future = self._executor.submit(self._process_one, idx, ms)
                pending.add(future)
                self._notify("task_queued", {
                    "milestone": ms.name,
                    "parallel": len(pending),
                    "total_remaining": self.state.total_count - self.state.completed_count,
                })

            # Wait for at least one to complete
            if pending:
                done_set, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in done_set:
                    try:
                        idx, result = f.result()
                        self._apply_result(idx, result)
                    except Exception as e:
                        self._notify("error", {"message": str(e)})

        # Final collection
        if pending:
            done_set, _ = wait(pending, timeout=60)
            for f in done_set:
                try:
                    idx, result = f.result()
                    self._apply_result(idx, result)
                except Exception as e:
                    self._notify("error", {"message": str(e)})

    def _process_one(self, idx: int, ms: Milestone) -> tuple[int, MilestoneResult]:
        """Process a single milestone (called in thread for DAG mode)"""
        t0 = time.time()
        output = ""
        revision = ""
        score = 0
        passed = False
        issues = []
        retries = 0
        total_input_tok = 0
        total_output_tok = 0
        total_cost = 0.0

        # Get tiered clients
        worker = self._worker_factory(ms.use_powerful_model) if self._worker_factory else None
        critic = self._critic_factory(ms.use_powerful_model) if self._critic_factory else None

        for attempt in range(self.cfg.max_retries_per_milestone + 1):
            retries = attempt

            self._notify("worker_start", {"milestone": ms.name, "attempt": attempt + 1, "tier": "powerful" if ms.use_powerful_model else "cheap"})
            resp = worker.execute(ms.description, revision)
            output = resp.text
            total_input_tok += resp.input_tokens
            total_output_tok += resp.output_tokens
            total_cost += resp.cost
            self._notify("worker_done", {
                "milestone": ms.name,
                "tokens": resp.input_tokens + resp.output_tokens,
                "cost": resp.cost,
            })

            # Guard
            guard_result = self.guard.check(output)
            if not guard_result.passed:
                revision = f"[Guard check failed] {guard_result.reason}. Fix and re-output."
                self._notify("guard_failed", {"milestone": ms.name, "reason": guard_result.reason})
                continue

            # Critic with rule injection
            if ms.rules:
                critic.set_rules(ms.rules)

            self._notify("critic_start", {"milestone": ms.name})
            critic_output = critic.evaluate(self.state.task, output,
                f"{ms.name}: {ms.description}\nFocus: {ms.validation_hint}")
            score = critic_output.get("score", 0)
            passed = critic_output.get("passed", False)
            issues = critic_output.get("issues", [])
            revision = critic_output.get("revision_instruction", "")
            # Critic cost (estimate: same as worker output tokens)
            total_cost += resp.cost * 0.5  # Critic responses are shorter
            total_output_tok += resp.output_tokens // 2

            self._notify("critic_done", {
                "milestone": ms.name,
                "score": score,
                "passed": passed,
                "issues": issues,
            })

            if passed:
                break

        duration = time.time() - t0
        return idx, MilestoneResult(
            milestone=ms, output=output, score=score,
            passed=passed, issues=issues, retries=retries,
            duration_seconds=duration,
            input_tokens=total_input_tok,
            output_tokens=total_output_tok,
            cost=total_cost,
        )

    def _apply_result(self, idx: int, result: MilestoneResult):
        self.state.results[idx] = result
        self.state.completed.add(idx)
        self.state.in_progress.discard(idx)
        self.state.total_iterations += result.retries + 1
        self.state.total_cost += result.cost
        self.state.total_tokens += result.input_tokens + result.output_tokens
        self.state.last_activity = time.time()

        if result.passed:
            self._notify("milestone_passed", {
                "name": result.milestone.name,
                "score": result.score,
                "retries": result.retries,
                "cost": result.cost,
                "tokens": result.input_tokens + result.output_tokens,
                "progress": self.state.progress,
            })
        else:
            self._notify("milestone_failed", {
                "name": result.milestone.name,
                "score": result.score,
                "issues": result.issues,
            })

    def _should_abort(self) -> bool:
        if self.state.is_exhausted(self.cfg.max_total_iterations):
            self._notify("abort", {"reason": "Max iterations exceeded"})
            return True
        if self.state.is_stuck(self.cfg.idle_timeout_minutes):
            self._notify("abort", {"reason": "Idle timeout"})
            return True
        return False

    # ── Checkpoint ──

    def _checkpoint_path(self) -> str:
        task_hash = str(abs(hash(self.state.task)))[:8]
        return os.path.join(self.cfg.checkpoint_dir, f"ckpt_{task_hash}.json")

    def _save_checkpoint(self):
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        ckpt = {
            "task": self.state.task,
            "completed": list(self.state.completed),
            "total_iterations": self.state.total_iterations,
            "total_cost": self.state.total_cost,
            "total_tokens": self.state.total_tokens,
            "started_at": self.state.started_at,
            "results": {
                str(i): {
                    "milestone": r.milestone.name,
                    "output": r.output,
                    "score": r.score,
                    "passed": r.passed,
                    "issues": r.issues,
                    "retries": r.retries,
                    "duration": r.duration_seconds,
                    "cost": r.cost,
                }
                for i, r in self.state.results.items()
            },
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
            self.state.completed = set(ckpt["completed"])
            self.state.total_iterations = ckpt.get("total_iterations", 0)
            self.state.total_cost = ckpt.get("total_cost", 0.0)
            self.state.total_tokens = ckpt.get("total_tokens", 0)
            self.state.started_at = ckpt.get("started_at", self.state.started_at)
            for k, v in ckpt["results"].items():
                idx = int(k)
                ms = self.state.milestones[min(idx, len(self.state.milestones) - 1)]
                self.state.results[idx] = MilestoneResult(
                    milestone=ms, output=v["output"], score=v["score"],
                    passed=v["passed"], issues=v["issues"],
                    retries=v["retries"], duration_seconds=v.get("duration", 0),
                    cost=v.get("cost", 0.0),
                )
            self._notify("checkpoint_restored", {
                "completed": len(self.state.completed),
                "total": self.state.total_count,
            })
        except Exception as e:
            self._notify("checkpoint_error", {"error": str(e)})

    # ── Callback ──

    def on_event(self, callback):
        self.callback = callback

    def _notify(self, event: str, data: dict):
        if self.callback:
            try:
                self.callback(event, data)
            except Exception:
                pass
