#!/usr/bin/env python3
"""
Autonomous Agent System — Worker → Guard → Critic pipeline
Supports DAG parallel execution, tiered models, rule injection.

Usage:
    python main.py              # Demo task (sequential)
    python main.py --dag        # Demo task with DAG parallelism
    python main.py --task "..." # Custom task
    python main.py --resume     # Resume from checkpoint
"""

import argparse
import sys
import time
from datetime import datetime
from typing import Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config import Config
from llm_client import create_clients
from workers import LLMWorker, CLIWorker, APIWorker, PythonWorker
from critic import CriticAgent
from supervisor import Supervisor, Milestone, MilestoneResult


def build_demo_task():
    """Built-in demo with DAG dependencies and rules"""
    task = "Design an AI visual inspection system for a coin cell battery factory"

    milestones = [
        # M0: Requirement analysis (no dependencies)
        Milestone(
            name="Requirements",
            description="Analyze visual inspection needs for coin cell battery production. List ALL inspection stations (5+), defect types per station, precision requirements, and takt time. Use a table.",
            validation_hint="Are ALL stations listed? Are precision and takt time specific numbers? Are units consistent?",
            rules=[
                "Table must contain at least 5 inspection stations with specific names",
                "Precision must be specified in mm or μm, not vague terms like 'high'",
                "Takt time must be in seconds or pcs/min with specific numbers",
            ]
        ),
        # M1: Hardware selection (depends on M0)
        Milestone(
            name="Hardware",
            description="Based on the Requirements output, recommend specific camera models, lenses, and light sources for each station. Include: model numbers, key parameters, selection rationale, per-station cost estimate.",
            validation_hint="Are camera models real (not made up)? Do parameters match Requirements? Is there cost analysis?",
            depends_on=[0],
            use_powerful_model=True,
            rules=[
                "Camera model numbers must be verifiable real products",
                "Sensor resolution must match the precision requirements from M0",
                "Per-station cost must be an estimated RMB range",
            ]
        ),
        # M2: Software architecture (depends on M0)
        Milestone(
            name="Architecture",
            description="Design the inspection software architecture. Include: image acquisition, algorithm pipeline, result judgment, data management. Describe module interfaces and data flow. Use ASCII art for the architecture diagram.",
            validation_hint="Is the architecture complete? Clear data flow? Extensibility considered?",
            depends_on=[0],
            rules=[
                "Each module must have defined input/output interfaces",
                "Data flow must show how images travel from camera to storage",
                "Must mention how new inspection algorithms can be added",
            ]
        ),
        # M3: Algorithm design (depends on M0)
        Milestone(
            name="Algorithms",
            description="For each defect type from Requirements, propose a specific algorithm (traditional CV or deep learning). Include: algorithm name, why this choice, expected accuracy (%), inference time (ms), training data requirements.",
            validation_hint="Is every defect covered? Are algorithm choices justified? Are accuracy and latency numbers reasonable?",
            depends_on=[0],
            rules=[
                "Each defect type must have at least one algorithm assigned",
                "Deep learning choices must specify model architecture (e.g. ResNet-50, YOLOv8-nano)",
                "Expected accuracy must be a numeric percentage, not 'high' or 'good'",
                "Inference time must be in ms, consistent with takt time from M0",
            ]
        ),
        # M4: Implementation plan (depends on M1, M2, M3)
        Milestone(
            name="Implementation",
            description="Create a 3-phase implementation plan integrating Hardware, Architecture, and Algorithm outputs. Each phase: timeline (weeks), deliverables, acceptance criteria. List 5+ risks with mitigation strategies.",
            validation_hint="Are timelines realistic? Do they account for hardware procurement? Are risks specific and mitigations actionable?",
            depends_on=[1, 2, 3],
            use_powerful_model=True,
            rules=[
                "Phase timeline must account for hardware procurement lead time",
                "Each phase needs concrete deliverables, not abstract goals",
                "Risks must include technical, schedule, and supply-chain categories",
            ]
        ),
    ]

    return task, milestones


TAGS = {
    "worker_start": "[WORKER]",
    "worker_done": "  [OK]",
    "guard_failed": "  [GUARD]",
    "critic_done": "  [CRITIC]",
    "milestone_passed": "[PASS]",
    "milestone_failed": "[FAIL]",
    "abort": "[ABORT]",
    "checkpoint_restored": "[RESUME]",
    "task_queued": "[QUEUE]",
}


def console_callback(event: str, data: dict):
    tag = TAGS.get(event, "-")
    ts = datetime.now().strftime("%H:%M:%S")

    if event == "worker_start":
        tier = data.get("tier", "")
        print(f"\n{tag} [{ts}] {data['milestone']} (attempt {data['attempt']}, {tier})")
    elif event == "worker_done":
        cost = data.get("cost", 0)
        tokens = data.get("tokens", 0)
        print(f"  [OK] [{ts}] {data['milestone']} — {tokens} tok, ${cost:.4f}")
    elif event == "guard_failed":
        print(f"  [GUARD] {data['reason']}")
    elif event == "critic_done":
        status = "PASS" if data["passed"] else f"FAIL({data['score']}/100)"
        print(f"  [CRITIC] {status}")
        for i in data.get("issues", [])[:3]:
            print(f"      ! {i}")
    elif event == "milestone_passed":
        cost = data.get("cost", 0)
        print(f"{tag} [{ts}] {data['name']} | score={data['score']} retries={data['retries']} | ${cost:.4f}")
    elif event == "milestone_failed":
        print(f"{tag} [{ts}] {data['name']} FAILED | best={data['score']}")
    elif event == "abort":
        print(f"{tag} [{ts}] Abort: {data['reason']}")
    elif event == "task_queued":
        print(f"{tag} [{ts}] {data['milestone']} queued (parallel: {data.get('parallel', 0)})")
    elif event == "checkpoint_restored":
        print(f"{tag} [{ts}] Resumed: {data['completed']}/{data['total']} done")


def print_summary(results: list[MilestoneResult], state, started_at: str, is_dag: bool):
    print("\n" + "=" * 60)
    print("  Task Report")
    print("=" * 60)

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]

    for r in results:
        icon = "+" if r.passed else "x"
        tier_tag = "[POWERFUL]" if r.milestone.use_powerful_model else "[cheap]"
        print(f"\n  [{icon}] {r.milestone.name} {tier_tag}")
        print(f"    score: {r.score}/100 | retries: {r.retries} | duration: {r.duration_seconds:.0f}s")
        print(f"    tokens: {r.input_tokens + r.output_tokens} | cost: ${r.cost:.4f}")
        for issue in r.issues[:3]:
            print(f"    · {issue}")

    print(f"\n  Total: {len(results)} milestones, {len(passed)} passed, {len(failed)} failed")
    print(f"  Mode: {'DAG parallel' if is_dag else 'sequential'}")
    if state:
        print(f"  Total tokens: {state.total_tokens} | Total cost: ${state.total_cost:.4f}")
    total_duration = sum(r.duration_seconds for r in results)
    print(f"  Total duration: {total_duration:.0f}s")

    out_path = f"agent_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Agent Task Report\n\n**Task**: {results[0].milestone.description[:100] if results else 'N/A'}...\n\n")
        f.write(f"**Mode**: {'DAG' if is_dag else 'sequential'}\n\n")
        if state:
            f.write(f"**Tokens**: {state.total_tokens} | **Cost**: ${state.total_cost:.4f}\n\n")
        f.write(f"**Passed**: {len(passed)}/{len(results)}\n\n---\n\n")
        for r in results:
            f.write(f"## {r.milestone.name} (score: {r.score}/100, retries: {r.retries}, ${r.cost:.4f})\n\n{r.output}\n\n---\n\n")
    print(f"\n  Full output saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Autonomous Agent — Worker → Guard → Critic pipeline")
    parser.add_argument("--task", type=str, help="Custom task description")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable checkpoint")
    parser.add_argument("--dag", action="store_true", help="Use DAG parallel execution")
    parser.add_argument("--parallel", type=int, default=3, help="Max parallel milestones (DAG only)")
    parser.add_argument("--supervise", type=str, default=None,
                        help="Supervise an external agent. Format: cli:COMMAND, api:URL, or py:MODULE.FN")
    args = parser.parse_args()

    cfg = Config.from_env()
    if not cfg.cheap_model.api_key:
        print("Error: Set LLM_API_KEY environment variable")
        sys.exit(1)

    cfg.max_parallel_milestones = args.parallel

    # ── Setup Worker (supervised agent) ──
    if args.supervise:
        worker = _create_supervised_worker(args.supervise, cfg)
        worker_factory = None
        print(f"Supervising external agent: {type(worker).__name__}")
    else:
        worker = None
        def worker_factory(use_powerful: bool = False):
            tier_client, _ = create_clients(cfg, use_powerful=use_powerful)
            return LLMWorker(tier_client)

    def critic_factory(use_powerful: bool = False):
        _, tier_client = create_clients(cfg, use_powerful=use_powerful)
        return CriticAgent(tier_client)

    supervisor = Supervisor(cfg, worker=worker, critic_factory=critic_factory, worker_factory=worker_factory)
    supervisor.on_event(console_callback)

    if args.task:
        task = args.task
        milestones = [Milestone(name="Task", description=args.task, validation_hint="Check output is complete, accurate, and specific")]
    else:
        task, milestones = build_demo_task()

    use_dag = args.dag and len(milestones) > 1
    print(f"Task: {task}")
    print(f"Milestones: {len(milestones)} | Mode: {'DAG (max {0} parallel)'.format(args.parallel) if use_dag else 'sequential'}")
    print(f"Critic temp: {cfg.critic_temperature} | Max retries: {cfg.max_retries_per_milestone}")
    if use_dag:
        # Show DAG structure
        for i, ms in enumerate(milestones):
            deps = [milestones[d].name for d in ms.depends_on] if ms.depends_on else ["none"]
            print(f"  [{i}] {ms.name} <- {', '.join(deps)}")

    t0 = time.time()
    results = supervisor.run(task, milestones,
                             resume_from_checkpoint=not args.no_checkpoint,
                             use_dag=use_dag)
    elapsed = time.time() - t0

    print_summary(results, supervisor.state, datetime.now().isoformat(), use_dag)

    if elapsed > 60:
        print(f"\n  Total runtime: {elapsed / 60:.1f} minutes")


def _create_supervised_worker(spec: str, cfg: Config):
    """Parse --supervise argument and create the appropriate worker.

    Formats:
      cli:python my_agent.py --task "{task}"
      api:http://localhost:8000/execute
      py:mymodule.my_function
    """
    if spec.startswith("cli:"):
        cmd = spec[4:]
        return CLIWorker(command_template=cmd)

    elif spec.startswith("api:"):
        url = spec[4:]
        return APIWorker(endpoint=url)

    elif spec.startswith("py:"):
        import importlib
        fn_path = spec[3:]
        module_name, fn_name = fn_path.rsplit(".", 1)
        mod = importlib.import_module(module_name)
        fn = getattr(mod, fn_name)
        return PythonWorker(fn=fn)

    else:
        raise ValueError(f"Unknown supervise format: {spec}. Use cli:..., api:..., or py:...")


if __name__ == "__main__":
    main()
