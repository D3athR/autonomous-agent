#!/usr/bin/env python3
"""
自主 Agent 系统 — 双监督 + 检查点 + 熔断
Worker -> Guard -> Critic 流水线，可连续运行整晚

用法:
    python main.py                    # 运行内置示例任务
    python main.py --task "写一篇..."  # 自定义任务
    python main.py --resume           # 恢复上次检查点
"""

import argparse
import sys
import time
from datetime import datetime

# Windows UTF-8 编码修复
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config import Config
from llm_client import create_clients
from worker import WorkerAgent
from critic import CriticAgent
from supervisor import Supervisor, Milestone


def build_demo_task():
    """内置示例：写一篇技术方案"""
    task = "为一家电池制造工厂设计一套 AI 视觉检测系统的技术方案"

    milestones = [
        Milestone(
            name="需求分析",
            description="分析扣式电池产线的视觉检测需求：列出所有需要检测的工序（至少5个），每个工序的缺陷类型、检测精度要求、节拍要求。用表格呈现。",
            validation_hint="表格是否包含了所有工序？精度和节拍数据是否具体？",
        ),
        Milestone(
            name="硬件选型",
            description="基于上一阶段的需求，推荐相机、镜头、光源的具体型号和参数。说明每个工位为什么选这个配置。",
            validation_hint="硬件型号是否具体？参数是否匹配需求？是否有成本考量？",
        ),
        Milestone(
            name="软件架构",
            description="设计检测软件的整体架构：包括图像采集模块、算法模块、结果判定模块、数据管理模块。画出模块间数据流。",
            validation_hint="架构是否完整？数据流是否清晰？是否考虑了可扩展性？",
        ),
        Milestone(
            name="算法设计",
            description="针对第1阶段列出的每种缺陷类型，匹配具体的检测算法（传统CV/深度学习），说明选择理由和预期准确率。",
            validation_hint="每种缺陷是否都有对应算法？选择理由是否充分？准确率预期是否合理？",
        ),
        Milestone(
            name="实施计划与风险",
            description="制定分3期的实施计划，每期包含时间节点、交付物、验收标准。列出至少5个潜在风险及应对措施。",
            validation_hint="时间节点是否合理？风险是否全面？应对措施是否具体？",
        ),
    ]

    return task, milestones


TAGS = {
    "worker_start": "[WORKER]",
    "worker_done": "  [OK]",
    "guard_failed": "  [GUARD FAIL]",
    "critic_start": "  [CRITIC]",
    "critic_done": "  [SCORE]",
    "milestone_passed": "[PASS]",
    "milestone_failed": "[FAIL]",
    "abort": "[ABORT]",
    "checkpoint_restored": "[RESUME]",
}


def console_callback(event: str, data: dict):
    tag = TAGS.get(event, "-")
    ts = datetime.now().strftime("%H:%M:%S")

    if event == "worker_start":
        print(f"\n{tag} [{ts}] {data['milestone']} -- attempt {data['attempt']}")
    elif event == "worker_done":
        pass
    elif event == "guard_failed":
        print(f"{tag} [{ts}] Guard: {data['reason']}")
    elif event == "critic_done":
        status = "PASS" if data["passed"] else f"FAIL ({data['score']}/100)"
        print(f"{tag} [{ts}] Critic: {status}")
        if data["issues"]:
            for issue in data["issues"][:3]:
                print(f"      ! {issue}")
    elif event == "milestone_passed":
        print(f"{tag} [{ts}] {data['name']} done | score={data['score']} retries={data['retries']}")
    elif event == "milestone_failed":
        print(f"{tag} [{ts}] {data['name']} FAILED | best={data['score']}")
        print(f"      issues: {data['issues']}")
    elif event == "abort":
        print(f"{tag} [{ts}] Abort: {data['reason']}")
    elif event == "checkpoint_restored":
        print(f"{tag} [{ts}] Resumed: {data['completed']} milestones done, starting at #{data['milestone']}")


def print_summary(results, started_at: str):
    print("\n" + "=" * 60)
    print("  任务报告")
    print("=" * 60)

    passed = [r for r in results if r.passed]
    failed = [r for r in results if not r.passed]

    for r in results:
        icon = "+" if r.passed else "x"
        print(f"\n  [{icon}] {r.milestone.name}")
        print(f"    score: {r.score}/100 | retries: {r.retries} | duration: {r.duration_seconds:.0f}s")
        if r.issues:
            for issue in r.issues[:3]:
                print(f"    · {issue}")

    print(f"\n  Total: {len(results)} milestones, {len(passed)} passed, {len(failed)} failed")
    total_duration = sum(r.duration_seconds for r in results)
    print(f"  Duration: {total_duration:.0f}s | Started: {started_at}")

    # 输出最终结果到文件
    out_path = f"agent_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# 自主 Agent 任务报告\n\n")
        f.write(f"**任务**: {results[0].milestone.description[:100] if results else 'N/A'}...\n\n")
        f.write(f"**时间**: {started_at}\n\n")
        f.write(f"**通过**: {len(passed)}/{len(results)}\n\n")
        f.write("---\n\n")
        for r in results:
            f.write(f"## {r.milestone.name} (评分: {r.score}/100)\n\n")
            f.write(r.output)
            f.write("\n\n---\n\n")
    print(f"\n  Full output saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Autonomous Agent - Worker -> Guard -> Critic pipeline")
    parser.add_argument("--task", type=str, help="自定义任务描述")
    parser.add_argument("--resume", action="store_true", help="从检查点恢复")
    parser.add_argument("--no-checkpoint", action="store_true", help="不使用检查点")
    args = parser.parse_args()

    # 配置
    cfg = Config.from_env()
    if not cfg.llm_api_key:
        print("错误: 请设置 LLM_API_KEY 环境变量")
        print("  set LLM_API_KEY=sk-xxx   (Windows cmd)")
        print("  $env:LLM_API_KEY='sk-xxx' (PowerShell)")
        sys.exit(1)

    # 初始化
    worker_client, critic_client = create_clients(cfg)
    worker = WorkerAgent(worker_client)
    critic = CriticAgent(critic_client)
    supervisor = Supervisor(cfg, worker, critic)
    supervisor.on_event(console_callback)

    if args.task:
        # 简化的单里程碑模式
        task = args.task
        milestones = [
            Milestone(name="任务执行", description=args.task,
                      validation_hint="检查输出是否完整、准确、具体")
        ]
    else:
        task, milestones = build_demo_task()

    print(f"任务: {task}")
    print(f"里程碑: {len(milestones)} 个")
    print(f"Worker 温度: {cfg.worker_temperature} | Critic 温度: {cfg.critic_temperature}")
    print(f"最大重试: {cfg.max_retries_per_milestone}次/里程碑 | 总迭代上限: {cfg.max_total_iterations}")

    t0 = time.time()
    results = supervisor.run(task, milestones, resume_from_checkpoint=not args.no_checkpoint)
    elapsed = time.time() - t0

    print_summary(results, datetime.now().isoformat())

    if elapsed > 60:
        print(f"\n  Total runtime: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
