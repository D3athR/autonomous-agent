# Autonomous Agent with Self-Supervision

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Worker → Guard → Critic pipeline. Run LLM agents unattended through the night.**

An autonomous agent system that uses a dual-agent supervision mechanism to execute complex multi-step tasks without human intervention. The Worker does the work, the Guard catches low-level failures (zero-cost), and the Critic — an independent LLM with a different temperature and personality — evaluates quality and issues revision instructions.

## Why

Standard LLM agent loops suffer from **drift**: an agent that starts making mistakes will keep making mistakes because it's grading its own homework. This system solves that by:

| Layer | Mechanism | Cost |
|-------|-----------|------|
| **Worker** | Executes the task (low temp, focused) | 1 LLM call |
| **Guard** | Hard constraints: repetition detection, dead-loop prevention, code safety checks | **Zero** |
| **Critic** | Independent evaluator (higher temp, deliberately skeptical prompt) | 1 LLM call |

## Architecture

```
User Task → Supervisor
              │
              ├─ For each milestone:
              │   1. Worker executes
              │   2. Guard checks (output length, repetition, JSON validity)
              │   3. Critic scores (0-100, >=75 = pass)
              │   4. If fail → retry with revision instruction
              │   5. If pass → checkpoint saved, next milestone
              │
              └─ Final report with all outputs
```

## Quick Start

```bash
pip install -r requirements.txt

# Set your API key
export LLM_API_KEY=sk-your-key

# Run built-in demo task
python main.py

# Run custom task
python main.py --task "Write a technical report on..."

# Resume from last checkpoint
python main.py --resume
```

## Real-World Performance

Tested on a 5-milestone industrial vision database design task:

| Milestone | Attempts | Score |
|-----------|----------|-------|
| Database Schema | 2 | 80/100 |
| Data Flow Design | 4 | 85/100 |
| Storage Strategy | 2 | 82/100 |
| Query Optimization | 2 | 85/100 |
| HA & Scaling | 2 | 85/100 |

**All 5 milestones passed. Total: 12 LLM calls, 6 minutes. Critic found 19 specific, actionable issues.**

## Structure

```
autonomous-agent/
├── main.py          # Entry point, CLI, demo task
├── supervisor.py    # Orchestrator (rule-based, not LLM)
├── worker.py        # Task executor agent
├── critic.py        # Independent evaluator agent
├── guard.py         # Zero-cost hard constraints
├── config.py        # Configuration
├── llm_client.py    # Shared LLM client
└── .checkpoints/    # Crash recovery checkpoints
```
