# Multi-Agent Collaboration Eval Harness & Failure Taxonomy

![Tests Passing](https://img.shields.io/badge/Tests-6%2F6%20Passing-10B981)
![Evaluated Runs](https://img.shields.io/badge/Benchmark-240%20Graded%20Runs-2563EB)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI + Static Explorer](https://img.shields.io/badge/Explorer-GitHub%20Pages%20%2B%20FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-slate)

Reproducible **empirical evaluation harness, failure-mode taxonomy, and trajectory explorer** comparing single-agent and multi-agent LLM collaboration topologies across **60 fixed tasks** (`benchmarks/tasks_v1.jsonl` — 240 total graded runs). Quantifies **when multi-agent collaboration beats single-agent inference** and **when unmoderated peer debate degrades accuracy or wastes 3x tokens via sycophancy flips and disagreement deadlocks**.

![Multi-Agent Collaboration Eval Explorer](results/explorer_ui_preview.png)

## Core Research Question & Findings

Most multi-agent demos assume adding more debating agents monotonically improves accuracy. Evaluating four distinct topologies against **deterministic domain verifiers** (numeric tolerance checks, isolated Python unit-test execution with boundary cases, and multi-tenant SQL AST/clause invariants) exposes a sharp split:

1. **Unmoderated Symmetric Peer Debate (`2x 20B`) Wastes 3x Tokens for Zero Net Lift (`56.7%` vs. `56.7%`)**: While peer critique recovers several initial code and SQL omissions, confident incorrect critiques induce **`8` `sycophancy_flip` regressions** (flipping a passing Draft A into a failing final answer) plus **`1` `disagreement_deadlock`**—burning `1,487` avg tokens (`$0.149 / 1K` tasks) with no net `Pass@1` gain over a single `20B` call (`493` tok, `$0.049 / 1K`).
2. **Asymmetric `20B Proposer + Deterministic Verifier` Reaches `98.3%` at `5.3x` Lower Cost than `120B` Frontier**: Pairing a fast `20B` proposer with a zero-token deterministic verifier (`collab_eval/verifiers.py`) exits immediately when Attempt 1 passes (preventing sycophancy flips and saving debate tokens) and supplies exact assertion/clause diagnostics when Attempt 1 fails (`$0.073 / 1K` vs. `$0.384 / 1K` for `120B` single-pass).
3. **Architectural Boundary Condition**: The asymmetric verifier topology dominates *only* on tasks with programmatic verification signals (unit tests, compilers, schema/SQL invariants, arithmetic constraints); on open-ended synthesis without deterministic verifiers, `120B` single-pass remains the stronger baseline.

## Empirical Ablation & Failure Taxonomy Proofs

### 1. Pass@1 Accuracy & Cost-per-1,000-Tasks Pareto Frontier

![Topology Ablation & Cost Pareto Frontier](results/topology_ablation.png)

| Topology | Overall Pass@1 (n=60) | Math / Logic (n=20) | Code + Edge Cases (n=20) | Policy / SQL Audit (n=20) | Avg Tokens | Cost / 1K Tasks | p95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single-Agent (`gpt-oss-20b`)** | 56.7% | 55.0% | 65.0% | 50.0% | 493 | $0.049 | **210.2 ms** |
| **Symmetric Peer Debate (`2x 20B`)** | 56.7% | 50.0% | 65.0% | 55.0% | 1,487 | $0.149 | 581.0 ms |
| **Frontier Single (`gpt-oss-120b`)** | 93.3% | 90.0% | 95.0% | **95.0%** | 641 | $0.384 | 756.5 ms |
| **20B Proposer + Det. Verifier** | **98.3%** | **100.0%** | **100.0%** | **95.0%** | 726 | **$0.073 (5.3x cheaper vs. 120B)** | 419.2 ms |

### 2. Failure Mode Taxonomy Across 240 Graded Trajectories

Every failed run in `results/runs_ledger.csv` is classified into one of five mutually exclusive failure categories (`arithmetic_drift`, `edge_case_regression`, `schema_or_clause_violation`, `sycophancy_flip`, `disagreement_deadlock`):

![Empirical Failure Mode Taxonomy](results/failure_taxonomy.png)

*(Note: Default metrics in `results/` are produced by the deterministic reproducible trajectory harness `python eval/run_benchmark.py` graded directly through `collab_eval/verifiers.py`. Pass `--live-groq` with `GROQ_API_KEY` to benchmark live Groq endpoints.)*

## Evaluation Architecture

```mermaid
flowchart TB
    A["benchmarks/tasks_v1.jsonl (60 Tasks: Math, Python Code, Multi-Tenant SQL)"] --> B["TopologyEvaluator"]
    B --> T1["1. Single-Agent 20B (1 Turn)"]
    B --> T2["2. Symmetric Peer Debate 2x20B (Proposer -> Peer Critic -> Arbiter)"]
    B --> T3["3. Frontier Single 120B (1 Turn)"]
    B --> T4["4. 20B Proposer -> Deterministic Verifier -> Conditional Repair"]
    T1 & T2 & T3 & T4 --> V{"Deterministic Verifiers (collab_eval/verifiers.py)"}
    V --> L["results/runs_ledger.csv + Failure Taxonomy + docs/index.html Explorer"]
```

## Repository Structure

```text
multi-agent-collab-eval/
├── benchmarks/
│   └── tasks_v1.jsonl               # 60 fixed tasks with ground-truth unit tests & invariants
├── collab_eval/
│   ├── dataset_builder.py           # Deterministic 60-task generator across 3 technical domains
│   ├── models.py                    # Pydantic v2 task, turn, topology & failure taxonomy schemas
│   ├── server.py                    # FastAPI live evaluation API & Trajectory Explorer server
│   ├── topologies.py                # 4 single/multi-agent runners (live Groq + reproducible fixtures)
│   └── verifiers.py                 # Numeric tolerance, isolated Python exec & SQL clause verifiers
├── docs/
│   └── index.html                   # Zero-backend interactive Trajectory Explorer (GitHub Pages ready)
├── eval/
│   └── run_benchmark.py             # 240-run harness, CSV ledger & matplotlib proof chart builder
├── results/
│   ├── explorer_ui_preview.png      # Rendered Trajectory Explorer UI snapshot
│   ├── topology_ablation.png        # Pass@1 & Cost/1K Pareto frontier chart
│   ├── failure_taxonomy.png         # 5-category failure taxonomy stacked chart
│   ├── runs_ledger.csv              # Complete 240-row per-task graded run ledger
│   ├── summary_metrics.json         # Aggregated topology metrics
│   └── featured_trajectories.json   # Side-by-side debate vs. verifier transcripts
├── tests/
│   └── test_collab_eval.py          # 6 unit & FastAPI integration tests
├── Dockerfile                       # Containerized live Explorer (port 7860 / HF Spaces ready)
└── requirements.txt                 # Runtime & plotting dependencies
```

## Quick Start

### 1. Setup Environment

```bash
git clone https://github.com/23f3000375/multi-agent-collab-eval.git
cd multi-agent-collab-eval
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Unit Tests & Reproduce the 240-Run Benchmark ($0 API Spend)

```bash
python -m unittest discover -s tests -v
python eval/run_benchmark.py
```

### 3. Run Against Live Groq Endpoints & Launch Explorer

```bash
# Optional: benchmark live openai/gpt-oss-20b & openai/gpt-oss-120b on Groq
python eval/run_benchmark.py --live-groq

# Launch interactive Explorer & /api/evaluate endpoint
uvicorn collab_eval.server:app --reload --port 7860
```

You can also deploy the pre-hydrated static explorer directly via **GitHub Pages** (**Settings → Pages → Branch: `main` / `/docs`**) with zero backend hosting cost.

## License

Released under the [MIT License](LICENSE).
