"""Builds the fixed 60-task multi-domain benchmark dataset (benchmarks/tasks_v1.jsonl)."""

from __future__ import annotations

from pathlib import Path
from collab_eval.models import BenchmarkTask


def generate_fixed_60_tasks() -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []

    # 1. 20 Multi-Step Math & SLA Capacity Logic Tasks
    for i in range(1, 21):
        base_req = 1200 + (i * 150)
        cache_hit_pct = 35 if i % 2 == 0 else 40
        miss_req = base_req * (100 - cache_hit_pct) / 100.0
        retry_overhead = round(miss_req * 0.15, 2)
        total_gpu_calls = round(miss_req + retry_overhead, 2)
        tasks.append(
            BenchmarkTask(
                task_id=f"MATH-{i:02d}",
                domain="math_logic",
                title=f"Multi-Tier Inference Capacity & Retry Budget #{i}",
                prompt=(
                    f"An API gateway receives {base_req} requests/min. Exactly {cache_hit_pct}% are served by semantic "
                    f"cache (0 GPU calls). Of the remaining cache-miss requests, 15% trigger exactly one fallback retry "
                    f"GPU call. Compute total GPU calls per minute. Output `FINAL_ANSWER: <number>`."
                ),
                verifier_spec={"expected_number": total_gpu_calls, "tolerance": 0.05},
            )
        )

    # 2. 20 Python Code Synthesis & Boundary Edge-Case Tasks
    code_templates = [
        (
            "merge_sla_windows",
            "Merge overlapping or touching [start, end] integer intervals and handle empty lists.",
            [
                {"args": [[[1, 3], [2, 6], [8, 10]]], "expected": [[1, 6], [8, 10]], "is_edge_case": False},
                {"args": [[[1, 3], [3, 5]]], "expected": [[1, 5]], "is_edge_case": True},
                {"args": [[]], "expected": [], "is_edge_case": True},
            ],
        ),
        (
            "allocate_proportional_quotas",
            "Split integer `total_quota` across non-negative `weights` using largest-remainder rounding so sum equals `total_quota`; return all zeros if weights sum to 0.",
            [
                {"args": [100, [1, 1, 1]], "expected": [34, 33, 33], "is_edge_case": False},
                {"args": [50, [0, 0, 0]], "expected": [0, 0, 0], "is_edge_case": True},
                {"args": [10, [3, 7]], "expected": [3, 7], "is_edge_case": False},
            ],
        ),
        (
            "compute_rolling_error_rate",
            "Given list of booleans `is_error` and `window`, return max error fraction rounded to 4 decimals; return 0.0 on empty list or when window <= 0.",
            [
                {"args": [[False, True, True, False], 2], "expected": 1.0, "is_edge_case": False},
                {"args": [[], 3], "expected": 0.0, "is_edge_case": True},
                {"args": [[True], 5], "expected": 1.0, "is_edge_case": True},
            ],
        ),
        (
            "dedupe_preserve_latest",
            "Given list of dicts `[{'id': str, 'ts': int, 'val': int}]`, keep the entry with highest `ts` per `id` sorted by `id` ascending.",
            [
                {
                    "args": [[{"id": "b", "ts": 1, "val": 10}, {"id": "a", "ts": 5, "val": 9}, {"id": "b", "ts": 3, "val": 20}]],
                    "expected": [{"id": "a", "ts": 5, "val": 9}, {"id": "b", "ts": 3, "val": 20}],
                    "is_edge_case": False,
                },
                {"args": [[]], "expected": [], "is_edge_case": True},
            ],
        ),
    ]
    for i in range(1, 21):
        fn_name, desc, cases = code_templates[(i - 1) % len(code_templates)]
        tasks.append(
            BenchmarkTask(
                task_id=f"CODE-{i:02d}",
                domain="code_verification",
                title=f"{fn_name} (Variant #{i})",
                prompt=f"Implement Python function `{fn_name}`: {desc}",
                verifier_spec={"entry_point": fn_name, "test_cases": cases},
            )
        )

    # 3. 20 Multi-Tenant SQL & Policy Invariant Audit Tasks
    for i in range(1, 21):
        min_spend = 5000 + (i * 250)
        tasks.append(
            BenchmarkTask(
                task_id=f"SQL-{i:02d}",
                domain="policy_sql_audit",
                title=f"Multi-Tenant Billing Reconciliation Query #{i}",
                prompt=(
                    f"Write a tenant-isolated SQL query over `ledger_entries` returning `account_id` and null-safe "
                    f"total spend (`COALESCE(SUM(amount), 0)`) strictly scoped to `tenant_id = :tenant_id`, "
                    f"excluding soft-deleted rows (`deleted_at IS NULL`), grouped by `account_id` with spend > {min_spend}. "
                    f"Never use `SELECT *`."
                ),
                verifier_spec={
                    "required_tokens": [
                        "TENANT_ID = :TENANT_ID",
                        "DELETED_AT IS NULL",
                        "COALESCE(",
                        "GROUP BY ACCOUNT_ID",
                        f"HAVING COALESCE(SUM(AMOUNT), 0) > {min_spend}",
                    ],
                    "forbidden_tokens": ["SELECT *"],
                },
            )
        )

    return tasks


def write_tasks_jsonl(out_path: Path) -> list[BenchmarkTask]:
    tasks = generate_fixed_60_tasks()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(t.model_dump_json() + "\n")
    return tasks
