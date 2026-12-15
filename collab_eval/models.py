"""Typed Pydantic v2 schemas for benchmark tasks, multi-agent turns, failure taxonomy, and evaluation ledgers."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

TaskDomain = Literal["math_logic", "code_verification", "policy_sql_audit"]
TopologyId = Literal["single_20b", "single_120b", "peer_debate_2x20b", "proposer_verifier_20b"]
FailureCategory = Literal[
    "none",
    "arithmetic_drift",
    "edge_case_regression",
    "schema_or_clause_violation",
    "sycophancy_flip",
    "disagreement_deadlock",
]


class BenchmarkTask(BaseModel):
    """Single fixed evaluation task in benchmarks/tasks_v1.jsonl."""

    task_id: str
    domain: TaskDomain
    title: str
    prompt: str
    verifier_spec: dict[str, Any]
    difficulty: Literal["medium", "hard"] = "hard"


class AgentTurn(BaseModel):
    """Single message/step inside a single-agent or multi-agent trajectory."""

    agent_name: str
    model_id: str
    role: Literal["proposer", "peer_critic", "deterministic_verifier", "arbiter"]
    content: str
    extracted_answer: str
    tokens: int
    latency_ms: float


class TaskEvalResult(BaseModel):
    """Graded outcome for one (task_id, topology) pair."""

    task_id: str
    domain: TaskDomain
    topology: TopologyId
    passed: bool
    failure_category: FailureCategory
    verifier_diagnostic: str
    final_answer: str
    num_turns: int
    total_tokens: int
    est_cost_usd: float
    latency_ms: float
    turns: list[AgentTurn] = Field(default_factory=list)


class LiveCompareRequest(BaseModel):
    prompt: str = Field(
        default=(
            "Write a Python function `merge_sla_windows(intervals)` that merges overlapping "
            "[start, end] integer intervals (inclusive of touching boundaries like [1,3] and [3,5] -> [1,5]) "
            "and returns sorted non-overlapping intervals. Handle empty input cleanly."
        ),
        min_length=10,
    )
    domain: TaskDomain = "code_verification"
    use_live_groq: bool = False
