"""FastAPI server serving the Interactive Benchmark Explorer (docs/index.html) and live Groq topology evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from collab_eval.dataset_builder import generate_fixed_60_tasks
from collab_eval.models import BenchmarkTask, LiveCompareRequest, TopologyId
from collab_eval.topologies import TopologyEvaluator

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
RESULTS_DIR = ROOT / "results"

app = FastAPI(
    title="Multi-Agent Collaboration Eval Harness & Trajectory Explorer",
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse)
def serve_explorer() -> FileResponse:
    return FileResponse(DOCS_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "multi-agent-collab-eval",
        "live_groq_configured": bool(os.getenv("GROQ_API_KEY")),
    }


@app.get("/api/summary")
def get_summary() -> dict:
    summary_file = RESULTS_DIR / "summary_metrics.json"
    samples_file = RESULTS_DIR / "featured_trajectories.json"
    return {
        "summary": json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else [],
        "trajectories": json.loads(samples_file.read_text(encoding="utf-8")) if samples_file.exists() else [],
    }


@app.post("/api/evaluate")
def evaluate_single_task(req: LiveCompareRequest) -> dict:
    # Match default code task spec if merge_sla_windows is in prompt, else pick first task of requested domain
    tasks = generate_fixed_60_tasks()
    matched: BenchmarkTask | None = None
    if "merge_sla_windows" in req.prompt:
        matched = next(t for t in tasks if t.task_id == "CODE-01")
    else:
        matched = next(t for t in tasks if t.domain == req.domain)

    custom_task = matched.model_copy(update={"prompt": req.prompt})
    evaluator = TopologyEvaluator(use_live_groq=req.use_live_groq)
    topologies: list[TopologyId] = [
        "single_20b",
        "single_120b",
        "peer_debate_2x20b",
        "proposer_verifier_20b",
    ]
    outcomes = [evaluator.evaluate_task(custom_task, topo).model_dump(mode="json") for topo in topologies]
    return {"task_id": custom_task.task_id, "domain": custom_task.domain, "outcomes": outcomes}
