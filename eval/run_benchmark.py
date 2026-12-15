"""
End-to-end 60-task x 4-topology = 240-run evaluation harness.
Generates:
- benchmarks/tasks_v1.jsonl
- results/runs_ledger.csv
- results/summary_metrics.json
- results/featured_trajectories.json
- results/topology_ablation.png
- results/failure_taxonomy.png
- docs/index.html (Interactive GitHub Pages & FastAPI Trajectory Explorer hydrated with real metrics)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collab_eval.dataset_builder import write_tasks_jsonl
from collab_eval.models import TaskEvalResult, TopologyId
from collab_eval.topologies import TopologyEvaluator

TOPOLOGY_LABELS: dict[TopologyId, str] = {
    "single_20b": "Single-Agent (20B)",
    "peer_debate_2x20b": "Symmetric Debate (2x20B)",
    "single_120b": "Frontier Single (120B)",
    "proposer_verifier_20b": "20B + Det. Verifier",
}

FAILURE_KEYS = [
    "arithmetic_drift",
    "edge_case_regression",
    "schema_or_clause_violation",
    "sycophancy_flip",
    "disagreement_deadlock",
]


def aggregate_topology(topo: TopologyId, rows: list[TaskEvalResult]) -> dict:
    n = len(rows)
    passed = sum(1 for r in rows if r.passed)
    by_domain = {}
    for dom in ("math_logic", "code_verification", "policy_sql_audit"):
        d_rows = [r for r in rows if r.domain == dom]
        by_domain[dom] = round(100.0 * sum(1 for r in d_rows if r.passed) / max(len(d_rows), 1), 1)

    lats = sorted(r.latency_ms for r in rows)
    p50 = round(statistics.median(lats), 1)
    p95 = round(lats[min(int(0.95 * n), n - 1)], 1)
    avg_tok = round(sum(r.total_tokens for r in rows) / n)
    cost_per_1k = round(sum(r.est_cost_usd for r in rows) * (1000.0 / n), 3)

    failures = {k: sum(1 for r in rows if r.failure_category == k) for k in FAILURE_KEYS}

    return {
        "topology_id": topo,
        "label": TOPOLOGY_LABELS[topo],
        "tasks": n,
        "pass_at_1_pct": round(100.0 * passed / n, 1),
        "domain_pass_pct": by_domain,
        "avg_tokens": avg_tok,
        "cost_per_1k_usd": cost_per_1k,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "failures": failures,
        "total_failures": n - passed,
    }


def plot_topology_ablation(summaries: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    labels = [s["label"] for s in summaries]
    overall = [s["pass_at_1_pct"] for s in summaries]
    code_acc = [s["domain_pass_pct"]["code_verification"] for s in summaries]

    x = np.arange(len(labels))
    w = 0.35
    ax1.set_facecolor("#f8fafc")
    b1 = ax1.bar(x - w / 2, overall, width=w, color="#2563eb", edgecolor="#0f172a", linewidth=0.9, label="Overall Pass@1 (60 Tasks)")
    b2 = ax1.bar(x + w / 2, code_acc, width=w, color="#0d9488", edgecolor="#0f172a", linewidth=0.9, label="Code + Edge Cases (20 Tasks)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=7.9,
                fontweight="bold",
                color="#0f172a",
            )

    ax1.set_title("Pass@1 Accuracy Across Collaboration Topologies", fontsize=10.8, fontweight="bold", pad=10, color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, rotation=11, ha="right", color="#1e293b")
    ax1.set_ylabel("Verified Pass@1 (%)", fontsize=9.2, color="#334155")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: Cost ($ / 1K tasks) vs Overall Pass@1 Pareto scatter
    ax2.set_facecolor("#f8fafc")
    palette = ["#64748b", "#f59e0b", "#334155", "#10b981"]
    max_cost = max(s["cost_per_1k_usd"] for s in summaries)

    for s, col in zip(summaries, palette):
        cx = s["cost_per_1k_usd"]
        cy = s["pass_at_1_pct"]
        ax2.scatter(cx, cy, s=210, color=col, edgecolors="#0f172a", linewidth=1.2, zorder=4)

        offsets = {
            "single_20b": (4, 28, "left"),
            "peer_debate_2x20b": (12, -16, "left"),
            "single_120b": (-14, -12, "right"),
            "proposer_verifier_20b": (14, -4, "left"),
        }
        ox, oy, ha = offsets.get(s["topology_id"], (12, 0, "left"))
        ax2.annotate(
            f"{s['label']}\n{cy:.1f}% | ${cx:.2f}/1K ({s['avg_tokens']} tok)",
            (cx, cy),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="medium",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.96),
            zorder=5,
        )

    ax2.set_title("Accuracy vs. Cost / 1,000 Tasks Pareto Frontier", fontsize=10.8, fontweight="bold", pad=10, color="#0f172a")
    ax2.set_xlabel("Estimated Cost per 1,000 Tasks (USD) — Lower is Better", fontsize=9.0, color="#334155")
    ax2.set_ylabel("Overall Verified Pass@1 (%)", fontsize=9.2, color="#334155")
    ax2.set_xlim(0.0, max_cost + 0.11)
    ax2.set_ylim(46, 105)
    ax2.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(pad=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_failure_taxonomy(summaries: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.1), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    labels = [s["label"] for s in summaries]
    y = np.arange(len(labels))

    pretty_names = {
        "arithmetic_drift": "Arithmetic Drift",
        "edge_case_regression": "Code Edge-Case Regression",
        "schema_or_clause_violation": "SQL / Policy Invariant Omission",
        "sycophancy_flip": "Peer Sycophancy Flip (Right -> Wrong)",
        "disagreement_deadlock": "Debate Disagreement Deadlock",
    }
    colors = {
        "arithmetic_drift": "#3b82f6",
        "edge_case_regression": "#6366f1",
        "schema_or_clause_violation": "#94a3b8",
        "sycophancy_flip": "#ef4444",
        "disagreement_deadlock": "#f59e0b",
    }

    left = np.zeros(len(summaries))
    for fk in FAILURE_KEYS:
        vals = np.array([s["failures"][fk] for s in summaries], dtype=float)
        ax.barh(
            y,
            vals,
            left=left,
            height=0.52,
            label=pretty_names[fk],
            color=colors[fk],
            edgecolor="#0f172a",
            linewidth=0.8,
        )
        for idx, v in enumerate(vals):
            if v >= 2:
                ax.text(
                    left[idx] + v / 2.0,
                    idx,
                    f"{int(v)}",
                    va="center",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#ffffff",
                )
        left += vals

    for idx, tot in enumerate(left):
        ax.text(tot + 0.5, idx, f"{int(tot)} / 60 failed", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0f172a")

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color="#0f172a")
    ax.set_xlabel("Failed Tasks Count (out of 60 Fixed Benchmark Tasks)", fontsize=9.2, color="#334155")
    ax.set_xlim(0, max(left) + 7)
    ax.set_title("Empirical Failure Mode Taxonomy Across Single & Multi-Agent Topologies", fontsize=11.0, fontweight="bold", pad=11, color="#0f172a")
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#ffffff")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.tight_layout(pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def build_explorer_html(summaries: list[dict], featured: list[dict], out_html: Path) -> None:
    """Write self-contained docs/index.html for both GitHub Pages static hosting and FastAPI UI."""
    summary_json = json.dumps(summaries)
    featured_json = json.dumps(featured)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Multi-Agent Collaboration Eval Explorer</title>
  <style>
    :root {{
      --bg: #0b1120;
      --panel: #111827;
      --card: #0f172a;
      --border: #263346;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --teal: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 28px;
      background: #0f172a;
      border-bottom: 1px solid var(--border);
    }}
    header h1 {{ margin: 0; font-size: 1.12rem; }}
    header p {{ margin: 2px 0 0; font-size: 0.78rem; color: var(--muted); }}
    .badge {{
      font-size: 0.75rem;
      padding: 5px 12px;
      border-radius: 999px;
      background: rgba(16, 185, 129, 0.14);
      border: 1px solid var(--teal);
      color: #6ee7b7;
      font-weight: 600;
    }}
    main {{
      max-width: 1320px;
      margin: 18px auto;
      padding: 0 20px 32px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .panel h2 {{ margin: 0 0 12px; font-size: 0.96rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
    }}
    .kpi.winner {{ border-color: var(--teal); background: rgba(16, 185, 129, 0.07); }}
    .kpi.warn {{ border-color: var(--amber); }}
    .kpi-title {{ font-size: 0.78rem; color: var(--muted); font-weight: 600; }}
    .kpi-big {{ font-size: 1.45rem; font-weight: 800; margin: 4px 0; }}
    .kpi-sub {{ font-size: 0.75rem; color: #cbd5e1; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
    th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; background: var(--card); }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .tab-bar {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
    .tab-btn {{
      background: var(--card);
      color: #cbd5e1;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      font-size: 0.78rem;
      cursor: pointer;
    }}
    .tab-btn.active {{ border-color: var(--accent); background: rgba(59, 130, 246, 0.18); color: #93c5fd; }}
    .turn-card {{
      background: var(--card);
      border-left: 3px solid var(--accent);
      border-radius: 6px;
      padding: 9px 12px;
      margin-bottom: 8px;
      font-size: 0.79rem;
    }}
    .turn-card.fail {{ border-left-color: var(--red); }}
    .turn-card.pass {{ border-left-color: var(--teal); }}
    .turn-head {{ display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }}
    pre {{
      margin: 4px 0 0;
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.74rem;
      color: #cbd5e1;
    }}
    .tag-pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 99px;
      font-size: 0.71rem;
      font-weight: 700;
    }}
    .tag-pass {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }}
    .tag-fail {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Multi-Agent Collaboration Eval Explorer</h1>
      <p>60 Fixed Tasks (Math/Logic &bull; Python Boundary Code &bull; Multi-Tenant SQL) &times; 4 Topologies = 240 Verifier-Graded Runs</p>
    </div>
    <span class="badge">240 / 240 Runs Audited</span>
  </header>

  <main>
    <section class="panel">
      <h2>Topology Ablation Leaderboard (Empirical Pass@1 vs. Cost &amp; Tail Latency)</h2>
      <div class="kpi-grid" id="kpiGrid"></div>
    </section>

    <section class="panel">
      <h2>Domain Breakdown &amp; Failure Mode Taxonomy Count</h2>
      <table>
        <thead>
          <tr>
            <th>Topology</th>
            <th class="num">Overall Pass@1</th>
            <th class="num">Math/Logic</th>
            <th class="num">Code + Edge</th>
            <th class="num">Policy/SQL</th>
            <th class="num">Avg Tokens</th>
            <th class="num">$/1K Tasks</th>
            <th class="num">Sycophancy Flips</th>
            <th class="num">Deadlocks</th>
          </tr>
        </thead>
        <tbody id="leaderBody"></tbody>
      </table>
    </section>

    <section class="panel">
      <h2>Side-by-Side Trajectory Diff: Why Peer Debate Fails vs. Deterministic Verifier Wins</h2>
      <div class="tab-bar" id="taskTabs"></div>
      <p id="taskPrompt" style="font-size:0.83rem; color:#cbd5e1; margin:0 0 12px;"></p>
      <div class="split">
        <div>
          <h3 style="margin:0 0 8px; font-size:0.86rem; color:#fcd34d;">Unmoderated Symmetric Debate (2&times;20B)</h3>
          <div id="debateCol"></div>
        </div>
        <div>
          <h3 style="margin:0 0 8px; font-size:0.86rem; color:#6ee7b7;">Asymmetric 20B Proposer + Deterministic Verifier</h3>
          <div id="verifierCol"></div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const SUMMARIES = {summary_json};
    const FEATURED = {featured_json};

    const kpiGrid = document.getElementById("kpiGrid");
    SUMMARIES.forEach((s) => {{
      const cls = s.topology_id === "proposer_verifier_20b" ? "kpi winner" : (s.topology_id === "peer_debate_2x20b" ? "kpi warn" : "kpi");
      kpiGrid.innerHTML += `
        <div class="${{cls}}">
          <div class="kpi-title">${{s.label}}</div>
          <div class="kpi-big">${{s.pass_at_1_pct}}%</div>
          <div class="kpi-sub">$${{s.cost_per_1k_usd.toFixed(2)}} / 1K &bull; ${{s.avg_tokens}} tok &bull; p95 ${{s.p95_latency_ms}}ms</div>
        </div>`;
    }});

    const tbody = document.getElementById("leaderBody");
    SUMMARIES.forEach((s) => {{
      tbody.innerHTML += `
        <tr>
          <td><strong>${{s.label}}</strong></td>
          <td class="num"><strong>${{s.pass_at_1_pct}}%</strong></td>
          <td class="num">${{s.domain_pass_pct.math_logic}}%</td>
          <td class="num">${{s.domain_pass_pct.code_verification}}%</td>
          <td class="num">${{s.domain_pass_pct.policy_sql_audit}}%</td>
          <td class="num">${{s.avg_tokens}}</td>
          <td class="num">$${{s.cost_per_1k_usd.toFixed(3)}}</td>
          <td class="num">${{s.failures.sycophancy_flip}}</td>
          <td class="num">${{s.failures.disagreement_deadlock}}</td>
        </tr>`;
    }});

    function renderTurns(containerId, outcome) {{
      const el = document.getElementById(containerId);
      const pill = outcome.passed
        ? `<span class="tag-pill tag-pass">PASS (${{outcome.verifier_diagnostic}})</span>`
        : `<span class="tag-pill tag-fail">FAIL: ${{outcome.failure_category}}</span>`;
      let html = `<div style="margin-bottom:8px;">${{pill}} <span style="font-size:0.75rem; color:#94a3b8; margin-left:6px;">${{outcome.total_tokens}} tok &bull; ${{outcome.latency_ms}}ms</span></div>`;
      outcome.turns.forEach((t) => {{
        const c = outcome.passed ? "turn-card pass" : "turn-card fail";
        html += `
          <div class="${{c}}">
            <div class="turn-head"><span>${{t.agent_name}} (${{t.role}})</span><span>${{t.tokens}} tok &bull; ${{t.latency_ms}}ms</span></div>
            <pre>${{t.content.replace(/</g, "&lt;")}}</pre>
          </div>`;
      }});
      el.innerHTML = html;
    }}

    const tabs = document.getElementById("taskTabs");
    function selectFeatured(idx) {{
      document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
      const item = FEATURED[idx];
      document.getElementById("taskPrompt").textContent = `[${{item.task_id}}] ${{item.prompt}}`;
      renderTurns("debateCol", item.peer_debate);
      renderTurns("verifierCol", item.proposer_verifier);
    }}

    FEATURED.forEach((item, idx) => {{
      const btn = document.createElement("button");
      btn.className = "tab-btn" + (idx === 0 ? " active" : "");
      btn.textContent = `${{item.task_id}}: ${{item.tag}}`;
      btn.onclick = () => selectFeatured(idx);
      tabs.appendChild(btn);
    }});
    if (FEATURED.length) selectFeatured(0);
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-groq", action="store_true", help="Call live Groq API instead of reproducible fixtures")
    args = parser.parse_args()

    tasks_path = ROOT / "benchmarks/tasks_v1.jsonl"
    tasks = write_tasks_jsonl(tasks_path)

    evaluator = TopologyEvaluator(use_live_groq=args.live_groq)
    topologies: list[TopologyId] = [
        "single_20b",
        "peer_debate_2x20b",
        "single_120b",
        "proposer_verifier_20b",
    ]

    all_results: list[TaskEvalResult] = []
    by_topo: dict[TopologyId, list[TaskEvalResult]] = {t: [] for t in topologies}
    by_task: dict[str, dict[str, TaskEvalResult]] = {t.task_id: {} for t in tasks}

    for task in tasks:
        for topo in topologies:
            res = evaluator.evaluate_task(task, topo)
            all_results.append(res)
            by_topo[topo].append(res)
            by_task[task.task_id][topo] = res

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write 240-row CSV ledger
    csv_path = results_dir / "runs_ledger.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "task_id", "domain", "topology", "passed", "failure_category",
            "num_turns", "total_tokens", "est_cost_usd", "latency_ms", "verifier_diagnostic",
        ])
        for r in all_results:
            writer.writerow([
                r.task_id, r.domain, r.topology, r.passed, r.failure_category,
                r.num_turns, r.total_tokens, r.est_cost_usd, r.latency_ms, r.verifier_diagnostic,
            ])

    # 2. Aggregate summary JSON
    summaries = [aggregate_topology(t, by_topo[t]) for t in topologies]
    (results_dir / "summary_metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    # 3. Pick featured comparison trajectories (Sycophancy flip, Verifier repair, Deadlock recovery)
    featured = []
    for task in tasks:
        deb = by_task[task.task_id]["peer_debate_2x20b"]
        ver = by_task[task.task_id]["proposer_verifier_20b"]
        if deb.failure_category == "sycophancy_flip" and ver.passed and len(featured) < 2:
            featured.append({
                "task_id": task.task_id,
                "tag": "Sycophancy Flip vs. Early Verifier Exit",
                "prompt": task.prompt,
                "peer_debate": deb.model_dump(mode="json"),
                "proposer_verifier": ver.model_dump(mode="json"),
            })
    for task in tasks:
        s20 = by_task[task.task_id]["single_20b"]
        deb = by_task[task.task_id]["peer_debate_2x20b"]
        ver = by_task[task.task_id]["proposer_verifier_20b"]
        if (not s20.passed) and (not deb.passed) and ver.passed and len(featured) < 4:
            featured.append({
                "task_id": task.task_id,
                "tag": "Verifier-Guided Edge-Case Repair",
                "prompt": task.prompt,
                "peer_debate": deb.model_dump(mode="json"),
                "proposer_verifier": ver.model_dump(mode="json"),
            })

    (results_dir / "featured_trajectories.json").write_text(json.dumps(featured, indent=2), encoding="utf-8")

    # 4. Generate charts & static/live Explorer UI
    plot_topology_ablation(summaries, results_dir / "topology_ablation.png")
    plot_failure_taxonomy(summaries, results_dir / "failure_taxonomy.png")
    build_explorer_html(summaries, featured, ROOT / "docs/index.html")

    print(json.dumps(summaries, indent=2))
    print(f"Wrote 240-run ledger, proof charts, and docs/index.html")


if __name__ == "__main__":
    main()
