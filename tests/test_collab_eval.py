"""Automated unit & API test suite for Multi-Agent Collaboration Eval Harness."""

from __future__ import annotations

import unittest
from fastapi.testclient import TestClient

from collab_eval.dataset_builder import generate_fixed_60_tasks
from collab_eval.server import app
from collab_eval.topologies import TopologyEvaluator
from collab_eval.verifiers import verify_math_logic, verify_policy_sql, verify_python_code


class TestMultiAgentCollabEval(unittest.TestCase):
    def test_01_math_verifier_handles_exact_and_drift(self) -> None:
        ok, _ = verify_math_logic("Calculation complete.\nFINAL_ANSWER: 1035.0", {"expected_number": 1035.0})
        self.assertTrue(ok)
        bad, diag = verify_math_logic("FINAL_ANSWER: 1080.0", {"expected_number": 1035.0})
        self.assertFalse(bad)
        self.assertIn("numeric_mismatch", diag)

    def test_02_python_execution_verifier_catches_touching_boundary_bug(self) -> None:
        spec = {
            "entry_point": "merge_sla_windows",
            "test_cases": [
                {"args": [[[1, 3], [3, 5]]], "expected": [[1, 5]], "is_edge_case": True},
                {"args": [[]], "expected": [], "is_edge_case": True},
            ],
        }
        buggy = (
            "def merge_sla_windows(intervals):\n"
            "    if not intervals: return []\n"
            "    pts = sorted(intervals)\n"
            "    out = [list(pts[0])]\n"
            "    for s, e in pts[1:]:\n"
            "        if s < out[-1][1]: out[-1][1] = max(out[-1][1], e)\n"
            "        else: out.append([s, e])\n"
            "    return out\n"
        )
        ok_bug, diag_bug = verify_python_code(buggy, spec)
        self.assertFalse(ok_bug)
        self.assertIn("edge_case_assertion_failed", diag_bug)

        fixed = buggy.replace("s < out[-1][1]", "s <= out[-1][1]")
        ok_fix, _ = verify_python_code(fixed, spec)
        self.assertTrue(ok_fix)

    def test_03_sql_policy_invariant_verifier(self) -> None:
        spec = {
            "required_tokens": ["TENANT_ID = :TENANT_ID", "DELETED_AT IS NULL", "COALESCE("],
            "forbidden_tokens": ["SELECT *"],
        }
        good_sql = "SELECT account_id, COALESCE(SUM(amount), 0) FROM ledger_entries WHERE tenant_id = :tenant_id AND deleted_at IS NULL;"
        self.assertTrue(verify_policy_sql(good_sql, spec)[0])

        leaky_sql = "SELECT * FROM ledger_entries WHERE tenant_id = :tenant_id;"
        ok, diag = verify_policy_sql(leaky_sql, spec)
        self.assertFalse(ok)
        self.assertIn("forbidden", diag)

    def test_04_fixed_60_task_dataset_balance(self) -> None:
        tasks = generate_fixed_60_tasks()
        self.assertEqual(len(tasks), 60)
        domains = [t.domain for t in tasks]
        self.assertEqual(domains.count("math_logic"), 20)
        self.assertEqual(domains.count("code_verification"), 20)
        self.assertEqual(domains.count("policy_sql_audit"), 20)

    def test_05_proposer_verifier_outperforms_symmetric_peer_debate(self) -> None:
        tasks = generate_fixed_60_tasks()
        ev = TopologyEvaluator(use_live_groq=False)
        debate_pass = sum(1 for t in tasks if ev.evaluate_task(t, "peer_debate_2x20b").passed)
        verifier_pass = sum(1 for t in tasks if ev.evaluate_task(t, "proposer_verifier_20b").passed)
        sycophancy_flips = sum(
            1 for t in tasks if ev.evaluate_task(t, "peer_debate_2x20b").failure_category == "sycophancy_flip"
        )
        self.assertGreater(verifier_pass, debate_pass)
        self.assertGreater(sycophancy_flips, 0)

    def test_06_fastapi_explorer_and_evaluate_endpoints(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)
        res = client.post("/api/evaluate", json={"use_live_groq": False})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(len(body["outcomes"]), 4)


if __name__ == "__main__":
    unittest.main()
