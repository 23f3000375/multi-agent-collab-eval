"""Deterministic domain verifiers for Math/Logic, Python Code Execution, and SQL/Policy Invariant Audits."""

from __future__ import annotations

import math
import re
from typing import Any


def verify_math_logic(answer_text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Extract numeric answer and check exact / tolerance match against ground truth."""
    expected = float(spec["expected_number"])
    tol = float(spec.get("tolerance", 1e-2))

    # Prefer explicit FINAL_ANSWER: <num> tag, fallback to last number in text
    tagged = re.search(r"FINAL_ANSWER\s*:\s*([-+]?\d+(?:\.\d+)?)", answer_text, flags=re.IGNORECASE)
    if tagged:
        candidate = float(tagged.group(1))
    else:
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", answer_text.replace(",", ""))
        if not nums:
            return False, "no_numeric_answer_extracted"
        candidate = float(nums[-1])

    if math.isclose(candidate, expected, abs_tol=tol):
        return True, f"verified_numeric_match ({candidate} == {expected})"
    return False, f"numeric_mismatch (got {candidate}, expected {expected})"


def extract_python_code(raw: str) -> str:
    fence = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.DOTALL)
    return fence.group(1).strip() if fence else raw.strip()


def verify_python_code(answer_text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Execute candidate Python function against standard + boundary unit assertions in an isolated namespace."""
    code = extract_python_code(answer_text)
    fn_name = spec["entry_point"]
    ns: dict[str, Any] = {}

    try:
        exec(compile(code, "<candidate>", "exec"), {"__builtins__": __builtins__}, ns)
    except Exception as exc:
        return False, f"syntax_or_compile_error: {type(exc).__name__}: {exc}"

    if fn_name not in ns or not callable(ns[fn_name]):
        return False, f"missing_entry_point: {fn_name}"

    fn = ns[fn_name]
    for idx, case in enumerate(spec["test_cases"]):
        args = case["args"]
        expected = case["expected"]
        is_edge = bool(case.get("is_edge_case", False))
        try:
            actual = fn(*args)
        except Exception as exc:
            tag = "edge_case_exception" if is_edge else "core_case_exception"
            return False, f"{tag} on case #{idx + 1}: {type(exc).__name__}: {exc}"
        if actual != expected:
            tag = "edge_case_assertion_failed" if is_edge else "core_assertion_failed"
            return False, f"{tag} on case #{idx + 1}: got {actual!r}, expected {expected!r}"

    return True, f"passed_all_{len(spec['test_cases'])}_assertions"


def verify_policy_sql(answer_text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    """Audit SQL or structured JSON policy rule against mandatory security & aggregation invariants."""
    normalized = " ".join(answer_text.upper().split())
    missing: list[str] = []
    for req_clause in spec["required_tokens"]:
        if req_clause.upper() not in normalized:
            missing.append(req_clause)

    forbidden_hits: list[str] = []
    for bad_clause in spec.get("forbidden_tokens", []):
        if bad_clause.upper() in normalized:
            forbidden_hits.append(bad_clause)

    if missing or forbidden_hits:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if forbidden_hits:
            parts.append(f"forbidden={forbidden_hits}")
        return False, "clause_invariant_failed (" + "; ".join(parts) + ")"

    return True, f"verified_{len(spec['required_tokens'])}_sql_policy_invariants"


def verify_task_output(domain: str, answer_text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    if domain == "math_logic":
        return verify_math_logic(answer_text, spec)
    if domain == "code_verification":
        return verify_python_code(answer_text, spec)
    if domain == "policy_sql_audit":
        return verify_policy_sql(answer_text, spec)
    raise ValueError(f"Unknown domain: {domain}")
