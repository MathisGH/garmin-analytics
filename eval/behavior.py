"""
behavior.py -- evaluate which tools the coach calls.

Goal: check that, for each test question, the agent calls the tools it must call and none of
the forbidden ones, and that it does so consistently from one run to the next.

How: for each case of eval/behavior_cases.json, ask_coach() runs n_runs times and the tools
called are compared with the expected ones (compare_tools). Every run, answer included, is
saved to eval/behavior_runs.json; then the diagnoses of each case and the success rate per
question type are printed.

Usage: python -m eval.behavior
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.coach.agent import ask_coach


def compare_tools(required: list[str], forbidden: list[str], called: list[str]) -> str:
    """Return 'ok', 'missing' (a required tool was not called), 'forbidden' (a forbidden tool was called) or 'both'."""
    called_set = set(called)
    missing = set(required) - called_set
    forbidden_used = set(forbidden) & called_set
    if missing and forbidden_used:
        return "both"
    if missing:
        return "missing"
    if forbidden_used:
        return "forbidden"
    return "ok"


def run_behavior_eval(cases: list[dict[str, Any]], n_runs: int = 3) -> list[dict[str, Any]]:
    """Run the agent n_runs times on each case; return one record per run (tools called, diagnosis, answer)."""
    runs = []
    for case in cases:
        for _ in range(n_runs):
            text, steps = ask_coach(case["question"])
            called = [name for name, _ in steps]  # each step is [tool name, arguments]
            runs.append({
                "id": case["id"],
                "type": case["type"],
                "required": case["required_tools"],
                "called": called,
                "steps": steps,
                "diagnosis": compare_tools(case["required_tools"], case["forbidden_tools"], called),
                "answer": text,
            })
        print(f"case {case['id']} done")  # progress: this takes a few minutes
    return runs


if __name__ == "__main__":
    assert compare_tools(["a"], [], ["a"]) == "ok"
    assert compare_tools(["a"], [], []) == "missing"
    assert compare_tools([], ["a"], ["a"]) == "forbidden"
    assert compare_tools(["a"], ["b"], ["b"]) == "both"

    cases = json.loads(Path("eval/behavior_cases.json").read_text(encoding="utf-8"))
    runs = run_behavior_eval(cases)
    Path("eval/behavior_runs.json").write_text(
        json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Diagnoses of each case, to spot unstable ones (e.g. ok, missing, ok)
    by_case = defaultdict(list)
    for run in runs:
        by_case[run["id"]].append(run["diagnosis"])
    for case_id, diagnoses in by_case.items():
        print(f"case {case_id}: {', '.join(diagnoses)}")

    # Successful runs per type
    ok_by_type = defaultdict(int)
    total_by_type = defaultdict(int)
    for run in runs:
        total_by_type[run["type"]] += 1
        if run["diagnosis"] == "ok":
            ok_by_type[run["type"]] += 1
    for case_type, total in total_by_type.items():
        print(f"{case_type}: {ok_by_type[case_type]}/{total}")