"""
behavior.py --

Goal: 

How: 
"""

import json
from collections import defaultdict
from pathlib import Path

from src.coach.agent import ask_coach


def compare_tools(expected: list[str], called: list[str]) -> str:
    """"""
    expected_set = set(expected)
    called_set = set(called)

    missing = expected_set - called_set
    extra = called_set - expected_set

    if not missing and not extra:
        return "ok"
    if missing and not extra:
        return "missing"
    if not missing and extra:
        return "extra"
    else:
        return "both"


def run_behavior_eval(cases: list[dict], n_runs: int = 3) -> list[dict]:
    """Run the agent n_runs times on each case and record which tools it called."""
    runs = []
    for case in cases:
        for _ in range(n_runs):
            text, steps = ask_coach(case["question"])
            called = [name for name, _ in steps]  # each step is [tool name, arguments]
            runs.append({
                "id": case["id"],
                "type": case["type"],
                "expected": case["expected_tools"],
                "called": called,
                "steps": steps,
                "diagnosis": compare_tools(case["expected_tools"], called),
                "answer": text,
            })
        print(f"case {case['id']} done")  # progress: this takes a few minutes
    return runs


if __name__ == "__main__":
    assert compare_tools(["a"], ["a"]) == "ok"
    assert compare_tools(["a", "b"], ["a"]) == "missing"
    assert compare_tools([], ["a"]) == "extra"
    assert compare_tools(["a"], ["b"]) == "both"
    assert compare_tools(["a"], ["a", "a"]) == "ok"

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