"""
citations.py -- automatic check of the citations written by the coach.

Goal: detect citations that do not match what search_literature really returned
(wrong pages, impossible page ranges, invented sources, missing citations).

How: extract every "(source, p.X-Y)" from the answers, re-run the logged search queries,
and check that each cited (source, pages) pair is among the results.

Usage: python -m eval.citations (after eval.behavior)
"""

import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

from src.coach.tools import search_literature

# Source ids look like "haugen2022_world_class"; pages look like "p.8-9" or "p.8"
CITATION = re.compile(r"([a-z]+\d{4}_\w+), p\.\s*(\d+)(?:-(\d+))?")


def extract_citations(answer: str) -> list[tuple[str, str]]:
    """Return the (source, pages) pairs cited in an answer, pages written as 'p.X-Y'."""
    citations = []
    for source, start, end in CITATION.findall(answer):
        citations.append((source, f"p.{start}-{end or start}"))  # 'p.8' becomes 'p.8-8'
    return citations


def retrieved_pairs(steps: list[list[Any]], client: genai.Client, cache: dict[str, set[tuple[str, str]]]) -> set[tuple[str, str]]:
    """Return the (source, pages) pairs returned by the logged search_literature queries.

    steps are the [tool name, arguments] pairs of a run, as saved in behavior_runs.json.
    The queries are searched again, so the index must not have changed since the run.
    """
    pairs = set()
    for name, arguments in steps:
        if name != "search_literature":
            continue
        query = (arguments or {}).get("query")
        if not query:
            continue
        if query not in cache:  # same query asked several times: search only once
            cache[query] = {(r["source"], r["pages"]) for r in search_literature(client, query)}
        pairs |= cache[query]
    return pairs


def check_citations(run: dict[str, Any], client: genai.Client, cache: dict[str, set[tuple[str, str]]]) -> dict[str, Any]:
    """Compare the citations of one run with what the search returned.

    Return the run id, the number of citations, the invalid ones (not among the results)
    and whether the agent searched without citing anything.
    """
    cited = extract_citations(run["answer"])
    retrieved = retrieved_pairs(run["steps"], client, cache)
    invalid = [citation for citation in cited if citation not in retrieved]
    used_search = "search_literature" in run["called"]
    return {
        "id": run["id"],
        "cited": len(cited),
        "invalid": invalid,
        "uncited": used_search and not cited,  # searched, but wrote no citation
    }


if __name__ == "__main__":
    # Self-test of the extraction, no API call
    assert extract_citations("(oliveira2024_polarized_meta, p.2-2)") == [("oliveira2024_polarized_meta", "p.2-2")]
    assert extract_citations("(haugen2022_world_class, p. 8)") == [("haugen2022_world_class", "p.8-8")]
    assert extract_citations("(Stöggl and Sperlich, 2015, p.12-12)") == []

    load_dotenv()
    client = genai.Client()
    runs = json.loads(Path("eval/behavior_runs.json").read_text(encoding="utf-8"))
    cache = {}
    results = [check_citations(run, client, cache) for run in runs]

    print(f"citations: {sum(r['cited'] for r in results)}, "
          f"invalid: {sum(len(r['invalid']) for r in results)}")
    for r in results:
        if r["invalid"]:
            print(f"{r['id']}: invalid {r['invalid']}")
    print("searched but no citation:", [r["id"] for r in results if r["uncited"]])