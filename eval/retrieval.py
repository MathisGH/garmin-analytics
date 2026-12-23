"""
retrieval.py -- measure how well the search finds the right pages.

Goal: compare the embedding search with the BM25 baseline on the hand-written questions
of eval/questions.json.

How: for each question, search the top 20 chunks and find the rank of the first chunk that
overlaps an expected page of an expected source (is_hit); then compute hit rate@k and MRR
for each method.

Usage: python -m eval.retrieval
"""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

from eval.bm25 import bm25_search
from eval.check_questions import QUESTIONS_PATH
from src.coach.rag.search import search


def is_hit(result: dict[str, Any], answers: list[dict[str, Any]]) -> bool:
    """Return True if the chunk comes from an expected source and its page range contains an expected page."""
    source, page_start, page_end = result["source"], result["page_start"], result["page_end"]
    interval = set(range(page_start, page_end + 1))
    answer_pages = set()

    for answer in answers:
        if answer["source"] == source:
            answer_pages.update(answer["pages"])

    return bool(answer_pages & interval)


def first_hit_rank(results: list[dict], answers: list[dict]) -> int | None:
    """Return the rank (starting at 1) of the first correct result, or None if there is none."""
    for rank, result in enumerate(results, start=1):
        if is_hit(result, answers):
            return rank  # stop at the first correct one
    return None


def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    """Return the share of questions whose first correct result is within the top k."""
    hits = 0
    for rank in ranks:
        if rank is not None and rank <= k:
            hits += 1
    return hits / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    """Return the mean reciprocal rank: the average of 1/rank, counting 0 when no result is correct."""
    total = 0.0
    for rank in ranks:
        if rank is not None:
            total += 1 / rank
    return total / len(ranks)


def evaluate(search_fn: Callable[..., list[dict[str, Any]]], questions: list[dict[str, Any]], k: int = 20) -> list[int | None]:
    """Return, for each question, the rank of the first correct result among the top k (None if none)."""
    ranks = []
    for question in questions:
        results = search_fn(question["question"], k=k)
        rank = first_hit_rank(results, question["answers"])
        ranks.append(rank)

    return ranks


def show_top(client: genai.Client, question: dict[str, Any], k: int = 5) -> None:
    """Print the top-k search results for one question, to debug why a rank is not 1."""
    print(f"\n>>> {question['id']}: {question['question']}")
    results = search(client, question["question"], k=k)
    for rank, result in enumerate(results, start=1):
        hit = is_hit(result, question["answers"])
        print(
            f"{rank} | {result['chunk_id']} | p.{result['page_start']}-{result['page_end']} "
            f"| hit={hit}"
        )
        print(f"    {result['text'][:200]}...")


if __name__ == "__main__":
    answers = [{"source": "a", "pages": [11]}]
    assert is_hit({"source": "a", "page_start": 10, "page_end": 11}, answers)
    assert not is_hit({"source": "a", "page_start": 12, "page_end": 12}, answers)
    assert not is_hit({"source": "b", "page_start": 11, "page_end": 11}, answers)

    results = [
        {"source": "b", "page_start": 1, "page_end": 1},
        {"source": "a", "page_start": 10, "page_end": 11},
    ]
    assert first_hit_rank(results, answers) == 2
    assert first_hit_rank(results[:1], answers) is None

    ranks = [1, 3, None, 12]
    assert hit_rate_at_k(ranks, 5) == 0.5
    assert hit_rate_at_k(ranks, 1) == 0.25
    assert round(mrr(ranks), 3) == 0.354

    load_dotenv()
    client = genai.Client()
    questions = json.loads(Path(QUESTIONS_PATH).read_text(encoding="utf-8"))

    search_functions = {
        "embedding": partial(search, client),  # fixes `client` as the first positional argument
        "bm25": bm25_search,
    }
    all_ranks = {name: evaluate(fn, questions) for name, fn in search_functions.items()}

    print("Rank of the first correct result, per question:")
    for i, question in enumerate(questions):
        row = " | ".join(f"{name} {all_ranks[name][i]}" for name in all_ranks)
        print(f"{question['id']}: {row}")

    for name, name_ranks in all_ranks.items():
        print(f"\n{name}")
        for k in (1, 3, 5, 10):
            rate = hit_rate_at_k(name_ranks, k)
            print(f"  hit rate@{k}: {round(rate * len(name_ranks))}/{len(name_ranks)} ({rate:.0%})")
        print(f"  MRR: {mrr(name_ranks):.2f}")