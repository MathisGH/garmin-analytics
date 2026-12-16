"""
retrieval.py -- 

Goal: 

How: 
"""



def is_hit(result: dict, answers: list[dict]) -> bool:
    """"""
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


def hit_rate_at_k(ranks: list[int | None], k) -> float:
    """"""
    hits = 0
    for rank in ranks:
        if rank is not None and rank <= k:
            hits += 1
    return hits / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    """"""
    total = 0
    for rank in ranks:
        if rank is not None:
            total += 1/rank
    return total / len(ranks)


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
