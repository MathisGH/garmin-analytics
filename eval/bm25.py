"""
bm25.py -- keyword-search baseline to compare with the embedding search.

Goal: rank the same chunks as search.py, but only from the words they share with the query.

How: tokenize every chunk, score the query against them with BM25, return the best ones
in the same format as search(), so that first_hit_rank works unchanged.
"""

import json
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.coach.rag.index import INDEX_DIR

STOP_WORDS = set(ENGLISH_STOP_WORDS)


def tokenize(text: str) -> list[str]:
    """Lowercase the text, split it into words (letters and digits) and drop the English stop words."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOP_WORDS]


def bm25_search(query: str, k: int = 5) -> list[dict[str, Any]]:
    """Return the k chunks with the best BM25 score for the query, best first."""
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(query))  # one score per chunk, same order as chunks

    best_ids = np.argsort(scores)[::-1][:k]  # argsort is ascending, [::-1] makes it descending
    return [{"score": float(scores[i]), **chunks[i]} for i in best_ids]


if __name__ == "__main__":
    for result in bm25_search("polarized training definition", k=3):
        print(
            f"{result['score']:.2f} | {result['chunk_id']} | "
            f"p.{result['page_start']}-{result['page_end']}"
        )
        print(f"    {result['text'][:150]}...")