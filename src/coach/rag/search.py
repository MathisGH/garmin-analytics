"""
search.py -- find the corpus chunks closest to a question.

Goal: given a question, return the most relevant chunks with their source and page.

How: embed the question, then ask the FAISS index for its nearest vectors.
"""

import json
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai

from src.coach.rag.index import INDEX_DIR, embed_texts


def search(client: genai.Client, query: str, k: int = 5) -> list[dict[str, Any]]:
    """Return the k chunks closest to the query, best first.

    Each result holds the chunk fields (chunk_id, source, page_start, page_end, text)
    plus its cosine similarity under "score".
    """
    index = faiss.read_index(str(INDEX_DIR / "chunks.faiss"))
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))

    # RETRIEVAL_QUERY (not RETRIEVAL_DOCUMENT): the model embeds questions differently
    query_vector = np.array(embed_texts(client, [query], "RETRIEVAL_QUERY"), dtype="float32")
    faiss.normalize_L2(query_vector)

    scores, ids = index.search(query_vector, k)  # both have shape (1, k)

    results = []
    for score, row in zip(scores[0], ids[0]):
        if row == -1:  # FAISS pads with -1 when the index has fewer than k vectors
            continue
        results.append({"score": float(score), **chunks[row]}) # float() to convert float32 (numpy) into float (python), for JSON
    return results


if __name__ == "__main__":
    load_dotenv()
    client = genai.Client()
    for question in [
        "How much training time do elite runners spend at low intensity?",
        "Does polarized training improve VO2max?",
    ]:
        print(f"\n>>> {question}")
        for result in search(client, question, k=3):
            print(
                f"{result['score']:.3f} | {result['chunk_id']} | "
                f"p.{result['page_start']}-{result['page_end']}"
            )
            print(f"    {result['text'][:150]}...")