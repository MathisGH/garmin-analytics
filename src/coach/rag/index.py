"""
index.py -- 

Goal: 

How: 
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError

from src.coach.rag.chunk import Chunk, chunk_document
from src.coach.rag.extract import CORPUS_PATH

INDEX_DIR = Path("data/index")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768  # smaller than the default 3072: lighter index, little quality loss
BATCH_SIZE = 50             # texts sent per API call (free tier has rate limits)
MAX_RETRIES = 5


def embed_texts(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]: # task_type : "RETRIEVAL_QUERY" or "RETRIEVAL_DOCUMENT"
    """Return one embedding vector per text, sending them to the API in batches."""
    vectors = []
    i = 0
    retries = 0 # 429 errors count, should not be higher than MAX_RETRIES for a single batch
    while i < len(texts):
        batch = texts[i:i + BATCH_SIZE]
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS,
                ),
            )
            vectors.extend(e.values for e in response.embeddings)
            i += BATCH_SIZE
            retries = 0
        except ClientError as error:
            if error.code == 429:
                retries += 1
                if retries > MAX_RETRIES:
                    raise
                print("Quota hit, waiting 60s")
                time.sleep(60)
            else:
                raise
    return vectors


def build_index(client: genai.Client, chunks: list[Chunk]) -> faiss.IndexFlatIP:
    """Embed all chunks and store them in a FAISS index (row i = chunks[i])."""
    texts = [chunk.text for chunk in chunks]
    vectors = np.array(embed_texts(client, texts, "RETRIEVAL_DOCUMENT"), dtype="float32")
    faiss.normalize_L2(vectors)  # in place: dot product then equals cosine similarity
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index: faiss.IndexFlatIP, chunks: list[Chunk]) -> None:
    """Write the index and the chunks table to disk, so we embed only once."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "chunks.faiss"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    load_dotenv()
    client = genai.Client()
    all_chunks = [c for pdf in sorted(CORPUS_PATH.glob("*.pdf")) for c in chunk_document(pdf)]
    index = build_index(client, all_chunks)
    save_index(index, all_chunks)
    print(f"{len(all_chunks)} chunks, {index.ntotal} vectors saved in {INDEX_DIR}")