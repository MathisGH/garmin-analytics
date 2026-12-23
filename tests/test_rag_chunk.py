"""
test_rag_chunk.py -- tests for src/coach/rag/chunk.py

Goal: check the page range of the chunks, the size limit and the chunk ids.

How: clean_document is replaced by a fake two-page text, so no PDF is needed.
"""

from pathlib import Path

from src.coach.rag import chunk
from src.coach.rag.chunk import MAX_SIZE, chunk_document


def test_pages_and_sizes(monkeypatch):
    sentence = "This is a test sentence about training load. "
    page1 = sentence * 40
    page2 = sentence * 40
    fake_text = page1 + "\f" + page2
    monkeypatch.setattr(chunk, "clean_document", lambda _: fake_text)

    chunks = chunk_document(Path("fake_source.pdf"))

    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
    assert all(len(c.text) <= MAX_SIZE for c in chunks)
    assert all("\f" not in c.text for c in chunks)
    assert chunks[0].chunk_id == "fake_source-0000"