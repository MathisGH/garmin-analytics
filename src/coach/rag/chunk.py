"""
chunk.py -- split the cleaned text of each PDF into chunks.

Goal: produce passages short enough to be embedded and retrieved, each one keeping its
source and page range so the coach can cite it.

How: clean_document() gives one text flow per PDF. find_cut() ends each chunk on a sentence
boundary near TARGET_SIZE (between MIN_SIZE and MAX_SIZE), otherwise on a space; the next
chunk starts OVERLAP characters earlier. Page numbers are read from the page breaks.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from src.coach.rag.clean import PAGE_BREAK, clean_document, page_at

TARGET_SIZE = 1000   # chunk length in characters
MIN_SIZE = 600       # never cut before this (avoids tiny chunks)
MAX_SIZE = 1200      # never exceed this
OVERLAP = 150        # characters shared with the previous chunk
SENTENCE_END = re.compile(r"[.!?]\s+(?=[A-Z])")
ABBREVIATIONS = ("et al.", "Fig.", "Figs.", "e.g.", "i.e.", "vs.", "approx.", "No.")

@dataclass(frozen=True)
class Chunk:
    """One passage of a PDF with the pages it covers (frozen: never modified after creation)."""
    chunk_id: str  # e.g. "source-0007"
    source: str  # PDF file stem
    page_start: int
    page_end: int
    text: str


def _is_abbreviation(text: str, end: int) -> bool:
    """True if the text just before `end` finishes with a known abbreviation."""
    return text[max(0, end - 10):end].rstrip().endswith(ABBREVIATIONS)


def find_cut(text: str, start: int) -> int:
    """Return the end offset of the chunk starting at `start`."""
    # Last chunk: whatever remains fits in one chunk.
    if start + MAX_SIZE >= len(text):
        return len(text)

    window_start = start + MIN_SIZE
    window_end = start + MAX_SIZE

    # 1) Prefer a sentence boundary, the one closest to the target size.
    candidates = [
        m.end()
        for m in SENTENCE_END.finditer(text, window_start, window_end)
        if not _is_abbreviation(text, m.end())
    ]
    if candidates:
        return min(candidates, key=lambda c: abs(c - (start + TARGET_SIZE)))

    # 2) Otherwise cut after the last space in the window.
    space = text.rfind(" ", window_start, window_end)
    if space != -1:
        return space + 1

    # 3) Fallback: hard cut.
    return start + TARGET_SIZE


def chunk_document(pdf_path: Path) -> list[Chunk]:
    """Split one cleaned PDF into overlapping chunks with page metadata."""
    text = clean_document(pdf_path)
    source = pdf_path.stem # Name of the file without the .** (ex: .pdf)
    chunks = []
    start = 0

    while start < len(text):
        end = find_cut(text, start)

        chunks.append(
            Chunk(
                chunk_id=f"{source}-{len(chunks):04d}",
                source=source,
                page_start=page_at(text, start),
                page_end=page_at(text, end - 1),
                # Replace page breaks only now, after the page numbers are computed.
                text=text[start:end].replace(PAGE_BREAK, " ").strip(),
            )
        )

        if end >= len(text):
            break
        start = end - OVERLAP

    return chunks