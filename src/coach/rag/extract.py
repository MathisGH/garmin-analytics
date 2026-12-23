"""
extract.py -- read the corpus PDFs.

Goal: turn each PDF into a list of pages (page numbers are kept for citations), without
the reference list.

How: pypdf reads each page; remove_references() drops everything from the last 'References'
heading on. The rest of the cleaning is done in clean.py.
"""

from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader


class Page(TypedDict):
    """One PDF page: its number (starting at 1) and its extracted text."""
    page: int
    text: str

CORPUS_PATH = Path("data/corpus")


def extract_pages(pdf_path: Path) -> list[Page]:
    """Return a list of dicts {"page": int, "text": str}, one per PDF page (page numbers start at 1)"""
    reader = PdfReader(pdf_path)
    extracted = []
    for page_number, page_content in enumerate(reader.pages, start=1):
        extracted.append({"page": page_number, "text": page_content.extract_text()})
    return extracted


def find_references_start(pages: list[Page]) -> tuple[int, int] | None:
    """Return (page_number, line_index) of the last line that is only the word 'references', or None"""
    last_match = None
    for page in pages:
        lines = page["text"].splitlines()
        for line_index, line in enumerate(lines):
            if line.strip().casefold() == "references":
                last_match = (page["page"], line_index)
    return last_match


def remove_references(pages: list[Page]) -> list[Page]:
    """Return the pages without the reference list: later pages are dropped, the heading page is cut at the heading line"""
    match = find_references_start(pages)
    if match is None:
        return pages  # no heading found: keep everything
    page_number, line_index = match
    cleaned = []
    for page in pages:
        if page["page"] < page_number:
            cleaned.append(page)
        else:
            edited_lines = page["text"].splitlines()
            edited_text = "\n".join(edited_lines[:line_index])
            edited_page = {**page, "text": edited_text}
            cleaned.append(edited_page)
            return cleaned


if __name__ == "__main__":
    # Manual check: size before/after removing the references, and the end of the text.
    for pdf_path in sorted(CORPUS_PATH.glob("*.pdf")):
        pages = extract_pages(pdf_path)
        print(sum(len(page["text"]) for page in pages))
        pages_cleaned = remove_references(pages)
        print(sum(len(page["text"]) for page in pages_cleaned))
        text = "\n".join(page["text"] for page in pages_cleaned)
        print(text[-300:])