"""
extract.py -- read the corpus PDFs.

Goal: turn each PDF into a list of pages, keeping the page number for later citations.

How: pypdf reads each page; no cleaning here, it is done in a separate step.
"""

from pathlib import Path

from pypdf import PdfReader

CORPUS_PATH = Path("data/corpus")

def extract_pages(pdf_path):
    """Return a list of dicts {"page": int, "text": str}, one per PDF page (page numbers start at 1)"""
    reader = PdfReader(pdf_path)
    extracted = []
    for page_number, page_content in enumerate(reader.pages, start=1):
        extracted.append({"page" : page_number, "text" : page_content.extract_text()})
    return extracted


def find_references_start(pages):
    """Return (page_number, line_index) of the last line that is only the word 'references', or None"""
    last_match = None
    for page in pages:
        lines = page["text"].splitlines()
        for line_index, line in enumerate(lines):
            if line.strip().casefold() == "references":
                last_match = (page["page"], line_index)
    return last_match


def remove_references(pages):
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
    return cleaned



if __name__ == "__main__":
    for pdf_path in sorted(CORPUS_PATH.glob("*.pdf")):
        pages = extract_pages(pdf_path)
        print(sum(len(page["text"]) for page in pages))
        pages_cleaned = remove_references(pages)
        print(sum(len(page["text"]) for page in pages_cleaned))
        text = "\n".join(page["text"] for page in pages_cleaned)
        print(text[-300:])