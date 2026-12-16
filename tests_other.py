"""Quick check: compare dates in the sleep JSON with the database."""
from pathlib import Path

from src.coach.rag.clean import CORPUS_PATH, PAGE_BREAK, clean_document

out_dir = Path("data/cleaned")
out_dir.mkdir(parents=True, exist_ok=True)

for pdf_path in sorted(CORPUS_PATH.glob("*.pdf")):
    pages = clean_document(pdf_path).split(PAGE_BREAK)
    content = "\n\n".join(f"[PAGE {n}]\n{page}" for n, page in enumerate(pages, start=1))
    (out_dir / f"{pdf_path.stem}.txt").write_text(content, encoding="utf-8")