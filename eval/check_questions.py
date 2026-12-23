"""
check_questions.py -- check that the expected answers of the evaluation questions are in the PDFs.

Goal: before measuring the retrieval with eval/questions.json, make sure each "evidence"
sentence really appears on the pages the question says it comes from.

How: for each answer, clean the PDF like the RAG does (clean_document), cut it on the page
breaks, and test that the evidence (whitespace-normalized) is in the text of the listed pages.

Usage: python -m eval.check_questions
"""

import json
from pathlib import Path
from typing import Any

from src.coach.rag.clean import PAGE_BREAK, clean_document
from src.coach.rag.extract import CORPUS_PATH

EVAL_DIR = Path("eval")
QUESTIONS_PATH = EVAL_DIR / "questions.json"


def check_answer(answer: dict[str, Any]) -> bool:
    """Return True if the evidence of this answer appears on the listed pages of its PDF."""
    source, pages_number, evidence = answer["source"], answer["pages"], answer["evidence"]
    text = clean_document(CORPUS_PATH / f"{source}.pdf")
    pages = text.split(PAGE_BREAK)
    evidence = " ".join(evidence.split())
    pages = [" ".join(page.split()) for page in pages]
    evidence_text = " ".join(pages[page - 1] for page in pages_number)

    return evidence in evidence_text


if __name__ == "__main__":
    questions = json.loads((QUESTIONS_PATH).read_text(encoding="utf-8"))
    for question in questions:
        print(question["id"])
        for answer in question["answers"]:
            print(f"{answer['source']}, pages: {answer['pages']}")
            print(check_answer(answer))