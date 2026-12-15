"""
check_questions.py -- 

Goal: 

How: 
"""

import json
from pathlib import Path

from src.coach.rag.clean import CORPUS_PATH, PAGE_BREAK, clean_document

QUESTIONS_DIR = Path("eval")

def check_answer(answer: dict) -> bool:
    """"""
    source, pages_number, evidence = answer["source"], answer["pages"], answer["evidence"]
    text = clean_document(CORPUS_PATH / f"{source}.pdf")
    pages = text.split(PAGE_BREAK)
    evidence = " ".join(evidence.split())
    pages = [" ".join(page.split()) for page in pages]
    evidence_text = " ".join(pages[page - 1] for page in pages_number)
    print(evidence_text)

    return evidence in evidence_text


if __name__ == "__main__":
    questions = json.loads((QUESTIONS_DIR / "questions.json").read_text(encoding="utf-8"))
    for question in questions:
        print(question["id"])
        for answer in question["answers"]:
            print(f"{answer['source']}, pages: {answer['pages']}")
            print(check_answer(answer))