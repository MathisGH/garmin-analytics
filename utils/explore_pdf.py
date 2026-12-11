"""
explore_pdf.py -- test script to look at raw PDF text extraction.

Goal: see what pypdf returns for one corpus article before writing the real extraction code.

How: open one PDF, print its page count and the text of a few pages.
"""

from pypdf import PdfReader

PDF_PATH = "data/corpus/oliveira2024_polarized_meta.pdf"

reader = PdfReader(PDF_PATH)
print("Number of pages:", len(reader.pages))

print(reader.pages[12].extract_text()[:1500])