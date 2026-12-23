"""
clean.py -- clean the raw text extracted from the PDFs.

Goal: remove the extraction noise (odd characters, split words, repeated headers) before chunking.

How: small functions, one per problem, applied one after the other.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from src.coach.rag.extract import CORPUS_PATH, Page, extract_pages, remove_references

# Characters replaced after NFKC. None means "delete the character".
CHARACTER_REPLACEMENTS = str.maketrans({
    "\u2010": "-",    # special hyphen
    "\u2013": "-",    # en dash (ranges such as 7-10)
    "\u2212": "-",    # minus sign
    "\u2014": " - ",  # em dash
    "\u201c": '"',    # curly double quotes
    "\u201d": '"',
    "\u2018": "'",    # curly single quotes
    "\u2019": "'",
    "\u223c": "~",    # tilde operator ("approximately")
    "\u0307": None,   # combining dot above (V̇O2 -> VO2)
})

HEADER_SCAN_LINES = 3  # non-empty lines examined at the top and at the bottom of each page
HEADER_MIN_PAGE_SHARE = 0.3  # a header must appear on at least 30% of the pages...
HEADER_MIN_PAGES = 3  # ...and on at least 3 pages
HEADER_MIN_SPAN = 0.7  # a header must be spread over at least 70% of the document, first to last occurrence

# 'word-' at the end of a line + the start of the next line (possibly on the next page).
# The left part must end with a lowercase letter, the right part must be lowercase.
SPLIT_WORD = re.compile(r"(?P<left>\w*[a-z])-[ \t]*\n(?P<page_break>\f?)(?P<right>[a-z]+)")

PAGE_BREAK = "\f"  # form feed: marks where a page starts. No cleaning step treats it as text, so it survives them all


def normalize_characters(text: str) -> str:
    """Replace ligatures, typographic variants and special characters, and collapse repeated spaces"""
    cleaned_text = unicodedata.normalize("NFKC", text)
    cleaned_text = cleaned_text.translate(CHARACTER_REPLACEMENTS)
    cleaned_text = re.sub(r" {2,}", " ", cleaned_text)
    return cleaned_text


def top_non_ascii(text: str, top: int = 15) -> list[tuple[str, str, int]]:
    """Return the most frequent non-ASCII characters as (character, unicode name, count)"""
    counts = Counter(character for character in text if ord(character) > 127)  # >127 for Unicode code means "special character"
    return [
        (character, unicodedata.name(character, "UNKNOWN"), count)
        for character, count in counts.most_common(top)
    ]


def line_signature(line: str) -> str:
    """Return the line without digits and extra spaces, to compare lines across pages"""
    signature = re.sub(r"\d+", "#", line)  # "2086 P. Silva" and "2088 P. Silva" become the same
    return re.sub(r"\s+", " ", signature).strip().casefold()


def edge_line_indexes(lines: list[str]) -> set[int]:
    """Return the indexes of the first and last non-empty lines of a page"""
    non_empty = [index for index, line in enumerate(lines) if line.strip()]
    return set(non_empty[:HEADER_SCAN_LINES] + non_empty[-HEADER_SCAN_LINES:])


def find_running_headers(pages: list[Page]) -> set[str]:
    """Return the signatures of the edge lines that repeat across the document (headers and footers)"""
    positions_by_signature = defaultdict(list)
    for position, page in enumerate(pages):
        lines = page["text"].splitlines()
        signatures = {line_signature(lines[index]) for index in edge_line_indexes(lines)}
        for signature in signatures:  # a set: a page counts once per signature
            positions_by_signature[signature].append(position)  # positions come in increasing order

    min_pages = max(HEADER_MIN_PAGES, HEADER_MIN_PAGE_SHARE * len(pages))
    headers = set()
    for signature, positions in positions_by_signature.items():
        span = (positions[-1] - positions[0] + 1) / len(pages)
        if len(positions) >= min_pages and span >= HEADER_MIN_SPAN:
            headers.add(signature)
    return headers


def remove_running_headers(pages: list[Page]) -> list[Page]:
    """Return the pages without their running header and footer lines"""
    repeated = find_running_headers(pages)
    cleaned = []
    for page in pages:
        lines = page["text"].splitlines()
        edges = edge_line_indexes(lines)
        kept = [
            line for index, line in enumerate(lines)
            if not (index in edges and line_signature(line) in repeated)
        ]
        cleaned.append({**page, "text": "\n".join(kept)})
    return cleaned


def hyphen_vocabularies(text: str) -> tuple[set[str], set[str]]:
    """Return the document's own words, used as evidence to decide what a line-end hyphen means"""
    # split words are replaced by a space first, so that their fragments ('ume', 'ance') are not counted as words
    words = set(re.findall(r"[a-z]+", SPLIT_WORD.sub(" ", text).lower()))
    # compounds written on a single line, e.g. 'high-volume'
    compounds = set(re.findall(r"[a-z]+-[a-z]+", text.lower()))
    return words, compounds


def resolve_split_word(left: str, right: str, words: set[str], compounds: set[str]) -> str:
    """Return the word to write for 'left-' + line break + 'right'"""
    joined = left + right
    hyphenated = f"{left}-{right}"
    if joined.lower() in words:  # 'perform' is written elsewhere: join
        return joined
    if hyphenated.lower() in compounds:  # 'high-volume' is written elsewhere: keep the hyphen
        return hyphenated
    if left.lower() in words and right.lower() in words:  # both parts are words: a compound
        return hyphenated
    return joined  # the parts are not words: the line break cut a word


def remove_line_end_hyphens(text: str) -> str:
    """Repair words split at the end of a line, joining them or keeping the hyphen of compounds"""
    words, compounds = hyphen_vocabularies(text)

    def repair(match: re.Match[str]) -> str:
        word = resolve_split_word(match.group("left"), match.group("right"), words, compounds)
        return match.group("page_break") + word  # if the split crossed a page, the page break is kept

    return SPLIT_WORD.sub(repair, text)


def join_lines(text: str) -> str:
    """Turn each page into one flow: line breaks inside sentences carry no information"""
    # a hyphen still at the end of a line is part of the text ('92-\n94', 'COVID-\n19'): no space after it
    text = re.sub(r"(?<=\w)-[ \t]*\n", "-", text)
    # one page at a time, because split() would also cut on the page breaks
    pages = text.split(PAGE_BREAK)
    return PAGE_BREAK.join(" ".join(page.split()) for page in pages)


def clean_document(pdf_path: Path) -> str:
    """Return the cleaned text of a PDF, as one flow"""
    pages = remove_running_headers(remove_references(extract_pages(pdf_path)))
    text = ("\n" + PAGE_BREAK).join(page["text"] for page in pages)
    text = normalize_characters(text)  # before the hyphens: '-' must already be the only hyphen character
    text = remove_line_end_hyphens(text)
    return join_lines(text)


def page_at(text: str, offset: int) -> int:
    """Return the page number (starting at 1) of the character at this position of the cleaned text"""
    return text.count(PAGE_BREAK, 0, offset) + 1


if __name__ == "__main__":
    test = "The ﬁrst sub\u2010analysis of Table  5"
    assert normalize_characters(test) == "The first sub-analysis of Table 5"
    mapped = "7\u201310 days; ml\u00b7min\u22121; \u201cquoted\u201d it\u2019s; \u223c2 mM; V\u0307O2max"
    assert normalize_characters(mapped) == "7-10 days; ml·min-1; \"quoted\" it's; ~2 mM; VO2max"

    for pdf_path in sorted(CORPUS_PATH.glob("*.pdf")):
        text = clean_document(pdf_path)
        assert "\n" not in text
        print(f"{pdf_path.name}: {len(text)} characters, {text.count(PAGE_BREAK) + 1} pages")