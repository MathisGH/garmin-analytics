"""
test_rag_clean.py -- tests for src/coach/rag/clean.py

Goal: check that running headers and footers are removed even when they contain a changing
page number, and that real text is never removed.

How: synthetic pages that copy the header styles seen in the corpus PDFs (Oliveira, Haugen, Stoggl).
"""

from collections.abc import Callable

from src.coach.rag.clean import (
    join_lines,
    page_at,
    remove_line_end_hyphens,
    remove_running_headers,
)
from src.coach.rag.extract import Page


def body(number: int, n_lines: int = 3) -> list[str]:
    """Body lines that all differ (made of letters, since digits are ignored when comparing lines)"""
    page_letters = chr(96 + number) * 6
    return [f"{page_letters} {chr(96 + k) * 4} sentence." for k in range(1, n_lines + 1)]


def make_pages(n_pages: int, build_lines: Callable[[int], list[str]]) -> list[Page]:
    """Build n_pages pages whose lines come from build_lines(page_number)."""
    return [{"page": number, "text": "\n".join(build_lines(number))} for number in range(1, n_pages + 1)]


def test_alternating_headers_with_changing_page_number_are_removed():
    def oliveira_style(number):
        if number % 2 == 0:
            header = [f"{2070 + number} P. Silva Oliveira et al."]
        else:
            header = [str(2070 + number), "Polarized vs. Other Training Intensity Distribution Regimens"]
        return header + body(number)

    cleaned = remove_running_headers(make_pages(10, oliveira_style))

    for number, page in enumerate(cleaned, start=1):
        assert page["text"] == "\n".join(body(number))


def test_footer_blank_line_and_extra_spaces_are_handled():
    def haugen_stoggl_style(number):
        header = [f"Page {number} of 18", "Haugen et al. Sports Medicine - Open            (2022) 8:46 ", " "]
        footer = [f"Frontiers in Physiology | www.frontiersin.org {number} October 2015 | Volume 6 | Article 295"]
        return header + body(number) + footer

    cleaned = remove_running_headers(make_pages(8, haugen_stoggl_style))

    for number, page in enumerate(cleaned, start=1):
        assert "Haugen et al." not in page["text"]
        assert "Frontiers" not in page["text"]
        assert "Page" not in page["text"]
        assert page["text"].splitlines()[-3:] == body(number)


def test_real_text_is_kept_and_input_is_not_modified():
    def with_repeated_middle_line(number):
        lines = ["Running header"] + body(number, n_lines=10)  # a long page: the middle is far from the edges
        lines.insert(6, "Intervention groups")  # same line on every page, but in the middle
        if number in (2, 3):
            lines.insert(0, "Table 1 summary")  # at the top of only 2 pages: not a header
        return lines

    pages = make_pages(8, with_repeated_middle_line)
    original = [dict(page) for page in pages]

    cleaned = remove_running_headers(pages)

    assert pages == original
    for page in cleaned:
        assert "Running header" not in page["text"]
        assert "Intervention groups" in page["text"]
    assert "Table 1 summary" in cleaned[1]["text"]
    assert "Table 1 summary" in cleaned[2]["text"]


def test_table_header_repeated_on_a_few_pages_is_kept():
    def with_table_header(number):
        lines = ["Running header"]
        if 3 <= number <= 6:  # a table that continues over 4 pages: its column names are repeated
            lines.append("References Sport Subject characteristics")
        return lines + body(number)

    cleaned = remove_running_headers(make_pages(12, with_table_header))

    for number, page in enumerate(cleaned, start=1):
        assert "Running header" not in page["text"]
        assert ("References Sport Subject characteristics" in page["text"]) == (3 <= number <= 6)


def test_line_end_hyphens_are_joined_only_between_lowercase_letters():
    assert remove_line_end_hyphens("endur-\nance training") == "endurance training"
    assert remove_line_end_hyphens("endur- \nance") == "endurance"  # trailing space
    assert remove_line_end_hyphens("see Table 1-\n2 below") == "see Table 1-\n2 below"  # digits
    assert remove_line_end_hyphens("the COVID-\n19 period") == "the COVID-\n19 period"  # capitals
    assert remove_line_end_hyphens("first line\n- item") == "first line\n- item"  # list dash


def test_split_compounds_keep_their_hyphen_and_split_words_are_joined():
    text = "a high-\nvolume plan. The high volume plan and the volume of high loads. The vol-\nume rose"
    result = remove_line_end_hyphens(text)

    assert "a high-volume plan" in result  # 'high' and 'volume' are words: compound
    assert "The volume rose" in result  # 'volume' is written elsewhere: joined


def test_joined_form_wins_over_the_parts():
    text = "They per-\nform well. They perform, per week, in any form."

    assert "They perform well." in remove_line_end_hyphens(text)  # 'per' and 'form' are words, but 'perform' too


def test_page_breaks_survive_cleaning_and_words_split_across_pages_are_joined():
    text = "an endur-\n\fance plan\n\fnext page"

    result = join_lines(remove_line_end_hyphens(text))

    assert result == "an\fendurance plan\fnext page"
    assert page_at(result, result.index("plan")) == 2
    assert page_at(result, result.index("next")) == 3