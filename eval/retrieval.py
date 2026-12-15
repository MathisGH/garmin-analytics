"""
retrieval.py -- 

Goal: 

How: 
"""



def is_hit(result: dict, answers: list[dict]) -> bool:
    """"""
    source, page_start, page_end = result["source"], result["page_start"], result["page_end"]
    interval = set(range(page_start, page_end + 1))
    answer_pages = set()

    for answer in answers:
        if answer["source"] == source:
            answer_pages.update(answer["pages"])

    return bool(answer_pages & interval)


if __name__ == "__main__":
    answers = [{"source": "a", "pages": [11]}]
    assert is_hit({"source": "a", "page_start": 10, "page_end": 11}, answers)
    assert not is_hit({"source": "a", "page_start": 12, "page_end": 12}, answers)
    assert not is_hit({"source": "b", "page_start": 11, "page_end": 11}, answers)
