"""
behavior.py --

Goal: 

How: 
"""


def compare_tools(expected: list[str], called: list[str]) -> str:
    """"""
    expected_set = set(expected)
    called_set = set(called)

    missing = expected_set - called_set
    extra = called_set - expected_set

    if not missing and not extra:
        return "ok"
    if missing and not extra:
        return "missing"
    if not missing and extra:
        return "extra"
    else:
        return "both"


if __name__ == "__main__":
    assert compare_tools(["a"], ["a"]) == "ok"
    assert compare_tools(["a", "b"], ["a"]) == "missing"
    assert compare_tools([], ["a"]) == "extra"
    assert compare_tools(["a"], ["b"]) == "both"
    assert compare_tools(["a"], ["a", "a"]) == "ok"