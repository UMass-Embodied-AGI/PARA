"""Normalized exact match on the final boxed answer."""

import re


def norm(value):
    return " ".join(str(value).strip().rstrip(".").casefold().split())


def final_answer(text):
    """Read the last box, including braces inside LaTeX expressions."""
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if not boxes:
        return ""
    start = boxes[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if not depth:
                return text[start:i]
    return ""


def correct(pred, gold, qtype=""):
    if pred is None or gold is None:
        return False
    p, g = norm(final_answer(pred)), norm(gold)
    if not p or not g:
        return False
    if qtype in ("yes_no", "yesno", "binary"):
        labels = {"yes": "1", "true": "1", "no": "0", "false": "0"}
        return labels.get(p, p) == labels.get(g, g)
    return p == g
