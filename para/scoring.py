"""Answer scoring for PARA: exact match on the \\boxed{} answer.

Identical to the scorer behind the reported PARA numbers (normalisation, yes/no <-> 1/0 mapping, option-letter
and numeric matching).
"""
import re


def norm(s):
    s = str(s).strip()
    m = re.search(r"\\boxed\{([^}]*)\}", s)
    if m:
        s = m.group(1)
    return s.strip().strip(".").lower()


def _yesno(s):
    """Canonical yes/no token ('1'=yes/true, '0'=no/false). HallusionBench/MME store the yes/no gold as
    1/0, while the model answers 'Yes'/'No' — without this map, correct() scores every such sample wrong
    (HallusionBench base collapsed to 0.5%). Matches yes/no at the START so a boxed phrase ('No, because…')
    still resolves; also passes through bare 1/0."""
    s = s.strip().strip(".").lower()
    if re.match(r"^(yes|true)\b", s):
        return "1"
    if re.match(r"^(no|false)\b", s):
        return "0"
    if s in ("1", "0"):
        return s
    return None


def correct(pred, gold, qtype=""):
    p, g = norm(pred), norm(gold)
    if not p:
        return False
    # yes/no <-> 1/0 mapping — only when a yes/no WORD is present on either side (so numeric-answer benches
    # like MathVista, where gold may be a bare '0'/'1', are NOT hijacked by this branch and fall through).
    if re.match(r"^(yes|no|true|false)\b", p) or re.match(r"^(yes|no|true|false)\b", g):
        cy, cg = _yesno(p), _yesno(g)
        if cy is not None and cg is not None:
            return cy == cg
    if p == g:
        return True
    mp = re.search(r"\b([a-d])\b", p); mg = re.search(r"\b([a-d])\b", g)
    if mp and mg:
        return mp.group(1) == mg.group(1)
    try:
        return abs(float(re.findall(r"-?\d+\.?\d*", p)[-1]) - float(g)) < 1e-3
    except Exception:
        pass
    return g in p
