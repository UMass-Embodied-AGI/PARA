"""CPU tests for PARA with scripted fake models (no API calls).

    python -m pytest -q tests/test_para.py
"""
import json
import os
import sys
import types

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from para import prompts, run_para  # noqa: E402
from para.backends import Backend  # noqa: E402
from para.scoring import correct  # noqa: E402


class Scripted(Backend):
    """Answers \\boxed{<gold>} when rule(item_id, has_image, text) says so, else \\boxed{wrong}."""

    def __init__(self, name, rule, log):
        super().__init__(name)
        self.rule, self.log = rule, log

    def _one(self, images, text, max_tokens):
        iid = text.split("Q#")[1].split()[0] if "Q#" in text else None
        if text.startswith(prompts.DESCRIBE_INSTRUCTION[:20]):
            self.log.append((self.model, "describe"))
            return f"description by {self.model}"
        self.log.append((self.model, iid, bool(images), "Visual description" in text))
        return "\\boxed{%s}" % ("A" if self.rule(iid, bool(images), text) else "Z")


def _items(tmp_path, n):
    Image.new("RGB", (8, 8)).save(tmp_path / "x.png")
    with open(tmp_path / "items.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"id": i, "question": f"Q#{i} what?", "answer": "A", "images": ["x.png"],
                                "multiple_choice": True}) + "\n")
    return str(tmp_path / "items.jsonl")


def _run(tmp_path, monkeypatch, models, n=6):
    log = []
    monkeypatch.setattr(run_para, "make_backend", lambda spec, c=8: Scripted(spec, models[spec], log))
    args = types.SimpleNamespace(items=_items(tmp_path, n), out=str(tmp_path / "out"), target="t:target",
                                 oracle=[s for s in models if s != "t:target"], instruction="auto",
                                 answer_max_tokens=16, desc_max_tokens=16, concurrency=2, limit=0)
    return run_para.run(args), log


def test_sets_union_and_scores(tmp_path, monkeypatch):
    def target(i, img, text):
        if "Visual description" not in text:
            return i in ("0", "1")                       # base: items 2..5 fail
        by_a = "by o:a" in text
        return (i == "2" and by_a and not img) or (i == "3" and not by_a and img)   # P_a={2}, P_b={3}

    def oracle_a(i, img, text):
        return img or i == "4"                          # solvable everywhere; from self-desc only item 4

    def oracle_b(i, img, text):
        return (img and i != "5") or (not img and i in ("3", "5"))   # 5 unsolvable -> excluded from R

    s, _ = _run(tmp_path, monkeypatch, {"t:target": target, "o:a": oracle_a, "o:b": oracle_b})
    assert s["N"] == 6 and s["n_F"] == 4
    assert (s["P"], s["R"], s["P_and_R"]) == (2, 2, 1)          # P={2,3}, R={4,3}
    assert s["PARA_PH"] == 0.5 and s["PARA_RH"] == 0.5
    assert s["BI_P"] == 2 / 3
    assert abs(s["BI_R"] - 2 / 3) < 1e-9 and s["RS"] == 0.5
    assert s["per_oracle"]["o:a"]["P"] == 1 and s["per_oracle"]["o:b"]["S"] == 3


def test_prompts_and_failure_only_calls(tmp_path, monkeypatch):
    s, log = _run(tmp_path, monkeypatch, {"t:target": lambda i, img, t: i == "0", "o:a": lambda i, img, t: False}, n=3)
    target_calls = [c for c in log if c[0] == "t:target" and c[1] != "describe"]
    described = [c for c in target_calls if c[3]]
    assert {c[1] for c in described} == {"1", "2"}            # description conditions only on failures
    assert {(c[2]) for c in described} == {True, False}       # both text-only and image+description
    assert not [c for c in log if c[0] == "o:a" and len(c) == 4 and c[3]]   # never solvable -> no self-desc call
    assert s["R"] == 0 and s["n_F"] == 2


def test_resume_reuses_cached_calls(tmp_path, monkeypatch):
    models = {"t:target": lambda i, img, t: False, "o:a": lambda i, img, t: True}
    _, log1 = _run(tmp_path, monkeypatch, models, n=3)
    _, log2 = _run(tmp_path, monkeypatch, models, n=3)
    assert log1 and not log2


def test_instruction_choice():
    assert prompts.instruction({"multiple_choice": True}) == prompts.MC_INSTRUCTION
    assert prompts.instruction({"multiple_choice": False}) == prompts.PLAIN_INSTRUCTION
    assert prompts.instruction({}, "mc") == prompts.MC_INSTRUCTION


def test_only_the_final_box_is_scored():
    assert correct(r"\boxed{B} then \boxed{A}", "A")
    assert correct(r"\boxed{\frac{1}{2}}", r"\frac{1}{2}")
    for text in (r"\boxed{wrong answer}", r"\boxed{No, a red car is visible}", r"\boxed{A", "A"):
        assert not correct(text, "A")
    assert not correct(r"\boxed{140}", "40")
    assert correct(r"\boxed{yes}", "1", "yes_no")
    assert not correct(r"\boxed{yes}", "1", "numeric")


def test_bottleneck_indices_use_the_union():
    scores = run_para._scores({"a", "b"}, {"b"}, 4)
    assert scores["BI_P"] == 1 and scores["BI_R"] == 0.5
    assert scores["RS"] == 1 / 3


def test_failed_request_is_retried_before_scoring(tmp_path, monkeypatch):
    models = {"t:target": lambda *_: False, "o:oracle": lambda *_: True}
    with monkeypatch.context() as m:
        m.setattr(Scripted, "batch", lambda *args: [None])
        with pytest.raises(RuntimeError, match="Incomplete responses"):
            _run(tmp_path, m, models, n=1)
    assert not list((tmp_path / "out").glob("para.*.json"))
    result, _ = _run(tmp_path, monkeypatch, models, n=1)
    assert result["N"] == 1 and result["R"] == 1


def test_distinct_oracle_endpoints_do_not_share_cache():
    assert run_para._tag("openai:m@https://one") != run_para._tag("openai:m@https://two")
