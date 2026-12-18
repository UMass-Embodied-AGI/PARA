"""Run Perception and Reasoning Attribution (PARA) on a benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

from PIL import Image

from . import prompts
from .backends import make_backend
from .scoring import correct


def load_items(path):
    """items JSONL: {"id", "question", "answer", "images": [paths], "multiple_choice": bool, "question_type"?}.
    Image paths are relative to the JSONL file."""
    root = os.path.dirname(os.path.abspath(path))
    items = []
    for line in open(path):
        if line.strip():
            it = json.loads(line)
            it["id"] = str(it["id"])
            it["_images"] = [os.path.join(root, p) for p in it.get("images", [])]
            items.append(it)
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("Expected unique item IDs")
    return items


def _images(item):
    return [Image.open(p).convert("RGB") for p in item["_images"]]


def _tag(spec):
    model, _, endpoint = spec.partition("@")
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return tag + "-" + hashlib.sha256(endpoint.encode()).hexdigest()[:12] if endpoint else tag


class Stage:
    """One cached set of model calls: {item id -> generated text}."""

    def __init__(self, out_dir, name):
        self.path = os.path.join(out_dir, f"{name}.jsonl")
        self.done = {}
        if os.path.exists(self.path):
            for line in open(self.path):
                if line.strip():
                    r = json.loads(line)
                    self.done[r["id"]] = r["text"]

    def run(self, backend, items, make_request, max_tokens, chunk=64):
        todo = [it for it in items if it["id"] not in self.done]
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            outs = backend.batch([make_request(it) for it in part], max_tokens)
            with open(self.path, "a") as f:
                for it, text in zip(part, outs):
                    if text is None:          # failed request: not cached, retried on the next run
                        continue
                    self.done[it["id"]] = text
                    f.write(json.dumps({"id": it["id"], "text": text}) + "\n")
            if any(it["id"] not in self.done for it in part):
                raise RuntimeError(f"Incomplete responses in {self.path}. Rerun to retry missing calls.")
        return self.done


def run(args):
    os.makedirs(args.out, exist_ok=True)
    items = load_items(args.items)
    if len({_tag(o) for o in args.oracle}) != len(args.oracle):
        raise ValueError("Use distinct oracle model names and endpoints")
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise ValueError("No items selected")
    instr = {it["id"]: prompts.instruction(it, args.instruction) for it in items}

    def ok(it, text):
        return correct(text, it["answer"], it.get("question_type", ""))

    target = make_backend(args.target, args.concurrency)
    t = _tag(args.target)

    # 1. base: the target answers from the image(s)
    base = Stage(args.out, f"base.{t}").run(
        target, items, lambda it: (_images(it), prompts.answer_prompt(it["question"], instr[it["id"]])),
        args.answer_max_tokens)
    fails = [it for it in items if not ok(it, base[it["id"]])]
    print(f"[para] base accuracy {1 - len(fails) / len(items):.3f} on {len(items)} items; "
          f"n_F = {len(fails)}", flush=True)

    # 2. the target's own question-blind description (failures only; oracle-independent, computed once)
    self_desc = Stage(args.out, f"self_desc.{t}").run(
        target, fails, lambda it: (_images(it), prompts.DESCRIBE_INSTRUCTION), args.desc_max_tokens)

    P, R, per_oracle, records = set(), set(), {}, {it["id"]: {"id": it["id"]} for it in fails}
    for spec in args.oracle:
        oracle, o = make_backend(spec, args.concurrency), _tag(spec)
        # 3. the oracle's question-blind description
        odesc = Stage(args.out, f"oracle_desc.{o}").run(
            oracle, fails, lambda it: (_images(it), prompts.DESCRIBE_INSTRUCTION), args.desc_max_tokens)

        def described(it, desc):
            return prompts.described_answer_prompt(desc, it["question"], instr[it["id"]])

        # 4. perception: the target answers with the oracle's description, without and with the image
        txt = Stage(args.out, f"text_only.{t}.{o}").run(
            target, fails, lambda it: ([], described(it, odesc[it["id"]])), args.answer_max_tokens)
        imd = Stage(args.out, f"img_desc.{t}.{o}").run(
            target, fails, lambda it: (_images(it), described(it, odesc[it["id"]])), args.answer_max_tokens)
        # 5. reasoning: the oracle answers from the image (solvability), then from the target's description
        oimg = Stage(args.out, f"oracle_img.{o}").run(
            oracle, fails, lambda it: (_images(it), prompts.answer_prompt(it["question"], instr[it["id"]])),
            args.answer_max_tokens)
        solvable = [it for it in fails if ok(it, oimg.get(it["id"]))]
        osd = Stage(args.out, f"oracle_selfdesc.{t}.{o}").run(
            oracle, solvable, lambda it: ([], described(it, self_desc[it["id"]])), args.answer_max_tokens)

        P_o = {it["id"] for it in fails if ok(it, txt.get(it["id"])) or ok(it, imd.get(it["id"]))}
        S_o = {it["id"] for it in solvable}
        R_o = {it["id"] for it in solvable if ok(it, osd.get(it["id"]))}
        P |= P_o
        R |= R_o
        per_oracle[spec] = _scores(P_o, R_o, len(fails)) | {"S": len(S_o)}
        for it in fails:
            i = it["id"]
            records[i][o] = {"P": int(i in P_o), "S": int(i in S_o), "R": int(i in R_o)}

    summary = {"target": args.target, "oracles": args.oracle, "items": args.items, "N": len(items),
               "base_accuracy": 1 - len(fails) / len(items),
               **_scores(P, R, len(fails)), "per_oracle": per_oracle}
    with open(os.path.join(args.out, f"para.{t}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, f"para.{t}.per_sample.jsonl"), "w") as f:
        for i, r in records.items():
            f.write(json.dumps(r | {"P": int(i in P), "R": int(i in R)}) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_oracle"}, indent=2))
    return summary


def _scores(P, R, n_f):
    u = len(P | R)
    return {"n_F": n_f, "P": len(P), "R": len(R), "P_and_R": len(P & R),
            "PARA_PH": len(P) / n_f if n_f else 0.0,
            "PARA_RH": len(R) / n_f if n_f else 0.0,
            "BI_P": len(P) / u if u else 0.0,
            "BI_R": len(R) / u if u else 0.0,
            "RS": len(R) / (len(P) + len(R)) if (P or R) else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True, help="items JSONL (see para/README.md)")
    ap.add_argument("--out", required=True, help="output / cache directory for this benchmark")
    ap.add_argument("--target", required=True, help="model under diagnosis, e.g. vllm:Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--oracle", action="append", required=True,
                    help="reference model; repeat for several (PARA takes the union over oracles)")
    ap.add_argument("--instruction", choices=["auto", "mc", "plain"], default="auto",
                    help="auto: the multiple-choice instruction on multiple-choice items, the plain one otherwise")
    ap.add_argument("--answer_max_tokens", type=int, default=4096)
    ap.add_argument("--desc_max_tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=8, help="parallel requests per API backend")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke test)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
