"""Build a PARA items file from a Hugging Face dataset.

    python -m para.make_items --dataset Lin-Chen/MMStar --split val \\
        --question question --answer answer --image image --multiple_choice --n 200 --out items/mmstar

Writes <out>/items.jsonl and the images next to it. Items are picked with a fixed stride (every
len(dataset) // n-th item), so the same items come out on every run. Items without an image are skipped.
For benchmarks whose question must be assembled from several fields (options, hints), write the
items file yourself in the same format:
    {"id": "0", "question": "...", "answer": "B", "images": ["img_0_0.png"], "multiple_choice": true}
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--question", required=True, help="question column")
    ap.add_argument("--answer", required=True, help="gold-answer column")
    ap.add_argument("--image", nargs="+", required=True, help="image column(s); a column may hold a list")
    ap.add_argument("--multiple_choice", action="store_true", help="the benchmark is natively multiple-choice")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset, args.config, split=args.split)
    stride = max(1, len(ds) // args.n)
    os.makedirs(args.out, exist_ok=True)
    n = 0
    with open(os.path.join(args.out, "items.jsonl"), "w") as f:
        for i in range(0, len(ds), stride):
            if n == args.n:
                break
            row = ds[i]
            imgs = []
            for col in args.image:
                v = row.get(col)
                imgs.extend(v if isinstance(v, list) else [v] if v is not None else [])
            if not imgs:
                continue
            names = []
            for k, im in enumerate(imgs):
                name = f"img_{i}_{k}.png"
                im.convert("RGB").save(os.path.join(args.out, name))
                names.append(name)
            f.write(json.dumps({"id": str(i), "question": str(row[args.question]), "answer": str(row[args.answer]),
                                "images": names, "multiple_choice": args.multiple_choice}) + "\n")
            n += 1
    print(f"{n} items (stride {stride} over {len(ds)}) -> {args.out}/items.jsonl")


if __name__ == "__main__":
    main()
