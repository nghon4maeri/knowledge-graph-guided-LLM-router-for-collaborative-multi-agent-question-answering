#!/usr/bin/env python
"""
Bootstrap confidence intervals over test questions.

Each input is a JSONL file (or several, concatenated) with one prediction per question and fields
`qid_md5` and `F1` (and optionally `EM`), e.g. correct_test.jsonl + incorrect_test.jsonl written by
train_router.py. With one input: 95% CI of the mean. With two: paired CI of the difference A - B on the
questions both contain.

    python scripts/bootstrap_ci.py --a runs/x/correct_test.jsonl runs/x/incorrect_test.jsonl
    python scripts/bootstrap_ci.py --a runA/*_test.jsonl --b runB/*_test.jsonl --metric EM
"""
import argparse
import json
import random


def load(paths, metric):
    scores = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    scores[r["qid_md5"]] = float(r[metric])
    return scores


def bootstrap(xs, n, seed):
    rng = random.Random(seed)
    m = len(xs)
    means = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(xs) / m, means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+")
    ap.add_argument("--metric", choices=["F1", "EM"], default="F1")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a = load(args.a, args.metric)
    if not args.b:
        mean, lo, hi = bootstrap(list(a.values()), args.n, args.seed)
        print(f"n={len(a)}  {args.metric}={mean * 100:.2f}  95% CI [{lo * 100:.2f}, {hi * 100:.2f}]")
        return
    b = load(args.b, args.metric)
    common = sorted(set(a) & set(b))
    d = [a[q] - b[q] for q in common]
    mean, lo, hi = bootstrap(d, args.n, args.seed)
    print(f"n={len(common)}  A-B {args.metric}={mean * 100:+.2f}  95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]  "
          f"A better on {sum(x > 0 for x in d)}, worse on {sum(x < 0 for x in d)}")


if __name__ == "__main__":
    main()
