#!/usr/bin/env python
"""
Build the cross-dataset tables in README.md from results/<dataset>/{baselines,ablation_a1,results}.json,
so the README numbers always match the result files.

    python scripts/make_tables.py                 # print Markdown tables
    python scripts/make_tables.py --metric EM     # EM instead of F1
"""
import argparse
import json
import os
import statistics

DATASETS = ["hotpotqa", "2wiki", "newsqa", "triviaqa"]
NAMES = {"hotpotqa": "HotpotQA", "2wiki": "2Wiki", "newsqa": "NewsQA", "triviaqa": "TriviaQA"}
BASELINES = ["Average", "Majority vote", "Best LLM", "Best agent"]
CONFIGS = {"main": "AgentRouter", "A2": "A2: no message passing",
           "A3": "A3: no agent-entity edges", "A4": "A4: CE loss"}


def load(root, ds, name):
    with open(os.path.join(root, ds, name), encoding="utf-8") as f:
        return json.load(f)


def mean_std(xs):
    return f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f}" if len(xs) > 1 else f"{xs[0]:.2f}"


def router_cell(runs, cfg, key, mi):
    xs = [r[key][mi] * 100 for name, r in runs.items() if name.rsplit("_s", 1)[0] == cfg]
    return mean_std(xs) if xs else "–"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--metric", choices=["F1", "EM"], default="F1")
    args = ap.parse_args()
    m, mi = args.metric, (1 if args.metric == "F1" else 0)   # test_at_* = [EM, F1] as fractions

    base = {ds: load(args.results_dir, ds, "baselines.json") for ds in DATASETS}
    a1 = {ds: load(args.results_dir, ds, "ablation_a1.json") for ds in DATASETS}
    runs = {ds: load(args.results_dir, ds, "results.json") for ds in DATASETS}
    header = ["Method"] + [NAMES[d] for d in DATASETS]

    rows = [[b] + [f"{base[d]['test'][b][m]:.2f}" for d in DATASETS] for b in BASELINES]
    rows.append(["AgentRouter, K chosen on val"] + [router_cell(runs[d], "main", "test_at_k", mi) for d in DATASETS])
    rows.append(["AgentRouter, K = 24"] + [router_cell(runs[d], "main", "test_at_all", mi) for d in DATASETS])
    rows.append(["Oracle"] + [f"{base[d]['test']['Oracle'][m]:.2f}" for d in DATASETS])
    print(f"### Main results ({m})\n\n" + table(header, rows) + "\n")

    rows = []
    for cfg, label in CONFIGS.items():
        rows.append([label] + [router_cell(runs[d], cfg, "test_at_k", mi) for d in DATASETS])
        if cfg == "main":
            k = {d: a1[d]["k_selected_on_val"] for d in DATASETS}
            rows.append(["A1: fixed prior, no graph"] + [f"{a1[d]['test'][f'K={k[d]}'][m]:.2f}" for d in DATASETS])
    print(f"### Ablations ({m}, K chosen on val)\n\n" + table(header, rows) + "\n")

    rows = [[NAMES[d]] + [str(sum(r["best_epoch"] == 1 for n, r in runs[d].items())), str(len(runs[d]))]
            for d in DATASETS]
    print("### Runs whose best-validation checkpoint is epoch 1\n\n" + table(["Dataset", "Epoch 1", "Runs"], rows))


if __name__ == "__main__":
    main()
