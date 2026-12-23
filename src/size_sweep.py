# training-size experiment: how much synthetic training data does each trained model need?
# retrains the BiLSTM and fine-tunes MiniLM on 250 / 500 / 1000 pairs and scores them on both test sets.
# the "all pairs" point (2,700) is taken from my main results, so the released models are not retrained.
# usage: uv run python src/size_sweep.py   (run evaluate.py first; takes 1-2 hours on a laptop CPU)
# if it gets interrupted, run the same command again: finished sizes are skipped
# output: results/size_sweep.json and results/size_sweep.png

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helpers import read_jsonl, get_metrics, train_val_split
from models import EmbeddingSearch, LSTMSearch, rank_passages

sizes = [int(a) for a in sys.argv[1:]] or [250, 500, 1000]
test_companies = ["MS", "MA", "NFLX", "KO"]
passages = [p for p in read_jsonl("data/passages.jsonl") if p["company"] in test_companies]
test_files = {"synthetic": "data/test_synthetic.jsonl", "human": "data/test_human.jsonl"}
test_sets = {name: read_jsonl(path) for name, path in test_files.items() if Path(path).exists()}
names = {"lstm": "BiLSTM", "minilm": "MiniLM fine-tuned"}


def score(method, questions):
    cache, ranks = {}, []
    for q in questions:
        correct = set(q["passage_ids"]) if "passage_ids" in q else {q["passage_id"]}
        ids = [passages[i]["id"] for i in rank_passages(method, q["question"], q["company"], passages, cache)]
        ranks.append(next(pos + 1 for pos, pid in enumerate(ids) if pid in correct))
    return get_metrics(ranks)


# the full-data point comes from evaluate.py (same models, same test sets)
n_full = len(train_val_split(read_jsonl("data/train_pairs.jsonl"))[0])   # same split as the training scripts
results = []
for test in test_sets:
    main = json.load(open(f"results/{test}.json", encoding="utf-8"))
    for prefix, name in names.items():
        results.append({"model": prefix, "n_train": n_full, "test": test, "MRR": main[name]["MRR"]})

# resume: keep the sizes that already finished in an earlier (interrupted) run
if Path("results/size_sweep.json").exists():
    old = json.load(open("results/size_sweep.json", encoding="utf-8"))
    results += [r for r in old if r["n_train"] != n_full]

for n in sizes:
    for script, prefix in [("src/train_lstm.py", "lstm"), ("src/train_minilm.py", "minilm")]:
        if any(r["model"] == prefix and r["n_train"] == n for r in results):
            print(f"{prefix} on {n} pairs already done, skipping", flush=True)
            continue
        print(f"training {prefix} on {n} pairs ...", flush=True)
        run = subprocess.run([sys.executable, script, str(n)], capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit(run.stderr)
        folder = [line for line in run.stdout.splitlines() if line.startswith("saved to")][-1].split()[2]
        method = LSTMSearch(folder) if prefix == "lstm" else EmbeddingSearch(folder, names[prefix])
        for test, questions in test_sets.items():
            m = score(method, questions)
            results.append({"model": prefix, "n_train": n, "test": test, "MRR": m["MRR"]})
            print(f"  {prefix} n={n} {test}: MRR {m['MRR']:.3f}", flush=True)
        json.dump(results, open("results/size_sweep.json", "w", encoding="utf-8"), indent=1)

# plot: MRR vs number of training pairs, with the pretrained MiniLM (0 training pairs) as a dashed line
fig, axes = plt.subplots(1, len(test_sets), figsize=(5.5 * len(test_sets), 4), squeeze=False)
for ax, test in zip(axes[0], test_sets):
    for prefix, color in [("lstm", "#4a7fb5"), ("minilm", "#c4572a")]:
        rows = sorted([r for r in results if r["model"] == prefix and r["test"] == test], key=lambda r: r["n_train"])
        ax.plot([r["n_train"] for r in rows], [r["MRR"] for r in rows], "o-", color=color, label=names[prefix])
    main = json.load(open(f"results/{test}.json", encoding="utf-8"))
    ax.axhline(main["MiniLM pretrained"]["MRR"], color="#e3a35b", ls="--", label="MiniLM pretrained (0 pairs)")
    ax.axhline(main["BM25"]["MRR"], color="#9e9e9e", ls=":", label="BM25")
    ax.set_xscale("log")
    sizes_shown = sorted({r["n_train"] for r in results})
    ax.set_xticks(sizes_shown, [f"{n:,}" for n in sizes_shown])
    ax.minorticks_off()
    ax.set_xlabel("synthetic training pairs (log scale)")
    ax.set_ylabel("MRR (higher is better)")
    title = "synthetic test set" if test == "synthetic" else "60-question test set (LLM-labeled)"
    ax.set_title(f"{title}, n={len(test_sets[test])}")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/size_sweep.png", dpi=150)
print("saved results/size_sweep.json and results/size_sweep.png")
