# makes the figures and error-analysis files for the report -> results/
# usage: uv run python src/analysis.py models/lstm-2700

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from helpers import read_jsonl

out = Path("results")
order = ["BM25", "GloVe average", "BiLSTM", "MiniLM pretrained", "MiniLM fine-tuned"]
colors = ["#9e9e9e", "#8fb3d9", "#4a7fb5", "#e3a35b", "#c4572a"]
test_files = {"synthetic": "data/test_synthetic.jsonl", "human": "data/test_human.jsonl"}

# 1) main results: MRR with 95% confidence intervals, one panel per test set
available = [t for t in test_files if (out / f"{t}.json").exists()]
fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 4), squeeze=False)
for ax, test in zip(axes[0], available):
    res = json.load(open(out / f"{test}.json", encoding="utf-8"))
    names = [m for m in order if m in res]
    mrr = [res[m]["MRR"] for m in names]
    err = [[res[m]["MRR"] - res[m]["MRR_95CI"][0] for m in names],
           [res[m]["MRR_95CI"][1] - res[m]["MRR"] for m in names]]
    ax.bar(names, mrr, yerr=err, capsize=4, color=colors[:len(names)])
    label = "synthetic test set" if test == "synthetic" else "60-question test set (LLM-labeled)"
    ax.set_title(f"{label} (n={len(res[names[0]]['ranks'])})")
    ax.set_ylabel("MRR (higher is better)")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.savefig(out / "main_results.png", dpi=150)
print("saved main_results.png")

# 2) LSTM training curve: training loss keeps falling but validation stops improving = overfitting
if len(sys.argv) > 1:
    hist = json.load(open(Path(sys.argv[1]) / "history.json", encoding="utf-8"))
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], "o-", color="#4a7fb5")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("training loss", color="#4a7fb5")
    ax2 = ax1.twinx()
    ax2.plot([h["epoch"] for h in hist], [h["val_mrr"] for h in hist], "s-", color="#c4572a")
    ax2.set_ylabel("validation MRR", color="#c4572a")
    plt.title("BiLSTM training")
    plt.tight_layout()
    plt.savefig(out / "lstm_training.png", dpi=150)
    print("saved lstm_training.png")

# 3) error analysis files
passages = {p["id"]: p for p in read_jsonl("data/passages.jsonl")}
for test in available:
    res = json.load(open(out / f"{test}.json", encoding="utf-8"))
    questions = read_jsonl(test_files[test])

    # results per company
    print(f"\n[{test}] MRR per company")
    for company in sorted({q["company"] for q in questions}):
        idx = [i for i, q in enumerate(questions) if q["company"] == company]
        row = "  ".join(f"{m}: {np.mean([1 / res[m]['ranks'][i] for i in idx]):.2f}" for m in order if m in res)
        print(f"  {company} ({len(idx)} q)  {row}")

    # questions where the best model still fails (rank > 10) -> I read these and categorize why
    best = "MiniLM fine-tuned" if "MiniLM fine-tuned" in res else "MiniLM pretrained"
    with open(out / f"errors_{test}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "question", f"rank_{best}", "rank_BM25", "correct_passage", "my_category"])
        for i, q in enumerate(questions):
            if res[best]["ranks"][i] > 10:
                pid = (q.get("passage_ids") or [q.get("passage_id")])[0]
                w.writerow([q["company"], q["question"], res[best]["ranks"][i], res["BM25"]["ranks"][i],
                            passages[pid]["text"][:300], ""])

    # where deep learning beats keywords and the other way round
    b, f_ = np.array(res["BM25"]["ranks"]), np.array(res[best]["ranks"])
    print(f"[{test}] {best} top-5 but BM25 not: {int(((f_ <= 5) & (b > 5)).sum())}, "
          f"BM25 top-5 but {best} not: {int(((b <= 5) & (f_ > 5)).sum())}")
print("\nerror files saved in results/ - open them and fill in 'my_category'")
