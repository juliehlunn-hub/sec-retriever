# paired significance tests between models, on the same test questions
# usage: uv run python src/significance.py   (run evaluate.py first)
#
# for each pair of models I look at the difference in reciprocal rank (1/rank) per question.
# - randomization test (Smucker et al. 2007): randomly swap the two models' scores per question
#   many times and count how often the MRR difference is at least as big as the real one -> p-value
# - bootstrap: resample questions to get a 95% confidence interval for the MRR difference
# - Holm correction because I run several tests per test set

import json
from pathlib import Path

import numpy as np

# the comparisons from my research questions (planned in my outline before the evaluation);
# note: this significance test itself was added after I had seen the main results
pairs = [
    ("MiniLM fine-tuned", "MiniLM pretrained"),  # does fine-tuning help?
    ("MiniLM fine-tuned", "BM25"),               # best deep model vs keyword baseline
    ("MiniLM pretrained", "BM25"),
    ("MiniLM pretrained", "BiLSTM"),             # pretraining vs training from scratch
    ("BiLSTM", "GloVe average"),                 # does word order help?
    ("BiLSTM", "BM25"),
]
n_iter = 10000
rng = np.random.default_rng(0)
out = {}


def holm(pvalues):
    # Holm-Bonferroni: multiply the smallest p by m, the next by m-1, ... and keep them increasing
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running_max = 0
    for k, i in enumerate(order):
        running_max = max(running_max, min(1, (m - k) * pvalues[i]))
        adjusted[i] = running_max
    return adjusted


for test in ["synthetic", "human"]:
    f = Path(f"results/{test}.json")
    if not f.exists():
        continue
    res = json.load(open(f, encoding="utf-8"))
    rows = []
    for a, b in pairs:
        if a not in res or b not in res:
            continue
        d = 1 / np.array(res[a]["ranks"]) - 1 / np.array(res[b]["ranks"])  # per-question difference
        real = d.mean()

        # randomization test: flip the sign of each question's difference at random
        signs = rng.choice([-1, 1], size=(n_iter, len(d)))
        count = np.sum(np.abs((signs * d).mean(axis=1)) >= abs(real))
        p = (count + 1) / (n_iter + 1)  # +1 so the p-value is never exactly 0

        # bootstrap CI of the difference
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append({"A": a, "B": b, "diff": float(real), "CI": [float(low), float(high)], "p": float(p)})

    adjusted = holm(np.array([r["p"] for r in rows]))
    print(f"\n[{test}, {len(res[pairs[0][0]]['ranks'])} questions] MRR difference A - B with 95% CI, "
          f"randomization-test p, Holm-adjusted p")
    for r, p_adj in zip(rows, adjusted):
        r["p_holm"] = float(p_adj)
        r["significant"] = bool(p_adj < 0.05)
        print(f"  {r['A']:18s} vs {r['B']:18s} {r['diff']:+.3f} ({r['CI'][0]:+.3f} to {r['CI'][1]:+.3f})  "
              f"p = {r['p']:.4f}  p_holm = {p_adj:.4f}  {'significant' if r['significant'] else 'not significant'}")
    out[test] = rows

json.dump(out, open("results/significance.json", "w", encoding="utf-8"), indent=1)
print("\nsaved results/significance.json")
