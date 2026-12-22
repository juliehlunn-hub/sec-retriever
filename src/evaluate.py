# evaluates every method on the held-out test companies
# usage: uv run python src/evaluate.py [lstm folder] [fine-tuned minilm folder]
# example: uv run python src/evaluate.py models/lstm-2700 models/minilm-2700

import json
import sys
from pathlib import Path

from helpers import read_jsonl, get_metrics, bootstrap_ci
from models import load_all, rank_passages

test_companies = ["MS", "MA", "NFLX", "KO"]
passages = [p for p in read_jsonl("data/passages.jsonl") if p["company"] in test_companies]

lstm_path = sys.argv[1] if len(sys.argv) > 1 else None
finetuned_path = sys.argv[2] if len(sys.argv) > 2 else None
methods = load_all(passages, lstm_path, finetuned_path)

test_sets = {"synthetic": "data/test_synthetic.jsonl", "human": "data/test_human.jsonl"}
Path("results").mkdir(exist_ok=True)

for test_name, path in test_sets.items():
    if not Path(path).exists():
        print("skipping", test_name, "(file not found yet)")
        continue
    questions = read_jsonl(path)
    results = {}
    cache = {}
    for m in methods:
        ranks = []
        for q in questions:
            correct = set(q["passage_ids"]) if "passage_ids" in q else {q["passage_id"]}
            order = rank_passages(m, q["question"], q["company"], passages, cache)
            ranked_ids = [passages[i]["id"] for i in order]
            ranks.append(next(pos + 1 for pos, pid in enumerate(ranked_ids) if pid in correct))
        scores = get_metrics(ranks)
        low, high = bootstrap_ci(ranks)
        scores["MRR_95CI"] = [low, high]
        scores["ranks"] = ranks
        results[m.name] = scores
        print(f"[{test_name}] {m.name:18s} R@1 {scores['R@1']:.3f}  R@5 {scores['R@5']:.3f}  "
              f"R@10 {scores['R@10']:.3f}  MRR {scores['MRR']:.3f} (95% CI {low:.3f}-{high:.3f})")
    json.dump(results, open(f"results/{test_name}.json", "w", encoding="utf-8"), indent=1)
