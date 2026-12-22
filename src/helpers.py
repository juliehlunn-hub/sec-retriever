# small helper functions used by the other scripts

import json
import random
import re

import numpy as np


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text):
    # lowercase words and numbers, used by BM25 and the LSTM
    return re.findall(r"[a-z0-9]+", text.lower())


def train_val_split(pairs, val_fraction=0.1):
    # 10% of the training pairs are kept aside to pick the best epoch / settings
    # (we never look at the test set for that)
    pairs = pairs[:]
    random.Random(0).shuffle(pairs)
    n_val = int(len(pairs) * val_fraction)
    return pairs[n_val:], pairs[:n_val]


def get_ranks(Q, P, questions, passages):
    # for each question, rank only the passages of that question's company
    # and return the position of the first correct passage (1 = top)
    # Q and P are normalized vectors, so dot product = cosine similarity
    companies = np.array([p["company"] for p in passages])
    ids = np.array([p["id"] for p in passages])
    ranks = []
    for q_vec, q in zip(Q, questions):
        mask = companies == q["company"]
        scores = P[mask] @ q_vec
        ranked_ids = ids[mask][np.argsort(-scores)]
        correct = set(q["passage_ids"]) if "passage_ids" in q else {q["passage_id"]}
        for pos, pid in enumerate(ranked_ids):
            if pid in correct:
                ranks.append(pos + 1)
                break
    return np.array(ranks)


def get_metrics(ranks):
    ranks = np.array(ranks)
    return {
        "R@1": float(np.mean(ranks <= 1)),    # correct passage is the top result
        "R@5": float(np.mean(ranks <= 5)),    # ... in the top 5
        "R@10": float(np.mean(ranks <= 10)),  # ... in the top 10
        "MRR": float(np.mean(1 / ranks)),     # average of 1/rank
    }


def bootstrap_ci(ranks, n=2000):
    # 95% confidence interval for MRR by resampling the questions
    rng = np.random.default_rng(0)
    ranks = np.array(ranks)
    values = []
    for _ in range(n):
        sample = ranks[rng.integers(0, len(ranks), len(ranks))]
        values.append(np.mean(1 / sample))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
