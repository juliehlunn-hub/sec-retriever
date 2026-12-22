# builds the list of passages to label for my test questions ("pooling")
# for each question, take the top 5 passages from EVERY method and merge them,
# so the correct answers aren't chosen by one method only (that would bias the test)
# usage: uv run python src/make_pool.py models/lstm-2700 models/minilm-2700

import json
import random
import sys

from helpers import read_jsonl
from models import load_all, rank_passages

test_companies = ["MS", "MA", "NFLX", "KO"]
top_k = 5

passages = [p for p in read_jsonl("data/passages.jsonl") if p["company"] in test_companies]
methods = load_all(passages, sys.argv[1], sys.argv[2])

# read my questions (split on the first comma so commas inside a question are fine)
questions = []
with open("data/human_questions.csv", encoding="utf-8-sig") as f:
    next(f)  # header line
    for line in f:
        if "," not in line:
            continue
        company, question = line.strip().split(",", 1)
        company = company.strip().upper()
        if company in test_companies and question.strip():
            questions.append({"qid": len(questions), "company": company, "question": question.strip()})
print(len(questions), "questions")

cache = {}
pool = []
for q in questions:
    candidates = set()
    for m in methods:
        order = rank_passages(m, q["question"], q["company"], passages, cache)
        candidates.update(order[:top_k])
    candidates = list(candidates)
    random.Random(q["qid"]).shuffle(candidates)  # shuffled so I can't tell which method found what
    for i in candidates:
        pool.append({**q, "passage_id": passages[i]["id"], "text": passages[i]["text"]})

with open("data/pool.jsonl", "w", encoding="utf-8") as out:
    for row in pool:
        out.write(json.dumps(row) + "\n")
print(len(pool), "question-passage pairs to label, saved to data/pool.jsonl")
