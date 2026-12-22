# turns my labels into the human test set: each question + all passages I marked as correct
# questions where no candidate answered it are dropped (and counted, for the report)

import json
from collections import defaultdict

pool = [json.loads(l) for l in open("data/pool.jsonl", encoding="utf-8")]
labels = json.load(open("data/labels.json", encoding="utf-8"))

questions = {}
correct = defaultdict(list)
for r in pool:
    questions[r["qid"]] = {"question": r["question"], "company": r["company"]}
    if labels.get(f"{r['qid']}|{r['passage_id']}") == 1:
        correct[r["qid"]].append(r["passage_id"])

kept = 0
with open("data/test_human.jsonl", "w", encoding="utf-8") as out:
    for qid, q in questions.items():
        if correct[qid]:
            out.write(json.dumps({**q, "passage_ids": correct[qid]}) + "\n")
            kept += 1
print(kept, "of", len(questions), "questions have at least one correct passage")
print("average correct passages per question:", round(sum(map(len, correct.values())) / max(kept, 1), 2))
