# makes synthetic training data: for a sample of passages, a T5 model
# (doc2query) writes a question that the passage answers.
# 4 companies are held out completely for testing so nothing from
# their filings is ever used in training (no leakage between train and test)

import json
import random

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

test_companies = ["MS", "MA", "NFLX", "KO"]  # a bank, payments, media, consumer
n_train = 3000
n_test = 400
batch_size = 16

passages = []
with open("data/passages.jsonl", encoding="utf-8") as f:
    for line in f:
        passages.append(json.loads(line))

random.seed(42)
torch.manual_seed(42)
train_pool = [p for p in passages if p["company"] not in test_companies]
test_pool = [p for p in passages if p["company"] in test_companies]
todo = [("train", p) for p in random.sample(train_pool, n_train)]
todo += [("test", p) for p in random.sample(test_pool, n_test)]

# doc2query = T5 encoder-decoder trained to write the search query for a passage
model_name = "doc2query/msmarco-t5-base-v1"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)
model.eval()

results = {"train": [], "test": []}
for i in range(0, len(todo), batch_size):
    batch = todo[i:i + batch_size]
    texts = [p["text"] for _, p in batch]
    inputs = tokenizer(texts, max_length=320, truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_length=48, do_sample=True, top_p=0.95)
    questions = tokenizer.batch_decode(output, skip_special_tokens=True)

    for (split, p), q in zip(batch, questions):
        results[split].append({"question": q, "passage_id": p["id"], "company": p["company"]})
    print(i + len(batch), "/", len(todo))

for split, fname in [("train", "data/train_pairs.jsonl"), ("test", "data/test_synthetic.jsonl")]:
    with open(fname, "w", encoding="utf-8") as out:
        for row in results[split]:
            out.write(json.dumps(row) + "\n")
print("done")