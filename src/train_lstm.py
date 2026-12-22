# trains the BiLSTM dual encoder with a contrastive loss
# usage: uv run python src/train_lstm.py [number of training pairs]

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from helpers import read_jsonl, train_val_split, get_ranks, get_metrics
from lstm_model import Vocab, LSTMEncoder, load_glove

n = int(sys.argv[1]) if len(sys.argv) > 1 else None
epochs = 15
batch_size = 64
lr = 1e-3
scale = 20.0   # 1/temperature, same value MiniLM's loss uses
torch.manual_seed(0)

passages = read_jsonl("data/passages.jsonl")
text_of = {p["id"]: p["text"] for p in passages}
train, val = train_val_split(read_jsonl("data/train_pairs.jsonl"))
train = train[:n]
train_companies = {q["company"] for q in train + val}
train_passages = [p for p in passages if p["company"] in train_companies]

# vocabulary only from training companies, so no test-company text is seen
vocab = Vocab.build([q["question"] for q in train] + [p["text"] for p in train_passages])
model = LSTMEncoder(len(vocab.words))
load_glove(model, vocab)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)


def encode(texts, max_len):
    model.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            vecs.append(model(vocab.encode(texts[i:i + 256], max_len)))
    return torch.cat(vecs).numpy()


def validation_mrr():
    P = encode([p["text"] for p in train_passages], 256)
    Q = encode([q["question"] for q in val], 32)
    return get_metrics(get_ranks(Q, P, val, train_passages))["MRR"]


folder = Path("models/lstm-" + str(len(train)))
folder.mkdir(parents=True, exist_ok=True)
best = -1
history = []
for epoch in range(1, epochs + 1):
    start = time.time()
    model.train()
    order = np.random.default_rng(epoch).permutation(len(train))
    losses = []
    for i in range(0, len(train), batch_size):
        batch = [train[j] for j in order[i:i + batch_size]]
        q = model(vocab.encode([b["question"] for b in batch], 32))
        p = model(vocab.encode([text_of[b["passage_id"]] for b in batch], 256))
        # similarity of every question with every passage in the batch;
        # the right passage is on the diagonal, the rest act as negatives
        logits = scale * q @ p.T
        loss = F.cross_entropy(logits, torch.arange(len(batch)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    mrr = validation_mrr()
    history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mrr": mrr})
    print(f"epoch {epoch}: loss {np.mean(losses):.3f}, val MRR {mrr:.3f} ({time.time() - start:.0f}s)")
    if mrr > best:   # keep the epoch with the best validation score (early stopping)
        best = mrr
        torch.save(model.state_dict(), folder / "model.pt")

json.dump(vocab.words, open(folder / "vocab.json", "w", encoding="utf-8"))
json.dump(history, open(folder / "history.json", "w", encoding="utf-8"), indent=1)
print("saved to", folder, "- best val MRR", round(best, 3))
