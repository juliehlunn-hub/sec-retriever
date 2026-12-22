# fine-tunes the pretrained MiniLM transformer on our question-passage pairs
# loss: MultipleNegativesRankingLoss = same in-batch contrastive loss as the LSTM
# usage: uv run python src/train_minilm.py [number of training pairs]

import sys

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss

from helpers import read_jsonl, train_val_split

n = int(sys.argv[1]) if len(sys.argv) > 1 else None

text_of = {p["id"]: p["text"] for p in read_jsonl("data/passages.jsonl")}
train, val = train_val_split(read_jsonl("data/train_pairs.jsonl"))  # same split as the LSTM
train = train[:n]
data = Dataset.from_dict({
    "anchor": [t["question"] for t in train],
    "positive": [text_of[t["passage_id"]] for t in train],
})

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
folder = "models/minilm-" + str(len(train))
args = SentenceTransformerTrainingArguments(
    output_dir=folder,
    num_train_epochs=2,
    per_device_train_batch_size=32,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    seed=0,
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                                     loss=MultipleNegativesRankingLoss(model))
trainer.train()
model.save(folder)
print("saved to", folder)
