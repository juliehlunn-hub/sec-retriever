# BiLSTM dual encoder: the same network encodes questions and passages
# words -> embeddings (GloVe init) -> bidirectional LSTM -> average over words -> linear -> normalize

from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers import tokenize

PAD = 0
UNK = 1


class Vocab:
    def __init__(self, words):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}

    @classmethod
    def build(cls, texts, max_size=30000, min_count=2):
        counts = Counter()
        for t in texts:
            counts.update(tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_count]
        return cls(["<pad>", "<unk>"] + words)

    def encode(self, texts, max_len):
        # turn texts into a padded tensor of word ids
        ids = []
        for t in texts:
            row = [self.index.get(w, UNK) for w in tokenize(t)][:max_len]
            ids.append(row if row else [UNK])
        longest = max(len(r) for r in ids)
        return torch.tensor([r + [PAD] * (longest - len(r)) for r in ids])


class LSTMEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim=300, hidden=256, out_dim=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.1)
        self.out = nn.Linear(2 * hidden, out_dim)

    def forward(self, ids):
        mask = (ids != PAD).unsqueeze(-1).float()
        h, _ = self.lstm(self.dropout(self.emb(ids)))     # one vector per word
        avg = (h * mask).sum(1) / mask.sum(1).clamp(min=1)  # average, ignoring padding
        return F.normalize(self.out(avg), dim=-1)


def load_glove(model, vocab):
    # start the embedding layer from pretrained GloVe vectors
    # (taken from the sentence-transformers GloVe model so we don't need another download)
    from sentence_transformers import SentenceTransformer
    glove = SentenceTransformer("sentence-transformers/average_word_embeddings_glove.6B.300d")[0]
    glove_index = {w: i for i, w in enumerate(glove.tokenizer.vocab)}
    glove_vectors = glove.emb_layer.weight.data
    found = 0
    with torch.no_grad():
        for w, i in vocab.index.items():
            if w in glove_index:
                model.emb.weight[i] = glove_vectors[glove_index[w]]
                found += 1
    print("words found in GloVe:", found, "of", len(vocab.words))


def load_lstm(folder):
    import json
    from pathlib import Path
    words = json.load(open(Path(folder) / "vocab.json", encoding="utf-8"))
    vocab = Vocab(words)
    model = LSTMEncoder(len(words))
    model.load_state_dict(torch.load(Path(folder) / "model.pt"))
    model.eval()
    return model, vocab
