# loads each retrieval method behind the same two functions:
#   encode(texts, kind)  -> normalized vectors (for the embedding methods)
#   BM25 has its own scores() since it doesn't use vectors

import numpy as np
from helpers import tokenize


class BM25Search:
    name = "BM25"

    def __init__(self, passages):
        from rank_bm25 import BM25Okapi
        self.index = {}
        for company in sorted({p["company"] for p in passages}):
            texts = [tokenize(p["text"]) for p in passages if p["company"] == company]
            self.index[company] = BM25Okapi(texts)

    def scores(self, question, company):
        return self.index[company].get_scores(tokenize(question))


class EmbeddingSearch:
    # GloVe average, pretrained MiniLM and fine-tuned MiniLM all load this way
    def __init__(self, path, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(path)
        self.name = name

    def encode(self, texts, kind="passage"):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True)


class LSTMSearch:
    name = "BiLSTM"

    def __init__(self, path):
        import torch
        from lstm_model import load_lstm
        self.torch = torch
        self.model, self.vocab = load_lstm(path)

    def encode(self, texts, kind="passage"):
        max_len = 32 if kind == "query" else 256
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 256):
                out.append(self.model(self.vocab.encode(texts[i:i + 256], max_len)).numpy())
        return np.concatenate(out)


def load_all(passages, lstm_path=None, finetuned_path=None):
    methods = [
        BM25Search(passages),
        EmbeddingSearch("sentence-transformers/average_word_embeddings_glove.6B.300d", "GloVe average"),
        EmbeddingSearch("sentence-transformers/all-MiniLM-L6-v2", "MiniLM pretrained"),
    ]
    if lstm_path:
        methods.append(LSTMSearch(lstm_path))
    if finetuned_path:
        methods.append(EmbeddingSearch(finetuned_path, "MiniLM fine-tuned"))
    return methods


def rank_passages(method, question, company, passages, cache):
    # returns the indexes (into passages) of this company's passages, best first
    idx = [i for i, p in enumerate(passages) if p["company"] == company]
    if isinstance(method, BM25Search):
        scores = method.scores(question, company)
    else:
        key = (method.name, company)
        if key not in cache:
            cache[key] = method.encode([passages[i]["text"] for i in idx], "passage")
        scores = cache[key] @ method.encode([question], "query")[0]
    return [idx[j] for j in np.argsort(-scores)]
