# Streamlit demo: search a company's 10-K and compare the retrieval models side by side
# run with: uv run streamlit run app.py

import json
import re
from pathlib import Path

import numpy as np

import streamlit as st

import sys
sys.path.append("src")
from helpers import read_jsonl
from models import BM25Search, EmbeddingSearch, LSTMSearch, rank_passages

LSTM_PATH = "models/lstm-2700"        # change if your folder names differ
FINETUNED_PATH = "models/minilm-2700"

st.set_page_config(page_title="10-K Search", layout="wide")


@st.cache_resource
def load():
    passages = read_jsonl("data/passages.jsonl")
    methods = {"BM25 (keywords)": BM25Search(passages),
               "GloVe average": EmbeddingSearch("sentence-transformers/average_word_embeddings_glove.6B.300d", "GloVe average"),
               "MiniLM pretrained": EmbeddingSearch("sentence-transformers/all-MiniLM-L6-v2", "MiniLM pretrained")}
    if Path(LSTM_PATH).exists():
        methods["BiLSTM (trained by me)"] = LSTMSearch(LSTM_PATH)
    if Path(FINETUNED_PATH).exists():
        methods["MiniLM fine-tuned (by me)"] = EmbeddingSearch(FINETUNED_PATH, "MiniLM fine-tuned")
    return passages, methods, {}


passages, methods, cache = load()
# the sentence highlighter uses my fine-tuned model if it exists
highlighter = methods.get("MiniLM fine-tuned (by me)", methods["MiniLM pretrained"])


def best_sentence(text, question):
    # split the passage into sentences and pick the one closest to the question
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]
    if not sentences:
        return text
    vecs = highlighter.encode(sentences + [question], "query")
    return sentences[int(np.argmax(vecs[:-1] @ vecs[-1]))]


def md(text):
    # streamlit reads $...$ as math, so escape dollar signs
    return text.replace("$", "\\$")


test_companies = ["MS", "MA", "NFLX", "KO"]

# labeled test questions: question -> passages that answer it
correct = {}
if Path("data/test_human.jsonl").exists():
    for q in read_jsonl("data/test_human.jsonl"):
        correct[(q["company"], q["question"].rstrip("\\").strip())] = set(q["passage_ids"])

st.title("Searching SEC 10-K filings with deep learning")
search_tab, compare_tab, results_tab = st.tabs(["🔎 Search", "⚖️ Compare models", "📊 Results"])

with search_tab:
    st.write("Ask a question about a company's latest annual report and get the most relevant passages.")
    with st.expander("How it works"):
        st.markdown(
            "- Each 10-K is split into 200-word passages.\n"
            "- The model you pick ranks this company's passages by how well they match your question: "
            "BM25 matches keywords, the other models compare meaning using neural embeddings.\n"
            "- The green box is the sentence in each passage that is closest to your question "
            "(picked by my fine-tuned MiniLM). It is copied from the filing, never generated.\n"
            "- MS, MA, NFLX and KO were held out: no model was trained on their filings.")
    companies = sorted({p["company"] for p in passages})
    c1, c2 = st.columns([1, 3])
    company = c1.selectbox("Company", companies, index=companies.index("NFLX"))
    question = c2.text_input("Question", "What risks come from content licensing costs?")
    method = st.selectbox("Model", list(methods), index=len(methods) - 1)
    if company in test_companies:
        st.caption("This company was held out from training: the models never saw its filing.")
    if question:
        for rank, i in enumerate(rank_passages(methods[method], question, company, passages, cache)[:5], 1):
            text = passages[i]["text"]
            answer = best_sentence(text, question)
            with st.container(border=True):
                st.markdown(f"**#{rank}** · `{passages[i]['id']}`")
                st.success(md(answer))
                with st.expander("Show the full passage"):
                    st.markdown(md(text.replace(answer, f"**{answer}**")))

with compare_tab:
    st.write("Same question, every model: see where keyword search and the neural models disagree.")
    c1, c2 = st.columns([1, 3])
    company2 = c1.selectbox("Company ", test_companies, index=0)
    own = "(type my own question)"
    picked = c2.selectbox("Pick a labeled test question", [own] + [q for c, q in correct if c == company2])
    if picked == own:
        question2 = st.text_input("Question ", "How are equity securities classified by fair value level?")
    else:
        question2 = picked
        st.caption("✅ = a passage labeled as answering this question (labels made by an AI, see report)")
    if question2:
        good = correct.get((company2, question2), set())
        cols = st.columns(len(methods))
        for col, (name, m) in zip(cols, methods.items()):
            top = rank_passages(m, question2, company2, passages, cache)[:3]
            hits = sum(passages[i]["id"] in good for i in top)
            col.markdown(f"**{name}**" + (f"  \n{hits}/3 correct" if good else ""))
            for rank, i in enumerate(top, 1):
                mark = " ✅" if passages[i]["id"] in good else ""
                col.caption(f"#{rank} · {passages[i]['id']}{mark}")
                col.write(md(best_sentence(passages[i]["text"], question2)))

with results_tab:
    for test in ["human", "synthetic"]:
        f = Path(f"results/{test}.json")
        if f.exists():
            res = json.load(open(f, encoding="utf-8"))
            label = "Synthetic test set" if test == "synthetic" else "60-question test set (LLM-labeled)"
            st.subheader(f"{label} (held-out companies)")
            st.table({name: {k: round(v, 3) for k, v in r.items() if k in ["R@1", "R@5", "R@10", "MRR"]}
                      for name, r in res.items()})
    for img in ["main_results.png", "size_sweep.png", "lstm_training.png"]:
        if Path(f"results/{img}").exists():
            st.image(f"results/{img}")
