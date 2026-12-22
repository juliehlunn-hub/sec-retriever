# Streamlit demo: search a company's 10-K and compare the retrieval models side by side
# run with: uv run streamlit run app.py

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.append("src")
from helpers import read_jsonl
from models import BM25Search, EmbeddingSearch, LSTMSearch, rank_passages

LSTM_PATH = "models/lstm-2700"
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
test_companies = ["MS", "MA", "NFLX", "KO"]
companies = sorted({p["company"] for p in passages})

st.title("Searching SEC 10-K filings with deep learning")
search_tab, compare_tab, results_tab = st.tabs(["🔎 Search", "⚖️ Compare models", "📊 Results"])

with search_tab:
    st.write("Ask a question about a company's latest annual report and get the most relevant passages.")
    c1, c2 = st.columns([1, 3])
    company = c1.selectbox("Company", companies, index=companies.index("NFLX"))
    question = c2.text_input("Question", "What risks come from content licensing costs?")
    method = st.selectbox("Model", list(methods), index=len(methods) - 1)
    if company in test_companies:
        st.caption("This company was held out from training: the models never saw its filing.")
    if question:
        for rank, i in enumerate(rank_passages(methods[method], question, company, passages, cache)[:5], 1):
            with st.container(border=True):
                st.markdown(f"**#{rank}** · `{passages[i]['id']}`")
                st.write(passages[i]["text"])

with compare_tab:
    st.write("Same question, every model: see where keyword search and the neural models disagree.")
    c1, c2 = st.columns([1, 3])
    company2 = c1.selectbox("Company ", companies, index=companies.index("MS"))
    question2 = c2.text_input("Question ", "How are equity securities classified by fair value level?")
    if question2:
        cols = st.columns(len(methods))
        for col, (name, m) in zip(cols, methods.items()):
            col.markdown(f"**{name}**")
            for rank, i in enumerate(rank_passages(m, question2, company2, passages, cache)[:3], 1):
                col.caption(f"#{rank} · {passages[i]['id']}")
                col.write(passages[i]["text"][:300] + "...")

with results_tab:
    for test in ["human", "synthetic"]:
        f = Path(f"results/{test}.json")
        if f.exists():
            res = json.load(open(f, encoding="utf-8"))
            st.subheader(f"{test.capitalize()} test set (held-out companies)")
            st.table({name: {k: round(v, 3) for k, v in r.items() if k in ["R@1", "R@5", "R@10", "MRR"]}
                      for name, r in res.items()})
    for img in ["main_results.png", "lstm_training.png"]:
        if Path(f"results/{img}").exists():
            st.image(f"results/{img}")
