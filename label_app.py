# small Streamlit page for labeling: shows one question + one candidate passage,
# I click whether the passage answers the question. Labels are saved after every click.
# run with: uv run streamlit run label_app.py

import json
from pathlib import Path

import streamlit as st

pool = [json.loads(l) for l in open("data/pool.jsonl", encoding="utf-8")]
labels_file = Path("data/labels.json")
labels = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else {}

todo = [r for r in pool if f"{r['qid']}|{r['passage_id']}" not in labels]
st.title("Label passages")
st.progress(1 - len(todo) / len(pool), text=f"{len(pool) - len(todo)} / {len(pool)} labeled")

if not todo:
    st.success("All done! Now run: uv run python src/build_human_test.py")
    st.stop()

row = todo[0]
st.subheader(f"{row['company']}: {row['question']}")
st.write(row["text"])


def save(value):
    labels[f"{row['qid']}|{row['passage_id']}"] = value
    labels_file.write_text(json.dumps(labels, indent=1), encoding="utf-8")


col1, col2 = st.columns(2)
col1.button("✅ Answers the question", on_click=save, args=(1,), use_container_width=True)
col2.button("❌ Does not answer it", on_click=save, args=(0,), use_container_width=True)
