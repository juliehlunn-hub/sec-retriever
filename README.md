# Searching SEC 10-K filings with deep learning

Final project for Deep Learning & AI (Columbia). The project compares five ways of finding the passage in a company's 10-K annual report that answers a question: BM25 keyword search, averaged GloVe word vectors, a BiLSTM dual encoder trained from scratch, pretrained MiniLM, and MiniLM fine-tuned on synthetic question-passage pairs. A Streamlit app lets you search the filings, see the sentence that best answers the question, and compare the models side by side.

## Data
- Latest 10-K filing for 19 companies from SEC EDGAR (https://www.sec.gov/edgar/search/), downloaded with `src/download_10k.py`: AAPL, AMZN, AXP, BAC, BLK, C, GOOGL, GS, JPM, KO, MA, META, MS, MSFT, NFLX, NVDA, PYPL, V, WFC.
- Split into 200-word passages with 50-word overlap: 9,398 passages.
- MS, MA, NFLX and KO are held out completely. No model is trained on them.
- Training data: synthetic questions written by doc2query (T5) for passages from the 15 training companies.
- Test sets: (1) synthetic questions for the 4 held-out companies, and (2) 60 questions drafted with an LLM and reviewed by me. For (2), candidate passages were pooled from the top 5 results of every model (851 question-passage pairs). **The relevance labels were assigned by an AI (Claude), not by a person**, using the rule "relevant if the question can be answered from this passage alone".

## Results (60-question test set, MRR with 95% bootstrap CI)
| Model | MRR |
|---|---|
| BM25 | 0.682 (0.583–0.776) |
| GloVe average | 0.579 (0.474–0.688) |
| BiLSTM (trained from scratch) | 0.511 (0.418–0.602) |
| MiniLM pretrained | 0.752 (0.664–0.838) |
| MiniLM fine-tuned | 0.786 (0.698–0.866) |

All metrics (R@1, R@5, R@10, MRR) for both test sets, figures and the error analysis are in `results/`.

## Quick start (with my trained models)
1. Download `models.zip` from the [v1.0 release](https://github.com/juliehlunn-hub/sec-retriever/releases/tag/v1.0) and unzip it into the project folder, so you get `models/lstm-2700` and `models/minilm-2700`. (The zip was made on Windows. On macOS/Linux, `unzip models.zip` works but prints a harmless warning about backslashes.)
2. Run:
   ```
   uv sync
   uv run streamlit run app.py
   ```

The evaluation can also be reproduced without retraining: `uv run python src/evaluate.py models/lstm-2700 models/minilm-2700`. On a different operating system, BM25 may break ties between equal scores in a different order, which can change a few BM25 ranks and the third decimal of some BM25 metrics. All other numbers reproduce exactly.

## How to run
Requires Python 3.12+ and uv. Run from the project folder:
```
uv sync
uv run python src/download_10k.py
uv run python src/chunk.py
uv run python src/make_questions.py
uv run python src/train_lstm.py
uv run python src/train_minilm.py
uv run python src/make_pool.py models/lstm-2700 models/minilm-2700
uv run streamlit run label_app.py
uv run python src/build_human_test.py
uv run python src/evaluate.py models/lstm-2700 models/minilm-2700
uv run python src/analysis.py models/lstm-2700
uv run python src/significance.py
uv run python src/size_sweep.py
uv run streamlit run app.py
```
Trained models are not included in the repository because of their size. Download them from the release (see Quick start) or run the two training scripts to recreate them.

Notes:
- `src/download_10k.py` sends a contact e-mail in its User-Agent, as SEC EDGAR requires. Replace it with your own before downloading.
- The labeling step (`label_app.py`) is interactive. The finished labels are already in `data/labels.json`, so it can be skipped.
- `src/analysis.py` rewrites `results/errors_*.csv`. The `my_category` column in `results/errors_human.csv` was filled in by hand, so back it up before re-running.

## Use of AI tools
This project was developed with the assistance of a coding agent (Claude), in line with the course guidelines.
- **Implementation:** The agent generated most of the code. I executed all scripts on my own machine, reviewed the code, and verified the outputs at each step.
- **Design:** Methodological choices (held-out companies, the set of models compared, pooled relevance labeling, evaluation metrics) were discussed with the agent; final decisions were mine.
- **Test data:** The 60 test questions were drafted by an LLM and reviewed by me. Relevance labels for the 851 pooled question-passage pairs were assigned by Claude using a fixed rule (see Data).
- **Analysis:** The agent suggested error categories; I examined the failure cases and interpreted the results.

## Sources
- SEC EDGAR 10-K filings: https://www.sec.gov/edgar/search/
- doc2query/msmarco-t5-base-v1: https://huggingface.co/doc2query/msmarco-t5-base-v1
- GloVe vectors: https://huggingface.co/sentence-transformers/average_word_embeddings_glove.6B.300d
- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- BM25 via rank-bm25: https://pypi.org/project/rank-bm25/
