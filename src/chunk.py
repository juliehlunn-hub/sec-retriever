# splits each 10-K into passages of ~200 words
# passages overlap by 50 words so an answer isn't cut in half at a boundary

import json
import re
from pathlib import Path

size = 200
overlap = 50

passages = []
for f in sorted(Path("data/raw").glob("*.txt")):
    text = f.read_text(encoding="utf-8")
    words = re.sub(r"\s+", " ", text).split()

    for i, start in enumerate(range(0, len(words), size - overlap)):
        chunk_words = words[start:start + size]
        if len(chunk_words) < 40:
            continue  # leftover bit at the end

        # skip junk like number tables and XBRL tags:
        # a normal passage is mostly real words
        real_words = sum(w.isalpha() for w in chunk_words) / len(chunk_words)
        chunk = " ".join(chunk_words)
        if real_words < 0.6 or "http://" in chunk:
            continue

        passages.append({"id": f.stem + "_" + str(i), "company": f.stem, "text": chunk})

with open("data/passages.jsonl", "w", encoding="utf-8") as out:
    for p in passages:
        out.write(json.dumps(p) + "\n")

print(len(passages), "passages")