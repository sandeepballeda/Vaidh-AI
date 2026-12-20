import json
import re
from pathlib import Path

ROOT = Path("Applied_AI_Student_Pack/data/clean_corpus")

OUTPUT = Path("data/reranker/train_passages.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(ROOT / "splits.jsonl", encoding="utf-8") as f:
    splits = {
        row["document_id"]: row["split"]
        for row in map(json.loads, f)
    }

documents = 0
passages = 0
families = set()

with open(ROOT / "documents.jsonl", encoding="utf-8") as src, \
     open(OUTPUT, "w", encoding="utf-8") as dst:

    for line in src:
        doc = json.loads(line)

        if splits.get(doc["document_id"]) != "train":
            continue

        documents += 1
        families.add(doc["case_family_id"])

        text = doc["text"]
        words = list(re.finditer(r"\S+", text))

        for start in range(0, len(words), 200):
            end = min(start + 250, len(words))

            a = words[start].start()
            b = words[end - 1].end()

            passage = {
                "document_id": doc["document_id"],
                "case_family_id": doc["case_family_id"],
                "title": doc.get("title"),
                "text_sha256": doc["text_sha256"],
                "offset_start": a,
                "offset_end": b,
                "text": text[a:b],
            }

            dst.write(json.dumps(passage, ensure_ascii=False) + "\n")
            passages += 1

            if end == len(words):
                break

print("Training documents:", documents)
print("Training case families:", len(families))
print("Training passages:", passages)
print("Saved to:", OUTPUT)
