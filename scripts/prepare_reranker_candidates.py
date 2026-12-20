import json
from pathlib import Path

from rank_bm25 import BM25Okapi
from src.retrieval.sparse_search import tokenize

root = Path("data/reranker")

with (root / "train_passages.jsonl").open(encoding="utf-8") as f:
    passages = [json.loads(line) for line in f if line.strip()]

with (root / "train_questions.jsonl").open(encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]

index = BM25Okapi([tokenize(p["text"]) for p in passages])

output = root / "candidate_pairs.jsonl"
count = 0

with output.open("w", encoding="utf-8") as f:
    for q in questions:
        scores = index.get_scores(tokenize(q["question"]))

        same_doc = [
            i for i, p in enumerate(passages)
            if p["document_id"] == q["document_id"]
        ]
        same_doc.sort(key=lambda i: float(scores[i]), reverse=True)

        selected = same_doc[:3]
        used = set(selected)

        ranked = sorted(
            range(len(passages)),
            key=lambda i: float(scores[i]),
            reverse=True
        )

        for i in ranked:
            if len(selected) >= 6:
                break
            if i not in used:
                selected.append(i)
                used.add(i)

        for rank, i in enumerate(selected, 1):
            row = {
                "question_id": q["id"],
                "question": q["question"],
                "passage_id": f"{passages[i]['document_id']}:{passages[i]['offset_start']}",
                "passage": passages[i],
                "bm25_score": float(scores[i]),
                "label": None
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

print("Questions:", len(questions))
print("Candidate pairs:", count)
print("Saved to:", output)
print("Labels pending manual verification.")
