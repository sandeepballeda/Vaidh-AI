import json
from pathlib import Path

from scripts.evaluate_reranker import (
    QUERIES, REFERENCES, CORPUS, BASE_MODEL, TUNED_MODEL,
    CANDIDATE_K, TOP_K, read_jsonl, load_model, rerank,
)
from src.retrieval.hybrid_search import HybridSearch

OUTPUT = Path("reports/passage_evaluation.json")
MIN_OVERLAP = 0.5


def matches(chunk, reference):
    if chunk["document_id"] != reference["document_id"]:
        return False

    if chunk["text_sha256"] != reference["text_sha256"]:
        return False

    start = reference["offset_start"]
    end = reference["offset_end"]
    if end <= start:
        raise ValueError("Invalid reference span")

    overlap = max(
        0,
        min(chunk["offset_end"], end)
        - max(chunk["offset_start"], start),
    )
    return overlap / (end - start) >= MIN_OVERLAP


def metrics(ranking, references):
    if not references:
        raise ValueError("Missing positive references")

    top = ranking[:TOP_K]
    found = set()
    first_hit = None

    for rank, chunk in enumerate(top, start=1):
        for i, reference in enumerate(references):
            if matches(chunk, reference):
                found.add(i)
                if first_hit is None:
                    first_hit = rank

    return {
        "recall_at_5": len(found) / len(references),
        "mrr_at_5": 1 / first_hit if first_hit else 0.0,
        "top_passages": [
            {
                "document_id": c["document_id"],
                "offset_start": c["offset_start"],
                "offset_end": c["offset_end"],
            }
            for c in top
        ],
    }


def main():
    queries = read_jsonl(QUERIES)
    refs = {
        r["query_id"]: r["relevant_passages"]
        for r in read_jsonl(REFERENCES)
    }

    hybrid = HybridSearch(str(CORPUS))
    base_tok, base_model = load_model(BASE_MODEL)
    tuned_tok, tuned_model = load_model(TUNED_MODEL)

    methods = ["hybrid", "base_reranker", "fine_tuned_reranker"]
    results = {method: [] for method in methods}

    for query in queries:
        qid = query["query_id"]
        question = query["question"]

        candidates = hybrid.search(
            question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
            court=query.get("court"),
            date_to=query.get("decision_date_to"),
            document_type=query.get("document_type"),
        )

        rankings = {
            "hybrid": candidates,
            "base_reranker": rerank(
                question, candidates, base_tok, base_model
            ),
            "fine_tuned_reranker": rerank(
                question, candidates, tuned_tok, tuned_model
            ),
        }

        print("\nEvaluating:", qid)
        for method, ranking in rankings.items():
            row = metrics(ranking, refs[qid])
            row["query_id"] = qid
            results[method].append(row)
            print(
                method,
                "Recall@5:", round(row["recall_at_5"], 4),
                "MRR@5:", round(row["mrr_at_5"], 4),
            )

    summary = {}
    print("\n========== PASSAGE-LEVEL RESULTS ==========")
    for method, rows in results.items():
        summary[method] = {
            "mean_recall_at_5": sum(
                r["recall_at_5"] for r in rows
            ) / len(rows),
            "mean_mrr_at_5": sum(
                r["mrr_at_5"] for r in rows
            ) / len(rows),
        }
        print(method, summary[method])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "metric_level": "passage",
        "minimum_reference_span_coverage": MIN_OVERLAP,
        "reference_coverage": "known positives, not exhaustive",
        "summary": summary,
        "per_query": results,
    }, indent=2), encoding="utf-8")

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
