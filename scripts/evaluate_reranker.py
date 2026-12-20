
import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from src.retrieval.hybrid_search import HybridSearch

PACK = Path("Applied_AI_Student_Pack/data")
CORPUS = PACK / "clean_corpus/documents.jsonl"
QUERIES = PACK / "evaluation/retrieval_queries.jsonl"
REFERENCES = PACK / "evaluation/retrieval_reference_passages.jsonl"

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CONFIG1_MODEL = "models/legal_reranker_config1"
CONFIG2_MODEL = "models/legal_reranker_config2"

CANDIDATE_K = 20
TOP_K = 5
OUTPUT = Path("reports/reranker_evaluation.json")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_model(name):
    print("Loading reranker:", name)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.to("cpu")
    model.eval()
    return tokenizer, model


def rerank(query, candidates, tokenizer, model):
    scored = []

    for candidate in candidates:
        inputs = tokenizer(
            query,
            candidate["text"],
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        with torch.no_grad():
            score = model(**inputs).logits.squeeze().item()

        scored.append({
            **candidate,
            "rerank_score": float(score),
        })

    return sorted(
        scored,
        key=lambda item: item["rerank_score"],
        reverse=True,
    )


def unique_documents(results):
    seen = set()
    unique = []

    for result in results:
        doc_id = result["document_id"]
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(result)

    return unique


def metrics(results, references):
    relevant_docs = {
        ref["document_id"] for ref in references
    }

    ranked = unique_documents(results)[:TOP_K]

    hits = [
        rank
        for rank, item in enumerate(ranked, start=1)
        if item["document_id"] in relevant_docs
    ]

    recall = len(hits) / len(relevant_docs) if relevant_docs else 0.0
    mrr = 1.0 / hits[0] if hits else 0.0

    return {
        "recall_at_5": recall,
        "mrr_at_5": mrr,
        "top_documents": [
            item["document_id"] for item in ranked
        ],
    }


def main():
    queries = read_jsonl(QUERIES)

    references = {
        item["query_id"]: item["relevant_passages"]
        for item in read_jsonl(REFERENCES)
    }

    print("Evaluation queries:", len(queries))

    hybrid = HybridSearch(str(CORPUS))

    base_tokenizer, base_model = load_model(BASE_MODEL)
    config1_tokenizer, config1_model = load_model(CONFIG1_MODEL)
    config2_tokenizer, config2_model = load_model(CONFIG2_MODEL)

    methods = [
        "hybrid",
        "base_reranker",
        "config1_reranker",
        "config2_reranker",
    ]

    results = {method: [] for method in methods}

    for query in queries:
        qid = query["query_id"]
        question = query["question"]

        print("\nEvaluating:", qid)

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
                question, candidates, base_tokenizer, base_model
            ),
            "config1_reranker": rerank(
                question, candidates, config1_tokenizer, config1_model
            ),
            "config2_reranker": rerank(
                question, candidates, config2_tokenizer, config2_model
            ),
        }

        for method, ranking in rankings.items():
            result = metrics(ranking, references[qid])
            result["query_id"] = qid
            results[method].append(result)

            print(
                method,
                "Recall@5:", round(result["recall_at_5"], 4),
                "MRR@5:", round(result["mrr_at_5"], 4),
            )

    summary = {}

    print("\n========== FINAL RESULTS ==========")

    for method in methods:
        rows = results[method]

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

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump({
            "candidate_k": CANDIDATE_K,
            "top_k": TOP_K,
            "metric_level": "document",
            "reference_coverage": "known positives, not exhaustive",
            "summary": summary,
            "per_query": results,
        }, f, indent=2)

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
