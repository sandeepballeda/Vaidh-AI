import json
import subprocess
import time
from pathlib import Path

from scripts.evaluate_passages import metrics
from scripts.evaluate_reranker import (
    QUERIES, REFERENCES, CORPUS, read_jsonl
)
from src.retrieval.hybrid_search import HybridSearch


def ram_mb():
    """Current process resident memory in MiB (macOS/Linux)."""
    output = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(__import__("os").getpid())],
        text=True,
    )
    return int(output.strip()) / 1024


def timed_search(engine, question, filters):
    start = time.perf_counter()
    results = engine.search(question, top_k=5, **filters)
    elapsed = time.perf_counter() - start
    return results, elapsed


def passage_ids(results):
    return [
        (r["document_id"], r["offset_start"], r["offset_end"])
        for r in results
    ]


def main():
    queries = read_jsonl(QUERIES)
    references = {
        r["query_id"]: r["relevant_passages"]
        for r in read_jsonl(REFERENCES)
    }

    print("Loading retrieval engine...")
    engine = HybridSearch(str(CORPUS))

    original_encode = engine.dense.model.encode
    cache = {}

    def cached_encode(texts, *args, **kwargs):
        key = (
            tuple(texts),
            tuple(sorted(kwargs.items())),
        )
        if key not in cache:
            cache[key] = original_encode(texts, *args, **kwargs)
        return cache[key]

    rows = []

    for q in queries:
        qid = q["query_id"]
        question = q["question"]

        filters = {
            "court": q.get("court"),
            "date_to": q.get("decision_date_to"),
            "document_type": q.get("document_type"),
        }

        # Baseline: original uncached search.
        engine.dense.model.encode = original_encode
        before, before_time = timed_search(
            engine, question, filters
        )

        # Populate the embedding cache outside the timed search.
        engine.dense.model.encode = cached_encode
        cached_encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        after, after_time = timed_search(
            engine, question, filters
        )

        before_metrics = metrics(before, references[qid])
        after_metrics = metrics(after, references[qid])

        row = {
            "query_id": qid,
            "before_seconds": before_time,
            "after_seconds": after_time,
            "before_recall_at_5": before_metrics["recall_at_5"],
            "after_recall_at_5": after_metrics["recall_at_5"],
            "before_mrr_at_5": before_metrics["mrr_at_5"],
            "after_mrr_at_5": after_metrics["mrr_at_5"],
            "same_top_5": passage_ids(before) == passage_ids(after),
            "process_rss_mb": ram_mb(),
        }

        rows.append(row)

        print(
            qid,
            f"before={before_time * 1000:.2f}ms",
            f"after={after_time * 1000:.2f}ms",
            f"same_top_5={row['same_top_5']}",
        )

    engine.dense.model.encode = original_encode

    if not rows:
        raise ValueError("No public queries found")

    def average(key):
        return sum(r[key] for r in rows) / len(rows)

    before_ms = average("before_seconds") * 1000
    after_ms = average("after_seconds") * 1000

    summary = {
        "query_count": len(rows),
        "mean_before_ms": before_ms,
        "mean_after_ms": after_ms,
        "latency_reduction_percent": (
            (before_ms - after_ms) / before_ms * 100
            if before_ms else None
        ),
        "before_mean_recall_at_5": average("before_recall_at_5"),
        "after_mean_recall_at_5": average("after_recall_at_5"),
        "before_mean_mrr_at_5": average("before_mrr_at_5"),
        "after_mean_mrr_at_5": average("after_mrr_at_5"),
        "all_top_5_identical": all(r["same_top_5"] for r in rows),
        "max_observed_process_rss_mb": max(
            r["process_rss_mb"] for r in rows
        ),
        "cached_queries": len(cache),
    }

    output = {
        "method": "Hybrid retrieval; warm embedding cache",
        "limitations": [
            "One timed run per condition per query.",
            "RSS sampled after each query in the same process.",
            "RSS is not isolated cache memory or peak memory.",
            "Cache population and index initialization excluded.",
            "Baseline runs first; timings may have order effects.",
        ],
        "summary": summary,
        "per_query": rows,
    }

    path = Path("reports/retrieval_benchmark.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n========== BENCHMARK SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("\nSaved:", path)


if __name__ == "__main__":
    main()
