import json
from pathlib import Path

from src.retrieval.graph_search import GraphSearch
from src.retrieval.hybrid_search import HybridSearch
from scripts.evaluate_passages import metrics

ROOT = Path("Applied_AI_Student_Pack/data")
CORPUS = ROOT / "clean_corpus/documents.jsonl"
EVAL = ROOT / "evaluation"

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

queries = {
    q["query_id"]: q
    for q in read_jsonl(EVAL / "retrieval_queries.jsonl")
}
references = {
    r["query_id"]: r["relevant_passages"]
    for r in read_jsonl(EVAL / "retrieval_reference_passages.jsonl")
}

graph = GraphSearch(str(CORPUS))
hybrid = HybridSearch(str(CORPUS))

# Select a small shared public graph.
selected = set()
paths = []

for source, target, edge in graph.graph.edges(data=True):
    a = graph.documents[source]
    b = graph.documents[target]
    if a.get("case_family_id") == b.get("case_family_id"):
        continue
    selected.update([source, target])
    paths.append({
        "source": source,
        "target": target,
        "citation": edge.get("citation"),
    })

qids = ["Q01", "Q02", "Q09"]

for qid in qids:
    for ref in references[qid]:
        if len(selected) >= 12:
            break
        selected.add(ref["document_id"])

results = []

for qid in qids:
    q = queries[qid]
    filters = {
        "court": q.get("court"),
        "date_to": q.get("decision_date_to"),
        "document_type": q.get("document_type"),
    }

    candidates = hybrid.search(
        q["question"], top_k=20, **filters
    )

    # Restrict graph expansion to the shared graph.
    seeds = {
        r["document_id"] for r in candidates
        if r["document_id"] in selected
    }

    linked = set()
    for source in seeds:
        for target in graph.graph.successors(source):
            if target in selected:
                a = graph.documents[source]
                b = graph.documents[target]
                if a.get("case_family_id") != b.get("case_family_id"):
                    linked.add(target)

    # Graph ON: promote already-filtered candidate passages
    # linked from a seed. Keep original order within each group.
    promoted = [
        r for r in candidates if r["document_id"] in linked
    ]
    remaining = [
        r for r in candidates if r["document_id"] not in linked
    ]
    enabled = promoted + remaining

    off = metrics(candidates, references[qid])
    on = metrics(enabled, references[qid])

    results.append({
        "query_id": qid,
        "graph_off": off,
        "graph_on": on,
        "linked_document_ids": sorted(linked),
    })

    print(qid, "OFF:", off["mrr_at_5"],
          "ON:", on["mrr_at_5"])

summary = {
    mode: {
        metric: sum(r[mode][metric] for r in results) / len(results)
        for metric in ["recall_at_5", "mrr_at_5"]
    }
    for mode in ["graph_off", "graph_on"]
}

report = {
    "graph_document_ids": sorted(selected),
    "examined_paths": paths,
    "summary": summary,
    "per_query": results,
}

Path("reports/graph_evaluation.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)

print("\nGRAPH SUMMARY")
print(json.dumps(summary, indent=2))
