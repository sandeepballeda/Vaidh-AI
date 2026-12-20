import json
from pathlib import Path

from src.retrieval.graph_search import GraphSearch

CORPUS = "Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl"
OUTPUT = Path("reports/graph_retrieval_test.json")


def main():
    engine = GraphSearch(CORPUS)
    results = []

    print("\n========== GRAPH RETRIEVAL TEST ==========")

    for source, target, data in engine.graph.edges(data=True):
        source_doc = engine.documents[source]
        target_doc = engine.documents[target]

        source_family = source_doc.get("case_family_id")
        target_family = target_doc.get("case_family_id")

        same_family = (
            bool(source_family)
            and source_family == target_family
        )

        status = "excluded_same_family" if same_family else "retained"

        print("\nSource:", source_doc.get("title"))
        print("Target:", target_doc.get("title"))
        print("Citation:", data.get("citation"))
        print("Status:", status)

        results.append({
            "source_id": source,
            "target_id": target,
            "citation": data.get("citation"),
            "status": status,
        })

    retained = sum(r["status"] == "retained" for r in results)

    print("\n========== SUMMARY ==========")
    print("Total edges:", len(results))
    print("Cross-family edges:", retained)
    print("Excluded edges:", len(results) - retained)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
