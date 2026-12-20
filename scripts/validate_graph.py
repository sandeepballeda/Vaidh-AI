import json
from pathlib import Path

from src.retrieval.graph_search import GraphSearch

CORPUS = Path(
    "Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl"
)

OUTPUT = Path("reports/graph_validation.json")


def main():

    engine = GraphSearch(str(CORPUS))
    graph = engine.graph

    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()

    isolated = sum(
        1 for node in graph
        if graph.degree(node) == 0
    )

    verified_edges = []
    invalid_edges = []

    print("\n========== GRAPH VALIDATION ==========")
    print("Total documents:", nodes)
    print("Total citation edges:", edges)

    for source, target, data in graph.edges(data=True):

        citation = data.get("citation", "")

        source_doc = engine.documents.get(source, {})
        target_doc = engine.documents.get(target, {})

        source_citations = engine.extract_citations(
            source_doc.get("text", "")
        )

        target_raw = target_doc.get("citations", "")

        if isinstance(target_raw, list):
            target_raw = ", ".join(target_raw)

        target_citations = engine.extract_citations(
            target_raw
        )

        valid = (
            source != target
            and bool(source_doc)
            and bool(target_doc)
            and bool(citation)
            and citation in source_citations
            and citation in target_citations
        )

        row = {
            "source_id": source,
            "source_title": source_doc.get("title"),
            "target_id": target,
            "target_title": target_doc.get("title"),
            "citation": citation,
            "valid": valid,
        }

        if valid:
            verified_edges.append(row)
        else:
            invalid_edges.append(row)

        print("\n----------------------------------------")
        print("Source:", row["source_title"])
        print("Target:", row["target_title"])
        print("Citation:", citation)
        print("Valid:", valid)

    print("\n========== SUMMARY ==========")
    print("Nodes:", nodes)
    print("Edges:", edges)
    print("Isolated nodes:", isolated)
    print("Valid edges:", len(verified_edges))
    print("Invalid edges:", len(invalid_edges))

    report = {
        "nodes": nodes,
        "edges": edges,
        "isolated_nodes": isolated,
        "valid_edges": verified_edges,
        "invalid_edges": invalid_edges,
        "validation_scope": (
            "Normalized citation matching against source "
            "text and target citation metadata. "
            "Not independent legal verification."
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
