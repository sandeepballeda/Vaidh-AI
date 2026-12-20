from src.retrieval.graph_search import GraphSearch


CORPUS = (
    "Applied_AI_Student_Pack/data/"
    "clean_corpus/documents.jsonl"
)


def main():

    engine = GraphSearch(CORPUS)

    document_id = "sc-796c056cd27c4167"

    print("\nRelated cases for:", document_id)

    results = engine.related_cases(
        document_id,
        top_k=5,
    )

    for result in results:
        print("-" * 50)
        print("Title:", result["title"])
        print("Document ID:", result["document_id"])
        print("Relation:", result["relation"])

    if not results:
        print("No explicit citation matches found.")


if __name__ == "__main__":
    main()