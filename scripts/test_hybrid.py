from src.retrieval.hybrid_search import HybridSearch


def main():

    corpus = (
        "Applied_AI_Student_Pack/data/"
        "clean_corpus/documents.jsonl"
    )

    engine = HybridSearch(corpus)

    query = (
        "What limit does Section 74 place on "
        "compensation for a contractual penalty?"
    )

    results = engine.search(
        query=query,
        top_k=5,
        court="Supreme Court of India",
        date_to="2005-12-31",
    )

    print("\nHYBRID SEARCH QUERY:", query)

    for rank, result in enumerate(results, start=1):

        print("\n" + "=" * 60)
        print("Rank:", rank)
        print("Title:", result["title"])
        print("Document ID:", result["document_id"])
        print("RRF Score:", round(result["score"], 6))
        print("Sparse Rank:", result["sparse_rank"])
        print("Dense Rank:", result["dense_rank"])
        print(
            "Offsets:",
            result["offset_start"],
            result["offset_end"],
        )
        print("Preview:", result["text"][:350])


if __name__ == "__main__":
    main()