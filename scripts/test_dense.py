from src.retrieval.dense_search import DenseSearch


def main():

    print("Starting dense retrieval test...")

    CORPUS = (
        "Applied_AI_Student_Pack/data/"
        "clean_corpus/documents.jsonl"
    )

    search = DenseSearch(
        corpus_path=CORPUS
    )

    query = (
        "What limit does Section 74 place on "
        "compensation for a contractual penalty?"
    )

    print(f"\nSEARCH QUERY: {query}")

    results = search.search(
        query=query,
        top_k=5,
        court="Supreme Court of India",
        date_to="2005-12-31",
    )

    for rank, result in enumerate(results, start=1):

        print("\n" + "=" * 60)
        print(f"Rank: {rank}")
        print(f"Title: {result['title']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Score: {result['score']:.4f}")
        print(
            f"Offsets: {result['offset_start']} "
            f"{result['offset_end']}"
        )
        print(f"Preview: {result['text'][:350]}")


if __name__ == "__main__":
    main()