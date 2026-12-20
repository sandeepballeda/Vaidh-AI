from src.retrieval.sparse_search import SparseSearch


CORPUS = (
    "Applied_AI_Student_Pack/data/"
    "clean_corpus/documents.jsonl"
)

print("Loading legal corpus...")

engine = SparseSearch(CORPUS)

print(f"Indexed {len(engine.chunks)} passages")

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

print("\nSEARCH QUERY:", query)

for i, result in enumerate(results, start=1):

    print("\n" + "=" * 60)
    print("Rank:", i)
    print("Title:", result["title"])
    print("Document ID:", result["document_id"])
    print("Score:", round(result["score"], 4))
    print("Offsets:", result["offset_start"],
          result["offset_end"])
    print("Preview:", result["text"][:350])