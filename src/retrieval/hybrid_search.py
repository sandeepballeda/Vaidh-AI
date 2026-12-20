from src.retrieval.sparse_search import SparseSearch
from src.retrieval.dense_search import DenseSearch


class HybridSearch:

    def __init__(self, corpus_path):
        print("Initializing sparse search...")
        self.sparse = SparseSearch(corpus_path)

        print("Initializing dense search...")
        self.dense = DenseSearch(corpus_path)

    def search(
        self,
        query,
        top_k=5,
        court=None,
        date_to=None,
        document_type=None,
        candidate_k=20,
        rrf_k=60,
    ):
        if top_k <= 0:
            return []

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        candidate_k = max(candidate_k, top_k)

        filters = {
            "court": court,
            "date_to": date_to,
            "document_type": document_type,
        }

        sparse_results = self.sparse.search(
            query, top_k=candidate_k, **filters
        )

        dense_results = self.dense.search(
            query, top_k=candidate_k, **filters
        )

        fused = {}

        for method, results in [
            ("sparse", sparse_results),
            ("dense", dense_results),
        ]:
            for rank, result in enumerate(results, start=1):

                key = (
                    result["document_id"],
                    result["offset_start"],
                    result["offset_end"],
                )

                if key not in fused:
                    fused[key] = {
                        **result,
                        "score": 0.0,
                        "sparse_rank": None,
                        "dense_rank": None,
                    }

                fused[key]["score"] += 1.0 / (rrf_k + rank)
                fused[key][f"{method}_rank"] = rank

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -item["score"],
                item["document_id"],
                item["offset_start"],
            ),
        )

        return ranked[:top_k]