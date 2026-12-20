import json
import re

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


class DenseSearch:

    def __init__(
        self,
        corpus_path,
        chunk_size=250,
        overlap=50,
        model_name="all-MiniLM-L6-v2",
    ):
        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk overlap")

        self.chunks = []
        self.chunk_size = chunk_size
        self.overlap = overlap

        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)

        print("Loading legal corpus...")

        with open(corpus_path, encoding="utf-8") as file:
            for line in file:
                document = json.loads(line)
                self.add_document(document)

        if not self.chunks:
            raise ValueError("No passages found in corpus")

        print(f"Encoding {len(self.chunks)} passages...")

        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(f"Indexed {self.index.ntotal} dense passages")

    def add_document(self, document):
        text = document["text"]
        words = list(re.finditer(r"\S+", text))

        step = self.chunk_size - self.overlap

        for start in range(0, len(words), step):
            end = min(start + self.chunk_size, len(words))

            offset_start = words[start].start()
            offset_end = words[end - 1].end()

            chunk = {
                "document_id": document["document_id"],
                "case_family_id": document["case_family_id"],
                "title": document.get("title"),
                "court": document.get("court"),
                "decision_date": document.get("decision_date"),
                "document_type": document.get("document_type"),
                "text_sha256": document["text_sha256"],
                "offset_start": offset_start,
                "offset_end": offset_end,
                "text": text[offset_start:offset_end],
            }

            self.chunks.append(chunk)

            if end == len(words):
                break

    def search(
        self,
        query,
        top_k=5,
        court=None,
        date_to=None,
        document_type=None,
    ):
        if top_k <= 0:
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_embedding = np.ascontiguousarray(
            query_embedding,
            dtype=np.float32,
        )

        scores, indices = self.index.search(
            query_embedding,
            len(self.chunks),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            chunk = self.chunks[int(index)]

            if court and chunk["court"] != court:
                continue

            if date_to:
                date = chunk["decision_date"]

                if not date or date > date_to:
                    continue

            if document_type:
                if chunk["document_type"] != document_type:
                    continue

            results.append({
                **chunk,
                "score": float(score),
            })

            if len(results) >= top_k:
                break

        return results