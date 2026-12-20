import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class SparseSearch:

    def __init__(self, corpus_path, chunk_size=250, overlap=50):
        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk overlap")

        self.chunks = []
        self.chunk_size = chunk_size
        self.overlap = overlap

        with open(corpus_path, encoding="utf-8") as file:
            for line in file:
                document = json.loads(line)
                self.add_document(document)

        tokens = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.index = BM25Okapi(tokens)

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

    def search(self, query, top_k=5, court=None,
               date_to=None, document_type=None):

        scores = self.index.get_scores(tokenize(query))
        results = []

        for chunk, score in zip(self.chunks, scores):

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

        results.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        return results[:top_k]