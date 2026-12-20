from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class LegalReranker:
    def __init__(self, model_path):
        path = Path(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), local_files_only=True
        )
        self.model.to("cpu")
        self.model.eval()

    def rerank(self, query, candidates, top_k=5):
        if top_k <= 0 or not candidates:
            return []

        scored = []

        with torch.inference_mode():
            for candidate in candidates:
                inputs = self.tokenizer(
                    query,
                    candidate["text"],
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )

                score = self.model(**inputs).logits.squeeze().item()

                scored.append({
                    **candidate,
                    "rerank_score": float(score),
                })

        scored.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        unique = []
        seen = set()

        for item in scored:
            doc_id = item["document_id"]
            if doc_id not in seen:
                seen.add(doc_id)
                unique.append(item)

            if len(unique) >= top_k:
                break

        return unique
