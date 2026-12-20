import hashlib
import json
from pathlib import Path


CORPUS_PATH = Path(
    "Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl"
)


def validate_public_evidence(evidence: dict) -> dict:
    document_id = evidence.get("document_id")

    if not document_id:
        return {"valid": False, "status": "missing_document_id"}

    with CORPUS_PATH.open(encoding="utf-8") as f:
        document = next(
            (
                row for line in f if line.strip()
                for row in [json.loads(line)]
                if row["document_id"] == document_id
            ),
            None,
        )

    if document is None:
        return {"valid": False, "status": "document_not_found"}

    text = document["text"]
    actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    if actual_hash != evidence.get("text_sha256"):
        return {"valid": False, "status": "hash_mismatch"}

    start = evidence.get("offset_start")
    end = evidence.get("offset_end")

    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
    ):
        return {"valid": False, "status": "invalid_offsets"}

    passage = text[start:end]

    if passage != evidence.get("exact_text"):
        return {"valid": False, "status": "text_mismatch"}

    return {
        "valid": True,
        "status": "exact_public_evidence_match",
        "document_id": document_id,
        "text_sha256": actual_hash,
        "offset_start": start,
        "offset_end": end,
        "text": passage,
    }
