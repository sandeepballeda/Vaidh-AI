from src.comparison.document_compare import read_document


DOCUMENTS = {
    ("matter-a", "matter-a-petition", "v1"): "petition.pdf",
    ("matter-a", "matter-a-response", "v1"): "response_v1.pdf",
    ("matter-a", "matter-a-response", "v2"): "response_v2.pdf",
    ("matter-b", "matter-b-note", "v1"): "private_note.pdf",
    ("matter-b", "matter-b-response", "v1"): "response.pdf",
}


def validate_evidence(matter_id: str, evidence: dict) -> dict:
    document_id = evidence.get("document_id", "")
    version_id = evidence.get("version_id", "")

    # Public authorities require a separate corpus validator.
    if document_id.startswith("sc-"):
        return {
            "valid": False,
            "status": "public_corpus_validation_required",
        }

    # Check ownership before reading any private document.
    key = (matter_id, document_id, version_id)

    if key not in DOCUMENTS:
        return {
            "valid": False,
            "status": "unauthorized_or_unknown_document",
        }

    document = read_document(matter_id, DOCUMENTS[key])

    page_number = evidence.get("page", 1)

    page = next(
        (
            item for item in document["pages"]
            if item["page"] == page_number
        ),
        None,
    )

    if page is None:
        return {
            "valid": False,
            "status": "page_not_found",
        }

    start = evidence.get("offset_start")
    end = evidence.get("offset_end")

    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(page["text"])
    ):
        return {
            "valid": False,
            "status": "invalid_offsets",
        }

    actual_text = page["text"][start:end]
    expected_text = evidence.get("exact_text", "")

    if actual_text != expected_text:
        return {
            "valid": False,
            "status": "text_mismatch",
            "actual_text": actual_text,
        }

    return {
        "valid": True,
        "status": "exact_evidence_match",
        "document_id": document_id,
        "version_id": version_id,
        "page": page_number,
        "offset_start": start,
        "offset_end": end,
        "text": actual_text,
    }
