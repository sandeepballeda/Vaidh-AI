from pathlib import Path
from difflib import unified_diff

import pymupdf

from src.ocr.pdf_extractor import extract_page


MATTERS_ROOT = Path(
    "Applied_AI_Student_Pack/data/matters"
).resolve()


def resolve_document(matter_id: str, filename: str) -> Path:
    if matter_id not in {"matter-a", "matter-b"}:
        raise ValueError("Invalid matter ID")

    matter_dir = (MATTERS_ROOT / matter_id).resolve()
    document = (matter_dir / filename).resolve()

    if document.parent != matter_dir:
        raise ValueError("Cross-matter access denied")

    if document.suffix.lower() != ".pdf":
        raise ValueError("Only PDF documents are supported")

    if not document.is_file():
        raise FileNotFoundError(document)

    return document


def read_document(matter_id: str, filename: str) -> dict:
    document = resolve_document(matter_id, filename)

    with pymupdf.open(document) as pdf:
        page_count = len(pdf)

    pages = []

    for page_number in range(1, page_count + 1):
        result = extract_page(document, page_number)

        pages.append({
            "page": page_number,
            "method": result["method"],
            "text": result["text"],
        })

    return {
        "matter_id": matter_id,
        "filename": filename,
        "pages": pages,
    }


def compare_documents(
    matter_id: str,
    old_filename: str,
    new_filename: str,
) -> dict:

    old_document = read_document(matter_id, old_filename)
    new_document = read_document(matter_id, new_filename)

    old_text = "\n".join(
        page["text"] for page in old_document["pages"]
    )

    new_text = "\n".join(
        page["text"] for page in new_document["pages"]
    )

    changes = list(
        unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=old_filename,
            tofile=new_filename,
            lineterm="",
        )
    )

    return {
        "matter_id": matter_id,
        "old_version": old_filename,
        "new_version": new_filename,
        "has_changes": old_text != new_text,
        "diff": "\n".join(changes),
    }
