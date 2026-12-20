import json
import unicodedata
from pathlib import Path

from src.ocr.pdf_extractor import extract_page

ROOT = Path("Applied_AI_Student_Pack")
REFERENCE = ROOT / "data/references/ocr_ground_truth.jsonl"


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


results = []
with REFERENCE.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        ref = json.loads(line)
        lang = {"en": "eng", "hi": "hin"}[ref["language"]]
        extracted = extract_page(
            ROOT / ref["path"], ref["page"], lang, force_ocr=True
        )
        expected = normalize(ref["reference_text"])
        actual = normalize(extracted["text"])
        errors = edit_distance(expected, actual)
        results.append({
            "document_id": ref["document_id"],
            "page": ref["page"],
            "reference": ref["reference_text"],
            "extracted": extracted["text"],
            "reference_characters": len(expected),
            "edit_errors": errors,
            "cer": errors / len(expected),
        })

report = {
    "normalization": "Unicode NFC and whitespace collapse",
    "sample_size": len(results),
    "results": results,
}
Path("reports").mkdir(exist_ok=True)
Path("reports/ocr_evaluation.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
for row in results:
    print(f"{row['document_id']}: CER {row['cer']:.2%} "
          f"({row['edit_errors']}/{row['reference_characters']})")
