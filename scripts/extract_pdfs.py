import json
from pathlib import Path

from src.ocr.pdf_extractor import extract_page


ROOT = Path("Applied_AI_Student_Pack")
OUTPUT = Path("outputs/extracted_pdfs.json")

samples = [
    ("statute-contract_source_en.pdf", 31, "eng", False),
    ("statute_contract_source_hi.pdf", 2, "hin", True),
    ("controlled_ocr_en_scan.pdf", 1, "eng", True),
    ("controlled_ocr_hi_scan.pdf", 1, "hin", True),
]

results = []

for filename, page, lang, force in samples:
    path = ROOT / "data/raw_pdfs" / filename

    result = extract_page(path, page, lang, force)
    results.append(result)

    print(f"{filename}: page {page}, {result['method']}")

for path in sorted((ROOT / "data/matters").glob("*/*.pdf")):
    result = extract_page(path, 1)
    results.append(result)

    print(f"{path.name}: {result['method']}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"\nSaved {len(results)} pages to {OUTPUT}")