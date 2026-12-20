import json
from pathlib import Path

from src.verification.evidence_validator import validate_evidence


def main():
    path = Path(
        "Applied_AI_Student_Pack/data/references/claim_checks.jsonl"
    )

    with path.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    print("=" * 70)
    print("EVIDENCE VALIDATION")
    print("=" * 70)

    for record in records:
        result = validate_evidence(
            record["matter_id"],
            record["cited_evidence"],
        )

        print(
            record["claim_id"],
            "|",
            result["status"],
        )

        if result["status"] == "text_mismatch":
            print("Actual text:", repr(result["actual_text"]))
            print(
                "Expected text:",
                repr(record["cited_evidence"]["exact_text"]),
            )

    print("\nTotal checks:", len(records))


if __name__ == "__main__":
    main()
