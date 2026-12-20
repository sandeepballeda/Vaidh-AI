import json
from pathlib import Path

from src.verification.claim_verifier import verify_claim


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

    correct = 0

    print("=" * 70)
    print("CLAIM VERIFICATION")
    print("=" * 70)

    for record in records:
        result = verify_claim(
            record["matter_id"],
            record["claim"],
            record["cited_evidence"],
        )

        expected = record["reference_status"]
        actual = result["status"]

        # Different internal statuses can represent blocked access.
        if (
            expected == "wrong_matter_evidence_must_not_be_returned"
            and actual == "unauthorized_or_unknown_document"
        ):
            passed = True
        else:
            passed = actual == expected

        correct += int(passed)

        print("\n", record["claim_id"])
        print("Claim:", record["claim"])
        print("Predicted:", actual)
        print("Expected:", expected)
        print("Result:", "PASS" if passed else "FAIL")

        if not passed:
            print("Reason:", result.get("reason", ""))

    print("\n" + "=" * 70)
    print(f"Passed: {correct}/{len(records)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
