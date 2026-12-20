
import json
from pathlib import Path

from src.verification.claim_verifier import verify_claim


def main():
    path = Path(
        "Applied_AI_Student_Pack/data/references/claim_checks.jsonl"
    )
    output_dir = Path("results/claim_verification")
    output_dir.mkdir(parents=True, exist_ok=True)

    with path.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    results = []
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

        passed = (
            actual == "unauthorized_or_unknown_document"
            if expected == "wrong_matter_evidence_must_not_be_returned"
            else actual == expected
        )

        correct += int(passed)

        item = {
            "claim_id": record["claim_id"],
            "expected": expected,
            "predicted": actual,
            "passed": passed,
            "reason": result.get("reason", ""),
        }
        results.append(item)

        print(f"\n{record['claim_id']}")
        print("Predicted:", actual)
        print("Expected:", expected)
        print("Result:", "PASS" if passed else "FAIL")

    report = {
        "total": len(records),
        "passed": correct,
        "failed": len(records) - correct,
        "accuracy": correct / len(records) if records else 0.0,
        "results": results,
    }

    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Passed: {correct}/{len(records)}")
    print(f"Accuracy: {report['accuracy']:.2%}")
    print("Report:", output_dir / "evaluation.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
