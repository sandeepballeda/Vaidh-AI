from src.comparison.document_compare import (
    compare_documents,
    resolve_document,
)


def main():
    print("=" * 70)
    print("DOCUMENT VERSION COMPARISON")
    print("=" * 70)

    result = compare_documents(
        "matter-a",
        "response_v1.pdf",
        "response_v2.pdf",
    )

    print("Matter:", result["matter_id"])
    print("Old version:", result["old_version"])
    print("New version:", result["new_version"])
    print("Changes detected:", result["has_changes"])

    print("\nDIFFERENCES:")
    print(result["diff"])

    print("\n" + "=" * 70)
    print("MATTER ISOLATION TEST")
    print("=" * 70)

    try:
        resolve_document(
            "matter-a",
            "../matter-b/private_note.pdf",
        )
    except ValueError:
        print("PASS: Cross-matter access blocked")
    else:
        print("FAIL: Cross-matter access allowed")


if __name__ == "__main__":
    main()
