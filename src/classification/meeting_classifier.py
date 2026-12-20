import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("Applied_AI_Student_Pack/data/meetings")

LABELS = [
    "OTHER",
    "FACT",
    "LEGAL_REFERENCE",
    "LEGAL_INTERPRETATION",
    "DOCUMENT_STATUS",
    "ACTION_ITEM",
    "DECISION",
    "RECOMMENDATION",
    "OPEN_QUESTION",
    "RISK",
    "SCHEDULED_EVENT",
    "DEADLINE",
]

LABEL_TO_ID = {
    label: i for i, label in enumerate(LABELS)
}


def load_meetings(split):
    path = DATA_DIR / f"{split}.jsonl"

    with open(path, encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def prepare_examples(split):
    examples = []

    for meeting in load_meetings(split):
        spans = meeting["spans"]

        for i, span in enumerate(spans):
            previous = spans[max(0, i - 2):i]
            following = spans[i + 1:i + 2]

            before = " ".join(
                s["text"] for s in previous
            )

            after = " ".join(
                s["text"] for s in following
            )

            text = (
                f"Previous context: {before} "
                f"Current span: {span['text']} "
                f"Following context: {after}"
            )

            examples.append({
                "meeting_id": meeting["meeting_id"],
                "span_id": span["span_id"],
                "text": text,
                "label": LABEL_TO_ID[span["label"]],
            })

    return examples


def dataset_summary():
    for split in ["train", "dev", "public_eval"]:
        meetings = load_meetings(split)
        counts = Counter(
            span["label"]
            for meeting in meetings
            for span in meeting["spans"]
        )

        print(f"\n========== {split.upper()} ==========")
        print("Meetings:", len(meetings))
        print("Total spans:", sum(counts.values()))

        for label in LABELS:
            print(f"{label}: {counts[label]}")


if __name__ == "__main__":
    dataset_summary()
