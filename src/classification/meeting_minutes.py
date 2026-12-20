from src.classification.meeting_classifier import (
    LABELS,
    load_meetings,
)

MINUTES_LABELS = {
    "DECISION",
    "ACTION_ITEM",
    "DEADLINE",
    "RISK",
    "OPEN_QUESTION",
    "RECOMMENDATION",
    "SCHEDULED_EVENT",
    "DOCUMENT_STATUS",
}


def get_client_a_meeting():
    meetings = load_meetings("public_eval")

    matches = [
        m for m in meetings
        if m["meeting_id"] == "matter-a-meeting"
    ]

    if len(matches) != 1:
        raise ValueError("Client A meeting not uniquely found.")

    return matches[0]


def classify_meeting(meeting, tokenizer, model, device):
    import torch

    spans = meeting["spans"]
    results = []

    model.eval()

    with torch.no_grad():
        for i, span in enumerate(spans):
            previous = spans[max(0, i - 2):i]
            following = spans[i + 1:i + 2]

            before = " ".join(s["text"] for s in previous)
            after = " ".join(s["text"] for s in following)

            text = (
                f"Previous context: {before} "
                f"Current span: {span['text']} "
                f"Following context: {after}"
            )

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

            index = int(probabilities.argmax().item())

            results.append({
                "meeting_id": meeting["meeting_id"],
                "span_id": span["span_id"],
                "speaker": span.get("speaker", "Unknown"),
                "text": span["text"],
                "category": LABELS[index],
                "confidence": float(probabilities[index].item()),
                "offset_start": span.get("offset_start"),
                "offset_end": span.get("offset_end"),
            })

    return results



def generate_minutes(predictions):
    minutes = {}

    for prediction in predictions:
        item = dict(prediction)
        category = item["category"]
        text = item["text"].lower().strip()
        confidence = item["confidence"]

        # Preserve the original model prediction.
        item["model_category"] = category

        # Avoid presenting uncertain predictions as confirmed.
        if confidence < 0.60:
            category = "REVIEW_REQUIRED"

        # Distinguish proposals from confirmed actions.
        elif category == "ACTION_ITEM":
            if any(phrase in text for phrase in (
                "could we", "i suggest", "i recommend"
            )):
                category = "RECOMMENDATION"

        # Do not treat an amount or historical date as a deadline.
        elif category == "DEADLINE":
            if not any(phrase in text for phrase in (
                "by ", "due ", "deadline", "before "
            )):
                category = "REVIEW_REQUIRED"

        item["category"] = category
        minutes.setdefault(category, []).append(item)

    return minutes


def get_reviewed_client_a_summary():
    return {
        "review_status": "Human-reviewed summary",
        "meeting_id": "matter-a-meeting",
        "actions": [
            {
                "action": "Collect bank statement entries and payment advice and send them to Nisha.",
                "owner": "Meera",
                "deadline": "2026-04-10",
                "source_spans": ["S017", "S018", "S019"],
                "status": "Assigned",
            },
            {
                "action": "Prepare the short research note with source passages.",
                "owner": "Arjun",
                "deadline": "2026-04-11",
                "source_spans": ["S026", "S027", "S029", "S030", "S031"],
                "status": "Accepted",
            },
            {
                "action": "Request a readable copy of the signed no-dues certificate.",
                "owner": None,
                "deadline": None,
                "source_spans": ["S033", "S034", "S035"],
                "status": "Unassigned",
            },
            {
                "action": "Update the comparison table and list remaining evidence gaps after bank material arrives.",
                "owner": "Arjun",
                "deadline": None,
                "source_spans": ["S043", "S044"],
                "status": "Awaiting evidence",
            },
        ],
        "decisions": [
            {
                "decision": "Use the corrected reply as the current response for comparison and retain the original for older citations.",
                "source_spans": ["S014"],
            },
            {
                "decision": "Keep any demand letter draft for review until evidence gaps have been considered.",
                "source_spans": ["S040", "S041", "S042"],
            },
        ],
        "proposals": [
            {
                "proposal": "Send a demand letter tomorrow.",
                "speaker": "Meera",
                "status": "Not approved",
                "source_spans": ["S036", "S037", "S040"],
            }
        ],
        "evidence_gaps": [
            {
                "gap": "Bank records and payment reference remain to be checked.",
                "source_spans": ["S017", "S019", "S038"],
            },
            {
                "gap": "Readable signed no-dues certificate is required.",
                "source_spans": ["S033", "S034", "S035"],
            },
        ],
    }
