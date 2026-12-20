import json
from pathlib import Path

OUTPUT = Path("data/reranker/train_questions.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

questions = [
    {
        "id": "TQ01",
        "document_id": "sc-012e230ed552c956",
        "question": "Why did Gamdoor Singh challenge his voluntary retirement order?"
    },
    {
        "id": "TQ02",
        "document_id": "sc-012e230ed552c956",
        "question": "Which authority granted voluntary retirement to the respondent in Gamdoor Singh?"
    },
    {
        "id": "TQ03",
        "document_id": "sc-02cb57b113ddae02",
        "question": "What was the main legal question concerning the appellate authority under the Uttar Pradesh Sales Tax Act?"
    },
    {
        "id": "TQ04",
        "document_id": "sc-02cb57b113ddae02",
        "question": "Under which constitutional article was the writ petition withdrawn to the Supreme Court?"
    },
    {
        "id": "TQ05",
        "document_id": "sc-03d72be4fab2889e",
        "question": "Which earlier Supreme Court decision was referred to the larger bench for reconsideration in the ANZ Grindlays Bank case?"
    },
    {
        "id": "TQ06",
        "document_id": "sc-04aa1bcb8d622040",
        "question": "What relief did the former employee seek against the Life Insurance Corporation?"
    },
    {
        "id": "TQ07",
        "document_id": "sc-04aa1bcb8d622040",
        "question": "Which provision of the Life Insurance Corporation Rules was raised in the jurisdiction dispute?"
    },
    {
        "id": "TQ08",
        "document_id": "sc-053834f2b5372087",
        "question": "When did the appellant make the demand for preemption in Ram Saran Lall?"
    },
    {
        "id": "TQ09",
        "document_id": "sc-053834f2b5372087",
        "question": "Which sections of the Registration Act were relevant to the timing of the sale?"
    },
    {
        "id": "TQ10",
        "document_id": "sc-063a67367afddce7",
        "question": "Why did the High Court dismiss the appeal in the B. Ranga Reddy case?"
    }
]

with OUTPUT.open("w", encoding="utf-8") as f:
    for row in questions:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Training questions created:", len(questions))
print("Distinct source documents:",
      len({q["document_id"] for q in questions}))
print("Saved to:", OUTPUT)
