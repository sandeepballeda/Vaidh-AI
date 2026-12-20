import json
from pathlib import Path

import streamlit as st

from src.retrieval.hybrid_search import HybridSearch
from src.comparison.document_compare import (
    compare_documents,
    read_document,
)
from src.verification.claim_verifier import verify_claim


st.set_page_config(
    page_title="Vaidh AI",
    page_icon="⚖️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

st.title("⚖️ Vaidh AI")
st.caption("Legal research and evidence verification workspace")


@st.cache_resource
def find_corpus():
    preferred = [
        ROOT / "data" / "processed" / "corpus.jsonl",
        ROOT / "data" / "corpus.jsonl",
    ]

    candidates = preferred + list(
        (ROOT / "data").rglob("*.jsonl")
    ) + list(
        (ROOT / "Applied_AI_Student_Pack" / "data").rglob("*.jsonl")
    )

    required = {
        "document_id",
        "case_family_id",
        "text",
        "text_sha256",
    }

    for path in candidates:
        if not path.is_file():
            continue

        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        if required.issubset(record):
                            return str(path)
                        break
        except (ValueError, OSError, TypeError):
            continue

    raise FileNotFoundError("Legal corpus JSONL not found.")


@st.cache_resource
def load_search(corpus_path):
    return HybridSearch(corpus_path)


@st.cache_resource
def load_meeting_model():
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )

    path = ROOT / "models" / "meeting_transformer"

    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), local_files_only=True
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    model.eval()

    return tokenizer, model, device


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

section = st.sidebar.radio(
    "Workspace",
    [
        "Legal Search",
        "Document Comparison",
        "Claim Verification",
        "Meeting Classification",
    ],
)

if section == "Legal Search":
    st.header("Legal Search")

    query = st.text_area(
        "Enter a legal research question",
        placeholder="Why did Gamdoor Singh challenge his voluntary retirement order?",
    )

    top_k = st.slider("Number of results", 1, 10, 5)

    if st.button("Search legal corpus"):
        if not query.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Loading retrieval models and searching..."):
                    corpus = find_corpus()
                    searcher = load_search(corpus)
                    results = searcher.search(query.strip(), top_k=top_k)

                st.success(f"Retrieved {len(results)} passages")

                for i, result in enumerate(results, 1):
                    st.subheader(f"{i}. {result.get('title', 'Untitled')}")
                    st.write("Document ID:", result.get("document_id"))
                    st.write("Court:", result.get("court"))
                    st.write("Decision date:", result.get("decision_date"))
                    st.write("RRF score:", result.get("score"))
                    st.write(
                        "Offsets:",
                        result.get("offset_start"),
                        result.get("offset_end"),
                    )
                    st.text(result.get("text", ""))
                    st.divider()

            except Exception as exc:
                st.error(f"Search failed: {exc}")


elif section == "Document Comparison":
    st.header("Document Comparison")

    matter = st.selectbox("Matter", ["matter-a", "matter-b"])

    versions = {
        "matter-a": ["petition.pdf", "response_v1.pdf", "response_v2.pdf"],
        "matter-b": ["private_note.pdf", "response.pdf"],
    }

    old = st.selectbox("Old document", versions[matter])
    new = st.selectbox(
        "New document",
        versions[matter],
        index=2 if matter == "matter-a" else 1,
    )

    if st.button("Compare documents"):
        try:
            result = compare_documents(matter, old, new)
            st.write("Matter:", result["matter_id"])
            st.write("Old version:", result["old_version"])
            st.write("New version:", result["new_version"])

            if result["has_changes"]:
                st.warning("Changes detected")
            else:
                st.success("No changes detected")

            st.code(result["diff"] or "No differences.", language="diff")

        except Exception as exc:
            st.error(f"Comparison failed: {exc}")


elif section == "Claim Verification":
    st.header("Claim Verification")

    matter = st.selectbox("Matter", ["matter-a", "matter-b"])

    claim = st.text_area("Claim to verify")

    evidence_input = st.text_area(
        "Cited evidence (JSON)",
        value=json.dumps({
            "document_id": "matter-a-petition",
            "version_id": "v1",
            "page": 1,
            "offset_start": 0,
            "offset_end": 0,
            "exact_text": ""
        }, indent=2),
        height=230,
    )

    st.caption(
        "Use exact source text and matching character offsets. "
        "Public evidence also requires text_sha256."
    )

    if st.button("Verify claim"):
        if not claim.strip():
            st.warning("Enter a claim first.")
        else:
            try:
                evidence = json.loads(evidence_input)

                if not isinstance(evidence, dict):
                    raise ValueError("Evidence must be a JSON object.")

                result = verify_claim(matter, claim.strip(), evidence)
                st.write("Status:", result.get("status"))
                st.write("Reason:", result.get("reason"))
                st.json(result)

            except Exception as exc:
                st.error(f"Verification failed: {exc}")


elif section == "Meeting Classification":
    st.header("Meeting Classification")

    previous = st.text_area("Previous context (optional)")
    current = st.text_area("Current meeting statement")
    following = st.text_area("Following context (optional)")

    if st.button("Classify statement"):
        if not current.strip():
            st.warning("Enter a meeting statement first.")
        else:
            try:
                import torch

                with st.spinner("Loading trained classifier..."):
                    tokenizer, model, device = load_meeting_model()

                    text = (
                        f"Previous context: {previous} "
                        f"Current span: {current} "
                        f"Following context: {following}"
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

                    with torch.no_grad():
                        logits = model(**inputs).logits
                        probabilities = torch.softmax(logits, dim=-1)[0]

                    index = int(probabilities.argmax().item())

                    label = model.config.id2label.get(index, LABELS[index])

                    if str(label).startswith("LABEL_"):
                        label = LABELS[index]

                    st.success(f"Predicted category: {label}")
                    st.write(
                        "Confidence:",
                        f"{float(probabilities[index].item()):.2%}",
                    )

            except Exception as exc:
                st.error(f"Classification failed: {exc}")
