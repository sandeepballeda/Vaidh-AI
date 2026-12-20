import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
torch.set_num_threads(1)

import json
import re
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
    path = ROOT / "Applied_AI_Student_Pack" / "data" / "clean_corpus" / "documents.jsonl"

    if not path.is_file():
        raise FileNotFoundError(f"Legal corpus not found: {path}")

    return str(path)


@st.cache_data(show_spinner=False)
def load_source_record(corpus_path, document_id):
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("document_id") == document_id:
                return record
    return None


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


@st.cache_resource
def load_legal_reranker():
    from src.retrieval.reranker import LegalReranker
    return LegalReranker(ROOT / "models" / "legal_reranker")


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
        "Judgment-Based Research",
        "Citation Graph",
        "Document Comparison",
        "Claim Verification",
        "Meeting Classification",
        "Meeting Minutes",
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
                    candidates = searcher.search(
                        query.strip(), top_k=max(20, top_k),
                        candidate_k=max(20, top_k),
                    )
                    reranker = load_legal_reranker()
                    results = reranker.rerank(
                        query.strip(), candidates, top_k=top_k
                    )

                st.success(f"Retrieved {len(results)} passages")

                for i, result in enumerate(results, 1):
                    st.subheader(f"{i}. {result.get('title', 'Untitled')}")
                    st.write("Document ID:", result.get("document_id"))
                    st.write("Court:", result.get("court"))
                    st.write("Decision date:", result.get("decision_date"))
                    st.write("RRF score:", result.get("score"))
                    st.write("Reranker score:", result.get("rerank_score"))
                    st.write(
                        "Offsets:",
                        result.get("offset_start"),
                        result.get("offset_end"),
                    )
                    with st.expander("Open original source and passage context"):
                        source = load_source_record(
                            corpus, result.get("document_id")
                        )

                        if source is None:
                            st.warning("Original source document was not found.")
                            st.text(result.get("text", ""))
                        else:
                            st.write("Original document:", source.get("title"))
                            st.write("Document type:", source.get("document_type"))
                            st.write("Court:", source.get("court"))
                            st.write("Decision date:", source.get("decision_date"))

                            source_text = source.get("text", "")
                            start = result.get("offset_start")
                            end = result.get("offset_end")

                            if (
                                isinstance(start, int)
                                and isinstance(end, int)
                                and 0 <= start < end <= len(source_text)
                            ):
                                context_start = max(0, start - 500)
                                context_end = min(len(source_text), end + 500)

                                st.caption(
                                    f"Original character range: {start}–{end} "
                                    f"of {len(source_text)}"
                                )

                                st.markdown("**Exact passage from original source**")
                                st.code(source_text[start:end])

                                st.markdown("**Surrounding source context**")
                                st.text(source_text[context_start:context_end])

                                if source_text[start:end].strip() != result.get("text", "").strip():
                                    st.info(
                                        "The retrieved passage differs slightly "
                                        "from the original source text. Both are "
                                        "shown for inspection."
                                    )
                                    st.markdown("**Retrieved passage**")
                                    st.text(result.get("text", ""))
                            else:
                                st.warning(
                                    "The passage offsets are invalid for this "
                                    "source. Showing the retrieved passage instead."
                                )
                                st.text(result.get("text", ""))

                    st.divider()

            except Exception as exc:
                st.error(f"Search failed: {exc}")


elif section == "Judgment-Based Research":
    st.header("Judgment-Based Research & Cited Answers")
    st.caption(
        "Extractive legal research with citations verified against original sources."
    )

    st.info(
        "Corpus: 241 judgments and 3 statutory extracts. "
        "Original petition documents are not available."
    )

    question = st.text_area(
        "Enter your legal research question",
        placeholder=(
            "Who was competent to accept Gamdoor Singh's voluntary retirement?"
        ),
        key="research_question",
    )

    top_k = st.slider(
        "Number of supporting sources",
        min_value=1,
        max_value=10,
        value=5,
        key="research_top_k",
    )

    if st.button("Research and generate cited answer"):
        if not question.strip():
            st.warning("Enter a legal research question first.")
        else:
            try:
                with st.spinner("Retrieving and verifying legal evidence..."):
                    corpus = find_corpus()
                    searcher = load_search(corpus)

                    candidates = searcher.search(
                        question.strip(),
                        top_k=20,
                        candidate_k=20,
                    )

                    reranker = load_legal_reranker()
                    results = reranker.rerank(
                        question.strip(),
                        candidates,
                        top_k=top_k,
                    )

                verified = []

                for result in results:
                    source = load_source_record(
                        corpus, result.get("document_id")
                    )

                    if source is None:
                        continue

                    source_text = source.get("text", "")
                    start_offset = result.get("offset_start")
                    end_offset = result.get("offset_end")

                    if not (
                        isinstance(start_offset, int)
                        and isinstance(end_offset, int)
                        and 0 <= start_offset < end_offset <= len(source_text)
                    ):
                        continue

                    passage = source_text[start_offset:end_offset].strip()

                    if passage:
                        verified.append({
                            "result": result,
                            "source": source,
                            "passage": passage,
                        })

                if not verified:
                    st.warning(
                        "Insufficient evidence: no retrieved passages could "
                        "be verified against their original documents."
                    )
                else:
                    # Extract relevant sentences from verified passages.
                    stop_words = {
                        "the", "and", "for", "that", "this", "with",
                        "from", "what", "when", "where", "which", "who",
                        "was", "were", "are", "is", "the", "did", "does",
                        "under", "into", "about", "court", "case",
                        "legal", "please", "explain", "describe",
                    }

                    query_terms = {
                        word.lower()
                        for word in re.findall(r"[A-Za-z0-9']+", question)
                        if len(word) >= 3 and word.lower() not in stop_words
                    }

                    sentence_candidates = []

                    for citation_number, item in enumerate(verified, 1):
                        sentences = re.split(
                            r"(?<=[.!?])\s+",
                            item["passage"].replace("\n", " "),
                        )

                        for sentence in sentences:
                            sentence = sentence.strip(" \t\r\n\"")
                            if len(sentence) < 45:
                                continue

                            words = {
                                word.lower()
                                for word in re.findall(
                                    r"[A-Za-z0-9']+", sentence
                                )
                            }
                            overlap = query_terms.intersection(words)

                            if len(overlap) >= 2:
                                score = len(overlap) / max(
                                    1, len(query_terms)
                                )
                                sentence_candidates.append({
                                    "sentence": sentence,
                                    "citation": citation_number,
                                    "score": score,
                                })

                    sentence_candidates.sort(
                        key=lambda item: item["score"],
                        reverse=True,
                    )

                    # Keep the strongest non-duplicate evidence sentences.
                    selected = []
                    seen = set()

                    for item in sentence_candidates:
                        normalized = item["sentence"].lower()
                        if normalized in seen:
                            continue
                        seen.add(normalized)
                        selected.append(item)
                        if len(selected) == 4:
                            break

                    st.subheader("Extractive answer")

                    if not selected:
                        st.warning(
                            "Insufficient evidence for a concise answer. "
                            "The verified source passages are available below "
                            "for manual review. No legal conclusion has been generated."
                        )
                    else:
                        st.caption(
                            "The statements below are selected directly from "
                            "retrieved source text. They are not newly generated "
                            "or independently interpreted legal advice."
                        )

                        for item in selected:
                            st.markdown(
                                f"- {item['sentence']} "
                                f"**[{item['citation']}]**"
                            )

                    st.subheader("Verified citations")

                    for citation_number, item in enumerate(verified, 1):
                        source = item["source"]
                        result = item["result"]
                        source_text = source.get("text", "")
                        start_offset = result["offset_start"]
                        end_offset = result["offset_end"]

                        st.markdown(
                            f"### [{citation_number}] "
                            f"{source.get('title', 'Untitled')}"
                        )
                        st.write(
                            "Document type:",
                            source.get("document_type", "Unknown"),
                        )
                        st.write(
                            "Court:",
                            source.get("court", "Unknown"),
                        )
                        st.write(
                            "Decision date:",
                            source.get("decision_date", "Unknown"),
                        )
                        st.write(
                            "Document ID:",
                            result.get("document_id"),
                        )

                        with st.expander(
                            f"Inspect original source [{citation_number}]"
                        ):
                            st.caption(
                                f"Original character offsets: "
                                f"{start_offset}–{end_offset}"
                            )
                            st.markdown("**Exact original passage**")
                            st.code(item["passage"])

                            left = max(0, start_offset - 500)
                            right = min(
                                len(source_text), end_offset + 500
                            )

                            st.markdown("**Surrounding source context**")
                            st.text(source_text[left:right])

                        st.divider()

                    st.success(
                        f"{len(verified)} source passages verified "
                        "against their original documents."
                    )

            except Exception as exc:
                st.error(f"Research failed: {exc}")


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
    from src.comparison.document_compare import read_document

    st.header("Claim Verification")

    matter = st.selectbox(
        "Matter",
        ["matter-a", "matter-b"],
        key="claim_matter",
    )

    claim = st.text_area("Claim to verify")

    if matter == "matter-a":
        documents = {
            "Petition — v1": ("matter-a-petition", "v1", "petition.pdf"),
            "Original reply — v1": (
                "matter-a-response", "v1", "response_v1.pdf"
            ),
            "Corrected reply — v2": (
                "matter-a-response", "v2", "response_v2.pdf"
            ),
        }
    else:
        documents = {
            "Private note — v1": (
                "matter-b-note", "v1", "private_note.pdf"
            ),
            "Response — v1": (
                "matter-b-response", "v1", "response.pdf"
            ),
        }

    selected = st.selectbox(
        "Source document and version",
        list(documents.keys()),
        key="claim_source_document",
    )

    document_id, version_id, filename = documents[selected]

    try:
        document = read_document(matter, filename)
        pages = document["pages"]

        page_numbers = [page["page"] for page in pages]

        page_number = st.selectbox(
            "Source page",
            page_numbers,
            key="claim_source_page",
        )

        page = next(
            item for item in pages
            if item["page"] == page_number
        )

        source_text = page["text"]

        st.text_area(
            "Extracted source text",
            value=source_text,
            height=220,
            disabled=True,
            key=f"claim_source_preview_{matter}_{document_id}_{version_id}_{page_number}",
        )

        exact_text = st.text_area(
            "Copy the exact supporting sentence or passage above",
            height=120,
            key=f"claim_exact_evidence_{matter}_{document_id}_{version_id}_{page_number}",
        )

        if st.button("Verify claim", key="verify_claim_button"):
            if not claim.strip():
                st.warning("Enter a claim first.")

            elif not exact_text.strip():
                st.warning("Select or enter exact source evidence.")

            else:
                start = source_text.find(exact_text)
                end = start + len(exact_text) if start >= 0 else -1

                if start < 0:
                    st.error(
                        "The evidence text does not exactly match "
                        "the extracted source page. Copy it directly "
                        "from the source preview."
                    )
                else:
                    evidence = {
                        "document_id": document_id,
                        "version_id": version_id,
                        "page": page_number,
                        "offset_start": start,
                        "offset_end": end,
                        "exact_text": exact_text,
                    }

                    result = verify_claim(
                        matter,
                        claim.strip(),
                        evidence,
                    )

                    st.write("Source:", selected)
                    st.write("Page:", page_number)
                    st.write("Evidence offsets:", start, "–", end)
                    st.write("Status:", result.get("status"))
                    st.write("Reason:", result.get("reason"))
                    st.json(result)

    except Exception as exc:
        st.error(f"Could not load source document: {exc}")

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


elif section == "Meeting Minutes":
    from src.classification.meeting_minutes import (
        get_client_a_meeting,
        classify_meeting,
        generate_minutes,
    )

    st.header("Meeting Minutes")
    st.caption("Local, matter-scoped meeting processing.")

    client = st.selectbox("Client", ["Client A", "Client B"])

    if client == "Client B":
        st.info("No Client B meeting transcript is available in the supplied dataset.")

    else:
        try:
            meeting = get_client_a_meeting()

            st.write("Meeting:", meeting["meeting_id"])
            st.write("Date:", meeting.get("meeting_date"))
            st.write("Total spans:", len(meeting["spans"]))

            if st.button("Generate Client A minutes"):
                with st.spinner("Classifying meeting statements..."):
                    tokenizer, model, device = load_meeting_model()

                    predictions = classify_meeting(
                        meeting, tokenizer, model, device
                    )

                    minutes = generate_minutes(predictions)

                st.success("Meeting minutes generated.")

                from src.classification.meeting_minutes import get_reviewed_client_a_summary

                reviewed = get_reviewed_client_a_summary()

                st.subheader("Reviewed structured minutes")
                st.caption("Human-reviewed summary; separate from model predictions.")

                st.markdown("#### Action items")

                for action in reviewed["actions"]:
                    st.write("**Action:**", action["action"])
                    st.write("Owner:", action["owner"] or "Unassigned")
                    st.write("Deadline:", action["deadline"] or "Not agreed")
                    st.write("Status:", action["status"])
                    st.caption("Sources: " + ", ".join(action["source_spans"]))
                    st.divider()

                st.markdown("#### Decisions")

                for decision in reviewed["decisions"]:
                    st.write(decision["decision"])
                    st.caption("Sources: " + ", ".join(decision["source_spans"]))

                st.markdown("#### Proposals")

                for proposal in reviewed["proposals"]:
                    st.write(proposal["proposal"])
                    st.write("Status:", proposal["status"])
                    st.caption("Sources: " + ", ".join(proposal["source_spans"]))

                st.markdown("#### Evidence gaps")

                for gap in reviewed["evidence_gaps"]:
                    st.write(gap["gap"])
                    st.caption("Sources: " + ", ".join(gap["source_spans"]))

                st.download_button(
                    "Download reviewed minutes",
                    data=json.dumps(reviewed, indent=2, ensure_ascii=False),
                    file_name="client_a_reviewed_minutes.json",
                    mime="application/json",
                )

                st.subheader("Raw model predictions")


                for category, entries in minutes.items():
                    st.subheader(category.replace("_", " ").title())

                    for entry in entries:
                        st.write(
                            f"**{entry['speaker']}** "
                            f"({entry['span_id']})"
                        )
                        st.write(entry["text"])
                        st.caption(
                            f"Model confidence: {entry['confidence']:.1%}"
                        )

                        if entry.get("model_category") != entry["category"]:
                            st.caption(
                                f"Original prediction: {entry.get('model_category', 'Unknown')}"
                            )

                        if entry["category"] == "REVIEW_REQUIRED":
                            st.warning("Human review required.")

                st.download_button(
                    "Download minutes JSON",
                    data=json.dumps(
                        minutes, indent=2, ensure_ascii=False
                    ),
                    file_name="client_a_minutes.json",
                    mime="application/json",
                )

                with st.expander("All classified spans"):
                    st.json(predictions)

        except Exception as exc:
            st.error(f"Minutes generation failed: {exc}")


elif section == "Citation Graph":
    from src.retrieval.graph_search import GraphSearch

    st.header("Citation Graph")

    @st.cache_resource
    def load_graph(corpus_path):
        return GraphSearch(corpus_path)

    try:
        graph = load_graph(find_corpus())

        st.write("Documents:", graph.graph.number_of_nodes())
        st.write("Citation links:", graph.graph.number_of_edges())

        edges = list(graph.graph.edges(data=True))

        if edges:
            source, target, edge = st.selectbox(
                "Select a citation path",
                edges,
                format_func=lambda e: f"{e[0]} → {e[1]}"
            )

            st.subheader("Source case")
            st.write(graph.documents[source].get("title"))
            st.write("Document ID:", source)

            st.subheader("Cited case")
            st.write(graph.documents[target].get("title"))
            st.write("Document ID:", target)
            st.write("Citation:", edge.get("citation"))

            st.write("Related cases:")
            st.json(graph.related_cases(source))
        else:
            st.info("No resolved citation links found.")

    except Exception as exc:
        st.error(f"Graph loading failed: {exc}")
