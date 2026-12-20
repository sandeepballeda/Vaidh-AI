# Vaidh AI — Legal Research and Evidence Assistant

A local Applied AI application for legal document retrieval, document comparison, evidence verification and contextual meeting classification.

## 1. Project Overview

Vaidh AI integrates machine learning and information retrieval into a Streamlit application.

### Features

- Sparse legal retrieval using BM25
- Dense retrieval using Sentence Transformers and FAISS
- Hybrid retrieval using reciprocal rank fusion
- Legal passage reranking using a fine-tuned cross-encoder
- Legal citation graph and related-case retrieval
- PDF extraction and document version comparison
- Evidence validation and claim verification
- Client matter isolation
- Contextual meeting-role classification
- Local Streamlit interface

## 2. Architecture

Legal question
    |
    +-- BM25 sparse retrieval
    |
    +-- MiniLM dense retrieval (FAISS)
    |
    +-- Reciprocal Rank Fusion
    |
    +-- Ranked legal passages

Client documents
    |
    +-- PDF extraction
    +-- Version comparison
    +-- Evidence validation
    +-- Claim verification

Meeting statements
    |
    +-- Context preparation
    +-- Trained transformer
    +-- Predicted meeting role

## 3. Project Structure

app.py
requirements.txt
src/
    retrieval/
    comparison/
    verification/
    classification/
    ocr/
scripts/
models/
    legal_reranker/
    meeting_transformer/
    meeting_baseline.joblib
reports/
results/
data/
Applied_AI_Student_Pack/

## 4. Installation

Development environment:
- Python 3.11
- macOS
- CPU or Apple Silicon MPS
- No paid API required

From the project directory:

    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The supplied student pack should be extracted into:

    Applied_AI_Student_Pack/

The project uses locally stored models and the supplied legal datasets.

## 5. Run the Application

Activate the environment:

    source .venv/bin/activate

Start Streamlit:

    python -m streamlit run app.py

Open:

    http://localhost:8501

The first legal search initializes the retrieval indexes.
Dense retrieval may download the pretrained MiniLM model if it is not already cached.

## 6. Application Usage

### Legal Search

Enter a legal question and select the number of results.

Example:

    Why did Gamdoor Singh challenge his voluntary retirement order?

Results include source passages, document identifiers, scores and character offsets.

### Document Comparison

Select matter-a and compare:

- response_v1.pdf
- response_v2.pdf

The comparison identifies changes between document versions.

### Claim Verification

Select a client matter, source document and version, then choose the evidence page.

Enter the claim and paste the exact supporting passage. The interface calculates evidence offsets automatically.

The verifier checks document ownership, version, page and exact source offsets before applying attribution and changed-version rules. Evidence from another matter is rejected.

### Meeting Classification

Enter a meeting statement and optional surrounding context.

The trained model predicts one of 12 meeting roles and displays its confidence.

## 7. Evaluation Results

### Legal Retrieval

Document-level evaluation on 10 supplied questions:

| Configuration | Recall@5 | MRR@5 |
|---|---:|---:|
| Hybrid | 1.0000 | 0.9333 |
| Base reranker | 1.0000 | 0.9000 |
| Fine-tuned reranker | 1.0000 | 0.9500 |

Both rerankers were evaluated using the same hybrid candidate pool, with candidate_k=20 and top_k=5.

Known positive relevance judgments are not exhaustive.

### Reranker Training

- Base model: cross-encoder/ms-marco-MiniLM-L-6-v2
- Training pairs: 61
- Epochs: 3
- Batch size: 4
- Learning rate: 0.00002
- Seed: 42
- Initial training loss: 0.9747
- Final training loss: 0.4432

### Meeting Classification

Public evaluation results:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF logistic regression | 0.5341 | 0.5152 |
| Fine-tuned transformer | 0.7003 | 0.6776 |

Meeting splits:
- Training: 80 meetings
- Development: 10 meetings
- Public evaluation: 10 meetings

### Claim Verification

9 of 9 supplied claim checks passed.

Checks include:
- Party assertion attribution
- Unsupported court attribution
- Changed document versions
- Missing information
- Conflicting accounts
- Cross-matter evidence isolation
- Irrelevant public authority

## 8. Regression Tests

Run from the project root:

    python -m scripts.test_claim_verification
    python -m scripts.test_document_comparison
    python -m scripts.test_evidence_validation
    python -m scripts.test_sparse
    python -m scripts.test_dense
    python -m scripts.test_hybrid
    python -m scripts.test_graph
    python -m scripts.test_graph_retrieval

## 9. Evaluation Scripts

Available evaluation and training scripts:

    scripts/evaluate_passages.py
    scripts/evaluate_reranker.py
    scripts/train_reranker.py
    scripts/prepare_reranker_candidates.py
    scripts/prepare_train_passages.py
    scripts/prepare_train_questions.py

Meeting classification training and evaluation code:

    src/classification/train_transformer.py
    src/classification/evaluate_models.py
    src/classification/baseline.py

Saved evaluation reports are available in:

    reports/
    results/meeting_classification/

## 10. Model Checkpoints

Saved model artifacts:

    models/legal_reranker/
    models/meeting_transformer/
    models/meeting_baseline.joblib

The application loads the meeting classifier from the local checkpoint.

## 11. Limitations

- Retrieval metrics are based on a small evaluation set.
- Relevance judgments are not exhaustive.
- Claim verification is a rule-based baseline, not a general legal reasoning engine.
- Meeting classification can confuse similar roles.
- Citation graph coverage is limited by the available citation data.
- The legal corpus is not a guarantee of current law.
- Initial dense indexing can take time.
- The application is an assessment prototype, not professional legal advice.

## 12. Reused Libraries

- PyTorch
- Transformers
- Sentence Transformers
- FAISS
- Rank BM25
- Scikit-learn
- Streamlit
- PyMuPDF
- NumPy
- Pandas

## 13. AI Assistance

AI assistance was used for implementation guidance, debugging,
testing and documentation. The implementation and evaluation
outputs were run and checked locally.

## 14. Data and Privacy

The supplied assessment datasets are used for this project.

Client documents are handled by matter. The application validates
evidence ownership before claim verification.

Do not include virtual environments, credentials or private account
information in the submission ZIP.


## 15. Additional Evaluation and Validation

### Retrieval performance

A warm-query benchmark across 10 public queries measured:

- Before caching: 24.24 ms average
- After caching: 13.42 ms average
- Observed latency reduction: 44.63%
- Identical top-five results: 10/10 queries
- Recall@5: 0.60 in both configurations
- MRR@5: 0.4333 in both configurations
- Maximum observed process RSS: 539.19 MB

These measurements exclude initial indexing and cache population.
They are not isolated peak-memory measurements.

### Citation graph

- Nodes: 244
- Validated citation edges: 2
- Isolated nodes: 240
- Graph-enabled and disabled Recall@5: 0.6667
- Graph-enabled and disabled MRR@5: 0.4444

The limited graph coverage prevents a strong conclusion about
the benefit of graph-based retrieval.

### OCR evaluation

- English: 0 character errors across 318 characters
- Hindi: 3 character errors across 307 characters
- Hindi character error rate: approximately 0.98%

### Meeting minutes

The application includes a reviewed Client A meeting summary
with actions, decisions, evidence gaps and source references.

The reviewed summary is separate from the raw model predictions.
It is not presented as fully automatic extraction.

### Functional validation

- Cross-matter evidence rejection: passed
- Unsupported amount detection: passed
- Changed document version checks: passed
- Unsupported attribution detection: passed
- Simulated retrieval failure: handled without application crash
- Python compilation: passed
- Dependency consistency check: passed

Matter selection and evidence validation are not a substitute
for production authentication and authorization.

### Evaluation limitations

The reranker training pairs were generated from training data;
manual relevance validation is not established for all pairs.
The meeting model comparison uses different architectures,
so the measured improvement cannot be attributed solely to
fine-tuning.
