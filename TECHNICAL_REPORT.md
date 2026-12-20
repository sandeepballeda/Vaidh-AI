# Vaidh AI — Technical Report

## 1. Document Processing and Evidence Preparation

Vaidh AI processes legal documents using native text extraction and OCR for scanned material. The pipeline preserves document identity, page information and version relationships for downstream retrieval and evidence verification.

The prepared corpus contains 244 document records. Five client documents are organized into separate matter folders, with shared legal material kept separate from client-specific material.

OCR evaluation recorded:
- English: 0 character errors across 318 reference characters (CER 0%).
- Hindi: 3 character errors across 307 reference characters (CER approximately 0.98%).

These results apply to the evaluated samples and do not establish equivalent accuracy across all document types or scanned pages.

## 2. Legal Retrieval and Citation Graph

The retrieval system combines BM25 sparse retrieval and dense Sentence Transformer embeddings using reciprocal-rank fusion. A cross-encoder reranker further reorders retrieved passages.

The retrieval pipeline was tested using legal questions, including statutory and case-related queries. Sparse, dense and hybrid retrieval produced relevant results in the supplied test cases.

The citation graph contains 244 document nodes. Its strict citation-resolution process accepts only uniquely resolved citation references and avoids creating unsupported relationships. Validation identified 2 citation edges, with 240 isolated nodes. Graph-on and graph-off evaluation produced identical overall Recall@5 (0.6667) and MRR@5 (0.4444). The limited number of validated edges means a measurable graph retrieval benefit was not demonstrated.

## 3. Reranker Training and Evaluation

The legal reranker was trained using 61 candidate pairs, with positive and negative relevance examples. Two configurations were compared using the available validation queries. Both achieved an MRR@5 of 1.0 on the eligible validation queries; configuration 1 was selected.

On the 10-question public evaluation:

| Retrieval method | Recall@5 | MRR@5 |
|---|---:|---:|
| Hybrid retrieval | 1.0000 | 0.9333 |
| Base reranker | 1.0000 | 0.9000 |
| Fine-tuned reranker | 1.0000 | 0.9500 |

The fine-tuned reranker improved ranking quality over the hybrid baseline on this evaluation, while Recall@5 remained unchanged. The small evaluation set and manually generated training pairs limit the strength of generalization claims.

## 4. Claim Verification and Meeting Classification

**Claim verification:** Evaluated against all nine supplied reference cases. The verifier correctly matched all nine expected decisions (9/9; 100% accuracy), including the wrong-matter evidence access restriction. Results are recorded in `results/claim_verification/evaluation.json`. This measures agreement with the supplied reference decisions, not general legal fact accuracy.

The verifier checks matter ownership, document version, page and exact evidence offsets. It also applies attribution rules and detects claims contradicted by explicit corrections in later document versions.

**Meeting classification:** Fine-tuned `sentence-transformers/all-MiniLM-L6-v2` using the 80 training examples and 10 development examples. The 10 public evaluation meetings (337 labelled examples) were kept separate from training. Compared the pretrained model with a newly initialized 12-label classification head against the fine-tuned checkpoint, using the same architecture, label mapping, input preparation and public evaluation set.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Initial Transformer | 8.31% | 4.94% |
| Fine-tuned Transformer | 70.03% | 67.76% |

The fine-tuned model improved macro-F1 by approximately 62.82 percentage points. Per-class precision, recall, F1 and support are recorded in the corresponding report files under `results/meeting_classification/`. The FACT class had zero precision and recall in this evaluation, showing that further improvement is needed.

## 5. Matter Isolation, Reliability and Performance

Client documents are stored and selected by matter. Evidence validation rejects documents belonging to another matter, and document comparison checks the requested document and version before reading it. These application-level controls do not constitute production authentication or authorization.

A retrieval performance benchmark over 10 warm queries recorded:
- Mean latency before caching: 24.24 ms.
- Mean latency after caching: 13.42 ms.
- Measured latency reduction: approximately 44.63%.
- Top-five results were identical in all 10 comparisons.

The benchmark excludes initial indexing and cache population. The memory figure is process-level RSS, not isolated peak memory attributable solely to retrieval.

Functional checks covered claim verification, evidence validation, document comparison, sparse retrieval, dense retrieval, hybrid retrieval and graph retrieval.

## Limitations and Next Steps

The graph has very sparse validated citation coverage, so its retrieval contribution remains unproven. The reranker evaluation contains only 10 public questions, and not all training pairs have independent manual relevance validation. Meeting classification still requires improvement for underperforming labels, particularly FACT. OCR results are based on limited samples. Matter separation is implemented at the application level and should not be treated as a replacement for production access control.

Vaidh AI is an assessment prototype for legal research and evidence assistance. Its outputs require human review and are not a substitute for legal advice.
