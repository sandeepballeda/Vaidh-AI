# Vaidh AI — Technical Report

## 1. Project Overview

The project implements a legal AI application covering legal document
retrieval, citation graph exploration, document comparison, evidence
verification and meeting statement classification.

The application uses local models and does not require paid APIs.

## 2. Legal Retrieval

The corpus contains 244 documents and 5,059 passages. Case-family
splitting prevents related documents from appearing across splits.

Three retrieval approaches were implemented:

- Sparse retrieval using BM25.
- Dense retrieval using MiniLM embeddings and FAISS.
- Hybrid retrieval using reciprocal rank fusion.

Documents are divided into overlapping passages of 250 words with
50-word overlap.

## 3. Reranking

A MiniLM cross-encoder was fine-tuned using 60 training pairs.

Training configuration:
- Epochs: 3
- Batch size: 4
- Learning rate: 0.00002
- Random seed: 42

Training loss decreased from approximately 0.975 to 0.443.

Passage-level evaluation results:

| Method | Recall@5 | MRR |
|---|---:|---:|
| Hybrid | 0.600 | 0.433 |
| Base reranker | 0.700 | 0.467 |
| Fine-tuned reranker | 0.700 | 0.475 |

The fine-tuned reranker achieved the highest measured MRR.
Evaluation uses the available relevance judgments, which may not
cover every relevant passage.

## 4. Citation Graph

The citation graph contains 244 document nodes.

Citation normalization identified two matching citation edges.
One same-family edge was excluded during validation.

The graph is sparse, limiting its usefulness for broader retrieval.
Graph validation and retrieval test outputs are included in reports.

## 5. Document Comparison and Verification

PDF extraction supports native text and OCR fallback.

Document comparison preserves source information and distinguishes
document versions.

Evidence validation checks matter, document and version boundaries.
The supplied nine claim verification checks passed.

Verification is rule-based and should not be treated as a general
legal reasoning system.

## 6. Meeting Classification

The baseline uses TF-IDF and logistic regression.

The transformer classifier uses contextual meeting statements.

Public evaluation results:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline | 53.41% | 51.52% |
| Transformer | 70.03% | 67.76% |

The transformer improved accuracy by approximately 16.62 percentage
points. Because the architectures differ, this is not an isolated
measurement of fine-tuning alone.

## 7. Performance Optimization

A repeated-query embedding cache was evaluated across 10 public
queries. Mean warm-query latency decreased from 24.24 ms to
13.42 ms (44.63%). Top-five results were identical for all
10 queries. Recall@5 remained 0.60 and MRR@5 remained 0.4333.

Maximum observed process RSS was 539.19 MB. Index initialization
and cache population were excluded. This was a small, sequential
benchmark, not an isolated peak-memory measurement.

## 8. Additional Validation and Limitations

Graph-enabled and disabled retrieval both achieved Recall@5 of
0.6667 and MRR@5 of 0.4444 on the tested queries. The graph
contains only two validated edges, limiting its usefulness.

OCR evaluation recorded zero errors in 318 English characters
and three errors in 307 Hindi characters (CER approximately 0.98%).

The Client A meeting summary includes manually reviewed actions,
decisions and evidence gaps, separately from raw model predictions.

Cross-matter evidence rejection and simulated retrieval failure
handling passed functional checks. Python compilation and
dependency consistency checks also passed.

Limitations include small evaluation sets, incomplete relevance
judgments, rule-based claim verification, sparse citation links,
and imperfect meeting classification. The matter checks do not
provide production user authentication or authorization.

## 9. Reproducibility

See README.md for setup instructions.

Evaluation outputs are stored in reports/ and results/.
Model checkpoints are stored in models/.
Training and evaluation scripts are stored in scripts/ and src/.
