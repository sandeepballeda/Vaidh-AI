### Task 4 — Claim Verification and Meeting Classification

**Claim verification:** Evaluated against all nine supplied reference cases. The verifier correctly matched all nine expected decisions (9/9; 100% accuracy), including the wrong-matter evidence access restriction. Results are recorded in `results/claim_verification/evaluation.json`. This measures agreement with the supplied reference decisions, not general legal fact accuracy.

**Meeting classification:** Fine-tuned `sentence-transformers/all-MiniLM-L6-v2` using the 80 training examples and 10 development examples. The 10 public evaluation meetings (337 labelled examples) were kept separate from training. Compared the pretrained model with a newly initialized 12-label classification head against the fine-tuned checkpoint, using the same architecture, label mapping, input preparation and public evaluation set.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Initial Transformer | 8.31% | 4.94% |
| Fine-tuned Transformer | 70.03% | 67.76% |

The fine-tuned model improved macro-F1 by approximately 62.82 percentage points. Per-class precision, recall, F1 and support are recorded in the corresponding report files under `results/meeting_classification/`. The FACT class had zero precision and recall in this evaluation, showing that further improvement is needed.