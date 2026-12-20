from pathlib import Path
import json
import joblib
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.classification.meeting_classifier import LABELS, prepare_examples

BASELINE_PATH = Path("models/meeting_baseline.joblib")
TRANSFORMER_PATH = Path("models/meeting_transformer")
OUTPUT_DIR = Path("results/meeting_classification")

BATCH_SIZE = 16
MAX_LENGTH = 256


def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(range(len(LABELS))),
                average="macro",
                zero_division=0,
            )
        ),
    }


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    examples = prepare_examples("public_eval")

    texts = [example["text"] for example in examples]
    actual = [example["label"] for example in examples]

    print("Public evaluation examples:", len(examples))

    # Baseline evaluation
    print("\nEvaluating baseline...")

    baseline = joblib.load(BASELINE_PATH)
    baseline_preds = baseline.predict(texts).tolist()

    # Transformer evaluation
    print("Evaluating fine-tuned transformer...")

    tokenizer = AutoTokenizer.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True,
    ).to(device)

    model.eval()
    transformer_preds = []

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                texts[start:start + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            logits = model(**batch).logits
            transformer_preds.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    results = {
        "baseline": calculate_metrics(actual, baseline_preds),
        "transformer": calculate_metrics(actual, transformer_preds),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, predictions in [
        ("baseline", baseline_preds),
        ("transformer", transformer_preds),
    ]:
        report = classification_report(
            actual,
            predictions,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            zero_division=0,
        )

        print(f"\n========== {name.upper()} ==========")
        print("Accuracy:", round(results[name]["accuracy"], 4))
        print("Macro F1:", round(results[name]["macro_f1"], 4))
        print(report)

        (OUTPUT_DIR / f"{name}_report.txt").write_text(report)

        matrix = confusion_matrix(
            actual,
            predictions,
            labels=list(range(len(LABELS))),
        )

        (OUTPUT_DIR / f"{name}_confusion.json").write_text(
            json.dumps(matrix.tolist(), indent=2)
        )

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n========== MODEL COMPARISON ==========")

    for name, metrics in results.items():
        print(
            f"{name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
