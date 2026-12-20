
from pathlib import Path
import json
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.classification.meeting_classifier import LABELS, prepare_examples

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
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


def predict(model, tokenizer, texts, device):
    model.eval()
    predictions = []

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
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    return predictions


def main():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    examples = prepare_examples("public_eval")
    texts = [example["text"] for example in examples]
    actual = [example["label"] for example in examples]

    print("Public evaluation examples:", len(examples))

    # Same tokenizer architecture for both models.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True,
    )

    # Initial model: pretrained MiniLM with the same 12-label head.
    print("\nEvaluating initial, untrained classification head...")

    initial_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
        local_files_only=True,
    ).to(device)

    initial_preds = predict(initial_model, tokenizer, texts, device)

    del initial_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # Fine-tuned model.
    print("\nEvaluating fine-tuned MiniLM...")

    tuned_tokenizer = AutoTokenizer.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True,
    )

    tuned_model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_PATH,
        local_files_only=True,
    ).to(device)

    tuned_preds = predict(tuned_model, tuned_tokenizer, texts, device)

    results = {
        "initial_transformer": calculate_metrics(actual, initial_preds),
        "fine_tuned_transformer": calculate_metrics(actual, tuned_preds),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, predictions in [
        ("initial_transformer", initial_preds),
        ("fine_tuned_transformer", tuned_preds),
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

    results["evaluation_details"] = {
        "architecture": MODEL_NAME,
        "labels": LABELS,
        "public_evaluation_examples": len(examples),
        "initial_model": "Pretrained MiniLM with newly initialized classification head",
        "fine_tuned_model": str(TRANSFORMER_PATH),
        "training_data": "train.jsonl",
        "development_data": "dev.jsonl",
        "public_evaluation_data": "public_eval.jsonl",
    }

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n========== SAME-ARCHITECTURE COMPARISON ==========")

    for name in ["initial_transformer", "fine_tuned_transformer"]:
        print(
            f"{name}: "
            f"Accuracy={results[name]['accuracy']:.4f}, "
            f"Macro F1={results[name]['macro_f1']:.4f}"
        )

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
