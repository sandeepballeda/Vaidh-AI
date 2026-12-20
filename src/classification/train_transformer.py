import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.classification.meeting_classifier import LABELS, prepare_examples


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SAVE_PATH = Path("models/meeting_transformer")

EPOCHS = 3
BATCH_SIZE = 16
MAX_LENGTH = 256
LEARNING_RATE = 2e-5
SEED = 42


class MeetingDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]

        encoded = self.tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(
            example["label"], dtype=torch.long
        )
        return item


def evaluate(model, loader, device):
    model.eval()
    actual, predicted = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)

            preds = outputs.logits.argmax(dim=1)

            actual.extend(batch["labels"].cpu().tolist())
            predicted.extend(preds.cpu().tolist())

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0,
    )

    return accuracy, macro_f1, actual, predicted


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Training device:", device)

    train = prepare_examples("train")
    dev = prepare_examples("dev")

    print("Training examples:", len(train))
    print("Development examples:", len(dev))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
        local_files_only=True,
    ).to(device)

    train_loader = DataLoader(
        MeetingDataset(train, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    dev_loader = DataLoader(
        MeetingDataset(dev, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE
    )

    best_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        print(f"\nEpoch {epoch}/{EPOCHS}")

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            total_loss += outputs.loss.item()

            if step % 50 == 0:
                print(
                    f"Step {step}/{len(train_loader)} "
                    f"Loss: {total_loss / step:.4f}",
                    flush=True,
                )

        accuracy, f1, actual, predicted = evaluate(
            model, dev_loader, device
        )

        print("Average loss:", round(total_loss / len(train_loader), 4))
        print("Dev accuracy:", round(accuracy, 4))
        print("Dev Macro F1:", round(f1, 4))

        if f1 > best_f1:
            best_f1 = f1
            SAVE_PATH.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(SAVE_PATH)
            tokenizer.save_pretrained(SAVE_PATH)

            print("Best model saved.")

            report = classification_report(
                actual,
                predicted,
                labels=list(range(len(LABELS))),
                target_names=LABELS,
                zero_division=0,
            )

            (SAVE_PATH / "dev_report.txt").write_text(report)

    print("\n========== TRAINING COMPLETE ==========")
    print("Best Dev Macro F1:", round(best_f1, 4))
    print("Model saved:", SAVE_PATH)
    print("Public evaluation set remains untouched.")


if __name__ == "__main__":
    main()
