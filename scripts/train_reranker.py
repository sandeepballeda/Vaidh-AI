import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

DATA_PATH = Path("data/reranker/candidate_pairs.jsonl")
OUTPUT_DIR = Path("models/legal_reranker")
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

EPOCHS = 3
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
MAX_LENGTH = 512
SEED = 42


class RerankerDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        return {
            "question": pair["question"],
            "text": pair["passage"]["text"],
            "label": float(pair["label"]),
        }


def main():
    torch.manual_seed(SEED)

    with DATA_PATH.open(encoding="utf-8") as f:
        pairs = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    assert len(pairs) >= 60, "Not enough training pairs"
    assert all(p["label"] in (0, 1) for p in pairs)

    device = torch.device("cpu")

    print("Loading base reranker...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL
    ).to(device)

    assert model.config.num_labels == 1

    def collate(batch):
        inputs = tokenizer(
            [item["question"] for item in batch],
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        labels = torch.tensor(
            [item["label"] for item in batch],
            dtype=torch.float32,
        )
        return inputs, labels

    loader = DataLoader(
        RerankerDataset(pairs),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []

    print("Training pairs:", len(pairs))
    print("Device:", device)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for inputs, labels in loader:
            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }
            labels = labels.to(device)

            optimizer.zero_grad()

            logits = model(**inputs).logits.squeeze(-1)
            loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

        average_loss = total_loss / len(pairs)
        history.append({
            "epoch": epoch + 1,
            "training_loss": average_loss,
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with (OUTPUT_DIR / "training_history.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump({
            "base_model": BASE_MODEL,
            "training_pairs": len(pairs),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "history": history,
        }, f, indent=2)

    print("Training completed successfully.")
    print("Model saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
