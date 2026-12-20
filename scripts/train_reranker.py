
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATA_PATH = Path("data/reranker/candidate_pairs.jsonl")
MODEL_ROOT = Path("models")
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512
SEED = 42

VALIDATION_FAMILIES = {
    "family-33e1f2303dc90777",
    "family-944b723c7f066c92",
}

CONFIGS = [
    {"name": "config1", "epochs": 3, "batch_size": 4, "learning_rate": 2e-5},
    {"name": "config2", "epochs": 4, "batch_size": 4, "learning_rate": 1e-5},
]


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        p = self.pairs[index]
        return p["question"], p["passage"]["text"], float(p["label"])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(pairs, config, output_dir):
    set_seed(SEED)
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL
    ).to(device)

    def collate(batch):
        questions, passages, labels = zip(*batch)
        encoded = tokenizer(
            list(questions),
            list(passages),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return encoded, torch.tensor(labels, dtype=torch.float32)

    loader = DataLoader(
        PairDataset(pairs),
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0

        for inputs, labels in loader:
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
        print(f'{config["name"]} epoch {epoch + 1}: loss={average_loss:.4f}')

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    with (output_dir / "training_history.json").open("w") as f:
        json.dump({
            "config": config,
            "training_pairs": len(pairs),
            "seed": SEED,
            "history": history,
        }, f, indent=2)

    return output_dir


def reciprocal_rank(scores, labels, k=5):
    order = np.argsort(scores)[::-1][:k]
    for rank, index in enumerate(order, start=1):
        if labels[index] == 1:
            return 1.0 / rank
    return 0.0


def evaluate_model(model_dir, validation_pairs):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    grouped = defaultdict(list)
    for pair in validation_pairs:
        grouped[pair["question_id"]].append(pair)

    question_scores = {}

    for qid, pairs in grouped.items():
        labels = [p["label"] for p in pairs]
        if 1 not in labels or 0 not in labels:
            continue

        encoded = tokenizer(
            [p["question"] for p in pairs],
            [p["passage"]["text"] for p in pairs],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        with torch.no_grad():
            scores = model(**encoded).logits.squeeze(-1).numpy()

        question_scores[qid] = reciprocal_rank(scores, labels)

    if not question_scores:
        raise RuntimeError("No validation question has both positive and negative pairs.")

    return {
        "mrr_at_5": float(np.mean(list(question_scores.values()))),
        "per_question_mrr_at_5": question_scores,
    }


def main():
    with DATA_PATH.open(encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]

    train = [
        p for p in pairs
        if p["passage"]["case_family_id"] not in VALIDATION_FAMILIES
    ]
    validation = [
        p for p in pairs
        if p["passage"]["case_family_id"] in VALIDATION_FAMILIES
    ]

    print("Training pairs:", len(train))
    print("Validation pairs:", len(validation))

    results = {}
    validation_models = {}

    # First train on training families only and select by validation MRR@5.
    for config in CONFIGS:
        path = MODEL_ROOT / f'{config["name"]}_validation'
        train_model(train, config, path)
        result = evaluate_model(path, validation)
        results[config["name"]] = result
        validation_models[config["name"]] = path
        print(config["name"], "validation MRR@5:", result["mrr_at_5"])

    selected = max(results, key=lambda name: results[name]["mrr_at_5"])
    print("Selected configuration:", selected)

    # Retrain both configurations on all labelled pairs after selection.
    final_results = {}
    for config in CONFIGS:
        path = MODEL_ROOT / f'legal_reranker_{config["name"]}'
        train_model(pairs, config, path)
        final_results[config["name"]] = str(path)

    selected_path = MODEL_ROOT / f"legal_reranker_{selected}"
    app_path = MODEL_ROOT / "legal_reranker"

    # Copy selected final model to the app's expected model directory.
    import shutil
    if app_path.exists():
        shutil.rmtree(app_path)
    shutil.copytree(selected_path, app_path)

    report = {
        "validation_families": sorted(VALIDATION_FAMILIES),
        "training_pairs_before_selection": len(train),
        "validation_pairs": len(validation),
        "validation_results": results,
        "selected_configuration": selected,
        "final_models": final_results,
        "final_training_pairs": len(pairs),
        "note": "Validation MRR@5 was calculated only on validation questions with both positive and negative labelled pairs.",
    }

    Path("reports").mkdir(exist_ok=True)
    with open("reports/reranker_configuration_comparison.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Both final models saved.")
    print("Selected model copied to:", app_path)
    print("Comparison saved to reports/reranker_configuration_comparison.json")


if __name__ == "__main__":
    main()
